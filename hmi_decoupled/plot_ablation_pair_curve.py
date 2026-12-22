"""Summarize audited validation results and plot per-SNR accuracy curves for parallel ablation arms.

Strictly reads validation outputs (`result_epoch{E}.json`, `audit.json`, `epoch{E}_ema.npz`)
without touching the unseen test set (`test_opened = False`).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hmi_decoupled.data import resolve_data_dir
from hmi_decoupled.metrics import paired_mcnemar


DEFAULT_LABELS = {
    "m1_base": "M1 (Base Teacher-Student)",
    "m1_ekl_dv": "M1 (Entropy-KL Dual-View)",
    "m2_ot_clean": "M2 (Dual-Scale OT)",
    "m2_ot_ekl_dv": "M2 (+ Dual-Scale OT)",
    "m3_ot_clean_rd_anc": "M3-w15 (OT + Anchor RD)",
    "m3_ot_clean_rd_anc_w35": "M3-w35 (OT + Anchor RD)",
    "m3_ot_clean_rd_w35_balw": "M3 (Dual-Scale OT + Adaptive RD)",
    "m3_rd_ekl_dv": "M3 (+ Adaptive RD)",
}

PALETTE = [
    ("#0072B2", "s", "-"),
    ("#D55E00", "o", "-"),
    ("#009E73", "^", "-"),
    ("#CC79A7", "D", "--"),
    ("#E69F00", "v", "-."),
]


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _resolve_arm_dir(work_root: Path, drive_sync: Path | None, arm_tag: str, expect_epoch: int) -> Path:
    res_name = f"result_epoch{expect_epoch}.json"
    for base in (work_root, drive_sync):
        if base is None:
            continue
        cand = base / arm_tag
        if (cand / res_name).exists() and (cand / "audit.json").exists():
            return cand
    raise FileNotFoundError(f"Missing {res_name} or audit.json for {arm_tag} under {work_root} / {drive_sync}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", type=str, default="m2_ot_clean,m3_ot_clean_rd_w35_balw")
    ap.add_argument("--ratio", type=str, default="1pct")
    ap.add_argument("--expect-epoch", type=int, default=50)
    ap.add_argument("--project-root", type=str, default=os.environ.get("PROJECT_ROOT", "."))
    ap.add_argument("--data-dir", type=str, default=None)
    ap.add_argument("--work-dir", type=str, required=True)
    ap.add_argument("--drive-sync-dir", type=str, default=None)
    ap.add_argument("--prefix", type=str, default="ablation_m2_m3_val")
    args = ap.parse_args()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    if not arms:
        raise ValueError("--arms must list at least one arm")

    work_root = Path(args.work_dir).resolve()
    work_root.mkdir(parents=True, exist_ok=True)
    drive_sync = Path(args.drive_sync_dir).resolve() if args.drive_sync_dir else None
    project_root = Path(args.project_root).resolve()

    snr_keys = ["-16", "-14", "-12", "-10", "-8", "-6", "-4", "-2", "0", "2", "4"]
    snrs = np.array([int(k) for k in snr_keys], dtype=np.int32)

    records = []
    probs_map = {}
    ref_proto = None

    for arm in arms:
        arm_tag = f"ablation_{args.ratio}_{arm}"
        arm_dir = _resolve_arm_dir(work_root, drive_sync, arm_tag, args.expect_epoch)
        aud = json.loads((arm_dir / "audit.json").read_text(encoding="utf-8"))
        res = json.loads((arm_dir / f"result_epoch{args.expect_epoch}.json").read_text(encoding="utf-8"))

        assert aud.get("status") == "PASS", f"{arm_tag} audit not PASS: {aud}"
        assert int(aud.get("epoch", -1)) == int(args.expect_epoch), f"{arm_tag} epoch mismatch: {aud.get('epoch')}"
        assert int(aud.get("extra_infer_params", -1)) == 0, f"{arm_tag} extra_infer_params != 0"
        assert float(aud.get("max_prob_diff", 1.0)) == 0.0, f"{arm_tag} replay diff != 0"
        assert aud.get("test_opened") is False, f"{arm_tag} test_opened must remain False"

        cfg = res.get("config", {})
        proto_sig = (
            res.get("w0_sha256"),
            aud.get("split_sha"),
            int(cfg.get("passes", args.expect_epoch)),
            float(cfg.get("strong_noise_min", 0.40)),
            float(cfg.get("strong_noise_max", 0.55)),
        )
        if ref_proto is None:
            ref_proto = proto_sig
        else:
            assert proto_sig == ref_proto, f"Protocol mismatch between arms: {proto_sig} vs {ref_proto}"

        npz_path = arm_dir / f"epoch{args.expect_epoch}_ema.npz"
        if npz_path.exists():
            probs_map[arm] = np.load(npz_path)["probability"]

        hist_path = arm_dir / "history.json"
        hist_traj = []
        if hist_path.exists():
            for hrow in json.loads(hist_path.read_text(encoding="utf-8")):
                if "ema" in hrow:
                    em = hrow["ema"]
                    hist_traj.append(
                        dict(
                            epoch=int(hrow["epoch"]),
                            acc=round(em["accuracy"] * 100, 2),
                            low=round(em["low_accuracy"] * 100, 2),
                            high=round(em["high_accuracy"] * 100, 2),
                            sfm_hi=round(em.get("sfm_hi", 0.0) * 100, 1),
                            fsk2_hi=round(em.get("fsk2_hi", 0.0) * 100, 1),
                            fsk4_hi=round(em.get("fsk4_hi", 0.0) * 100, 1),
                        )
                    )

        records.append(dict(arm=arm, arm_tag=arm_tag, label=DEFAULT_LABELS.get(arm, arm), res=res, aud=aud, traj=hist_traj))

    # Optional paired McNemar on validation set (never opens test set)
    paired = {}
    if len(records) >= 2 and all(r["arm"] in probs_map for r in records):
        try:
            data_path = resolve_data_dir(project_root, args.data_dir)
            meta_val = data_path / "Metadata_val.npz"
            if meta_val.exists():
                with np.load(meta_val, allow_pickle=False) as f:
                    d_val = SimpleNamespace(
                        truth=f["Label"].ravel().astype(np.int64).copy(),
                        snr=f["Snr"].ravel().copy(),
                    )
                base_arm = records[0]["arm"]
                for r in records[1:]:
                    cur_arm = r["arm"]
                    paired[f"{cur_arm}_minus_{base_arm}"] = paired_mcnemar(probs_map[cur_arm], probs_map[base_arm], d_val)
                for prev_r, cur_r in zip(records[:-1], records[1:]):
                    key_step = f"{cur_r['arm']}_minus_{prev_r['arm']}"
                    if key_step not in paired:
                        paired[key_step] = paired_mcnemar(probs_map[cur_r["arm"]], probs_map[prev_r["arm"]], d_val)
        except Exception as exc:
            print(f"[warn] Skipped validation paired McNemar: {exc}", flush=True)

    s_min = ref_proto[3]
    s_max = ref_proto[4]

    csv_out = work_root / f"{args.prefix}_summary.csv"
    with csv_out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "arm",
                "label",
                "ratio",
                "epochs",
                "strong_noise",
                "val_ema_pct",
                "val_student_pct",
                "low_pct",
                "mid_pct",
                "high_pct",
                "macro_f1_pct",
                "fsk2_hi_pct",
                "fsk4_hi_pct",
                "ece",
                "nll",
            ]
            + [f"snr_{k}dB_pct" for k in snr_keys]
        )
        for r in records:
            m = r["res"]["ema"]
            ms = r["res"].get("student", {})
            w.writerow(
                [
                    r["arm"],
                    r["label"],
                    args.ratio,
                    args.expect_epoch,
                    f"[{s_min:.2f}, {s_max:.2f}]",
                    round(m["accuracy"] * 100, 2),
                    round(ms["accuracy"] * 100, 2) if "accuracy" in ms else "",
                    round(m["low_accuracy"] * 100, 2),
                    round(m["mid_accuracy"] * 100, 2),
                    round(m["high_accuracy"] * 100, 2),
                    round(m["macro_f1"] * 100, 2),
                    round(m["fsk2_hi"] * 100, 2),
                    round(m["fsk4_hi"] * 100, 2),
                    round(m["ece"], 4),
                    round(m["nll"], 4),
                ]
                + [round(m["per_snr"][k]["accuracy"] * 100, 2) for k in snr_keys]
            )

    summary_payload = dict(
        split="val",
        test_opened=False,
        ratio=args.ratio,
        epochs=int(args.expect_epoch),
        strong_noise=[s_min, s_max],
        w0_sha256=ref_proto[0],
        split_sha=ref_proto[1],
        arms={
            r["arm"]: dict(
                label=r["label"],
                val_ema_pct=round(r["res"]["ema"]["accuracy"] * 100, 4),
                val_student_pct=round(r["res"]["student"]["accuracy"] * 100, 4) if "student" in r["res"] else None,
                low_pct=round(r["res"]["ema"]["low_accuracy"] * 100, 4),
                mid_pct=round(r["res"]["ema"]["mid_accuracy"] * 100, 4),
                high_pct=round(r["res"]["ema"]["high_accuracy"] * 100, 4),
                macro_f1_pct=round(r["res"]["ema"]["macro_f1"] * 100, 4),
                nll=round(r["res"]["ema"]["nll"], 6),
                ece=round(r["res"]["ema"]["ece"], 6),
                per_snr_pct={k: round(r["res"]["ema"]["per_snr"][k]["accuracy"] * 100, 2) for k in snr_keys},
                audit=r["aud"],
            )
            for r in records
        },
        paired_mcnemar_val=paired,
    )
    json_out = work_root / f"{args.prefix}_summary.json"
    json_out.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Plot full-range (0-100%) accuracy-vs-SNR curve + high-SNR inset (-4 .. +4 dB)
    rc = {
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.edgecolor": "#222222",
        "axes.linewidth": 0.95,
        "grid.color": "#DCDCDC",
        "grid.linewidth": 0.65,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }

    png_out = work_root / f"{args.prefix}_snr_curve.png"
    pdf_out = work_root / f"{args.prefix}_snr_curve.pdf"

    with mpl.rc_context(rc):
        fig, ax = plt.subplots(figsize=(7.4, 5.0), layout="constrained")
        hi_vals = []

        for idx, r in enumerate(records):
            col, mk, ls = PALETTE[idx % len(PALETTE)]
            m = r["res"]["ema"]
            y_snr = np.array([m["per_snr"][k]["accuracy"] * 100 for k in snr_keys], dtype=np.float64)
            hi_vals.append(y_snr[snrs >= -4])
            lbl = f"{r['label']}  (Val {m['accuracy']*100:.2f}%)"
            ax.plot(
                snrs,
                y_snr,
                color=col,
                linestyle=ls,
                linewidth=2.2,
                marker=mk,
                markersize=6.2,
                label=lbl,
                zorder=4,
            )

        ax.set_xlim(-16.7, 4.7)
        ax.set_ylim(0.0, 102.0)
        ax.set_xticks(snrs)
        ax.set_yticks(np.arange(0, 101, 10))
        ax.tick_params(axis="both", labelsize=9.8)
        ax.set_xlabel("SNR (dB)", fontsize=11.0)
        ax.set_ylabel("Validation Accuracy (%)", fontsize=11.0)
        bs_val = int(round(float(records[0]["res"].get("config", {}).get("sup_denom", 256))))
        ax.set_title(
            f"1% Semi-Supervised Ablation ({args.expect_epoch} ep, BS={bs_val}, Strong Aug [{s_min:.2f}, {s_max:.2f}])",
            fontsize=11.2,
            pad=8,
        )
        ax.grid(True, linestyle="--", alpha=0.75)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(
            loc="upper left",
            fontsize=9.4,
            handlelength=2.4,
            frameon=True,
            facecolor="white",
            framealpha=0.96,
            edgecolor="#CCCCCC",
        )

        # High-SNR inset (-4 .. +4 dB)
        axins = ax.inset_axes([0.46, 0.11, 0.50, 0.43])
        zoom_mask = snrs >= -4
        for idx, r in enumerate(records):
            col, mk, ls = PALETTE[idx % len(PALETTE)]
            m = r["res"]["ema"]
            y_snr = np.array([m["per_snr"][k]["accuracy"] * 100 for k in snr_keys], dtype=np.float64)
            axins.plot(
                snrs[zoom_mask],
                y_snr[zoom_mask],
                color=col,
                linestyle=ls,
                linewidth=1.8,
                marker=mk,
                markersize=4.8,
            )
        all_hi = np.concatenate(hi_vals)
        y_lo = max(0.0, float(np.floor(all_hi.min() - 1.5)))
        y_hi = min(100.5, float(np.ceil(all_hi.max() + 1.2)))
        axins.set_xlim(-4.45, 4.45)
        axins.set_ylim(y_lo, y_hi)
        axins.set_xticks([-4, -2, 0, 2, 4])
        axins.tick_params(labelsize=8.2)
        axins.set_title("High-SNR Zoom (-4 to +4 dB)", fontsize=8.6, pad=3)
        axins.grid(True, linestyle=":", alpha=0.75)

        fig.savefig(png_out, dpi=300)
        fig.savefig(pdf_out)
        plt.close(fig)

    print(
        f"\n=== Validation Summary ({args.ratio}, {args.expect_epoch}ep, Strong=[{s_min:.2f}, {s_max:.2f}], test_opened=False) ===",
        flush=True,
    )
    for r in records:
        m = r["res"]["ema"]
        ms = r["res"].get("student", {})
        stu_s = f"{ms['accuracy']*100:6.2f}%" if "accuracy" in ms else "  N/A "
        print(
            f"{r['arm']:<26} | EMA={m['accuracy']*100:6.2f}% | Stu={stu_s} | "
            f"Lo={m['low_accuracy']*100:5.2f}% | Mid={m['mid_accuracy']*100:5.2f}% | Hi={m['high_accuracy']*100:5.2f}% | "
            f"F1={m['macro_f1']*100:5.2f}% | NLL={m['nll']:.4f} | ECE={m['ece']:.4f}",
            flush=True,
        )
        snr_line = "  per-SNR: " + " ".join(f"{k}:{m['per_snr'][k]['accuracy']*100:5.2f}" for k in snr_keys)
        print(snr_line, flush=True)
        if r.get("traj"):
            t_str = " -> ".join(f"Ep{t['epoch']}(All={t['acc']:.2f},Lo={t['low']:.2f},Hi={t['high']:.2f})" for t in r["traj"])
            print(f"  traj   : {t_str}", flush=True)

    if paired:
        print("\n=== Paired McNemar (Validation 37,400 pulses) ===", flush=True)
        for k, v in paired.items():
            print(
                f"  {k}: dAll={v['delta_all_pp']:+.3f}pp | dLo={v['delta_low_pp']:+.3f}pp | "
                f"dHi={v['delta_high_pp']:+.3f}pp | a_only={v['a_only_correct']} vs b_only={v['b_only_correct']} | z={v['mcnemar_z']:.2f}",
                flush=True,
            )

    if drive_sync is not None:
        for p in (csv_out, json_out, png_out, pdf_out):
            _atomic_copy(p, drive_sync / p.name)
        print(f"Synced validation summary & SNR curve to {drive_sync}", flush=True)
    print(f"Saved curve: {png_out}", flush=True)


if __name__ == "__main__":
    main()
