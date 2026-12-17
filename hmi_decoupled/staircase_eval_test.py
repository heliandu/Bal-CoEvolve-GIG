"""Unseen Test-Set Evaluator (37,400 pulses) and Per-SNR Three-Line Curve Plotter
for Step-1 Unified Pure 4-Term Staircase Calibration (`clean_1pct`, `clean_5pct`, `clean_10pct`).

100% aligned with `direct_unified_clean_staircase_v1/eval_test_staircase.py`:
  - Strictly strips `metric_proj` & `consistency` head into unmodified vanilla `ThreeHeadModel`
    (`extra_infer_params = 0`, `strict=True`).
  - Evaluates `clean_1pct`, `clean_5pct`, `clean_10pct`, and `w0_sup_{1pct,5pct,10pct}` against
    Chapter 3 100% Full-Supervised reference (`82.60%`).
  - Computes paired McNemar (`5pct_minus_1pct`, `10pct_minus_5pct`) and exports
    `test_eval_staircase.json`, `per_snr_staircase_1_5_10pct.csv`, and `.png`/`.pdf` curves.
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

import matplotlib as mpl
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hmi_decoupled.data import EVAL_BATCH, read_mat_signals, resolve_data_dir, setup_cuda, sha
from hmi_decoupled.metrics import paired_mcnemar, rich_metrics
from hmi_decoupled.models import ThreeHeadModel
from hmi_decoupled.staircase_experiment import strip_to_vanilla_decoupled
from hmi_decoupled.unified_config import BASE_SEED, MANIFEST_SHA, W0_SHAS
from hmi_decoupled.unified_experiment import forward_vanilla, resolve_w0_file

CHAP3_FULL_SUP_100PCT = dict(
    all=82.60,
    lo=62.68,
    hi=99.59,
    f1=82.53,
    nll=0.5301,
    per_snr={
        "-16": 24.44, "-14": 43.85, "-12": 64.74, "-10": 84.71, "-8": 95.65,
        "-6": 98.06, "-4": 99.06, "-2": 99.29, "0": 99.44, "2": 99.76, "4": 99.56,
    },
)


@torch.inference_mode()
def infer_vanilla_probs(state_dict: dict, strip_fn, x_test: torch.Tensor) -> np.ndarray:
    net = ThreeHeadModel(BASE_SEED).cuda()
    net.load_state_dict(strip_fn(state_dict), strict=True)
    net.eval()
    probs = []
    for start in range(0, len(x_test), EVAL_BATCH):
        logits = forward_vanilla(net, x_test[start : start + EVAL_BATCH])["fusion"]
        probs.append(logits.float().softmax(dim=1).cpu().numpy())
    del net
    return np.concatenate(probs, axis=0)


def per_snr_acc(probs: np.ndarray, truth: np.ndarray, snr: np.ndarray, levels) -> dict:
    pred = probs.argmax(axis=1)
    return {str(int(s)): round(float((pred[snr == s] == truth[snr == s]).mean()) * 100, 2) for s in levels}


def ge_m6_acc(probs: np.ndarray, truth: np.ndarray, snr: np.ndarray) -> float:
    pred = probs.argmax(axis=1)
    m = snr >= -6
    return round(float((pred[m] == truth[m]).mean()) * 100, 2)


def pick_cjk_font() -> str | None:
    preferred = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "Noto Sans SC",
        "WenQuanYi Micro Hei",
        "WenQuanYi Zen Hei",
        "Source Han Sans SC",
        "PingFang SC",
    ]
    installed = {f.name for f in fm.fontManager.ttflist}
    for name in preferred:
        if name in installed:
            return name
    return None


def build_staircase_figure(stages: dict, png_out: Path, pdf_out: Path, csv_out: Path) -> None:
    snr_keys = ["-16", "-14", "-12", "-10", "-8", "-6", "-4", "-2", "0", "2", "4"]
    snrs = np.array([int(k) for k in snr_keys], dtype=np.int32)
    cjk = pick_cjk_font()
    if cjk:
        all_specs = [
            ("1% 标注", 1122, "clean_1pct", "#0072B2", "^"),
            ("2.5% 标注", 2805, "clean_2p5pct", "#CC79A7", "D"),
            ("5% 标注", 5610, "clean_5pct", "#D55E00", "s"),
            ("10% 标注", 11220, "clean_10pct", "#009E73", "o"),
        ]
        xlabel, ylabel = "信噪比 SNR (dB)", "识别准确率 (%)"
        font_list = [cjk, "DejaVu Sans"]
    else:
        all_specs = [
            ("1% Labeled", 1122, "clean_1pct", "#0072B2", "^"),
            ("2.5% Labeled", 2805, "clean_2p5pct", "#CC79A7", "D"),
            ("5% Labeled", 5610, "clean_5pct", "#D55E00", "s"),
            ("10% Labeled", 11220, "clean_10pct", "#009E73", "o"),
        ]
        xlabel, ylabel = "SNR (dB)", "Recognition Accuracy (%)"
        font_list = ["DejaVu Sans", "Arial"]

    series_spec = [sp for sp in all_specs if sp[2] in stages]
    if not series_spec:
        return

    csv_out.parent.mkdir(parents=True, exist_ok=True)
    with csv_out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "legend_label", "stage_key", "labeled_pulses", "test_all_pct",
                "high_0_to_4dB_pct", "mid_m6_to_m2dB_pct", "low_le_m8dB_pct",
                "vlow_le_m10dB_pct", "macro_f1_pct", "ece", "nll", "aurc",
            ] + [f"snr_{k}dB_pct" for k in snr_keys]
        )
        for label, n_lbl, sk, _, _ in series_spec:
            m = stages[sk]["ema"]
            writer.writerow(
                [
                    label, sk, n_lbl,
                    round(m["accuracy"] * 100, 4),
                    round(m["high_accuracy"] * 100, 4),
                    round(m["mid_accuracy"] * 100, 4),
                    round(m["low_accuracy"] * 100, 4),
                    round(m["very_low_accuracy"] * 100, 4),
                    round(m["macro_f1"] * 100, 4),
                    round(m["ece"], 6),
                    round(m["nll"], 6),
                    round(m["aurc_maxprob"], 6),
                ] + [round(m["per_snr"][k]["accuracy"] * 100, 4) for k in snr_keys]
            )

    rc = {
        "font.sans-serif": font_list,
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
    with mpl.rc_context(rc):
        fig, ax = plt.subplots(figsize=(6.8, 4.7), layout="constrained")
        for label, _, sk, col, mk in series_spec:
            m = stages[sk]["ema"]
            y_snr = np.array([m["per_snr"][k]["accuracy"] * 100 for k in snr_keys])
            ax.plot(snrs, y_snr, color=col, linestyle="-", linewidth=2.1, marker=mk, markersize=6.2, label=label, zorder=4)

        ax.set_xlim(-16.7, 4.7)
        ax.set_ylim(20.0, 103.0)
        ax.set_xticks(snrs)
        ax.set_yticks(np.arange(20, 101, 10))
        ax.tick_params(axis="both", labelsize=9.8)
        ax.set_xlabel(xlabel, fontsize=11.0)
        ax.set_ylabel(ylabel, fontsize=11.0)
        ax.grid(True, linestyle="--", alpha=0.75)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="upper left", fontsize=10.0, handlelength=2.3, frameon=True, facecolor="white", framealpha=0.96, edgecolor="#CCCCCC")

        axins = ax.inset_axes([0.45, 0.10, 0.51, 0.45])
        zoom_mask = (snrs >= -12) & (snrs <= -6)
        z_vals = []
        for _, _, sk, col, mk in series_spec:
            m = stages[sk]["ema"]
            y_snr = np.array([m["per_snr"][k]["accuracy"] * 100 for k in snr_keys])
            z_vals.append(y_snr[zoom_mask])
            axins.plot(snrs[zoom_mask], y_snr[zoom_mask], color=col, linestyle="-", linewidth=1.8, marker=mk, markersize=5.0)
        z_min = max(45.0, float(np.floor(np.min(z_vals) / 5.0) * 5.0) - 2.0)
        z_max = min(100.5, float(np.ceil(np.max(z_vals) / 5.0) * 5.0) + 2.0)
        axins.set_xlim(-12.35, -5.65)
        axins.set_ylim(z_min, z_max)
        axins.set_xticks([-12, -10, -8, -6])
        axins.tick_params(labelsize=8.2)
        axins.grid(True, linestyle=":", alpha=0.75)

        png_out.parent.mkdir(parents=True, exist_ok=True)
        pdf_out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png_out, dpi=300, facecolor="white")
        fig.savefig(pdf_out, facecolor="white")
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", type=str, default=os.environ.get("PROJECT_ROOT", "."))
    ap.add_argument("--work-dir", type=str, default=None)
    ap.add_argument("--data-dir", type=str, default=None)
    ap.add_argument("--weights-dir", type=str, default=None)
    ap.add_argument("--drive-sync-dir", type=str, default=None)
    ap.add_argument("--expect-epoch", type=int, default=38)
    args = ap.parse_args()

    project_root = Path(args.project_root).resolve()
    work_root = Path(args.work_dir).resolve() if args.work_dir else (project_root / "work_results" / "clean_staircase_38ep")
    drive_sync_dir = Path(args.drive_sync_dir).resolve() if args.drive_sync_dir else None
    data_path = resolve_data_dir(project_root, args.data_dir)

    setup_cuda()
    torch.backends.cudnn.deterministic = True
    manifest_path = data_path / "manifest.json"
    assert sha(manifest_path) == MANIFEST_SHA
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    names, levels = manifest["config"]["classes"], manifest["config"]["snrs_db"]
    for fname in ("Signal_test.mat", "Metadata_test.npz"):
        assert sha(data_path / fname) == manifest["files"][fname]["sha256"], fname

    with np.load(data_path / "Metadata_test.npz", allow_pickle=False) as f:
        te_ids, te_y, te_snr = [f[k].ravel().copy() for k in ("sample_id", "Label", "Snr")]
    d = SimpleNamespace(
        names=names,
        levels=levels,
        nv=len(te_ids),
        val_ids=te_ids,
        truth=te_y.astype(np.int64),
        snr=te_snr,
        val=read_mat_signals(data_path, "test", len(te_ids)).cuda(),
    )

    probs_ema, stages, per_snr_direct = {}, {}, {}

    for ratio in ("1pct", "2p5pct", "5pct", "10pct"):
        arm = f"clean_{ratio}"
        arm_dir = work_root / arm
        if not (arm_dir / "last.pt").exists() and drive_sync_dir and (drive_sync_dir / arm / "last.pt").exists():
            arm_dir = drive_sync_dir / arm
        cp = arm_dir / "last.pt"
        aud_p = arm_dir / "audit.json"
        if not cp.exists():
            continue
        assert aud_p.exists(), f"Missing replay audit for {arm}: {aud_p}"
        aud = json.loads(aud_p.read_text(encoding="utf-8"))
        assert aud.get("status") == "PASS" and aud.get("extra_infer_params") == 0 and aud.get("max_prob_diff") == 0.0
        assert aud.get("epoch") == args.expect_epoch, f"Expected epoch {args.expect_epoch} for {arm}, got {aud.get('epoch')}"
        ck = torch.load(cp, map_location="cpu", weights_only=False)
        qt = infer_vanilla_probs(ck["teacher"], strip_to_vanilla_decoupled, d.val)
        qs = infer_vanilla_probs(ck["model"], strip_to_vanilla_decoupled, d.val)
        probs_ema[arm] = qt
        per_snr_direct[arm] = per_snr_acc(qt, d.truth, d.snr, levels)
        em = rich_metrics(d, qt)
        em["ge_m6_pct"] = ge_m6_acc(qt, d.truth, d.snr)
        sm = rich_metrics(d, qs)
        sm["ge_m6_pct"] = ge_m6_acc(qs, d.truth, d.snr)
        stages[arm] = dict(desc=f"{ratio} Unified Pure 4-Term M3 ({args.expect_epoch}ep)", ema=em, student=sm)

    for ratio in ("1pct", "2p5pct", "5pct", "10pct"):
        try:
            if ratio == "2p5pct":
                w0_p = work_root / "w0_sup_2p5pct" / "initialization_w0_2p5pct.pt"
                if not w0_p.exists() and drive_sync_dir:
                    w0_p = drive_sync_dir / "w0_sup_2p5pct" / "initialization_w0_2p5pct.pt"
                if not w0_p.exists():
                    continue
            else:
                w0_p = resolve_w0_file(project_root, ratio, args.weights_dir)
                assert sha(w0_p) == W0_SHAS[ratio]
            qw = infer_vanilla_probs(torch.load(w0_p, map_location="cpu", weights_only=False)["model"], lambda s: dict(s), d.val)
            k = f"w0_sup_{ratio}"
            probs_ema[k] = qw
            per_snr_direct[k] = per_snr_acc(qw, d.truth, d.snr, levels)
            em = rich_metrics(d, qw)
            em["ge_m6_pct"] = ge_m6_acc(qw, d.truth, d.snr)
            stages[k] = dict(desc=f"{ratio} 20ep Supervised Warm-up w0", ema=em)
        except FileNotFoundError:
            pass

    paired = {}
    for a, b, key in (
        ("clean_2p5pct", "clean_1pct", "2p5pct_minus_1pct"),
        ("clean_5pct", "clean_2p5pct", "5pct_minus_2p5pct"),
        ("clean_10pct", "clean_2p5pct", "10pct_minus_2p5pct"),
        ("clean_5pct", "clean_1pct", "5pct_minus_1pct"),
        ("clean_10pct", "clean_5pct", "10pct_minus_5pct"),
        ("clean_10pct", "clean_1pct", "10pct_minus_1pct"),
        ("clean_1pct", "w0_sup_1pct", "1pct_minus_w0"),
        ("clean_2p5pct", "w0_sup_2p5pct", "2p5pct_minus_w0"),
        ("clean_5pct", "w0_sup_5pct", "5pct_minus_w0"),
        ("clean_10pct", "w0_sup_10pct", "10pct_minus_w0"),
    ):
        if a in probs_ema and b in probs_ema:
            paired[key] = paired_mcnemar(probs_ema[a], probs_ema[b], d)

    snr_vs_100 = {}
    if "clean_10pct" in per_snr_direct:
        snr_vs_100 = {
            s: round(per_snr_direct["clean_10pct"][s] - CHAP3_FULL_SUP_100PCT["per_snr"][s], 2)
            for s in CHAP3_FULL_SUP_100PCT["per_snr"]
        }

    out = dict(
        dataset="radar17_direct_m16_p4_v1",
        test_n=len(te_ids),
        extra_infer_params=0,
        adaptive_noise_used=False,
        aux_branch_sup_weight=0.0,
        cutout_used=False,
        chap3_full_supervised_100pct=CHAP3_FULL_SUP_100PCT,
        clean_10pct_minus_100pct_per_snr_pp=snr_vs_100,
        stages=stages,
        per_snr_direct=per_snr_direct,
        paired_mcnemar=paired,
    )
    out_json = work_root / "test_eval_staircase.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    png_out = work_root / "staircase_label_ratio_accuracy_curves.png"
    pdf_out = work_root / "staircase_label_ratio_accuracy_curves.pdf"
    csv_out = work_root / "per_snr_staircase_1_5_10pct.csv"
    build_staircase_figure(stages, png_out, pdf_out, csv_out)

    print(json.dumps({
        k: dict(
            all=round(v["ema"]["accuracy"] * 100, 2),
            lo=round(v["ema"]["low_accuracy"] * 100, 2),
            ge_m6=v["ema"]["ge_m6_pct"],
            hi=round(v["ema"]["high_accuracy"] * 100, 2),
            ece=round(v["ema"]["ece"], 4),
            per_snr=per_snr_direct[k],
        )
        for k, v in stages.items()
    }, indent=2, ensure_ascii=False), flush=True)

    if drive_sync_dir is not None:
        drive_sync_dir.mkdir(parents=True, exist_ok=True)
        for p in (out_json, png_out, pdf_out, csv_out):
            if p.exists():
                tmp = drive_sync_dir / (p.name + ".tmp")
                shutil.copy2(p, tmp)
                os.replace(tmp, drive_sync_dir / p.name)
        print(f"Synced test outputs to {drive_sync_dir}", flush=True)


if __name__ == "__main__":
    main()
