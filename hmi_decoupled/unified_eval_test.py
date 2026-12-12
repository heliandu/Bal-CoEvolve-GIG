"""Stage 4 One-Shot Unseen Test-Set Evaluator (37,400 pulses) and Solid-Line
Per-SNR Accuracy Curve Plotter for the Unified No-Adaptive-Noise Suite.

Evaluates all audited models (`extra_infer_params = 0` via strict=True reload into
unmodified vanilla single-head `ThreeHeadModel`):
  - w0_sup_1pct, w0_sup_5pct, w0_sup_10pct
  - s1_teacher_cls (M1 baseline, if weights/s1_teacher_cls_last.pt exists)
  - 1pct_m2_hmi_only (M2), 1pct_m3_full (M3), 5pct_m3_full, 10pct_m3_full
Computes paired McNemar statistics and generates `.png`, `.pdf`, `.csv`, and `.json`.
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
from hmi_decoupled.unified_config import BASE_SEED, MANIFEST_SHA, S1_M1_SHA, W0_SHAS
from hmi_decoupled.unified_core import strip_to_vanilla_decoupled
from hmi_decoupled.unified_experiment import forward_vanilla, resolve_w0_file


@torch.inference_mode()
def infer_vanilla_probs(state_dict: dict, x_test: torch.Tensor) -> np.ndarray:
    net = ThreeHeadModel(BASE_SEED).cuda()
    net.load_state_dict(strip_to_vanilla_decoupled(state_dict), strict=True)
    net.eval()
    probs = []
    for start in range(0, len(x_test), EVAL_BATCH):
        logits = forward_vanilla(net, x_test[start : start + EVAL_BATCH])["fusion"]
        probs.append(logits.float().softmax(dim=1).cpu().numpy())
    del net
    return np.concatenate(probs, axis=0)


def resolve_s1_m1_file(project_root: Path, weights_dir: str | None = None) -> Path | None:
    candidates = []
    if weights_dir:
        candidates.append(Path(weights_dir).resolve() / "s1_teacher_cls_last.pt")
    candidates.append(project_root / "weights" / "s1_teacher_cls_last.pt")
    for cand in candidates:
        if cand.exists():
            return cand
    return None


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


def build_ratio_figure(stages: dict, png_out: Path, pdf_out: Path, csv_out: Path) -> None:
    snr_keys = ["-16", "-14", "-12", "-10", "-8", "-6", "-4", "-2", "0", "2", "4"]
    snrs = np.array([int(k) for k in snr_keys], dtype=np.int32)
    cjk_font = pick_cjk_font()
    if cjk_font:
        all_specs = [
            ("1% 标注", 1122, "1pct_m3_full", "#0072B2", "^"),
            ("5% 标注", 5610, "5pct_m3_full", "#D55E00", "s"),
            ("10% 标注", 11220, "10pct_m3_full", "#009E73", "o"),
        ]
        xlabel, ylabel = "信噪比 SNR (dB)", "识别准确率 (%)"
        font_list = [cjk_font, "DejaVu Sans"]
    else:
        all_specs = [
            ("1% Labeled", 1122, "1pct_m3_full", "#0072B2", "^"),
            ("5% Labeled", 5610, "5pct_m3_full", "#D55E00", "s"),
            ("10% Labeled", 11220, "10pct_m3_full", "#009E73", "o"),
        ]
        xlabel, ylabel = "SNR (dB)", "Recognition Accuracy (%)"
        font_list = ["DejaVu Sans", "Arial"]

    series_spec = [spec for spec in all_specs if spec[2] in stages]
    if not series_spec:
        print("Skipping label-ratio curve plot; no audited M3 stages present.", flush=True)
        return

    csv_out.parent.mkdir(parents=True, exist_ok=True)
    with csv_out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "legend_label",
                "stage_key",
                "labeled_pulses",
                "test_all_pct",
                "high_0_to_4dB_pct",
                "mid_m6_to_m2dB_pct",
                "low_le_m8dB_pct",
                "vlow_le_m10dB_pct",
                "macro_f1_pct",
                "ece",
                "nll",
                "aurc",
            ]
            + [f"snr_{k}dB_pct" for k in snr_keys]
        )
        for label, n_lbl, sk, _, _ in series_spec:
            m = stages[sk]["ema"]
            writer.writerow(
                [
                    label,
                    sk,
                    n_lbl,
                    round(m["accuracy"] * 100, 4),
                    round(m["high_accuracy"] * 100, 4),
                    round(m["mid_accuracy"] * 100, 4),
                    round(m["low_accuracy"] * 100, 4),
                    round(m["very_low_accuracy"] * 100, 4),
                    round(m["macro_f1"] * 100, 4),
                    round(m["ece"], 6),
                    round(m["nll"], 6),
                    round(m["aurc_maxprob"], 6),
                ]
                + [round(m["per_snr"][k]["accuracy"] * 100, 4) for k in snr_keys]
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
            m_ssl = stages[sk]["ema"]
            y_snr = np.array([m_ssl["per_snr"][k]["accuracy"] * 100 for k in snr_keys])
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

        axins = ax.inset_axes([0.45, 0.10, 0.51, 0.44])
        zoom_mask = (snrs >= -12) & (snrs <= -6)
        zoom_vals = []
        for _, _, sk, col, mk in series_spec:
            m_ssl = stages[sk]["ema"]
            y_snr = np.array([m_ssl["per_snr"][k]["accuracy"] * 100 for k in snr_keys])
            zoom_vals.append(y_snr[zoom_mask])
            axins.plot(snrs[zoom_mask], y_snr[zoom_mask], color=col, linestyle="-", linewidth=1.8, marker=mk, markersize=5.0)
        z_min = max(45.0, float(np.floor(np.min(zoom_vals) / 5.0) * 5.0) - 2.0)
        z_max = min(100.5, float(np.ceil(np.max(zoom_vals) / 5.0) * 5.0) + 2.0)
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
    print(f"Saved PNG: {png_out}", flush=True)
    print(f"Saved PDF: {pdf_out}", flush=True)
    print(f"Saved CSV: {csv_out}", flush=True)


def print_summary_table(stages: dict) -> None:
    print("\n=== Unseen Test Set Summary (37,400 pulses, extra_infer_params=0) ===", flush=True)
    hdr = f"{'Stage':<20} | {'All%':>6} | {'High%':>6} | {'Mid%':>6} | {'Low%':>6} | {'VLow%':>6} | {'F1%':>6} | {'ECE':>6} | {'NLL':>6}"
    print(hdr)
    print("-" * len(hdr))
    for k, v in stages.items():
        m = v["ema"]
        print(
            f"{k:<20} | {m['accuracy']*100:6.2f} | {m['high_accuracy']*100:6.2f} | "
            f"{m['mid_accuracy']*100:6.2f} | {m['low_accuracy']*100:6.2f} | "
            f"{m['very_low_accuracy']*100:6.2f} | {m['macro_f1']*100:6.2f} | "
            f"{m['ece']:6.4f} | {m['nll']:6.4f}"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", type=str, default=os.environ.get("PROJECT_ROOT", "."))
    ap.add_argument("--work-dir", type=str, default=None)
    ap.add_argument("--data-dir", type=str, default=None)
    ap.add_argument("--weights-dir", type=str, default=None)
    ap.add_argument("--drive-sync-dir", type=str, default=None)
    ap.add_argument("--allow-epoch", type=int, default=40)
    args = ap.parse_args()

    project_root = Path(args.project_root).resolve()
    work_root = Path(args.work_dir).resolve() if args.work_dir else (project_root / "work_results" / "unified_40ep")
    drive_sync_dir = Path(args.drive_sync_dir).resolve() if args.drive_sync_dir else None
    data_path = resolve_data_dir(project_root, args.data_dir)
    setup_cuda()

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

    probs_ema, stages = {}, {}

    for ratio in ("1pct", "5pct", "10pct"):
        try:
            w0_p = resolve_w0_file(project_root, ratio, args.weights_dir)
            assert sha(w0_p) == W0_SHAS[ratio]
            qw = infer_vanilla_probs(torch.load(w0_p, map_location="cpu", weights_only=False)["model"], d.val)
            k = f"w0_sup_{ratio}"
            probs_ema[k] = qw
            stages[k] = dict(desc=f"{ratio} 20ep Supervised Warm-up (w0)", ema=rich_metrics(d, qw))
        except FileNotFoundError:
            pass

    s1_p = resolve_s1_m1_file(project_root, args.weights_dir)
    if s1_p is not None:
        assert sha(s1_p) == S1_M1_SHA, f"S1 M1 SHA mismatch: {sha(s1_p)}"
        ck_s1 = torch.load(s1_p, map_location="cpu", weights_only=False)
        qt_s1 = infer_vanilla_probs(ck_s1["teacher"], d.val)
        qs_s1 = infer_vanilla_probs(ck_s1["model"], d.val)
        probs_ema["s1_teacher_cls"] = qt_s1
        stages["s1_teacher_cls"] = dict(desc="M1: 1% Base Teacher-Student Classifier (40ep)", ema=rich_metrics(d, qt_s1), student=rich_metrics(d, qs_s1))

    run_specs = (
        ("1pct_m2_hmi_only", args.allow_epoch),
        ("1pct_m3_full", args.allow_epoch),
        ("5pct_m3_full", args.allow_epoch),
        ("10pct_m3_full", args.allow_epoch),
        ("10pct_m3_full_cont10", 50),
        ("10pct_m3_full_cont30", 70),
    )
    for run_tag, exp_ep in run_specs:
        run_dir = work_root / run_tag
        if not (run_dir / "last.pt").exists() and drive_sync_dir and (drive_sync_dir / run_tag / "last.pt").exists():
            run_dir = drive_sync_dir / run_tag
        ck_p = run_dir / "last.pt"
        aud_p = run_dir / "audit.json"
        if not ck_p.exists():
            continue
        assert aud_p.exists(), f"Missing replay audit for {run_tag}: {aud_p}"
        aud = json.loads(aud_p.read_text(encoding="utf-8"))
        assert aud.get("status") == "PASS" and aud.get("extra_infer_params") == 0 and aud.get("max_prob_diff") == 0.0
        assert aud.get("epoch", 0) == exp_ep, f"Expected epoch {exp_ep} in {aud_p}, got {aud.get('epoch')}"
        ck = torch.load(ck_p, map_location="cpu", weights_only=False)
        qt = infer_vanilla_probs(ck["teacher"], d.val)
        qs = infer_vanilla_probs(ck["model"], d.val)
        probs_ema[run_tag] = qt
        stages[run_tag] = dict(
            desc=f"Unified No-Adapt {run_tag} (epoch {exp_ep})",
            ema=rich_metrics(d, qt),
            student=rich_metrics(d, qs),
        )

    paired = {}
    pairs = (
        ("1pct_m2_hmi_only", "s1_teacher_cls"),
        ("1pct_m3_full", "1pct_m2_hmi_only"),
        ("1pct_m3_full", "s1_teacher_cls"),
        ("1pct_m3_full", "w0_sup_1pct"),
        ("5pct_m3_full", "w0_sup_5pct"),
        ("10pct_m3_full", "w0_sup_10pct"),
        ("10pct_m3_full_cont10", "w0_sup_10pct"),
        ("10pct_m3_full_cont10", "10pct_m3_full"),
        ("10pct_m3_full_cont10", "5pct_m3_full"),
        ("10pct_m3_full_cont30", "w0_sup_10pct"),
        ("10pct_m3_full_cont30", "10pct_m3_full_cont10"),
        ("10pct_m3_full_cont30", "10pct_m3_full"),
        ("10pct_m3_full_cont30", "5pct_m3_full"),
        ("5pct_m3_full", "1pct_m3_full"),
        ("10pct_m3_full", "5pct_m3_full"),
        ("10pct_m3_full", "1pct_m3_full"),
    )
    for a, b in pairs:
        if a in probs_ema and b in probs_ema:
            paired[f"{a}_minus_{b}"] = paired_mcnemar(probs_ema[a], probs_ema[b], d)

    out = dict(
        dataset="radar17_direct_m16_p4_v1",
        test_n=len(te_ids),
        w0_shas=W0_SHAS,
        adaptive_noise_used=False,
        extra_infer_params=0,
        stages=stages,
        paired_mcnemar=paired,
    )
    out_json = work_root / "test_eval_unified.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out_json}", flush=True)

    png_out = work_root / "unified_label_ratio_accuracy_curves.png"
    pdf_out = work_root / "unified_label_ratio_accuracy_curves.pdf"
    csv_out = work_root / "per_snr_unified_1_5_10pct.csv"
    build_ratio_figure(stages, png_out, pdf_out, csv_out)
    print_summary_table(stages)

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
