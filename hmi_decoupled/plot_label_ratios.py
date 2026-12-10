"""Generate clean single-panel per-SNR semi-supervised accuracy curves across
1%, 5%, and 10% labeled ratios from audited unseen test-set evaluation JSON.

Outputs:
  - docs/figures/label_ratio_accuracy_curves.png (300 DPI opaque RGB PNG)
  - docs/figures/label_ratio_accuracy_curves.pdf (Vector PDF with embedded TrueType Type 42 fonts)
  - results/hmi_decoupled_ratios_40ep/per_snr_1_5_10pct.csv (Exact underlying data table)
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


def build_figure(json_path: Path, png_out: Path, pdf_out: Path, csv_out: Path) -> None:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    stages = data["stages"]

    snr_keys = ["-16", "-14", "-12", "-10", "-8", "-6", "-4", "-2", "0", "2", "4"]
    snrs = np.array([int(k) for k in snr_keys], dtype=np.int32)

    arm_10_ssl = "scheme_a_10pct_probed_swa" if "scheme_a_10pct_probed_swa" in stages else "scheme_a_10pct"
    series_spec = [
        ("1% 标注", 1122, "ssl_1pct", "#0072B2", "^"),
        ("5% 标注", 5610, "scheme_a_5pct", "#D55E00", "s"),
        ("10% 标注", 11220, arm_10_ssl, "#009E73", "o"),
    ]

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
        for label, n_lbl, ssl_k, _, _ in series_spec:
            m = stages[ssl_k]["ema"]
            writer.writerow(
                [
                    label,
                    ssl_k,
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
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"],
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

        for label, _, ssl_k, col, mk in series_spec:
            m_ssl = stages[ssl_k]["ema"]
            y_snr = np.array([m_ssl["per_snr"][k]["accuracy"] * 100 for k in snr_keys])
            ax.plot(
                snrs,
                y_snr,
                color=col,
                linestyle="--",
                linewidth=2.0,
                marker=mk,
                markersize=6.2,
                label=label,
                zorder=4,
            )

        ax.set_xlim(-16.7, 4.7)
        ax.set_ylim(20.0, 103.0)
        ax.set_xticks(snrs)
        ax.set_yticks(np.arange(20, 101, 10))
        ax.tick_params(axis="both", labelsize=9.8)
        ax.set_xlabel("信噪比 SNR (dB)", fontsize=11.0)
        ax.set_ylabel("识别准确率 (%)", fontsize=11.0)
        ax.grid(True, linestyle="--", alpha=0.75)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(
            loc="upper left",
            fontsize=10.0,
            handlelength=2.6,
            frameon=True,
            facecolor="white",
            framealpha=0.96,
            edgecolor="#CCCCCC",
        )

        # Inset zoom on -12 .. -6 dB in the open lower-right area
        axins = ax.inset_axes([0.45, 0.10, 0.51, 0.44])
        zoom_mask = (snrs >= -12) & (snrs <= -6)
        for _, _, ssl_k, col, mk in series_spec:
            m_ssl = stages[ssl_k]["ema"]
            y_snr = np.array([m_ssl["per_snr"][k]["accuracy"] * 100 for k in snr_keys])
            axins.plot(
                snrs[zoom_mask],
                y_snr[zoom_mask],
                color=col,
                linestyle="--",
                linewidth=1.75,
                marker=mk,
                markersize=5.0,
            )
        axins.set_xlim(-12.35, -5.65)
        axins.set_ylim(63.2, 99.6)
        axins.set_xticks([-12, -10, -8, -6])
        axins.set_yticks([65, 70, 75, 80, 85, 90, 95, 100])
        axins.tick_params(labelsize=8.2)
        axins.grid(True, linestyle=":", alpha=0.75)

        png_out.parent.mkdir(parents=True, exist_ok=True)
        pdf_out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png_out, dpi=300, facecolor="white")
        fig.savefig(pdf_out, facecolor="white")
        plt.close(fig)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--json",
        type=Path,
        default=repo_root / "results" / "hmi_decoupled_ratios_40ep" / "test_eval_1_5_10pct.json",
    )
    ap.add_argument(
        "--png",
        type=Path,
        default=repo_root / "docs" / "figures" / "label_ratio_accuracy_curves.png",
    )
    ap.add_argument(
        "--pdf",
        type=Path,
        default=repo_root / "docs" / "figures" / "label_ratio_accuracy_curves.pdf",
    )
    ap.add_argument(
        "--csv",
        type=Path,
        default=repo_root / "results" / "hmi_decoupled_ratios_40ep" / "per_snr_1_5_10pct.csv",
    )
    args = ap.parse_args()
    build_figure(args.json, args.png, args.pdf, args.csv)
    print(f"Saved PNG: {args.png}")
    print(f"Saved PDF: {args.pdf}")
    print(f"Saved CSV: {args.csv}")


if __name__ == "__main__":
    main()
