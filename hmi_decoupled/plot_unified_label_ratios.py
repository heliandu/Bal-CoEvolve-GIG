"""Generate publication-ready Chinese 1% / 5% / 10% per-SNR accuracy curves
for the Unified Zero-Adaptive-Noise experiments (37,400 unseen test pulses).

Data sources (zero adaptive noise, fixed [0.40, 0.55] strong aug, extra_infer_params=0):
  - 1% (1,122 L): `1pct_m3_full` in test_eval_unified.json if present,
                  otherwise `m3_route1_cont` in test_eval_m3_m2.json (77.25%).
  - 5% (5,610 L): `5pct_m3_full_ep35` (81.34%) > `5pct_m3_full_ep30` (80.63%) > `5pct_m3_full` (81.68%).
  - 10% (11,220 L): `10pct_m3_full_cont30` (82.32%) > `10pct_m3_full_cont10` (82.13%) > `10pct_m3_full` (81.90%).

Outputs:
  - docs/figures/unified_no_adapt_label_ratio_curves.png (300 DPI opaque RGB PNG)
  - docs/figures/unified_no_adapt_label_ratio_curves.pdf (Vector PDF, Type 42 fonts)
  - results/hmi_unified_no_adapt_40ep/per_snr_unified_1_5_10pct.csv
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


def load_series_stages(json_unified: Path, json_1pct: Path) -> list[tuple[str, int, str, dict, str, str]]:
    unified = json.loads(json_unified.read_text(encoding="utf-8"))
    u_stages = unified["stages"]

    if "1pct_m3_full" in u_stages:
        key_1pct = "1pct_m3_full"
        m_1pct = u_stages[key_1pct]["ema"]
    else:
        d1 = json.loads(json_1pct.read_text(encoding="utf-8"))
        key_1pct = "m3_route1_cont"
        m_1pct = d1["stages"][key_1pct]["ema"]

    if "5pct_m3_full_ep35" in u_stages:
        key_5pct = "5pct_m3_full_ep35"
    elif "5pct_m3_full_ep30" in u_stages:
        key_5pct = "5pct_m3_full_ep30"
    else:
        key_5pct = "5pct_m3_full"
    m_5pct = u_stages[key_5pct]["ema"]
    if "10pct_m3_full_cont30" in u_stages:
        key_10pct = "10pct_m3_full_cont30"
    elif "10pct_m3_full_cont10" in u_stages:
        key_10pct = "10pct_m3_full_cont10"
    else:
        key_10pct = "10pct_m3_full"
    m_10pct = u_stages[key_10pct]["ema"]

    return [
        ("1% 标注", 1122, key_1pct, m_1pct, "#0072B2", "^"),
        ("5% 标注", 5610, key_5pct, m_5pct, "#D55E00", "s"),
        ("10% 标注", 11220, key_10pct, m_10pct, "#009E73", "o"),
    ]


def build_figure(
    json_unified: Path,
    json_1pct: Path,
    png_out: Path,
    pdf_out: Path,
    csv_out: Path,
) -> None:
    series_spec = load_series_stages(json_unified, json_1pct)
    snr_keys = ["-16", "-14", "-12", "-10", "-8", "-6", "-4", "-2", "0", "2", "4"]
    snrs = np.array([int(k) for k in snr_keys], dtype=np.int32)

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
        for label, n_lbl, sk, m, _, _ in series_spec:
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

        for label, _, _, m_ssl, col, mk in series_spec:
            y_snr = np.array([m_ssl["per_snr"][k]["accuracy"] * 100 for k in snr_keys])
            ax.plot(
                snrs,
                y_snr,
                color=col,
                linestyle="-",
                linewidth=2.1,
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
            handlelength=2.3,
            frameon=True,
            facecolor="white",
            framealpha=0.96,
            edgecolor="#CCCCCC",
        )

        # Inset zoom on -4 .. +4 dB in the open lower-right area
        axins = ax.inset_axes([0.45, 0.10, 0.51, 0.46])
        zoom_mask = (snrs >= -4) & (snrs <= 4)
        for _, _, _, m_ssl, col, mk in series_spec:
            y_snr = np.array([m_ssl["per_snr"][k]["accuracy"] * 100 for k in snr_keys])
            axins.plot(
                snrs[zoom_mask],
                y_snr[zoom_mask],
                color=col,
                linestyle="-",
                linewidth=1.8,
                marker=mk,
                markersize=4.8,
            )
        axins.set_xlim(-4.45, 4.45)
        axins.set_ylim(92.6, 100.4)
        axins.set_xticks([-4, -2, 0, 2, 4])
        axins.set_yticks([93, 94, 95, 96, 97, 98, 99, 100])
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
        "--json-unified",
        type=Path,
        default=repo_root / "results" / "hmi_unified_no_adapt_40ep" / "test_eval_unified.json",
    )
    ap.add_argument(
        "--json-1pct",
        type=Path,
        default=Path(r"E:\第三章\experiments\direct_1pct_hmi_decoupled_m3_m2_v1\results\test_eval_m3_m2.json"),
    )
    ap.add_argument(
        "--png",
        type=Path,
        default=repo_root / "docs" / "figures" / "unified_no_adapt_label_ratio_curves.png",
    )
    ap.add_argument(
        "--pdf",
        type=Path,
        default=repo_root / "docs" / "figures" / "unified_no_adapt_label_ratio_curves.pdf",
    )
    ap.add_argument(
        "--csv",
        type=Path,
        default=repo_root / "results" / "hmi_unified_no_adapt_40ep" / "per_snr_unified_1_5_10pct.csv",
    )
    args = ap.parse_args()
    build_figure(args.json_unified, args.json_1pct, args.png, args.pdf, args.csv)
    print(f"Saved PNG: {args.png}")
    print(f"Saved PDF: {args.pdf}")
    print(f"Saved CSV: {args.csv}")


if __name__ == "__main__":
    main()
