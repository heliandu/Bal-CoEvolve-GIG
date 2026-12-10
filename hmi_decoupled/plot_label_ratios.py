"""Generate publication-ready accuracy curves across 1%, 5%, and 10% labeled ratios
from audited unseen test-set evaluation JSON (37,400 pulses, 3,400 per SNR level).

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
        ("1%", 1.0, 1122, "w0_sup_1pct", "ssl_1pct", "#0072B2", "^"),
        ("5%", 5.0, 5610, "w0_sup_5pct", "scheme_a_5pct", "#D55E00", "s"),
        ("10%", 10.0, 11220, "w0_sup_10pct", arm_10_ssl, "#009E73", "o"),
    ]

    # Export underlying exact CSV table for provenance and accessibility
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    with csv_out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "ratio",
                "method",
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
        for label, _, n_lbl, w0_k, ssl_k, _, _ in series_spec:
            for mtype, key in (("Sup-Only (w0)", w0_k), ("Ours (HMI-OT + EGA-KL)", ssl_k)):
                m = stages[key]["ema"]
                writer.writerow(
                    [
                        label,
                        mtype,
                        key,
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
        "axes.linewidth": 0.9,
        "grid.color": "#D9D9D9",
        "grid.linewidth": 0.6,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }

    with mpl.rc_context(rc):
        fig, (ax1, ax2) = plt.subplots(
            1,
            2,
            figsize=(13.2, 5.4),
            gridspec_kw={"width_ratios": [1.0, 1.32]},
            layout="constrained",
        )

        # ------------------------------------------------------------------
        # Panel (a): Accuracy vs. Labeled Ratio (1%, 5%, 10% on true linear x-scale)
        # ------------------------------------------------------------------
        ratios_x = np.array([s[1] for s in series_spec], dtype=np.float64)
        sup_all = np.array([stages[s[3]]["ema"]["accuracy"] * 100 for s in series_spec])
        ssl_all = np.array([stages[s[4]]["ema"]["accuracy"] * 100 for s in series_spec])
        ssl_hi = np.array([stages[s[4]]["ema"]["high_accuracy"] * 100 for s in series_spec])
        ssl_mid = np.array([stages[s[4]]["ema"]["mid_accuracy"] * 100 for s in series_spec])
        ssl_lo = np.array([stages[s[4]]["ema"]["low_accuracy"] * 100 for s in series_spec])

        ax1.fill_between(ratios_x, sup_all, ssl_all, color="#009E73", alpha=0.08, zorder=1)

        ax1.plot(
            ratios_x,
            ssl_hi,
            color="#009E73",
            linestyle="-.",
            linewidth=1.7,
            marker="s",
            markersize=6.0,
            label="本文半监督 — 高信噪比 (0 ~ +4 dB)",
            zorder=4,
        )
        ax1.plot(
            ratios_x,
            ssl_mid,
            color="#0072B2",
            linestyle=":",
            linewidth=1.8,
            marker="^",
            markersize=6.2,
            label="本文半监督 — 中信噪比 (-6 ~ -2 dB)",
            zorder=4,
        )
        ax1.plot(
            ratios_x,
            ssl_all,
            color="#B22222",
            linestyle="-",
            linewidth=2.6,
            marker="o",
            markersize=7.8,
            label="本文半监督 — 全频段总精度 (-16 ~ +4 dB)",
            zorder=6,
        )
        ax1.plot(
            ratios_x,
            ssl_lo,
            color="#D55E00",
            linestyle="-.",
            linewidth=1.7,
            marker="v",
            markersize=6.2,
            label="本文半监督 — 低信噪比 (≤ -8 dB)",
            zorder=4,
        )
        ax1.plot(
            ratios_x,
            sup_all,
            color="#555555",
            linestyle="--",
            linewidth=2.0,
            marker="o",
            markersize=6.8,
            markerfacecolor="white",
            markeredgewidth=1.6,
            label="有监督基线 (w0) — 全频段总精度",
            zorder=5,
        )

        # Direct value annotations on All-SNR SSL & Sup-Only + gain arrows
        ssl_offsets = [(0, 8), (0, 8), (-6, 8)]
        sup_offsets = [(4, -15), (0, -16), (-26, 4)]
        for idx, (rx, y_ssl, y_sup) in enumerate(zip(ratios_x, ssl_all, sup_all)):
            ax1.annotate(
                f"{y_ssl:.2f}%",
                xy=(rx, y_ssl),
                xytext=ssl_offsets[idx],
                textcoords="offset points",
                ha="center",
                fontsize=9.5,
                fontweight="bold",
                color="#8B0000",
            )
            ax1.annotate(
                f"{y_sup:.2f}%",
                xy=(rx, y_sup),
                xytext=sup_offsets[idx],
                textcoords="offset points",
                ha="center",
                fontsize=9.0,
                color="#333333",
            )
            gain = y_ssl - y_sup
            ymid = 0.5 * (y_ssl + y_sup)
            x_shift = 0.42 if idx == 0 else (0.38 if idx == 1 else -0.45)
            ha_g = "left" if idx < 2 else "right"
            ax1.annotate(
                "",
                xy=(rx, y_ssl - 1.0),
                xytext=(rx, y_sup + 1.0),
                arrowprops=dict(arrowstyle="<->", color="#2E7D32", lw=1.15, shrinkA=0, shrinkB=0),
                zorder=3,
            )
            ax1.text(
                rx + x_shift,
                ymid + (1.8 if idx == 0 else 0.0),
                f"+{gain:.2f} pp",
                fontsize=8.6,
                fontweight="bold",
                color="#1B5E20",
                ha=ha_g,
                va="center",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#A5D6A7", alpha=0.92, lw=0.7),
            )

        # Subtle High-SNR point labels placed cleanly above markers
        for rx_h, yh in zip(ratios_x, ssl_hi):
            ax1.annotate(
                f"{yh:.2f}%",
                xy=(rx_h, yh),
                xytext=(0, 6),
                textcoords="offset points",
                ha="center",
                fontsize=8.3,
                color="#00695C",
            )

        ax1.set_xlim(0.1, 10.9)
        ax1.set_ylim(40.0, 104.5)
        ax1.set_xticks([1.0, 5.0, 10.0])
        ax1.set_xticklabels(["1%\n(1,122 脉冲)", "5%\n(5,610 脉冲)", "10%\n(11,220 脉冲)"], fontsize=9.5)
        ax1.set_xlabel("有标签样本比例（总训练脉冲 N = 112,200，严格嵌套划分）", fontsize=10.2)
        ax1.set_ylabel("未见测试集识别准确率 (%)", fontsize=10.5)
        ax1.set_title("(a) 不同标注比例下的总体与分频段识别准确率", fontsize=11.2, fontweight="bold", pad=8)
        ax1.grid(True, linestyle="--", alpha=0.7)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        ax1.legend(
            loc="lower right",
            fontsize=8.1,
            ncol=1,
            labelspacing=0.32,
            frameon=True,
            facecolor="white",
            framealpha=0.96,
            edgecolor="#CCCCCC",
        )

        # ------------------------------------------------------------------
        # Panel (b): Per-SNR Accuracy Curves (-16 dB .. +4 dB) across 1%, 5%, 10%
        # ------------------------------------------------------------------
        # Plot in reverse order (10%, 5%, 1%) so legend reads top-down matching curve height
        for label, _, _, w0_k, ssl_k, col, mk in reversed(series_spec):
            m_ssl = stages[ssl_k]["ema"]
            y_snr_ssl = np.array([m_ssl["per_snr"][k]["accuracy"] * 100 for k in snr_keys])
            ax2.plot(
                snrs,
                y_snr_ssl,
                color=col,
                linestyle="-",
                linewidth=2.2,
                marker=mk,
                markersize=6.2,
                label=f"{label} 本文半监督 ({m_ssl['accuracy']*100:.2f}%)",
                zorder=5,
            )

        for label, _, _, w0_k, _, col, mk in reversed(series_spec):
            m_w0 = stages[w0_k]["ema"]
            y_snr_w0 = np.array([m_w0["per_snr"][k]["accuracy"] * 100 for k in snr_keys])
            ax2.plot(
                snrs,
                y_snr_w0,
                color=col,
                linestyle="--",
                linewidth=1.55,
                marker=mk,
                markersize=5.5,
                markerfacecolor="white",
                markeredgewidth=1.4,
                alpha=0.88,
                label=f"{label} 有监督 w0 ({m_w0['accuracy']*100:.2f}%)",
                zorder=3,
            )

        ax2.set_xlim(-17.1, 4.6)
        ax2.set_ylim(5.0, 104.5)
        ax2.set_xticks(snrs)
        ax2.set_yticks(np.arange(10, 101, 10))
        ax2.set_xlabel("信噪比 SNR (dB)（每信噪比点 n = 3,400 测试脉冲，共 37,400 脉冲）", fontsize=10.2)
        ax2.set_ylabel("识别准确率 (%)", fontsize=10.5)
        ax2.set_title("(b) 不同标注比例下的逐信噪比识别准确率曲线", fontsize=11.2, fontweight="bold", pad=8)
        ax2.grid(True, linestyle="--", alpha=0.7)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        ax2.legend(
            loc="upper left",
            fontsize=7.9,
            handlelength=2.1,
            labelspacing=0.32,
            borderpad=0.4,
            frameon=True,
            facecolor="white",
            framealpha=0.96,
            edgecolor="#CCCCCC",
        )

        # Inset magnification on -8 .. +4 dB (90.5% .. 100.3%) placed in empty lower-right region
        axins = ax2.inset_axes([0.46, 0.08, 0.50, 0.37])
        zoom_mask = snrs >= -8
        for label, _, _, _, ssl_k, col, mk in reversed(series_spec):
            m_ssl = stages[ssl_k]["ema"]
            y_snr_ssl = np.array([m_ssl["per_snr"][k]["accuracy"] * 100 for k in snr_keys])
            axins.plot(
                snrs[zoom_mask],
                y_snr_ssl[zoom_mask],
                color=col,
                linestyle="-",
                linewidth=1.9,
                marker=mk,
                markersize=5.0,
            )
        axins.set_xlim(-8.4, 4.4)
        axins.set_ylim(90.8, 100.2)
        axins.set_xticks([-8, -6, -4, -2, 0, 2, 4])
        axins.set_yticks([92, 94, 96, 98, 100])
        axins.tick_params(labelsize=7.8)
        axins.grid(True, linestyle=":", alpha=0.75)
        axins.set_title("-8 ~ +4 dB 局部放大 (%)", fontsize=8.3, pad=3)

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
