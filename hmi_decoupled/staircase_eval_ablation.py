"""Unseen Test-Set Evaluator (37,400 pulses) for 1% 2x2 Ablation Study
on the Unified Pure 4-Term Staircase Protocol (`BS=256`, `38ep`, `aux=0.0`, zero adaptive noise).

Evaluates:
  - `w0_sup_1pct`          (M0: 1% Supervised Warm-up)
  - `ablation_1pct_m1_base`      (M1: Base Teacher-Student, OT=False, EGA=False)
  - `ablation_1pct_m2_hmiot`     (M2: + Dual-Scale Column-Relaxed OT, OT=True, EGA=False)
  - `ablation_1pct_m2b_only_ega` (M2': + Adaptive Relational Distillation w/o OT, OT=False, EGA=True)
  - `clean_1pct`                 (M3: Full Method, OT=True, EGA=True)

Strictly strips weights into unmodified vanilla `ThreeHeadModel` (`extra_infer_params = 0`),
computes paired McNemar statistics, and saves `test_eval_ablation_1pct.json` + `.csv`.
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

import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hmi_decoupled.data import read_mat_signals, resolve_data_dir, setup_cuda, sha
from hmi_decoupled.metrics import paired_mcnemar, rich_metrics
from hmi_decoupled.staircase_eval_test import ge_m6_acc, infer_vanilla_probs, per_snr_acc
from hmi_decoupled.staircase_experiment import strip_to_vanilla_decoupled
from hmi_decoupled.unified_config import MANIFEST_SHA, W0_SHAS
from hmi_decoupled.unified_experiment import resolve_w0_file


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", type=str, default=os.environ.get("PROJECT_ROOT", "."))
    ap.add_argument("--work-dir", type=str, default="/content/work_results/clean_staircase_38ep")
    ap.add_argument("--data-dir", type=str, default=None)
    ap.add_argument("--weights-dir", type=str, default=None)
    ap.add_argument("--drive-sync-dir", type=str, default=None)
    ap.add_argument("--expect-epoch", type=int, default=38)
    args = ap.parse_args()

    project_root = Path(args.project_root).resolve()
    work_root = Path(args.work_dir).resolve()
    drive_sync_dir = Path(args.drive_sync_dir).resolve() if args.drive_sync_dir else None
    data_path = resolve_data_dir(project_root, args.data_dir)

    setup_cuda()
    torch.backends.cudnn.deterministic = True
    manifest = json.loads((data_path / "manifest.json").read_text(encoding="utf-8-sig"))
    assert sha(data_path / "manifest.json") == MANIFEST_SHA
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

    # M0: w0_sup_1pct
    w0_p = resolve_w0_file(project_root, "1pct", args.weights_dir)
    assert sha(w0_p) == W0_SHAS["1pct"]
    qw0 = infer_vanilla_probs(torch.load(w0_p, map_location="cpu", weights_only=False)["model"], lambda s: dict(s), d.val)
    probs_ema["w0_sup_1pct"] = qw0
    per_snr_direct["w0_sup_1pct"] = per_snr_acc(qw0, d.truth, d.snr, levels)
    em0 = rich_metrics(d, qw0)
    em0["ge_m6_pct"] = ge_m6_acc(qw0, d.truth, d.snr)
    stages["w0_sup_1pct"] = dict(desc="M0: 1% 20ep Supervised Warm-up (w0)", ema=em0)

    arm_specs = (
        ("ablation_1pct_mt_orig_sym", "M1-Orig (Single-Head Sym): Single-Head Original Mean Teacher (pl=0, sym [0.05,0.15])"),
        ("ablation_1pct_mt_dual_sym", "M1-MT (Dual-Head Orig): Standard Dual-Head Original Mean Teacher (pl=0, sym [0.05,0.15])"),
        ("ablation_1pct_mt_dual_strong", "M1 (Strong-Weak MT): Dual-Head Mean Teacher under unified strong-weak views (L_sup+L_cons, pl=0)"),
        ("ablation_1pct_mt_orig_strong", "M1-Orig (Strong): Original Mean Teacher (L_sup+L_cons, pl=0, strong [0.40,0.55])"),
        ("ablation_1pct_m1_base", "M1-PL: Base Teacher-Student Self-Training (OT=x, EGA=x)"),
        ("ablation_1pct_m2b_ega_nopl", "M2' (+EGA only): Strong-Weak Mean Teacher + Adaptive Relational Distillation (OT=x, EGA=v, pl=0)"),
        ("ablation_1pct_m2b_only_ega", "M2'-PL: + Adaptive Relational Distillation Only with PL (OT=x, EGA=v)"),
        ("ablation_1pct_m2_hmiot", "M2: + Dual-Scale Column-Relaxed OT (OT=v, EGA=x)"),
        ("clean_1pct", "M3-Hard: Dual-Scale OT + Hard-Core EGA (clean_1pct)"),
        ("ablation_1pct_m3_clean_soft", "M3-Clean: Dual-Scale OT + Bounded Soft-Core EGA + Token Mask (OT=v, EGA=v)"),
        ("ablation_1pct_m3_adapt_soft", "M3-AdaptSoft: Dual-Scale OT (h80) + Dual-Adaptive Soft-Core EGA-KL (bounded z_m)"),
        ("ablation_1pct_m3_adapt_soft_g0", "M3-AdaptSoft with gamma_u fixed to zero (unlabeled target Q_u)"),
        ("ablation_1pct_m3_adapt_soft_g0_uonly", "Scheme C: M3-AdaptSoft (gamma_u=0) with unlabeled-only EGA distillation (labeled=0.0, unlabeled=0.1)"),
        ("ablation_1pct_m2_ot_clean", "M2-CleanOT: Pure Dual-Scale Column-Relaxed OT on h80 (OT=v, RD=x)"),
        ("ablation_1pct_m3_ot_clean_rd_anc", "M3-w15: Pure Dual-Scale OT + Unlabeled Anchor RD on f32 (w=0.15)"),
        ("ablation_1pct_m3_ot_clean_rd_anc_w35", "M3-w35: Pure Dual-Scale OT + Unlabeled Anchor RD on f32 (w=0.35)"),
        ("ablation_1pct_m3_ot_clean_rd_w35_balw", "M3-Full: Pure Dual-Scale OT + Anchor RD on f32 (w=0.35) + Decoupled Weak-View Marginal Alignment"),
    )
    for arm_tag, desc in arm_specs:
        arm_dir = work_root / arm_tag
        if not (arm_dir / "last.pt").exists() and drive_sync_dir and (drive_sync_dir / arm_tag / "last.pt").exists():
            arm_dir = drive_sync_dir / arm_tag
        cp = arm_dir / "last.pt"
        aud_p = arm_dir / "audit.json"
        if not cp.exists() or not aud_p.exists():
            continue
        aud = json.loads(aud_p.read_text(encoding="utf-8"))
        if aud.get("status") != "PASS" or aud.get("epoch") != args.expect_epoch:
            continue
        assert aud.get("extra_infer_params") == 0 and aud.get("max_prob_diff") == 0.0
        ck = torch.load(cp, map_location="cpu", weights_only=False)
        qt = infer_vanilla_probs(ck["teacher"], strip_to_vanilla_decoupled, d.val)
        qs = infer_vanilla_probs(ck["model"], strip_to_vanilla_decoupled, d.val)
        probs_ema[arm_tag] = qt
        per_snr_direct[arm_tag] = per_snr_acc(qt, d.truth, d.snr, levels)
        em = rich_metrics(d, qt)
        em["ge_m6_pct"] = ge_m6_acc(qt, d.truth, d.snr)
        sm = rich_metrics(d, qs)
        sm["ge_m6_pct"] = ge_m6_acc(qs, d.truth, d.snr)
        stages[arm_tag] = dict(desc=desc, ema=em, student=sm)

    paired = {}
    for a, b, key in (
        ("ablation_1pct_mt_orig_sym", "w0_sup_1pct", "mt_sym_minus_w0"),
        ("ablation_1pct_mt_dual_sym", "w0_sup_1pct", "mt_dual_minus_w0"),
        ("ablation_1pct_mt_dual_strong", "w0_sup_1pct", "mt_sw_minus_w0"),
        ("ablation_1pct_mt_dual_strong", "ablation_1pct_mt_dual_sym", "mt_sw_minus_mt_sym"),
        ("ablation_1pct_m2b_ega_nopl", "ablation_1pct_mt_dual_strong", "m2b_nopl_minus_mt_sw"),
        ("ablation_1pct_m2_hmiot", "ablation_1pct_mt_dual_strong", "m2_minus_mt_sw"),
        ("clean_1pct", "ablation_1pct_mt_dual_strong", "m3_minus_mt_sw"),
        ("ablation_1pct_m3_clean_soft", "ablation_1pct_mt_dual_strong", "m3clean_minus_mt_sw"),
        ("ablation_1pct_m3_clean_soft", "ablation_1pct_m2b_ega_nopl", "m3clean_minus_m2b_nopl"),
        ("ablation_1pct_m1_base", "ablation_1pct_mt_dual_strong", "m1pl_minus_mt_sw"),
        ("ablation_1pct_m1_base", "ablation_1pct_mt_dual_sym", "m1pl_minus_mt_dual"),
        ("ablation_1pct_m2_hmiot", "ablation_1pct_mt_dual_sym", "m2_minus_mt_dual"),
        ("clean_1pct", "ablation_1pct_mt_dual_sym", "m3_minus_mt_dual"),
        ("ablation_1pct_m3_clean_soft", "ablation_1pct_mt_dual_sym", "m3clean_minus_mt_dual"),
        ("ablation_1pct_mt_orig_strong", "w0_sup_1pct", "mt_str_minus_w0"),
        ("ablation_1pct_m1_base", "ablation_1pct_mt_orig_strong", "m1pl_minus_mt_str"),
        ("ablation_1pct_m2_hmiot", "ablation_1pct_mt_orig_sym", "m2_minus_mt_sym"),
        ("ablation_1pct_m2_hmiot", "ablation_1pct_mt_orig_strong", "m2_minus_mt_str"),
        ("ablation_1pct_m2_hmiot", "ablation_1pct_m1_base", "m2_minus_m1"),
        ("ablation_1pct_m2b_only_ega", "ablation_1pct_m1_base", "m2b_minus_m1"),
        ("ablation_1pct_m3_clean_soft", "ablation_1pct_m2_hmiot", "m3clean_minus_m2"),
        ("ablation_1pct_m3_clean_soft", "ablation_1pct_mt_orig_strong", "m3clean_minus_mt_str"),
        ("ablation_1pct_m3_clean_soft", "ablation_1pct_mt_orig_sym", "m3clean_minus_mt_sym"),
        ("ablation_1pct_m3_clean_soft", "ablation_1pct_m1_base", "m3clean_minus_m1"),
        ("clean_1pct", "ablation_1pct_m2_hmiot", "m3_minus_m2"),
        ("clean_1pct", "ablation_1pct_m1_base", "m3_minus_m1"),
        ("ablation_1pct_m3_adapt_soft", "w0_sup_1pct", "m3adapt_minus_w0"),
        ("ablation_1pct_m3_adapt_soft", "ablation_1pct_m1_base", "m3adapt_minus_m1"),
        ("ablation_1pct_m3_adapt_soft", "ablation_1pct_m2_hmiot", "m3adapt_minus_m2"),
        ("ablation_1pct_m3_adapt_soft", "clean_1pct", "m3adapt_minus_m3hard"),
        ("ablation_1pct_m3_adapt_soft", "ablation_1pct_mt_dual_sym", "m3adapt_minus_mt_dual"),
        ("ablation_1pct_m3_adapt_soft_g0", "ablation_1pct_m3_adapt_soft", "m3g0_minus_m3adapt"),
        ("ablation_1pct_m3_adapt_soft_g0", "ablation_1pct_m2_hmiot", "m3g0_minus_m2"),
        ("ablation_1pct_m3_adapt_soft_g0", "w0_sup_1pct", "m3g0_minus_w0"),
        ("ablation_1pct_m3_adapt_soft_g0_uonly", "ablation_1pct_m3_adapt_soft_g0", "m3g0_c_minus_m3g0"),
        ("ablation_1pct_m3_adapt_soft_g0_uonly", "ablation_1pct_m2_hmiot", "m3g0_c_minus_m2"),
        ("ablation_1pct_m3_adapt_soft_g0_uonly", "w0_sup_1pct", "m3g0_c_minus_w0"),
        ("ablation_1pct_m2_ot_clean", "w0_sup_1pct", "m2clean_minus_w0"),
        ("ablation_1pct_m3_ot_clean_rd_w35_balw", "w0_sup_1pct", "m3balw_minus_w0"),
        ("ablation_1pct_m3_ot_clean_rd_w35_balw", "ablation_1pct_m2_ot_clean", "m3balw_minus_m2clean"),
    ):
        if a in probs_ema and b in probs_ema:
            paired[key] = paired_mcnemar(probs_ema[a], probs_ema[b], d)

    out = dict(
        dataset="radar17_direct_m16_p4_v1",
        ratio="1pct",
        labeled_n=1122,
        test_n=len(te_ids),
        extra_infer_params=0,
        adaptive_noise_used=False,
        aux_branch_sup_weight=0.0,
        stages=stages,
        per_snr_direct=per_snr_direct,
        paired_mcnemar=paired,
    )
    out_json = work_root / "test_eval_ablation_1pct.json"
    out_json.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_out = work_root / "ablation_1pct_summary.csv"
    snr_keys = ["-16", "-14", "-12", "-10", "-8", "-6", "-4", "-2", "0", "2", "4"]
    with csv_out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stage", "desc", "all_pct", "high_pct", "mid_pct", "low_pct", "vlow_pct", "macro_f1_pct", "fsk2_hi", "fsk4_hi", "sfm_hi", "ece", "nll", "aurc"] + [f"snr_{k}" for k in snr_keys])
        for k, v in stages.items():
            m = v["ema"]
            w.writerow(
                [
                    k, v["desc"],
                    round(m["accuracy"] * 100, 2),
                    round(m["high_accuracy"] * 100, 2),
                    round(m["mid_accuracy"] * 100, 2),
                    round(m["low_accuracy"] * 100, 2),
                    round(m["very_low_accuracy"] * 100, 2),
                    round(m["macro_f1"] * 100, 2),
                    round(m["fsk2_hi"] * 100, 2),
                    round(m["fsk4_hi"] * 100, 2),
                    round(m["sfm_hi"] * 100, 2),
                    round(m["ece"], 4),
                    round(m["nll"], 4),
                    round(m["aurc_maxprob"], 4),
                ] + [per_snr_direct[k][s] for s in snr_keys]
            )

    print("\n=== 1% Ablation Unseen Test Summary (37,400 pulses, extra_infer_params=0) ===", flush=True)
    for k, v in stages.items():
        m = v["ema"]
        print(
            f"{k:<26} | All={m['accuracy']*100:6.2f}% | Hi={m['high_accuracy']*100:6.2f}% | "
            f"Lo={m['low_accuracy']*100:6.2f}% | VLo={m['very_low_accuracy']*100:6.2f}% | "
            f"F1={m['macro_f1']*100:6.2f}% | 2F={m['fsk2_hi']*100:5.1f}% | 4F={m['fsk4_hi']*100:5.1f}% | "
            f"ECE={m['ece']:.4f} | NLL={m['nll']:.4f}",
            flush=True,
        )
    print("\n=== Paired McNemar ===", flush=True)
    for k, v in paired.items():
        print(f"  {k:<16}: dAll={v['delta_all_pp']:+.3f}pp dHi={v['delta_high_pp']:+.3f}pp dLo={v['delta_low_pp']:+.3f}pp z={v['mcnemar_z']:.2f} chi2={v['mcnemar_chi2']:.2f}", flush=True)

    if drive_sync_dir is not None:
        drive_sync_dir.mkdir(parents=True, exist_ok=True)
        for p in (out_json, csv_out):
            tmp = drive_sync_dir / (p.name + ".tmp")
            shutil.copy2(p, tmp)
            os.replace(tmp, drive_sync_dir / p.name)
        print(f"Synced ablation outputs to {drive_sync_dir}", flush=True)


if __name__ == "__main__":
    main()
