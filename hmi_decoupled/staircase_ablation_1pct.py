"""1% Label-Budget 2x2 Ablation Runner on the Unified Pure 4-Term Staircase Protocol
(`BS=256`, `38 epochs x 525 steps`, `aux_branch_sup_weight = 0.0`, zero adaptive noise).

Compares against the already-audited `clean_1pct` (M3 full: Dual-Scale Column-Relaxed OT +
Adaptive Relational Distillation) and `w0_sup_1pct` (M0) on identical `split_1pct.npz` & `w0`:
  - `m1_base`      : Base Teacher-Student classification self-training (OT=False, EGA=False)
  - `m2_hmiot`     : + Dual-Scale Column-Relaxed OT only on native h80 (OT=True, EGA=False)
  - `m2b_only_ega` : + Adaptive Relational Distillation only w/o Dual-Scale OT (OT=False, EGA=True)
  - (M3 full = `clean_1pct`, already completed & audited PASS)

Strictly enforces zero extra inference parameters (`extra_infer_params = 0`, `max_prob_diff == 0.0`)
via bit-exact `strict=True` reload into unmodified vanilla single-head `ThreeHeadModel`.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hmi_decoupled.data import (
    GpuStrictBatchAdapter,
    augment_radar,
    resolve_data_dir,
    restore_rng,
    rng_state,
    save_pt,
    setup_cuda,
    sha,
)
from hmi_decoupled.clean_ot import CleanDualScaleOTBank, check_clean_ot
from hmi_decoupled.cross_domain_distill import check_cross_domain_distill, cross_domain_submanifold_distill_loss
from hmi_decoupled.cross_space_rd import (
    CleanOTWithCrossSpaceQueue,
    check_cross_space_rd,
    cross_space_relational_distill_loss,
)
from hmi_decoupled.f32_relational import CleanOTWithF32Anchors, check_f32_relational, f32_adaptive_relational_loss
from hmi_decoupled.manifold_extrap import check_manifold_extrap, dual_domain_manifold_extrap_loss
from hmi_decoupled.manifold_supcon import check_manifold_supcon, consensus_cross_view_supcon_loss
from hmi_decoupled.models import ThreeHeadModel, tfi
from hmi_decoupled.ot_contrast import check_ot_contrast, ot_contrast_loss
from hmi_decoupled.ot_mixup import check_ot_mixup, ot_manifold_mixup_loss
from hmi_decoupled.soft_ot_contrast import (
    CleanOTWithSoftContrastQueue,
    check_soft_ot_contrast,
    soft_ot_contrastive_loss,
)
from hmi_decoupled.staircase_core import (
    SingleSpaceHMIOTBank,
    adaptive_soft_core_ega_kl_loss,
    balanced_single_space_ega_kl_loss,
    build_residual_mlp_projector,
    norm_entropy,
    run_unit_tests,
)
from hmi_decoupled.staircase_experiment import (
    CLEAN_STAIR_CFG,
    _init_base_mean_teacher,
    apply_batch_size_scaling,
    build_ratio_data,
    emit,
    ensure_w0_for_ratio,
    load_base_tensors,
    make_equal_step_batches,
    save_json,
    schedule_lr,
    strip_to_vanilla_decoupled,
    sync_from_drive,
    sync_to_drive,
    update_ema_with_bn,
    verify_nested_splits,
    within_class_mean1_probe_weights,
)
from hmi_decoupled.metrics import rich_metrics
from hmi_decoupled.data import EVAL_BATCH
from hmi_decoupled.unified_config import BASE_SEED, NUM_CLASSES, SPLIT_SHAS, W0_SHAS
from hmi_decoupled.unified_core import apply_bounded_residual, soft_core_ega_kl_loss
from hmi_decoupled.unified_experiment import forward_vanilla, resolve_w0_file

C = NUM_CLASSES

ABLATION_ARMS = {
    "mt_orig_sym": dict(
        use_ot=False,
        use_ega=False,
        use_proj=False,
        use_pl=False,
        single_head_cons=True,
        sym_weak_u=True,
        feat_key="h80",
        desc="M1-Orig (Single-Head Sym): Original Mean Teacher (L_sup + L_cons only, pl=0, single-head MSE, sym [0.05, 0.15])",
    ),
    "mt_dual_sym": dict(
        use_ot=False,
        use_ega=False,
        use_proj=False,
        use_pl=False,
        single_head_cons=False,
        sym_weak_u=True,
        feat_key="h80",
        desc="M1-MT (Dual-Head Orig): Standard Dual-Head Original Mean Teacher (L_sup + L_cons only, pl=0, dual-head MSE, sym [0.05, 0.15])",
    ),
    "mt_dual_strong": dict(
        use_ot=False,
        use_ega=False,
        use_proj=False,
        use_pl=False,
        single_head_cons=False,
        sym_weak_u=False,
        feat_key="h80",
        desc="M1 (Strong-Weak MT): Dual-Head Mean Teacher under unified strong-weak views (L_sup + L_cons, pl=0, strong [0.40, 0.55])",
    ),
    "mt_orig_strong": dict(
        use_ot=False,
        use_ega=False,
        use_proj=False,
        use_pl=False,
        single_head_cons=True,
        sym_weak_u=False,
        feat_key="h80",
        desc="M1-Orig (Strong): Original Mean Teacher (L_sup + L_cons only, pl=0, single-head MSE, strong [0.40, 0.55])",
    ),
    "m1_base": dict(
        use_ot=False,
        use_ega=False,
        use_proj=False,
        use_pl=True,
        single_head_cons=False,
        sym_weak_u=False,
        feat_key="h80",
        desc="M1-PL: Base Teacher-Student self-training (L_sup + L_cons + L_pl, fixed [0.40, 0.55], no OT/EGA)",
    ),
    "m2_hmiot": dict(
        use_ot=True,
        use_ega=False,
        use_proj=False,
        use_pl=True,
        single_head_cons=False,
        sym_weak_u=False,
        feat_key="h80",
        desc="M2: + Dual-Scale Column-Relaxed OT on native h80 (q_star & pi, probe w_sup, no EGA/proj)",
    ),
    "m2b_only_ega": dict(
        use_ot=False,
        use_ega=True,
        use_proj=True,
        use_pl=True,
        single_head_cons=False,
        sym_weak_u=False,
        feat_key="z_m",
        desc="M2': + Adaptive Relational Distillation & residual projector w/o Dual-Scale OT",
    ),
    "m2b_ega_nopl": dict(
        use_ot=False,
        use_ega=True,
        use_proj=True,
        use_pl=False,
        single_head_cons=False,
        sym_weak_u=False,
        soft_core_ega=True,
        bounded_proj=True,
        max_delta_ratio=0.25,
        token_drop_p=0.25,
        ega_weight_override=0.20,
        core_blend=0.75,
        feat_key="z_m",
        desc="M2' (+EGA only): Strong-Weak Mean Teacher + Adaptive Relational Distillation (L_sup + L_cons + L_ega, OT=x, pl=0)",
    ),
    "m3_clean_soft": dict(
        use_ot=True,
        use_ega=True,
        use_proj=True,
        use_pl=True,
        single_head_cons=False,
        sym_weak_u=False,
        soft_core_ega=True,
        bounded_proj=True,
        max_delta_ratio=0.25,
        token_drop_p=0.25,
        ega_weight_override=0.20,
        core_blend=0.75,
        feat_key="z_m",
        desc="M3-Clean: Dual-Scale OT (clean q_star/pi) + Bounded-Residual Soft-Core EGA-KL + Token Mask",
    ),
    "m3_adapt_soft": dict(
        use_ot=True,
        use_ega=True,
        use_proj=True,
        use_pl=True,
        single_head_cons=False,
        sym_weak_u=False,
        adaptive_soft_core_ega=True,
        bounded_proj=True,
        max_delta_ratio=0.25,
        token_drop_p=0.20,
        ega_weight_override=0.20,
        feat_key="h80",
        rel_feat_key="z_m",
        desc="M3-AdaptSoft: Dual-Scale OT on h80 (clean q_star/pi) + Dual-Adaptive Soft-Core EGA-KL on bounded z_m",
    ),
}

ABLATION_ARMS["m3_adapt_soft_g0"] = {
    **ABLATION_ARMS["m3_adapt_soft"],
    "zero_gamma_u": True,
    "desc": "M3-AdaptSoft with gamma_u fixed to zero (unlabeled target Q_u)",
}

ABLATION_ARMS["m3_adapt_soft_g0_uonly"] = {
    **ABLATION_ARMS["m3_adapt_soft_g0"],
    "ega_labeled_share": 0.0,
    "ega_unlabeled_share": 0.5,
    "desc": "Scheme C: M3-AdaptSoft (gamma_u=0) with unlabeled-only EGA distillation (labeled=0.0, unlabeled=0.1)",
}

# Both arms keep the M2 feature path, augmentations and sampling stream.
# The fourth loss replaces the original relation KL. Only the positive set changes.
for _mode in ("single", "multi"):
    ABLATION_ARMS[f"m3_ot_{_mode}"] = {
        **ABLATION_ARMS["m2_hmiot"],
        "use_ega": True,
        "use_proj": True,
        "bounded_proj": True,
        "max_delta_ratio": 0.25,
        "rel_feat_key": "z_m",
        "token_drop_p": 0.0,
        "contrast": dict(multi=_mode == "multi", tail_mass=0.05, margin=0.5, top_k=3),
        "desc": f"M3 OT contrast ({_mode} positive), unlabeled queries only",
    }

ABLATION_ARMS["m3_ot_mixup"] = {
    **ABLATION_ARMS["m2_hmiot"],
    "use_ega": True,
    "use_proj": False,
    "ega_weight_override": 0.35,
    "mixup": dict(guided=True, explore=0.10, partner_power=2.0),
    "desc": "M3-OT-MixUp: Dual-Scale OT on h80 + OT-Guided Confusable-Boundary Manifold MixUp (0 extra params)",
}

ABLATION_ARMS["m3_ot_mixup_v2"] = {
    **ABLATION_ARMS["m2_hmiot"],
    "use_ega": True,
    "use_proj": False,
    "ega_weight_override": 0.20,
    "mixup": dict(guided=True, explore=0.10, partner_power=2.0, class_balanced_partner=True, lam_min=0.75),
    "desc": "M3-OT-MixUp-v2: Dual-Scale OT on h80 + Hierarchical Class-Balanced Local-Boundary MixUp (lam in [0.75,1], w=0.20)",
}

ABLATION_ARMS["m3_rand_mixup"] = {
    **ABLATION_ARMS["m3_ot_mixup"],
    "mixup": dict(guided=False, explore=0.10, partner_power=2.0),
    "desc": "M3-Rand-MixUp: Dual-Scale OT on h80 + Uniform Cross-Class Manifold MixUp ablation control",
}

ABLATION_ARMS["m2_ot_clean"] = {
    **ABLATION_ARMS["m2_hmiot"],
    "clean_ot": True,
    "use_probe_sup_weight": False,
    "desc": "M2-CleanOT: Pure Dual-Scale Column-Relaxed OT on h80 (equal-weight L_sup, tau_sem=0, no legacy post-proc)",
}

ABLATION_ARMS["m3_ot_clean_mixup_v2"] = {
    **ABLATION_ARMS["m2_ot_clean"],
    "use_ega": True,
    "use_proj": False,
    "ega_weight_override": 0.20,
    "mixup": dict(guided=True, explore=0.10, partner_power=2.0, class_balanced_partner=True, lam_min=0.75),
    "desc": "M3-CleanOT-MixUp-v2: Pure Dual-Scale OT on h80 + Hierarchical Class-Balanced Local-Boundary MixUp",
}

ABLATION_ARMS["m3_ot_clean_mde"] = {
    **ABLATION_ARMS["m2_ot_clean"],
    "use_ega": True,
    "use_proj": False,
    "ega_weight_override": 0.50,
    "mde": dict(eta_max=2.0),
    "desc": "M3-CleanOT-MDE: Pure Dual-Scale OT on h80 + Dual-Domain Feature-Manifold Noise-Drift Extrapolation (eta_max=2.0, w=0.50)",
}

ABLATION_ARMS["m3_ot_clean_mde_deep"] = {
    **ABLATION_ARMS["m2_ot_clean"],
    "use_ega": True,
    "use_proj": False,
    "ega_weight_override": 0.35,
    "mde": dict(eta_max=3.0),
    "desc": "M3-CleanOT-MDE-Deep: Pure Dual-Scale OT on h80 + Dual-Domain Feature-Manifold Noise-Drift Extrapolation (eta_max=3.0, w=0.35)",
}

ABLATION_ARMS["m3_ot_clean_cd"] = {
    **ABLATION_ARMS["m2_ot_clean"],
    "use_ega": True,
    "use_proj": False,
    "ega_weight_override": 0.35,
    "cd": dict(),
    "desc": "M3-CleanOT-CD: Pure Dual-Scale OT on h80 + Cross-Domain Sub-Manifold Distillation (w=0.35, 0 extra params)",
}

ABLATION_ARMS["m3_ot_clean_cd_u"] = {
    **ABLATION_ARMS["m2_ot_clean"],
    "use_ega": True,
    "use_proj": False,
    "ega_weight_override": 0.30,
    "cd": dict(unlabeled_only=True, other_keep=0.25),
    "desc": "M3-CleanOT-CD-U: Pure Dual-Scale OT on h80 + Unlabeled Asymmetric Cross-Domain Masked Distillation (keep=0.25, w=0.30)",
}

ABLATION_ARMS["m3_ot_clean_supcon"] = {
    **ABLATION_ARMS["m2_ot_clean"],
    "use_ega": True,
    "use_proj": False,
    "ega_weight_override": 0.08,
    "supcon": dict(temp=0.15),
    "desc": "M3-CleanOT-SupCon: Pure Dual-Scale OT on h80 + Consensus Cross-View Spherical Contrastive Learning on f32 (tau=0.15, w=0.08)",
}

ABLATION_ARMS["m3_ot_clean_supcon_g"] = {
    **ABLATION_ARMS["m2_ot_clean"],
    "use_ega": True,
    "use_proj": False,
    "ega_weight_override": 0.03,
    "supcon": dict(temp=0.20),
    "desc": "M3-CleanOT-SupCon-Gentle: Pure Dual-Scale OT on h80 + Consensus Cross-View Spherical Contrastive Learning on f32 (tau=0.20, w=0.03)",
}

ABLATION_ARMS["m3_ot_clean_rd_anc"] = {
    **ABLATION_ARMS["m2_ot_clean"],
    "use_ega": True,
    "use_proj": False,
    "ega_weight_override": 0.15,
    "rd_f32": dict(mode="anchor", temp=0.12),
    "desc": "M3-CleanOT-RD-Anchor: Pure Dual-Scale OT on h80 + Unlabeled Anchor-Level Adaptive Relational Distillation on f32 (Q_u -> f32, tau=0.12, w=0.15)",
}

ABLATION_ARMS["m3_ot_clean_rd_anc_t08"] = {
    **ABLATION_ARMS["m3_ot_clean_rd_anc"],
    "ega_weight_override": 0.15,
    "rd_f32": dict(mode="anchor", temp=0.08),
    "desc": "M3-CleanOT-RD-Anchor-T08: Matched OT temperature tau=0.08, w=0.15 (Q_u -> f32, zero masking)",
}

ABLATION_ARMS["m3_ot_clean_rd_anc_w25"] = {
    **ABLATION_ARMS["m3_ot_clean_rd_anc"],
    "ega_weight_override": 0.25,
    "rd_f32": dict(mode="anchor", temp=0.12),
    "desc": "M3-CleanOT-RD-Anchor-W25: Stronger weight w=0.25, tau=0.12 (Q_u -> f32, zero masking)",
}

ABLATION_ARMS["m3_ot_clean_rd_anc_w35"] = {
    **ABLATION_ARMS["m3_ot_clean_rd_anc"],
    "ega_weight_override": 0.35,
    "rd_f32": dict(mode="anchor", temp=0.12),
    "desc": "M3-CleanOT-RD-Anchor-W35: Balanced-share pure Anchor Relational Distillation on f32 (Q_u -> f32, pi_u, tau=0.12, w=0.35)",
}

ABLATION_ARMS["m3_ot_clean_rd_rms_w40"] = {
    **ABLATION_ARMS["m3_ot_clean_rd_anc"],
    "ega_weight_override": 0.40,
    "rd_f32": dict(mode="anchor", temp=0.12, norm_mode="batch_rms"),
    "desc": "M3-CleanOT-RD-RMS-W40: Norm-Preserving Batch-RMS Anchor Relational Distillation on f32 (Q_u -> f32/rms, pi_u, tau=0.12, w=0.40)",
}

ABLATION_ARMS["m3_ot_clean_rd_logot_w45"] = {
    **ABLATION_ARMS["m3_ot_clean_rd_anc"],
    "ega_weight_override": 4.5,
    "rd_f32": dict(mode="log_ot_mse", temp=0.08),
    "desc": "M3-CleanOT-RD-LogOT-W45: Centered Log-OT Potential Relational Isometry on f32 (mean((S_bar - T_g*logQ_bar)^2), pi_u, T_g=0.08, w=4.5)",
}

ABLATION_ARMS["m3_ot_clean_rd_anc_t15_w48"] = {
    **ABLATION_ARMS["m3_ot_clean_rd_anc"],
    "ega_weight_override": 0.48,
    "rd_f32": dict(mode="anchor", temp=0.12, target_temp=1.5),
    "desc": "M3-CleanOT-RD-Anchor-T15-W48: Temperature-Matched Dark-Knowledge Anchor Relational Distillation on f32 (Q_u^(1/1.5) -> f32, tau_eff=0.12=tau_s, pi_u, w=0.48)",
}

ABLATION_ARMS["m3_ot_clean_rd_anc_w35_bal"] = {
    **ABLATION_ARMS["m3_ot_clean_rd_anc"],
    "ega_weight_override": 0.35,
    "rd_f32": dict(mode="anchor", temp=0.12, marg_beta=4.5, marg_alpha=0.05),
    "desc": "M3-CleanOT-RD-Anchor-W35-Bal: Dual-Scale Anchor Relational Distillation on f32 + EMA-Smoothed Class-Marginal Alignment on classifier (Q_u -> f32, pi_u, w=0.35, beta_eff=1.575)",
}

ABLATION_ARMS["m3_ot_clean_rd_w35_balw"] = {
    **ABLATION_ARMS["m3_ot_clean_rd_anc"],
    "ega_weight_override": 0.35,
    "rd_f32": dict(mode="anchor", temp=0.12, marg_beta=3.5, marg_alpha=0.05, marg_weak_f32=True),
    "desc": "M3-CleanOT-RD-Anchor-W35-BalW: Pure Anchor Relational Distillation on f32 (Q_u -> f32, pi_u, w=0.35) + Decoupled Weak-View Marginal Alignment on classifier (out_t.f32 -> classifier, beta_eff=1.225)",
}

ABLATION_ARMS["m3_ot_clean_rd_anc_w50"] = {
    **ABLATION_ARMS["m3_ot_clean_rd_anc"],
    "ega_weight_override": 0.50,
    "rd_f32": dict(mode="anchor", temp=0.12),
    "desc": "M3-CleanOT-RD-Anchor-W50: Pure Anchor Relational Distillation on f32 (Q_u -> f32, pi_u, tau=0.12, w=0.50)",
}

ABLATION_ARMS["m3_ot_clean_rd_sym_w35"] = {
    **ABLATION_ARMS["m3_ot_clean_rd_anc"],
    "ega_weight_override": 0.35,
    "rd_f32": dict(mode="anchor", temp=0.12, symmetric=True),
    "desc": "M3-CleanOT-RD-Sym-W35: Symmetric Bidirectional OT Relational Distillation on f32 (0.5*row + 0.5*col of Q_u, pi_u, tau=0.12, w=0.35)",
}

ABLATION_ARMS["m3_ot_clean_rd_anc_pi2_w65"] = {
    **ABLATION_ARMS["m3_ot_clean_rd_anc"],
    "ega_weight_override": 0.65,
    "rd_f32": dict(mode="anchor", temp=0.12, gate="pi2"),
    "desc": "M3-CleanOT-RD-Anchor-Pi2-W65: Quadratic-reliability pure Anchor Relational Distillation on f32 (Q_u -> f32, pi_u^2, tau=0.12, w=0.65)",
}

ABLATION_ARMS["m3_ot_clean_rd_anc_pi2_cos"] = {
    **ABLATION_ARMS["m3_ot_clean_rd_anc"],
    "ega_weight_override": 0.65,
    "ega_weight_min": 0.30,
    "rd_f32": dict(mode="anchor", temp=0.12, gate="pi2"),
    "desc": "M3-CleanOT-RD-Anchor-Pi2-Cos: Cosine-annealed quadratic-reliability pure Anchor Relational Distillation on f32 (Q_u -> f32, pi_u^2, tau=0.12, w: 0.65->0.30)",
}

ABLATION_ARMS["m3_ot_clean_csrd"] = {
    **ABLATION_ARMS["m2_ot_clean"],
    "use_ega": True,
    "use_proj": False,
    "ega_weight_override": 0.25,
    "csrd": dict(temp_t=0.07, temp_s=0.12, queue_size=2048),
    "desc": "M3-CleanOT-CSRD: Pure Dual-Scale OT on h80 + Cross-Space Relational Contrastive Distillation (h80 -> f32, queue=2048, tau_t=0.07, tau_s=0.12, w=0.25)",
}

ABLATION_ARMS["m3_ot_clean_csrd_w40"] = {
    **ABLATION_ARMS["m3_ot_clean_csrd"],
    "ega_weight_override": 0.40,
    "desc": "M3-CleanOT-CSRD-W40: Cross-Space Relational Contrastive Distillation (h80 -> f32, queue=2048, tau_t=0.07, tau_s=0.12, w=0.40)",
}

ABLATION_ARMS["m3_ot_clean_csrd_t08"] = {
    **ABLATION_ARMS["m3_ot_clean_csrd"],
    "csrd": dict(temp_t=0.08, temp_s=0.12, queue_size=2048),
    "desc": "M3-CleanOT-CSRD-T08: Cross-Space Relational Contrastive Distillation (h80 -> f32, queue=2048, tau_t=0.08, tau_s=0.12, w=0.25)",
}

ABLATION_ARMS["m3_ot_clean_rd_unified"] = {
    **ABLATION_ARMS["m2_ot_clean"],
    "use_ega": True,
    "use_proj": False,
    "ega_weight_override": 0.25,
    "csrd": dict(temp_t=0.08, temp_s=0.12, queue_size=2048, use_pi_weight=True, include_anchors=True),
    "desc": "M3-CleanOT-RD-Unified: Pure Dual-Scale OT + Unified Cross-Space Relational Distillation (OT anchors Q_u + 2048 dense h80->f32 queue, pi_u weighted, tau_t=0.08, tau_s=0.12, w=0.25)",
}

ABLATION_ARMS["m3_ot_clean_rd_uni_pi2"] = {
    **ABLATION_ARMS["m2_ot_clean"],
    "use_ega": True,
    "use_proj": False,
    "ega_weight_override": 0.38,
    "csrd": dict(
        temp_t=0.07,
        temp_s=0.12,
        queue_size=2048,
        use_pi_weight=True,
        pi_power=2.0,
        include_anchors=True,
        avg_anchor_queue=True,
    ),
    "desc": "M3-CleanOT-RD-UniPi2: Balanced-budget Unified Adaptive Relational Distillation (0.5*KL(Q_u||S_anc) + 0.5*KL(P_t||S_mem), pi_u^2 weighted, tau_t=0.07, tau_s=0.12, w=0.38)",
}

ABLATION_ARMS["m3_ot_clean_rd_uni_pi_w35"] = {
    **ABLATION_ARMS["m2_ot_clean"],
    "use_ega": True,
    "use_proj": False,
    "ega_weight_override": 0.35,
    "csrd": dict(
        temp_t=0.07,
        temp_s=0.12,
        queue_size=2048,
        use_pi_weight=True,
        pi_power=1.0,
        include_anchors=True,
        avg_anchor_queue=True,
    ),
    "desc": "M3-CleanOT-RD-UniPi-W35: Linear-pi Unified Cross-Space Relational Distillation (0.5*KL(Q_u||S_anc) + 0.5*KL(P_t||S_mem), pi_u, tau_t=0.07, tau_s=0.12, w=0.35)",
}

ABLATION_ARMS["m3_ot_clean_ot_csrd"] = {
    **ABLATION_ARMS["m2_ot_clean"],
    "use_ega": True,
    "use_proj": False,
    "ega_weight_override": 0.30,
    "csrd": dict(
        temp_t=0.07,
        temp_s=0.12,
        queue_size=2048,
        use_pi_weight=True,
        pi_power=1.0,
        ot_guided=True,
        aff_power=1.0,
    ),
    "desc": "M3-CleanOT-OTCSRD: Single-Softmax OT-Purified Cross-Space Relational Distillation on f32 (anchors+2048q, <q*_i,q_k>*exp(h_i^T h_k/0.07), pi_u, tau_s=0.12, w=0.30)",
}

ABLATION_ARMS["m3_ot_clean_ot_csrd_unw"] = {
    **ABLATION_ARMS["m3_ot_clean_ot_csrd"],
    "ega_weight_override": 0.25,
    "csrd": dict(
        temp_t=0.07,
        temp_s=0.12,
        queue_size=2048,
        use_pi_weight=False,
        ot_guided=True,
        aff_power=1.0,
    ),
    "desc": "M3-CleanOT-OTCSRD-Unw: Unweighted Single-Softmax OT-Purified Cross-Space Relational Distillation on f32 (anchors+2048q, tau_t=0.07, tau_s=0.12, w=0.25)",
}

ABLATION_ARMS["m3_ot_clean_csrd_uni_w28"] = {
    **ABLATION_ARMS["m3_ot_clean_ot_csrd"],
    "ega_weight_override": 0.28,
    "csrd": dict(
        temp_t=0.07,
        temp_s=0.12,
        queue_size=2048,
        use_pi_weight=False,
        ot_guided=True,
        aff_power=0.0,
    ),
    "desc": "M3-CleanOT-CSRD-Uni-W28: Pure Unified Cross-Space Relational Distillation on f32 (1122 anchors + 2048 queue, pure h80->f32, tau_t=0.07, tau_s=0.12, w=0.28)",
}

ABLATION_ARMS["m3_ot_clean_rd_joint"] = {
    **ABLATION_ARMS["m2_ot_clean"],
    "use_ega": True,
    "use_proj": False,
    "ega_weight_override": 0.26,
    "csrd": dict(
        temp_t=0.07,
        temp_s=0.12,
        queue_size=1024,
        use_pi_weight=False,
        joint_ot_peer=True,
        peer_gamma=0.50,
    ),
    "desc": "M3-CleanOT-RD-Joint: Single-Softmax Joint OT-Anchor + Dense-Peer Adaptive Relational Distillation on f32 ([0.5*Q_u | 0.5*P_t], 1122 anchors + 1024 queue, w_u=1, tau_t=0.07, tau_s=0.12, w=0.26)",
}

ABLATION_ARMS["m3_ot_clean_soft_supcon"] = {
    **ABLATION_ARMS["m2_ot_clean"],
    "use_ega": True,
    "use_proj": False,
    "ega_weight_override": 0.35,
    "soft_ot_con": dict(temp_s=0.12, aff_power=2.0, queue_size=2048),
    "desc": "M3-CleanOT-SoftSupCon: Pure Dual-Scale OT on h80 + OT-Guided Soft Multi-Positive Contrastive Learning on f32 (anchors + 2048 queue, tau=0.12, w=0.35)",
}

ABLATION_ARMS["m3_ot_clean_soft_supcon_w50"] = {
    **ABLATION_ARMS["m3_ot_clean_soft_supcon"],
    "ega_weight_override": 0.50,
    "desc": "M3-CleanOT-SoftSupCon-W50: OT-Guided Soft Multi-Positive Contrastive Learning on f32 (anchors + 2048 queue, tau=0.12, w=0.50)",
}

ABLATION_ARMS["m3_ot_clean_rd_proto"] = {
    **ABLATION_ARMS["m2_ot_clean"],
    "use_ega": True,
    "use_proj": False,
    "ega_weight_override": 0.30,
    "rd_f32": dict(mode="proto", temp=0.12),
    "desc": "M3-CleanOT-RD-Proto: Pure Dual-Scale OT on h80 + Unlabeled Clean-Prototype Adaptive Relational Distillation on f32 (q_star -> P_c, zero masking)",
}

ABLATION_ARMS["m3_ot_clean_rd_margin"] = {
    **ABLATION_ARMS["m2_ot_clean"],
    "use_ega": True,
    "use_proj": False,
    "ega_weight_override": 0.20,
    "rd_f32": dict(mode="anchor", temp=0.08, use_capacity_prior=True, gate="margin"),
    "desc": "M3-CleanOT-RD-Margin: Prior-aligned (log c_a, T_g=0.08) + Margin-gated (q1-q2) Unlabeled Anchor Relational Distillation on f32 (w=0.20)",
}

ABLATION_ARMS["m3_ot_clean_rd_cons"] = {
    **ABLATION_ARMS["m2_ot_clean"],
    "use_ega": True,
    "use_proj": False,
    "ega_weight_override": 0.25,
    "rd_f32": dict(mode="anchor", temp=0.08, use_capacity_prior=True, gate="margin_agree"),
    "desc": "M3-CleanOT-RD-Cons: Prior-aligned (log c_a, T_g=0.08) + Margin*Consensus-gated Unlabeled Anchor Relational Distillation on f32 (w=0.25)",
}

ABLATION_ARMS["m3_ot_clean_rd_ada_w25"] = {
    **ABLATION_ARMS["m2_ot_clean"],
    "use_ega": True,
    "use_proj": False,
    "ega_weight_override": 0.25,
    "rd_f32": dict(mode="anchor", temp=0.12, use_capacity_prior=False, gate="margin_agree"),
    "desc": "M3-CleanOT-RD-Ada-W25: Margin*Consensus-gated Unlabeled Anchor Relational Distillation on f32 (no prior shortcut, tau=0.12, w=0.25)",
}

ABLATION_ARMS["m3_ot_clean_rd_ada_w40"] = {
    **ABLATION_ARMS["m2_ot_clean"],
    "use_ega": True,
    "use_proj": False,
    "ega_weight_override": 0.40,
    "rd_f32": dict(mode="anchor", temp=0.10, use_capacity_prior=False, gate="margin_agree"),
    "desc": "M3-CleanOT-RD-Ada-W40: Stronger Margin*Consensus-gated Unlabeled Anchor Relational Distillation on f32 (no prior shortcut, tau=0.10, w=0.40)",
}

# Clean Dual-View Entropy-Gated KL Consistency Staircase (M1 -> M2 -> M3)
# Unified standard augment_radar (weak [0.05, 0.15], labeled [0.05, 0.20], strong [0.40, 0.55],
# zero cutout, zero shift, zero adaptive noise, zero extra infer params):
#   - Student feeds (s_l, w_u, s_u) in one batched forward so 56 BN layers & backbone stay anchored
#     to both clean high-SNR and cross-SNR noisy distributions.
#   - M1 (`m1_ekl_dv`)    : Pure L_sup + 2.0*L_cons_ekl (use_pl=False, dual-head `consistency`,
#                           teacher entropy gate omega = 1 - H(p_t)/log(C), T=1.0 unsharpened KL).
#   - M2 (`m2_ot_ekl_dv`) : M1 + Dual-Scale Column-Relaxed OT on teacher h80 (L_pl on strong view
#                           logits_u_s with entropy-gated OT weight pi = 1 - H(q*)/log(C)).
#   - M3 (`m3_rd_ekl_dv`) : M2 + Dual-View Adaptive Relational Distillation on projected f32
#                           (h80 Q_u -> 0.5*KL(f32(w_u)) + 0.5*KL(f32(s_u)), marg_beta=0.0).
ABLATION_ARMS["m1_ekl_dv"] = dict(
    use_ot=False,
    use_ega=False,
    use_proj=False,
    use_pl=False,
    single_head_cons=False,
    sym_weak_u=False,
    dual_view_student=True,
    cons_mode="entropy_kl",
    cons_kl_weight=2.0,
    feat_key="h80",
    desc="M1-EKL-DV: Pure Entropy-Gated Dual-View KL Mean-Teacher (L_sup + 2.0*L_cons_ekl on w_u+s_u, use_pl=False)",
)

ABLATION_ARMS["m2_ot_ekl_dv"] = {
    **ABLATION_ARMS["m1_ekl_dv"],
    "use_ot": True,
    "use_pl": True,
    "clean_ot": True,
    "use_probe_sup_weight": False,
    "ot_pi_mode": "entropy",
    "desc": "M2-OT-EKL-DV: M1-EKL-DV + Dual-Scale Column-Relaxed OT on h80 (entropy-gated pi, L_pl on s_u)",
}

ABLATION_ARMS["m3_rd_ekl_dv"] = {
    **ABLATION_ARMS["m2_ot_ekl_dv"],
    "use_ega": True,
    "ega_weight_override": 0.35,
    "rd_f32": dict(mode="anchor", temp=0.12, marg_beta=0.0, dual_view=True),
    "desc": "M3-RD-EKL-DV: M2-OT-EKL-DV + Dual-View Anchor Adaptive Relational Distillation on f32 (Q_u -> f32(w_u, s_u), marg_beta=0, w=0.35)",
}


def forward_ablation(
    net: nn.Module,
    iq: torch.Tensor,
    use_proj: bool,
    bounded_proj: bool = False,
    max_delta_ratio: float = 0.25,
    token_drop_p: float = 0.0,
    gen: torch.Generator | None = None,
) -> dict:
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.float16) if iq.is_cuda else nullcontext()
    noamp_ctx = torch.amp.autocast("cuda", enabled=False) if iq.is_cuda else nullcontext()
    with amp_ctx:
        iq_tokens = net.iq_branch(iq)
        spec = tfi(iq)
        tfi_tokens = net.tfi_branch(spec)
    with noamp_ctx:
        a = net.view_norms[0](iq_tokens.float().transpose(1, 2))
        b = net.view_norms[1](tfi_tokens.float().reshape(len(iq), 128, 80))
        fused, _, _ = net.fusion(net.embedding(a, b))
        h80 = fused.mean(dim=1)
        f32 = net.fusion_projector(h80)
        logits = net.heads["fusion"](f32)
        if use_proj:
            if net.training and float(token_drop_p) > 0.0:
                keep = 1.0 - float(token_drop_p)
                rnd = torch.rand((fused.size(0), fused.size(1), 1), device=fused.device, generator=gen)
                mask = (rnd < keep).float() / keep
                h80_rel = (fused * mask).mean(dim=1)
            else:
                h80_rel = h80
            if bounded_proj:
                z_m, delta_z = apply_bounded_residual(h80_rel, net.metric_proj, max_delta_ratio=max_delta_ratio)
            else:
                delta_z = net.metric_proj(h80_rel)
                z_m = h80_rel + delta_z
        else:
            delta_z = torch.zeros_like(h80)
            z_m = h80
        return dict(fusion=logits, h80=h80, f32=f32, z_m=z_m, delta_z=delta_z, a=a, b=b)


@torch.inference_mode()
def evaluate_ablation(net: nn.Module, d, is_vanilla: bool = False, use_proj: bool = False):
    was_training = net.training
    net.eval()
    probs = []
    for start in range(0, len(d.val), EVAL_BATCH):
        xb = d.val[start : start + EVAL_BATCH]
        if is_vanilla:
            logits = forward_vanilla(net, xb)["fusion"]
        else:
            logits = forward_ablation(net, xb, use_proj=use_proj)["fusion"][:, :C]
        probs.append(logits.float().softmax(dim=1).cpu().numpy())
    if was_training:
        net.train()
    q = np.concatenate(probs, axis=0)
    pred = q.argmax(axis=1).astype(np.int64)
    return rich_metrics(d, q), dict(probability=q.astype(np.float32), predicted=pred)


def build_ablation_ssl(arm_key: str, ccfg: dict, w0_weights: dict, n_l: int):
    spec = ABLATION_ARMS[arm_key]
    use_proj = bool(spec["use_proj"])
    torch.manual_seed(ccfg["seed"])
    torch.cuda.manual_seed_all(ccfg["seed"])
    model, teacher, _, scaler, aug, noise = _init_base_mean_teacher(w0_weights, ccfg["initial_lr"])

    if use_proj:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(ccfg["seed"] + 7001)
            model.metric_proj = build_residual_mlp_projector(80, ccfg["proj_hidden"], 80).cuda()
        teacher.metric_proj = deepcopy(model.metric_proj).requires_grad_(False)
    teacher.eval()

    base_params = [
        p for n, p in model.named_parameters()
        if not n.startswith("metric_proj.") and not n.startswith("heads.iq.") and not n.startswith("heads.tfi.")
    ]
    if use_proj:
        proj_params = list(model.metric_proj.parameters())
        param_groups = [
            {"params": base_params, "lr": ccfg["initial_lr"]},
            {"params": proj_params, "lr": ccfg["initial_lr"] * ccfg["proj_lr_scale"]},
        ]
    else:
        param_groups = [{"params": base_params, "lr": ccfg["initial_lr"]}]

    opt = torch.optim.SGD(param_groups, momentum=0.9, weight_decay=2e-4, nesterov=True)
    if spec.get("clean_ot", False):
        if "soft_ot_con" in spec:
            bank = CleanOTWithSoftContrastQueue(
                n_l=n_l,
                dim=80,
                num_classes=C,
                momentum=ccfg["bank_momentum"],
                u_queue_size=ccfg["u_queue_size"],
                sc_queue_size=int(spec["soft_ot_con"].get("queue_size", 2048)),
            )
        elif "csrd" in spec:
            bank = CleanOTWithCrossSpaceQueue(
                n_l=n_l,
                dim=80,
                num_classes=C,
                momentum=ccfg["bank_momentum"],
                u_queue_size=ccfg["u_queue_size"],
                cs_queue_size=int(spec["csrd"].get("queue_size", 2048)),
            )
        else:
            bank_cls = CleanOTWithF32Anchors if "rd_f32" in spec else CleanDualScaleOTBank
            bank = bank_cls(
                n_l=n_l,
                dim=80,
                num_classes=C,
                momentum=ccfg["bank_momentum"],
                u_queue_size=ccfg["u_queue_size"],
            )
    else:
        bank = SingleSpaceHMIOTBank(
            n_l=n_l,
            dim=80,
            num_classes=C,
            momentum=ccfg["bank_momentum"],
            u_queue_size=ccfg["u_queue_size"],
        )
    return model, teacher, opt, scaler, aug, noise, bank


def init_ablation_bank(arm_key: str, ccfg: dict, bank: SingleSpaceHMIOTBank, teacher: nn.Module, adapter):
    spec = ABLATION_ARMS[arm_key]
    use_proj = bool(spec["use_proj"])
    bounded_proj = bool(spec.get("bounded_proj", False))
    max_dr = float(spec.get("max_delta_ratio", 0.25))
    rel_feat_key = spec.get("rel_feat_key", spec["feat_key"])
    fn = lambda net, x: forward_ablation(net, x, use_proj=use_proj, bounded_proj=bounded_proj, max_delta_ratio=max_dr)
    bank.init_from_labeled_probed(
        teacher,
        adapter,
        fn,
        augment_radar,
        feat_key=spec["feat_key"],
        rel_feat_key=rel_feat_key,
        base_seed=BASE_SEED,
        probe_std=ccfg["probe_noise_std"],
    )
    assert bank._cls_idx is not None and bank._cls_idx.shape[0] == C


def step_ablation(
    arm_key: str,
    ccfg: dict,
    model: nn.Module,
    teacher: nn.Module,
    opt: torch.optim.Optimizer,
    scaler,
    aug: torch.Generator,
    noise: torch.Generator,
    adapter: GpuStrictBatchAdapter,
    l_ids: np.ndarray,
    u_ids: np.ndarray,
    cons_w: float,
    ramp: float,
    ema_target_decay: float,
    done_steps: int,
    bank: SingleSpaceHMIOTBank,
    smoke: bool = False,
    ega_scale: float = 1.0,
) -> dict:
    spec = ABLATION_ARMS[arm_key]
    use_ot = bool(spec["use_ot"])
    use_ega = bool(spec["use_ega"])
    use_proj = bool(spec["use_proj"])
    use_pl = bool(spec.get("use_pl", True))
    single_head_cons = bool(spec.get("single_head_cons", False))
    sym_weak_u = bool(spec.get("sym_weak_u", False))
    dual_view_student = bool(spec.get("dual_view_student", False))
    cons_mode = str(spec.get("cons_mode", "mse"))
    soft_core = bool(spec.get("soft_core_ega", False))
    adaptive_soft_core = bool(spec.get("adaptive_soft_core_ega", False))
    bounded_proj = bool(spec.get("bounded_proj", False))
    max_dr = float(spec.get("max_delta_ratio", 0.25))
    drop_p = float(spec.get("token_drop_p", 0.0))
    feat_key = spec["feat_key"]
    rel_feat_key = spec.get("rel_feat_key", feat_key)
    use_separate_rel = rel_feat_key != feat_key

    opt.zero_grad(set_to_none=True)
    x_l, y_l, lidx = adapter.labeled_batch(l_ids)
    x_u = adapter.unlabeled_batch(u_ids)
    n_l = len(y_l)
    n_u = len(x_u)
    n_all = float(n_l + n_u)
    sup_denom = float(ccfg["sup_denom"])

    s_l = augment_radar(x_l, aug, ccfg["labeled_noise_min"], ccfg["labeled_noise_max"], 0)
    t_view = augment_radar(torch.cat((x_l, x_u), dim=0), aug, ccfg["tview_noise_min"], ccfg["tview_noise_max"], 0)

    teacher.eval()
    with torch.no_grad():
        out_t = forward_ablation(teacher, t_view, use_proj=use_proj, bounded_proj=bounded_proj, max_delta_ratio=max_dr)
        p_t_all = out_t["fusion"][:, :C].float().softmax(dim=1)
        z_t_all = F.normalize(out_t[feat_key].float(), dim=1)
        p_u_raw = p_t_all[n_l:]
        anc_z = bank.z.detach().clone()
        anc_f32 = bank.f_anc.detach().clone() if hasattr(bank, "f_anc") else None
        if use_separate_rel:
            z_rel_t_all = F.normalize(out_t[rel_feat_key].float(), dim=1)
            anc_z_rel = bank.z_rel.detach().clone()
        else:
            z_rel_t_all = z_t_all
            anc_z_rel = anc_z

        if use_ot:
            if smoke:
                assert not teacher.training
                bn_before_probe = [
                    m_t.running_mean.detach().clone()
                    for m_t in teacher.modules()
                    if isinstance(m_t, (nn.BatchNorm1d, nn.BatchNorm2d))
                ]
            x_l_probe = augment_radar(x_l, noise, ccfg["probe_noise_std"], ccfg["probe_noise_std"], 0)
            out_probe = forward_ablation(
                teacher, x_l_probe, use_proj=use_proj, bounded_proj=bounded_proj, max_delta_ratio=max_dr
            )
            p_l_probe = out_probe["fusion"][:, :C].float().softmax(dim=1)
            u_l_probe = norm_entropy(p_l_probe, C)
            if smoke:
                bn_after_probe = [
                    m_t.running_mean.detach().clone()
                    for m_t in teacher.modules()
                    if isinstance(m_t, (nn.BatchNorm1d, nn.BatchNorm2d))
                ]
                assert all(torch.equal(a, b) for a, b in zip(bn_before_probe, bn_after_probe))

            if spec.get("clean_ot", False):
                Q_u, q_star, pi, c_cond, u_anc, ot_stats = bank.solve_clean_ot(
                    z_t_all[n_l:],
                    T_g=ccfg["ot_T_g"],
                    alpha=ccfg["ot_alpha"],
                    rho_ot=ccfg["ot_rho"],
                    max_iters=ccfg["ot_max_iters"],
                    proj_tol=ccfg["ot_proj_tol"],
                    use_window=True,
                )
                if spec.get("ot_pi_mode", "max") == "entropy":
                    pi = (1.0 - norm_entropy(q_star, C)).clamp(0.0, 1.0)
                agree_u = torch.ones_like(pi)
                w_ega_vec = pi
                gamma_u = torch.zeros_like(pi)
                if spec.get("use_probe_sup_weight", False):
                    w_sup_l = within_class_mean1_probe_weights(bank, u_anc, beta=ccfg["sup_probe_beta"])[lidx].detach()
                else:
                    w_sup_l = torch.ones((n_l,), device=x_l.device, dtype=torch.float32)
                w_l_rel = torch.exp(-float(ccfg["ot_alpha"]) * u_anc[lidx])
                q_pl_target = q_star
                w_pl_vec = pi
                q_cons_all = p_t_all
                bank.update_labeled(lidx, z_t_all[:n_l], u_l_probe)
                if hasattr(bank, "update_labeled_f32"):
                    bank.update_labeled_f32(lidx, out_t["f32"][:n_l])
                bank.enqueue_unlabeled(z_t_all[n_l:])
            else:
                (
                    Q_u,
                    q_star,
                    _q_cls_u,
                    _p_u_aligned,
                    pi,
                    agree_u,
                    _w_cls,
                    w_ega_vec,
                    gamma_u,
                    c_cond,
                    u_anc,
                    ot_stats,
                ) = bank.solve_hmi_ot(
                    z_t_all[n_l:],
                    p_u_raw,
                    T_g=ccfg["ot_T_g"],
                    tau_sem=ccfg["ot_tau_sem"],
                    alpha=ccfg["ot_alpha"],
                    rho_ot=ccfg["ot_rho"],
                    max_iters=ccfg["ot_max_iters"],
                    proj_tol=ccfg["ot_proj_tol"],
                    use_window=True,
                )
                if spec.get("zero_gamma_u", False):
                    gamma_u = torch.zeros_like(gamma_u)
                elif adaptive_soft_core:
                    top2_q = q_star.topk(2, dim=1).values
                    gamma_u = (agree_u * (top2_q[:, 0] - top2_q[:, 1]).clamp(0.0, 1.0)).clamp(0.0, 1.0)
                w_sup_l = within_class_mean1_probe_weights(bank, u_anc, beta=ccfg["sup_probe_beta"])[lidx].detach()
                w_l_rel = torch.exp(-float(ccfg["ot_alpha"]) * u_anc[lidx])
                q_pl_target = q_star
                w_pl_vec = pi
                q_cons_all = p_t_all
                bank.update_labeled(lidx, z_t_all[:n_l], u_l_probe)
                if use_separate_rel:
                    bank.update_labeled_rel(lidx, z_rel_t_all[:n_l])
                bank.enqueue_unlabeled(z_t_all[n_l:], p_u_raw)
        else:
            w_sup_l = torch.ones((n_l,), device=x_l.device, dtype=torch.float32)
            q_pl_target = p_u_raw
            w_pl_vec = p_u_raw.max(dim=1).values
            q_cons_all = p_t_all
            pi = w_pl_vec
            agree_u = torch.ones_like(w_pl_vec)
            ot_stats = dict(ot_steps=0, class_mass_l1=0.0)
            if use_ega:
                sim_u = z_t_all[n_l:] @ anc_z.T
                Q_u = F.softmax(sim_u / float(ccfg["ot_T_g"]), dim=1)
                q_star = p_u_raw
                per_c = float(bank.n_l // C)
                c_cond = torch.full((bank.n_l,), 1.0 / per_c, device=x_l.device, dtype=torch.float32)
                w_l_rel = torch.ones((n_l,), device=x_l.device, dtype=torch.float32)
                w_ega_vec = w_pl_vec
                top2 = p_u_raw.topk(2, dim=1).values
                gamma_u = (top2[:, 0] - top2[:, 1]).clamp(0.0, 1.0)
                bank.update_labeled(lidx, z_t_all[:n_l], torch.full((n_l,), 0.5, device=x_l.device))

    if sym_weak_u:
        strong_u = augment_radar(x_u, noise, ccfg["tview_noise_min"], ccfg["tview_noise_max"], 0)
    else:
        strong_u = augment_radar(x_u, noise, ccfg["strong_noise_min"], ccfg["strong_noise_max"], 0)

    if dual_view_student:
        weak_u = augment_radar(x_u, aug, ccfg["tview_noise_min"], ccfg["tview_noise_max"], 0)
        student_in = torch.cat((s_l, weak_u, strong_u), dim=0)
    else:
        student_in = torch.cat((s_l, strong_u), dim=0)

    out_s = forward_ablation(
        model,
        student_in,
        use_proj=use_proj,
        bounded_proj=bounded_proj,
        max_delta_ratio=max_dr,
        token_drop_p=drop_p,
        gen=noise,
    )
    logits, other = out_s["fusion"].split(C, dim=1)
    ls = float(ccfg["label_smoothing"])

    ce_l = F.cross_entropy(logits[:n_l].float(), y_l, reduction="none", label_smoothing=ls)
    sup = (ce_l * w_sup_l).sum() / sup_denom

    cons_logits = logits if single_head_cons else other
    if cons_mode == "entropy_kl":
        p_t_u = q_cons_all[n_l:].detach().float().clamp_min(1e-8)
        log_pt_u = torch.log(p_t_u)
        omega_u = (1.0 - norm_entropy(p_t_u, C)).clamp(0.0, 1.0)
        cons_kl_w = float(spec.get("cons_kl_weight", 2.0))
        if dual_view_student:
            kl_w = (p_t_u * (log_pt_u - F.log_softmax(cons_logits[n_l : n_l + n_u].float(), dim=1))).sum(dim=1)
            kl_s = (p_t_u * (log_pt_u - F.log_softmax(cons_logits[n_l + n_u :].float(), dim=1))).sum(dim=1)
            cons_per_sample = 0.5 * kl_w + 0.5 * kl_s
        else:
            cons_per_sample = (p_t_u * (log_pt_u - F.log_softmax(cons_logits[n_l:].float(), dim=1))).sum(dim=1)
        cons = cons_kl_w * float(ramp) * ((cons_per_sample * omega_u).sum() / n_all)
        if smoke:
            assert not p_t_u.requires_grad and not omega_u.requires_grad
            assert torch.isfinite(cons) and float(cons.item()) >= -1e-5
            g_cons_fp = torch.autograd.grad(cons, model.fusion_projector[1].weight, retain_graph=True)[0]
            assert torch.isfinite(g_cons_fp).all() and g_cons_fp.count_nonzero() > 0
            if not single_head_cons:
                g_cons_cls = torch.autograd.grad(
                    cons, model.heads["fusion"].classifier.weight, retain_graph=True, allow_unused=True
                )[0]
                g_cons_head = torch.autograd.grad(cons, model.heads["fusion"].consistency.weight, retain_graph=True)[0]
                assert g_cons_cls is None or float(g_cons_cls.abs().max().item()) == 0.0, "Dual-head entropy-KL L_cons must not leak into classifier!"
                assert torch.isfinite(g_cons_head).all() and g_cons_head.count_nonzero() > 0
    else:
        assert not dual_view_student, "MSE cons_mode only supports single unlabeled student view"
        cons = float(cons_w) * (cons_logits.float().softmax(dim=1) - q_cons_all.detach()).square().mean()

    if use_pl:
        logits_pl = logits[n_l + n_u :] if dual_view_student else logits[n_l:]
        ce_u = -(q_pl_target.detach() * F.log_softmax(logits_pl.float(), dim=1)).sum(dim=1)
        pl = float(ccfg["pl_weight"]) * float(ramp) * ((ce_u * w_pl_vec.detach()).sum() / n_all)
    else:
        pl = logits.sum() * 0.0

    contrast_stats = {}
    if use_ega:
        ega_w = float(spec.get("ega_weight_override", ccfg["ega_weight"]))
        if "soft_ot_con" in spec:
            raw_ega, diagnostic = soft_ot_contrastive_loss(
                out_s["f32"],
                n_l,
                out_t["f32"][n_l:],
                q_star,
                pi,
                bank,
                **spec["soft_ot_con"],
            )
            contrast_stats = dict(zip(diagnostic, torch.stack(list(diagnostic.values())).tolist()))
            g_mean_val = float(contrast_stats["sot_pos_mass"])
            if smoke:
                g_so_f32 = torch.autograd.grad(raw_ega, out_s["f32"], retain_graph=True)[0]
                g_so_fp = torch.autograd.grad(raw_ega, model.fusion_projector[1].weight, retain_graph=True)[0]
                g_so_fus = torch.autograd.grad(raw_ega, model.fusion.fnn[0].weight, retain_graph=True)[0]
                g_so_cls = torch.autograd.grad(
                    raw_ega, model.heads["fusion"].classifier.weight, retain_graph=True, allow_unused=True
                )[0]
                g_so_cons = torch.autograd.grad(
                    raw_ega, model.heads["fusion"].consistency.weight, retain_graph=True, allow_unused=True
                )[0]
                assert g_so_f32[:n_l].count_nonzero() == 0, "Soft-OT-SupCon must not leak grad into labeled samples!"
                assert torch.isfinite(g_so_f32[n_l:]).all() and g_so_f32[n_l:].count_nonzero() > 0
                assert torch.isfinite(g_so_fp).all() and g_so_fp.count_nonzero() > 0
                assert torch.isfinite(g_so_fus).all() and g_so_fus.count_nonzero() > 0
                assert g_so_cls is None and g_so_cons is None, "Soft-OT-SupCon must not leak into classifier/consistency heads!"
                assert not out_t["f32"].requires_grad and not q_star.requires_grad and not pi.requires_grad
            bank.enqueue_sc_unlabeled(out_t["f32"][n_l:], q_star)
        elif "csrd" in spec:
            raw_ega, diagnostic = cross_space_relational_distill_loss(
                out_s["f32"],
                n_l,
                out_t["h80"][n_l:],
                out_t["f32"][n_l:],
                bank,
                anc_h80=anc_z,
                anc_f32=anc_f32,
                Q_u=Q_u,
                q_star=q_star,
                pi_u=pi,
                **spec["csrd"],
            )
            contrast_stats = dict(zip(diagnostic, torch.stack(list(diagnostic.values())).tolist()))
            g_mean_val = float(contrast_stats["csrd_self_mass"])
            if smoke:
                g_cs_f32 = torch.autograd.grad(raw_ega, out_s["f32"], retain_graph=True)[0]
                g_cs_fp = torch.autograd.grad(raw_ega, model.fusion_projector[1].weight, retain_graph=True)[0]
                g_cs_fus = torch.autograd.grad(raw_ega, model.fusion.fnn[0].weight, retain_graph=True)[0]
                g_cs_cls = torch.autograd.grad(
                    raw_ega, model.heads["fusion"].classifier.weight, retain_graph=True, allow_unused=True
                )[0]
                g_cs_cons = torch.autograd.grad(
                    raw_ega, model.heads["fusion"].consistency.weight, retain_graph=True, allow_unused=True
                )[0]
                assert g_cs_f32[:n_l].count_nonzero() == 0, "CS-RD must not leak grad into labeled samples!"
                assert torch.isfinite(g_cs_f32[n_l:]).all() and g_cs_f32[n_l:].count_nonzero() > 0
                assert torch.isfinite(g_cs_fp).all() and g_cs_fp.count_nonzero() > 0
                assert torch.isfinite(g_cs_fus).all() and g_cs_fus.count_nonzero() > 0
                assert g_cs_cls is None and g_cs_cons is None, "CS-RD must not leak into classifier/consistency heads!"
                assert not out_t["h80"].requires_grad and not out_t["f32"].requires_grad
                assert not Q_u.requires_grad and not q_star.requires_grad and not pi.requires_grad
                assert not anc_z.requires_grad and (anc_f32 is None or not anc_f32.requires_grad)
            bank.enqueue_cs_unlabeled(out_t["h80"][n_l:], out_t["f32"][n_l:], q_star)
        elif "rd_f32" in spec:
            rd_spec = spec["rd_f32"]
            rd_dual = bool(rd_spec.get("dual_view", False))
            rd_kwargs = {k: v for k, v in rd_spec.items() if k != "dual_view"}
            use_marg = float(rd_kwargs.get("marg_beta", 0.0)) > 0.0
            marg_weak = bool(rd_kwargs.get("marg_weak_f32", False))
            if use_marg:
                logits_u_main = logits[n_l + n_u :] if dual_view_student else logits[n_l:]
                logits_marg = (
                    model.heads["fusion"].classifier(out_t["f32"][n_l:].detach().float())
                    if marg_weak
                    else logits_u_main
                )
            else:
                logits_marg = None
            if rd_dual and dual_view_student:
                assert not use_marg, "Dual-view RD-f32 requires marg_beta == 0.0"
                raw_ega_w, diag_w = f32_adaptive_relational_loss(
                    out_s["f32"][: n_l + n_u],
                    n_l,
                    anc_f32,
                    bank.y_oh,
                    c_cond,
                    Q_u,
                    q_star,
                    pi,
                    p_u=p_u_raw,
                    logits_u=None,
                    p_ema=None,
                    **rd_kwargs,
                )
                f32_ls = torch.cat((out_s["f32"][:n_l], out_s["f32"][n_l + n_u :]), dim=0)
                raw_ega_s, diag_s = f32_adaptive_relational_loss(
                    f32_ls,
                    n_l,
                    anc_f32,
                    bank.y_oh,
                    c_cond,
                    Q_u,
                    q_star,
                    pi,
                    p_u=p_u_raw,
                    logits_u=None,
                    p_ema=None,
                    **rd_kwargs,
                )
                raw_ega = 0.5 * raw_ega_w + 0.5 * raw_ega_s
                diagnostic = {k: 0.5 * (diag_w[k] + diag_s[k]) for k in diag_s}
            else:
                f32_for_rd = (
                    torch.cat((out_s["f32"][:n_l], out_s["f32"][n_l + n_u :]), dim=0)
                    if dual_view_student
                    else out_s["f32"]
                )
                raw_ega, diagnostic = f32_adaptive_relational_loss(
                    f32_for_rd,
                    n_l,
                    anc_f32,
                    bank.y_oh,
                    c_cond,
                    Q_u,
                    q_star,
                    pi,
                    p_u=p_u_raw,
                    logits_u=logits_marg,
                    p_ema=getattr(bank, "p_ema", None) if use_marg else None,
                    **rd_kwargs,
                )
            contrast_stats = dict(zip(diagnostic, torch.stack(list(diagnostic.values())).tolist()))
            g_mean_val = float(contrast_stats["rd_w_mean"])
            if smoke:
                g_rd_f32 = torch.autograd.grad(raw_ega, out_s["f32"], retain_graph=True)[0]
                g_rd_fp = torch.autograd.grad(raw_ega, model.fusion_projector[1].weight, retain_graph=True)[0]
                g_rd_fus = torch.autograd.grad(raw_ega, model.fusion.fnn[0].weight, retain_graph=True)[0]
                g_rd_cls = torch.autograd.grad(
                    raw_ega, model.heads["fusion"].classifier.weight, retain_graph=True, allow_unused=True
                )[0]
                g_rd_cons = torch.autograd.grad(
                    raw_ega, model.heads["fusion"].consistency.weight, retain_graph=True, allow_unused=True
                )[0]
                assert g_rd_f32[:n_l].count_nonzero() == 0, "RD-f32 must not leak grad into labeled samples!"
                if rd_dual and dual_view_student:
                    assert torch.isfinite(g_rd_f32[n_l : n_l + n_u]).all() and g_rd_f32[n_l : n_l + n_u].count_nonzero() > 0
                    assert torch.isfinite(g_rd_f32[n_l + n_u :]).all() and g_rd_f32[n_l + n_u :].count_nonzero() > 0
                else:
                    assert torch.isfinite(g_rd_f32[n_l:]).all() and g_rd_f32[n_l:].count_nonzero() > 0
                assert torch.isfinite(g_rd_fp).all() and g_rd_fp.count_nonzero() > 0
                assert torch.isfinite(g_rd_fus).all() and g_rd_fus.count_nonzero() > 0
                if use_marg:
                    assert g_rd_cls is not None and torch.isfinite(g_rd_cls).all() and g_rd_cls.count_nonzero() > 0
                    assert g_rd_cons is None or float(g_rd_cons.abs().max().item()) == 0.0, "RD-f32-Bal must not leak into consistency head!"
                    if marg_weak:
                        g_mw_f32 = torch.autograd.grad(logits_marg.sum(), out_s["f32"], retain_graph=True, allow_unused=True)[0]
                        assert g_mw_f32 is None, "Decoupled weak-view marginal must not backprop into student f32!"
                else:
                    assert g_rd_cls is None and g_rd_cons is None, "RD-f32 must not leak into classifier/consistency heads!"
                assert not Q_u.requires_grad and not q_star.requires_grad and not pi.requires_grad and not anc_f32.requires_grad and not p_u_raw.requires_grad
            if use_marg and hasattr(bank, "update_p_ema"):
                bank.update_p_ema(F.softmax(logits_marg.detach().float(), dim=1).mean(dim=0), alpha=float(rd_kwargs.get("marg_alpha", 0.05)))
        elif "supcon" in spec:
            raw_ega, diagnostic = consensus_cross_view_supcon_loss(
                out_s["f32"],
                out_t["f32"],
                y_l,
                p_u_raw,
                q_star,
                w_l_rel,
                pi,
                **spec["supcon"],
            )
            contrast_stats = dict(zip(diagnostic, torch.stack(list(diagnostic.values())).tolist()))
            g_mean_val = float(contrast_stats["sc_con_frac"])
            if smoke:
                g_sc_f32 = torch.autograd.grad(raw_ega, out_s["f32"], retain_graph=True)[0]
                g_sc_fp = torch.autograd.grad(raw_ega, model.fusion_projector[1].weight, retain_graph=True)[0]
                g_sc_fus = torch.autograd.grad(raw_ega, model.fusion.fnn[0].weight, retain_graph=True)[0]
                g_sc_cls = torch.autograd.grad(
                    raw_ega, model.heads["fusion"].classifier.weight, retain_graph=True, allow_unused=True
                )[0]
                g_sc_cons = torch.autograd.grad(
                    raw_ega, model.heads["fusion"].consistency.weight, retain_graph=True, allow_unused=True
                )[0]
                assert torch.isfinite(g_sc_f32).all() and g_sc_f32.count_nonzero() > 0
                assert torch.isfinite(g_sc_fp).all() and g_sc_fp.count_nonzero() > 0
                assert torch.isfinite(g_sc_fus).all() and g_sc_fus.count_nonzero() > 0
                assert g_sc_cls is None and g_sc_cons is None, "SupCon must not leak into classifier/consistency heads!"
                assert not out_t["f32"].requires_grad and not q_star.requires_grad and not pi.requires_grad
        elif "cd" in spec:
            raw_ega, diagnostic = cross_domain_submanifold_distill_loss(
                out_s["a"],
                out_s["b"],
                model,
                y_l,
                q_star,
                pi,
                num_classes=C,
                label_smoothing=ls,
                gen=noise,
                **spec["cd"],
            )
            contrast_stats = dict(zip(diagnostic, torch.stack(list(diagnostic.values())).tolist()))
            g_mean_val = float(contrast_stats["cd_cos_ab"])
            if smoke:
                g_cd_a = torch.autograd.grad(raw_ega, out_s["a"], retain_graph=True)[0]
                g_cd_b = torch.autograd.grad(raw_ega, out_s["b"], retain_graph=True)[0]
                g_cd_fus = torch.autograd.grad(raw_ega, model.fusion.fnn[0].weight, retain_graph=True)[0]
                g_cd_fp = torch.autograd.grad(raw_ega, model.fusion_projector[1].weight, retain_graph=True)[0]
                g_cd_cls = torch.autograd.grad(raw_ega, model.heads["fusion"].classifier.weight, retain_graph=True)[0]
                g_cd_cons = torch.autograd.grad(
                    raw_ega, model.heads["fusion"].consistency.weight, retain_graph=True, allow_unused=True
                )[0]
                if spec["cd"].get("unlabeled_only", False):
                    assert g_cd_a[:n_l].count_nonzero() == 0 and g_cd_b[:n_l].count_nonzero() == 0
                    assert g_cd_a[n_l:].count_nonzero() > 0 and g_cd_b[n_l:].count_nonzero() > 0
                else:
                    assert g_cd_a.count_nonzero() > 0 and g_cd_b.count_nonzero() > 0
                assert torch.isfinite(g_cd_a).all() and torch.isfinite(g_cd_b).all()
                assert torch.isfinite(g_cd_fus).all() and g_cd_fus.count_nonzero() > 0
                assert torch.isfinite(g_cd_fp).all() and g_cd_fp.count_nonzero() > 0
                assert torch.isfinite(g_cd_cls).all() and g_cd_cls.count_nonzero() > 0
                assert g_cd_cons is None, "CD loss must not leak into consistency head!"
                assert not q_star.requires_grad and not pi.requires_grad
        elif "mde" in spec:
            raw_ega, diagnostic = dual_domain_manifold_extrap_loss(
                out_s["a"],
                out_s["b"],
                out_t["a"],
                out_t["b"],
                out_probe["a"],
                out_probe["b"],
                model,
                y_l,
                q_star,
                w_l_rel,
                pi,
                num_classes=C,
                label_smoothing=ls,
                gen=noise,
                **spec["mde"],
            )
            contrast_stats = dict(zip(diagnostic, torch.stack(list(diagnostic.values())).tolist()))
            g_mean_val = float(contrast_stats["mde_eta_mean"])
            if smoke:
                g_mde_a = torch.autograd.grad(raw_ega, out_s["a"], retain_graph=True)[0]
                g_mde_b = torch.autograd.grad(raw_ega, out_s["b"], retain_graph=True)[0]
                g_mde_fus = torch.autograd.grad(raw_ega, model.fusion.fnn[0].weight, retain_graph=True)[0]
                g_mde_fp = torch.autograd.grad(raw_ega, model.fusion_projector[1].weight, retain_graph=True)[0]
                g_mde_cls = torch.autograd.grad(raw_ega, model.heads["fusion"].classifier.weight, retain_graph=True)[0]
                g_mde_cons = torch.autograd.grad(
                    raw_ega, model.heads["fusion"].consistency.weight, retain_graph=True, allow_unused=True
                )[0]
                assert torch.isfinite(g_mde_a).all() and g_mde_a.count_nonzero() > 0
                assert torch.isfinite(g_mde_b).all() and g_mde_b.count_nonzero() > 0
                assert torch.isfinite(g_mde_fus).all() and g_mde_fus.count_nonzero() > 0
                assert torch.isfinite(g_mde_fp).all() and g_mde_fp.count_nonzero() > 0
                assert torch.isfinite(g_mde_cls).all() and g_mde_cls.count_nonzero() > 0
                assert g_mde_cons is None, "MDE loss must not leak into consistency head!"
                assert not q_star.requires_grad and not pi.requires_grad and not out_t["a"].requires_grad
        elif "mixup" in spec:
            raw_ega, diagnostic = ot_manifold_mixup_loss(
                out_s["h80"],
                model.fusion_projector,
                model.heads["fusion"].classifier,
                y_l,
                q_star,
                p_t_all[:n_l],
                w_l_rel,
                pi,
                num_classes=C,
                label_smoothing=ls,
                gen=noise,
                **spec["mixup"],
            )
            contrast_stats = dict(zip(diagnostic, torch.stack(list(diagnostic.values())).tolist()))
            g_mean_val = float(contrast_stats["mix_top2_hit"])
            if smoke:
                g_mix_h80 = torch.autograd.grad(raw_ega, out_s["h80"], retain_graph=True)[0]
                g_mix_fp = torch.autograd.grad(raw_ega, model.fusion_projector[1].weight, retain_graph=True)[0]
                g_mix_cls = torch.autograd.grad(raw_ega, model.heads["fusion"].classifier.weight, retain_graph=True)[0]
                g_mix_cons = torch.autograd.grad(
                    raw_ega, model.heads["fusion"].consistency.weight, retain_graph=True, allow_unused=True
                )[0]
                assert torch.isfinite(g_mix_h80).all() and g_mix_h80.count_nonzero() > 0
                assert torch.isfinite(g_mix_fp).all() and g_mix_fp.count_nonzero() > 0
                assert torch.isfinite(g_mix_cls).all() and g_mix_cls.count_nonzero() > 0
                assert g_mix_cons is None, "MixUp loss must not leak into consistency head!"
                assert not q_star.requires_grad and not p_t_all.requires_grad and not pi.requires_grad
        elif "contrast" in spec:
            raw_ega, diagnostic = ot_contrast_loss(
                out_s["z_m"][n_l:], z_rel_t_all[n_l:], anc_z_rel, bank.y,
                q_star, Q_u, p_u_raw, temp=ccfg["ega_temp"], **spec["contrast"],
            )
            contrast_stats = dict(zip(diagnostic, torch.stack(list(diagnostic.values())).tolist()))
            g_mean_val = 0.0
            if smoke:
                grad = torch.autograd.grad(raw_ega, out_s["z_m"], retain_graph=True)[0]
                assert grad[:n_l].count_nonzero() == 0 and torch.isfinite(grad).all()
                assert grad[n_l:].count_nonzero() > 0
                assert not z_rel_t_all.requires_grad and not anc_z_rel.requires_grad
                assert not Q_u.requires_grad and not q_star.requires_grad
        elif adaptive_soft_core:
            ega_l_share = float(spec.get("ega_labeled_share", 0.5))
            ega_u_share = float(spec.get("ega_unlabeled_share", 0.5))
            raw_ega, _l, _u, gamma_mean, rel_target = adaptive_soft_core_ega_kl_loss(
                out_s["z_m"],
                anc_z_rel,
                anc_z,
                y_l,
                bank.y,
                c_cond,
                Q_u,
                q_star,
                gamma_u,
                w_l_rel,
                w_ega_vec,
                num_classes=C,
                temp=ccfg["ega_temp"],
                labeled_share=ega_l_share,
                unlabeled_share=ega_u_share,
            )
            if smoke and spec.get("zero_gamma_u", False):
                assert torch.count_nonzero(gamma_u).item() == 0
                torch.testing.assert_close(rel_target[n_l:], Q_u, atol=1e-6, rtol=1e-5)
                torch.testing.assert_close(w_ega_vec, pi * agree_u)
            if smoke and ega_l_share == 0.0 and ega_u_share > 0.0:
                torch.testing.assert_close(raw_ega.detach(), _u * ega_u_share, atol=1e-6, rtol=1e-5)
                g_zm = torch.autograd.grad(raw_ega, out_s["z_m"], retain_graph=True)[0]
                assert float(g_zm[:n_l].abs().max().item()) == 0.0, "Labeled samples must receive zero EGA grad!"
                assert torch.isfinite(g_zm[n_l:]).all() and g_zm[n_l:].count_nonzero() > 0, "Unlabeled EGA grad missing!"
            g_mean_val = float(gamma_mean.item())
        elif soft_core:
            raw_ega, _l, _u = soft_core_ega_kl_loss(
                out_s["z_m"],
                anc_z_rel,
                y_l,
                bank.y,
                c_cond,
                Q_u,
                q_star,
                w_l_rel,
                w_ega_vec,
                core_blend=float(spec.get("core_blend", 0.75)),
                num_classes=C,
                temp=ccfg["ega_temp"],
            )
            g_mean_val = float(w_ega_vec.mean().item())
        else:
            raw_ega, _l, _u, gamma_mean, _ = balanced_single_space_ega_kl_loss(
                out_s["z_m"],
                anc_z_rel,
                y_l,
                bank.y,
                c_cond,
                Q_u,
                q_star,
                gamma_u,
                w_l_rel,
                w_ega_vec,
                num_classes=C,
                temp=ccfg["ega_temp"],
            )
            g_mean_val = float(gamma_mean.item())
        ega = ega_w * float(ega_scale) * float(ramp) * raw_ega
    else:
        ega = logits.sum() * 0.0
        g_mean_val = 0.0

    loss = sup + cons + pl + ega
    if not torch.isfinite(loss):
        raise FloatingPointError(f"Nonfinite loss on {arm_key}")

    if smoke:
        g_iq = torch.autograd.grad(loss, model.heads["iq"].weight, retain_graph=True, allow_unused=True)[0]
        g_tfi = torch.autograd.grad(loss, model.heads["tfi"].weight, retain_graph=True, allow_unused=True)[0]
        assert g_iq is None and g_tfi is None, "aux heads must receive zero grad"
        check_params = [
            ("fusion.classifier", model.heads["fusion"].classifier.weight),
            ("fusion_projector", model.fusion_projector[1].weight),
        ]
        if not single_head_cons:
            check_params.append(("fusion.consistency", model.heads["fusion"].consistency.weight))
        if use_proj:
            check_params.append(("metric_proj", model.metric_proj[-1].weight))
            g_ega_fp = torch.autograd.grad(ega, model.fusion_projector[1].weight, retain_graph=True, allow_unused=True)[0]
            assert g_ega_fp is None
            g_ega_proj = torch.autograd.grad(ega, model.metric_proj[-1].weight, retain_graph=True)[0]
            g_ega_back = torch.autograd.grad(ega, model.fusion.fnn[0].weight, retain_graph=True)[0]
            assert torch.isfinite(g_ega_proj).all() and g_ega_proj.count_nonzero() > 0
            assert torch.isfinite(g_ega_back).all() and g_ega_back.count_nonzero() > 0
            if bounded_proj:
                h_rel = out_s["z_m"] - out_s["delta_z"]
                ratios = out_s["delta_z"].norm(dim=1) / h_rel.norm(dim=1).clamp_min(1e-6)
                assert float(ratios.max().item()) <= max_dr + 1e-4, f"Bounded residual violated: {ratios.max().item()}"
        for name, param in check_params:
            g = torch.autograd.grad(loss, param, retain_graph=True)[0]
            assert torch.isfinite(g).all() and g.count_nonzero() > 0, f"Zero/nonfinite grad on {name}"

    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    prev = scaler.get_scale()
    scaler.step(opt)
    scaler.update()
    skipped = int(scaler.get_scale() < prev)
    if not skipped:
        update_ema_with_bn(model, teacher, ema_target_decay, done_steps)

    return dict(
        sup=float(sup.item()),
        cons=float(cons.item()),
        pl=float(pl.item()),
        ega=float(ega.item()),
        total=float(loss.item()),
        skipped=skipped,
        pi_mean=float(pi.mean().item()),
        agree_mean=float(agree_u.mean().item()),
        gamma_mean=g_mean_val,
        **contrast_stats,
        **ot_stats,
    )


def run_single_arm(
    arm_key: str,
    work_root: Path,
    project_root: Path,
    base: dict,
    ccfg: dict,
    splits_dir: str | None,
    weights_dir: str | None,
    drive_sync_dir: Path | None,
    preflight_only: bool = False,
    ratio: str = "1pct",
) -> None:
    spec = ABLATION_ARMS[arm_key]
    use_proj = bool(spec["use_proj"])
    arm_tag = f"ablation_{ratio}_{arm_key}"
    sync_tag = f"ablation_{arm_key}" if ratio == "1pct" else ratio
    arm_dir = work_root / arm_tag
    arm_dir.mkdir(parents=True, exist_ok=True)
    sync_from_drive(work_root, drive_sync_dir, arm_tag)

    target_ep = int(ccfg["passes"])
    per = int(ccfg["steps_per_epoch"])
    d = build_ratio_data(base, project_root, ratio, splits_dir, work_root=work_root, drive_sync_dir=drive_sync_dir)
    adapter = GpuStrictBatchAdapter(d)

    if ratio == "2p5pct":
        w0_ckpt, w0_sha = ensure_w0_for_ratio(work_root, ratio, adapter, d, d.split_sha, drive_sync_dir=drive_sync_dir)
    else:
        w0_ckpt = resolve_w0_file(project_root, ratio, weights_dir)
        w0_sha = sha(w0_ckpt)
        assert w0_sha == W0_SHAS[ratio]
    w0_pkg = torch.load(w0_ckpt, map_location="cpu", weights_only=False)
    w0_weights = w0_pkg["model"]
    w0_val_acc = float((w0_pkg.get("val_ema") or w0_pkg.get("ema") or {}).get("accuracy", 0.0))

    l_batches, u_batches = make_equal_step_batches(
        d.lrows, d.urows, target_ep, per, ccfg["seed"],
        l_bs=ccfg["labeled_per_batch"], u_bs=ccfg["unlabeled_per_batch"],
    )

    # Preflight
    if not (arm_dir / "preflight.json").exists():
        emit(work_root, arm_tag, "preflight_start", arm_key=arm_key)
        ut = run_unit_tests("cuda")
        if spec.get("clean_ot", False):
            ut["clean_ot"] = check_clean_ot("cuda")
        if "contrast" in spec:
            ut["ot_contrast"] = check_ot_contrast("cuda")
        if "mixup" in spec:
            ut["ot_mixup"] = check_ot_mixup("cuda")
        if "mde" in spec:
            ut["manifold_extrap"] = check_manifold_extrap("cuda")
        if "cd" in spec:
            ut["cross_domain_distill"] = check_cross_domain_distill("cuda")
        if "supcon" in spec:
            ut["manifold_supcon"] = check_manifold_supcon("cuda")
        if "rd_f32" in spec:
            ut["f32_relational"] = check_f32_relational("cuda")
        if "csrd" in spec:
            ut["cross_space_rd"] = check_cross_space_rd("cuda")
        if "soft_ot_con" in spec:
            ut["soft_ot_contrast"] = check_soft_ot_contrast("cuda")
        m_pf, t_pf, o_pf, sc_pf, a_pf, n_pf, b_pf = build_ablation_ssl(arm_key, ccfg, w0_weights, len(d.lrows))
        van = ThreeHeadModel(BASE_SEED).cuda()
        van.load_state_dict(strip_to_vanilla_decoupled(t_pf.state_dict()), strict=True)
        t_pf.eval()
        van.eval()
        with torch.inference_mode():
            a = forward_ablation(t_pf, d.val[:64], use_proj=use_proj)["fusion"][:, :C]
            b = forward_vanilla(van, d.val[:64])["fusion"]
            sdiff = float((a - b).abs().max().item())
        assert sdiff == 0.0
        del van
        init_m, _ = evaluate_ablation(t_pf, d, is_vanilla=False, use_proj=use_proj)
        if w0_val_acc == 0.0:
            w0_val_acc = float(init_m["accuracy"])
        if spec["use_ot"] or spec["use_ega"]:
            init_ablation_bank(arm_key, ccfg, b_pf, t_pf, adapter)
        m_pf.train()
        t_pf.eval()
        torch.cuda.reset_peak_memory_stats()
        iq_w_before = m_pf.heads["iq"].weight.detach().clone()
        tfi_w_before = m_pf.heads["tfi"].weight.detach().clone()
        proj_w_before = m_pf.metric_proj[-1].weight.detach().clone() if use_proj else None
        cls_w_before = m_pf.heads["fusion"].classifier.weight.detach().clone()
        rows = [
            step_ablation(
                arm_key, ccfg, m_pf, t_pf, o_pf, sc_pf, a_pf, n_pf, adapter,
                l_batches[i], u_batches[i], ccfg["cons_weight"] * 0.5, 0.5,
                ccfg["ema_decay_base"], i, b_pf, smoke=(i == 0),
            )
            for i in range(3)
        ]
        assert not any(r["skipped"] for r in rows)
        assert torch.equal(m_pf.heads["iq"].weight, iq_w_before), "iq aux head mutated!"
        assert torch.equal(m_pf.heads["tfi"].weight, tfi_w_before), "tfi aux head mutated!"
        assert not torch.equal(m_pf.heads["fusion"].classifier.weight, cls_w_before), "classifier did not update!"
        if use_proj:
            assert not torch.equal(m_pf.metric_proj[-1].weight, proj_w_before), "metric_proj did not update!"
        # Verify full checkpoint save/reload round-trip including metric_proj, optimizer & bank.z_rel
        pf_ckpt = arm_dir / "_preflight_resume_test.pt"
        save_pt(
            pf_ckpt,
            dict(
                model=m_pf.state_dict(),
                teacher=t_pf.state_dict(),
                opt=o_pf.state_dict(),
                scaler=sc_pf.state_dict(),
                bank=b_pf.state_dict(),
            ),
        )
        m_rt, t_rt, o_rt, sc_rt, _, _, b_rt = build_ablation_ssl(arm_key, ccfg, w0_weights, len(d.lrows))
        ck_rt = torch.load(pf_ckpt, map_location="cpu", weights_only=False)
        m_rt.load_state_dict(ck_rt["model"], strict=True)
        t_rt.load_state_dict(ck_rt["teacher"], strict=True)
        o_rt.load_state_dict(ck_rt["opt"])
        sc_rt.load_state_dict(ck_rt["scaler"])
        b_rt.load_state_dict(ck_rt["bank"])
        assert torch.equal(b_rt.z, b_pf.z), "bank z round-trip mismatch!"
        if hasattr(b_pf, "z_rel"):
            assert torch.equal(b_rt.z_rel, b_pf.z_rel), "bank z_rel round-trip mismatch!"
        if hasattr(b_pf, "f_anc"):
            assert torch.equal(b_rt.f_anc, b_pf.f_anc), "bank f_anc round-trip mismatch!"
        if hasattr(b_pf, "p_ema"):
            assert torch.equal(b_rt.p_ema, b_pf.p_ema), "bank p_ema round-trip mismatch!"
        if hasattr(b_pf, "cs_h_queue"):
            assert torch.equal(b_rt.cs_h_queue, b_pf.cs_h_queue) and torch.equal(b_rt.cs_f_queue, b_pf.cs_f_queue) and torch.equal(b_rt.cs_q_queue, b_pf.cs_q_queue), "bank cs_queue round-trip mismatch!"
        if hasattr(b_pf, "sc_f_queue"):
            assert torch.equal(b_rt.sc_f_queue, b_pf.sc_f_queue) and torch.equal(b_rt.sc_q_queue, b_pf.sc_q_queue), "bank sc_queue round-trip mismatch!"
        if use_proj:
            assert torch.equal(m_rt.metric_proj[-1].weight, m_pf.metric_proj[-1].weight), "proj round-trip mismatch!"
            assert len(o_rt.param_groups) == 2 and len(o_rt.state) > 0, "optimizer proj group missing!"
        del m_rt, t_rt, o_rt, sc_rt, b_rt, ck_rt
        pf_ckpt.unlink(missing_ok=True)
        peak_mem_mb = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1)
        save_json(
            work_root,
            f"{arm_tag}/preflight.json",
            dict(
                status="PASS",
                arm_tag=arm_tag,
                spec=spec,
                w0_sha256=w0_sha,
                w0_val_accuracy=init_m["accuracy"],
                extra_infer_params=0,
                infer_strip_diff=sdiff,
                resume_roundtrip="PASS",
                adaptive_noise_used=False,
                aux_branch_sup_weight=0.0,
                peak_mem_mb=peak_mem_mb,
                unit_test=ut,
                step0=rows[0],
            ),
        )
        emit(work_root, arm_tag, "preflight_pass", arm_key=arm_key, ratio=ratio, w0_val=round(init_m["accuracy"] * 100, 2), peak_mem_mb=peak_mem_mb)
        sync_to_drive(work_root, drive_sync_dir, arm_tag, sync_tag)
        del m_pf, t_pf, o_pf, sc_pf, b_pf
        torch.cuda.empty_cache()
    elif w0_val_acc == 0.0:
        w0_val_acc = float(json.loads((arm_dir / "preflight.json").read_text(encoding="utf-8"))["w0_val_accuracy"])

    if preflight_only:
        return

    proto = dict(
        ratio=ratio,
        arm=arm_tag,
        arm_key=arm_key,
        spec=spec,
        w0_sha256=w0_sha,
        split_sha=d.split_sha,
        config=ccfg,
        data_sha=d.hashes,
    )
    binding = hashlib.sha256(json.dumps(proto, sort_keys=True, default=str).encode()).hexdigest()
    save_json(work_root, f"{arm_tag}/protocol.json", dict(binding=binding, **proto))

    model, teacher, opt, scaler, aug, noise, bank = build_ablation_ssl(arm_key, ccfg, w0_weights, len(d.lrows))
    last_pt = arm_dir / "last.pt"
    history, done, start_ep = [], 0, 0

    if last_pt.exists():
        ck_r = torch.load(last_pt, map_location="cpu", weights_only=False)
        if ck_r.get("binding") == binding and ck_r.get("w0_sha256") == w0_sha:
            model.load_state_dict(ck_r["model"])
            teacher.load_state_dict(ck_r["teacher"])
            teacher.eval()
            opt.load_state_dict(ck_r["opt"])
            scaler.load_state_dict(ck_r["scaler"])
            aug.set_state(ck_r["aug"])
            noise.set_state(ck_r["noise"])
            restore_rng(ck_r["rng"])
            bank.load_state_dict(ck_r["bank"])
            history = ck_r["history"]
            done = int(ck_r["done"])
            start_ep = int(ck_r.get("last_ep", 0))
            if start_ep >= target_ep and (arm_dir / "audit.json").exists():
                emit(work_root, arm_tag, "arm_cached_complete", arm_key=arm_key, ratio=ratio, epoch=start_ep)
                sync_to_drive(work_root, drive_sync_dir, arm_tag, sync_tag)
                return
        elif spec["use_ot"] or spec["use_ega"]:
            init_ablation_bank(arm_key, ccfg, bank, teacher, adapter)
    elif spec["use_ot"] or spec["use_ega"]:
        init_ablation_bank(arm_key, ccfg, bank, teacher, adapter)

    emit(work_root, arm_tag, "ablation_start", arm_key=arm_key, from_ep=start_ep, target_ep=target_ep)

    total_steps = target_ep * per
    eval_every = int(ccfg["eval_every"])
    for ep in range(start_ep, target_ep):
        t0 = time.monotonic()
        model.train()
        teacher.eval()
        ramp = math.exp(-5.0 * (1.0 - min(ep / float(ccfg["ramp_epochs"]), 1.0)) ** 2)
        cons_w = float(ccfg["cons_weight"]) * ramp
        if "ega_weight_min" in spec:
            w_max = float(spec.get("ega_weight_override", ccfg["ega_weight"]))
            w_min = float(spec["ega_weight_min"])
            r_ep = float(ccfg["ramp_epochs"])
            prog_e = min(max((float(ep) - r_ep) / max(float(target_ep - 1) - r_ep, 1.0), 0.0), 1.0)
            ega_scale = (w_min + 0.5 * (w_max - w_min) * (1.0 + math.cos(math.pi * prog_e))) / max(w_max, 1e-12)
        else:
            ega_scale = 1.0
        ema_d = ccfg["ema_decay_tail"] if (ep + 1) > (target_ep - int(ccfg["tail_epochs"])) else ccfg["ema_decay_base"]

        rows = []
        for s_in_ep in range(per):
            g_step = ep * per + s_in_ep
            lr = schedule_lr(ccfg, g_step, total_steps, per)
            opt.param_groups[0]["lr"] = lr
            if use_proj:
                opt.param_groups[1]["lr"] = lr * ccfg["proj_lr_scale"]
            r = step_ablation(
                arm_key, ccfg, model, teacher, opt, scaler, aug, noise, adapter,
                l_batches[g_step], u_batches[g_step], cons_w, ramp, ema_d, done, bank,
                ega_scale=ega_scale,
            )
            rows.append(r)
            done += int(not r["skipped"])

        ep_num = ep + 1
        do_eval = (ep_num == 1) or (ep_num % eval_every == 0) or (ep_num == 38 and target_ep > 38) or (ep_num == target_ep)
        rec = dict(
            epoch=ep_num,
            step=done,
            skipped=int(sum(x["skipped"] for x in rows)),
            lr=lr,
            ema_decay=ema_d,
            elapsed=round(time.monotonic() - t0, 1),
            metrics_train={k: float(np.mean([x[k] for x in rows])) for k in rows[0] if k != "skipped"},
        )
        if do_eval:
            ema_m, ema_p = evaluate_ablation(teacher, d, is_vanilla=False, use_proj=use_proj)
            rec["ema"] = ema_m
            rec["delta_vs_w0_val_pp"] = round((ema_m["accuracy"] - w0_val_acc) * 100, 3)
            if ep_num == target_ep:
                stu_m, stu_p = evaluate_ablation(model, d, is_vanilla=False, use_proj=use_proj)
                rec["student"] = stu_m
                np.savez_compressed(arm_dir / f"epoch{target_ep}_student.npz", **stu_p)
                np.savez_compressed(arm_dir / f"epoch{target_ep}_ema.npz", **ema_p)

        history.append(rec)
        save_pt(
            last_pt,
            dict(
                binding=binding,
                w0_sha256=w0_sha,
                ccfg=ccfg,
                model=model.state_dict(),
                teacher=teacher.state_dict(),
                opt=opt.state_dict(),
                scaler=scaler.state_dict(),
                aug=aug.get_state(),
                noise=noise.get_state(),
                rng=rng_state(),
                bank=bank.state_dict(),
                history=history,
                done=done,
                last_ep=ep_num,
            ),
        )
        save_json(work_root, f"{arm_tag}/history.json", history)
        if do_eval:
            emit(
                work_root,
                arm_tag,
                "epoch_eval",
                arm_key=arm_key,
                epoch=ep_num,
                target_epoch=target_ep,
                ema_acc=round(rec["ema"]["accuracy"] * 100, 2),
                high=round(rec["ema"]["high_accuracy"] * 100, 2),
                low=round(rec["ema"]["low_accuracy"] * 100, 2),
                fsk2_hi=round(rec["ema"]["fsk2_hi"] * 100, 1),
                fsk4_hi=round(rec["ema"]["fsk4_hi"] * 100, 1),
                ece=round(rec["ema"]["ece"], 4),
                elapsed_s=rec["elapsed"],
            )
        else:
            emit(
                work_root,
                arm_tag,
                "epoch_train",
                arm_key=arm_key,
                epoch=ep_num,
                target_epoch=target_ep,
                sup=round(rec["metrics_train"]["sup"], 4),
                cons=round(rec["metrics_train"]["cons"], 4),
                pl=round(rec["metrics_train"]["pl"], 4),
                ega=round(rec["metrics_train"]["ega"], 4),
                elapsed_s=rec["elapsed"],
            )
        sync_to_drive(work_root, drive_sync_dir, arm_tag, sync_tag)

    # Bit-exact vanilla ThreeHeadModel replay audit
    ck = torch.load(last_pt, map_location="cpu", weights_only=False)
    for role, key, npz_name in (
        ("teacher", "teacher", f"epoch{target_ep}_ema.npz"),
        ("student", "model", f"epoch{target_ep}_student.npz"),
    ):
        van = ThreeHeadModel(BASE_SEED).cuda()
        van.load_state_dict(strip_to_vanilla_decoupled(ck[key]), strict=True)
        m, rep = evaluate_ablation(van, d, is_vanilla=True)
        saved = np.load(arm_dir / npz_name)
        diff = float(np.max(np.abs(rep["probability"] - saved["probability"])))
        assert diff == 0.0 and np.array_equal(rep["predicted"], saved["predicted"]), f"{role} replay diff={diff}"
        if role == "teacher":
            ema_m = m
        del van

    aud = dict(
        status="PASS",
        arm=arm_tag,
        arm_key=arm_key,
        ratio=ratio,
        epoch=target_ep,
        w0_sha256=w0_sha,
        split_sha=d.split_sha,
        adaptive_noise_used=False,
        aux_branch_sup_weight=0.0,
        extra_infer_params=0,
        max_prob_diff=0.0,
        test_opened=False,
        u_labels_read=False,
        snr_used_in_fit=False,
        val_accuracy=ema_m["accuracy"],
        high_accuracy=ema_m["high_accuracy"],
        low_accuracy=ema_m["low_accuracy"],
        ece=ema_m["ece"],
        nll=ema_m["nll"],
        skipped_total=int(sum(r["skipped"] for r in ck["history"])),
    )
    save_json(work_root, f"{arm_tag}/audit.json", aud)
    save_json(
        work_root,
        f"{arm_tag}/result_epoch{target_ep}.json",
        dict(
            arm=arm_tag,
            arm_key=arm_key,
            ratio=ratio,
            spec=spec,
            config=ccfg,
            binding=binding,
            w0_sha256=w0_sha,
            adaptive_noise_used=False,
            aux_branch_sup_weight=0.0,
            extra_infer_params=0,
            replay_max_prob_diff=0.0,
            ema=history[-1]["ema"],
            student=history[-1]["student"],
            audit=aud,
            elapsed_total=round(sum(x["elapsed"] for x in history), 1),
        ),
    )
    sync_to_drive(work_root, drive_sync_dir, arm_tag, sync_tag)
    emit(work_root, arm_tag, "arm_complete", arm_key=arm_key, ratio=ratio, epoch=target_ep, val_ema_acc=round(ema_m["accuracy"] * 100, 2))
    sync_to_drive(work_root, drive_sync_dir, arm_tag, sync_tag)


def _stream(tag: str, pipe) -> None:
    try:
        for line in iter(pipe.readline, ""):
            if not line:
                break
            print(f"[{tag}] {line.rstrip()}", flush=True)
    finally:
        pipe.close()


def run_parallel_supervisor(args) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    work_dir = Path(args.work_dir).resolve()
    drive_sync = Path(args.drive_sync_dir).resolve() if args.drive_sync_dir else None
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PROJECT_ROOT"] = str(Path(args.project_root).resolve())
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    procs, threads = {}, []
    print(f"=== Launching {len(arms)} parallel 1% ablation arms on single GPU: {arms} ===", flush=True)
    for idx, a in enumerate(arms):
        if idx > 0:
            time.sleep(6.0)
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--arm",
            a,
            "--ratio",
            str(args.ratio),
            "--passes",
            str(args.passes),
            "--batch-size",
            str(args.batch_size),
            "--project-root",
            str(args.project_root),
            "--work-dir",
            str(work_dir),
        ]
        if args.strong_noise_min is not None:
            cmd.extend(["--strong-noise-min", str(args.strong_noise_min)])
        if args.strong_noise_max is not None:
            cmd.extend(["--strong-noise-max", str(args.strong_noise_max)])
        if args.data_dir:
            cmd.extend(["--data-dir", str(args.data_dir)])
        if args.splits_dir:
            cmd.extend(["--splits-dir", str(args.splits_dir)])
        if args.weights_dir:
            cmd.extend(["--weights-dir", str(args.weights_dir)])
        if drive_sync is not None:
            cmd.extend(["--drive-sync-dir", str(drive_sync)])
        p = subprocess.Popen(cmd, cwd=str(repo_root), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        procs[a] = p
        t = threading.Thread(target=_stream, args=(a, p.stdout), daemon=True)
        t.start()
        threads.append(t)
        print(f"[spawned] {a} -> PID {p.pid}", flush=True)

    last_smi = time.monotonic()
    while any(p.poll() is None for p in procs.values()):
        time.sleep(10)
        if time.monotonic() - last_smi >= 120.0:
            last_smi = time.monotonic()
            try:
                smi = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
                    text=True,
                ).strip()
                alive = [a for a, p in procs.items() if p.poll() is None]
                print(f"[gpu-monitor] {smi} | active={alive}", flush=True)
            except Exception:
                pass

    for t in threads:
        t.join(timeout=5.0)
    codes = {a: p.returncode for a, p in procs.items()}
    print(f"=== All {args.ratio} ablation processes exited: {codes} ===", flush=True)
    if any(c != 0 for c in codes.values()):
        raise SystemExit(f"Ablation arm failed: {codes}")

    if args.plot_val_curve:
        plot_cmd = [
            sys.executable,
            "-u",
            str(repo_root / "hmi_decoupled" / "plot_ablation_pair_curve.py"),
            "--arms",
            ",".join(arms),
            "--ratio",
            str(args.ratio),
            "--expect-epoch",
            str(args.passes),
            "--project-root",
            str(args.project_root),
            "--work-dir",
            str(work_dir),
        ]
        if args.plot_prefix:
            plot_cmd.extend(["--prefix", str(args.plot_prefix)])
        if args.data_dir:
            plot_cmd.extend(["--data-dir", str(args.data_dir)])
        if drive_sync is not None:
            plot_cmd.extend(["--drive-sync-dir", str(drive_sync)])
        subprocess.run(plot_cmd, cwd=str(repo_root), env=env, check=True)

    if args.skip_test_eval:
        print("=== ABLATION_PARALLEL_VAL_COMPLETE (test_opened=False) ===", flush=True)
        return

    # Run unseen test evaluation for all 1% ablation arms + M0 + M3(clean_1pct)
    from hmi_decoupled.staircase_parallel_a100 import stage_test_files
    if args.drive_root:
        stage_test_files(Path(args.drive_root).resolve(), Path(args.project_root).resolve())
    ev_cmd = [
        sys.executable,
        "-u",
        str(repo_root / "hmi_decoupled" / "staircase_eval_ablation.py"),
        "--project-root",
        str(args.project_root),
        "--work-dir",
        str(work_dir),
        "--expect-epoch",
        str(args.passes),
    ]
    if drive_sync is not None:
        ev_cmd.extend(["--drive-sync-dir", str(drive_sync)])
    subprocess.run(ev_cmd, cwd=str(repo_root), env=env, check=True)
    print("=== ABLATION_1PCT_ALL_COMPLETE ===", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=list(ABLATION_ARMS.keys()), default=None)
    ap.add_argument("--arms", type=str, default=None, help="Comma-separated arms to run in parallel on one GPU")
    ap.add_argument("--ratio", choices=("1pct", "2p5pct", "5pct", "10pct"), default="1pct")
    ap.add_argument("--passes", type=int, default=38)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--strong-noise-min", type=float, default=None, help="Override strong_noise_min (default: CLEAN_STAIR_CFG=0.40)")
    ap.add_argument("--strong-noise-max", type=float, default=None, help="Override strong_noise_max (default: CLEAN_STAIR_CFG=0.55)")
    ap.add_argument("--skip-test-eval", action="store_true", help="Skip unseen test evaluation after parallel arms (keeps test_opened=False)")
    ap.add_argument("--plot-val-curve", action="store_true", help="Summarize validation metrics and plot per-SNR accuracy curve after parallel arms")
    ap.add_argument("--plot-prefix", type=str, default=None, help="Output file prefix passed to plot_ablation_pair_curve.py")
    ap.add_argument("--project-root", type=str, default=os.environ.get("PROJECT_ROOT", "."))
    ap.add_argument("--data-dir", type=str, default=None)
    ap.add_argument("--splits-dir", type=str, default=None)
    ap.add_argument("--weights-dir", type=str, default=None)
    ap.add_argument("--work-dir", type=str, default="/content/work_results/clean_staircase_38ep")
    ap.add_argument("--drive-root", type=str, default="/content/drive/MyDrive/Radar17_Unified_NoAdapt")
    ap.add_argument("--drive-sync-dir", type=str, default=None)
    ap.add_argument("--preflight-only", action="store_true")
    args = ap.parse_args()

    if args.arms:
        if any("contrast" in ABLATION_ARMS.get(a.strip(), {}) for a in args.arms.split(",")):
            ap.error("OT contrast is validation-only. Use --arm separately for each run.")
        run_parallel_supervisor(args)
        return

    assert args.arm is not None, "Specify --arm <m1_base|m2_hmiot|m2b_only_ega> or --arms ..."
    ccfg = apply_batch_size_scaling(dict(CLEAN_STAIR_CFG, passes=int(args.passes)), batch_size=int(args.batch_size))
    if args.strong_noise_min is not None:
        ccfg["strong_noise_min"] = float(args.strong_noise_min)
    if args.strong_noise_max is not None:
        ccfg["strong_noise_max"] = float(args.strong_noise_max)
    if not (0.0 <= float(ccfg["strong_noise_min"]) <= float(ccfg["strong_noise_max"]) <= 1.0):
        raise ValueError(f"Invalid strong noise range: [{ccfg['strong_noise_min']}, {ccfg['strong_noise_max']}]")
    project_root = Path(args.project_root).resolve()
    work_root = Path(args.work_dir).resolve()
    work_root.mkdir(parents=True, exist_ok=True)
    drive_sync_dir = Path(args.drive_sync_dir).resolve() if args.drive_sync_dir else None

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    setup_cuda()
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(False)

    verify_nested_splits(project_root, args.splits_dir, work_root, f"ablation_{args.ratio}_{args.arm}")
    data_path = resolve_data_dir(project_root, args.data_dir)
    emit(work_root, f"ablation_{args.ratio}_{args.arm}", "loading_tensors", arm_key=args.arm, ratio=args.ratio, batch_size=args.batch_size)
    base = load_base_tensors(data_path)
    run_single_arm(
        args.arm, work_root, project_root, base, ccfg, args.splits_dir, args.weights_dir, drive_sync_dir,
        preflight_only=bool(args.preflight_only), ratio=str(args.ratio),
    )


if __name__ == "__main__":
    main()
