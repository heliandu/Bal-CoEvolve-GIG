"""Protocol constants and hyperparameters for the Unified No-Adaptive-Noise
HMI-OT + CG-EGA ablation and multi-label-ratio experiments (1% / 5% / 10%).
"""

NUM_CLASSES = 17
FUSED_DIM = 80
NATIVE_PROJ_DIM = 32
BASE_SEED = 20261121

MANIFEST_SHA = "f80909a37c882d0af8ee6f9382a5f915a069aa450646827910ddcc44dc5f6bab"

SPLIT_SHAS = {
    "1pct": "aed6174cb73af8e89e743fb0b9f273900c743246fdbcdb9cca94ae7b94a96f26",
    "5pct": "c0e7793dc14617cf5abc12459d4ec5b9bcfaa0eb3c51c9ff4756ff05471762dc",
    "10pct": "d872924520d57796962860669be72f8416d58fedf9de72be38eec3dcc3ddea84",
}

W0_SHAS = {
    "1pct": "fca71d0da296de3ba60b4476e8b85757d8e5b823cd0d954d43a4709068727e5f",
    "5pct": "ea8f049512d4a7092b4282d41e5db527afa041a06652ac22d4faea4084777872",
    "10pct": "fc3fea59d5a49d3112911ca5eb87dd95495a101802c110c4ed1cca6d8f5b1f11",
}

S1_M1_SHA = "7630a2db9c7b77ccf86883ae2e8f06471adc531fcd6b3710cd7c90e51963e8dd"

UNIFIED_RATIO_SPECS = {
    "1pct": dict(
        fraction=0.01,
        per_class=66,
        labeled_n=1122,
        unlabeled_n=111078,
        labeled_per_batch=31,
        unlabeled_per_batch=97,
        steps_per_epoch=1145,
    ),
    "5pct": dict(
        fraction=0.05,
        per_class=330,
        labeled_n=5610,
        unlabeled_n=106590,
        labeled_per_batch=48,
        unlabeled_per_batch=97,
        steps_per_epoch=1145,
    ),
    "10pct": dict(
        fraction=0.10,
        per_class=660,
        labeled_n=11220,
        unlabeled_n=100980,
        labeled_per_batch=64,
        unlabeled_per_batch=97,
        steps_per_epoch=1145,
    ),
}

UNIFIED_ARM_SPECS = {
    "m2_hmi_only": dict(
        use_proj=False,
        use_consensus=False,
        use_unlabeled_aux=False,
        use_ega=False,
        use_probe_sup=True,
        feat_key="h80",
        desc="M2: Module 1 HMI-OT Only (fixed [0.40, 0.55] aug, probe-weighted L_sup, no consensus/EGA-KL)",
    ),
    "m3_full": dict(
        use_proj=True,
        use_consensus=True,
        use_unlabeled_aux=True,
        use_ega=True,
        use_probe_sup=True,
        feat_key="z_m",
        desc="M3: Unified HMI-OT + CG-EGA (fixed [0.40, 0.55] aug, bounded residual, soft-core EGA-KL, 0 extra infer params)",
    ),
}

DEFAULT_RUNS = (
    "1pct:m2_hmi_only",
    "1pct:m3_full",
    "5pct:m3_full",
    "10pct:m3_full",
)

UNIFIED_CONFIG = dict(
    data="radar17_direct_m16_p4_v1",
    passes=40,
    steps_per_epoch=1145,
    seed=20261123,
    ref_batch_denom=128.0,
    ref_labeled_num=31.0,
    ramp_epochs=5,
    ema=0.97,
    initial_lr=0.05,
    min_lr_ratio=0.01,
    weight_decay=2e-4,
    momentum=0.9,
    # Train-only parallel bounded residual projector (stripped at inference -> 0 extra infer params)
    proj_hidden=128,
    proj_lr_scale=0.20,
    max_proj_delta_ratio=0.25,
    token_drop_p=0.30,
    # Fixed non-adaptive radar waveform augmentation
    label_smoothing=0.02,
    aux_branch_sup_weight=0.10,
    labeled_noise_min=0.05,
    labeled_noise_max=0.20,
    labeled_max_shift=0,
    weak_noise_min=0.05,
    weak_noise_max=0.15,
    weak_max_shift=0,
    strong_noise_min=0.40,
    strong_noise_max=0.55,
    strong_max_shift=0,
    probe_noise_std=0.55,
    # Module 1: HMI-OT
    bank_momentum=0.40,
    u_queue_size=415,
    ot_T_g=0.08,
    ot_tau_sem=0.05,
    ot_alpha=2.50,
    sup_probe_beta=1.50,
    ot_rho=0.88,
    ot_max_iters=20,
    ot_proj_tol=1e-3,
    # Module 2: CG-EGA
    cons_ot_beta=0.25,
    cons_weight=100.0,
    pl_weight=0.55,
    aux_unlabeled_weight=0.10,
    core_blend=0.80,
    ega_temp=0.12,
    ega_weight=0.35,
    # Hygiene flags
    adaptive_noise_used=False,
    extra_infer_params=0,
    snr_used_in_fit=False,
    u_labels_read=False,
    test_opened=False,
)
