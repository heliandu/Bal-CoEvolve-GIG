"""Protocol constants and hyperparameters for unified w0_sup_warmup + 40-epoch Single-Space Parallel Decoupled M3 / M2."""

NUM_CLASSES = 17
FUSED_DIM = 80
NATIVE_PROJ_DIM = 32
BASE_SEED = 20261121
DEFAULT_ARM = "m3_full"
W0_EXPECTED_SHA = "fca71d0da296de3ba60b4476e8b85757d8e5b823cd0d954d43a4709068727e5f"

# Stage 0: 20-Epoch Single-Path 1% Supervised Three-Head Warm-up (w0_sup_warmup)
W0_CFG = dict(
    epochs=20,
    steps_per_epoch=150,
    batch=64,
    lr=1.8e-3,
    min_lr_ratio=0.02,
    weight_decay=1e-2,
    label_smoothing=0.05,
    ema_decay=0.985,
    noise_min=0.05,
    noise_max=0.55,
    max_shift=16,
    grad_clip=5.0,
)

# Progressive ablation arms on unified w0_sup_warmup
ARM_SPECS = {
    "m3_full": dict(
        use_proj=True,
        use_ega=True,
        feat_key="z_m",
        desc="M3: Single-Space Parallel Decoupled Slim HMI-OT + Balanced 0.5/0.5 EGA-KL (0 extra infer params)",
    ),
    "m2_hmi_only": dict(
        use_proj=False,
        use_ega=False,
        feat_key="h80",
        desc="M2: Module 1 Slim Probed HMI-OT Only (no decoupled metric projector, no EGA-KL)",
    ),
}

# Stage 1: 40-Epoch Single-Space Parallel Decoupled HMI-OT + Balanced EGA-KL
CONFIG = dict(
    data="radar17_direct_m16_p4_v1",
    label_fraction=0.01,
    labeled_n=1122,
    unlabeled_n=111078,
    passes=40,
    stop_epoch=40,
    seed=20261123,
    labeled_per_batch=31,
    unlabeled_per_batch=97,
    ramp_epochs=5,
    ema=0.97,
    initial_lr=0.05,
    min_lr_ratio=0.01,
    # Train-only parallel residual metric projector (stripped at inference -> extra_infer_params = 0)
    proj_hidden=128,
    proj_lr_scale=0.25,
    # Base supervised & multi-SNR radar waveform augmentation recipe (aligned with warmup20_ablation_40ep_v2)
    label_smoothing=0.02,
    aux_branch_sup_weight=0.10,
    strong_noise_min=0.40,
    strong_noise_max=0.55,
    strong_max_shift=0,
    trust_noise_span=1.25,
    trust_noise_power=1.35,
    labeled_noise_max=0.20,
    labeled_max_shift=0,
    probe_noise_std=0.55,
    # Module 1: Slim Probed HMI-OT in single 80-D space
    bank_momentum=0.40,
    u_queue_size=415,
    ot_T_g=0.08,
    ot_tau_sem=0.05,
    ot_alpha=2.50,
    ot_rho=0.88,
    ot_max_iters=20,
    ot_proj_tol=1e-3,
    # Module 2: Symmetric 0.5/0.5 Balanced Single-Space EGA-KL
    cons_ot_beta=0.25,
    cons_weight=100.0,
    matching_weight=0.01,
    pl_weight=0.55,
    ega_temp=0.12,
    ega_weight=0.08,
    # Hygiene flags
    extra_infer_params=0,
    snr_used_in_fit=False,
    u_labels_read=False,
    test_opened=False,
)

# Strictly nested multi-ratio splits: L_1% (1,122) ⊂ L_5% (5,610) ⊂ L_10% (11,220)
SPLIT_5PCT_SHA = "c0e7793dc14617cf5abc12459d4ec5b9bcfaa0eb3c51c9ff4756ff05471762dc"
SPLIT_10PCT_SHA = "d872924520d57796962860669be72f8416d58fedf9de72be38eec3dcc3ddea84"

RATIO_SPECS = {
    "1pct": dict(fraction=0.01, per_class=66, labeled_n=1122, unlabeled_n=111078, steps_per_epoch=1145),
    "5pct": dict(fraction=0.05, per_class=330, labeled_n=5610, unlabeled_n=106590, steps_per_epoch=1098),
    "10pct": dict(fraction=0.10, per_class=660, labeled_n=11220, unlabeled_n=100980, steps_per_epoch=1041),
}

# Scheme A (4-loss configuration for 5% & 10%: removes redundant <0.2%-grad `match` term)
SCHEME_A_CONFIG = dict(
    CONFIG,
    matching_weight=0.0,
    matching_used=False,
)
