"""Protocol constants and hyperparameters for unified w0_sup_warmup + 40-epoch hmi_ega_w0."""

NUM_CLASSES = 17
FUSED_DIM = 80
NATIVE_PROJ_DIM = 32
BASE_SEED = 20261121
ARM_NAME = "hmi_ega_w0"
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

# Stage 1: 40-Epoch Zero-Architecture-Change HMI-OT + Dual-Native-Space EGA-KL (hmi_ega_w0)
CONFIG = dict(
    data="radar17_direct_m16_p4_v1",
    label_fraction=0.01,
    labeled_n=1122,
    unlabeled_n=111078,
    passes=40,
    seed=20261123,
    labeled_per_batch=31,
    unlabeled_per_batch=97,
    ramp_epochs=5,
    ema=0.97,
    initial_lr=0.05,
    min_lr_ratio=0.01,
    # Base supervised & multi-SNR waveform augmentation recipe (aligned with warmup20_ablation_40ep_v2)
    label_smoothing=0.02,
    aux_branch_sup_weight=0.10,
    strong_noise_min=0.40,
    strong_noise_max=0.55,
    trust_noise_span=1.25,
    trust_noise_power=1.35,
    labeled_noise_max=0.20,
    labeled_max_shift=0,
    probe_noise_std=0.55,
    # Module 1: HMI-OT (two-scale KL chain-rule column OT + 1/C Laplace-smoothed debiased semantic cost)
    bank_momentum=0.40,
    u_queue_size=415,
    ot_T_g=0.08,
    ot_tau_sem=0.05,
    ot_alpha=2.50,
    ot_rho=0.88,
    ot_max_iters=20,
    ot_proj_tol=1e-3,
    # Module 2: Dual-Native-Space Peer-Core Margin-Gated EGA-KL (h80 + f32, 0 added projector modules)
    cons_ot_beta=0.25,
    cons_weight=100.0,
    matching_weight=0.01,
    pl_weight=0.55,
    ega_temp=0.12,
    ega_weight=0.08,
    # Hygiene flags
    gig_projector_added=False,
    extra_train_projector_params=0,
    extra_infer_params=0,
    snr_used_in_fit=False,
    u_labels_read=False,
    test_opened=False,
)
