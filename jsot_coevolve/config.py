"""Protocol constants and hyperparameters for 1%-labeled 40-epoch JS-OT Co-Evolution (v3)."""

NUM_CLASSES = 17
FUSED_DIM = 80
BASE_SEED = 20261121
ARM_NAME = "jsot_coevolve_v3"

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
    min_lr_ratio=0.01,            # cosine decay 0.05 -> 0.0005 over 40 epochs
    student_extra_noise=0.50,
    # Module 1: Prior-Debiased Joint Feature-Semantic Semi-Relaxed OT over all 1,122 True Anchors
    bank_momentum=0.40,
    u_queue_size=415,             # current 97 + FIFO 415 = 512 sliding unlabeled query window
    ot_T_g=0.10,                  # entropic regularization in 80-D h80-anchored metric space
    ot_tau_sem=0.05,              # window-prior debiased joint semantic compatibility weight
    ot_sem_floor=0.08,            # floor on window-debiased p_q_bal inside log_sem
    ot_alpha=2.50,                # within-class uncertainty capacity decay exp(-alpha * u_a)
    ot_rho=0.88,                  # semi-relaxed column KL factor
    ot_iters=6,
    ot_topk=32,
    # Module 2: Decoupled Dual-Space Co-Evolution (train-only branches stripped at inference -> 0 extra infer params)
    diff_beta=0.50,               # blend (1 - beta) * p_u_bal + beta * q_OT for soft-CE
    cons_ot_beta=0.25,            # 25% JS-OT + 75% p_u_bal bounded Brier shield on FusionLogits.consistency
    agree_eta=1.50,               # continuous trust decay exp(-1.5 * ||p_u_bal - q_OT||_1)
    cons_weight=100.0,            # decoupled Brier consistency on FusionLogits.consistency
    matching_weight=0.01,         # head coupling MSE between classifier and consistency heads
    pl_weight=0.55,               # continuous w_sem weighted soft-CE on FusionLogits.classifier
    metric_dim=80,                # matches FUSED_DIM for pretrained-anchored residual z_gig = h80 + proj(h80)
    metric_hidden=128,
    metric_temp=0.15,
    metric_loss_weight=0.20,      # Cross-View SupCon on L + Window-Balanced Top-K_c Consensus U
    con_frac_min=0.25,            # early per-class quota fraction in M=512 window
    con_frac_span=0.20,           # ramps to 0.45 at Ep 6+
    con_conf_floor=0.78,          # floor admitting sibling-competing polyphase classes while Top-K_c caps dominant ones
    rel_T_s=0.15,
    rel_weight=0.25,              # 100% unlabeled OT anchor-relational KL distillation
    # Early exploratory safety gate (Ep 6 check on P2 and SFM)
    early_gate_epoch=6,
    early_gate_p2_min=430,
    early_gate_sfm_hi_min=0.90,
    # Hygiene flags
    extra_infer_params=0,
    snr_used_in_fit=False,
    u_labels_read=False,
    test_opened=False,
)
