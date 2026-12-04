"""Protocol constants and hyperparameters for 1%-labeled 40-epoch UCOT-SSL."""

NUM_CLASSES = 17
FUSED_DIM = 80
BASE_SEED = 20261121
ARM_NAME = "ucot_ssl"

CONFIG = dict(
    data="radar17_direct_m16_p4_v1",
    label_fraction=0.01,
    labeled_n=1122,
    unlabeled_n=111078,
    passes=40,
    seed=20261123,
    labeled_per_batch=31,
    unlabeled_per_batch=97,
    ema=0.97,
    initial_lr=0.05,
    min_lr_ratio=0.01,            # cosine decay 0.05 -> 0.0005 over 40 epochs
    student_extra_noise=0.50,
    ramp_epochs=5,
    # Semi-Relaxed Uncertainty-Cost Unidirectional OT Anchor Graph (V_l -> V_u, NO external DA)
    bank_momentum=0.50,
    u_queue_size=415,             # current 97 + FIFO 415 = 512 sliding unlabeled query window
    ot_T_g=0.10,                  # entropic regularization epsilon = T_g
    ot_alpha=2.50,                # within-class uncertainty capacity decay exp(-alpha * u_a)
    ot_rho=0.75,                  # semi-relaxed column KL factor lambda_col / (lambda_col + T_g)
    ot_iters=6,                   # log-domain Sinkhorn iterations
    ot_topk=32,                   # sparse Top-32 renormalization on OT dual-adjusted coupling
    rel_T_s=0.15,                 # student relation temperature
    # Unified OT-Anchored Semantic-Structural Consistency (0 extra train/infer params)
    diff_beta=0.45,               # blend (1 - beta) * p^w + beta * q^{G,OT}
    agree_eta=2.50,               # continuous agreement decay exp(-eta * ||p^w - q^{G,OT}||_1)
    lambda_mse=50.0,              # bounded Brier/MSE consistency
    lambda_soft_ce=0.50,          # continuous purity*agreement weighted soft CE
    lambda_rel=0.25,              # 100% unlabeled OT anchor-relational KL
    # Strict zero-leakage & zero-extra-parameter hygiene flags
    snr_used_in_fit=False,
    u_labels_read=False,
    test_opened=False,
    single_head_only=True,
    external_da=False,
    extra_train_params=0,
    extra_infer_params=0,
)
