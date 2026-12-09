"""Single-Space Parallel Decoupled HMI-OT + Balanced EGA-KL (M3 Full & M2 HMI-OT Only)
on unified 20-epoch 1%-labeled ThreeHeadModel warm-up (w0_sup_warmup).

Train-only parallel residual metric projector z = h80 + metric_proj(h80) and consistency head
are completely stripped at inference (extra_infer_params = 0, replay_max_prob_diff = 0.0).
"""
from .config import ARM_SPECS, BASE_SEED, CONFIG, DEFAULT_ARM, FUSED_DIM, NUM_CLASSES, W0_CFG, W0_EXPECTED_SHA
from .hmi_ot_decoupled import (
    SingleSpaceHMIOTBank,
    balanced_single_space_ega_kl_loss,
    build_residual_mlp_projector,
    jsd_agreement,
    norm_entropy,
    run_unit_tests,
)

__all__ = [
    "ARM_SPECS",
    "BASE_SEED",
    "CONFIG",
    "DEFAULT_ARM",
    "FUSED_DIM",
    "NUM_CLASSES",
    "W0_CFG",
    "W0_EXPECTED_SHA",
    "SingleSpaceHMIOTBank",
    "balanced_single_space_ega_kl_loss",
    "build_residual_mlp_projector",
    "jsd_agreement",
    "norm_entropy",
    "run_unit_tests",
]
