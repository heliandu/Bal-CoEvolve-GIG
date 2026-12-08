"""HMI-OT + Dual-Native-Space EGA-KL (hmi_ega_w0) on unified 20-epoch 1% ThreeHeadModel warm-up.

Zero network architecture modifications during both training and inference:
  - gig_projector_added = False
  - extra_infer_params = 0
"""
from .config import ARM_NAME, BASE_SEED, CONFIG, NUM_CLASSES, W0_CFG, W0_EXPECTED_SHA
from .hmi_ot import ProbedHMIOTAnchorBank, dual_native_ega_kl_loss, jsd_agreement, norm_entropy, run_unit_tests

__all__ = [
    "ARM_NAME",
    "BASE_SEED",
    "CONFIG",
    "NUM_CLASSES",
    "W0_CFG",
    "W0_EXPECTED_SHA",
    "ProbedHMIOTAnchorBank",
    "dual_native_ega_kl_loss",
    "jsd_agreement",
    "norm_entropy",
    "run_unit_tests",
]
