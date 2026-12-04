"""Native single-head IQ+TFI dual-view backbone for UCOT-SSL (0 extra parameters)."""
from .backbone import (
    Attention,
    BaseDualViewModel,
    Embedding,
    Fusion,
    IQPyramidEncoder,
    ThreeHeadModel,
    seeded_head_init,
    tfi,
)
from .blocks import BACKBONE_CONFIG, PatchTokenSTFTBranch

__all__ = [
    "Attention",
    "BACKBONE_CONFIG",
    "BaseDualViewModel",
    "Embedding",
    "Fusion",
    "IQPyramidEncoder",
    "PatchTokenSTFTBranch",
    "ThreeHeadModel",
    "seeded_head_init",
    "tfi",
]
