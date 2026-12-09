"""Dual-view IQ+TFI backbone and train-only decoupled head for JS-OT Co-Evolution (0 extra infer params)."""
from .backbone import (
    Attention,
    BaseDualViewModel,
    Embedding,
    Fusion,
    FusionLogits,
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
    "FusionLogits",
    "IQPyramidEncoder",
    "PatchTokenSTFTBranch",
    "ThreeHeadModel",
    "seeded_head_init",
    "tfi",
]
