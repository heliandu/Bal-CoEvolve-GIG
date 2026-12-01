"""Neural architectures for Bal-CoEvolve-GIG (IQ+TFI dual-view backbone + InnerFusedGNN)."""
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
from .gig import (
    FUSED_DIM,
    INNER_NODES,
    NUM_CLASSES,
    InnerFusedGNN,
    build_mlp_projector,
    forward_gig,
    init_models,
    update_ema,
)

__all__ = [
    "Attention",
    "BACKBONE_CONFIG",
    "BaseDualViewModel",
    "Embedding",
    "FUSED_DIM",
    "Fusion",
    "FusionLogits",
    "INNER_NODES",
    "IQPyramidEncoder",
    "InnerFusedGNN",
    "NUM_CLASSES",
    "PatchTokenSTFTBranch",
    "ThreeHeadModel",
    "build_mlp_projector",
    "forward_gig",
    "init_models",
    "seeded_head_init",
    "tfi",
    "update_ema",
]
