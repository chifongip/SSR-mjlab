"""Equivariant perception, MoE actor, multi-critic, foothold imagination, and AMP modules."""

from ssr_mjlab.models.amp import (
    AmpObsNormalizer,
    AmpReplayBuffer,
    MotionClipDataset,
    TerrainMultiDiscriminatorAMP,
    make_synthetic_amp_dataset,
)
from ssr_mjlab.models.encoder import EquivariantEncoder, VelocityEstimator
from ssr_mjlab.models.foothold import FootholdImaginationModel, gaussian_nll_loss
from ssr_mjlab.models.moe_actor import MoEActor
from ssr_mjlab.models.multi_critic import MultiCritic

__all__ = [
    "AmpObsNormalizer",
    "AmpReplayBuffer",
    "EquivariantEncoder",
    "FootholdImaginationModel",
    "MoEActor",
    "MotionClipDataset",
    "MultiCritic",
    "TerrainMultiDiscriminatorAMP",
    "VelocityEstimator",
    "gaussian_nll_loss",
    "make_synthetic_amp_dataset",
]
