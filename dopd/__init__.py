"""DOPD: Disagreement-aware On-Policy Distillation."""

from .config import ExperimentConfig, load_config
from .distillation import DOPDOutput, compute_distillation_loss

__all__ = [
    "DOPDOutput",
    "ExperimentConfig",
    "compute_distillation_loss",
    "load_config",
]
