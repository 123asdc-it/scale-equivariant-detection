"""
framework — Scale-Equivariant Detection Framework public API.
"""

from .se_framework import SEFramework
from .scale_bias import (
    ScaleBiasAnalyzer,
    compute_scale_bias,
)

__all__ = [
    "SEFramework",
    "ScaleBiasAnalyzer",
    "compute_scale_bias",
]
