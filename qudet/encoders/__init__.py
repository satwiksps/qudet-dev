"""Quantum data encoders for the QuDET library.

This package provides a variety of classical-to-quantum encoding strategies,
each mapping classical feature vectors into quantum circuits.

Modules:
    iqp: IQP (Instantaneous Quantum Polynomial) encoding with entanglement.
    rotation: Simple rotation-based encoding (R_y gates).
    statevector: Amplitude-based statevector encoding.
    amplitude: Amplitude and density-matrix encoders.
    angle_phase: Angle, phase, hybrid, and parametric encoders.
    composite: Composite, layered, adaptive, and hierarchical encoders.
"""

# Amplitude encoding
from .amplitude import (
    AmplitudeEncoder,
    BasisChangeEncoder,
    DensityMatrixEncoder,
    FeatureMapEncoder,
)

# Angle and phase encoding
from .angle_phase import (
    AngleEncoder,
    HybridAnglePhaseEncoder,
    MultiAxisRotationEncoder,
    ParametricAngleEncoder,
    PhaseEncoder,
)

# Composite encoding
from .composite import (
    AdaptiveEncoder,
    CompositeEncoder,
    DataReuseEncoder,
    HierarchicalEncoder,
    LayeredEncoder,
)
from .iqp import IQPEncoder
from .rotation import RotationEncoder
from .statevector import StatevectorEncoder

__all__ = [
    # Core encoders
    "IQPEncoder",
    "RotationEncoder",
    "StatevectorEncoder",
    # Amplitude encoders
    "AmplitudeEncoder",
    "DensityMatrixEncoder",
    "BasisChangeEncoder",
    "FeatureMapEncoder",
    # Angle & phase encoders
    "AngleEncoder",
    "PhaseEncoder",
    "HybridAnglePhaseEncoder",
    "MultiAxisRotationEncoder",
    "ParametricAngleEncoder",
    # Composite encoders
    "CompositeEncoder",
    "LayeredEncoder",
    "DataReuseEncoder",
    "AdaptiveEncoder",
    "HierarchicalEncoder",
]
