"""Core oscillator dynamics, geometric bridges, analytical conversion, and Phase 0 verification."""

from .stuart_landau import RealWidelyLinearStuartLandau
from .procrustes import (
    DormantTriggerGate,
    ProcrustesBridge,
    anisotropy,
    centered_cosine,
    effective_rank,
    knn_overlap,
    linear_cka,
    massive_activation_ratio,
)
from .swiglu_resolvent import (
    BipartiteStuartLandauMLP,
    classify_head_species,
    fold_swiglu_jacobian_fixed,
    fold_swiglu_orig_buggy,
    fold_swiglu_ridge,
    resolvent_invert,
    tau_death,
)
from .oscillator_models import (
    DLinOSSLayer,
    DelayCoupledSL,
    HigherOrderTriadicSL,
    InertialStuartLandau,
    LeakyIntegratorBank,
    LinearDeltaNetMemory,
)
from .tap_replay import TapReplayEngine
from .rotational_gdn import (
    CertifiedWriteGate,
    OscillatorySequenceMixer,
    apply_rot_2d_rows,
    apply_rot_3d_rows,
    apply_rot_4d_rows,
    build_explicit_block_rotation_matrix,
)
from .state_cube_3d import (
    CellEvent,
    CellLogMonoid,
    ParaboloidIndex,
    SimplexSliceRouter,
    StateCube3D,
    fnv1a_20bit,
)

__all__ = [
    "RealWidelyLinearStuartLandau",
    "ProcrustesBridge",
    "DormantTriggerGate",
    "centered_cosine",
    "linear_cka",
    "knn_overlap",
    "effective_rank",
    "anisotropy",
    "massive_activation_ratio",
    "BipartiteStuartLandauMLP",
    "fold_swiglu_ridge",
    "fold_swiglu_jacobian_fixed",
    "fold_swiglu_orig_buggy",
    "resolvent_invert",
    "tau_death",
    "classify_head_species",
    "LeakyIntegratorBank",
    "DLinOSSLayer",
    "HigherOrderTriadicSL",
    "InertialStuartLandau",
    "DelayCoupledSL",
    "LinearDeltaNetMemory",
    "TapReplayEngine",
    "CertifiedWriteGate",
    "OscillatorySequenceMixer",
    "apply_rot_2d_rows",
    "apply_rot_3d_rows",
    "apply_rot_4d_rows",
    "build_explicit_block_rotation_matrix",
    "CellEvent",
    "CellLogMonoid",
    "ParaboloidIndex",
    "SimplexSliceRouter",
    "StateCube3D",
    "fnv1a_20bit",
]
