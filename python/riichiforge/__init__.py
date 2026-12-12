"""Public RiichiForge rules API. Loading this module requires neither Torch nor CUDA."""

from mahjong_core import (
    OBSERVATION_SHAPE,
    OBSERVATION_VERSION,
    EndReason,
    MatchEngine,
    MeldKind,
    PendingKind,
    Phase,
    ReactionKind,
    RiichiEngine,
    TurnActionKind,
)

__all__ = [
    "OBSERVATION_SHAPE",
    "OBSERVATION_VERSION",
    "EndReason",
    "MatchEngine",
    "MeldKind",
    "PendingKind",
    "Phase",
    "ReactionKind",
    "RiichiEngine",
    "TurnActionKind",
]
