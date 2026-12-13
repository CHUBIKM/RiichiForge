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

from .env import API_VERSION, VectorEnv, make

__all__ = [
    "API_VERSION",
    "VectorEnv",
    "make",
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
