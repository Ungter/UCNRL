"""Vectorized 60 FPS Ultimate Custom Night simulator (PyTorch GPU/CPU)."""

from ucnrl.sim.constants import (
    ACTION_HEAD_DIMS,
    CHAR_NAMES,
    FPS,
    NIGHT_FRAMES,
    NUM_ACTION_HEADS,
    NUM_MAIN_CHARS,
    NUM_TOTAL_CHARS,
    TOTAL_ACTION_LOGITS,
)
from ucnrl.sim.env import SimConfig, VectorizedUCNEnv

__all__ = [
    "ACTION_HEAD_DIMS",
    "CHAR_NAMES",
    "FPS",
    "NIGHT_FRAMES",
    "NUM_ACTION_HEADS",
    "NUM_MAIN_CHARS",
    "NUM_TOTAL_CHARS",
    "TOTAL_ACTION_LOGITS",
    "SimConfig",
    "VectorizedUCNEnv",
]
