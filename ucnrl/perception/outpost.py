"""A sense in a process of its own.

In one process with the control loop the eyes and ears took turns with it at Python's lock: the loop took 16 ms instead of 8, up to a
tenth of the game's loops were missed, and sounds came half a second later (live, 2026-12-24). An outpost has its own interpreter
and shares a small board of numbers with the player: he writes what it has to know, it writes what it notices.
"""

from __future__ import annotations

import multiprocessing as mp
import time
from typing import Callable

import numpy as np

# The board: orders and state first, then IN values from the player, then OUT values for him
ASKED, ANSWERED, HALT, READY, COUNT, MS = range(6)
IN = slice(6, 14)
OUT = slice(14, 14 + 164)  # the 148 observation slots, a spare one, the four numbers on the screen (hud.py), the eleven coin spots (coins.py)
# What a player without game memory needs (bridge/own.py), read as it is (times don't fit into 32 bits): when the night began, how many marks say so,
# when the clock was last seen; when the picture was presented, the answers of body.py with their certainty, does nothing cover it; the MUTE CALL button,
# whether the picture shows the coins, and which office it is; the pan as measured, how sure, and in the picture of when (pan.py); the wet floor sign in that picture (sign.py);
# how pink Bonnet's place is (bonnet.py); at which place the picture of `pan` shows Nightmarionne (face.py);
# how bright the power digits are (sign.py)
OWN = slice(OUT.stop, OUT.stop + 32)


class Outpost:
    """``work(board, *args)`` runs in the new process until ``on_duty(board)`` says no."""

    def __init__(self, work: Callable, *args) -> None:
        ctx = mp.get_context("spawn")
        raw = ctx.RawArray("d", OWN.stop)
        self.board = np.frombuffer(raw)
        self.proc = ctx.Process(target=_begin, args=(raw, work, args), daemon=True, name=work.__name__)

    def start(self, wait_s: float = 60.0) -> None:
        self.proc.start()
        end = time.perf_counter() + wait_s
        while not self.board[READY]:
            if not self.proc.is_alive() or time.perf_counter() > end:
                raise RuntimeError(f"{self.proc.name} did not start (exit code {self.proc.exitcode})")
            time.sleep(0.05)

    def ask(self) -> None:
        """Start over. Until it has, ``out`` is all zero."""
        self.board[ASKED] += 1

    @property
    def out(self) -> np.ndarray:
        if self.board[ANSWERED] != self.board[ASKED]:
            return np.zeros(OUT.stop - OUT.start, np.float32)
        return self.board[OUT].astype(np.float32)

    def stop(self) -> None:
        self.board[HALT] = 1
        if self.proc.pid is not None:
            self.proc.join(timeout=2.0)


def _begin(raw, work: Callable, args: tuple) -> None:
    from ucnrl.bridge.ucn_memory import raise_priority

    raise_priority(False)
    work(np.frombuffer(raw), *args)


def on_duty(board: np.ndarray) -> bool:
    """False once the player has stopped, or was killed: Windows doesn't end the children of a killed process."""
    return not board[HALT] and mp.parent_process().is_alive()


def told_to_start_over(board: np.ndarray, have: float) -> bool:
    return board[ASKED] != have


def answer(board: np.ndarray) -> float:
    """Wipe the board's output for the new start; returns the number to compare with from now on."""
    asked = float(board[ASKED])
    board[OUT] = 0.0
    board[OWN][3:] = 0.0  # (when the night began stays true)
    board[ANSWERED] = asked
    return asked
