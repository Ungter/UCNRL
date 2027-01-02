"""Where the MUTE CALL button stands, without seeing it.

It looks random, but it runs to and fro along a fixed path at a fixed speed while it is hidden, and stands still while a call shows it. So its place follows from the time and from
how long it has been shown before. Counted as the player can count it, a click at the place hits 91 of 100 times and a second one two loops further along 96 (993 calls of sessions 111 to
123). The eyes never find it over the usage bar at the lower left (0 of 260 pictures of one call) and seldom over the mask's bar. The click then went nowhere, the player took the call for
muted, and it rang on (27 of 978 calls, not all for this reason): Music Man came, with him no fan, no generator and no air conditioner, and the heat brought Jack-O-Chica (193.4 s at 77,
session 123)."""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

CORNER = (935.0, 65.0)  # where the path begins, in game px on the screen: the button's middle
STEPS = np.array([(-802, 11), (-9, 371), (903, -10), (0, 317), (-912, -9), (-8, 213), (1069, 14), (528, 1), (5, -228), (-457, 3), (-6, -296), (294, 4), (6, -187), (-682, -3), (-9, -111), (715, 18),
                  (-3, -103), (-608, -4)], float)
SPEED = 12.434  # game px a loop, measured on sessions 113 to 116
_LEN = np.hypot(STEPS[:, 0], STEPS[:, 1])
_FAR = np.concatenate([[0.0], np.cumsum(_LEN)])
_AT = np.array(CORNER) + np.concatenate([[[0.0, 0.0]], np.cumsum(STEPS, 0)])
EVERY = 1200  # loops between two calls: Phone Guy's 20 s tick
HALF = (60.0, 15.0)  # of the button


def place(hidden) -> np.ndarray:
    """Its middle in game px on the screen after so many loops in which it was hidden."""
    s = np.abs(np.asarray(hidden, float) * SPEED) % (2 * _FAR[-1])
    s = np.where(s > _FAR[-1], 2 * _FAR[-1] - s, s)
    i = np.clip(np.searchsorted(_FAR, s, side="right") - 1, 0, len(_LEN) - 1)
    return _AT[i] + STEPS[i] * ((s - _FAR[i]) / _LEN[i])[..., None]


_LINE = place(np.arange(0.0, _FAR[-1] / SPEED, 0.25))  # a point every 3 px


def snap(x: float, y: float) -> Tuple[float, float]:
    """Where the eyes have it, moved onto its path. Under the heat and a fading flash they are right to 5 px across and 17 to 35 too high, and it is only 31 high: at 77 five of the eleven calls
    at 140 s were clicked over its upper edge and rang on (sessions 121 to 124)."""
    off = np.hypot(_LINE[:, 0] - x, _LINE[:, 1] - y)
    k = int(off.argmin())
    return tuple(_LINE[k].tolist()) if off[k] < 50.0 else (x, y)


class PhoneButton:
    def __init__(self) -> None:
        self.stays = 300  # loops for which a call shows it: 300 - 2 x AI
        self.shown = 0.0  # loops so far in which calls have shown it
        self.since: Optional[int] = None  # the first loop of the call that shows it now
        self.begun, self.sighted = 0.0, False  # ``shown`` when the newest call began; the eyes have had the button in it
        self.last, self.loop = -1, 0
        self.second = (-99, (0.0, 0.0))  # the loop of the last click on it, and where a second one goes: the hand clicks twice
        self.doubts: List[float] = []  # by how many loops more or less it would have been shown, had the last clicks done the opposite of what they seem to have done

    def _over(self, loop: int) -> None:
        took = min(max(0, loop - self.since), self.stays)
        if took < self.stays:
            self.doubts = self.doubts[-3:] + [float(self.stays - took)]
        self.shown += took
        self.since = None

    def step(self, loop: int) -> None:
        self.loop = loop
        if self.since is not None and loop >= self.since + self.stays:
            self._over(loop)

    def rings(self, loop: int, ai: int) -> None:
        """A call is told of: it began on the last 20 s tick."""
        self.stays, start = max(20, 300 - 2 * ai), (loop - 1) // EVERY * EVERY + 1
        if start > max(1, self.last) and loop - start < self.stays:
            self.since = self.last = start
            self.begun, self.sighted = self.shown, False

    def at(self) -> Optional[Tuple[float, float]]:
        """Its middle in game px on the screen while a call shows it, and for a moment behind a click that may have missed it."""
        if self.since is None:
            return self.second[1] if self.loop - self.second[0] <= 8 and not self.sighted else None
        return tuple(place(self.since - 1 - self.shown).tolist())

    def seen(self, x: float, y: float) -> None:
        """The eyes have it there: that puts the count right, if a click was taken for a hit or a call wasn't noticed. Also just behind the click that ended the call: at 77 that
        comes before the eyes are sure, the count was hardly ever put right, and by the call at 100 s it was 5 loops off (session 125)."""
        if self.last < 0 or self.sighted or self.loop - self.last >= self.stays + 10:
            return
        near = np.arange(-30.0, 31.0)
        # (it passes every place twice, there and back: so first a little off, then what a click may have done, then anything up to a whole call that nobody heard)
        for by in (near, *(near + d for d in self.doubts[::-1]), np.arange(-self.stays - 30.0, self.stays + 31.0)):
            off = np.abs(place(self.last - 1 - self.begun - by) - snap(x, y)).max(1)
            if off.min() < 20.0:
                self.shown += float(by[off.argmin()])
                self.begun += float(by[off.argmin()])
                self.doubts, self.sighted = self.doubts[-1:] if self.since is None else [], True  # (the click of just now may still have missed)
                return

    def click(self, loop: int, x: float, y: float) -> None:
        at = None if self.since is None else self.at()
        if at is not None and abs(x - at[0]) < HALF[0] and abs(y - at[1]) < HALF[1]:
            self.second = (loop, tuple(place(self.since + 1 - self.shown).tolist()))
            self._over(loop)
        elif at is not None:
            self.doubts = self.doubts[-3:] + [float(loop - self.since - self.stays)]
