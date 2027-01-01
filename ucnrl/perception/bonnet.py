"""Bonnet, seen: he walks through the office for 277 loops, 10 px a loop, in plain sight, and where he is follows from the clock (own.bonnet_x).

The ears tell of him 24 loops behind his tick, but a door, a knock on a shut vent or a coin on the same sound channel can swallow his voice, and then nobody told of him: he ended two of eight lost
nights that way, each time on his first visit (58.6 and 63.7 s, session 112). Two signs, for what hides one seldom hides the other: the eyes' own answer, which is good through the mask's holes and half
blind on the open desk, and how pink the place is that he fills by the clock, which is the other way round.
"""

from __future__ import annotations

import numpy as np

from ucnrl.bridge.own import BONNET, bonnet_x

FROM, UNTIL = 40, 215  # loops behind his tick in which he counts: before the ears know better, after that he is all but out of the picture
PINK = 0.10  # share of that place


def pink(img: np.ndarray, loop: float, pan: float) -> float:
    """``img``: 1280x720, BGR, of the office with the screen down -> how much of the place that he would fill now is pink; 0 if too little of it is in the picture."""
    if not FROM <= (loop - BONNET[0]) % 300 <= UNTIL:
        return 0.0
    x = bonnet_x(int(loop)) - pan
    a, b = int(max(0.0, (x - 130.0) / 1.5)), int(min(1280.0, (x + 340.0) / 1.5))
    if b - a < 40:
        return 0.0
    p = img[293:640:3, a:b:3].astype(np.float32)
    blue, green, red = p[..., 0], p[..., 1], p[..., 2]
    return float(((red > 45.0) & (red > 1.55 * green) & (red > 1.15 * blue) & (blue > 1.02 * green)).mean())


class Crossing:
    """Is he there, though nobody heard him?"""

    FOR, GAP = 8, 12  # loops for which it has to be seen; loops without a sight until he is gone
    VOICE = 31  # his voice is known by then, 22 to 27 loops behind his tick; what is said of him later is only a guess (cues.Unheard)
    AGAIN = 3880  # he comes back 3,900 loops behind his last visit at the earliest (cues.Unheard): that rules out most of the ticks on which something else looks like him

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.heard, self.came = -9999, -9999  # ticks: when the ears told of him last, when he came last by eyes or ears
        self.began, self.last, self.on = -1, -999, False  # first and last loop of this sight

    def update(self, loop: int, seen: float, rosy: float, heard: bool) -> bool:
        """``seen``: the eyes' probability, ``rosy``: ``pink`` of an open desk that nothing covers."""
        since = (loop - BONNET[0]) % 300
        tick = loop - since
        if heard and since < self.VOICE:
            self.heard = self.came = tick
        if heard or self.heard == tick or 0 < tick - self.came < self.AGAIN or not FROM <= since <= UNTIL:
            self.began, self.on = -1, False
            return False
        if seen > 0.5 or rosy > PINK:
            self.began, self.last = self.began if self.began >= 0 else loop, loop
            self.on = self.on or loop - self.began >= self.FOR
            self.came = tick if self.on else self.came
        elif loop - self.last > (self.GAP if self.on else 3):
            self.began, self.on = -1, False
        return self.on
