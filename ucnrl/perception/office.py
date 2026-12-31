"""Which of the game's four offices this is. On 3 of 100 nights another one than usual comes (#1172: 1, 2 or 3 on a die of a hundred), and Helpy sits somewhere else
there: the five such nights without game memory were lost, one of them without a single coin of his (2026-12-27).

Told from the first pictures of the night, while the view is still at the far left: a thumbnail of each rare office (offices.npz, from 8 recorded nights) fits its own
with 0.82 to 0.99 and the usual office with 0.54 at most."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

SIZE, FITS = (64, 36), 0.7
FROM, UNTIL = 12, 54  # game loops: the night has faded in, and nobody has turned the view yet


def flat(img: np.ndarray) -> np.ndarray:
    v = cv2.resize(img, SIZE, interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    v -= v.mean()
    return v / (np.linalg.norm(v) + 1e-6)


class Office:
    """``now``: 0 the usual one, or the ``setting`` of the game, 1 to 3."""

    def __init__(self) -> None:
        self.rare = np.load(Path(__file__).with_name("offices.npz"))["flat"]
        self.now = 0

    def reset(self) -> None:
        self.now = 0

    def update(self, img: np.ndarray, loop: float) -> int:
        """``img``: the picture of this game loop."""
        if self.now == 0 and FROM <= loop < UNTIL:
            fit = self.rare @ flat(img)
            if fit.max() > FITS:
                self.now = int(fit.argmax()) + 1
        return self.now
