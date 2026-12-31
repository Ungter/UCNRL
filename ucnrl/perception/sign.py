"""Is the wet floor sign by the right door? It is bright yellow and stands on a dark floor, so it needs no network.

Whoever reads no game memory moves it with a double click, and one of those in three does nothing. He believed in it all the same: Rockstar Chica stood behind the right door that he
thought was guarded, and the next raise was the end (34.0 and 49.0 s at 20, sessions 104 and 106). Up to pan 1805 the right place is in every picture from pan 100 on, the left one hardly
ever, so only the right one is looked at. On 5,900 pictures of 17 nights "gone" was never wrong while the view stood still, "there" 7 times."""

from __future__ import annotations

import numpy as np

PLACE = (1805.0, 2020.0, 800.0, 960.0)  # left, right, top, bottom in the office's own px (1920x1080), with 45 px of room for a view that is a little off
FROM_PAN = 100.0
YELLOW, NONE = 0.12, 0.005  # share of the place that is yellow
DARK, LIT = 12.0, 10.0  # the bare floor is darker than the first, and a picture that shows anything is brighter than the second


def by_the_right_door(img: np.ndarray, pan: float) -> int:
    """``img``: 1280x720, BGR, of the office with the screen down -> 1: it is there, -1: it isn't, 0: can't be said."""
    if pan < FROM_PAN:
        return 0
    a, b, c, d = PLACE
    p = img[int(c / 1.5):int(d / 1.5), int((a - pan) / 1.5):int((b - pan) / 1.5)].astype(np.float32)
    blue, green, red = p[..., 0], p[..., 1], p[..., 2]
    share = float(((np.minimum(red, green) > 1.7 * blue + 8.0) & (green > 0.55 * red)).mean())
    if share > YELLOW:
        return 1
    return -1 if share < NONE and p.mean() < DARK and img[60:600:4, ::4].mean() > LIT else 0
