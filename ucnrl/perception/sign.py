"""Two signs that need no network: the wet floor sign by the right door, bright yellow on a dark floor, and the two red triangles beside the bars that warn of bad air.

Whoever reads no game memory moves it with a double click, and one of those in three does nothing. He believed in it all the same: Rockstar Chica stood behind the right door that he
thought was guarded, and the next raise was the end (34.0 and 49.0 s at 20, sessions 104 and 106). Up to pan 1805 the right place is in every picture from pan 100 on, the left one hardly
ever, so only the right one is looked at. On 5,900 pictures of 17 nights "gone" was never wrong while the view stood still, "there" 7 times."""

from __future__ import annotations

import numpy as np

PLACE = (1805.0, 2020.0, 800.0, 960.0)  # left, right, top, bottom in the office's own px (1920x1080), with 45 px of room for a view that is a little off
FROM_PAN = 100.0
YELLOW, NONE = 0.12, 0.005  # share of the place that is yellow
TRIANGLES = ((654, 678), (1033, 678))  # their middles in the 1280x720 picture
DARK, LIT = 12.0, 10.0  # the bare floor is darker than the first, and a picture that shows anything is brighter than the second


def bad_air(img: np.ndarray) -> bool:
    """``img``: 1280x720, BGR, screen down -> both triangles are shown (they blink, 10 loops on and 10 off, while the air is below 200, #365 to #370). Seen on 8 of 77,000
    pictures with good air (62 nights, sessions 107 and 111 to 115), most of them behind El Chip's ad and never for longer. Not seeing them says nothing: a scare covers them, and very bad
    air darkens them too."""
    share = []
    for x, y in TRIANGLES:
        p = img[y - 16:y + 14, x - 16:x + 17].astype(np.float32)
        blue, green, red = p[..., 0], p[..., 1], p[..., 2]
        share.append(float(((red > 60.0) & (red > 2.2 * green) & (red > 2.0 * blue)).mean()))
    return min(share) > 0.06 and max(share) < 0.25 and abs(share[0] - share[1]) < 0.06


def digits(img: np.ndarray) -> float:
    """How bright the power digits are, 0 to 255. Bad air darkens the picture and them with it, from 200 down (own.Body.dark_air); the clock stays as it is."""
    p = img[590:645, 20:130].astype(np.float32)
    return float(np.percentile(0.114 * p[..., 0] + 0.587 * p[..., 1] + 0.299 * p[..., 2], 99))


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
