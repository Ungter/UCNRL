"""How far the office is panned, measured in the picture: blocks of it are looked for in a panorama of the office (office_pan.npz, from 75 recorded nights; the one of the rare office 3 from
one night). On two other nights in office 3 it is right to 5 px where it is sure, on 91 and 44 % of the open desks. Without it the reckoned view was 59 px off there all night, and the pointer lay on Nightmarionne (40.1 s, session 109).

``bridge/own.py`` follows the view from the pointer. Each time it starts or stops turning may cost ten or fifteen px, and up to AI 40, where the view stays in the
middle, nothing takes that back: it was 60 to 120 px off within a minute (2026-12-28), and Nightmare BB must not be lit beyond 336. The network of body.py
knows the pan to 20 px and is wrong for seconds at a time; this is right to 6 px on nine pictures of ten in which it is sure (MARGIN), two thirds of those of an
open desk. Behind the mask or a scare it is seldom sure.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

SIZE = (640, 180)  # of the picture that is compared: 3 game px of 1920x1080 a column
STEP, PANS = 3, 195  # 0..582
BLOCK, XS, YS = (64, 30), range(16, 561, 72), range(18, 130, 28)  # (above the bars, the mask's and the screen's strip)
MARGIN = 0.04
# What it says and by how much the view is farther to the right: the picture is bent, and the panorama is mostly made of pictures from 450 on. 49,700 pictures of 71 nights in which the view
# stood, the same on every night to 1 px. (Where Nightmare BB lies from 337 on it said 329, and four lights at 340 ended nights)
BENT = ((0.0, 260.0, 340.0, 420.0, 460.0, 500.0, 540.0, 580.0), (0.0, 8.0, 8.0, 5.0, 3.0, 1.0, 0.0, 0.0))


def contrast(grey: np.ndarray) -> np.ndarray:
    """Local contrast: the office flickers and darkens."""
    g = grey.astype(np.float32)
    d = g - cv2.GaussianBlur(g, (0, 0), 6)
    return np.clip(d / (np.sqrt(cv2.GaussianBlur(d * d, (0, 0), 8)) + 3.0), -3.0, 3.0)


def free_contrast(grey: np.ndarray, free: np.ndarray) -> np.ndarray:
    """``contrast`` of the pixels that are free (1.0) alone: the covered ones (0.0) neither lend nor take."""
    g = grey.astype(np.float32)
    d = (g - cv2.GaussianBlur(g * free, (0, 0), 6) / (cv2.GaussianBlur(free, (0, 0), 6) + 1e-3)) * free
    return np.clip(d / (np.sqrt(cv2.GaussianBlur(d * d, (0, 0), 8) / (cv2.GaussianBlur(free, (0, 0), 8) + 1e-3)) + 3.0), -3.0, 3.0)


def small(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(cv2.resize(img, SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)


class PanMeter:
    def __init__(self) -> None:
        z = np.load(Path(__file__).with_name("office_pan.npz"))
        self.panos = {int(k[4:]): z[k].astype(np.float32) / 64.0 for k in z.files}  # office (office.py) -> its panorama
        self.seen: Optional[np.ndarray] = None  # the picture last measured, as ``contrast`` has it (face.py goes on with it)
        z = np.load(Path(__file__).with_name("minireenas.npz"))["bits"]
        self.beside = 1.0 - np.unpackbits(z, axis=1)[:, :SIZE[0]].astype(np.float32)  # 1 where the Minireenas leave the office to be seen

    def __call__(self, img: np.ndarray, office: int = 0, minireenas: bool = False) -> Tuple[float, float]:
        """BGR picture of the office -> (pan in game px, how much better it fits there than anywhere else). ``minireenas``: they stand before it, on the screen and not in the office, so they
        look the same at every view: three quarters of the picture that said nothing or 525. They are there a sixth of the time at 20, the view was 40 px off behind them, and the pointer lay on
        Nightmarionne (125.4 s, session 115). Beside them it is sure on 96 % of the pictures from 450 on, right to 2 px on 99 of 100 (907 sure ones, none 20 off); left of that hardly tried."""
        pano = self.panos.get(office)
        if pano is None:
            return 0.0, 0.0
        f = self.seen = free_contrast(small(img), self.beside) if minireenas else contrast(small(img))
        w, h = BLOCK
        fits, count = np.zeros(PANS, np.float32), 0.0
        for y in YS:
            row = pano[y:y + h]
            for x in XS:
                free = self.beside[y:y + h, x:x + w] if minireenas else None
                part = 1.0 if free is None else float(free.mean())
                if part < 0.3:
                    continue
                r = cv2.matchTemplate(row[:, x:x + w + PANS - 1], f[y:y + h, x:x + w], cv2.TM_CCOEFF_NORMED, mask=free if part < 1.0 else None)[0]
                fits += part * np.maximum(np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0), 0.0) ** 2
                count += part
        fits /= count
        k = int(fits.argmax())
        pan = float(STEP * k)
        return min(580.0, pan + float(np.interp(pan, *BENT))), float(fits[k] - fits[np.abs(np.arange(PANS) - k) > 6].max())


def build(pictures: np.ndarray, pans: np.ndarray) -> np.ndarray:
    """Grey pictures [n, 180, 640] of an open desk at known pans -> the panorama."""
    acc, cnt = np.zeros((SIZE[1], SIZE[0] + PANS + 1), np.float32), np.zeros(SIZE[0] + PANS + 1, np.float32)
    for g, p in zip(pictures, pans):
        a = int(round(p / STEP))
        acc[:, a:a + SIZE[0]] += contrast(g)
        cnt[a:a + SIZE[0]] += 1
    return np.clip(acc / np.maximum(cnt, 1) * 64.0, -127, 127).astype(np.int8)
