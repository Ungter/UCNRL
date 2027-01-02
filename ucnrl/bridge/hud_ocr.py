"""Sub-millisecond Clickteam bitmap digit OCR for UCN Power %, Clock M:SS.d, Faz-Coins, and Temp."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np

from ucnrl.paths import ROOT

DEFAULT_OCR_ATLAS = ROOT / "calibration_frames" / "hud_digits.npz"


class ClickteamHUDOCR:
    """Reads exact Power %, Clock seconds, Faz-Coins, and Temperature from 1280x720 grayscale frames."""

    def __init__(self, atlas_path: Path = DEFAULT_OCR_ATLAS) -> None:
        self.pwr_tpls: Dict[str, np.ndarray] = {}
        self.clk_tpls: Dict[str, np.ndarray] = {}
        if atlas_path.exists():
            data = np.load(str(atlas_path))
            for k in data.files:
                if k.startswith("pwr_"):
                    self.pwr_tpls[k[4:]] = data[k].astype(np.float32)
                elif k.startswith("clk_"):
                    self.clk_tpls[k[4:]] = data[k].astype(np.float32)

    @property
    def ready(self) -> bool:
        return len(self.pwr_tpls) == 10 and len(self.clk_tpls) == 10

    def _match_thin(self, patch: np.ndarray, box: tuple[int, int, int, int], allowed: str = "0123456789") -> str:
        x, y, w, h = box
        g = cv2.resize(patch[y : y + h, x : x + w].astype(np.float32), (12, 18), interpolation=cv2.INTER_AREA)
        g = (g - g.mean()) / (g.std() + 1e-5)
        return max(allowed, key=lambda k: float((g * self.clk_tpls[k]).mean()))

    def read_power(self, gray: np.ndarray) -> Optional[int]:
        if len(self.pwr_tpls) < 10:
            return None
        p_roi = (gray[598:638, 20:108] > 180).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(p_roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = sorted(
            [cv2.boundingRect(c) for c in cnts if cv2.boundingRect(c)[3] >= 18 and cv2.boundingRect(c)[2] >= 5],
            key=lambda b: b[0],
        )
        if not (1 <= len(boxes) <= 3):
            return None
        digits = []
        for x, y, w, h in boxes:
            g = (cv2.resize(p_roi[y : y + h, x : x + w], (20, 28), interpolation=cv2.INTER_AREA) > 127).astype(np.float32)
            digits.append(max(self.pwr_tpls.keys(), key=lambda k: float((g == self.pwr_tpls[k]).mean())))
        val = int("".join(digits))
        return val if 0 <= val <= 100 else None

    def read_clock_sec(self, gray: np.ndarray) -> Optional[float]:
        if len(self.clk_tpls) < 10:
            return None
        patch = gray[50:72, 1195:1268]
        thr = max(55.0, float(np.median(patch)) + 45.0)
        m = (patch > thr).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = sorted(
            [cv2.boundingRect(c) for c in cnts if cv2.boundingRect(c)[3] >= 9 and cv2.boundingRect(c)[2] >= 3],
            key=lambda b: b[0],
        )
        if len(boxes) != 4:
            return None
        mins = int(self._match_thin(patch, boxes[0], allowed="01234"))
        s_tens = int(self._match_thin(patch, boxes[1], allowed="012345"))
        s_ones = int(self._match_thin(patch, boxes[2], allowed="0123456789"))
        tenths = int(self._match_thin(patch, boxes[3], allowed="0123456789"))
        sec = mins * 60.0 + s_tens * 10.0 + s_ones + tenths * 0.1
        return sec if 0.0 <= sec <= 275.0 else None

    def read_coins(self, gray: np.ndarray) -> Optional[int]:
        if len(self.clk_tpls) < 10:
            return None
        patch = gray[42:78, 92:155]
        thr = max(48.0, float(np.median(patch)) + 34.0)
        m = (patch > thr).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = sorted(
            [cv2.boundingRect(c) for c in cnts if cv2.boundingRect(c)[3] >= 12 and cv2.boundingRect(c)[2] >= 4],
            key=lambda b: b[0],
        )
        if not (1 <= len(boxes) <= 2):
            return None
        val = int("".join(self._match_thin(patch, b) for b in boxes))
        return val if 0 <= val <= 99 else None

    def read_temp(self, gray: np.ndarray) -> Optional[int]:
        if len(self.clk_tpls) < 10:
            return None
        patch = gray[664:708, 1185:1248]
        med = float(np.median(patch))
        if med > 110.0:
            # Bright white floor tile behind digits (e.g., office checkered edge) -> skip ambiguous frame
            return None
        thr = max(65.0, med + 45.0)
        m = (patch > thr).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = sorted(
            [cv2.boundingRect(c) for c in cnts if cv2.boundingRect(c)[3] >= 18 and cv2.boundingRect(c)[2] >= 5],
            key=lambda b: b[0],
        )
        if not (2 <= len(boxes) <= 3):
            return None
        val = int("".join(self._match_thin(patch, b) for b in boxes))
        return val if 60 <= val <= 125 else None
