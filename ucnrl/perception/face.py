"""At which of his four places does Nightmarionne show? By the picture.

The network says how much of him there is to see, not where. For a player who only counts what his pointer has touched (own.Whereabouts) two places can stay equally likely for seconds,
and up to pan 350 no resting spot is off both: the pointer went from one to the other, and he killed (12.8 s in session 112, 15.1 s in session 113). His face is large and bright, so the local
contrast of the picture (pan.py) is laid over how it looks with him at each place (nightmarionne_look.npz, from recorded nights) and how it looks without him (the panorama)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from ucnrl.perception.pan import SIZE, STEP

LEAST, LEAD = 0.25, 0.15  # a place counts from this likeness on, and if it leads the next one by so much


class FaceFinder:
    def __init__(self) -> None:
        here = Path(__file__).parent
        self.pano = np.load(here / "office_pan.npz")["pano0"].astype(np.float32) / 64.0
        z = np.load(here / "nightmarionne_look.npz")
        self.look, self.where = z["look"].astype(np.float32) / 64.0, np.unpackbits(z["where"], axis=2)[:, :, : z["look"].shape[2]].astype(bool)

    def __call__(self, f: np.ndarray, pan: float, beside: Optional[np.ndarray] = None) -> Tuple[int, float]:
        """``f``: ``pan.contrast`` of the small picture of the usual office, ``pan``: its view in game px, ``beside``: what counts of it (PanMeter.beside, while the Minireenas stand there)
        -> (place 1-4, or 0 if it can't be said; how well it fits)."""
        k = min(self.pano.shape[1] - SIZE[0], max(0, int(round(pan / STEP))))
        fits = np.full(4, -1.0)
        for q in range(4):
            m = self.where[q][:, k:k + SIZE[0]]
            m = m & (beside > 0.5) if beside is not None else m
            if m.sum() < 1500:  # (so little of this place is in the picture)
                continue
            bare = self.pano[:, k:k + SIZE[0]][m]
            new, he = f[m] - bare, self.look[q][:, k:k + SIZE[0]][m] - bare
            new, he = new - new.mean(), he - he.mean()
            fits[q] = float(new @ he) / (float(np.linalg.norm(new) * np.linalg.norm(he)) + 1e-6)
        best = int(fits.argmax())
        lead = fits[best] - np.delete(fits, best).max()
        return (best + 1 if fits[best] > LEAST and lead > LEAD else 0), float(fits[best])
