"""Per-night random input latency: an action reaches the game lo..hi frames after the policy picks it."""

from __future__ import annotations

from typing import Optional

import torch


class ActionDelay:
    """Delays each env's actions by its own latency, drawn per night from [lo, hi] (60 FPS frames).

    lo == hi is a fixed delay. A reset clears the row to NOOP (zeros), so a new night never receives the
    previous night's in-flight actions.
    """

    def __init__(self, n: int, heads: int, lo: int, hi: int, device, seed: int) -> None:
        self.n = int(n)
        self.lo = max(0, int(lo))
        self.hi = max(self.lo, int(hi))
        self.device = torch.device(device)
        self.hist = torch.zeros((self.hi + 1, self.n, heads), dtype=torch.int64, device=self.device)
        self.rows = torch.arange(self.n, device=self.device)
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(int(seed) + 7919)
        self.lat = torch.full((self.n,), self.lo, dtype=torch.long, device=self.device)
        self.reset_rows(None)

    def _draw(self) -> torch.Tensor:
        if self.hi == self.lo:
            return torch.full((self.n,), self.lo, dtype=torch.long, device=self.device)
        return torch.randint(self.lo, self.hi + 1, (self.n,), generator=self.gen, device=self.device)

    def reset_rows(self, rows: Optional[torch.Tensor]) -> None:
        """rows: None (all), a slice, a bool mask or an index tensor. No host sync for masks."""
        new = self._draw()
        if rows is None:
            self.hist.zero_()
            self.lat = new
            return
        if isinstance(rows, slice):
            rows = torch.arange(self.n, device=self.device)[rows]
        rows = rows.to(self.device)
        if rows.dtype != torch.bool:
            m = torch.zeros(self.n, dtype=torch.bool, device=self.device)
            m[rows] = True
            rows = m
        self.hist.mul_((~rows).view(1, -1, 1).to(self.hist.dtype))
        self.lat = torch.where(rows, new, self.lat)

    def __call__(self, actions: torch.Tensor) -> torch.Tensor:
        self.hist = torch.roll(self.hist, 1, dims=0)
        self.hist[0] = actions
        return self.hist[self.lat, self.rows].contiguous()
