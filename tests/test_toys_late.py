"""Toy Bonnie and Toy Chica are now and then seen very late (sim/seeing.py, SeeingModel.TOYS)."""

from __future__ import annotations

import torch

from ucnrl.sim.seeing import SeeingModel


def test_one_toy_in_seven_is_seen_50_to_170_frames_late_and_nobody_else() -> None:
    n = 4000
    torch.manual_seed(3)
    m = SeeingModel(n, "cpu", {k: [0, 1, 0.0, 0.0, 1, 0.0, 1, 1.0, 0] for k in (61, 63, 87)})
    o = torch.zeros(n, 148)
    o[:, 0] = 0.5
    m.step(o, torch.ones(n, dtype=torch.bool))
    o[:, [61, 63, 87]] = 1.0
    first = torch.full((n, 3), 999.0)
    for f in range(1, 201):
        seen = m.step(o)[:, [61, 63, 87]] > 0.5
        first = torch.where(seen & (first > 998), float(f), first)
    late = first > 40
    assert not late[:, 2].any() and bool((first < 173).all())
    for k in (0, 1):
        x = first[late[:, k], k]
        assert 0.12 < late[:, k].float().mean() < 0.16 and x.min() >= 50 and abs(x.mean() - 110) < 8
