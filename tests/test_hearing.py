"""The training model of the ears: late, sometimes missing, off again with the truth."""

from __future__ import annotations

import torch

from ucnrl.sim.hearing import EARS, HearingModel


def test_sounds_come_late_leave_with_the_truth_and_other_slots_stay() -> None:
    torch.manual_seed(0)
    n = 4000
    m, o = HearingModel(n, "cpu"), torch.rand(n, 148)
    o[:, list(EARS)] = 0.0
    seen = []
    for t in range(200):
        x = o.clone()
        if 20 <= t < 150:
            x[:, 73] = 1.0
            x[:, 72] = (t - 19) / 170
        y = m.step(x)
        rest = [k for k in range(148) if k not in EARS]
        assert torch.equal(y[:, rest], x[:, rest]) and torch.equal(m.now(x), y)
        seen.append(y[:, [72, 73]])
    s = torch.stack(seen)
    first = (s[:, :, 1] > 0).float().argmax(0)
    got = (s[:, :, 1] > 0).any(0)
    lo, hi, miss, tail = EARS[73]
    assert abs(float((~got).float().mean()) - miss) < 0.01
    assert int(first[got].min()) >= 20 + lo and int(first[got].max()) <= 20 + hi
    assert not (s[150 + int(tail):, :, 1] > 0).any()
    b = s[100, :, 0]
    assert float((b == 81 / 170).float().mean()) > 0.95  # Ballora's progress is right once she is heard
    m.step(o, new_night=torch.ones(n, dtype=torch.bool))
    assert (m.now(o)[:, list(EARS)] > 0).sum() < 10  # nothing carries over (a few approaches of Ballora are imagined)


def test_every_slot_but_the_pots_reaches_the_actor() -> None:
    n = 200
    m, o = HearingModel(n, "cpu"), torch.zeros(n, 148)
    o[:, list(EARS)] = 1.0
    for _ in range(300):
        y = m.step(o)
    assert [k for k in EARS if not bool((y[:, k] > 0).any())] == [102, 103]  # the music box had a tail of 0 and was never heard
