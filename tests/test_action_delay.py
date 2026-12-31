import torch

from ucnrl.sim.action_delay import ActionDelay


def _acts(v: int, n: int = 3) -> torch.Tensor:
    return torch.full((n, 2), v, dtype=torch.int64)


def test_fixed_delay_and_reset_clears_queue() -> None:
    d = ActionDelay(3, 2, 2, 2, "cpu", seed=0)
    out = [int(d(_acts(v))[0, 0]) for v in (1, 2, 3, 4)]
    assert out == [0, 0, 1, 2]
    d.reset_rows(torch.tensor([True, False, False]))
    o = d(_acts(5))
    assert o[0, 0] == 0 and o[1, 0] == 3


def test_reset_accepts_a_slice() -> None:
    d = ActionDelay(4, 2, 1, 1, "cpu", seed=0)
    d(_acts(3, 4))
    d.reset_rows(slice(None))
    assert int(d(_acts(5, 4))[0, 0]) == 0


def test_random_delay_stays_in_range_and_zero_delay_passes_through() -> None:
    d = ActionDelay(512, 1, 1, 3, "cpu", seed=1)
    assert set(d.lat.tolist()) == {1, 2, 3}
    z = ActionDelay(4, 2, 0, 0, "cpu", seed=0)
    assert torch.equal(z(_acts(7, 4)), _acts(7, 4))
