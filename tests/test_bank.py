"""Nights put aside and taken up again (ucnrl/train/bank.py)."""
import pytest
import torch

from ucnrl.sim.env import SimConfig
from ucnrl.sim.public_memory import SIM_OBS_DIM, V7_FROM

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA simulator")
N = 37


def _env(level):
    from ucnrl.sim.cohort_env import CohortEnv

    ai = torch.full((N, 50), level, dtype=torch.int32, device="cuda")
    return CohortEnv(SimConfig(num_envs=N, frame_skip=1, device="cuda", enable_xor=False, auto_reset=True, mouse_travel_frames=3, action_delay_frames=0,
                               action_delay_max=2, seed=3, public_memory=True, mem_version=7, early_clicks=3, mask_blind=1, cam_static=True, flip_light=True,
                               mask_pointer=2, hear_model=True, see_model=True), [(0, N, {})], ai)


def _play(env, st, n):
    for _ in range(n):
        a = torch.zeros((N, 10), dtype=torch.long, device="cuda")
        a[:, 2] = a[:, 3] = 1
        o, p, m, _, d, _ = env.step(a)
        st.update(obs=o.clone(), priv=p.clone(), mask=m.clone(), done=d.clone())
    return st


def test_a_night_taken_up_is_the_one_put_aside_at_the_rows_own_level() -> None:
    from ucnrl.train.bank import StateBank

    env = _env(1)
    o, p, m = env.reset()
    st = _play(env, {"obs": o, "priv": p, "mask": m, "done": torch.zeros(N, dtype=torch.bool, device="cuda")}, 700)
    st = {k: v.clone() for k, v in st.items()}
    bank = StateBank(env, st, per_bin=8)
    alive = ~st["done"] & (st["obs"][:, 0] * 16200 > 640)
    assert alive.sum() > 20
    bank.put(st, torch.full((N,), 1), most=8)
    assert int(bank.count[1]) == 8 and int(bank.count.sum()) == 8
    was = bank.kept["obs"][8:16].clone()
    frame = env.mem.frame.clone()
    env.set_ai_levels(torch.full((N, 50), 5, dtype=torch.int32))
    env.reset()
    o, p, m = env.get_observations()
    st.update(obs=o.clone(), priv=p.clone(), mask=m.clone(), done=torch.zeros(N, dtype=torch.bool, device="cuda"))
    n = bank.take(st, torch.full((N,), 5), share=1.0, younger=512)
    assert n == N and not bank.fresh.any()
    at = SIM_OBS_DIM + V7_FROM
    assert torch.allclose(st["obs"][:, at], torch.full((N,), 5 / 77, device="cuda"))  # the level is the row's
    same = (st["obs"].unsqueeze(1) == was.unsqueeze(0))
    same[..., at] = True
    assert same.all(-1).any(1).all()  # every row holds one of the nights put aside
    assert (env.mem.frame == 700).all() and (frame[alive] == 700).all()
    clock = env.get_observations()[0][:, 0]  # the simulator itself went there too
    assert torch.allclose(clock, st["obs"][:, 0])
    st = _play(env, st, 60)
    left = ~st["done"] & (st["obs"][:, 0] * 16200 > 100)
    assert left.any() and torch.allclose(st["obs"][left, 0] * 16200, torch.full((int(left.sum()),), 756.0, device="cuda"), atol=6.1)


def test_only_nights_from_their_start_count() -> None:
    from ucnrl.train.bank import StateBank

    env = _env(1)
    o, p, m = env.reset()
    bank = StateBank(env, {"obs": o, "priv": p, "mask": m, "done": torch.zeros(N, dtype=torch.bool, device="cuda")}, per_bin=4)
    bank.fresh[:2] = False
    term = torch.zeros((6, N), dtype=torch.bool, device="cuda")
    term[2, :3] = True
    term[4, 1] = True
    whole = bank.ended(term)
    assert whole.sum(0)[:4].tolist() == [0, 1, 1, 0]
    assert bank.fresh.all()
