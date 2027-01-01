"""The scripted teacher for UCN Unlocked (ucnrl/agents/windows.py)."""
import pytest
import torch

from ucnrl.agents.policy import _HEAD_SLICES
from ucnrl.sim import constants as K
from ucnrl.sim.env import SimConfig

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA simulator")


def test_the_teacher_gets_the_death_coin_used_by_25_s() -> None:
    """Only those who matter for the monitor are in the night: raises of one frame pay a coin each, and nobody kills on them."""
    from ucnrl.agents.windows import WindowTeacher
    from ucnrl.sim.cohort_env import CohortEnv

    n = 64
    ai = torch.zeros((n, 50), dtype=torch.int32, device="cuda")
    for c in (K.CHAR_FREDDY, K.CHAR_GOLDEN_FREDDY, K.CHAR_NIGHTMARE_BB, K.CHAR_HELPY, K.CHAR_PHANTOM_BB, K.CHAR_OMC, K.CHAR_FUNTIME_FOXY, K.CHAR_BB, K.CHAR_JJ,
              K.CHAR_ENNARD, K.CHAR_NIGHTMARE_FREDBEAR, K.CHAR_NIGHTMARE):
        ai[:, c] = 70
    env = CohortEnv(SimConfig(num_envs=n, frame_skip=1, device="cuda", enable_xor=False, auto_reset=False, mouse_travel_frames=3, action_delay_frames=0, action_delay_max=2, seed=5,
                              public_memory=True, mem_version=8, early_clicks=3, mask_blind=1, cam_static=True, flip_light=True, mask_pointer=2, hear_model=True, see_model=True), [(0, n, {})], ai)
    teacher = WindowTeacher(env.mem, "cuda")
    teacher.guide[:] = True
    obs, _, mask = env.reset()
    true, prev = obs[:, :148].clone(), torch.zeros((n, 10), dtype=torch.long, device="cuda")
    for f in range(1560):
        label = teacher.act(obs, true, mask, prev)
        m = teacher.force(mask, label)
        assert m.any(1).all()
        act = torch.where(label >= 0, label, 0)
        legal = torch.stack([m[torch.arange(n), a + act[:, h]] for h, (a, _) in enumerate(_HEAD_SLICES)], 1)
        act = torch.where(legal, act, 0)
        obs, _, mask, _, done, info = env.step(act)
        true = env.true.float()
        teacher.observe(true, act, info, torch.zeros_like(done))
    assert float((~done).float().mean()) > 0.85, [K.CHAR_NAMES[c] for c in info["death_cause"].tolist() if c >= 0]
    assert float((true[~done, 16] > 0.5).float().mean()) > 0.3  # (without Ballora and the crawlers at the shut vent it is often two coins short)


def test_the_script_recorded_for_the_live_player_does_what_the_plain_one_does() -> None:
    from ucnrl.agents.windows import TracedScript, WindowTeacher
    from ucnrl.sim.cohort_env import CohortEnv

    n = 96
    ai = torch.tensor([10, 20, 45, 50, 70, 77], dtype=torch.int32, device="cuda").repeat_interleave(n // 6).unsqueeze(1).expand(n, 50).contiguous()
    env = CohortEnv(SimConfig(num_envs=n, frame_skip=1, device="cuda", enable_xor=True, auto_reset=False, mouse_travel_frames=3, action_delay_frames=0, action_delay_max=2, seed=6, public_memory=True,
                              mem_version=14, early_clicks=3, mask_blind=1, cam_static=True, flip_light=True, fall_acts=True, mask_pointer=2, hear_model=True, see_model=True), [(0, n, {})], ai)
    plain = WindowTeacher(env.mem, "cuda", fast=True)
    plain.guide[:] = True
    obs, _, mask = env.reset()
    from ucnrl.sim.public_memory import PublicMemory

    mem = PublicMemory(n, "cpu", version=14)
    mem.set_ai(ai.cpu())
    traced = TracedScript(WindowTeacher(mem, "cpu", fast=True), obs.shape[1])
    prev, none = torch.zeros((n, 10), dtype=torch.long, device="cuda"), torch.zeros(n, dtype=torch.bool, device="cuda")
    said = 0
    for f in range(900):
        for k, v in vars(env.mem).items():
            if isinstance(v, torch.Tensor):
                getattr(mem, k).copy_(v)
        label = plain.act(obs, obs, mask, prev)
        forced = plain.force(mask, label)
        a, b = traced.act(obs.cpu(), mask.cpu(), prev.cpu())
        assert torch.equal(a, label.cpu()) and torch.equal(b, forced.cpu()), f
        said += int((a > 0).sum())
        act = torch.where(label >= 0, label, 0)
        legal = torch.stack([forced[torch.arange(n), s + act[:, h]] for h, (s, _) in enumerate(_HEAD_SLICES)], 1)
        prev = torch.where(legal, act, 0)
        obs, _, mask, _, _, info = env.step(prev)
        for k, v in vars(env.mem).items():
            if isinstance(v, torch.Tensor):
                getattr(mem, k).copy_(v)
        plain.observe(obs, prev, info, none)
        traced.observe(obs.cpu(), prev.cpu(), {}, none.cpu())
    assert said > 10000
