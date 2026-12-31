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
