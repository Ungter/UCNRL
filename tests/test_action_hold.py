"""Hold heads: one decision freezes the monitor head (on NOOP) or the fan head for N frames, enforced by the mask."""

from __future__ import annotations

import torch

from ucnrl.agents.policy import AsymmetricRecurrentActorCritic, adapt_input_dims, policy_from_state_dict
from ucnrl.sim.action_hold import ActionHold
from ucnrl.sim.constants import (
    ACTION_HEAD_DIMS,
    HOLD_FAN_FRAMES,
    HOLD_MON_FRAMES,
    HOLD_NUM_ACTION_HEADS,
    HOLD_OBS_DIM,
    HOLD_TOTAL_ACTION_LOGITS,
    MACT_CAM_2,
    NUM_ACTION_HEADS,
    NUM_MAIN_CHARS,
    TOTAL_ACTION_LOGITS,
)

MON0 = sum(ACTION_HEAD_DIMS[:9])
FAN0 = sum(ACTION_HEAD_DIMS[:4])


def _act(n=1, mon=0, fan=0, hold_mon=0, hold_fan=0):
    a = torch.zeros(n, HOLD_NUM_ACTION_HEADS, dtype=torch.long)
    a[:, 9], a[:, 4], a[:, 10], a[:, 11] = mon, fan, hold_mon, hold_fan
    return a


def test_monitor_hold_pins_noop_for_n_decisions_then_releases() -> None:
    h = ActionHold(1, "cpu")
    base = torch.ones(1, TOTAL_ACTION_LOGITS, dtype=torch.bool)
    assert h.restrict(base).shape == (1, HOLD_TOTAL_ACTION_LOGITS) and bool(h.restrict(base).all())
    h.after_step(_act(mon=MACT_CAM_2, hold_mon=1))  # 30 frames
    for _ in range(HOLD_MON_FRAMES[1]):
        m = h.restrict(base)[0]
        assert bool(m[MON0]) and not bool(m[MON0 + 1:MON0 + ACTION_HEAD_DIMS[9]].any())
        assert bool(m[TOTAL_ACTION_LOGITS]) and not bool(m[TOTAL_ACTION_LOGITS + 1:TOTAL_ACTION_LOGITS + 4].any())
        assert bool(m[:MON0].all())  # every other head keeps full control
        h.after_step(_act())
    assert bool(h.restrict(base).all())


def test_fan_hold_keeps_the_chosen_state_and_releases_if_it_turns_illegal() -> None:
    h = ActionHold(2, "cpu")
    base = torch.ones(2, TOTAL_ACTION_LOGITS, dtype=torch.bool)
    h.after_step(_act(2, fan=1, hold_fan=1))
    m = h.restrict(base)
    assert m[:, FAN0 + 1].all() and not m[:, FAN0].any()
    assert abs(float(h.features()[0, 1]) - HOLD_FAN_FRAMES[1] / max(HOLD_FAN_FRAMES)) < 1e-6
    base[1, FAN0 + 1] = False  # fan on no longer legal in row 1
    m = h.restrict(base)
    assert not bool(m[0, FAN0]) and bool(m[1, FAN0]) and int(h.fan_left[1]) == 0
    h.reset(torch.tensor([True, False]))
    assert int(h.fan_left[0]) == 0


def test_env_with_holds_freezes_the_monitor_in_the_sim() -> None:
    from ucnrl.sim.env import SimConfig
    from ucnrl.sim.fast_env import FastCUDAUCNEnv

    n = 32
    ai = torch.zeros((n, NUM_MAIN_CHARS), dtype=torch.int32, device="cuda")
    env = FastCUDAUCNEnv(SimConfig(num_envs=n, frame_skip=1, device="cuda", seed=2, action_hold=True,
                                   public_memory=True), ai_levels=ai)
    obs, _, mask = env.get_observations()
    assert mask.shape[1] == HOLD_TOTAL_ACTION_LOGITS and obs.shape[1] == env.obs_dim
    assert env.obs_dim == 148 + env.mem_dim + HOLD_OBS_DIM
    a = torch.zeros((n, HOLD_NUM_ACTION_HEADS), dtype=torch.long, device="cuda")
    a[:, 10] = 2  # hold the monitor (down) for 105 frames
    obs, _, mask, *_ = env.step(a)
    a[:, 10] = 0
    for _ in range(HOLD_MON_FRAMES[2] - 1):
        assert not bool(mask[:, MON0 + 1:MON0 + ACTION_HEAD_DIMS[9]].any())
        obs, _, mask, *_ = env.step(a)
    assert bool((obs[:, 41] > 0.5).all())  # still down: no flip got through
    obs, _, mask, *_ = env.step(a)
    assert bool(mask[:, MON0 + 1].all())  # released: the toggle is legal again


def test_warm_start_adds_hold_heads_that_start_almost_unused() -> None:
    torch.manual_seed(3)
    old = AsymmetricRecurrentActorCritic()
    new = AsymmetricRecurrentActorCritic(obs_dim=148 + HOLD_OBS_DIM, mem_dim=HOLD_OBS_DIM, action_hold=True)
    new.load_state_dict(adapt_input_dims(old.state_dict(), new))
    x = torch.randn(4, 148)
    h = torch.zeros(4, 256)
    lo, _ = old.actor.step(torch.cat([x, torch.zeros(4, TOTAL_ACTION_LOGITS)], 1), h)
    ln, _ = new.actor.step(torch.cat([x, torch.rand(4, HOLD_OBS_DIM), torch.zeros(4, HOLD_TOTAL_ACTION_LOGITS)], 1), h)
    assert torch.allclose(lo, ln[:, :TOTAL_ACTION_LOGITS], atol=1e-6)
    p_mon_hold = torch.softmax(ln[:, TOTAL_ACTION_LOGITS:TOTAL_ACTION_LOGITS + 4], -1)[:, 0]
    assert bool((p_mon_hold > 0.9995).all())
    fresh = AsymmetricRecurrentActorCritic(obs_dim=148 + HOLD_OBS_DIM, mem_dim=HOLD_OBS_DIM, action_hold=True)
    assert float(fresh.actor.out.bias[TOTAL_ACTION_LOGITS]) == 10.0
    back = policy_from_state_dict(new.state_dict(), "cpu")
    assert back.action_hold and back.num_heads == HOLD_NUM_ACTION_HEADS and back.mem_version == 0
    acts, logp = back._sample_masked_factored(ln, torch.ones_like(ln, dtype=torch.bool), False)
    assert acts.shape == (4, HOLD_NUM_ACTION_HEADS) and NUM_ACTION_HEADS == 10
