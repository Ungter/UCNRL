"""The rules above AI 20, as the event sheet of UCN Unlocked v1.1.4 has them (decomp/unlocked_114, docs/UNLOCKED_GAME.md), in both sims."""

from __future__ import annotations

import pytest
import torch

from ucnrl.sim.constants import (
    ALONE_FRAMES,
    CHAR_BB,
    CHAR_ENNARD,
    CHAR_FOXY,
    CHAR_MARIONETTE,
    CHAR_NIGHTMARE_FREDBEAR,
    CHAR_NIGHTMARIONNE,
    CHAR_OMC,
    CHAR_PHANTOM_BB,
    CHAR_TRASH_GANG,
    FOXY_RISK,
    MACT_CAM_2,
    MACT_CAM_7,
    MACT_RESET_VENT,
    MACT_SYS_VENTS,
    MACT_TOGGLE_MON,
    MON_FLIP_FRAMES,
    NUM_ACTION_HEADS,
    NUM_MAIN_CHARS,
    OFF_LOOK_LEFT,
    OFF_OMC_CATCH,
    PLUSH_CHARS,
    SAFE_PAN,
    SCROLL_MAX,
    TOOL_GMB,
    TOOL_POWER_GEN,
    omc_fish_x,
)
from ucnrl.sim.env import SimConfig, VectorizedUCNEnv
from ucnrl.sim.fast_env import FastCUDAUCNEnv
from ucnrl.sim.public_memory import MEM_DIMS, V7_FROM, PublicMemory

SIMS = [(VectorizedUCNEnv, "cpu")] + ([(FastCUDAUCNEnv, "cuda")] if torch.cuda.is_available() else [])
S = 33 + MACT_TOGGLE_MON  # in the action mask
UP = 43  # obs: the screen is up


def _env(cls, dev, levels, n=1, **cfg):
    ai = torch.zeros((n, NUM_MAIN_CHARS), dtype=torch.int32)
    for c, v in levels.items():
        ai[:, c] = torch.as_tensor(v, dtype=torch.int32)
    return cls(SimConfig(num_envs=n, frame_skip=1, device=dev, auto_reset=False, seed=5, **cfg), ai_levels=ai)


def _act(env, mon=0, **heads):
    a = torch.zeros((env.N, NUM_ACTION_HEADS), dtype=torch.int64, device=env.device)
    a[:, 9] = mon
    for k, v in heads.items():
        a[:, int(k[1:])] = torch.as_tensor(v, device=env.device)
    return a


@pytest.mark.parametrize("cls,dev", SIMS)
def test_old_man_consequences_cannot_be_caught_from_ai_50_on_and_locks_the_monitor(cls, dev) -> None:
    """Five seconds free, then 300 + 10 x AI frames without a monitor, over and over."""
    for ai, lock in ((50, 800), (70, 1000), (77, 1070)):
        env = _env(cls, dev, {CHAR_OMC: ai})
        legal, seen = [], 0
        for _ in range(3600):
            obs, _, mask, *_ = env.step(_act(env))
            legal.append(bool(mask[0, S]))
            seen += float(obs[0, 88]) > 0.5
        runs, k = [], 0
        for i in range(1, len(legal) + 1):
            if i == len(legal) or legal[i] != legal[k]:
                runs.append((legal[k], i - k))
                k = i
        assert seen == 0 and [r[0] for r in runs[:4]] == [True, False, True, False]
        assert abs(runs[0][1] - 300) <= 1 and abs(runs[1][1] - lock) <= 1 and abs(runs[2][1] - 300) <= 1


@pytest.mark.parametrize("cls,dev", SIMS)
def test_the_fish_swims_the_same_way_every_night(cls, dev) -> None:
    """C all night long: at 44 he is caught as soon as he gets to the target, 17 loops after the first tick, and from then on every time at once (session 97, AI 45 without
    the presses that the game missed). At 48 he stays 9 loops: the first visit is lost, and behind the lock he is over the target."""
    loops = [101, 202, 303, 403, 504, 605, 13200, 16123]
    assert all(omc_fish_x(n) > omc_fish_x(n + 3) and omc_fish_x(n) > omc_fish_x(n - 3) and omc_fish_x(n) > 354 for n in loops)
    for ai, first, locks in ((44, (315, 320), 0), (48, (308, 312), 1)):
        env = _env(cls, dev, {CHAR_OMC: ai})
        act = _act(env)
        act[:, 8] = OFF_OMC_CATCH
        there, locked = [], []
        for _ in range(4000):
            obs, *_ = env.step(act)
            there.append(float(obs[0, 88]) > 0.5)
            locked.append(float(obs[0, 33]) > 0.5)
        gone = next(i + 1 for i in range(300, 400) if there[i - 1] and not there[i])
        assert first[0] <= gone <= first[1] and sum(a and not b for a, b in zip(locked[1:], locked)) == locks


@pytest.mark.parametrize("cls,dev", SIMS)
def test_from_ai_41_on_every_raise_needs_a_closed_front_vent(cls, dev) -> None:
    """400 - 10 x AI is below zero then, and the game never asks whether anybody is there (#535)."""
    env = _env(cls, dev, {CHAR_ENNARD: [40, 41, 41, 70]}, n=4)
    vent = torch.tensor([0, 0, 1, 1])
    for t in range(60):
        done = env.step(_act(env, MACT_TOGGLE_MON if t == 20 else 0, h2=vent))[4]
    assert done.tolist() == [False, True, False, False]


@pytest.mark.parametrize("cls,dev", SIMS)
def test_foxys_luck_can_be_counted_instead_of_rolled(cls, dev) -> None:
    """His figurine stands there and nobody looks: he is ready after 40 s, and every raised frame is a chance of 1 in 10."""
    for soft in (False, True):
        env = _env(cls, dev, {CHAR_FOXY: 70}, n=16, foxy_soft=soft)
        foxy = env.get_observations()[0][:, 59] > 0.5
        for _ in range(2600):  # (the air lasts for 3,000)
            done, info = env.step(_act(env))[4:]
            assert not (info["death_cause"] == FOXY_RISK).any()
        risks = torch.zeros(16, device=done.device)
        for t in range(75):
            obs, _, _, _, done, info = env.step(_act(env, MACT_TOGGLE_MON if t == 0 else 0))
            at = info["death_cause"] == FOXY_RISK
            assert not (at & (obs[:, UP] < 0.5)).any()
            risks += at
        assert foxy.any()
        if soft:
            assert not done.any() and (risks[foxy] >= 75 - MON_FLIP_FRAMES - 1).all() and (risks[~foxy] == 0).all()
        else:
            assert (risks == 0).all() and done[foxy].float().mean() > 0.8 and not done[~foxy].any()


@pytest.mark.parametrize("cls,dev", SIMS)
def test_phantom_bb_ends_a_raise_at_once_and_cannot_end_the_next_one(cls, dev) -> None:
    env = _env(cls, dev, {CHAR_PHANTOM_BB: 70})

    def raised(frames):
        n = 0
        for t in range(frames):
            n += float(env.step(_act(env, MACT_TOGGLE_MON if t == 0 else 0))[0][0, UP]) > 0.5
        return n

    assert raised(2 * MON_FLIP_FRAMES + 5) == 1
    assert raised(60) == 60 - MON_FLIP_FRAMES  # his scare still fades (#736)
    env.step(_act(env, MACT_SYS_VENTS))  # and on another system he doesn't come at all (#734)
    env.step(_act(env, MACT_TOGGLE_MON))
    for _ in range(200):
        env.step(_act(env))
    assert raised(60) == 60 - MON_FLIP_FRAMES


@pytest.mark.parametrize("cls,dev", SIMS)
def test_bb_takes_the_light_in_the_very_frame_of_the_raise(cls, dev) -> None:
    env = _env(cls, dev, {CHAR_BB: [70, 70]}, n=2)
    for t in range(MON_FLIP_FRAMES + 3):
        obs = env.step(_act(env, MACT_TOGGLE_MON if t == 0 else 0, h3=[0, 1]))[0]
    assert obs[:, 31].gt(0).tolist() == [True, False]  # the side vent keeps him out


@pytest.mark.parametrize("cls,dev", SIMS)
def test_a_screen_that_is_up_on_a_five_second_tick_is_death_from_ai_60_on(cls, dev) -> None:
    for start, dead in ((285, True), (302, False)):
        env = _env(cls, dev, {CHAR_NIGHTMARE_FREDBEAR: 60})
        for t in range(400):
            done = env.step(_act(env, MACT_TOGGLE_MON if t in (start, start + 40) else 0, h0=1))[4]
        assert bool(done[0]) == dead


def test_xor_needs_exactly_ten_thousand_points_and_the_crate_stays_away() -> None:
    ai = torch.full((3, NUM_MAIN_CHARS), 20, dtype=torch.int32)
    ai[1], ai[2] = 21, 70
    env = VectorizedUCNEnv(SimConfig(num_envs=3, frame_skip=1, device="cpu", auto_reset=False), ai_levels=ai)
    assert env.xor_primed.tolist() == [True, False, False]
    env = _env(VectorizedUCNEnv, "cpu", {CHAR_TRASH_GANG: [70] * 64}, n=64)
    for t in range(80):
        env.step(_act(env, MACT_TOGGLE_MON if t in (0, 20, 40, 60) else 0))
        assert not env.crate_active.any()


def test_the_counted_features_agree_with_the_game() -> None:
    """Public memory v7: music box, monitor lock, the time Old Man Consequences leaves, and the ticks."""
    env = _env(VectorizedUCNEnv, "cpu", {CHAR_OMC: 70, CHAR_MARIONETTE: 70})
    mem = PublicMemory(1, "cpu", version=7)
    mem.set_ai(70)
    mem.observe(env.get_observations()[0])
    legal, lock, free = [], [], []
    for t in range(2600):
        a = _act(env, h5=TOOL_GMB if t % 400 < 320 else TOOL_POWER_GEN)
        obs, _, mask, *_ = env.step(a)
        mem.observe(obs, a, 1)
        x = mem.features()[0]
        assert x.shape[0] == MEM_DIMS[7] and float(x[V7_FROM]) == pytest.approx(70 / 77)
        assert float(mem.box) == float(env.music_box[0])
        legal.append(bool(mask[0, S]))
        lock.append(int(mem.lock_left))
        free.append(int(mem.free_left))
        assert float(x[31]) == pytest.approx((300 - (t + 1) % 300) / 300)
    opens = [t for t in range(1, len(legal)) if legal[t] and not legal[t - 1]]
    closes = [t for t in range(1, len(legal)) if legal[t - 1] and not legal[t]]
    assert len(opens) == 2 and all(lock[t - 1] == 0 or lock[t] == 0 and lock[t - 1] <= 1 for t in opens)
    assert all(free[t - 1] <= 1 for t in closes)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the GPU")
def test_the_ladder_climbs_with_the_wins_and_tells_memory_and_critic() -> None:
    from ucnrl.sim.cohort_env import CohortEnv
    from ucnrl.train.curriculum import AiLadder

    dev = torch.device("cuda")
    lad = AiLadder(40, dev, "20:25:70:0.5", window=8)
    ai, xor, force = lad.build_roster()
    assert (xor, force) == (False, False) and (ai[:20] == 25).all() and (ai == ai[:, :1]).all() and int(ai.max()) <= 31 and int(ai.min()) >= 20
    env = CohortEnv(SimConfig(num_envs=40, frame_skip=1, device="cuda", public_memory=True, mem_version=7), lad.cohort_overrides(), ai)
    obs, priv, _ = env.get_observations()
    assert obs.shape[1] == 148 + MEM_DIMS[7] == env.obs_dim and priv.shape[1] == 308 + MEM_DIMS[7] - V7_FROM == env.priv_dim
    assert torch.equal(priv[:, 308:], obs[:, 148 + V7_FROM:])
    assert lad.record_target_wins(torch.tensor([True] * 3 + [False] * 4)) == (False, pytest.approx(3 / 7)) and not lad.moved
    lad.record_target_wins(torch.tensor([True]))
    assert lad.moved and lad.stage_idx == 26 and lad.current.name == "50x26"
    env.set_ai_levels(lad.build_roster()[0])
    assert float(env.step(torch.zeros((40, NUM_ACTION_HEADS), dtype=torch.int64, device=dev))[0][0, 148 + V7_FROM]) == pytest.approx(26 / 77)


FALL = dict(early_clicks=3, flip_light=True, fall_acts=True, mask_pointer=2, mouse_travel_frames=3)


@pytest.mark.parametrize("cls,dev", SIMS)
def test_s_alone_ends_a_raise_after_one_frame_and_takes_a_click_with_it(cls, dev) -> None:
    """S is pressed again as soon as the screen is there; a camera that was aimed at meanwhile is clicked in the same loop (SimConfig.fall_acts)."""
    for click in (0, MACT_CAM_7):
        env = _env(cls, dev, {}, **FALL)
        for _ in range(60):
            env.step(_act(env))
        up, legal = 0, []
        for t in range(40):
            mon = MACT_TOGGLE_MON if t == 0 or t in (11, 12, 13) else click if t in (8, 9, 10) else 0
            obs, _, mask, *_ = env.step(_act(env, mon))
            up += float(obs[0, UP]) > 0.5
            legal.append(bool(mask[0, S]))
        assert up == 1
        assert not any(legal[:ALONE_FRAMES]) and legal[ALONE_FRAMES + 1]  # an S that was meant to raise the screen doesn't count for this
        assert int(obs[0, 48:56].argmax()) + 1 == (7 if click else 1)


@pytest.mark.parametrize("cls,dev", SIMS)
def test_a_camera_clicked_during_the_rise_does_not_save_from_a_plushie(cls, dev) -> None:
    """The first frame of the raised screen still shows the camera of the last raise, and that is what the plushies go by (from 65 s on)."""
    env = _env(cls, dev, {c: 20 for c in PLUSH_CHARS}, n=2, **FALL)
    before, dead = torch.tensor([MACT_CAM_2, 0]), []
    for t in range(3990):
        k = t - 2000
        mon = MACT_TOGGLE_MON if k in (0, 40) or t == 3950 else before if 8 <= k <= 10 else MACT_RESET_VENT if k in (20, 21, 22, 23) else MACT_CAM_2 if 3958 <= t <= 3960 else 0
        obs, _, _, _, done, _ = env.step(_act(env, mon))
        dead.append(done.tolist())
        if k == MON_FLIP_FRAMES:
            assert (obs[:, UP] > 0.5).all() and obs[:, 48:56].argmax(1).tolist() == [0, 0]
        if k == MON_FLIP_FRAMES + 1:
            assert obs[:, 48:56].argmax(1).tolist() == [1, 0]
    assert not any(d[0] for d in dead) and [t for t, d in enumerate(dead) if d[1]][0] == 3950 + MON_FLIP_FRAMES


@pytest.mark.parametrize("cls,dev", SIMS)
def test_the_pointer_rests_where_nightmarionne_does_not_reach(cls, dev) -> None:
    """At the right edge in the opening, which turns the view, and on the free spot of the office from SAFE_PAN on. Whoever turns the view back to the left rests
    above the mask bar, where he stands on one night in six."""
    env = _env(cls, dev, {CHAR_NIGHTMARIONNE: 70}, n=64, **FALL)
    most = torch.zeros(64, device=env.device)
    for t in range(1500):
        obs, _, _, _, done, _ = env.step(_act(env))
        most = torch.maximum(most, obs[:, 86].float())
        if t == 200:
            assert (obs[:, 147] * SCROLL_MAX > SAFE_PAN).all()
    assert not done.any() and (most < 0.25).all()  # (on its way to the edge the pointer may cross him)
    most.zero_()
    for t in range(600):
        obs, _, _, _, done, _ = env.step(_act(env, h8=OFF_LOOK_LEFT if t < 14 else 0))
        most = torch.maximum(most, obs[:, 86].float())
    assert (obs[:, 147] * SCROLL_MAX < SAFE_PAN).all()
    assert 0.05 < float((most > 0.3).float().mean()) < 0.95 and not done.any()  # it takes the eyes 8 frames to find him, and the pointer leaves


def test_a_mix_of_levels_gives_every_range_its_share() -> None:
    from ucnrl.train.curriculum import AiMix

    m = AiMix(1000, torch.device("cpu"), "1-20=0.3,21-49=0.3,50-77=0.4")
    lv = m.levels()
    assert int((lv <= 20).sum()) == 300 and int((lv >= 50).sum()) == 400 and set(lv.tolist()) == set(range(1, 78))
    roster, xor, forced = m.build_roster()
    assert roster.shape == (1000, 50) and bool((roster[:, 0] == lv).all()) and xor and not forced
    assert m.cohort_overrides()[0][2]["enable_xor"] and 77 in m.test_levels and 1 in m.test_levels
    assert m.record_target_wins(torch.ones(4)) == (False, 1.0) and not m.moved and m.current.ai_level == 77

