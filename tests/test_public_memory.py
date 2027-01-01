"""Public actor memory: causal, built from public obs + own commands only, and a zero-cost warm start."""

from __future__ import annotations

import pytest
import torch

from ucnrl.agents.policy import AsymmetricRecurrentActorCritic, adapt_input_dims, policy_from_state_dict
from ucnrl.sim.constants import MACT_RESET_VENT, MACT_TOGGLE_MON, NUM_ACTION_HEADS, NUM_MAIN_CHARS
from ucnrl.sim.public_memory import MEM_DIM, SIM_OBS_DIM, PublicMemory


def _obs(*, down=True, up=False, lowering=False, cams=False, cam=0, fig=None, pt=False, gone=False, warn=False, mr=False,
         xor=False):
    o = torch.zeros(1, SIM_OBS_DIM)
    o[0, 105] = float(xor)
    o[0, 41], o[0, 43], o[0, 44], o[0, 45] = float(down), float(up), float(lowering), float(cams)
    o[0, 48 + cam] = 1.0
    o[0, 59] = float(fig == "foxy")
    o[0, 119], o[0, 120], o[0, 18], o[0, 109] = float(pt), float(gone), float(warn), float(mr)
    return o


def _cmd(mon: int = 0) -> torch.Tensor:
    a = torch.zeros(1, NUM_ACTION_HEADS, dtype=torch.long)
    a[0, 9] = mon
    return a


def _steps(m: PublicMemory, k: int, mon: int = 0, **kw) -> None:
    for _ in range(k):
        m.observe(_obs(**kw), _cmd(mon))


def test_watch_counts_every_step_and_rereads_count_nothing() -> None:
    m = PublicMemory(1, "cpu")
    m.observe(_obs())  # the reset observation
    _steps(m, 2, down=False, up=True, cams=True, cam=5, pt=True)
    m.observe(_obs(down=False, up=True, cams=True, cam=5, pt=True))  # re-read of the same frame
    m.observe(_obs(down=False, up=True, cams=True, cam=5, pt=True), _cmd(), frames=3)  # a skipped step counts once
    f = m.features()[0]
    assert f[0] == 1 and f[1] == 0 and f[2] == 0 and abs(float(f[3]) - 3 / 101) < 1e-6 and int(m.frame) == 5
    _steps(m, 1, down=False, up=True, cams=True, cam=5, gone=True)
    _steps(m, 1, down=False, up=True, cams=True, cam=1)  # CAM 02 after the scared-off pose
    f = m.features()[0]
    assert f[1] == 1 and f[2] == 1


def test_figurine_memory_only_from_a_credible_desk_view() -> None:
    m = PublicMemory(1, "cpu")
    assert m.features()[0, 6] == 1  # unknown at the start
    _steps(m, 1, fig="foxy", mr=True)  # Mr. Hippo's overlay: not credible
    assert m.features()[0, 6] == 1
    _steps(m, 1, fig="foxy")
    f = m.features()[0]
    assert f[4] == 1 and f[5] == 0 and f[6] == 0 and f[7] == 0
    _steps(m, 900, down=False, up=True)  # screen up: the owner is not re-read
    f = m.features()[0]
    assert f[4] == 1 and abs(float(f[7]) - 900 / 1800) < 1e-6
    _steps(m, 1)  # credible again, Bonnie's figurine
    assert m.features()[0, 5] == 1


def test_priming_belief_counts_rolls_and_resets_on_a_drop() -> None:
    m = PublicMemory(1, "cpu")
    m.observe(_obs())
    _steps(m, 360)  # three rolls of the lowered screen
    assert abs(float(m.features()[0, 9]) - (1 - (2 / 3) ** 3)) < 1e-6
    _steps(m, 1, down=False)  # flipping up (neither fully up nor down)
    _steps(m, 8, down=False, up=True)
    _steps(m, 1, down=False, lowering=True)  # the screen starts lowering: the swap point (#1082)
    f = m.features()[0]
    assert f[9] == 0 and f[8] == 0


def test_the_odds_of_foxys_figurine_follow_every_lowering_until_the_next_look() -> None:
    m = PublicMemory(1, "cpu")
    m.observe(_obs(mr=True))  # the dolls hide the desk from the start
    assert float(m.features()[0, 18]) == 0.5
    _steps(m, 1, fig="foxy")
    assert float(m.features()[0, 18]) == 1.0
    _steps(m, 239, mr=True)  # two rolls
    _steps(m, 13, down=False)
    _steps(m, 1, down=False, lowering=True)
    p = 5 / 9
    assert abs(float(m.features()[0, 18]) - (1 - p)) < 1e-6
    _steps(m, 12, down=False, lowering=True)
    _steps(m, 120, mr=True)  # one more
    _steps(m, 1, down=False, lowering=True)
    assert abs(float(m.features()[0, 18]) - ((1 - p) * 2 / 3 + p / 3)) < 1e-6
    _steps(m, 1, fig="bonnie")
    assert float(m.features()[0, 18]) == 0.0
    m.reset()
    assert float(m.features()[0, 18]) == 0.5


def test_priming_clocks_of_the_raised_and_the_lowered_screen_are_apart() -> None:
    m = PublicMemory(1, "cpu")
    m.observe(_obs())
    _steps(m, 90)  # 90 frames down
    _steps(m, 13, down=False)
    _steps(m, 100, down=False, up=True)  # 100 up
    _steps(m, 13, down=False, lowering=True)
    _steps(m, 29)
    assert m.features()[0, 9] == 0
    _steps(m, 1)  # the lowered screen's 120th frame in all
    assert abs(float(m.features()[0, 9]) - 1 / 3) < 1e-6
    _steps(m, 13, down=False)
    _steps(m, 20, down=False, up=True)  # and the raised screen's
    assert abs(float(m.features()[0, 9]) - 5 / 9) < 1e-6


def test_vent_request_needs_the_screen_up_and_warning_clear_is_evidence() -> None:
    m = PublicMemory(1, "cpu", version=3)  # v3: commands count as requests (v4 counts only landed resets)
    m.observe(_obs())
    _steps(m, 100, mon=MACT_RESET_VENT)  # screen down: not a request
    _steps(m, 1, down=False, up=True, warn=True)
    assert abs(float(m.features()[0, 10]) - 101 / 3000) < 1e-6
    _steps(m, 1, mon=MACT_RESET_VENT, down=False, up=True)  # screen was up: request; warning cleared
    f = m.features()[0]
    assert f[10] == 0 and f[11] == 0


def test_reset_rows_restart_the_clock() -> None:
    m = PublicMemory(2, "cpu")
    o = torch.cat([_obs(), _obs()])
    c = torch.cat([_cmd(), _cmd()])
    m.observe(o)
    for _ in range(50):
        m.observe(o, c)
    m.reset(torch.tensor([True, False]))  # auto-reset: the post-step obs already is the new night's frame 0
    m.observe(o, c)
    assert m.frame.tolist() == [0, 51]
    m.observe(o, c)
    assert m.frame.tolist() == [1, 52]
    m.reset(torch.tensor([False, True]))  # explicit reset: reset obs, then the next step is frame 1
    m.observe(o)
    m.observe(o, c)
    assert m.frame.tolist() == [2, 1]
    assert m.features()[1, 9] == 0 and m.features()[1, 5] == 1  # priming restarted; a credible desk view (Bonnie)


def test_env_appends_memory_without_touching_sim_obs() -> None:
    from ucnrl.sim.env import SimConfig
    from ucnrl.sim.fast_env import FastCUDAUCNEnv

    n = 64
    ai = torch.full((n, NUM_MAIN_CHARS), 10, dtype=torch.int32, device="cuda")
    cfg = SimConfig(num_envs=n, frame_skip=1, device="cuda", mouse_travel_frames=2, seed=3)
    plain = FastCUDAUCNEnv(cfg, ai_levels=ai)
    mem = FastCUDAUCNEnv(SimConfig(**{**cfg.__dict__, "public_memory": True}), ai_levels=ai)
    assert mem.obs_dim == plain.obs_dim + MEM_DIM and mem.mem_dim == MEM_DIM
    acts = torch.zeros((n, NUM_ACTION_HEADS), dtype=torch.long, device="cuda")
    for t in range(400):
        acts[:, 9] = MACT_TOGGLE_MON if t in (130, 160) else 0
        o1 = plain.step(acts)[0].clone()
        o2 = mem.step(acts)[0]
        assert torch.equal(o1, o2[:, :SIM_OBS_DIM])
    clock = torch.round(o1[:, 0] * 16200)
    assert bool((mem.mem.frame - clock).abs().le(6).all())  # own frame count agrees with the HUD clock (6-frame tenths)
    assert bool((o2[:, SIM_OBS_DIM + 8] < 1.0).all())  # a drop was observed after the toggle pair


def test_cohort_env_runs_one_tracker_over_all_rows() -> None:
    from ucnrl.sim.cohort_env import CohortEnv
    from ucnrl.sim.env import SimConfig

    n = 48
    ai = torch.full((n, NUM_MAIN_CHARS), 10, dtype=torch.int32, device="cuda")
    base = SimConfig(num_envs=n, frame_skip=1, device="cuda", mouse_travel_frames=2, seed=9)
    coh = [(0, 30, {}), (30, n, {"plush_min_hour": 3})]
    plain = CohortEnv(base, coh, ai)
    mem = CohortEnv(SimConfig(**{**base.__dict__, "public_memory": True}), coh, ai)
    assert mem.obs_dim == plain.obs_dim + MEM_DIM and mem.mem_dim == MEM_DIM and len(mem.envs) == 2
    assert all(e.mem is None for e in mem.envs)
    acts = torch.zeros((n, NUM_ACTION_HEADS), dtype=torch.long, device="cuda")
    for t in range(300):
        acts[:, 9] = MACT_TOGGLE_MON if t in (130, 160) else 0
        o1 = plain.step(acts)[0].clone()
        o2 = mem.step(acts)[0]
        assert torch.equal(o1, o2[:, :SIM_OBS_DIM])
    assert bool((o2[:, SIM_OBS_DIM + 8] < 1.0).all())
    o3 = mem.reset(torch.arange(n, device="cuda") < 10)[0]
    assert bool((o3[:10, SIM_OBS_DIM + 9] == 0).all())  # new nights: no priming evidence yet


def test_warm_start_into_memory_policy_is_exact() -> None:
    torch.manual_seed(0)
    old = AsymmetricRecurrentActorCritic()
    new = AsymmetricRecurrentActorCritic(obs_dim=SIM_OBS_DIM + MEM_DIM, mem_dim=MEM_DIM)
    new.load_state_dict(adapt_input_dims(old.state_dict(), new))
    assert torch.equal(new.critic.enc[0].weight, old.critic.enc[0].weight)
    n_l = new.actor.out.weight.shape[0]
    h = torch.zeros(5, 256)
    obs = torch.randn(5, SIM_OBS_DIM)
    x_old = torch.cat([obs, torch.zeros(5, n_l)], dim=1)
    x_new = torch.cat([obs, torch.rand(5, MEM_DIM), torch.zeros(5, n_l)], dim=1)
    assert torch.allclose(old.actor.step(x_old, h)[0], new.actor.step(x_new, h)[0], atol=1e-6)
    again = policy_from_state_dict(new.state_dict(), "cpu")  # a memory checkpoint reloads unchanged
    assert again.mem_dim == MEM_DIM
    for k, v in new.state_dict().items():
        assert torch.equal(v, again.state_dict()[k])
    assert policy_from_state_dict(old.state_dict(), "cpu").mem_dim == 0


def test_memory_version_mismatch_fails_closed() -> None:
    import pytest

    from ucnrl.agents.policy import check_mem_version
    from ucnrl.sim.public_memory import MEM_VERSION

    mem = AsymmetricRecurrentActorCritic(obs_dim=SIM_OBS_DIM + MEM_DIM, mem_dim=MEM_DIM).state_dict()
    check_mem_version({"policy": mem, "cfg": {"mem_version": MEM_VERSION}})
    check_mem_version({"policy": AsymmetricRecurrentActorCritic().state_dict(), "cfg": {}})  # no memory: fine
    with pytest.raises(ValueError):
        check_mem_version({"policy": mem, "cfg": {}})  # 160 wide without a version = v1


def test_v3_adds_xor_arrival_and_age_and_v2_stays_12_wide() -> None:
    from ucnrl.sim.public_memory import MEM_DIMS

    m3, m2 = PublicMemory(1, "cpu", version=3), PublicMemory(1, "cpu", version=2)
    for m in (m3, m2):
        m.observe(_obs())
        _steps(m, 100)
        assert m.features().shape[1] == MEM_DIMS[m.version]
    assert m3.features()[0, 12] == 0 and m3.features()[0, 13] == 0
    for m in (m3, m2):
        _steps(m, 120, xor=True)  # the cue shows for 2 s; only its first frame counts
        _steps(m, 600)
    f = m3.features()[0]
    assert f[12] == 1 and abs(float(f[13]) - 719 / 1800) < 1e-6  # first cue frame was step 101, now 820
    assert torch.equal(m2.features()[0], f[:12])  # v2 features unchanged by v3


def test_v2_checkpoint_warm_starts_exactly_into_v3() -> None:
    from ucnrl.sim.public_memory import MEM_DIMS

    torch.manual_seed(1)
    v2 = AsymmetricRecurrentActorCritic(obs_dim=SIM_OBS_DIM + MEM_DIMS[2], mem_dim=MEM_DIMS[2], mem_version=2)
    v3 = AsymmetricRecurrentActorCritic(obs_dim=SIM_OBS_DIM + MEM_DIMS[3], mem_dim=MEM_DIMS[3], mem_version=3)
    v3.load_state_dict(adapt_input_dims(v2.state_dict(), v3))
    n_l = v3.actor.out.weight.shape[0]
    x = torch.randn(4, SIM_OBS_DIM + MEM_DIMS[2])
    a = torch.cat([x, torch.zeros(4, n_l)], dim=1)
    b = torch.cat([x, torch.rand(4, 2), torch.zeros(4, n_l)], dim=1)
    h = torch.zeros(4, 256)
    assert torch.allclose(v2.actor.step(a, h)[0], v3.actor.step(b, h)[0], atol=1e-6)
    loaded = policy_from_state_dict(v2.state_dict(), "cpu")
    assert (loaded.mem_dim, loaded.mem_version) == (12, 2)


def test_xor_min_frame_holds_xor_back_in_both_sims() -> None:
    from ucnrl.sim.env import SimConfig, VectorizedUCNEnv
    from ucnrl.sim.fast_env import FastCUDAUCNEnv

    n = 256
    ai = torch.zeros((n, NUM_MAIN_CHARS), dtype=torch.int32)
    base = dict(num_envs=n, frame_skip=1, enable_xor=True, force_xor=True, auto_reset=False, seed=5)
    py = VectorizedUCNEnv(SimConfig(**base, device="cpu", xor_min_frame=2400), ai_levels=ai)
    acts = torch.zeros((n, NUM_ACTION_HEADS), dtype=torch.long)
    for _ in range(3100):
        py.step(acts)
    sp = py.xor_spawn_frame
    assert bool((sp[sp >= 0] >= 2400).all()) and bool((sp >= 0).any())
    for lo in (2400, 0):
        cu = FastCUDAUCNEnv(SimConfig(**base, device="cuda", xor_min_frame=lo, public_memory=True), ai_levels=ai.cuda())
        a = acts.cuda()
        for _ in range(3100):
            cu.step(a)
        seen = cu.mem.seen_xor
        assert bool(seen.any())
        first = cu.mem.xor_frame[seen]
        assert bool((first >= 2400).all()) if lo else bool((first < 2400).any())


def test_v4_counts_only_resets_that_landed_and_exposes_the_busy_pointer() -> None:
    from ucnrl.sim.public_memory import MEM_DIMS

    m = PublicMemory(1, "cpu", version=4)
    m.observe(_obs())
    no = torch.tensor([-1])
    reset = torch.tensor([200 + MACT_RESET_VENT])
    for _ in range(100):
        m.observe(_obs(down=False, up=True), _cmd(MACT_RESET_VENT), landed=no, busy=torch.tensor([True]))
    f = m.features()[0]
    assert f.shape[0] == MEM_DIMS[4] and abs(float(f[10]) - 100 / 3000) < 1e-6 and f[14] == 1  # asked, never landed
    m.observe(_obs(down=False, up=True), _cmd(), landed=reset, busy=torch.tensor([False]))
    f = m.features()[0]
    assert f[10] == 0 and f[14] == 0  # the reset took effect


def test_landed_click_and_busy_agree_between_sims_and_feed_v4() -> None:
    from ucnrl.sim.env import SimConfig, VectorizedUCNEnv
    from ucnrl.sim.fast_env import FastCUDAUCNEnv
    from ucnrl.sim.constants import MON_FLIP_FRAMES

    ai = torch.zeros((2, NUM_MAIN_CHARS), dtype=torch.int32)
    cfg = dict(num_envs=2, frame_skip=1, enable_xor=False, mouse_travel_frames=2, seed=4)
    envs = [VectorizedUCNEnv(SimConfig(**cfg, device="cpu"), ai_levels=ai),
            FastCUDAUCNEnv(SimConfig(**cfg, device="cuda", public_memory=True, mem_version=4), ai_levels=ai.cuda())]
    seq = [MACT_TOGGLE_MON] + [0] * MON_FLIP_FRAMES + [MACT_RESET_VENT, MACT_RESET_VENT, 0, 0]
    logs = []
    for env in envs:
        dev = "cuda" if isinstance(env, FastCUDAUCNEnv) else "cpu"
        rows = []
        for mon in seq:
            a = torch.zeros((2, NUM_ACTION_HEADS), dtype=torch.long, device=dev)
            a[:, 4], a[:, 9] = 1, mon
            info = env.step(a)[5]
            rows.append((int(info["landed_click"][0]), bool(info["mouse_busy"][0])))
        logs.append(rows)
    assert logs[0] == logs[1]
    landed = [r[0] for r in logs[0]]
    k = MON_FLIP_FRAMES + 1  # first Reset Ventilation choice: the glide starts, nothing lands yet
    assert landed[k] == -1 and logs[0][k][1] and landed[k + 2] == 200 + MACT_RESET_VENT
    assert float(envs[1].mem.features()[0, 10]) < 0.01  # v4 saw the landed reset


def test_v5_latches_a_purchase_only_when_the_click_landed_and_coins_fell() -> None:
    from ucnrl.sim.constants import BUY_PLUSH_ACTIONS, MACT_BUY_PLUSH_BABY
    from ucnrl.sim.public_memory import MEM_DIMS

    m = PublicMemory(1, "cpu", version=5)
    o = _obs(down=False, up=True, cams=True, cam=6)
    o[0, 14] = 30 / 50
    m.observe(o)
    buy = torch.tensor([200 + MACT_BUY_PLUSH_BABY])
    m.observe(o, _cmd(MACT_BUY_PLUSH_BABY), landed=buy, busy=torch.tensor([False]))  # landed, coins unchanged
    assert m.features().shape[1] == MEM_DIMS[5] and float(m.features()[0, 15:18].sum()) == 0
    o2 = o.clone()
    o2[0, 14] = 10 / 50
    m.observe(o2, _cmd(MACT_BUY_PLUSH_BABY), landed=buy, busy=torch.tensor([False]))
    f = m.features()[0]
    k = BUY_PLUSH_ACTIONS.index(MACT_BUY_PLUSH_BABY)
    assert f[15 + k] == 1 and float(f[15:18].sum()) == 1
    m.reset()
    assert float(m.features()[0, 15:18].sum()) == 0


def test_v8_counts_who_waits_after_a_raise() -> None:
    from ucnrl.sim.constants import MACT_ZERO_FLIP
    from ucnrl.sim.public_memory import DOWN, FALLING, RISING, UP

    mem = PublicMemory(1, "cpu", version=8)
    mem.set_ai(70)

    def look(scr: int, frames: int = 1, act: int = 0, light: bool = False) -> None:
        o = torch.zeros((1, 148))
        o[0, 41 + scr] = o[0, 45] = o[0, 48] = 1.0
        o[0, 26], o[0, 147] = float(light), 300.0 / 580.0
        a = torch.zeros((1, 10), dtype=torch.long)
        a[0, 9] = act
        mem.observe(o, a, frames)

    mem.observe(torch.zeros((1, 148)))
    for _ in range(40):
        look(DOWN)
    assert not mem.gf and not mem.nbb and int(mem.ghost) == 255 - 40
    for _ in range(13):
        look(RISING)
    look(UP)
    assert mem.gf and mem.nbb and mem.helpy and int(mem.frame - mem.scare) == 0
    look(FALLING, light=True)
    assert mem.gf and mem.nbb  # the view isn't back yet
    for _ in range(12):
        look(FALLING, light=True)
    assert not mem.nbb  # laid by the light
    look(DOWN)
    assert mem.helpy_due and mem.features()[0, 63] == 1.0
    look(RISING, 3)
    look(RISING, 3, act=MACT_ZERO_FLIP)
    look(FALLING, 9)  # turned around: it counts as none, but Golden Freddy is gone
    assert not mem.gf and not mem.nbb
    look(DOWN, 13)
    look(RISING, 5)
    look(DOWN, 3)  # the game didn't take this S
    assert not mem.gf
    look(RISING, 5)
    look(FALLING, 9)  # live the one raised frame can fall between two looks
    assert mem.gf and mem.nbb and mem.features().shape[1] == mem.dim


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA simulator")
def test_v8_agrees_with_the_simulator_at_ai_70() -> None:
    """Golden Freddy and Phantom Freddy as counted from the player's keys against the simulator's own state."""
    from ucnrl.sim.constants import CHAR_GOLDEN_FREDDY, CHAR_NIGHTMARE_BB, CHAR_PHANTOM_BB, CHAR_PHANTOM_FREDDY, MACT_TOGGLE_MON
    from ucnrl.sim.env import SimConfig
    from ucnrl.sim.fast_env import FastCUDAUCNEnv

    n = 32
    ai = torch.zeros((n, 50), dtype=torch.int32, device="cuda")
    for c in (CHAR_GOLDEN_FREDDY, CHAR_NIGHTMARE_BB, CHAR_PHANTOM_BB, CHAR_PHANTOM_FREDDY):
        ai[:, c] = 70
    env = FastCUDAUCNEnv(SimConfig(num_envs=n, frame_skip=1, device="cuda", enable_xor=False, auto_reset=False, seed=1, public_memory=True, mem_version=8, early_clicks=3,
                                   flip_light=True, mask_pointer=2), ai_levels=ai)
    env.reset()
    for f in range(900):
        a = torch.zeros((n, 10), dtype=torch.long, device="cuda")
        a[:, 8] = 2  # look right
        a[:, 7] = (env.mem.nbb & (env.mem.scr != 1) & (env.mem.scr != 2)).long()
        due = ((env.mem.scr == 0) & (env.mem.scr_t >= 5) & (env.mem.frame >= 60) & ~env.mem.nbb) | (env.mem.scr == 2)
        a[:, 9] = torch.where(due, MACT_TOGGLE_MON, 0)
        _, priv, _, _, done, info = env.step(a)
        assert not done.any(), (f, info["death_cause"].tolist())  # a wrong count of Golden Freddy or Nightmare BB would be death
        assert (env.mem.gf | (env._obs[:, 66] < 0.5)).all()  # whoever is seen has been counted
        seen = (env.mem.scr == 0) & (env.mem.pf_js == 0) & (env.mem.frame - env.mem.scare > 89)
        if f > 5:
            shown = torch.round(255.0 * (1.0 - env._obs[:, 79]))
            ok = seen & (env.mem.pf <= 255)
            assert torch.allclose(shown[ok], env.mem.pf[ok].float(), atol=1.0)


def test_v9_counts_the_windows_and_knows_which_ones_bring_air() -> None:
    m = PublicMemory(3, "cpu", version=9)
    m.set_ai(torch.tensor([70, 75, 76])[:, None].expand(3, 50))
    m.reset()
    assert m.features().shape[1] == 80
    m.frame[:] = 2600  # the window at 43 s
    k, goal = m.windows()
    assert k.tolist() == [2, 1, 1] and goal.tolist() == [10, 10, 9]
    assert m.features()[:, 78].tolist() == [1.0, 0.0, 1.0] and m.features()[:, 79].tolist() == [0.0, 0.0, 1.0]  # the coin chain brings air at 76, not at 70
    m.frame[:] = 1400
    m.lock_left[:] = torch.tensor([0, 0, 1100])
    assert m.windows()[0].tolist() == [1, 1, 1]


def test_v9_keeps_the_light_off_a_slumped_nightmare_bb_up_to_ai_40() -> None:
    from ucnrl.sim.constants import ACTION_HEAD_DIMS, OFF_LOOK_RIGHT, SCROLL_MAX

    light, right = sum(ACTION_HEAD_DIMS[:7]) + 1, sum(ACTION_HEAD_DIMS[:8]) + OFF_LOOK_RIGHT
    m = PublicMemory(3, "cpu", version=9)
    m.set_ai(torch.tensor([10, 10, 41])[:, None].expand(3, 50))
    m.reset()
    legal = lambda: m.guard(torch.ones((3, sum(ACTION_HEAD_DIMS)), dtype=torch.bool))  # noqa: E731
    obs = torch.zeros((3, 148))
    obs[:, 41] = 1.0
    obs[:, 147] = torch.tensor([300.0, 400.0, 400.0]) / SCROLL_MAX
    cmds, no = torch.zeros((3, 10), dtype=torch.long), torch.full((3,), -1)
    see = lambda: m.observe(obs, cmds, 1, landed=no, busy=no > 0)  # noqa: E731
    m.observe(obs)
    see()
    assert legal()[:, light].all()  # nobody has raised the screen yet
    obs[:, 41], obs[:, 43] = 0.0, 1.0
    see()
    obs[:, 41], obs[:, 43] = 1.0, 0.0
    see()
    assert legal()[:, light].tolist() == [True, False, True]
    obs[0, 147] = 320.0 / SCROLL_MAX
    see()
    assert not legal()[0, light]  # the view moves
    obs[:, 26] = 1.0
    see()
    assert legal()[0, light] and legal()[:, right].tolist() == [False, False, True]
    obs[1, 87] = 1.0
    see()
    assert not legal()[1, light]  # he is seen standing, but the eyes may be wrong


def test_v9_turns_a_raise_around_while_nightmare_bb_may_stand() -> None:
    from ucnrl.sim.constants import ACTION_HEAD_DIMS, MACT_CAM_2, MACT_NOOP, MACT_TOGGLE_MON, MACT_ZERO_FLIP, SCROLL_MAX

    mon = sum(ACTION_HEAD_DIMS[:9])
    m = PublicMemory(3, "cpu", version=9)
    m.set_ai(torch.tensor([10, 30, 50])[:, None].expand(3, 50))
    m.reset()
    obs, cmds, no = torch.zeros((3, 148)), torch.zeros((3, 10), dtype=torch.long), torch.full((3,), -1)
    obs[:, 147] = 300.0 / SCROLL_MAX

    def go(screen: int, frames: int, light: bool = False, seen: bool = False):
        obs[:, 41:45], obs[:, 26], obs[:, 87] = 0.0, float(light), float(seen)
        obs[:, 41 + screen] = 1.0
        for _ in range(frames):
            m.observe(obs, cmds, 1, landed=no, busy=no > 0)
        return m.guard(torch.ones((3, sum(ACTION_HEAD_DIMS)), dtype=torch.bool))[:, mon:]

    m.observe(obs)
    go(0, 60)
    assert go(1, 8).all()  # the first raise is free
    go(2, 1)
    go(3, 13)
    go(0, 20)
    a = go(1, 3)  # 20 frames of clear desk are too few at AI 10, and at AI 30 no light has been on him
    assert a[:, MACT_ZERO_FLIP].all() and a[:, MACT_CAM_2].tolist() == [False, False, True] and a[:, MACT_NOOP].all()
    a = go(1, 5)
    assert a[:, MACT_NOOP].tolist() == [False, False, True] and a[:, MACT_TOGGLE_MON].tolist() == [False, False, True]
    go(3, 13)
    go(0, 5, light=True)
    go(0, 40)
    assert go(1, 8)[:, MACT_CAM_2].all()
    go(2, 1)
    go(3, 13)
    go(0, 20, seen=True)
    go(0, 40)
    assert go(1, 8)[:, MACT_CAM_2].tolist() == [False, False, True]  # seen standing, and nobody has lit him


def test_v11_keeps_the_front_vent_shut_under_a_screen_that_comes_up() -> None:
    from ucnrl.sim.constants import ACTION_HEAD_DIMS, MACT_TOGGLE_MON, MACT_ZERO_FLIP, SCROLL_MAX

    front = sum(ACTION_HEAD_DIMS[:2])
    m = PublicMemory(4, "cpu", version=11)
    m.set_ai(torch.tensor([10, 45, 45, 76])[:, None].expand(4, 50))
    m.reset()
    obs, cmds, no = torch.zeros((4, 148)), torch.zeros((4, 10), dtype=torch.long), torch.full((4,), -1)
    obs[:, 147] = 470.0 / SCROLL_MAX

    def go(screen: int, frames: int) -> list:
        obs[:, 41:45] = 0.0
        obs[:, 41 + screen] = 1.0
        for _ in range(frames):
            m.observe(obs, cmds, 1, landed=no, busy=no > 0)
        mask = torch.ones((4, sum(ACTION_HEAD_DIMS)), dtype=torch.bool)
        mask[3, front + 1] = False  # it is opening just now: nobody can shut it
        return m.guard(mask)[:, front].tolist()

    m.observe(obs)
    assert all(go(0, 600)) and all(go(1, 7))
    cmds[2, 9] = MACT_ZERO_FLIP  # this raise turns around before the screen is up
    assert go(1, 3) == [True, False, True, True]
    legal = m.guard(torch.ones((4, sum(ACTION_HEAD_DIMS)), dtype=torch.bool))[:, sum(ACTION_HEAD_DIMS[:9]):].sum(1).tolist()
    assert legal[2] == 1 and min(legal[0], legal[1], legal[3]) > 1  # ... and takes no click
    cmds[:] = 0
    assert go(2, 1) == [True, False, False, True] and all(go(3, 5))
    go(0, 400)
    assert go(1, 9) == [False, False, False, True]
    # a shut one stays shut from the S on, also when that is sent while the screen still comes down
    go(2, 1)
    obs[:, 21] = 1.0
    assert all(go(3, 5))
    cmds[1:, 9] = MACT_TOGGLE_MON
    go(3, 1)
    cmds[:] = 0
    assert go(3, 4) == [True, False, False, True] and go(1, 1) == [False, False, False, True] and go(1, 3) == [False, False, False, True]
    obs[:, 21] = 0.0
    assert all(go(1, 1)[:3])
    go(1, 12)
    go(2, 1)
    # an S that is on its way keeps it shut, and a vent that was just let go keeps the S back
    obs[:, 21] = 1.0
    go(3, 13)
    assert all(go(0, 5))
    cmds[1:, 9] = MACT_TOGGLE_MON
    assert go(0, 1) == [True, False, False, True]
    cmds[:] = 0
    assert go(0, 2) == [True, False, False, True] and all(go(0, 2))
    s_legal = lambda: m.guard(torch.ones((4, sum(ACTION_HEAD_DIMS)), dtype=torch.bool))[:, sum(ACTION_HEAD_DIMS[:9]) + MACT_TOGGLE_MON].tolist()  # noqa: E731
    assert s_legal()[1:3] == [True, True]
    obs[:, 21] = 0.0
    go(0, 1)
    assert s_legal()[1:3] == [False, False]
    go(0, 4)
    assert s_legal()[1:3] == [True, True]


def test_v11_raises_no_screen_into_a_five_second_tick_from_ai_60_on() -> None:
    from ucnrl.sim.constants import ACTION_HEAD_DIMS, MACT_TOGGLE_MON

    m = PublicMemory(2, "cpu", version=11)
    m.set_ai(torch.tensor([59, 77])[:, None].expand(2, 50))
    m.reset()
    obs, cmds, no = torch.zeros((2, 148)), torch.zeros((2, 10), dtype=torch.long), torch.full((2,), -1)
    obs[:, 41] = 1.0
    m.observe(obs)
    shut = []
    for f in range(1, 700):
        m.observe(obs, cmds, 1, landed=no, busy=no > 0)
        legal = m.guard(torch.ones((2, sum(ACTION_HEAD_DIMS)), dtype=torch.bool))[:, sum(ACTION_HEAD_DIMS[:9]) + MACT_TOGGLE_MON]
        assert legal[0]
        if not legal[1]:
            shut.append(f)
    assert shut == [284, 285, 286, 584, 585, 586]


def test_v12_knows_the_plan_for_the_air_and_the_good_moments_for_a_raise() -> None:
    m = PublicMemory(3, "cpu", version=12)
    m.set_ai(torch.tensor([45, 45, 70])[:, None].expand(3, 50))
    m.reset()
    m.frame[:], m.req_frame[:] = 4500, torch.tensor([2400, 4460, 2400])
    f = m.features()
    assert f.shape[1] == 93 and f[:, 89].tolist() == [1.0, 0.0, 0.0] and f[:, 90].tolist() == [1.0, 1.0, 1.0]
    m.frame[:] = 7365 - 45
    assert torch.allclose(m.features()[:, 90:92], torch.tensor([[0.15, 0.75], [0.15, 0.75], [1.0, 1.0]]))
    m.frame[:] = 6000 - 14
    assert m.features()[:, 92].tolist() == [0.0, 0.0, 0.0]
    m.frame[:] = 6000 - 14 + 6
    assert m.features()[:, 92].tolist() == [1.0, 1.0, 1.0]
    from ucnrl.agents import windows

    assert windows.WindowTeacher.SLOTS == PublicMemory.SLOTS and windows.WindowTeacher.FEW == PublicMemory.SLOT_LEVELS[1]


def test_v10_counts_the_toys_the_camera_and_the_shut_doors() -> None:
    m = PublicMemory(2, "cpu", version=10)
    m.set_ai(torch.tensor([70, 20])[:, None].expand(2, 50))
    m.reset()
    obs, cmds, no = torch.zeros((2, 148)), torch.zeros((2, 10), dtype=torch.long), torch.full((2,), -1)
    obs[:, 41], obs[0, 48 + 4], obs[1, 48 + 1] = 1.0, 1.0, 1.0  # CAM 05 and CAM 02 are on the screen
    m.observe(obs)
    step = lambda n=1: [m.observe(obs, cmds, 1, landed=no, busy=no > 0) for _ in range(n)]  # noqa: E731
    step(839)
    f = m.features()
    assert f.shape[1] == 88 and f[:, 80].tolist() == [0.0, 0.0] and f[:, 82].tolist() == [1.0, 0.0]
    step(31)
    obs[:, [19, 21, 22]] = 1.0
    step(6)
    f = m.features()
    assert abs(float(f[0, 80]) - 37 / 310) < 0.01 and f[:, 87].tolist() == [0.5, 0.5] and f[:, 85].tolist() == [1.0, 1.0]
    obs[:, 41], obs[:, 43] = 0.0, 1.0
    step(7)
    assert abs(float(m.features()[0, 84]) - 0.5) < 0.1
    m.frame[:] = 3900
    assert m.features()[:, 83].tolist() == [1.0, 0.0]


def _desk(m: PublicMemory, scr: int, k: int, foxy: bool = False, mask: bool = False, dark: bool = False, dolls: bool = False) -> None:
    o = torch.zeros(1, SIM_OBS_DIM)
    o[0, 41 + scr] = o[0, 45] = o[0, 48] = 1.0
    o[0, 59], o[0, 24], o[0, 25], o[0, 106], o[0, 109] = float(foxy), float(mask), float(mask), float(dark), float(dolls)
    for _ in range(k):
        m.observe(o, _cmd())


def _v14(ai: int = 20) -> PublicMemory:
    m = PublicMemory(1, "cpu", version=14)
    m.set_ai(ai)
    m.reset()
    m.observe(_obs())
    return m


def test_v14_waits_for_the_eyes_before_it_says_bonnie() -> None:
    m = _v14()
    _desk(m, 0, 200, foxy=True)
    f = m.features()[0]
    assert f.shape[0] == 108 and f[102] > 0.99 and f[103] == 1 and f[107] == 0
    _desk(m, 1, 13), _desk(m, 2, 5), _desk(m, 3, 13)
    before = float(m.features()[0, 102])
    _desk(m, 0, 3)  # the eyes may not have made it out yet
    f = m.features()[0]
    assert f[103] == 1 and 0.2 < f[102] < before and f[4] == 0  # (the older input says Bonnie at once)
    _desk(m, 0, 60)
    f = m.features()[0]
    assert f[103] == 0 and f[102] < 0.1 and f[107] == 0


def test_v14_a_gap_of_the_eyes_is_no_swap() -> None:
    m = _v14()
    _desk(m, 0, 100, foxy=True)
    _desk(m, 0, 4)
    assert m.features()[0, 102] > 0.5 and m.features()[0, 103] == 1
    _desk(m, 0, 1, foxy=True)
    assert m.features()[0, 102] > 0.95


@pytest.mark.parametrize("dolls, waits", [(False, 600), (True, 460)])
def test_v14_a_ripe_figurine_turns_with_the_lowering_seen_or_not(dolls: bool, waits: int) -> None:
    m = _v14()
    _desk(m, 0, 60)
    _desk(m, 0, waits - 60 + 1, mask=True, dolls=dolls)
    f = m.features()[0]
    assert f[103] == 0 and f[106] == 1 and abs(float(f[105]) - min(waits + 1, 600) / 600) < 1e-6
    _desk(m, 1, 13, dolls=dolls), _desk(m, 2, 1, dolls=dolls), _desk(m, 3, 1, dolls=dolls)
    f = m.features()[0]
    assert f[103] == 1 and f[102] > 0.6 and f[104] == 0 and f[106] == 0
    _desk(m, 3, 12, dolls=dolls), _desk(m, 0, 200, mask=True, dolls=dolls)
    assert m.features()[0, 103] == 1 and m.features()[0, 104] == 1  # behind the mask nothing says otherwise


def test_v14_what_nobody_can_see_says_nothing() -> None:
    for blind in ("mask", "dark", "dolls"):
        m = _v14()
        _desk(m, 0, 100, foxy=True)
        was = float(m.features()[0, 102])
        _desk(m, 0, 200, **{blind: True})
        assert m.features()[0, 103] == 1 and abs(float(m.features()[0, 102]) - was) < 1e-4, blind
        assert abs(float(m.features()[0, 107]) - 200 / 600) < 0.02, blind


def test_v14_changes_no_older_input_and_a_reset_or_a_second_look_changes_nothing() -> None:
    old, new = PublicMemory(1, "cpu", version=13), _v14()
    old.set_ai(20), old.reset(), old.observe(_obs())
    gen = torch.Generator().manual_seed(5)
    scr = 0
    for _ in range(120):
        scr = (scr + 1) % 4
        for m in (old, new):
            state = gen.get_state() if m is old else state  # noqa: F821
            gen.set_state(state)
            k, a = int(torch.randint(1, 160 if scr == 0 else 14, (1,), generator=gen)), torch.rand(4, generator=gen) < 0.3
            _desk(m, scr, k, *(bool(x) for x in a))
        assert torch.equal(old.features()[0], new.features()[0, :102])
    _desk(new, 0, 1)
    f = new.features()
    o = torch.zeros(1, SIM_OBS_DIM)
    o[0, 41] = o[0, 45] = o[0, 48] = 1.0
    new.observe(o)
    assert torch.equal(f[:, 102:], new.features()[:, 102:])
    new.reset()
    assert new.features()[0, 102:].tolist() == [0.5, 0.0, 0.0, 0.0, 0.0, 0.0]


def test_v13_checkpoint_of_a_network_for_all_levels_warm_starts_exactly_into_v14() -> None:
    from ucnrl.agents.policy import load_weights
    from ucnrl.sim.public_memory import MEM_DIMS, V7_FROM

    def net(v: int) -> AsymmetricRecurrentActorCritic:
        return AsymmetricRecurrentActorCritic(obs_dim=SIM_OBS_DIM + MEM_DIMS[v], priv_dim=308 + MEM_DIMS[v] - V7_FROM, hidden_dim=32, mem_dim=MEM_DIMS[v], mem_version=v, by_level=True, notes=45)

    torch.manual_seed(3)
    a, b = net(13), net(14)
    with torch.no_grad():
        for n in (a.actor, a.critic):
            n.level.weight.normal_(), n.more[-1].weight.normal_()
    load_weights(b, a.state_dict())
    more, acts, h = MEM_DIMS[14] - MEM_DIMS[13], torch.rand(6, a.n_logits), torch.randn(6, 32)
    for x, na, nb in ((torch.rand(6, a.obs_dim), a.actor, b.actor), (torch.rand(6, a.priv_dim), a.critic, b.critic)):
        ya, ha = na.step(torch.cat([x, acts], 1), h)
        yb, hb = nb.step(torch.cat([x, torch.rand(6, more), acts], 1), h)
        assert torch.allclose(ya, yb, atol=1e-5) and torch.allclose(ha, hb, atol=1e-5)
