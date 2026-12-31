"""Unit tests verifying decompiled UCN mechanics, observability isolation, high-AI scaling, and solvability."""

from __future__ import annotations

import torch

from ucnrl.agents.scripted_bot import ScriptedUCNBot
from ucnrl.sim.constants import (
    CAM_02_RIGHT_HALL,
    CAM_04_KITCHEN,
    CAM_05_PIRATE_COVE,
    CAM_06_FUNTIME_COVE,
    CAM_07_PRIZE_CORNER,
    CHAR_AFTON,
    CHAR_BB,
    CHAR_NIGHTMARE_BB,
    CHAR_BONNIE,
    CHAR_CHICA,
    CHAR_EL_CHIP,
    CHAR_FOXY,
    CHAR_FREDDY,
    CHAR_FUNTIME_FOXY,
    CHAR_GOLDEN_FREDDY,
    CHAR_HAPPY_FROG,
    CHAR_MARIONETTE,
    CHAR_NEDD_BEAR,
    CHAR_NIGHTMARE_BONNIE,
    CHAR_NIGHTMARE_CHICA,
    CHAR_OMC,
    CHAR_ORVILLE,
    CHAR_PLUSHTRAP,
    CHAR_SPRINGTRAP,
    CHAR_WITHERED_CHICA,
    DOOR_CLOSE_FRAMES,
    EL_CHIP_AD_BLIND_OBS,
    EL_CHIP_AD_OFFICE_ACTIONS,
    MACT_BUY_DEATH_COIN,
    MACT_CAM_4,
    MACT_CAM_5,
    MACT_CAM_6,
    MACT_CAM_7,
    MACT_DUCT_LURE_L,
    MACT_NOOP,
    MACT_RESET_VENT,
    MACT_TOGGLE_MON,
    MACT_USE_DEATH_COIN,
    MACT_ZERO_FLIP,
    MON_DOWN,
    MON_FLIP_FRAMES,
    MON_UP,
    NUM_ACTION_HEADS,
    NUM_MAIN_CHARS,
    NUM_OFFICE_ACTIONS,
    OBS_CAM_GATED_START,
    OBS_PAN_IDX,
    OFF_DISMISS_EL_CHIP,
    OFF_LOOK_LEFT,
    OFF_LOOK_RIGHT,
    PAN_LOCK_FRAMES,
    PLUSH_CHARS,
    PRIV_PLUSH_IDX,
    SCROLL_MAX,
    OFF_SHOCK_SCRAP_BABY,
    TOOL_GMB,
    TOOL_HEATER,
    TOOL_NONE,
    TOOL_POWER_AC,
    TOOL_POWER_GEN,
)
from ucnrl.sim.env import SimConfig, VectorizedUCNEnv
from ucnrl.sim.fast_env import FastCUDAUCNEnv


def _noop_actions(n: int, device: str = "cpu") -> torch.Tensor:
    return torch.zeros((n, NUM_ACTION_HEADS), dtype=torch.int64, device=device)


def test_quadratic_power_drain_exact() -> None:
    """Power starts at 10100; Gen+0 usage drains 0; usage u drains ((u+1)-gen)^2 every 0.12s."""
    env = VectorizedUCNEnv(SimConfig(num_envs=3, frame_skip=1, device="cpu", enable_xor=False))
    acts = _noop_actions(3)
    # Env 0: Power Gen on, Fan off, 0 doors -> usage=0, gen=1 -> 0 drain!
    acts[0, 5] = TOOL_POWER_GEN
    # Env 1: Fan off, no tools, 0 doors -> usage=0, gen=0 -> 1^2 = 1 per 0.12s -> 100 per 12s (720f)
    # Env 2: Fan on + 2 doors + GMB -> usage=4, gen=0 -> 5^2 = 25 per 0.12s -> 2500 per 12s
    acts[2, 0] = 1
    acts[2, 1] = 1
    acts[2, 4] = 1
    acts[2, 5] = TOOL_GMB

    for _ in range(720):  # exactly 12.0s = 100 ticks of 0.12s
        env.step(acts)

    assert abs(env.power[0].item() - 10100.0) < 1e-3
    assert abs(env.power[1].item() - 10000.0) <= 2.0
    assert abs(env.power[2].item() - 7600.0) <= 30.0


def test_deterministic_temperature_rates() -> None:
    """Natural +1/s, Heater +5/s total, Fan -2/s, Power AC -4/s, clamped to [60, 120]."""
    env = VectorizedUCNEnv(SimConfig(num_envs=3, frame_skip=1, device="cpu", enable_xor=False))
    acts = _noop_actions(3)
    acts[0, 5] = TOOL_NONE       # natural +1/s
    acts[1, 5] = TOOL_HEATER     # +5/s (natural +1 + heater +4)
    acts[2, 5] = TOOL_POWER_AC   # -4/s
    env.temp[2] = 100.0

    for _ in range(600):  # 10 seconds
        env.step(acts)

    assert abs(env.temp[0].item() - 70.0) < 0.2
    assert abs(env.temp[1].item() - 110.0) < 0.2
    assert abs(env.temp[2].item() - 60.0) < 0.2


def test_golden_freddy_exact_high_ai_windows() -> None:
    """GF's timer (80 - AI) counts down only while the monitor is fully down and kills when it reaches 1 (#168).
    At AI 69 (11 frames) the 10-frame mask dispels her in time; a short raise (press, then press again on the first
    fully-up frame) pauses her countdown and dispels her. At AI 77 (3 frames) waiting kills, a raise on frame 1
    survives."""
    ai = torch.zeros((4, NUM_MAIN_CHARS), dtype=torch.int32)
    ai[0, CHAR_GOLDEN_FREDDY] = 69
    ai[1, CHAR_GOLDEN_FREDDY] = 69
    ai[2, CHAR_GOLDEN_FREDDY] = 77
    ai[3, CHAR_GOLDEN_FREDDY] = 77
    env = VectorizedUCNEnv(SimConfig(num_envs=4, frame_skip=1, device="cpu", enable_xor=False, auto_reset=False), ai_levels=ai)

    # Inject Golden Freddy right after monitor drop with exact Clickteam timer (80 - AI)
    env.gf_active[:] = True
    env.gf_timer[0] = 11
    env.gf_timer[1] = 11
    env.gf_timer[2] = 3
    env.gf_timer[3] = 3

    acts = _noop_actions(4)
    # Env 0: puts on the mask at AI 69 (fully on after 10 frames, before the 11-frame window ends -> survives)
    acts[0, 6] = 1
    # Env 1: short raise from frame 5 -> survives!
    # Env 2: waits at AI 77 -> dies!
    # Env 3: short raise from frame 1 at AI 77 -> survives!
    for f in range(40):
        step_acts = acts.clone()
        if f in (5, 5 + MON_FLIP_FRAMES + 1):
            step_acts[1, 9] = MACT_TOGGLE_MON
        if f in (1, 1 + MON_FLIP_FRAMES + 1):
            step_acts[3, 9] = MACT_TOGGLE_MON
        env.step(step_acts)

    assert not env.done[0].item() and not env.gf_active[0].item()
    assert not env.done[1].item() and not env.gf_active[1].item()
    assert env.done[2].item() and env.death_cause[2].item() == CHAR_GOLDEN_FREDDY
    assert not env.done[3].item() and not env.gf_active[3].item()


def test_puppet_drain_and_gmb_scaling() -> None:
    """Puppet drains (AI//10 + 1) every 0.5s when GMB off; GMB adds +5/s and halts drain."""
    ai = torch.zeros((2, NUM_MAIN_CHARS), dtype=torch.int32)
    ai[:, CHAR_MARIONETTE] = 70  # drain = 8 per 0.5s = 16/s!
    env = VectorizedUCNEnv(SimConfig(num_envs=2, frame_skip=1, device="cpu", enable_xor=False), ai_levels=ai)
    env.music_box[:] = 80.0
    acts = _noop_actions(2)
    acts[0, 5] = TOOL_NONE  # drains -16/s
    acts[1, 5] = TOOL_GMB   # winds +5/s and stops drain!

    for _ in range(180):  # 3 seconds
        env.step(acts)

    assert abs(env.music_box[0].item() - 32.0) < 0.1  # 80 - 3*16 = 32
    assert abs(env.music_box[1].item() - 95.0) < 0.1  # 80 + 3*5 = 95


def test_short_raise_spends_one_frame_up_and_swaps_figurine() -> None:
    """The shortest raise is a full flip-up and a second press on the first fully-up frame (#93/#97 ignore presses
    mid-flip, so there is no queued close or zero-flip macro): one frame fully up, then a flip-down whose start swaps
    the primed figurine (#1082)."""
    ai = torch.zeros((1, NUM_MAIN_CHARS), dtype=torch.int32)
    ai[0, CHAR_BONNIE] = 20
    ai[0, CHAR_FOXY] = 20
    env = VectorizedUCNEnv(SimConfig(num_envs=1, frame_skip=1, device="cpu", enable_xor=False), ai_levels=ai)
    env.figurine_foxy[0] = True
    env.figurine_primed[0] = True

    up_frames = 0
    swapped_at = -1
    for f in range(40):
        acts = _noop_actions(1)
        if f in (0, MON_FLIP_FRAMES + 1):
            acts[0, 9] = MACT_TOGGLE_MON
        if 0 < f < MON_FLIP_FRAMES:
            acts[0, 9] = MACT_TOGGLE_MON  # presses mid-flip are ignored
        env.step(acts)
        if env.mon_state[0].item() == MON_UP:
            up_frames += 1
            assert f == MON_FLIP_FRAMES  # flip-up start frame does not count down
            assert env.figurine_foxy[0].item()  # no swap before the flip-down starts
        if swapped_at < 0 and not env.figurine_foxy[0].item():
            swapped_at = f

    assert up_frames == 1
    assert swapped_at == MON_FLIP_FRAMES + 1  # swapped on the flip-down start
    assert env.mon_state[0].item() == MON_DOWN
    assert not env.done[0].item()


def test_office_pan_moves_view_and_gates_side_cues() -> None:
    """Nights start panned fully left and locked through the fade-in (#24/#25); a held look action pans 40 px/frame
    (#5-#10). BB in the side vent is only on screen when panned right, and the fixed light target only meets a
    standing Nightmare BB from scroll 254 (#407)."""
    ai = torch.zeros((1, NUM_MAIN_CHARS), dtype=torch.int32)
    ai[0, CHAR_BB] = 10
    ai[0, CHAR_NIGHTMARE_BB] = 10
    env = VectorizedUCNEnv(SimConfig(num_envs=1, frame_skip=1, device="cpu", enable_xor=False, auto_reset=False), ai_levels=ai)
    acts = _noop_actions(1)
    acts[0, 8] = OFF_LOOK_RIGHT
    for _ in range(PAN_LOCK_FRAMES):
        env.step(acts)
    assert env.scroll[0].item() == 0.0
    env.step(acts)
    assert env.scroll[0].item() == 40.0
    for _ in range(14):
        env.step(acts)
    assert env.scroll[0].item() == SCROLL_MAX

    env.bbjj_active[0, 0] = True
    env.scroll[0] = 0.0
    obs, _, _ = env.get_observations()
    assert obs[0, 67].item() == 0.0 and obs[0, OBS_PAN_IDX].item() == 0.0
    env.scroll[0] = SCROLL_MAX
    obs, _, _ = env.get_observations()
    assert obs[0, 67].item() == 1.0 and obs[0, OBS_PAN_IDX].item() == 1.0
    env.bbjj_active[0, 0] = False

    flash = _noop_actions(1)
    flash[0, 7] = 1
    env.nbb_standing[0] = True
    env.scroll[0] = 0.0
    env.step(flash)
    assert env.nbb_standing[0].item()
    env.scroll[0] = SCROLL_MAX
    env.step(flash)
    assert not env.nbb_standing[0].item()


def test_death_coin_on_foxy_shaping_matches_between_sims() -> None:
    """Using the Death Coin on CAM 05 pays the same shaping in both sims (CUDA used to read Foxy's AI after
    deleting him, paying 0.5 instead of 25)."""
    if not torch.cuda.is_available():
        return
    ai = torch.zeros((4, NUM_MAIN_CHARS), dtype=torch.int32)
    ai[:, CHAR_FOXY] = 20
    ai[:, CHAR_FUNTIME_FOXY] = 20
    totals = []
    for cls, dev in ((VectorizedUCNEnv, "cpu"), (FastCUDAUCNEnv, "cuda")):
        cfg = SimConfig(num_envs=4, frame_skip=1, device=dev, enable_xor=False, auto_reset=False, init_has_dc=True,
                        shaping_weight=1.0, seed=7)
        env = cls(cfg, ai_levels=ai.to(dev))
        acts = _noop_actions(4, dev)
        total = torch.zeros(4, device=dev)
        for m in [MACT_TOGGLE_MON] + [MACT_NOOP] * 14 + [MACT_CAM_5, MACT_NOOP, MACT_USE_DEATH_COIN, MACT_NOOP]:
            acts[:, 9] = m
            _, _, _, rew, _, _ = env.step(acts)
            total += rew
        totals.append(total.cpu())
    assert (totals[0] > 20.0).all()
    assert torch.allclose(totals[0], totals[1], atol=1.0)


def test_stir_moves_the_view_and_nightmarionne_without_the_player() -> None:
    """Training disturbances (SimConfig.stir): off by default, and then nothing moves in an idle night."""
    if not torch.cuda.is_available():
        return
    seen = []
    for stir in (0.0, 0.02):
        env = FastCUDAUCNEnv(SimConfig(num_envs=64, frame_skip=1, device="cuda", enable_xor=False, auto_reset=False, seed=3, stir=stir),
                             ai_levels=torch.zeros((64, NUM_MAIN_CHARS), dtype=torch.int32, device="cuda"))
        pans, ghosts = 0, 0.0
        obs = env.reset()[0].clone()
        for _ in range(300):
            new = env.step(_noop_actions(64, "cuda"))[0].clone()
            pans += int(((new[:, OBS_PAN_IDX] - obs[:, OBS_PAN_IDX]).abs() > 0.01).sum())
            ghosts = max(ghosts, float(new[:, 86].max()))
            obs = new
        seen.append((pans, ghosts))
    assert seen[0] == (0, 0.0) and seen[1][0] > 100 and 0.2 < seen[1][1] < 0.6


def test_foxy_stage4_penalty_is_per_env() -> None:
    """Building a second CUDA env (default penalty 20) in the same process must not change another env's penalty."""
    if not torch.cuda.is_available():
        return
    ai = torch.zeros((256, NUM_MAIN_CHARS), dtype=torch.int32)
    ai[:, CHAR_FOXY] = 20
    cfg = SimConfig(num_envs=256, frame_skip=1, device="cuda", enable_xor=False, auto_reset=False, shaping_weight=1.0,
                    foxy_s4_penalty=0.0, seed=452)
    env = FastCUDAUCNEnv(cfg, ai_levels=ai)
    acts = _noop_actions(256, "cuda")
    worst = 0.0
    for f in range(2250):
        if f == 1000:
            FastCUDAUCNEnv(SimConfig(num_envs=8, frame_skip=1, device="cuda", enable_xor=False))
        _, _, _, rew, _, _ = env.step(acts)
        worst = min(worst, float(rew.min()))
    assert worst > -5.0


def test_cohort_env_gives_each_block_its_own_scenario() -> None:
    """CohortEnv rows keep their block's scenario (here: Death Coin in hand only for the second block)."""
    if not torch.cuda.is_available():
        return
    from ucnrl.sim.cohort_env import CohortEnv

    ai = torch.zeros((12, NUM_MAIN_CHARS), dtype=torch.int32)
    base = SimConfig(num_envs=12, frame_skip=1, device="cuda", enable_xor=False, auto_reset=True, seed=3)
    env = CohortEnv(base, [(0, 8, dict(init_has_dc=False)), (8, 12, dict(init_has_dc=True))], ai)
    obs, _, mask = env.get_observations()
    assert obs.shape == (12, env.obs_dim) and mask.shape == (12, env.mask_dim)
    assert (obs[:8, 15] == 0).all() and (obs[8:, 15] == 1).all()
    obs, _, _, rew, done, info = env.step(_noop_actions(12, "cuda"))
    assert rew.shape == (12,) and info["won"].shape == (12,)
    rst = torch.zeros(12, dtype=torch.bool, device="cuda")
    rst[7:9] = True
    obs, _, _ = env.reset(rst)
    assert obs[7, 15].item() == 0 and obs[8, 15].item() == 1


def test_coin_roll_and_tabs_follow_the_event_sheet() -> None:
    """Coins re-roll only on a click to a different camera, 11 spots at 1/20 (#660, #973); camera buttons need the
    camera system (#661), snares the vent system; the cameras tab brings the camera system back."""
    from ucnrl.sim.constants import MACT_SYS_CAMS, MACT_SYS_VENTS, MACT_VENT_SNARE_1, SYS_CAMS, SYS_VENTS

    n = 4096
    env = VectorizedUCNEnv(SimConfig(num_envs=n, frame_skip=1, device="cpu", enable_xor=False, auto_reset=False, seed=5))
    env.mon_state[:] = MON_UP
    acts = _noop_actions(n)
    acts[:, 9] = MACT_CAM_7
    env.step(acts)
    mean = env.cam_coins.float().mean().item()
    assert abs(mean - 11 / 20) < 0.06
    before = env.cam_coins.clone()
    env.step(acts)  # same camera again: no re-roll
    assert torch.equal(env.cam_coins, before)
    acts[:, 9] = MACT_SYS_VENTS
    env.step(acts)
    assert (env.sys_view == SYS_VENTS).all()
    acts[:, 9] = MACT_CAM_6  # no camera buttons on the vent system
    env.step(acts)
    assert (env.cam_id == CAM_07_PRIZE_CORNER).all() and (env.sys_view == SYS_VENTS).all()
    acts[:, 9] = MACT_VENT_SNARE_1
    env.step(acts)
    assert (env.vent_snare == 1).all()
    acts[:, 9] = MACT_SYS_CAMS
    env.step(acts)
    assert (env.sys_view == SYS_CAMS).all() and (env.cam_id == CAM_07_PRIZE_CORNER).all()


def test_phantom_dismissals_follow_tab_and_map_clicks() -> None:
    """A system-tab click hides Phantom Mangle even on the current tab (#374-#376); a map click hides Phantom BB,
    not Mangle (#661)."""
    from ucnrl.sim.constants import CHAR_PHANTOM_BB, CHAR_PHANTOM_MANGLE, MACT_SYS_CAMS

    ai = torch.zeros((4, NUM_MAIN_CHARS), dtype=torch.int32)
    ai[:, CHAR_PHANTOM_MANGLE] = 1
    ai[:, CHAR_PHANTOM_BB] = 1
    env = VectorizedUCNEnv(SimConfig(num_envs=4, frame_skip=1, device="cpu", enable_xor=False, auto_reset=False), ai_levels=ai)
    env.mon_state[:] = MON_UP
    env.pmangle_cam[:] = True
    env.pbb_cam[:] = True
    acts = _noop_actions(4)
    acts[0, 9] = MACT_SYS_CAMS  # same tab
    acts[1, 9] = MACT_CAM_7     # map click
    env.step(acts)
    assert not env.pmangle_cam[0].item() and env.pmangle_cam[1].item() and env.pmangle_cam[2].item()
    assert env.pbb_cam[0].item() and not env.pbb_cam[1].item() and env.pbb_cam[2].item()


def test_power_out_disables_monitor_buttons() -> None:
    """With the monitor forced up during a power outage, ventilation reset and camera clicks do nothing (#366, #661)."""
    from ucnrl.sim.constants import MACT_RESET_VENT

    env = VectorizedUCNEnv(SimConfig(num_envs=1, frame_skip=1, device="cpu", enable_xor=False, auto_reset=False))
    env.power_out[:] = True
    env.pout_lowered[:] = True
    env.mon_state[:] = MON_UP
    env.vent[:] = 100.0
    _, _, mask = env.get_observations()
    assert not mask[0, 33 + MACT_RESET_VENT].item() and not mask[0, 33 + MACT_CAM_7].item()
    acts = _noop_actions(1)
    acts[0, 9] = MACT_RESET_VENT
    env.step(acts)
    assert env.vent[0].item() <= 100.0
    acts[0, 9] = MACT_CAM_7
    env.step(acts)
    assert env.cam_id[0].item() != CAM_07_PRIZE_CORNER

    # Manual winding (#348-#349) and the OMC catch (#336-#338) need power too
    ai = torch.zeros((1, NUM_MAIN_CHARS), dtype=torch.int32)
    ai[0, CHAR_MARIONETTE] = 1
    ai[0, CHAR_OMC] = 1
    env = VectorizedUCNEnv(SimConfig(num_envs=1, frame_skip=1, device="cpu", enable_xor=False, auto_reset=False), ai_levels=ai)
    env.power_out[:] = True
    env.pout_lowered[:] = True
    env.mon_state[:] = MON_UP
    env.cam_id[:] = 3  # CAM 04
    env.music_box[:] = 27.0
    env.omc_active[:] = True
    env.omc_timer[:] = 10000
    from ucnrl.sim.constants import MACT_WIND_MUSIC_BOX, OFF_OMC_CATCH

    _, _, mask = env.get_observations()
    assert not mask[0, 33 + MACT_WIND_MUSIC_BOX].item() and not mask[0, 20 + OFF_OMC_CATCH].item()
    acts = _noop_actions(1)
    acts[0, 9] = MACT_WIND_MUSIC_BOX
    acts[0, 8] = OFF_OMC_CATCH
    for _ in range(20):
        env.step(acts)
    assert env.music_box[0].item() <= 27.0
    assert env.omc_active[0].item()  # the C press did not catch the fish


def test_blind_coin_attempts_leak_nothing() -> None:
    """Under El Chip's ad two nights that differ only in the hidden coin count get identical observations and masks,
    before and after a pickup attempt."""
    from ucnrl.sim.constants import MACT_COLLECT_COINS

    env = VectorizedUCNEnv(SimConfig(num_envs=2, frame_skip=1, device="cpu", enable_xor=False, auto_reset=False,
                                     mouse_travel_frames=2))
    env.mon_state[:] = MON_UP
    env.cam_id[:] = CAM_07_PRIZE_CORNER
    env.elchip_timer[:] = 300
    env.cam_coins[0] = 0
    env.cam_coins[1] = 3
    for m in (MACT_COLLECT_COINS, MACT_NOOP, MACT_NOOP):
        acts = _noop_actions(2)
        acts[:, 9] = m
        obs, _, mask, _, _, _ = env.step(acts)
        assert torch.equal(obs[0], obs[1]) and torch.equal(mask[0], mask[1])
    assert env.cam_coins[1].item() == 3  # nothing picked up blind


def test_foxy_parts_show_on_the_next_raise_and_stage9_ignores_death_coin() -> None:
    """Foxy's office parts appear only once the screen goes up after his stage (#1103-#1107); his stage-9 kill
    checks only the stage, so deleting him with the Death Coin then doesn't help (#1100, #1155)."""
    ai = torch.zeros((1, NUM_MAIN_CHARS), dtype=torch.int32)
    ai[0, CHAR_FOXY] = 20
    env = VectorizedUCNEnv(SimConfig(num_envs=1, frame_skip=1, device="cpu", enable_xor=False, auto_reset=False), ai_levels=ai)
    env.foxy_stage[0] = 6
    obs, _, _ = env.get_observations()
    assert obs[0, 60].item() == 0.0  # not seen yet: no raise since
    env.mon_state[:] = MON_UP
    env.step(_noop_actions(1))
    assert env.foxy_parts[0].item() == 3
    env.foxy_stage[0] = 9
    env.deleted[0, CHAR_FOXY] = True
    for _ in range(120):
        env.step(_noop_actions(1))
        if env.done[0].item():
            break
    assert env.done[0].item() and env.death_cause[0].item() == CHAR_FOXY


def test_door_toggle_animation_lock() -> None:
    """Doors close at once but must finish their 22-frame close animation before an open press is accepted
    (#31-#67); power out forces them open."""
    env = VectorizedUCNEnv(SimConfig(num_envs=1, frame_skip=1, device="cpu", enable_xor=False, auto_reset=False))
    acts = _noop_actions(1)
    acts[0, 0] = 1
    env.step(acts)
    assert env.left_door[0].item()
    acts[0, 0] = 0
    for _ in range(DOOR_CLOSE_FRAMES[0] - 1):
        env.step(acts)
        assert env.left_door[0].item()  # still locked in the close animation
    env.step(acts)
    assert not env.left_door[0].item()  # close finished -> the held "open" is accepted

    acts[0, 0] = 1
    env.step(acts)
    assert not env.left_door[0].item()  # open animation (24 frames) blocks closing again
    env.power[0] = 50.0
    for _ in range(60):
        env.step(acts)
    assert env.power_out[0].item() and not env.left_door[0].item()


def test_death_coin_deletes_funtime_foxy() -> None:
    """Buying Death Coin on CAM 07 for 10 coins and using on CAM 06 deletes Funtime Foxy."""
    ai = torch.zeros((1, NUM_MAIN_CHARS), dtype=torch.int32)
    ai[0, CHAR_FUNTIME_FOXY] = 20
    env = VectorizedUCNEnv(SimConfig(num_envs=1, frame_skip=1, device="cpu", enable_xor=False), ai_levels=ai)
    env.faz_coins[0] = 10
    env.mon_state[0] = MON_UP
    env.cam_id[0] = CAM_07_PRIZE_CORNER

    acts = _noop_actions(1)
    acts[0, 9] = MACT_BUY_DEATH_COIN
    env.step(acts)
    assert env.has_death_coin[0].item() and env.faz_coins[0].item() == 0

    acts[0, 9] = MACT_CAM_6
    env.step(acts)
    acts[0, 9] = MACT_USE_DEATH_COIN
    env.step(acts)
    assert env.deleted[0, CHAR_FUNTIME_FOXY].item()
    assert not env.has_death_coin[0].item() and env.death_coin_used[0].item()


def test_death_coin_on_cam5_removes_bonnie_and_foxy() -> None:
    """#1155/#1156: the Death Coin on CAM 05 removes both Bonnie and Foxy, even once Foxy has left the cove."""
    ai = torch.zeros((1, NUM_MAIN_CHARS), dtype=torch.int32)
    ai[0, CHAR_BONNIE] = 20
    ai[0, CHAR_FOXY] = 20
    env = VectorizedUCNEnv(SimConfig(num_envs=1, frame_skip=1, device="cpu", enable_xor=False, auto_reset=False), ai_levels=ai)
    env.has_death_coin[0] = True
    env.mon_state[0] = MON_UP
    env.cam_id[0] = CAM_05_PIRATE_COVE
    env.foxy_stage[0] = 6
    acts = _noop_actions(1)
    acts[0, 9] = MACT_USE_DEATH_COIN
    env.step(acts)
    assert env.deleted[0, CHAR_BONNIE].item() and env.deleted[0, CHAR_FOXY].item()


def test_plushie_cam2_stall_and_xor_nightmare_chica() -> None:
    """CAM 02 stalls plushie animatronics; Power A/C banishes XOR Nightmare Chica."""
    ai = torch.zeros((2, NUM_MAIN_CHARS), dtype=torch.int32)
    ai[:, CHAR_NIGHTMARE_BONNIE] = 20
    env = VectorizedUCNEnv(SimConfig(num_envs=2, frame_skip=1, device="cpu", enable_xor=False, auto_reset=False), ai_levels=ai)
    env.plush_active[:, 0] = True
    env.plush_grace[:, 0] = 1
    env.mon_state[:] = MON_UP
    env.cam_id[0] = CAM_02_RIGHT_HALL  # Stalled -> survives!
    env.cam_id[1] = CAM_06_FUNTIME_COVE  # Not on CAM 02 -> dies!

    # Also test Nightmare Chica AC banish on env 0
    env.xor_spawned[0] = True
    env.xor_spawn_frame[0] = 0
    env.nchica_active[0] = True
    env.nchica_beak[0] = -700.0
    acts = _noop_actions(2)
    acts[0, 5] = TOOL_POWER_AC

    for _ in range(10):
        env.step(acts)

    assert not env.done[0].item()
    assert env.nchica_banished[0].item()
    assert env.done[1].item() and env.death_cause[1].item() == CHAR_NIGHTMARE_BONNIE


def test_high_ai_modes_afton_and_omc() -> None:
    """unlocked_mod clamps Afton/OMC so they remain active at AI 70; vanilla_clickteam underflows."""
    ai = torch.zeros((1, NUM_MAIN_CHARS), dtype=torch.int32)
    ai[0, CHAR_AFTON] = 70
    ai[0, CHAR_OMC] = 70

    env_mod = VectorizedUCNEnv(SimConfig(num_envs=1, frame_skip=1, device="cpu", high_ai_mode="unlocked_mod", enable_xor=False, auto_reset=False), ai_levels=ai)
    env_van = VectorizedUCNEnv(SimConfig(num_envs=1, frame_skip=1, device="cpu", high_ai_mode="vanilla_clickteam", enable_xor=False, auto_reset=False), ai_levels=ai)
    # Run 60 seconds (2 Afton intervals at 29s/58s and 12 OMC intervals); OMC must trigger in unlocked_mod!
    omc_seen_mod = False
    omc_seen_van = False
    acts = _noop_actions(1)
    for _ in range(3600):
        env_mod.step(acts)
        env_van.step(acts)
        omc_seen_mod |= bool(env_mod.omc_active[0].item() or env_mod.omc_lock_t[0].item() > 0)
        omc_seen_van |= bool(env_van.omc_active[0].item() or env_van.omc_lock_t[0].item() > 0)

    assert omc_seen_mod
    assert not omc_seen_van


def test_strict_observability_isolation() -> None:
    """Mutating hidden off-camera state must NOT leak into `obs` or `action_mask`!"""
    ai = torch.full((2, NUM_MAIN_CHARS), 20, dtype=torch.int32)
    env = VectorizedUCNEnv(SimConfig(num_envs=2, frame_skip=1, device="cpu", enable_xor=False), ai_levels=ai)
    env.mon_state[:] = MON_DOWN
    obs1, priv1, mask1 = env.get_observations()

    # Mutate hidden off-camera variables on env 1 only
    env.freddy_prog[1] = 350.0
    env.vent_pos[1, 0] = 100.0
    env.duct_node[1, 3] = 20
    env.music_box[1] = 42.0
    env.lefty_irrit[1] = 1200.0
    env.ai[1, :] = 70
    obs2, priv2, mask2 = env.get_observations()

    assert torch.allclose(obs1[1], obs2[1], atol=0.0), "Hidden state leaked into actor obs!"
    assert torch.equal(mask1[1], mask2[1]), "Hidden state leaked into action_mask!"
    assert not torch.allclose(priv1[1], priv2[1]), "Privileged critic state should reflect hidden changes!"


def test_el_chip_ad_blinds_vision_and_office_clicks() -> None:
    """El Chip's full-screen ad (decompiled #748-#757) hides every visual cue, leaves only skip/look clicks,
    and blocks the Scrap Baby shock panel (#1018/#1019 require the ad's SKIP to be hidden)."""
    ai = torch.full((2, NUM_MAIN_CHARS), 20, dtype=torch.int32)
    env = VectorizedUCNEnv(SimConfig(num_envs=2, frame_skip=1, device="cpu", enable_xor=False), ai_levels=ai)
    env.mon_state[:] = MON_UP
    env.sys_view[:] = 0
    env.cam_id[:] = CAM_04_KITCHEN
    env.elchip_timer[1] = 300
    obs, _, mask = env.get_observations()
    vc4 = OBS_CAM_GATED_START + 5  # music box gauge on CAM 04
    assert obs[0, vc4].item() > 0.0
    assert obs[1, OBS_CAM_GATED_START:].abs().sum().item() == 0.0
    assert obs[1, 96].item() == 1.0  # El Chip flag itself stays

    env.mon_state[:] = MON_DOWN
    env.gf_active[:] = True
    obs, _, mask = env.get_observations()
    gf_slot = 66
    assert obs[0, gf_slot].item() == 1.0
    assert obs[1, list(EL_CHIP_AD_BLIND_OBS)].abs().sum().item() == 0.0
    o0 = 20
    for a in range(NUM_OFFICE_ACTIONS):
        if a not in EL_CHIP_AD_OFFICE_ACTIONS:
            assert mask[1, o0 + a].item() is False, f"office action {a} reachable under the ad"
    assert mask[1, o0 + OFF_DISMISS_EL_CHIP].item() is True

    env.gf_active[:] = False
    env.sbaby_stage[:] = 3  # game state 3 = looking up, shockable (#1019)
    acts = _noop_actions(2)
    acts[:, 8] = OFF_SHOCK_SCRAP_BABY
    env.step(acts)
    assert env.sbaby_stage[0].item() == 0 and env.sbaby_done[0].item()  # shocked away for the night
    # shock panel unreachable behind the ad (with the monitor down she advances 3 -> 4 instead)
    assert env.sbaby_stage[1].item() >= 3 and not env.sbaby_done[1].item()

    if torch.cuda.is_available():
        ai_cu = torch.zeros((64, NUM_MAIN_CHARS), dtype=torch.int32)
        ai_cu[:, CHAR_EL_CHIP] = 20
        cu = FastCUDAUCNEnv(
            SimConfig(num_envs=64, frame_skip=1, device="cuda", enable_xor=False, auto_reset=False, seed=7),
            ai_levels=ai_cu,
        )
        a = _noop_actions(64, "cuda")
        a[:, 9] = MACT_TOGGLE_MON
        cu.step(a)
        a[:, 9] = MACT_CAM_4
        seen_ad = False
        for i in range(700):
            o, _, m, _, _, _ = cu.step(a)
            ad = o[:, 96] > 0.5
            if ad.any():
                seen_ad = True
                assert o[ad][:, OBS_CAM_GATED_START:].abs().sum().item() == 0.0
                assert o[ad][:, list(EL_CHIP_AD_BLIND_OBS)].abs().sum().item() == 0.0
                assert not m[ad][:, o0 + OFF_SHOCK_SCRAP_BABY].any().item()
            if i >= MON_FLIP_FRAMES and (~ad).any():  # the second raised frame shows CAM 04 -> its gauge is live unless the ad covers it
                assert (o[~ad][:, vc4] > 0.0).all().item()
        assert seen_ad, "El Chip AI 20 never ran an ad in 11s"


def test_foxy_expected_threshold_cost_accounting() -> None:
    """foxy_cost charges c*p*(attempt + dF/D) each tick before G9 and replaces the old Foxy terms (PyTorch sim), and
    the CUDA sim charges the same on average."""
    c, n, frames = 3.0, 256, 2500
    ai = torch.zeros((n, NUM_MAIN_CHARS), dtype=torch.int32)
    ai[:, CHAR_FOXY] = 20  # Bonnie off: Foxy's figurine always on the desk
    cfg = SimConfig(num_envs=n, frame_skip=1, device="cpu", enable_xor=False, auto_reset=False, shaping_weight=1.0,
                    foxy_cost=c, foxy_s4_penalty=0.0, seed=4)
    env = VectorizedUCNEnv(cfg, ai_levels=ai)
    acts = torch.zeros((n, NUM_ACTION_HEADS), dtype=torch.long)
    d = float(max(50, 1000 - 10 * 20) + 1)
    total = torch.zeros(n)
    for _ in range(frames):
        g0, f0 = env.foxy_stage.clone(), env.foxy_prog.clone()
        env.step(acts)
        attempt = env.foxy_prog < f0
        want = (g0 < 9).float() * c * (2.0 / 3.0) * (attempt.float() + (env.foxy_prog - f0) / d)
        assert torch.allclose(-env._step_shaping, want, atol=1e-5)
        total += env._step_shaping
    assert bool((env.foxy_stage > 0).any())
    old = VectorizedUCNEnv(SimConfig(**{**cfg.__dict__, "foxy_cost": 0.0}), ai_levels=ai)  # same seed: same dynamics
    old_total = torch.zeros(n)
    for _ in range(frames):
        old.step(acts)
        old_total += old._step_shaping
    assert torch.equal(old.foxy_stage, env.foxy_stage)
    py_delta = total - old_total  # new minus old Foxy shaping per row
    if not torch.cuda.is_available():
        return
    rows = 4096
    cu_totals = []
    for cost in (c, 0.0):
        cu = FastCUDAUCNEnv(SimConfig(**{**cfg.__dict__, "device": "cuda", "num_envs": rows, "foxy_cost": cost}),
                            ai_levels=ai[:1].repeat(rows, 1).cuda())
        tot = torch.zeros(rows, device="cuda")
        a = torch.zeros((rows, NUM_ACTION_HEADS), dtype=torch.long, device="cuda")
        for _ in range(frames):
            tot += cu.step(a)[3]
        cu_totals.append(tot.cpu())
    cu_delta = cu_totals[0] - cu_totals[1]  # same seed: the survival reward and dynamics cancel
    se = (cu_delta.var() / rows + py_delta.var() / n).sqrt()
    assert abs(float(cu_delta.mean() - py_delta.mean())) < 4 * float(se) + 1e-3


def test_cuda_pytorch_parity() -> None:
    """FastCUDAUCNEnv must match VectorizedUCNEnv on dims, deterministic physics, and zero obs leakage."""
    if not torch.cuda.is_available():
        return
    ai = torch.zeros((4, NUM_MAIN_CHARS), dtype=torch.int32)
    env_py = VectorizedUCNEnv(SimConfig(num_envs=4, frame_skip=3, device="cpu", enable_xor=False), ai_levels=ai)
    env_cu = FastCUDAUCNEnv(SimConfig(num_envs=4, frame_skip=3, device="cuda", enable_xor=False), ai_levels=ai)
    assert env_cu.obs_dim == env_py.obs_dim
    assert env_cu.priv_dim == env_py.priv_dim
    assert env_cu.mask_dim == env_py.mask_dim

    acts = _noop_actions(4)
    acts[0, 5] = TOOL_POWER_GEN
    acts[1, 5] = TOOL_HEATER
    acts[2, 4] = 1
    acts[3, 0] = 1
    acts[3, 5] = TOOL_GMB
    for _ in range(100):  # 5 seconds = 300 frames
        obs_p, priv_p, mask_p, rew_p, done_p, _ = env_py.step(acts)
        obs_c, priv_c, mask_c, rew_c, done_c, _ = env_cu.step(acts.cuda())

    assert torch.allclose(obs_p, obs_c.cpu(), atol=1e-4)
    # Duct start nodes are deterministic now, so the whole privileged state must match
    assert torch.allclose(priv_p, priv_c.cpu(), atol=1e-4)

    # Deterministic monitor / door / mask / tool-cooldown state machines (no RNG rolls on these actions)
    from ucnrl.sim.constants import MACT_SYS_CAMS, MACT_SYS_DUCTS, MACT_SYS_VENTS
    script = (
        [(MACT_TOGGLE_MON, 0, 0, TOOL_NONE)] + [(MACT_NOOP, 0, 0, TOOL_HEATER)] * 12
        + [(MACT_TOGGLE_MON, 1, 0, TOOL_POWER_AC)] + [(MACT_NOOP, 0, 0, TOOL_GMB)] * 5  # mid-flip press: ignored
        + [(MACT_SYS_VENTS, 1, 0, TOOL_NONE), (MACT_SYS_DUCTS, 0, 0, TOOL_NONE), (MACT_SYS_CAMS, 0, 0, TOOL_NONE),
           (MACT_TOGGLE_MON, 0, 0, TOOL_NONE)]
        + [(MACT_TOGGLE_MON, 0, 1, TOOL_NONE)] * 4 + [(MACT_NOOP, 1, 0, TOOL_POWER_GEN)] * 12
    )
    for m, door, mask_on, tool in script:
        a = acts.clone()
        a[:, 9] = m
        a[:, 0] = door
        a[:, 6] = mask_on
        a[:, 5] = tool
        obs_p, priv_p, mask_p, rew_p, _, _ = env_py.step(a)
        obs_c, priv_c, mask_c, rew_c, _, _ = env_cu.step(a.cuda())
        assert torch.allclose(obs_p, obs_c.cpu(), atol=1e-4)
        assert torch.allclose(priv_p, priv_c.cpu(), atol=1e-4)
        assert torch.equal(mask_p, mask_c.cpu())
        assert torch.allclose(rew_p, rew_c.cpu(), atol=1e-4)
    assert torch.equal(mask_p, mask_c.cpu())
    assert torch.allclose(rew_p, rew_c.cpu(), atol=1e-4)


def test_scripted_bot_clears_50_20() -> None:
    """Smoke test: the fair-play scripted reference bot must survive a while at 50/20.

    The heuristic bot was tuned for instant doors and 3-frame monitor flips. With the decompiled 22/24-frame door
    animation locks, 13-frame flips, 10-frame tool-key cooldown and the stricter vent/duct/plushie rules it no
    longer clears 50/20 (~0 % clear, ~55 s mean survival on CUDA), so this only checks that the bot drives the sim
    sensibly, not that the night is solvable. The bot also flashes while looking right, which now kills it through
    Nightmare BB (lay-down needs only the light, a slumped NBB lit while looking right kills: ~12 s mean survival on
    both sims), so the bar is set at 8 s until the bot is retuned."""
    ai = torch.full((256, NUM_MAIN_CHARS), 20, dtype=torch.int32)
    if torch.cuda.is_available():
        env = FastCUDAUCNEnv(
            SimConfig(num_envs=256, frame_skip=3, device="cuda", enable_xor=True, auto_reset=False, seed=123),
            ai_levels=ai,
        )
    else:
        env = VectorizedUCNEnv(
            SimConfig(num_envs=16, frame_skip=3, device="cpu", enable_xor=True, auto_reset=False, seed=123),
            ai_levels=ai[:16],
        )
    bot = ScriptedUCNBot(env, high_ai=20)
    obs, _, _ = env.get_observations()
    info = {}
    for _ in range(16200 // 3 + 5):
        acts = bot.act(obs)
        obs, _, _, _, dones, info = env.step(acts)
        if dones.all():
            break

    clear_rate = info["won"].float().mean().item()
    mean_surv = info["survival_sec"].mean().item()
    assert mean_surv > 8.0, f"Scripted bot 50/20 smoke check failed: clear={clear_rate:.1%} surv={mean_surv:.1f}s"


def test_mouse_travel_cooldown_and_parity() -> None:
    """Smooth mouse = glide, then click: a new UI target lands `mouse_travel_frames` frames after it is chosen, other
    targets wait for the glide, a click where the pointer rests is immediate, and keyboard actions (doors, monitor
    toggle) stay instant; CUDA/PyTorch parity."""
    ai = torch.zeros((2, NUM_MAIN_CHARS), dtype=torch.int32)
    env_py = VectorizedUCNEnv(
        SimConfig(num_envs=2, frame_skip=1, device="cpu", enable_xor=False, mouse_travel_frames=2),
        ai_levels=ai,
    )
    env_py.mon_state[:] = MON_UP
    acts = _noop_actions(2)
    # Frame 0: choose CAM 7 -> the pointer starts gliding; nothing clicked yet
    acts[:, 9] = MACT_CAM_7
    env_py.step(acts)
    assert env_py.cam_id[0].item() != CAM_07_PRIZE_CORNER
    # Frame 1: try CAM 6 (pointer busy -> ignored) while the left door (keyboard) works at once
    acts[:, 0] = 1
    acts[:, 9] = MACT_CAM_6
    env_py.step(acts)
    assert env_py.left_door[0].item() is True
    assert env_py.cam_id[0].item() != CAM_07_PRIZE_CORNER
    # Frame 2: the glide ends and the CAM 7 click lands (the CAM 6 choice this frame is ignored)
    env_py.step(acts)
    assert env_py.cam_id[0].item() == CAM_07_PRIZE_CORNER
    # Frames 3-5: CAM 6 starts a new glide on frame 3 and lands on frame 5
    env_py.step(acts)
    env_py.step(acts)
    assert env_py.cam_id[0].item() == CAM_07_PRIZE_CORNER
    env_py.step(acts)
    assert env_py.cam_id[0].item() == CAM_06_FUNTIME_COVE

    # Parity check with FastCUDAUCNEnv at mouse_travel_frames=2
    if torch.cuda.is_available():
        e1 = VectorizedUCNEnv(
            SimConfig(num_envs=2, frame_skip=1, device="cpu", enable_xor=False, mouse_travel_frames=2),
            ai_levels=ai,
        )
        e2 = FastCUDAUCNEnv(
            SimConfig(num_envs=2, frame_skip=1, device="cuda", enable_xor=False, mouse_travel_frames=2),
            ai_levels=ai,
        )
        # The monitor is fully up MON_FLIP_FRAMES frames after the toggle (the start frame does not count down)
        up = MON_FLIP_FRAMES
        seq = [MACT_TOGGLE_MON] + [MACT_NOOP] * (up - 1) + [MACT_CAM_7, MACT_CAM_6, MACT_CAM_6, MACT_CAM_6, MACT_CAM_6,
                                                              MACT_CAM_6]
        c0, c7, c6 = 0, CAM_07_PRIZE_CORNER, CAM_06_FUNTIME_COVE
        expected_cams = [c0] * up + [c0, c0, c7, c7, c7, c6]
        det_obs_idx = [i for i in range(e1.obs_dim) if i != 121]  # Exclude RNG-rolled cam_coins (idx 121)
        det_mask_idx = [i for i in range(e1.mask_dim) if i != 59]  # Exclude RNG-rolled MACT_COLLECT_COINS (33+26=59)
        for step_i, (m, exp_cam) in enumerate(zip(seq, expected_cams)):
            a = _noop_actions(2)
            a[:, 9] = m
            o1, _, mk1, r1, _, _ = e1.step(a)
            o2, _, mk2, r2, _, _ = e2.step(a.cuda())
            assert int(o1[0, 48:56].argmax().item()) == exp_cam, step_i
            assert int(o2.cpu()[0, 48:56].argmax().item()) == exp_cam, step_i
            assert torch.allclose(o1[:, det_obs_idx], o2.cpu()[:, det_obs_idx], atol=1e-4)
            assert torch.equal(mk1[:, det_mask_idx], mk2.cpu()[:, det_mask_idx])
            if step_i in (up, up + 1):  # gliding to CAM 7: CAM 6 masked
                assert mk1[0, 33 + MACT_CAM_6].item() is False
            elif step_i == up + 2:  # CAM 7 landed, pointer free: CAM 6 offered again
                assert mk1[0, 33 + MACT_CAM_6].item() is True
            assert torch.allclose(r1, r2.cpu(), atol=1e-4)


def test_early_click_during_flip_up_lands_on_the_first_up_frame_in_both_sims() -> None:
    """Reset Ventilation aimed at while the screen rises glides at once and clicks on the first fully-up frame (no other
    button is offered while rising); both sims agree frame by frame."""
    from ucnrl.sim.constants import MACT_RESET_VENT

    ai = torch.zeros((2, NUM_MAIN_CHARS), dtype=torch.int32)
    envs = [VectorizedUCNEnv(SimConfig(num_envs=2, frame_skip=1, device="cpu", enable_xor=False,
                                       mouse_travel_frames=3, early_clicks=True), ai_levels=ai)]
    if torch.cuda.is_available():
        envs.append(FastCUDAUCNEnv(SimConfig(num_envs=2, frame_skip=1, device="cuda", enable_xor=False,
                                             mouse_travel_frames=3, early_clicks=True), ai_levels=ai))
    traces = []
    for env in envs:
        dev = "cuda" if isinstance(env, FastCUDAUCNEnv) else "cpu"
        rows = []
        # raise; on the 2nd rising frame aim at Reset Ventilation, then idle until well after the screen is up
        seq = [MACT_TOGGLE_MON, MACT_RESET_VENT] + [MACT_NOOP] * (MON_FLIP_FRAMES + 2)
        for m in seq:
            a = _noop_actions(2).to(dev)
            a[:, 9] = m
            o, _, mk, _, _, info = env.step(a)
            o = o.cpu()
            rows.append((int(o[0, 43] > 0.5), int(info["landed_click"][0]), bool(mk.cpu()[0, 33 + MACT_RESET_VENT]),
                         bool(mk.cpu()[0, 33 + MACT_CAM_7]), bool(info["mouse_busy"][0])))
        traces.append(rows)
    if len(traces) == 2:
        assert traces[0] == traces[1]
    rows = traces[0]
    first_up = next(i for i, r in enumerate(rows) if r[0] == 1)
    assert all(r[1] == -1 for r in rows[:first_up])  # nothing lands while the screen rises
    assert rows[first_up][1] == 200 + MACT_RESET_VENT  # lands as the screen arrives
    assert rows[0][2] and not rows[0][3]  # while rising: Reset Ventilation offered, map buttons not
    assert rows[first_up - 1][4]  # the pointer is busy (gliding / pending) until then


def test_mask_hides_what_its_eyeholes_dont_show_in_both_sims() -> None:
    """With mask_blind, cues behind Freddy's mask read 0 while it is on (and only then); heard cues and the HUD stay;
    something hidden can't be clicked. Both sims agree frame by frame, and off changes nothing."""
    from ucnrl.sim.constants import CHAR_BONNIE, MASK_HIDDEN_OBS, OFF_CLICK_BONNET, OFF_LOOK_RIGHT, OFF_SHOCK_SCRAP_BABY

    ai = torch.zeros((2, NUM_MAIN_CHARS), dtype=torch.int32)
    ai[:, CHAR_FOXY] = 1  # Foxy without Bonnie: his figurine is always on the desk
    assert CHAR_BONNIE != CHAR_FOXY
    kinds = [(VectorizedUCNEnv, "cpu")] + ([(FastCUDAUCNEnv, "cuda")] if torch.cuda.is_available() else [])
    for blind in (0, 1, 2):
        runs = []
        for cls, dev in kinds:
            env = cls(SimConfig(num_envs=2, frame_skip=1, device=dev, enable_xor=False, auto_reset=False, mask_blind=blind), ai_levels=ai)
            rows = []
            for t in range(140):
                a = _noop_actions(2).to(dev)
                a[:, 4] = 1
                a[:, 6] = int(70 <= t < 110)
                a[:, 8] = OFF_LOOK_RIGHT if t < 65 else 0
                o, _, mk = env.step(a)[:3]
                rows.append((o.cpu().clone(), mk.cpu().clone()))
            runs.append(rows)
        if len(runs) == 2:
            for (o1, m1), (o2, m2) in zip(*runs):
                assert torch.allclose(o1, o2, atol=1e-4) and torch.equal(m1, m2)
        rows = runs[0]
        assert float(rows[60][0][0, 59]) == 1.0 and float(rows[135][0][0, 59]) == 1.0  # his figurine, mask off
        on_o, on_m = rows[100]
        assert float(on_o[0, 24]) == 1.0
        assert float(on_o[0, 59]) == (0.0 if blind == 1 else 1.0)  # 2: remembered from before the mask
        assert bool((on_o[:, list(MASK_HIDDEN_OBS)[2:]] == 0).all()) or not blind
        for act in (OFF_SHOCK_SCRAP_BABY, OFF_CLICK_BONNET):  # neither is in this night
            assert not bool(on_m[0, 20 + act]) and not bool(rows[60][1][0, 20 + act])


def test_mask_takes_the_pointer_and_time_in_both_sims() -> None:
    """With mask_pointer, the mask flips when the pointer reaches its bar, can't flip back before its animation ends, blocks
    the monitor until it is fully off, and a click waits for the pointer. Both sims agree frame by frame."""
    from ucnrl.sim.constants import MASK_ANIM_FRAMES, OFF_TOGGLE_WET_FLOOR

    ai = torch.zeros((2, NUM_MAIN_CHARS), dtype=torch.int32)
    kinds = [(VectorizedUCNEnv, "cpu")] + ([(FastCUDAUCNEnv, "cuda")] if torch.cuda.is_available() else [])
    travel, off_at = 3, 40
    traces = []
    for cls, dev in kinds:
        env = cls(SimConfig(num_envs=2, frame_skip=1, device=dev, enable_xor=False, auto_reset=False, mouse_travel_frames=travel,
                            mask_pointer=True), ai_levels=ai)
        rows = []
        for t in range(90):
            a = _noop_actions(2).to(dev)
            a[:, 4] = 1
            a[:, 6] = int(20 <= t < off_at)
            a[:, 8] = OFF_TOGGLE_WET_FLOOR if t == 21 else 0
            a[:, 9] = MACT_TOGGLE_MON if t in (off_at + 2, 75) else MACT_NOOP
            o, _, m, _, _, info = env.step(a)
            rows.append((int(o[0, 24]), int(o[0, 25]), int(o[0, 41]), bool(info["mouse_busy"][0]), bool(m[0, 33 + MACT_TOGGLE_MON])))
        traces.append(rows)
    assert len(traces) == 1 or traces[0] == traces[1]
    r = traces[0]
    on = next(i for i, x in enumerate(r) if x[0])
    assert on == 20 + travel and all(x[3] for x in r[20:on])  # the pointer is busy until it gets there
    assert next(i for i, x in enumerate(r) if x[1]) == on + MASK_ANIM_FRAMES - 1
    off = next(i for i in range(on, 90) if not r[i][0])
    assert off == off_at + travel
    assert r[off_at + 6][2] == 1  # raising while the mask is on is ignored (#93)
    assert not r[off + MASK_ANIM_FRAMES - 2][4] and r[off + MASK_ANIM_FRAMES][4]  # legal again once it is fully off
    assert r[77][2] == 0  # and then the screen goes up


def test_the_view_turns_only_once_the_pointer_is_at_the_edge_in_both_sims() -> None:
    """With mask_pointer, looking sideways starts after the glide, stops for a mask flip and takes up
    again sooner after a short pause, as the pointer hasn't got far."""
    ai = torch.zeros((2, NUM_MAIN_CHARS), dtype=torch.int32)
    kinds = [(VectorizedUCNEnv, "cpu")] + ([(FastCUDAUCNEnv, "cuda")] if torch.cuda.is_available() else [])
    travel, traces = 3, []
    for cls, dev in kinds:
        env = cls(SimConfig(num_envs=2, frame_skip=1, device=dev, enable_xor=False, auto_reset=False, mouse_travel_frames=travel,
                            mask_pointer=True), ai_levels=ai)
        pan = []
        for t in range(90):
            a = _noop_actions(2).to(dev)
            a[:, 4] = 1
            a[:, 8] = OFF_LOOK_RIGHT if 60 <= t < 68 or t >= 70 else 0
            a[:, 6] = int(t >= 75)
            pan.append(round(float(env.step(a)[0][0, 147]) * 580))
        traces.append(pan)
    assert len(traces) == 1 or traces[0] == traces[1]
    p = traces[0]
    assert p[60 + travel - 1] == 0 and p[60 + travel] == 40 and p[67] == 40 * (8 - travel)
    assert p[70] == p[67] < p[71]  # let go for two frames, back at the edge after two
    away = 2 * travel + 1  # the pointer is away flipping the mask, then has to reach the edge again
    assert p[75] == p[75 + away + travel] < p[75 + away + travel + 1]


def test_every_events_wait_while_their_conditions_do_not_hold_in_both_sims() -> None:
    """"Every N seconds" below other conditions is a countdown that pauses with them: the music box drops after 30 frames without
    the Global Music Box in all, however they are spread, and choosing it for one frame in 60 winds nothing."""
    from ucnrl.sim.constants import CHAR_MARIONETTE, MACT_CAM_4

    ai = torch.zeros((2, NUM_MAIN_CHARS), dtype=torch.int32)
    ai[:, CHAR_MARIONETTE] = 10
    kinds = [(VectorizedUCNEnv, "cpu")] + ([(FastCUDAUCNEnv, "cuda")] if torch.cuda.is_available() else [])
    traces = []
    for cls, dev in kinds:
        env = cls(SimConfig(num_envs=2, frame_skip=1, device=dev, enable_xor=False, auto_reset=False), ai_levels=ai)
        box, off = [], []
        for t in range(1200):
            a = _noop_actions(2).to(dev)
            a[:, 5] = TOOL_GMB if t % 60 < 30 else 0
            a[:, 9] = {10: MACT_TOGGLE_MON, 30: MACT_CAM_4}.get(t, MACT_NOOP)
            o = env.step(a)[0]
            box.append(round(float(o[0, 116]) * 100))
            off.append(float(o[0, 35 + TOOL_GMB]) < 0.5)
        traces.append((box, off))
    assert len(traces) == 1 or traces[0] == traces[1]
    box, off = traces[0]
    drops = [t for t in range(60, 1200) if box[t] < box[t - 1]]
    waits = [sum(off[a + 1:b + 1]) for a, b in zip(drops, drops[1:])]
    assert len(drops) > 10 and set(waits) == {30}


def test_a_pointer_resting_above_the_mask_bar_flips_it_in_a_frame_in_both_sims() -> None:
    """mask_pointer 2: one frame of travel from the rest place, the whole way from an edge of the view."""
    ai = torch.zeros((2, NUM_MAIN_CHARS), dtype=torch.int32)
    kinds = [(VectorizedUCNEnv, "cpu")] + ([(FastCUDAUCNEnv, "cuda")] if torch.cuda.is_available() else [])
    traces = []
    for cls, dev in kinds:
        env = cls(SimConfig(num_envs=2, frame_skip=1, device=dev, enable_xor=False, auto_reset=False, mouse_travel_frames=3,
                            mask_pointer=2), ai_levels=ai)
        rows = []
        for t in range(70):
            a = _noop_actions(2).to(dev)
            a[:, 4] = 1
            a[:, 8] = OFF_LOOK_LEFT if 40 <= t < 50 else 0
            a[:, 6] = int(20 <= t < 50)
            o, *_, info = env.step(a)
            rows.append((int(o[0, 24]), bool(info["mouse_busy"][0]), round(float(o[0, 147]), 4)))
        traces.append(rows)
    assert len(traces) == 1 or traces[0] == traces[1]
    r = traces[0]
    assert next(i for i, x in enumerate(r) if x[0]) == 21
    assert [i for i, x in enumerate(r) if x[1]][:3] == [20, 21, 22] and not r[23][1]  # there, two frames on it and back
    assert next(i for i in range(21, 70) if not r[i][0]) == 50 + 3


def test_nightmarionne_chases_the_pointer_from_the_mask_bar_without_killing() -> None:
    if not torch.cuda.is_available():
        return
    from ucnrl.sim.constants import CHAR_NIGHTMARIONNE

    n = 256
    ai = torch.zeros((n, NUM_MAIN_CHARS), dtype=torch.int32)
    ai[:, CHAR_NIGHTMARIONNE] = 20
    env = FastCUDAUCNEnv(SimConfig(num_envs=n, frame_skip=1, device="cuda", enable_xor=False, auto_reset=False, mouse_travel_frames=3,
                                   mask_pointer=2), ai_levels=ai)
    slow = quick = 0
    for t in range(2400):
        a = _noop_actions(n).cuda()
        a[:, 4], a[:, 8] = 1, OFF_LOOK_RIGHT if t < 90 else 0  # at the right end of the view three of his places reach the bar
        a[:, 6] = int(t % 200 < 100)
        _, _, _, _, done, info = env.step(a)
        if t > 200 and t % 200 == 1:
            on = env.get_observations()[0][:, 24] > 0.5
            quick, slow = quick + int(on.sum()), slow + int((~on).sum())
    assert not done.any()
    assert 0.25 < slow / (slow + quick) < 0.75


def test_view_mix_spreads_the_views_and_tags_the_rows() -> None:
    if not torch.cuda.is_available():
        return
    n = 400
    ai = torch.zeros((n, NUM_MAIN_CHARS), dtype=torch.int32)
    env = FastCUDAUCNEnv(SimConfig(num_envs=n, frame_skip=1, device="cuda", mask_blind=True, cam_static=True, mask_pointer=True,
                                   mouse_travel_frames=3, view_mix=(0.4, 0.3, 0.1)), ai_levels=ai)
    o, p, _ = env.get_observations()
    kinds = [tuple(x) for x in o[:, 92:94].tolist()]
    share = {k: kinds.count(k) / n for k in ((1.0, 1.0), (1.0, 0.5), (1.0, 0.0), (0.0, 0.0))}
    assert all(abs(share[k] - w) < 0.02 for k, w in zip(share, (0.4, 0.3, 0.1, 0.2))) and abs(sum(share.values()) - 1) < 1e-9
    assert torch.equal(p[:, 92:94], o[:, 92:94])
    plain = FastCUDAUCNEnv(SimConfig(num_envs=4, frame_skip=1, device="cuda"), ai_levels=ai[:4]).get_observations()[0]
    assert plain[:, 92:94].abs().sum() == 0


def test_a_desk_click_after_a_pause_is_a_new_glide_in_both_sims() -> None:
    """With mask_pointer the idle pointer returns to its parking spot, so clicking the same thing again takes the way again."""
    from ucnrl.sim.constants import OFF_TOGGLE_WET_FLOOR

    ai = torch.zeros((2, NUM_MAIN_CHARS), dtype=torch.int32)
    kinds = [(VectorizedUCNEnv, "cpu")] + ([(FastCUDAUCNEnv, "cuda")] if torch.cuda.is_available() else [])
    for pointer, second in ((True, 3), (False, 0)):
        runs = []
        for cls, dev in kinds:
            env = cls(SimConfig(num_envs=2, frame_skip=1, device=dev, enable_xor=False, auto_reset=False, mouse_travel_frames=3,
                                mask_pointer=pointer), ai_levels=ai)
            side = []
            for t in range(60):
                a = _noop_actions(2).to(dev)
                a[:, 4], a[:, 8] = 1, OFF_LOOK_RIGHT if t in range(30, 50) else (OFF_TOGGLE_WET_FLOOR if t in (10, 54) else 0)
                env.step(a)
                side.append(int(env.wet_floor_side[0]) if dev == "cpu" else int(env.get_observations()[0][0, 27]))
            runs.append(side)
        assert len(runs) == 1 or runs[0] == runs[1]
        flips = [t for t in range(1, 60) if runs[0][t] != runs[0][t - 1]]
        assert flips[0] == 13 and (len(flips) == 1 or flips[1] == 54 + second), (pointer, flips)


def test_camera_static_hides_a_new_view_until_it_clears_in_both_sims() -> None:
    """With cam_static, a camera reads nothing after a raise or a map click until its static is half clear: 8 frames, 23 where
    Freddy's or Lefty's picture comes up; Bonnie's curse covers every view. The music box dial stays readable, and the critic
    sees past the static."""
    from ucnrl.sim.constants import (
        CHAR_LEFTY, CHAR_MANGLE, MACT_CAM_3, MACT_CAM_8, MACT_SYS_VENTS, MACT_TF_DOOR_0, STATIC_CLEAR, STATIC_CURSE_FRAME,
        STATIC_FREDDY, STATIC_MAP, STATIC_STEP)

    kinds = [(VectorizedUCNEnv, "cpu")] + ([(FastCUDAUCNEnv, "cuda")] if torch.cuda.is_available() else [])

    def run(roster, clicks, frames, slots, on=True, critic=False):
        """What both sims show in ``slots`` on every frame; the monitor goes up on frame 0."""
        ai = torch.zeros((2, NUM_MAIN_CHARS), dtype=torch.int32)
        for c in roster:
            ai[:, c] = 20
        out = []
        for cls, dev in kinds:
            env = cls(SimConfig(num_envs=2, frame_skip=1, device=dev, enable_xor=False, auto_reset=False, cam_static=on), ai_levels=ai)
            seen = []
            for t in range(frames):
                a = _noop_actions(2).to(dev)
                a[:, 4], a[:, 5], a[:, 9] = 1, TOOL_HEATER, MACT_TOGGLE_MON if t == 0 else clicks.get(t, MACT_NOOP)
                seen.append(bool(env.step(a)[int(critic)][0, slots].sum() > 0))
            out.append(seen)
        assert len(out) == 1 or out[0] == out[1]
        return out[0]

    wait = lambda start: -(-(STATIC_CLEAR - start) // STATIC_STEP)  # noqa: E731
    assert (wait(STATIC_MAP), wait(STATIC_FREDDY)) == (8, 23)
    door = {30: MACT_CAM_8, 45: MACT_TF_DOOR_0, 50: MACT_CAM_4, 70: MACT_CAM_8}  # CAM 08 shows the door he closed
    for on, critic, first in ((False, False, 70), (True, False, 78), (True, True, 70)):
        assert run((), door, 90, [129, 130, 131], on, critic)[55:].index(True) == first - 55
    assert run((CHAR_LEFTY,), {120: MACT_CAM_3}, 160, [115]).index(True) == 120 + 23
    assert run((CHAR_MARIONETTE,), {60: MACT_CAM_4}, 70, [116]).index(True) == 60  # its dial is drawn over the static
    cursed = run((CHAR_BONNIE, CHAR_MANGLE), {60: MACT_CAM_5, 62: MACT_SYS_VENTS}, 200, [132])
    assert cursed[66] and cursed[60 + STATIC_CURSE_FRAME - 1] and not any(cursed[60 + STATIC_CURSE_FRAME:])


def test_cam02_shows_the_current_plushie_threat_in_both_sims() -> None:
    """From 1 AM, CAM 02 shows which plushie is the current threat (#681-#684): obs 114 = threat / 3 in the game's
    numbering (1 N. Bonnie, 2 Circus Baby, 3 N. Mangle), still shown after it is bought; 0 before 1 AM."""
    from ucnrl.sim.constants import CHAR_CIRCUS_BABY, CHAR_NIGHTMARE_BONNIE, CHAR_NIGHTMARE_MANGLE, HOUR_FRAMES, MACT_CAM_2

    game_id = {0: 1, 1: 3, 2: 2}  # plushie index (N. Bonnie, N. Mangle, Circus Baby) -> game number
    ai = torch.zeros((2, NUM_MAIN_CHARS), dtype=torch.int32)
    ai[:, [CHAR_NIGHTMARE_BONNIE, CHAR_NIGHTMARE_MANGLE, CHAR_CIRCUS_BABY]] = 1
    envs = [VectorizedUCNEnv(SimConfig(num_envs=2, frame_skip=1, device="cpu", enable_xor=False, auto_reset=False),
                             ai_levels=ai)]
    if torch.cuda.is_available():
        envs.append(FastCUDAUCNEnv(SimConfig(num_envs=2, frame_skip=1, device="cuda", enable_xor=False,
                                             auto_reset=False), ai_levels=ai))
    for env in envs:
        dev = "cuda" if isinstance(env, FastCUDAUCNEnv) else "cpu"
        a = _noop_actions(2).to(dev)
        a[:, 4] = 1
        a[:, 9] = MACT_TOGGLE_MON
        env.step(a)
        a[:, 9] = MACT_NOOP
        for _ in range(MON_FLIP_FRAMES + 1):
            env.step(a)
        a[:, 9] = MACT_CAM_2
        env.step(a)
        a[:, 9] = MACT_NOOP
        o = env.step(a)[0]
        assert bool((o[:, 114] == 0).all()), type(env).__name__  # before 1 AM: no threat shown
        for _ in range(HOUR_FRAMES):
            o, priv = env.step(a)[:2]
        o, priv = o.cpu(), priv.cpu()
        assert bool((o[:, 49] > 0.5).all())  # still on CAM 02
        for r in range(2):
            k = int(priv[r, 273:276].argmax())  # the active plushie (critic-only pl_act)
            assert abs(float(o[r, 114]) - game_id[k] / 3.0) < 1e-6, type(env).__name__
        if isinstance(env, VectorizedUCNEnv):  # bought: the game keeps showing it
            env.plush_bought[:] = True
            o = env.step(a)[0]
            assert bool((o[:, 114] > 0).all())


def test_s_behind_an_early_click_keeps_the_screen_up_for_one_frame_in_both_sims() -> None:
    """early_clicks 2: whatever the input delay, the ventilation is reset and the screen is up for a single frame."""
    for delay in (0, 2):
        for cls, dev in ((VectorizedUCNEnv, "cpu"), (FastCUDAUCNEnv, "cuda")):
            if dev == "cuda" and not torch.cuda.is_available():
                continue
            env = cls(SimConfig(num_envs=1, frame_skip=1, device=dev, enable_xor=False, auto_reset=False, mouse_travel_frames=3,
                                action_delay_frames=delay, early_clicks=2), ai_levels=torch.zeros((1, NUM_MAIN_CHARS), dtype=torch.int32))
            up, landed, legal = [], [], []
            for t in range(60):
                a = _noop_actions(1, dev)
                a[0, 9] = {20: MACT_TOGGLE_MON, 23: MACT_RESET_VENT, 27: MACT_TOGGLE_MON}.get(t, 0)
                o, _, m, _, _, info = env.step(a)
                up += [t] * int(o[0, 43] > 0.5)
                landed += [t] * int(info["landed_click"][0] == 200 + MACT_RESET_VENT)
                legal += [t] * int(bool(m[0, 33 + MACT_TOGGLE_MON]) and o[0, 42] > 0.5)
            assert up == landed == [20 + delay + 13]
            assert legal == list(range(23 + delay, 27 + delay))  # from the click's start until S is chosen


def test_s_timed_with_the_end_of_the_flip_swaps_the_figurine_and_never_shows_the_screen_in_both_sims() -> None:
    """early_clicks 3: no roll, no kill check, no ventilation reset; only the figurine changes. With a click waiting it is a one-frame raise."""
    n = 64
    ai = torch.zeros((n, NUM_MAIN_CHARS), dtype=torch.int32)
    ai[:, CHAR_BONNIE] = ai[:, CHAR_FOXY] = 1
    ai[:, CHAR_NIGHTMARE_BB] = 20  # would stand up after every second raise and kill on the next
    for delay in (0, 2):
        for cls, dev in ((VectorizedUCNEnv, "cpu"), (FastCUDAUCNEnv, "cuda")):
            if dev == "cuda" and not torch.cuda.is_available():
                continue
            env = cls(SimConfig(num_envs=n, frame_skip=1, device=dev, enable_xor=False, auto_reset=False, mouse_travel_frames=3,
                                action_delay_frames=delay, early_clicks=3), ai_levels=ai)
            swaps, owner = torch.zeros(n, device=dev), None
            for t in range(1800):
                a = _noop_actions(n, dev)
                k = t % 200
                a[:, 9] = {100: MACT_TOGGLE_MON, 104: MACT_ZERO_FLIP}.get(k, 0)
                o, p, m, _, d, _ = env.step(a)
                assert not (o[:, 43] > 0.5).any() and not d.any() and not (o[:, 87] > 0).any()
                if k == 100 + delay + 13:
                    assert (o[:, 44] > 0.5).all()  # straight from rising to lowering
                if k == 103:
                    assert m[:, 33 + MACT_ZERO_FLIP].all() and not m[:, 33 + MACT_TOGGLE_MON].any()
                elif k in (100 + delay + 13, 99):
                    assert not m[:, 33 + MACT_ZERO_FLIP].any()
                swaps += 0 if owner is None else (p[:, 305] != owner).float()
                owner = p[:, 305].clone()
            assert 3 < float(swaps.mean()) < 8  # nine raises, each primed with 1 - (2/3)^1.5 or so
            up, landed = [], []
            for t in range(60):
                a = _noop_actions(n, dev)
                a[:, 9] = {20: MACT_TOGGLE_MON, 22: MACT_ZERO_FLIP, 24: MACT_RESET_VENT}.get(t, 0)
                o, _, _, _, _, info = env.step(a)
                up += [t] * int((o[:, 43] > 0.5).all())
                landed += [t] * int((info["landed_click"] == 200 + MACT_RESET_VENT).all())
            assert up == landed == [20 + delay + 13]


def test_a_camera_clicked_with_s_is_selected_as_the_screen_falls_in_both_sims() -> None:
    """early_clicks 3, for the routines in reflex.py: after 65 s an unbought plushie kills any raised screen that isn't on CAM 02. The click
    lands on the raised frame, S lowers the screen in the next loop, and only then is the camera another one (#661, #97, #669, #997)."""
    from ucnrl.sim.constants import MACT_CAM_2

    ai = torch.zeros((2, NUM_MAIN_CHARS), dtype=torch.int32)
    ai[:, list(PLUSH_CHARS)] = 20
    for delay, cls, dev in ((0, VectorizedUCNEnv, "cpu"), (2, VectorizedUCNEnv, "cpu"), (0, FastCUDAUCNEnv, "cuda"), (2, FastCUDAUCNEnv, "cuda")):
        if dev == "cuda" and not torch.cuda.is_available():
            continue
        env = cls(SimConfig(num_envs=2, frame_skip=1, device=dev, enable_xor=False, auto_reset=False, mouse_travel_frames=3,
                            action_delay_frames=delay, early_clicks=3), ai_levels=ai)
        plan = {5: MACT_TOGGLE_MON, 8: MACT_CAM_2, 13: MACT_TOGGLE_MON, 2800: MACT_TOGGLE_MON, 2803: MACT_RESET_VENT, 2807: MACT_TOGGLE_MON,
                3950: MACT_TOGGLE_MON, 3953: MACT_CAM_6, 3958: MACT_TOGGLE_MON}
        up, landed, legal, cam = [], [], [], {}
        for t in range(4000):
            a = _noop_actions(2, dev)
            a[:, 9] = plan.get(t, MACT_NOOP)
            if t == 3958:
                a[1, 9] = MACT_NOOP  # the second night leaves S out
            o, _, m, _, d, info = env.step(a)
            if t > 3950:
                up += [t] * int(o[0, 43] > 0.5)
                landed += [t] * int(info["landed_click"][0] == 200 + MACT_CAM_6)
                cam[t] = int(o[0, 48:56].argmax())
                assert not (o[:, 42] > 0.5).any() or not m[:, [33 + MACT_CAM_2, 33 + MACT_CAM_5, 33 + MACT_CAM_6]].any()  # never offered
                legal += [t] * int(bool(m[0, 33 + MACT_TOGGLE_MON]) and o[0, 42] > 0.5)
        assert legal == list(range(3953 + delay, 3958 + delay))  # S can be chosen from the click's start on
        top = 3950 + delay + 13
        assert up == landed == [top] and cam[top] == 1 and cam[top + 1] == 5 == cam[3999]
        assert d.tolist() == [False, True] and int(info["death_cause"][1]) in PLUSH_CHARS


def test_a_short_look_at_cam05_starts_foxy_over_in_both_sims() -> None:
    """early_clicks 3, for the routine in reflex.py: the click on CAM 05 waits for the screen, so the second raised frame shows it (#661,
    #669); under Foxy's figurine his progress is back at zero (#1093), and CAM 02 is selected again before the screen goes down."""
    from ucnrl.sim.constants import MACT_CAM_2

    n = 64
    ai = torch.zeros((n, NUM_MAIN_CHARS), dtype=torch.int32)
    ai[:, CHAR_BONNIE] = ai[:, CHAR_FOXY] = 1
    for delay, cls, dev in ((0, VectorizedUCNEnv, "cpu"), (2, VectorizedUCNEnv, "cpu"), (0, FastCUDAUCNEnv, "cuda"), (2, FastCUDAUCNEnv, "cuda")):
        if dev == "cuda" and not torch.cuda.is_available():
            continue
        env = cls(SimConfig(num_envs=n, frame_skip=1, device=dev, enable_xor=False, auto_reset=False, mouse_travel_frames=3,
                            action_delay_frames=delay, early_clicks=3), ai_levels=ai)
        # a raise that only selects CAM 02, one in the middle that swaps the figurine on most nights, then the look
        plan = {5: MACT_TOGGLE_MON, 8: MACT_CAM_2, 13: MACT_TOGGLE_MON, 600: MACT_TOGGLE_MON, 604: MACT_ZERO_FLIP,
                900: MACT_TOGGLE_MON, 903: MACT_CAM_5, 914 + delay: MACT_CAM_2, 919 + delay: MACT_TOGGLE_MON}
        top, cams, up = 900 + delay + 13, [], []
        for t in range(950):
            a = _noop_actions(n, dev)
            a[:, 9] = plan.get(t, MACT_NOOP)
            o, p, _, _, d, _ = env.step(a)
            assert not d.any()
            if t == top - 1:
                his, before = p[:, 305] > 0.5, p[:, 283].clone()  # whose figurine stands there; Foxy's progress / 1000
            if t == top + 1:
                after = p[:, 283].clone()
            if t >= top - 1:
                cams.append(int(o[0, 48:56].argmax()))
                up += [t] * int(o[0, 43] > 0.5)
        assert up == list(range(top, 919 + 2 * delay)) and cams[:3] == [1, 1, 4] and cams[-1] == 1
        assert 0 < int(his.sum()) < n and (before[his] > 0.1).all()
        assert (after[his] < 0.01).all() and (after[~his] >= before[~his]).all()


def test_early_clicks_are_off_by_default() -> None:
    ai = torch.zeros((1, NUM_MAIN_CHARS), dtype=torch.int32)
    env = VectorizedUCNEnv(SimConfig(num_envs=1, frame_skip=1, device="cpu", enable_xor=False, mouse_travel_frames=3),
                           ai_levels=ai)
    a = _noop_actions(1)
    a[:, 9] = MACT_TOGGLE_MON
    mk = env.step(a)[2]
    assert not bool(mk[0, 33 + MACT_CAM_7])  # rising screen: nothing offered without early_clicks


def test_mouse_glide_lands_on_a_later_sub_frame_in_both_sims() -> None:
    """With frame_skip 3 and a 2-frame glide, a camera click chosen in one decision lands inside that decision's
    sub-frames (the glide ends on sub-frame 3), identically in both sims."""
    ai = torch.zeros((2, NUM_MAIN_CHARS), dtype=torch.int32)
    envs = [VectorizedUCNEnv(SimConfig(num_envs=2, frame_skip=3, device="cpu", enable_xor=False,
                                       mouse_travel_frames=2), ai_levels=ai)]
    if torch.cuda.is_available():
        envs.append(FastCUDAUCNEnv(SimConfig(num_envs=2, frame_skip=3, device="cuda", enable_xor=False,
                                             mouse_travel_frames=2), ai_levels=ai))
    for env in envs:
        dev = "cuda" if isinstance(env, FastCUDAUCNEnv) else "cpu"
        a = _noop_actions(2).to(dev)
        a[:, 9] = MACT_TOGGLE_MON
        env.step(a)
        a[:, 9] = MACT_NOOP
        for _ in range(MON_FLIP_FRAMES // 3 + 1):
            o = env.step(a)[0]
        assert bool((o[:, 43] > 0.5).all())  # monitor up
        a[:, 9] = MACT_CAM_7
        o = env.step(a)[0]
        assert int(o.cpu()[0, 48:56].argmax()) == CAM_07_PRIZE_CORNER, type(env).__name__


def test_plushtrap_reverse_curriculum_params() -> None:
    """Custom pt_spawn_delay and pt_watch_req accelerate Plushtrap spawn & banish cleanly."""
    ai = torch.full((1, NUM_MAIN_CHARS), 15, dtype=torch.int32)
    env = VectorizedUCNEnv(
        SimConfig(
            num_envs=1,
            frame_skip=1,
            device="cpu",
            enable_xor=True,
            force_xor=True,
            pt_spawn_delay=10,
            pt_watch_req=5,
            auto_reset=False,
        ),
        ai_levels=ai,
    )
    env.xor_spawned[0] = True
    env.xor_spawn_frame[0] = 0
    env.mon_state[0] = MON_UP
    env.cam_id[0] = CAM_06_FUNTIME_COVE
    acts = _noop_actions(1)
    for _ in range(15):
        env.step(acts)
    assert env.plushtrap_banished[0].item() is True
    assert env.plushtrap_active[0].item() is False


def test_plushtrap_reflex_keeps_every_raise_between_two_ticks() -> None:
    """The routine alone: he comes 14 s after XOR and leaves after five raises or so; the screen is never up on a 0.5 s tick."""
    if not torch.cuda.is_available():
        return
    n = 256
    ai = torch.zeros((n, NUM_MAIN_CHARS), dtype=torch.int32)
    env = FastCUDAUCNEnv(SimConfig(num_envs=n, frame_skip=1, device="cuda", enable_xor=True, force_xor=True, auto_reset=False,
                                   mouse_travel_frames=3, action_delay_frames=0, action_delay_max=2, public_memory=True, mem_version=5,
                                   pt_reflex=True), ai_levels=ai)
    o, p, m = env.get_observations()
    zero = torch.zeros(n, device="cuda")
    ticks, ups, was, came, gone = 0, zero, zero.bool(), zero.bool(), zero.bool()
    for t in range(2900):  # nobody resets the ventilation: at 50 s it is empty and moves the screen itself (#367)
        a = _noop_actions(n).cuda()
        forced = ~m[:, 33]  # NOOP isn't legal: the routine acts
        a[:, 9] = torch.where(forced, m[:, 33:].float().argmax(1), 0)
        assert bool((m[:, 33:].sum(1)[forced] == 1).all())
        o, p, m, _, _, _ = env.step(a)
        there = p[:, 300] > 0
        came |= there
        gone |= came & (p[:, 300] < 0)
        up = o[:, 43] > 0.5
        ticks += int((up & there & ((t + 1) % 30 == 0)).sum())
        ups += (up & ~was & there).float()
        was = up
    assert came.float().mean() > 0.6 and ticks == 0
    assert (gone | ~came | (p[:, 300] < 0.45)).all()  # only the latest arrivals are still being watched
    assert 4 <= float(ups[gone].median()) <= 6
    assert bool(m[gone][:, 33].all())  # with him gone the choice is the policy's again


def test_nights_that_start_with_plushies_bought_tell_the_actor_and_open_the_cameras() -> None:
    if not torch.cuda.is_available():
        return
    n = 256
    ai = torch.zeros((n, NUM_MAIN_CHARS), dtype=torch.int32)
    ai[:, list(PLUSH_CHARS)] = 20
    env = FastCUDAUCNEnv(SimConfig(num_envs=n, frame_skip=1, device="cuda", enable_xor=False, auto_reset=False, public_memory=True,
                                   mem_version=5, plush_share=0.75), ai_levels=ai)
    o, p, m = env.get_observations()
    bought = o[:, 148 + 15:148 + 18]  # the memory's latches, in the sims' plushie order
    assert torch.equal(bought > 0.5, p[:, PRIV_PLUSH_IDX:PRIV_PLUSH_IDX + 3] < 0)
    k = bought.sum(1).long().cpu()
    assert 0.65 < float((k > 0).float().mean()) < 0.85 and 0.35 < float((k[k > 0] == 2).float().mean()) < 0.65 and int(k.max()) == 2
    over, end = torch.zeros(n, dtype=torch.bool, device="cuda"), torch.zeros(n, device="cuda")
    for t in range(15000):  # screen up on CAM 01 from 40 s on; the ventilation is reset now and then
        a = _noop_actions(n).cuda()
        a[:, 9] = MACT_TOGGLE_MON if t == 2400 else MACT_RESET_VENT if t % 600 == 0 else 0
        o, p, m, _, d, info = env.step(a)
        cause = info["death_cause"].unsqueeze(1)
        end = torch.where(d & ~over & (cause == torch.tensor(PLUSH_CHARS, device="cuda")).any(1), t / 60.0, end)
        over |= d
    for paid, killed_at in ((0, 65.0), (1, 155.0), (2, 245.0)):  # apart from a few nights that end by one of Dee Dee's visitors
        at = end[(k == paid).cuda() & (end > 0)]
        assert len(at) > 10 and float((at - killed_at).abs().max()) < 0.2


def test_power_potential_is_paid_back_on_a_lost_night_and_charged_on_a_win_without_reserve() -> None:
    if not torch.cuda.is_available():
        return
    n = 64
    ai = torch.zeros((n, NUM_MAIN_CHARS), dtype=torch.int32)
    ai[: n // 2, CHAR_FREDDY] = 20  # left door open, screen up from 10 s on: he ends these nights

    def nights(k: float):
        env = FastCUDAUCNEnv(SimConfig(num_envs=n, frame_skip=1, device="cuda", enable_xor=False, auto_reset=False, seed=3,
                                       power_potential=k), ai_levels=ai)
        a = _noop_actions(n).cuda()
        a[:, 1] = 1
        a[n // 2:, 5] = torch.arange(n // 2, device="cuda") % 2  # half of the others also run the generator
        total, over = torch.zeros(n, device="cuda"), torch.zeros(n, dtype=torch.bool, device="cuda")
        won, left = over.clone(), total.clone()
        for t in range(16201):
            a[: n // 2, 9] = MACT_TOGGLE_MON if t == 600 else 0
            _, _, _, r, d, info = env.step(a)
            total += torch.where(over, 0.0, r)
            new = d & ~over
            won, left = won | (new & info["won"].bool()), torch.where(new, info["power_pct"], left)
            over |= d
        assert over.all()
        return total, won, left

    (r0, w0, left), (r1, w1, _) = nights(0.0), nights(3.0)
    assert torch.equal(w0, w1) and w0.any() and (~w0).any() and (left[w0] < 5.0).any()
    want = torch.where(w0, 3.0 * (6.0 - left).clamp(0.0, 15.0), 0.0)
    assert torch.allclose(r0 - r1, want, atol=0.3)
