"""Tests for the Steam UCN memory mod: Clickteam value decoding and memory -> sim observation mapping."""

from __future__ import annotations

import struct

import numpy as np
import torch

from ucnrl.bridge.ucn_memory import ActiveObj, UCNSnapshot, decode_counter, decode_cvalues, decode_utf16
from ucnrl.bridge.ucn_state import (
    MEMORY_OBS_INDICES,
    OBS_DIM,
    M_MASK_ON,
    M_MON,
    ControllerStateSync,
    MemoryGameState,
    NightClock,
    build_mask,
    build_obs,
    decode_state,
)
from ucnrl.sim.constants import (
    TOTAL_ACTION_LOGITS,
    MACT_CAM_4,
    MACT_TOGGLE_MON,
    MACT_WIND_MUSIC_BOX,
    MON_UP,
    NUM_ACTION_HEADS,
    SYS_CAMS,
    SYS_VENTS,
    TOOL_GMB,
    TOOL_HEATER,
    TOOL_NONE,
)
from ucnrl.sim.env import SimConfig, VectorizedUCNEnv


def _cvalue(v, double: bool = False) -> bytes:
    return struct.pack("<IId", 2, 0, v) if double else struct.pack("<IIi4x", 0, 0xDEAD, v)


def test_counter_values_are_bit_inverted_ints() -> None:
    assert decode_counter(struct.pack("<IIi4x", 0, 0, ~2500)) == 2500
    assert decode_counter(struct.pack("<IIi4x", 0, 0, -1)) == 0
    assert decode_counter(struct.pack("<II", 2, 0) + struct.pack("<d", 1.5)) == 1.5


def test_alterable_values_are_plain() -> None:
    raw = _cvalue(213) + _cvalue(-4) + _cvalue(0.25, double=True)
    assert decode_cvalues(raw) == (213, -4, 0.25)
    assert decode_utf16("pass out".encode("utf-16-le") + b"\0\0junk") == "pass out"


def _night_snapshot(**over) -> UCNSnapshot:
    counters = {
        "minutes": 1, "tens": 4, "seconds": 7, "tenths": 3, "time": 2, "real power left": 4769,
        "useage": 3, "noise": 2, "F coin": 12, "left door status": 1, "right door status": 0,
        "upper door staus": 1, "side door status": 0, "fan on/off": 0, "special selected": 3,
        "screen up?": 1, "viewing system": 2, "viewing cam": 4, "music box timer": 55, "Freddle count": 2,
        "power down": 0,
    }
    counters.update(over)
    snap = UCNSnapshot(t_wall=0.0, frame_key=1, scroll_x=300, counters=counters)
    snap.actives = {
        "pass out": [ActiveObj("pass out", 0, 0, 4, (140,) + (0,) * 25)],
        "mask": [ActiveObj("mask", 0, 0, 4, (2,) + (0,) * 25)],
        "upper vent lock": [ActiveObj("upper vent lock", 0, 0, 4, (1,) + (0,) * 25)],
        "left vent lock": [ActiveObj("left vent lock", 0, 0, 4, (0,) * 26)],
    }
    return snap


def test_decode_state_reads_verified_ucn_variables() -> None:
    st = decode_state(_night_snapshot(), NightClock(), now=0.0)
    assert st.in_night and abs(st.clock_sec - 107.3) < 1e-6 and st.frame == round(107.3 * 60)
    assert st.hour == 2 and abs(st.power - 47.69) < 1e-6 and not st.power_out
    assert (st.usage, st.noise, st.faz_coins) == (3, 2, 12)
    assert st.left_door and st.front_vent and not st.right_door and not st.side_vent and not st.fan
    assert st.tool == TOOL_HEATER and st.mon_up and st.sys_view == SYS_VENTS and st.cam_id == 3
    assert st.vent == 140 and st.mask_full and st.vent_snare == 1
    assert st.office_scroll_x == 200
    assert decode_state(_night_snapshot(**{"special selected": 6})).tool == TOOL_NONE
    assert not decode_state(UCNSnapshot(t_wall=0.0, frame_key=1, scroll_x=0, counters={"minutes": 0})).in_night


def test_night_clock_interpolates_within_tenth() -> None:
    clk = NightClock()
    assert clk.frame(10.0, now=5.0) == 600
    assert clk.frame(10.0, now=5.05) == 603
    assert clk.frame(10.0, now=9.0) == 606  # clamped inside the 0.1 s window
    assert clk.frame(10.1, now=9.01) == 606


def _state_from_env(env: VectorizedUCNEnv) -> MemoryGameState:
    i = 0
    mask_raw = 0
    if bool(env.mask_target[i]):
        mask_raw = 2 if int(env.mask_anim[i]) >= env.MASK_ANIM_FRAMES else 1
    return MemoryGameState(
        in_night=True, clock_sec=int(env.frame[i]) / 60.0, frame=int(env.frame[i]),
        power=float(env.power[i]) / 100.0, power_out=bool(env.power_out[i]), noise=int(env.noise[i]),
        usage=int(env.usage[i]), faz_coins=int(env.faz_coins[i]), vent=float(env.vent[i]),
        left_door=bool(env.left_door[i]), right_door=bool(env.right_door[i]), front_vent=bool(env.front_vent[i]),
        side_vent=bool(env.side_vent[i]), fan=bool(env.fan[i]), tool=int(env.tool[i]), mask_raw=mask_raw,
        mon_up=int(env.mon_state[i]) == MON_UP, sys_view=int(env.sys_view[i]), cam_id=int(env.cam_id[i]),
        vent_snare=int(env.vent_snare[i]) if env.vent_snare[i] >= 0 else None, music_box=float(env.music_box[i]), freddles=int(env.freddles[i]),
        scroll_game=int(env.scroll[i]), wet_side=int(env.wet_floor_side[i]), ad_up=bool(env.elchip_timer[i] > 0),
        covered=bool((env.pfreddy_js_t[i] > 0) | (env.pbb_js_t[i] > 0) | (env.helpy_horn_t[i] > 0) | (env.ftc_blind_t[i] > 0)),
    )


def _assert_matches_sim(env: VectorizedUCNEnv) -> None:
    sim_obs, _, sim_mask = env.get_observations()
    mem_obs = build_obs(_state_from_env(env))
    idx = list(MEMORY_OBS_INDICES)
    np.testing.assert_allclose(mem_obs[0, idx], sim_obs[0, idx].numpy(), atol=1e-5)
    mem_mask = build_mask(_state_from_env(env), base_mask=sim_mask.numpy())
    assert (mem_mask == sim_mask.numpy()).all()


def test_memory_obs_matches_simulator_layout() -> None:
    env = VectorizedUCNEnv(SimConfig(num_envs=1, frame_skip=1, device="cpu", enable_xor=False, auto_reset=False))
    acts = torch.zeros((1, NUM_ACTION_HEADS), dtype=torch.int64)
    acts[0, 0], acts[0, 2], acts[0, 4], acts[0, 5] = 1, 1, 0, TOOL_GMB
    for _ in range(400):
        env.step(acts)
    _assert_matches_sim(env)

    acts[0, 9] = MACT_TOGGLE_MON
    env.step(acts)
    acts[0, 9] = 0
    for _ in range(20):  # monitor flip-up takes 13 frames (decompiled "Active 15" animation)
        env.step(acts)
    acts[0, 9] = MACT_CAM_4
    env.step(acts)
    acts[0, 9] = 0
    for _ in range(30):
        env.step(acts)
    assert int(env.mon_state[0]) == MON_UP and int(env.cam_id[0]) == 3 and int(env.sys_view[0]) == SYS_CAMS
    _assert_matches_sim(env)


def test_a_scare_blanks_the_picture_and_frees_the_office_clicks_as_in_the_sim() -> None:
    """Two live 50/20 nights were lost at 63 s to Ennard behind Phantom Freddy's scare: the policy shuts the front vent when it
    sees the scare, and it knew the scare by the clicks the sims leave legal then (session 20)."""
    from ucnrl.bridge.ucn_state import M_OFF
    from ucnrl.sim.constants import CHAR_NIGHTMARE_FREDDY, CHAR_PHANTOM_FREDDY, NUM_MAIN_CHARS, NUM_OFFICE_ACTIONS

    ai = torch.zeros((1, NUM_MAIN_CHARS), dtype=torch.int32)
    ai[0, CHAR_PHANTOM_FREDDY] = ai[0, CHAR_NIGHTMARE_FREDDY] = 20
    for masked in (False, True):
        env = VectorizedUCNEnv(SimConfig(num_envs=1, frame_skip=1, device="cpu", enable_xor=False, auto_reset=False, mask_blind=1), ai_levels=ai)
        acts = torch.zeros((1, NUM_ACTION_HEADS), dtype=torch.int64)
        acts[0, 6] = int(masked)
        for _ in range(60):
            env.step(acts)
        env.freddles[0], env.faz_coins[0], env.pfreddy_val[0] = 5, 7, 1.0
        seen = 0
        for _ in range(140):
            sim_obs, _, sim_mask = env.step(acts)[:3]
            st = _state_from_env(env)
            got, want = build_mask(st, base_mask=np.zeros((1, TOTAL_ACTION_LOGITS), bool), mask_blind=True)[0], sim_mask.numpy()[0]
            if st.covered:
                seen += 1
                assert (got[M_OFF:M_OFF + NUM_OFFICE_ACTIONS] == want[M_OFF:M_OFF + NUM_OFFICE_ACTIONS])[1:].all()
            assert abs(build_obs(st, mask_blind=True)[0, 84] - float(sim_obs[0, 84])) < 1e-6
        assert 60 <= seen <= 66


def test_view_gating_drops_vision_cues_from_other_views() -> None:
    st = decode_state(_night_snapshot(**{"viewing system": 1, "viewing cam": 4}))
    base = np.ones((1, OBS_DIM), dtype=np.float32)
    obs = build_obs(st, base)[0]
    assert obs[111] == 0.0 and obs[117] == 0.0 and obs[132] == 0.0  # CAM 01 / CAM 05 / vents not on screen
    assert abs(obs[116] - 0.55) < 1e-6 and obs[121] == 1.0  # CAM 04 music box from memory, coins kept
    assert obs[66] == 0.0 and obs[61] == 1.0  # office-only visual blanked under monitor, audio cue kept
    mask = build_mask(st)[0]
    assert mask[M_MON + MACT_WIND_MUSIC_BOX] and not mask[M_MASK_ON]


class _FakeMem:
    """Flat little-endian address space standing in for the game process."""

    def __init__(self, size: int = 0x10000) -> None:
        self.buf = bytearray(size)

    def put(self, addr: int, fmt: str, *vals) -> None:
        struct.pack_into(fmt, self.buf, addr, *vals)

    def read(self, addr: int, size: int):
        return bytes(self.buf[addr:addr + size]) if 0 < addr and addr + size <= len(self.buf) else None

    def u32(self, addr: int):
        d = self.read(addr, 4)
        return struct.unpack("<I", d)[0] if d else None

    def i32(self, addr: int):
        d = self.read(addr, 4)
        return struct.unpack("<i", d)[0] if d else None

    def alive(self) -> bool:
        return True


def _fake_night_process(names_ready: bool) -> _FakeMem:
    app, frame, rh, oil, lst = 0x1000, 0x2000, 0x3000, 0x5000, 0x6000
    m = _FakeMem()
    m.put(app + 0x1D8, "<I", frame)
    m.put(frame + 0x7C, "<I", rh)
    m.put(rh + 0x18, "<I", app)
    m.put(rh + 0x40, "<I", 2)
    m.put(rh + 0x54, "<h", 2)
    m.put(rh + 0x58, "<I", oil)
    m.put(rh + 0x1278, "<I", lst)
    for i, (oi, name, value, obj) in enumerate(((1, "viewing cam", 3, 0x7000), (2, "real power left", 9500, 0x7400))):
        m.put(oil + i * 0x92, "<h", oi)
        if names_ready:
            enc = name.encode("utf-16-le")
            m.buf[oil + i * 0x92 + 0x5A: oil + i * 0x92 + 0x5A + len(enc)] = enc
        m.put(lst + i * 8, "<I", obj)
        m.put(obj + 12, "<I", obj)
        m.put(obj + 18, "<h", oi)
        m.put(obj + 24, "<h", 7)
        m.put(obj + 0x202, "<IIi", 0, 0, ~value)
    return m


def test_name_table_read_mid_frame_load_does_not_stick() -> None:
    from ucnrl.bridge.ucn_memory import UCNMemoryReader

    reader = UCNMemoryReader(active_names=())
    reader.mem, reader.app, reader._app_ptr = _fake_night_process(names_ready=False), 0x1000, None
    reader.names_retry_s = 0.0
    first = reader.snapshot()
    assert first is not None and not first.in_night  # names not written yet by the game
    reader.mem.buf[:] = _fake_night_process(names_ready=True).buf  # same run-header, table now filled
    snap = reader.snapshot()
    assert snap is not None and snap.in_night
    assert snap.counters == {"viewing cam": 3, "real power left": 9500}


def test_nightmare_bb_comes_from_memory_and_overrides_the_detector() -> None:
    def snap(standing: int, mon: int = 0) -> UCNSnapshot:
        s = _night_snapshot(**{"screen up?": mon})
        s.scroll_x = 400
        s.actives["Active 28"] = [ActiveObj("Active 28", 1500, 800, 4, (0, 0, standing, standing, 0, 1, 0))]
        return s

    seen_by_vision = np.zeros((1, OBS_DIM), dtype=np.float32)
    seen_by_vision[0, 87] = 1.0  # the detector's false alarm lit him while he was slumped, which kills (#411)
    slumped = decode_state(snap(0))
    assert slumped.nbb_standing is False and build_obs(slumped, seen_by_vision)[0, 87] == 0.0
    standing = decode_state(snap(1))
    assert standing.nbb_standing is True and build_obs(standing)[0, 87] == 1.0
    assert build_obs(decode_state(snap(1, mon=1)))[0, 87] == 0.0  # not visible behind the monitor
    s = snap(0)
    del s.actives["Active 28"]
    unread = decode_state(s)
    assert unread.nbb_standing is None and build_obs(unread, seen_by_vision)[0, 87] == 1.0  # then vision still counts


def test_parking_spots_do_not_turn_the_view_or_leave_their_zone() -> None:
    from ucnrl.bridge.coords import GAME_TO_BASE, parking_spot

    zones = {"rest": (833, 1083, 0, 960), "left": (0, 234, 0, 960), "right": (1695, 1920, 0, 960), "mask": (833, 971, 986, 1090)}
    for spot, (x0, x1, y0, y1) in zones.items():
        for pan in range(0, 581, 20):
            for face in range(5):
                u, v = parking_spot(spot, pan, face)
                assert x0 < u / GAME_TO_BASE < x1 and y0 < v / GAME_TO_BASE < y1, (spot, pan, face)
    assert parking_spot("rest", 300, 1) != parking_spot("rest", 300, 4)  # it moves out of his way once he shows


def test_the_desk_is_remembered_behind_the_mask() -> None:
    from types import SimpleNamespace

    from ucnrl.bridge.ucn_state import DeskMemory

    desk = DeskMemory()

    def look(fig, mask=0, down=True, ad=0.0):
        o = np.zeros((1, 148), np.float32)
        o[0, 59], o[0, 60], o[0, 96] = fig, fig / 2, ad
        desk(o, SimpleNamespace(mask_raw=mask, mon_ready_down=down))
        return float(o[0, 59]), float(o[0, 60])

    assert look(1.0) == (1.0, 0.5)
    assert look(0.0, mask=1) == (1.0, 0.5)
    assert look(0.0, down=False) == (0.0, 0.0) and look(0.0, ad=1.0) == (0.0, 0.0)  # neither says anything about the desk
    assert look(0.0, mask=2) == (1.0, 0.5)
    assert look(0.0) == (0.0, 0.0) and look(1.0, mask=2) == (0.0, 0.0)


def test_mask_and_static_hide_live_cues_as_in_the_sim_and_block_the_monitor() -> None:
    from ucnrl.sim.constants import MASK_HIDDEN_OBS

    s = _night_snapshot(**{"screen up?": 0, "Freddle count": 5})
    s.scroll_x = 300
    s.actives["mask"] = [ActiveObj("mask", 0, 0, 4, (2,))]
    seen = np.ones((1, OBS_DIM), dtype=np.float32)
    st = decode_state(s)
    plain, blind = build_obs(st, seen)[0], build_obs(st, seen, mask_blind=True)[0]
    assert plain[59] == 1.0 and (blind[list(MASK_HIDDEN_OBS)] == 0).all()
    assert blind[66] == 1.0 and blind[84] < plain[84]  # Golden Freddy shows through at this pan, most Freddles don't
    assert not build_mask(st)[0, M_MON + MACT_TOGGLE_MON]  # the game ignores S while the mask is on (#93)
    s.actives["mask"] = [ActiveObj("mask", 0, 0, 4, (0,))]
    assert build_mask(decode_state(s))[0, M_MON + MACT_TOGGLE_MON]

    c = _night_snapshot(**{"screen up?": 1, "viewing system": 1, "viewing cam": 4})
    c.actives["static"] = [ActiveObj("static", 0, 0, 4, (60,))]
    st = decode_state(c)
    assert build_obs(st, seen)[0, 122] > 0 and build_obs(st, seen, cam_static=True)[0, 122] == 0.0
    assert build_obs(st, seen, cam_static=True)[0, 116] > 0  # the music box dial is drawn over the static, like the coins
    assert build_obs(st, seen, cam_static=True)[0, 121] == 1.0  # coins are drawn over the static
    c.actives["static"] = [ActiveObj("static", 0, 0, 4, (130,))]
    assert build_obs(decode_state(c), seen, cam_static=True)[0, 122] > 0


def test_detailed_snapshot_reads_drawn_state_from_one_sweep_and_flags_torn_reads() -> None:
    from ucnrl.bridge.ucn_memory import UCNMemoryReader

    m = _fake_night_process(names_ready=True)
    rh, oil, lst, obj, vals = 0x3000, 0x5000, 0x6000, 0x8000, 0x9000
    m.put(rh + 0x40, "<I", 3)
    m.put(rh + 0x54, "<h", 3)
    m.put(rh + 0xC0, "<I", 77)
    m.put(oil + 2 * 0x92, "<h", 3)
    enc = "figurine".encode("utf-16-le")
    m.buf[oil + 2 * 0x92 + 0x5A: oil + 2 * 0x92 + 0x5A + len(enc)] = enc
    m.put(lst + 16, "<I", obj)
    m.put(obj + 12, "<I", obj)
    m.put(obj + 18, "<h", 3)
    m.put(obj + 24, "<h", 2)
    m.put(obj + 76, "<i", 640)
    m.put(obj + 84, "<i", 360)
    m.put(obj + 0x58, "<4i", 30, 80, 60, 90)
    m.put(obj + 0xDC, "<i", 512)
    m.put(obj + 128, "<i", 0x242)
    m.put(obj + 0x242, "<II", vals, 1)
    m.put(vals, "<IIi", 0, 0, 9)
    m.put(obj + 0x23E, "<H", 0x20)

    reader = UCNMemoryReader(detail=True)
    reader.mem, reader.app, reader._app_ptr = m, 0x1000, None
    reader.snapshot()  # learns the pages
    first = reader.snapshot()
    fig = first.active("figurine")
    assert (fig.x, fig.y, fig.hot_x, fig.hot_y, fig.w, fig.h, fig.image, fig.visible) == (640, 360, 30, 80, 60, 90, 512, True)
    assert fig.val(0) == 9 and first.loop == 77 and not first.torn and reader._pages.misses == 0
    assert reader.snapshot().active("figurine") is fig  # unchanged objects are not decoded again
    m.put(obj + 0x23E, "<H", 0x01)
    m.put(vals, "<IIi", 0, 0, 10)
    again = reader.snapshot().active("figurine")
    assert not again.visible and again.val(0) == 10

    sweep = reader._pages.sweep

    def step_during_sweep() -> None:
        sweep()
        m.put(rh + 0xC0, "<I", 78)

    reader._pages.sweep = step_during_sweep
    assert reader.snapshot().torn


def test_monitor_toggle_guard_shows_flip_until_game_catches_up() -> None:
    from ucnrl.bridge.ucn_state import M_MASK_ON, M_MON, MonitorToggleGuard
    from ucnrl.sim.constants import MACT_RESET_VENT, MON_FLIP_DOWN, MON_FLIP_UP

    guard = MonitorToggleGuard()
    down = decode_state(_night_snapshot(**{"screen up?": 0}))
    guard.sent(down, now=1.0)  # controller just pressed S
    st = guard.apply(decode_state(_night_snapshot(**{"screen up?": 0})), now=1.03)
    obs, mask = build_obs(st)[0], build_mask(st)[0]
    assert st.mon_flip == MON_FLIP_UP and obs[41 + MON_FLIP_UP] == 1.0 and obs[41] == 0.0
    assert not mask[M_MON + MACT_TOGGLE_MON] and not mask[M_MON + MACT_RESET_VENT]  # no second S, no clicks yet

    moving = _night_snapshot(**{"screen up?": 0})
    for a, flip in ((1, MON_FLIP_UP), (3, MON_FLIP_DOWN)):  # from here on the game's own animation state says it
        moving.actives["Active 15"] = [ActiveObj("Active 15", 0, 0, 4, (a,))]
        st = guard.apply(decode_state(moving), now=1.2)
        assert st.mon_flip == flip and not st.mon_ready_down and not build_mask(st)[0, M_MASK_ON]

    st = guard.apply(decode_state(_night_snapshot(**{"screen up?": 1})), now=1.3)  # game shows the monitor
    mask = build_mask(st, base_mask=np.zeros((1, TOTAL_ACTION_LOGITS), dtype=bool))[0]
    assert st.mon_flip is None and mask[M_MON + MACT_RESET_VENT]  # memory overrides a lagging vision mask

    guard.sent(st, now=2.0)
    assert guard.apply(decode_state(_night_snapshot(**{"screen up?": 1})), now=2.9).mon_flip is None  # timeout


def test_async_runner_keeps_clicks_queued_and_dedupes_the_one_in_flight() -> None:
    import threading
    import time

    from ucnrl.bridge.controller import AsyncInputRunner
    from ucnrl.sim.constants import MACT_CAM_4, MACT_RESET_VENT

    class SlowCtrl:
        def __init__(self) -> None:
            self.done, self.gate = [], threading.Event()

        def apply_action(self, act, keys=True, **kw):
            assert keys is False
            if act[9] == MACT_CAM_4:
                self.gate.wait(2.0)  # a glide that is still travelling
            self.done.append((act[8], act[9]))
            return "ok"

    ctrl = SlowCtrl()
    runner = AsyncInputRunner(ctrl)
    idle = [0] * 10
    runner.submit(idle[:9] + [MACT_CAM_4], {})
    t_end = time.time() + 2.0
    while not runner.busy and time.time() < t_end:
        time.sleep(0.001)
    assert runner.busy and runner.running_action[9] == MACT_CAM_4
    runner.submit(idle[:9] + [MACT_CAM_4], {})      # same click again: in flight, not repeated
    runner.submit(idle[:9] + [MACT_TOGGLE_MON], {})  # chosen mid-glide: queued, not lost
    runner.submit(idle, {})
    ctrl.gate.set()
    t_end = time.time() + 2.0
    while (runner.busy or len(ctrl.done) < 3) and time.time() < t_end:
        time.sleep(0.005)
    runner.stop()
    mon_actions = [a9 for _, a9 in ctrl.done if a9]
    assert mon_actions == [MACT_CAM_4, MACT_TOGGLE_MON]

    st = decode_state(_night_snapshot(**{"screen up?": 1, "viewing system": 1}))
    mask = build_mask(st, mouse_busy=True, busy_act=idle[:9] + [MACT_CAM_4])[0]
    assert mask[M_MON + MACT_CAM_4] and not mask[M_MON + MACT_RESET_VENT] and mask[M_MON + MACT_TOGGLE_MON]


def test_key_tapper_never_merges_two_presses_of_one_key(monkeypatch) -> None:
    import time

    import ucnrl.bridge.controller as C

    events = []
    monkeypatch.setattr(C, "_send_key_scan", lambda sc, down: events.append((sc, down)))
    tapper = C._KeyTapper(release_gap_s=0.0)
    a, d = C.SCANCODES["A"], C.SCANCODES["D"]
    for key in (a, d, a):
        tapper.tap(key, 0.01)
    t_end = time.time() + 2.0
    while len(events) < 6 and time.time() < t_end:
        time.sleep(0.005)
    assert events[:2] == [(a, True), (d, True)]  # D doesn't wait for A
    assert [down for sc, down in events if sc == a] == [True, False, True, False]


def test_el_chip_skip_button_detector_and_blinding() -> None:
    import cv2
    import pytest

    from ucnrl.bridge.coords import SKIP_BTN_TPL_PATH
    from ucnrl.bridge.play_mod import SKIP_BTN_THRESHOLD, blind_vision_under_ad, skip_button_score
    from ucnrl.sim.constants import OFF_DISMISS_EL_CHIP, OFF_TYPE_LOL

    frames = SKIP_BTN_TPL_PATH.parent
    ad, office = cv2.imread(str(frames / "el_chip.png")), cv2.imread(str(frames / "verified_office_screen.png"))
    tpl = cv2.imread(str(SKIP_BTN_TPL_PATH), cv2.IMREAD_GRAYSCALE)
    if ad is None or office is None or tpl is None:
        pytest.skip("calibration frames not on this machine")
    assert skip_button_score(ad, tpl) > 0.95 and skip_button_score(office, tpl) < SKIP_BTN_THRESHOLD

    out = {"obs": np.ones((1, OBS_DIM), np.float32), "mask": np.ones((1, TOTAL_ACTION_LOGITS), bool), "alerts": ["LOLBIT!", "BONNET!"]}
    blind_vision_under_ad(out)
    assert out["obs"][0, 110] == 0.0 and out["obs"][0, 96] == 1.0 and out["obs"][0, 71] == 1.0  # audio kept
    assert out["mask"][0, 20 + OFF_DISMISS_EL_CHIP] and not out["mask"][0, 20 + OFF_TYPE_LOL]
    assert out["alerts"] == ["ELCHIP"]


def test_controller_sync_fixes_drift_only_after_settling() -> None:
    class Ctrl:
        left_door = right_door = front_vent = side_vent = False
        fan, tool, mask = True, 0, False

    st = decode_state(_night_snapshot(**{"left door status": 0, "fan on/off": 1, "special selected": 6,
                                         "upper door staus": 0, "screen up?": 0}))
    st.mask_raw = 0
    ctrl, sync = Ctrl(), ControllerStateSync(settle_s=0.3)
    ctrl.left_door = True  # controller pressed A at t=10.0; the game has not caught up yet
    sync._changed_at["left_door"] = 10.0
    assert sync.before(ctrl, st, now=10.1) == [] and ctrl.left_door
    assert sync.before(ctrl, st, now=10.5) == ["left_door"] and not ctrl.left_door


def test_shop_buttons_open_on_cam07_with_coins_and_close_once_bought() -> None:
    from ucnrl.bridge.ucn_state import MemoryGameState
    from ucnrl.sim.constants import ACTION_HEAD_DIMS, BUY_PLUSH_ACTIONS, CAM_07_PRIZE_CORNER, SYS_CAMS

    m0 = sum(ACTION_HEAD_DIMS[:9])
    # Nightmare Bonnie AI 20 (price 20), Nightmare Mangle bought, Circus Baby AI 40 (price 30), 25 coins
    st = MemoryGameState(in_night=True, mon_up=True, sys_view=SYS_CAMS, cam_id=CAM_07_PRIZE_CORNER, faz_coins=25,
                         plush_ai=(20, 20, 40), plush_bought=(False, True, False))
    m = build_mask(st)[0]
    assert [bool(m[m0 + a]) for a in BUY_PLUSH_ACTIONS] == [True, False, False]  # bought / too expensive closed
    absent = MemoryGameState(**{**st.__dict__, "plush_ai": (0, 20, 40), "faz_coins": 50})
    assert not build_mask(absent)[0][m0 + BUY_PLUSH_ACTIONS[0]]  # not in the roster: the game hides the item
    for other in (dict(cam_id=0), dict(mon_up=False), dict(power_out=True), dict(faz_coins=10)):
        st2 = MemoryGameState(**{**st.__dict__, **other})
        assert not build_mask(st2)[0][m0 + BUY_PLUSH_ACTIONS[0]]


def test_monitor_key_goes_out_at_once_and_cancels_a_click_in_flight() -> None:
    import time

    from ucnrl.bridge.controller import SmoothSendInputController
    from ucnrl.bridge.coords import DEFAULT_POINTS_1280x720
    from ucnrl.sim.constants import MACT_NOOP, MACT_TOGGLE_MON

    ctrl = SmoothSendInputController(dict(DEFAULT_POINTS_1280x720), (0, 0, 1280, 720), dry_run=True)
    idle = [0, 0, 0, 0, 1, 0, 0, 0, 0, MACT_NOOP]
    assert ctrl.apply_monitor_key(idle) == []
    ctrl.apply_action(idle, observed_mon_up=True, keys=False)  # an action (e.g. a camera glide) begins
    guard = ctrl._click_guard
    assert guard is not None and guard()  # nothing sent since: its click may land
    toggle = idle[:9] + [MACT_TOGGLE_MON]
    assert ctrl.apply_monitor_key(toggle) == ["MON[S]"]
    assert not guard()  # S went out mid-action: that action's click is dropped
    # (a) an office click chosen in the same decision as a raise: S goes out after the decision, the worker starts later
    t_dec = time.perf_counter()
    ctrl.apply_monitor_key(toggle)
    ctrl.apply_action(idle, observed_mon_up=False, keys=False, decided_at=t_dec)
    assert not ctrl._click_guard()
    # a click chosen after S still goes through
    ctrl.apply_action(idle, observed_mon_up=True, keys=False, decided_at=time.perf_counter())
    assert ctrl._click_guard()


def test_s_lets_a_desk_click_go_first_that_is_due_and_cancels_a_younger_one(monkeypatch) -> None:
    import threading
    import time

    from ucnrl.bridge.controller import SmoothSendInputController
    from ucnrl.bridge.coords import DEFAULT_POINTS_1280x720
    from ucnrl.sim.constants import MACT_NOOP, MACT_TOGGLE_MON

    ctrl = SmoothSendInputController(dict(DEFAULT_POINTS_1280x720), (0, 0, 1280, 720), dry_run=True)
    sent = []
    monkeypatch.setattr(ctrl, "_tap_key_async", lambda key, hold, not_before=0.0: sent.append(not_before))
    toggle = [0, 0, 0, 0, 1, 0, 0, 0, 0, MACT_NOOP][:9] + [MACT_TOGGLE_MON]

    def lands() -> None:
        time.sleep(0.004)
        ctrl._click_ts, ctrl._flying = time.perf_counter(), None

    ctrl._flying = time.perf_counter() - 0.045
    threading.Thread(target=lands).start()
    ctrl.apply_monitor_key(toggle)
    assert ctrl._flying is None and ctrl._mon_key_ts >= ctrl._click_ts and sent[-1] > ctrl._click_ts
    ctrl._flying = began = time.perf_counter() - 0.01
    ctrl.apply_monitor_key(toggle)
    assert ctrl._flying == began and time.perf_counter() - began < 0.03  # S didn't wait: this click will be dropped


def test_an_ad_is_ended_with_enter_and_clicked_only_when_that_failed(monkeypatch) -> None:
    from ucnrl.bridge.controller import SmoothSendInputController
    from ucnrl.bridge.coords import DEFAULT_POINTS_1280x720
    from ucnrl.sim.constants import OFF_DISMISS_EL_CHIP

    ctrl = SmoothSendInputController(dict(DEFAULT_POINTS_1280x720), (0, 0, 1280, 720), dry_run=True)
    keys, glides = [], []
    monkeypatch.setattr(ctrl, "_tap_key", lambda k, *a, **kw: keys.append(k))
    monkeypatch.setattr(ctrl, "_glide_to", lambda k, *a, **kw: glides.append(k))
    act = [0, 0, 0, 0, 1, 0, 0, 0, OFF_DISMISS_EL_CHIP, 0]
    ctrl.apply_action(act, observed_mon_up=False, keys=False)
    assert keys == ["ENTER"] and "SKIP_AD" not in glides  # Scrap Baby's shock panel lies behind the button
    ctrl._last_skip_ts -= 0.3
    ctrl.apply_action(act, observed_mon_up=False, keys=False)
    assert keys == ["ENTER", "ENTER"] and "SKIP_AD" in glides


def test_controller_reports_monitor_clicks_that_were_sent() -> None:
    from ucnrl.bridge.controller import SmoothSendInputController
    from ucnrl.bridge.coords import DEFAULT_POINTS_1280x720
    from ucnrl.sim.constants import MACT_NOOP, MACT_RESET_VENT, MACT_TOGGLE_MON

    ctrl = SmoothSendInputController(dict(DEFAULT_POINTS_1280x720), (0, 0, 1280, 720), dry_run=True)
    act = [0, 0, 0, 0, 1, 0, 0, 0, 0, MACT_RESET_VENT]
    ctrl.apply_action(act, observed_mon_up=True, keys=False, auto_pan=False)
    assert ctrl.drain_landed() == [MACT_RESET_VENT] and ctrl.drain_landed() == []
    ctrl.apply_action(act, observed_mon_up=False, keys=False, auto_pan=False)  # screen down: no monitor click
    assert ctrl.drain_landed() == []
    import time
    t_dec = time.perf_counter()
    ctrl.apply_monitor_key(act[:9] + [MACT_TOGGLE_MON])  # S after the decision: the click is dropped, not reported
    ctrl.apply_action(act, observed_mon_up=True, keys=False, auto_pan=False, decided_at=t_dec)
    assert ctrl.drain_landed() == []
    ctrl.apply_action(act[:9] + [MACT_NOOP], observed_mon_up=True, keys=False, auto_pan=False)
    assert ctrl.drain_landed() == []


def test_click_pending_counts_clicks_and_mask_flips_not_pan() -> None:
    from ucnrl.bridge.controller import AsyncInputRunner
    from ucnrl.sim.constants import MACT_CAM_4, MACT_NOOP, OFF_CLICK_HELPY, OFF_NOOP

    class Idle:
        mask_moving = False

        def apply_action(self, act, **kw):
            return "-"

    r = AsyncInputRunner(Idle())
    try:
        r._running = [0, 0, 0, 0, 1, 0, 1, 0, OFF_NOOP, MACT_NOOP]  # e.g. a look: the pointer moves, but isn't busy
        assert not r.click_pending
        r.ctrl.mask_moving = True  # a mask flip occupies it, as in the sims
        assert r.click_pending
        r.ctrl.mask_moving = False
        r._running = [0, 0, 0, 0, 1, 0, 0, 0, OFF_NOOP, MACT_CAM_4]
        assert r.click_pending
        r._running = None
        r._pending[8].append((OFF_CLICK_HELPY, 0.0))
        assert r.click_pending
    finally:
        r._running = None
        r._pending[8].clear()
        r.stop()


def test_early_clicks_offer_fixed_buttons_while_a_raise_is_rising() -> None:
    from ucnrl.bridge.ucn_state import MemoryGameState
    from ucnrl.sim.constants import ACTION_HEAD_DIMS, MACT_CAM_7, MACT_COLLECT_COINS, MACT_RESET_VENT, MON_FLIP_UP, SYS_CAMS

    m0 = sum(ACTION_HEAD_DIMS[:9])
    st = MemoryGameState(in_night=True, mon_up=False, sys_view=SYS_CAMS, mon_flip=MON_FLIP_UP)
    off = build_mask(st)[0]
    on = build_mask(st, early_clicks=True)[0]
    assert not off[m0 + MACT_RESET_VENT] and not off[m0 + MACT_CAM_7]
    assert on[m0 + MACT_RESET_VENT] and not on[m0 + MACT_CAM_7] and not on[m0 + MACT_COLLECT_COINS]
    s = m0 + 1  # S behind the click: only with early_clicks 2 and a click that waits for the screen
    assert not on[s] and not build_mask(st, early_clicks=2)[0][s] and not build_mask(st, early_clicks=1, click_waits=True)[0][s]
    assert build_mask(st, early_clicks=2, click_waits=True)[0][s] and not build_mask(st, early_clicks=2, click_waits=True, s_free=False)[0][s]
    z = s + 1  # S as the flip-up ends: an action of its own, only without such a click
    assert build_mask(st, early_clicks=3)[0][[s, z]].tolist() == [False, True]
    assert build_mask(st, early_clicks=3, click_waits=True)[0][[s, z]].tolist() == [True, False]
    assert not build_mask(st, early_clicks=3, s_free=False)[0][z] and not build_mask(st, early_clicks=2)[0][z]
    assert not build_mask(MemoryGameState(in_night=True, mon_up=True, sys_view=SYS_CAMS), early_clicks=3)[0][z]


def test_s_behind_an_early_click_goes_out_with_it(monkeypatch) -> None:
    import threading
    import time

    from ucnrl.bridge import controller as C
    from ucnrl.bridge.coords import DEFAULT_POINTS_1280x720
    from ucnrl.sim.constants import MACT_RESET_VENT, MACT_TOGGLE_MON

    sent = []
    monkeypatch.setattr(C, "_send_click_and_key", lambda sc: sent.append(("click+key", sc)))
    monkeypatch.setattr(C, "_send_key_scan", lambda sc, down: sent.append(("key", sc, down)))
    monkeypatch.setattr(C, "_send_mouse_abs", lambda x, y, flags=0: sent.append(("mouse", flags)) if flags else None)
    monkeypatch.setattr(C.SmoothSendInputController, "check_kill_switch", lambda self: False)
    for wanted in (True, False):
        sent.clear()
        ctrl, screen = C.SmoothSendInputController(dict(DEFAULT_POINTS_1280x720), (0, 0, 1280, 720), dry_run=False), ["rising"]
        act = [0, 0, 0, 0, 1, 0, 0, 0, 0, MACT_RESET_VENT]
        th = threading.Thread(target=lambda: ctrl.apply_action(act, observed_mon_up=False, keys=False, auto_pan=False, rising=True,
                                                               screen_reader=lambda: screen[0]))
        th.start()
        time.sleep(0.1)  # the pointer is there and waits
        toggle = act[:9] + [MACT_TOGGLE_MON]
        if wanted:
            ctrl.apply_monitor_key(toggle, rising=True)
        assert sent == []
        screen[0] = "up"
        th.join(1.0)
        assert ctrl.drain_landed() == [MACT_RESET_VENT]
        ctrl.apply_monitor_key(toggle)  # the policy's own S on the raised frame: one is enough
        time.sleep(0.12)
        S = C.SCANCODES["S"]
        if wanted:
            assert sent[0] == ("click+key", S) and sent.count(("key", S, False)) == 1 and ("key", S, True) not in sent
        else:
            assert ("click+key", S) not in sent and sent.count(("key", S, True)) == 1


def test_without_air_the_screen_stays_up_until_the_reset_works(monkeypatch) -> None:
    """#97 ignores S at 0 ventilation. The bridge offered it all the same; it did nothing but cancel the reset click on its way."""
    import time

    from ucnrl.bridge import controller as C
    from ucnrl.bridge.coords import DEFAULT_POINTS_1280x720
    from ucnrl.bridge.ucn_state import M_MON, MemoryGameState, MonitorToggleGuard
    from ucnrl.sim.constants import MACT_RESET_VENT, MACT_TOGGLE_MON, SYS_CAMS

    st = lambda air: MemoryGameState(in_night=True, mon_up=True, sys_view=SYS_CAMS, vent=air)  # noqa: E731
    can = lambda *a, **k: build_mask(*a, early_clicks=3, **k)[0][[M_MON + MACT_TOGGLE_MON, M_MON + MACT_RESET_VENT]].tolist()  # noqa: E731
    assert can(st(1.0)) == [True, True] and can(st(0.0)) == [False, True] and can(st(0.0), air_back=True) == [True, True]
    guard = MonitorToggleGuard()
    guard.sent(st(0.0), now=1.0)
    assert guard.apply(st(0.0), now=1.02).mon_flip is not None and guard.apply(st(0.0), now=1.05).mon_flip is None

    # the first click does nothing: the pointer stays where it is and clicks again, and only then goes on
    log, air = [], [0.0]

    def mouse(x, y, flags=0):
        log.append((x, y, flags))
        if sum(f == C.MOUSEEVENTF_LEFTDOWN for _, _, f in log) == 2:
            air[0] = 500.0

    monkeypatch.setattr(C, "_send_mouse_abs", mouse)
    monkeypatch.setattr(C, "_send_key_scan", lambda sc, down: log.append(("key", sc, down)))
    monkeypatch.setattr(C.SmoothSendInputController, "check_kill_switch", lambda self: False)
    ctrl = C.SmoothSendInputController(dict(DEFAULT_POINTS_1280x720), (0, 0, 1280, 720), dry_run=False)
    ctrl.air = lambda: air[0]
    act = [0, 0, 0, 0, 1, 0, 0, 0, 0, MACT_RESET_VENT]
    ctrl.apply_action(act, observed_mon_up=False, keys=False, auto_pan=False, rising=True, screen_reader=lambda: "up")
    down = [i for i, e in enumerate(log) if e[2] == C.MOUSEEVENTF_LEFTDOWN]
    assert len(down) == 2 and len({e[:2] for e in log[down[0]:down[1] + 1]}) == 1
    assert ctrl.drain_landed() == [MACT_RESET_VENT, MACT_RESET_VENT] and ctrl._wait_up is None

    # and as long as the air is out neither the mask bar is visited nor S pressed for nothing
    log.clear()
    ctrl.air_out = True
    ctrl._mask_lock_until = time.perf_counter() - 1.0
    ctrl.lower_now()
    ctrl.apply_action(act[:6] + [1, 0, 0, 0], observed_mon_up=False, keys=False, auto_pan=False)
    assert not ctrl.mask and not any(e[0] == "key" for e in log)


def test_s_is_sent_one_loop_before_the_flip_up_ends() -> None:
    import time

    from ucnrl.bridge.controller import FlipTimer

    t0 = [0.0]
    LOOP = 0.012

    def read():  # raised at loop 2, fully up at loop 15 unless S goes out in loop 14
        loop = int((time.perf_counter() - t0[0]) / LOOP)
        return loop, 0 if loop < 2 else 1 if loop < 15 else 2

    for when, waits, want in ((0.05, False, 12), (0.05, True, None), (16.5 * LOOP, False, 14)):
        sent = []
        flips = FlipTimer(read, lambda: sent.append(read()[0] - 2), lambda w=waits: w)
        flips.start()
        t0[0] = time.perf_counter()
        flips.raised()
        time.sleep(when)
        flips.lower()
        time.sleep(0.3)
        assert sent == ([] if want is None else [want]) or (want == 14 and sent[0] >= 14)
        t0[0] = time.perf_counter()
        flips.raised()  # the next raise starts without the old wish
        time.sleep(0.3)
        assert len(sent) == (0 if want is None else 1)


def test_memory_obs_shows_the_current_plushie_threat_on_cam02() -> None:
    from ucnrl.bridge.ucn_state import I_PLUSH_THREAT, MemoryGameState
    from ucnrl.sim.constants import SYS_CAMS

    st = MemoryGameState(in_night=True, mon_up=True, sys_view=SYS_CAMS, cam_id=1, named={"current threat": 2})
    assert abs(float(build_obs(st)[0, I_PLUSH_THREAT]) - 2 / 3) < 1e-6
    st2 = MemoryGameState(**{**st.__dict__, "cam_id": 5})
    assert float(build_obs(st2)[0, I_PLUSH_THREAT]) == 0.0
