"""Tests for the live recorder: lossless state records, reading a night back, and never typing into another window."""

from __future__ import annotations

import gzip
import json

import numpy as np
import pytest

from ucnrl.bridge.recorder import FULL_EVERY, StateDecoder, StateEncoder
from ucnrl.bridge.recording import Night, check, decision_delays, key_delays, on_screen_box
from ucnrl.bridge.ucn_memory import SPRITE_VISIBLE, ActiveObj, UCNSnapshot


def _snap(loop: int, door: int = 0, x: int = 100, extra: bool = False, t0: float = 1000.0) -> UCNSnapshot:
    c = {"left door status": door, "tens": 0, "seconds": loop // 60, "tenths": loop % 60 // 6, "jumpscare": 0}
    a = {"figurine": [ActiveObj("figurine", x, 700, 4, (0, 7, 0, 0), w=60, h=80, hot_x=30, hot_y=80, layer=1, image=5,
                                sprite=SPRITE_VISIBLE)]}
    if extra:
        c["odds"] = 3
        a["skip"] = [ActiveObj("skip", 5, 6, 4, ())]
    return UCNSnapshot(t_wall=0.0, frame_key=0, scroll_x=loop % 5, counters=c, actives=a, loop=loop, timer_ms=loop * 16,
                       t_read=t0 + loop / 60.0)


def test_state_records_restore_every_snapshot_including_objects_that_vanish() -> None:
    enc, dec = StateEncoder(), StateDecoder()
    snaps = [_snap(i, door=i // 7 % 2, x=100 + i // 3, extra=5 <= i < 9) for i in range(FULL_EVERY + 5)]
    recs = [json.loads(json.dumps(enc.encode(s))) for s in snaps]
    assert recs[0]["full"] and recs[FULL_EVERY]["full"] and "full" not in recs[1]
    assert recs[1]["a"] == {} and set(recs[3]["a"]) == {"figurine"}  # only what changed is stored
    assert recs[9]["ax"] == ["skip"] and recs[9]["cx"] == ["odds"]
    for want, rec in zip(snaps, recs):
        got = dec.decode(rec)
        assert got.counters == want.counters and got.scroll_x == want.scroll_x and got.loop == want.loop
        assert set(got.actives) == set(want.actives)
        fig = got.active("figurine")
        assert (fig.x, fig.w, fig.image, fig.visible) == (want.active("figurine").x, 60, 5, True)
        assert fig.val(1) == 7 and fig.val(3) == 0  # dropped trailing zeros still read as 0


def _night(tmp_path, loops: int = 120):
    import av
    import soundfile as sf

    d = tmp_path / "20990101_000000"
    d.mkdir()
    snaps = [_snap(i, door=int(i >= 63)) for i in range(loops)]
    enc = StateEncoder()
    with gzip.open(d / "state.jsonl.gz", "wt", encoding="utf-8") as fh:
        for s in snaps:
            fh.write(json.dumps(enc.encode(s)) + "\n")
    with av.open(str(d / "video.mkv"), "w") as box:
        st = box.add_stream("libx264", rate=60)
        st.width, st.height, st.pix_fmt = 1280, 720, "yuv420p"
        for i in range(loops):
            for p in st.encode(av.VideoFrame.from_ndarray(np.full((720, 1280, 3), 2 * i, np.uint8), format="bgr24")):
                box.mux(p)
        for p in st.encode():
            box.mux(p)
    (d / "frames.csv").write_text("i,present,grabbed,loop\n" + "".join(
        f"{i},{1000.0 + i / 60:.6f},{1000.004 + i / 60:.6f},{i}\n" for i in range(loops)))
    sf.write(str(d / "audio.flac"), np.zeros((48000 * loops // 60, 2), np.float32), 48000)
    (d / "audio.csv").write_text("sample,t,n,padded\n0,1000.010000,480,0\n")
    (d / "inputs.csv").write_text("t,event,a,b\n1001.002000,down,A,\n1001.030000,up,A,\n")
    (d / "manifest.json").write_text(json.dumps(dict(seconds=2.0, night_clock=1.9, won=False, killer="Foxy", audio_peak=0.0)))
    player = [{"q": 1000.0 + i / 60, "loop": i, "act": [int(i >= 60)] + [0] * 9} for i in range(loops)]
    (tmp_path / "player_1.jsonl").write_text("\n".join(json.dumps(r) for r in player))
    return Night(d), snaps, tmp_path / "player_1.jsonl"


def test_a_recorded_night_reads_back_aligned(tmp_path) -> None:
    n, snaps, log = _night(tmp_path)
    back = list(n.states())
    assert [s.loop for s in back] == [s.loop for s in snaps]
    frames = list(n.frames())
    loops = np.array([s.loop for s in back])
    assert len(frames) == 120 and n.state_for_frame(loops, lag=0).tolist() == list(range(120))
    assert n.state_for_frame(loops)[[0, 1, 119]].tolist() == [0, 0, 118]  # the picture shows the step before its loop count
    assert abs(frames[100].mean() - 200) < 10 and frames[100].mean() > frames[95].mean()  # lossy, but the right frame
    pcm, rate, t0 = n.audio()
    assert pcm.shape == (96000, 2) and rate == 48000 and t0 == 1000.01
    # door chosen on loop 60, shown on loop 63: two frames later than the sim's zero-delay "next frame"
    assert decision_delays(n, back, log) == {"A": [2]}
    assert key_delays(n, back) == {"A": [3]}
    rep = check(n.dir)
    assert rep["states_per_loop_pct"] == 100.0 and rep["game_loops_without_a_frame_pct"] == 0.0 and rep["torn_pct"] == 0.0


def test_object_box_follows_hotspot_and_pan() -> None:
    a = ActiveObj("x", 960, 540, 4, (), w=192, h=108, hot_x=96, hot_y=54)
    assert on_screen_box(a, 0) == (576, 324, 704, 396)
    assert on_screen_box(a, 150, coef=1.0)[0] == 476 and on_screen_box(a, 150, coef=0.0)[0] == 576


def test_nothing_is_typed_or_clicked_into_another_window(monkeypatch) -> None:
    from ucnrl.bridge import controller as C

    sent = []

    class FakeUser32:
        front = 7

        def GetForegroundWindow(self):  # noqa: N802
            return self.front

        def GetSystemMetrics(self, _):  # noqa: N802
            return 100

        def SendInput(self, *_):  # noqa: N802
            sent.append(1)

    fake = FakeUser32()
    monkeypatch.setattr(C, "user32", fake)
    monkeypatch.setattr(C, "_focus_hwnd", 0)
    C._send_key_scan(0x1E, down=True)
    assert len(sent) == 1  # no guard set: as before
    C.set_focus_guard(7)
    C._send_key_scan(0x1E, down=True)
    C._send_mouse_abs(5, 5, C.MOUSEEVENTF_LEFTDOWN)
    assert len(sent) == 3
    fake.front = 8  # another window came to the front
    C._send_key_scan(0x1E, down=True)
    C._send_mouse_abs(5, 5)
    C._send_mouse_abs(5, 5, C.MOUSEEVENTF_LEFTDOWN)
    assert len(sent) == 3
    C._send_key_scan(0x1E, down=False)
    C._send_mouse_abs(5, 5, C.MOUSEEVENTF_LEFTUP)
    assert len(sent) == 5  # held keys and buttons are still let go


def test_a_key_never_waits_for_another_key(monkeypatch) -> None:
    import threading
    import time

    from ucnrl.bridge import controller as C

    log, lock = [], threading.Lock()

    def fake_send(sc, down):
        with lock:
            log.append((time.perf_counter(), sc, down))

    monkeypatch.setattr(C, "_send_key_scan", fake_send)
    tap = C._KeyTapper()
    t0 = time.perf_counter()
    tap.tap(1, 0.025)
    tap.tap(1, 0.025)  # the same key again: must be released first
    tap.tap(2, 0.025)  # another key: goes down at once
    assert [(sc, d) for _, sc, d in log[:2]] == [(1, True), (2, True)] and log[1][0] - t0 < 0.015
    time.sleep(0.25)
    ones = [(t - t0, d) for t, sc, d in log if sc == 1]
    assert [d for _, d in ones] == [True, False, True, False]
    assert ones[1][0] >= 0.025 and ones[2][0] - ones[1][0] >= 0.015 and ones[3][0] - ones[2][0] >= 0.02


def test_c_goes_down_and_up_by_turns_so_that_the_game_sees_every_press(monkeypatch) -> None:
    from ucnrl.bridge import controller as C
    from ucnrl.sim.constants import OFF_OMC_CATCH

    sent = []
    monkeypatch.setattr(C, "_send_key_scan", lambda sc, down: sent.append((sc, down)))
    monkeypatch.setattr(C, "get_cursor_pos", lambda: (500, 500))
    ctrl = C.SmoothSendInputController({"SAFE_REST": (560, 340)}, (0, 0, 1280, 720), dry_run=False)
    rest, catch = [0] * 4 + [1] + [0] * 5, [0] * 4 + [1, 0, 0, 0, OFF_OMC_CATCH, 0]
    notes = [ctrl.apply_keys(a) for a in [catch] * 5 + [rest] * 3]
    c = C.SCANCODES["C"]
    assert sent == [(c, True), (c, False)] * 3 and sum(n == ["OMC[C]"] for n in notes) == 3
    ctrl.apply_keys(catch)
    ctrl.release_all()
    assert sent[-1] == (c, False) and not ctrl._c_down


def test_keys_the_game_would_ignore_are_held_back(monkeypatch) -> None:
    from ucnrl.bridge import controller as C
    from ucnrl.sim.constants import DOOR_CLOSE_FRAMES

    now = [100.0]
    monkeypatch.setattr(C.time, "perf_counter", lambda: now[0])
    ctrl = C.SmoothSendInputController({"SAFE_REST": (560, 340)}, (0, 0, 1280, 720), dry_run=True)
    sent = []
    close, opened = [1] + [0] * 3 + [1] + [0] * 5, [0] * 4 + [1] + [0] * 5
    ctrl._apply_key_toggles(close, sent.append)
    now[0] += 5 / 60
    ctrl._apply_key_toggles(opened, sent.append)  # the door is still closing: the game would drop this press
    assert sent == ["A"] and ctrl.left_door is True
    now[0] += (DOOR_CLOSE_FRAMES[0] + C.LOCK_MARGIN_FRAMES) / 60
    ctrl._apply_key_toggles(opened, sent.append)
    assert sent == ["A", "A"] and ctrl.left_door is False
    ctrl._apply_key_toggles(opened[:3] + [1] + opened[4:], sent.append)  # another door is independent
    assert sent[-1] == "F"


def test_the_next_tool_waits_from_when_the_last_one_went_out(monkeypatch) -> None:
    """A stall of 20 loops between choice and press: the game would have ignored the next one (session 125)."""
    from ucnrl.bridge import controller as C

    now = [100.0]
    monkeypatch.setattr(C.time, "perf_counter", lambda: now[0])
    ctrl = C.SmoothSendInputController({"SAFE_REST": (560, 340)}, (0, 0, 1280, 720), dry_run=True)
    sent = []

    def stalled(key):
        now[0] += 21 / 60
        sent.append(key)

    gen, box = [0] * 5 + [1] + [0] * 4, [0] * 5 + [5] + [0] * 4
    fan = ctrl.fan
    gen[4] = box[4] = int(fan)
    ctrl._apply_key_toggles(gen, stalled)
    now[0] += 3 / 60
    ctrl._apply_key_toggles(box, sent.append)
    assert sent == ["1"] and ctrl.tool == 1
    now[0] += (C.TOOL_KEY_COOLDOWN + C.LOCK_MARGIN_FRAMES) / 60
    ctrl._apply_key_toggles(box, sent.append)
    assert sent == ["1", "5"] and ctrl.tool == 5


def test_the_pointer_waits_above_the_mask_bar_until_nightmarionne_shows_up_there(monkeypatch) -> None:
    from ucnrl.bridge import controller as C

    now = [100.0]
    monkeypatch.setattr(C.time, "perf_counter", lambda: now[0])
    ctrl = C.SmoothSendInputController({}, (0, 0, 1280, 720), dry_run=True, trust_mask=True, rest_near_mask=True)
    act = [0, 0, 0, 0, 1, 0, 0, 0, 0, 0]

    def rest(face, scroll=290 * 2 / 3):
        ctrl.apply_action(act, observed_mon_up=False, office_scroll_x=scroll, auto_pan=False, nm_face=face)
        return round(ctrl.cur_v * 1.5)

    assert rest(0) == 950 and rest(2) == 40
    now[0] += 0.9
    assert rest(0) == 40  # he may still be there
    now[0] += 0.2
    assert rest(0) == 950


def test_two_clicks_on_one_spot_are_never_a_double_click(monkeypatch) -> None:
    from ucnrl.bridge import controller as C

    now, at = [100.0], []
    monkeypatch.setattr(C.time, "perf_counter", lambda: now[0])
    ctrl = C.SmoothSendInputController({}, (0, 0, 1280, 720), dry_run=True)
    for k in range(4):
        ctrl._glide_uv(293.0, 298.0, click=True)
        at.append(ctrl.cur_u)
        ctrl._click_ts = now[0]
        now[0] += 0.47
        ctrl._glide_uv(900.0, 40.0)
    assert all(abs(a - b) > 8 for a, b in zip(at, at[1:])) and max(at) - min(at) <= 14
    now[0] += 1.0
    ctrl._glide_uv(293.0, 298.0, click=True)
    assert ctrl.cur_u == 293.0


def test_who_only_knows_the_odds_rests_where_nightmarionne_is_least_likely() -> None:
    from ucnrl.bridge import controller as C

    ctrl = C.SmoothSendInputController({}, (0, 0, 1280, 720), dry_run=True, trust_mask=True, rest_near_mask=True)
    risk = {1: 0.002, 2: 0.002, 3: 0.002, 4: 0.002}
    ctrl.nm_risk = lambda: risk
    act = [0, 0, 0, 0, 1, 0, 0, 0, 0, 0]

    def rest(scroll):
        ctrl.apply_action(act, observed_mon_up=False, office_scroll_x=scroll * 2 / 3, auto_pan=False, nm_face=0)
        return round(ctrl.cur_u * 1.5), round(ctrl.cur_v * 1.5)

    assert rest(330) == (850, 950)  # above the mask bar, on his second place alone
    risk[2] = 0.05
    assert rest(330)[1] < 100
    risk.update({2: 0.002, 4: 0.2})
    assert rest(330) == (850, 950)
    risk.update({1: 0.1, 2: 0.1, 3: 0.1, 4: 0.1})
    u, v = rest(500)  # there is a spot that none of them reaches
    assert not any(C.on_nightmarionne(z, u / 1.5, v / 1.5, 500 / 1.5) for z in risk)


def test_a_flick_goes_around_nightmarionne_and_takes_a_free_part_of_the_button() -> None:
    from ucnrl.bridge import controller as C
    from ucnrl.bridge.coords import DEFAULT_POINTS_1280x720, on_nightmarionne

    ctrl = C.SmoothSendInputController(dict(DEFAULT_POINTS_1280x720), (0, 0, 1280, 720), dry_run=True)
    t = np.linspace(0, 1, 60)
    t = t * t * (3 - 2 * t)

    def on_him(place, pan, a, b):
        ctrl.nm_face, ctrl.scroll_px = 0, pan
        out = []
        for face in (0, place):  # without looking, and with
            ctrl.nm_face = face
            tu, tv = ctrl._off_him("RESET_VENT", *b)
            cu, cv = ctrl._bend(*a, tu, tv, float(np.hypot(tu - a[0], tv - a[1])))
            u, v = ((1 - t) ** 2 * p + 2 * (1 - t) * t * c + t * t * q for p, c, q in ((a[0], cu, tu), (a[1], cv, tv)))
            assert C.BUTTONS["RESET_VENT"][0] <= tu <= C.BUTTONS["RESET_VENT"][2] and C.BUTTONS["RESET_VENT"][1] <= tv <= C.BUTTONS["RESET_VENT"][3]
            assert u.min() >= 0 and u.max() <= 1280 and v.min() >= 0 and v.max() <= 720
            out.append(int(on_nightmarionne(place, u, v, pan / 1.5).sum()))
        return out

    helpy, rest, edge, reset = (293.0, 298.0), (567.0, 633.0), (1268.0, 40.0), DEFAULT_POINTS_1280x720["RESET_VENT"]
    got = {(place, pan, a): on_him(place, pan, a, reset) for place in (2, 3, 4) for pan in (200, 300, 400, 500, 580) for a in (helpy, rest, edge)}
    worse = {k: v for k, v in got.items() if v[1] > v[0] + 2}  # (looked at in fewer points than here)
    assert not worse, worse
    assert sum(q for _, q in got.values()) < 0.75 * sum(b for b, _ in got.values()), got


def test_no_way_of_the_pointer_leads_over_the_monitors_bar() -> None:
    from ucnrl.bridge import controller as C
    from ucnrl.bridge.own import MONITOR_BAR

    t = np.linspace(0, 1, 200)
    spots = {"right": (1902, 60), "left": (12, 60), "near": (850, 950), "rest": (1066, 592), "top": (1066, 40), "sign": (1392, 883), "mask": (850, 1030), "mask left": (850, 1066), "reset": (1700, 915)}
    ctrl = C.SmoothSendInputController({}, (0, 0, 1280, 720), dry_run=True)
    for face in range(5):
        for a, (x, y) in spots.items():
            for b, (p, q) in spots.items():
                if a == b:
                    continue
                ctrl.nm_face, ctrl.scroll_px = face, 520.0
                sx, sy, tx, ty = x / 1.5, y / 1.5, p / 1.5, q / 1.5
                cu, cv = ctrl._bend(sx, sy, tx, ty, float(np.hypot(tx - sx, ty - sy)))
                u, v = (((1 - t) ** 2 * m + 2 * (1 - t) * t * c + t * t * o) * 1.5 for m, c, o in ((sx, cu, tx), (sy, cv, ty)))
                on = (u >= MONITOR_BAR[0]) & (u <= MONITOR_BAR[2]) & (v >= MONITOR_BAR[1])
                assert not on.any(), (face, a, b, int(on.sum()))


def test_the_light_stays_on_until_the_game_has_looked(monkeypatch) -> None:
    from ucnrl.bridge import controller as C
    from ucnrl.sim.constants import MACT_TOGGLE_MON

    now, sent = [100.0], []
    monkeypatch.setattr(C.time, "perf_counter", lambda: now[0])
    monkeypatch.setattr(C.time, "sleep", lambda s: now.__setitem__(0, now[0] + s))
    monkeypatch.setattr(C, "_send_key_scan", lambda sc, down: sent.append((round((now[0] - 100.0) * 60.0, 2), down)))
    ctrl = C.SmoothSendInputController({}, (0, 0, 1280, 720), dry_run=False)
    on, off, s = [0] * 7 + [1, 0, 0], [0] * 10, [0] * 9 + [MACT_TOGGLE_MON]

    def play(acts, pan=254.0, safe=False):
        sent.clear()
        now[0] = 100.0
        for a in acts:
            ctrl.apply_flashlight(a, True, safe, pan)
            now[0] += 0.4 / 60.0  # (the next decision came early, or Z had to wait)
        return list(sent)

    assert play([on, off, off, off]) == [(0, True), (1.0, False)]
    assert play([on, on, on, on, off]) == [(0, True), (1.6, False)]
    assert play([on, s]) == [(0, True), (0.4, False)]  # never under a screen that rises
    ctrl.apply_flashlight(on, True, False, 254.0)
    sent.clear()
    was = now[0]
    ctrl.apply_flashlight(off, True, False, 330.0)  # nor where it would find a slumped Nightmare BB
    assert sent and not ctrl.flashlight and now[0] == was
    for _ in range(4):
        ctrl.apply_flashlight(off, True, False, 254.0)
    for u, lit in ((640.0, True), (1038.0, False)):  # with the pointer turning the view towards him he may be nearer than reckoned
        ctrl.cur_u = u
        ctrl.apply_flashlight(on, True, False, 269.0)
        assert ctrl.flashlight == lit
        ctrl.apply_flashlight(off, True, False, 254.0)
    ctrl.cur_u, seen = 640.0, []
    for pan in (375.0, 335.0, 295.0, 285.0, 280.0, 280.0, 280.0):  # ... and coming from him the view is behind the reckoning
        ctrl.apply_flashlight(on, True, False, pan)
        seen.append(ctrl.flashlight)
    assert seen == [False] * 5 + [True] * 2


def test_a_click_without_a_target_is_counted_and_not_made(capsys) -> None:
    from ucnrl.bridge import controller as C
    from ucnrl.sim.constants import OFF_CLICK_BONNET

    ctrl = C.SmoothSendInputController({}, (0, 0, 1280, 720), dry_run=True, trust_mask=True)
    act = [0] * 8 + [OFF_CLICK_BONNET, 0]
    for _ in range(5):
        ctrl.apply_action(act, observed_mon_up=False, auto_pan=False, dynamic_targets={})
    assert ctrl.aimless["BONNET_CENTER"] == 5 and capsys.readouterr().out.count("BONNET_CENTER") == 1
    note = ctrl.apply_action(act, observed_mon_up=False, auto_pan=False, dynamic_targets={"BONNET_CENTER": (900, 521)})
    assert "BONNET" in note and (ctrl.cur_u, ctrl.cur_v) == (900.0, 521.0) and ctrl.aimless["BONNET_CENTER"] == 5


def test_menu_screens_are_told_apart() -> None:
    from ucnrl.bridge.collect import screen_of

    s = lambda *names: UCNSnapshot(0.0, 0, 0, counters={n: 0 for n in names})  # noqa: E731
    assert screen_of(None) == "loading"
    assert screen_of(s("viewing cam", "real power left", "death talk")) == "night"
    assert screen_of(s("equip powerup", "challenge", "death talk")) == "menu"
    assert screen_of(s("death talk", "exit")) == "game over"
    assert screen_of(s("seen controls")) == "controls"


def test_rosters_use_the_games_own_character_numbers() -> None:
    from ucnrl.bridge.collect import CARD_ORDER, parse_roster
    from ucnrl.sim.constants import CHAR_NAMES, NUM_MAIN_CHARS
    from ucnrl.train.curriculum import CURRICULUM_STAGES

    assert sorted(CARD_ORDER) == sorted(CHAR_NAMES[:NUM_MAIN_CHARS])
    s0 = parse_roster("S0")
    assert len(s0) == len(CURRICULUM_STAGES[0].chars) and set(s0.values()) == {5}
    assert {CARD_ORDER[c - 1] for c in s0} == {CHAR_NAMES[c] for c in CURRICULUM_STAGES[0].chars}
    assert parse_roster("20") == {c: 20 for c in range(1, 51)}
    r = parse_roster("r15@10", seed=3)
    assert len(r) == 15 and set(r.values()) == {10} and r == parse_roster("r15@10", seed=3)


def test_a_night_that_began_by_itself_is_left_again(monkeypatch) -> None:
    from ucnrl.bridge import collect

    screens, did = iter(["game over", "night", "menu", "loading", "night"]), []
    now = {"s": next(screens)}
    d = object.__new__(collect.Driver)
    d.halt, d.unlocked, d.show_s = None, True, 0.0
    d.reader = type("R", (), {"snapshot": lambda self: None})()
    step = lambda what: (did.append(what), now.update(s=next(screens)))  # noqa: E731
    d.guard, d.set_roster = lambda: None, lambda roster: did.append("roster")
    d.tap, d.click = lambda scan: step("F2"), lambda uv, **kw: step("click")
    monkeypatch.setattr(collect, "screen_of", lambda s: now["s"])
    monkeypatch.setattr(collect.time, "sleep", lambda s: now.update(s=next(screens)) if now["s"] == "loading" else None)
    d.start_night({1: 70})
    assert did == ["click", "F2", "roster", "click"]


@pytest.mark.parametrize("start,goal", [(400.0, 280.0), (400.0, 320.0), (120.0, 300.0), (260.0, 300.0), (580.0, 300.0), (300.0, 0.0)])
def test_the_view_is_turned_by_as_much_as_asked_for(start, goal) -> None:
    import ucnrl.bridge.controller as C
    from ucnrl.bridge.coords import DEFAULT_POINTS_1280x720, GAME_TO_BASE
    from ucnrl.bridge.own import DOWN, Body

    ctrl = C.SmoothSendInputController(dict(DEFAULT_POINTS_1280x720), (0, 0, 1280, 720), dry_run=True, trust_mask=True, rest_near_mask=True)
    ctrl.level, ctrl.fall_acts, b = 25, True, Body(25)
    b.loop, b.pan, b.screen = 1000, start, DOWN
    b.x, b.y = 640 * 1.5, 360 * 1.5
    ctrl.cur_u, ctrl.cur_v, ctrl.view_goal = 640.0, 360.0, goal
    hand = [(640.0, 360.0)] * 3  # the pointer is two loops behind what was decided
    for _ in range(60):
        if ctrl.view_goal is not None and abs(ctrl.view_goal - b.pan) < 14.0:
            ctrl.view_goal = None
        ctrl.apply_action([0] * 10, keys=False, observed_mon_up=False, office_scroll_x=int(b.pan * GAME_TO_BASE), auto_pan=False)
        hand = hand[1:] + [(ctrl.cur_u, ctrl.cur_v)]
        b.step([("move", hand[0][0] * 1.5, hand[0][1] * 1.5)])
    assert abs(b.pan - goal) <= 30.0 and C.view_speed(ctrl.cur_u) == 0.0, b.pan

