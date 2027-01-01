"""Tests for the night films: what is filmed, how a film is named, and that picture and sound keep time."""

from __future__ import annotations

import time
from datetime import datetime

import numpy as np
import pytest

from ucnrl.bridge import film as F

WHEN = datetime(2026, 12, 25, 17, 30, 5)


def _play(d: F.Director, *steps):
    """steps: (seconds, Seen, idle) -> the orders."""
    return [d.step(s, t, idle) for t, s, idle in steps]


def test_a_film_runs_from_the_character_screen_to_the_end_of_the_night() -> None:
    d, menu, N = F.Director(), F.Seen("menu"), lambda c, scare=0: F.Seen("night", c, scare, {f"cschar {i}": 20 for i in range(1, 51)})
    assert _play(d, (0, F.Seen("closed"), False), (1, F.Seen("other"), False)) == [None, None]  # the title screen isn't filmed
    assert _play(d, (2, menu, False), (30, menu, True), (31, menu, False), (32, F.Seen("controls"), False)) == ["roll", "hold", "roll", "roll"]
    assert _play(d, (35, F.Seen("loading"), True), (36, N(0.1), True), (200, N(164.0), True), (201, N(165.0, 37), True)) == ["roll"] * 4
    assert _play(d, (202, F.Seen("loading"), False), (203, F.Seen("game over"), True), (212, F.Seen("game over"), True), (213, menu, False)) == ["roll"] * 3 + ["keep"]
    assert d.title(WHEN) == "2026-12-25 17.30.05 - 50 characters, AI 20 - killed by Foxy at 2m45s"

    d.reset()
    assert _play(d, (0, menu, False), (5, F.Seen("closed"), False)) == ["roll", "drop"]  # no night on it
    d.reset()
    assert _play(d, (0, F.Seen("night", 3.0, 0, {"cschar 1": 5, "cschar 2": 20}), False), (1, menu, False)) == ["roll", "keep"]
    assert d.title(WHEN).endswith("2 characters, AI 5 to 20 - left at 0m03s")
    d.reset()
    assert _play(d, (0, N(269.9), False), (1, N(270.0, 100), False), (2, F.Seen("other"), False), (30, F.Seen("other"), False)) == ["roll"] * 3 + ["keep"]
    assert d.result == "won"
    d.reset()
    assert _play(d, (0, N(50.0), False), (1, F.Seen("other"), False), (3, menu, False))[-1] == "keep" and "Golden Freddy" in d.result
    d.reset()
    assert _play(d, (0, N(0.0), False), (50, N(50.0), False), (51, N(0.2), False)) == ["roll", "roll", "keep"]  # a new night without a character screen in between

    d.reset()  # the first reading can still show the end of the night before
    assert _play(d, (0, N(270.0, 100), False), (0.05, N(0.1), False), (90, N(90.0, 28), False)) == ["roll"] * 3
    assert d.result == "killed by Ballora at 1m30s"


def test_what_is_left_out_leaves_no_hole_in_the_films_clock() -> None:
    c = F.Cut(100.0)
    assert c.at(99.0) is None and c.at(101.0) == 1.0
    c.hold(105.0)
    c.hold(107.0)
    assert c.at(106.0) is None and c.at(104.0) == 4.0
    c.roll(125.0)
    assert c.at(124.9) is None and c.at(126.0) == pytest.approx(6.0)


def test_picture_and_sound_keep_time_in_the_finished_file(tmp_path) -> None:
    import av

    reel = F.Film(tmp_path / F.PART, (640, 360), F.encoder((640, 360), "libx264"))
    r = np.random.default_rng(0)
    for i in range(180):  # three seconds; the picture turns white and a tone starts at 2 s
        if 60 <= i < 90:
            reel.show(None, i / 60)  # half a second without new pictures (another window in front)
            continue
        reel.show(np.full((360, 640, 3), 235 if i >= 120 else 16, np.uint8), i / 60 + r.uniform(-0.004, 0.004))
    t = np.arange(F.RATE // 100) / F.RATE
    for k in range(300):
        if 50 <= k < 80:
            continue  # a hole
        tone = np.sin(2 * np.pi * 1000 * (t + k / 100)) * (k >= 200)
        reel.sound(np.stack([tone, 0.5 * tone], 1).astype(np.float32), k / 100)
    reel.close()
    path = F.settle(tmp_path / F.PART, "a night")
    assert path.name == "a night.mp4" and not (tmp_path / F.PART).exists()
    with av.open(str(path)) as box:
        assert {s.type for s in box.streams} == {"video", "audio"} and box.streams.video[0].codec_context.name == "h264"
        light = [f.to_ndarray(format="gray").mean() for f in box.decode(video=0)]
        times = None
    with av.open(str(path)) as box:
        times = [float(f.pts * f.time_base) for f in box.decode(video=0)]
    with av.open(str(path)) as box:
        fr = [(float(f.pts * f.time_base), f.to_ndarray()) for f in box.decode(audio=0)]
    assert abs(len(light) - 180) <= 2 and np.allclose(np.diff(times[1:]), 1 / 60, atol=1e-3)  # (the sound codec starts 21 ms early)
    white = times[int(np.argmax(np.array(light) > 128))]
    loud = next(t0 + int(np.argmax(np.abs(x[0]) > 0.3)) / F.RATE for t0, x in fr if np.abs(x[0]).max() > 0.3)
    assert abs(white - 2.0) < 0.03 and abs(loud - 2.0) < 0.03
    left, right = (np.sqrt(np.mean(np.concatenate([x[c] for t0, x in fr if t0 > 2.2]) ** 2)) for c in (0, 1))
    assert right / left == pytest.approx(0.5, abs=0.05)


def test_the_keys_in_use_light_up_and_leave_no_trace() -> None:
    log = F.KeyLog()
    log.note(frozenset({"S", "LMB"}), 1.0)
    log.note(frozenset({"LMB"}), 1.004)
    assert log.lit(1.01) == {"S", "LMB"} and log.lit(1.2) == {"LMB"}  # a tap of 4 ms is still seen
    for size in ((1920, 1080), (1280, 720)):
        board, img = F.Keyboard(size), np.random.default_rng(0).integers(0, 255, (size[1], size[0], 3), np.uint8)
        clean = img.copy()
        was = board.draw(img, frozenset({"W", "RMB"}))
        ys, xs = np.nonzero((img != clean).any(2))
        assert xs.max() < 0.25 * size[0] and ys.min() > 0.55 * size[1] and ys.max() < 0.835 * size[1]  # bottom left, clear of the power meter
        spot = img[board.y:, board.x:]
        assert (board.off[1][: board.u // 5] == 1.0).all() and (board.off[1][board.box["W"][0], : board.u] == 1.0).all()  # nothing behind the keys
        warm = {k: float((spot[b][:, :, 2].astype(int) - spot[b][:, :, 0]).mean()) for k, b in board.box.items()}
        assert {k for k, v in warm.items() if v > 100} == {"W", "RMB"}
        board.undo(img, was)
        assert (img == clean).all()


def test_the_pointer_is_drawn_where_it_is_and_leaves_no_trace() -> None:
    log, size, rect = F.KeyLog(), (1280, 720), (100, 50, 640, 360)
    for k in range(40):  # it stays, then crosses half of the window in 40 ms
        log.way.append((5.0 + 0.004 * k, 200 + 32 * max(0, k - 30), 150))
    assert log.pointer(5.11, rect, size)[-1] == (200, 200)
    way = log.pointer(5.156, rect, size)
    assert way[-1] == (200 + 64 * 9, 200) and way[0] == (200, 200)
    assert log.pointer(9.0, rect, size) == [] and log.pointer(5.156, (0, 0, 300, 300), size) == []  # nothing known of then; outside the game
    img = np.full((720, 1280, 3), 90, np.uint8)
    clean, hand = img.copy(), F.Pointer(size)
    under = hand.draw(img, way, frozenset({"LMB"}))
    ys, xs = np.nonzero((img != clean).any(2))
    assert img[210, way[-1][0] + 4].min() > 200 and 190 < xs.min() < 202 and way[-1][0] + 15 < xs.max() < way[-1][0] + 40  # an arrow, its way, a ring
    hand.undo(img, under)
    assert (img == clean).all()
    for spot in ((0, 0), (1279, 719), (-300, 40)):  # at the edges and beyond
        hand.undo(img, hand.draw(img, [spot, spot], frozenset({"RMB"})))
        assert (img == clean).all()
    assert hand.draw(img, []) is None


def _stand_ins(monkeypatch, script):
    """The game, its window and its sound; the rest is what runs. script: (until second, Seen)."""
    import collections
    import ctypes

    from ucnrl.bridge import capture, collect, process_audio, ucn_memory

    t0 = time.perf_counter()

    class Watch:
        volume, error = None, ""
        seen = property(lambda self: next(s for end, s in script if time.perf_counter() - t0 < end))
        start = stop = lambda self: None

    class Cap:
        fresh, present_t = True, 0.0

        def grab_1280x720(self, rect):
            time.sleep(0.015)
            return np.full((720, 1280, 3), 90, np.uint8)

        close = lambda self: None  # noqa: E731

    class Ears:
        error = None

        def __init__(self, pid, sink):
            self.sink = sink

        def start(self):
            self.sink(np.full((4800, 2), 0.1, np.float32), time.perf_counter(), False)

        stop = lambda self: None  # noqa: E731

    window = collections.namedtuple("W", "hwnd content_rect")(7, (0, 0, 1280, 720))
    monkeypatch.setattr(F, "Watcher", Watch)
    monkeypatch.setattr(capture, "create_capturer", lambda *a: Cap())
    monkeypatch.setattr(capture, "find_ucn_window", lambda: window)
    monkeypatch.setattr(capture, "window_info", lambda *a: window)
    monkeypatch.setattr(collect, "idle_seconds", lambda: 0.0)
    monkeypatch.setattr(collect, "put_back", lambda: None)
    monkeypatch.setattr(process_audio, "ProcessAudioCapture", Ears)
    monkeypatch.setattr(ucn_memory, "find_game_pid", lambda *a: 1)
    monkeypatch.setattr(ctypes.windll.user32, "GetForegroundWindow", lambda: 7)


def _names(done):
    return [p.name.split(" - ", 1)[1] for p in done]


FOXY = {"cschar 4": 20}


def test_a_whole_session_makes_one_file_per_night(tmp_path, monkeypatch) -> None:
    N = lambda c, scare=0: F.Seen("night", c, scare, FOXY)  # noqa: E731
    _stand_ins(monkeypatch, [(0.3, F.Seen("closed")), (0.9, F.Seen("menu")), (1.6, N(5.0)), (1.8, N(6.0, 37)), (2.2, F.Seen("game over")),
                             (2.6, F.Seen("menu")), (3.1, N(1.0)), (9e9, F.Seen("closed"))])
    done = F.film(tmp_path, height=720, codec="libx264", nights=2, say=lambda *a: None)
    assert _names(done) == ["1 characters, AI 20 - killed by Foxy at 0m06s.mp4", "1 characters, AI 20 - left at 0m01s.mp4"]
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(p.name for p in done)


def test_until_a_night_is_won_only_that_one_is_kept(tmp_path, monkeypatch) -> None:
    N = lambda c, scare=0: F.Seen("night", c, scare, FOXY)  # noqa: E731
    _stand_ins(monkeypatch, [(0.6, F.Seen("menu")), (1.2, N(5.0)), (1.4, N(6.0, 37)), (1.7, F.Seen("game over")), (2.1, F.Seen("menu")),
                             (2.7, N(269.0)), (2.9, N(270.0, 100)), (3.2, F.Seen("other")), (9e9, F.Seen("menu"))])
    done = F.film(tmp_path, height=720, codec="libx264", nights=5, say=lambda *a: None, until_win=True)
    assert _names(done) == ["1 characters, AI 20 - won.mp4"] and [p.name for p in tmp_path.iterdir()] == [done[0].name]


@pytest.mark.parametrize("stops_at", [2.35, 1.5])
def test_the_bots_nights_are_filmed_from_its_first_start_to_its_last_end(tmp_path, monkeypatch, stops_at) -> None:
    """It finds a night running, leaves it, plays one and is done; or somebody presses F8 in the middle of it."""
    from ucnrl.bridge import collect

    N = lambda c, scare=0: F.Seen("night", c, scare, FOXY)  # noqa: E731
    _stand_ins(monkeypatch, [(0.4, N(100.0)), (1.0, F.Seen("menu")), (1.9, N(50.0)), (2.1, N(51.0, 28)), (9e9, F.Seen("game over"))])
    monkeypatch.setattr(F, "AFTER_S", 0.8)
    t0, got = time.perf_counter(), {}

    def play(nights, rosters, out, record, insist, ready, halt, unlocked, **best):
        got.update(best, nights=nights, rosters=rosters, record=record)
        time.sleep(0.6)
        ready.set()
        while time.perf_counter() - t0 < stops_at and not halt.is_set():
            time.sleep(0.01)

    monkeypatch.setattr(collect, "collect", play)
    done = F.film(tmp_path, height=720, codec="libx264", nights=1, say=lambda *a: None, bot=F.Bot(1, "20, r15@10", tmp_path / "data"))
    assert _names(done) == ["1 characters, AI 20 - " + ("killed by Ballora at 0m51s.mp4" if stops_at > 2 else "left at 0m50s.mp4")]
    assert got["nights"] == 1 and got["rosters"] == ["20", " r15@10"] and got["state"] == "senses" and not got["record"]


def test_the_unlocked_game_with_everybody_at_one_level_gets_its_own_players() -> None:
    from ucnrl.bridge.collect import BEST, BEST_ALL, best_for

    assert all(best_for(r, unlocked=True) is BEST_ALL for r in (["70"], ["50", "77"], ["5"], ["1", "77"], ["20"]))
    assert BEST_ALL["eyes"].endswith("fused_v1.pt") and best_for(["20"]) is BEST and best_for(["70", "r15@60"], unlocked=True) is BEST


def test_the_bots_quiet_game_is_turned_up_without_cutting_its_screams() -> None:
    x = np.array([[0.005, -0.005], [0.13, -0.13]], np.float32)
    assert F.louder(x, None) is x and F.louder(x, 1.0) is x and F.louder(x, 0.0) is x  # muted: nothing to turn up
    y = F.louder(x, 0.05)
    assert y[0] == pytest.approx([0.05, -0.05]) and 0.9 < y[1, 0] < 1.0 and y[1, 1] == -y[1, 0]


def test_the_bot_puts_the_window_and_the_volume_back_however_it_ends(tmp_path, monkeypatch) -> None:
    import threading

    from ucnrl.bridge import collect as C

    log, halt, sound = [], threading.Event(), [0.8]

    class Driver(C.Driver):
        def __init__(self, halt, unlocked):
            self.halt = halt

        def open_game(self, away_s):
            log.append(("open", away_s))

        def resize(self, width):
            log.append(("width", width))
            return 2560

        def leave_night(self):
            assert C.BEFORE.exists()
            halt.set()  # somebody presses Ctrl+C while a night is being left
            self.guard()

    monkeypatch.setattr(C, "Driver", Driver)
    monkeypatch.setattr(C, "find_game_pid", lambda: 1)
    monkeypatch.setattr(C, "BEFORE", tmp_path / "before.json")
    monkeypatch.setattr(C, "game_volume", lambda pid: sound[0])
    monkeypatch.setattr(C, "set_game_volume", lambda pid, v: log.append(("volume", v)))
    monkeypatch.setattr(C.subprocess, "Popen", lambda *a, **k: pytest.fail("the player must not start any more"))
    play = lambda: C.collect(1, ["20"], out=tmp_path, insist=True, halt=halt, record=False, **C.BEST)  # noqa: E731
    play()
    assert log == [("open", 0.0), ("width", 1280), ("volume", C.VOLUME), ("volume", 0.8), ("width", 2560)] and not C.BEFORE.exists()
    # one that was killed left its own settings behind: the next one still puts back what was there before the two of them
    C.BEFORE.write_text('{"width": 1920, "volume": 1.0}')
    log.clear()
    halt.clear()
    sound[0] = C.VOLUME
    play()
    assert log[-2:] == [("volume", 1.0), ("width", 1920)] and not C.BEFORE.exists()


def test_a_game_that_is_still_starting_is_found(monkeypatch) -> None:
    """The first films with the bot stayed empty: the game was attached to in the moment its process began, when Windows didn't list its module
    yet, and was never looked for again."""
    from ucnrl.bridge import ucn_memory as M

    BASE, APP, FRAME, RH = 0x400000, 0x500000, 0x600000, 0x700000
    words = {BASE + M.APP_PTR_RVA: APP, APP + M.APP_FRAME_OFF: FRAME, FRAME + M.FRAME_RH_OFF: RH, RH + M.RH_APP_OFF: APP}
    age = [0]  # 0: just begun, 1: its module is there, 2: its first screen too

    class Mem:
        def __init__(self, pid):
            self.pid = pid

        alive = lambda self: True  # noqa: E731
        close = lambda self: None  # noqa: E731
        module_base = lambda self, name: BASE if age[0] >= 1 else None  # noqa: E731
        u32 = lambda self, addr: words.get(addr, 0) if age[0] >= 2 else 0  # noqa: E731

    monkeypatch.setattr(M, "ProcessMemory", Mem)
    monkeypatch.setattr(M, "find_game", lambda *a: (1, M.GAME_EXE))
    reader = M.UCNMemoryReader(active_names=())
    assert reader.attach(scan_fallback=False)
    for age[0], want in ((0, None), (1, None), (2, RH)):
        assert reader.runheader() == want
