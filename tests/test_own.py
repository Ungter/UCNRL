"""What the player knows of himself without the game's memory (ucnrl/bridge/own.py)."""

from __future__ import annotations

import collections
import time

import numpy as np

from ucnrl.bridge import own
from ucnrl.bridge.own import CAMS, CLOSED, DOWN, FALLING, OPEN, RISING, UP, Body, OwnReader, Whereabouts, differences
from ucnrl.bridge.ucn_state import decode_state
from ucnrl.perception.body import OUT, answers
from ucnrl.perception.hud import SPLITS, NightTime
from ucnrl.sim.constants import MACT_CAM_2, MACT_CAM_7, MON_FLIP_FRAMES


def _run(b: Body, loops: int, at: dict) -> None:
    for k in range(loops):
        b.step(at.get(k, ()))


def _tap(key: str) -> dict:
    return {0: [("key", key, True)], 1: [("key", key, False)]}


def test_doors_and_the_screen_take_their_time() -> None:
    b = Body(70)
    _run(b, 22, _tap("A"))
    assert b.doors["A"][0] == own.CLOSING and b.usage == 2  # (the fan is on when the night begins)
    b.step()
    assert b.doors["A"][0] == CLOSED
    _run(b, 5, _tap("S"))
    assert b.screen == RISING
    _run(b, MON_FLIP_FRAMES - 5, {})
    b.step()
    assert b.was_up or b.screen == UP
    _run(b, 2, {})
    assert b.screen == FALLING  # Phantom BB takes it down in the next loop, at 50 and more


def test_the_lock_follows_from_the_time_and_s_does_nothing_in_it() -> None:
    b = Body(70)
    _run(b, 299, {})
    assert not b.locked(300) and b.locked(302) and b.locked(1299) and not b.locked(1301)
    _run(b, 10, {})
    _run(b, 5, _tap("S"))
    assert b.screen == DOWN


def test_clicks_do_what_lies_under_the_pointer_and_only_on_the_raised_screen() -> None:
    b = Body(20)
    b.air = 300.0
    b.step([("move", 1700, 915), ("click",)])
    assert b.air < 301 and b.reset_at == 0
    _run(b, 60, _tap("S"))
    assert b.screen == UP
    assert b.step([("click",)]) == ["reset"] and b.air >= 499
    b.step([("move", *CAMS[7]), ("click",)])
    assert b.cam == 7
    b.coins = 12
    at = 1202 - own.cam_pan(b.loop + 1)
    assert b.step([("move", at + 90, 744), ("click",)]) == [] and b.coins == 12  # beside it
    assert b.step([("move", at, 744), ("click",)]) == ["bought"] and b.coins == 2 and b.coin == 1
    # in the first raised loop the shop still lies where the office's pan puts it
    b = Body(20)
    b.pan, b.cam, b.coins = 500.0, 7, 12
    _run(b, 14, {0: [("key", "S", True)], 1: [("key", "S", False)]})
    while not b.was_up:
        b.step()
    assert b.step([("move", 702, 744), ("click",)]) == ["bought"]


def _seen(**say) -> dict:
    out = {k: (0.0, 0.0) for k in OUT}
    out.update({k: (float(v), 0.99) for k, v in say.items()})
    return out


def test_a_press_that_the_game_did_not_take_is_put_right_by_the_pictures() -> None:
    b = Body(20)
    _run(b, 100, _tap("D"))
    assert b.doors["D"][0] == CLOSED and b.usage == 2
    fixed = []
    for _ in range(12):
        b.step()
        fixed += b.look(b.loop - 3, _seen(usage=1, noise=b.noise()), clear=True)
    assert len(fixed) == 1 and b.doors["D"][0] == OPEN and b.usage == 1
    for _ in range(12):  # what a scare covers says nothing
        b.step()
        assert not b.look(b.loop - 3, _seen(usage=3), clear=False)
    b.scared = b.loop - 20  # (Phantom BB, whom the eyes often miss)
    for _ in range(12):
        b.step()
        assert not b.look(b.loop - 3, _seen(usage=3), clear=True)


def test_nightmarionne_stands_where_the_pointer_lay_when_he_began_to_show() -> None:
    him = Whereabouts()
    second, fourth = [False, True, False, False], [False, False, False, True]
    for k in range(9):
        him.step(second, 15)
        him.see(0.0 if k < 5 else 15 * (k - 4) / 255.0)  # the eyes are some loops late
    for k in range(6):
        him.step(second, 15)
        him.see((k + 5) * 15 / 255.0)
    assert him.odds[2] == max(him.odds[1:]) and him.risk[2] > 10 * max(him.risk[z] for z in (1, 3, 4))
    for k in range(40):  # nobody sees him behind a scare, but he is still there, and the pointer lies on another of his places now
        him.step(fourth if k < 10 else [False] * 4, 15)
    assert him.odds[2] == max(him.odds[1:]) and him.risk[2] == max(him.risk.values())
    before = him.odds[2]
    for _ in range(60):  # whoever looks for long knows more
        him.see(float(np.interp(him.shows[2] / 255.0, him.SHOW, him.SEEN)))
    assert him.odds[2] > 1.2 * before


def test_eyes_that_are_wrong_for_a_while_rule_no_place_out() -> None:
    him = Whereabouts()
    for k in range(70):  # something that looks like him, where the pointer lay on his fourth place
        him.step([False, False, False, k < 7], 15)
        him.see(0.2)
    assert him.odds[4] == max(him.odds[1:]) and min(him.odds) > 0.05


def test_the_picture_settles_between_two_places_that_fill_up_alike() -> None:
    w = Whereabouts()
    for _ in range(40):
        w.step([False, True, False, True], 5)
        w.see(0.8)
    assert w.place == 0 and abs(w.odds[2] - w.odds[4]) < 0.05
    w.shown(4)
    w.shown(4)
    assert w.place == 4 and w.odds[4] > 0.9 and min(w.odds) > 0.0  # (never ruled out: one wrong picture can be taken back)
    w.shown(2)
    w.shown(2)
    w.shown(2)
    assert w.place == 2


def test_one_look_without_him_does_not_mean_that_he_has_faded() -> None:
    him = Whereabouts()
    for _ in range(12):
        him.step([False, True, False, False], 15)
    him.see(0.0)
    assert him.most[2] > 170
    for _ in range(him.LOOKS):
        him.step([False] * 4, 15)
        him.see(0.0)
    assert him.most[2] <= 90


def test_the_hand_keeps_off_what_may_be_its_death() -> None:
    b = Body(70)
    b.pan = 540.0
    assert b.deadly() == (False, [])
    b.him.least[2] = b.him.most[2] = 200.0  # his second place: Helpy sits there
    assert b.deadly()[0] and MACT_CAM_7 not in b.deadly()[1]
    b.him.least[2] = b.him.most[2] = 0.0
    b.him.least[4] = b.him.most[4] = 200.0
    assert b.deadly()[0]  # ... and the way to him leads over the fourth
    b.him.least[4] = b.him.most[4] = 0.0
    b.him.least[3] = b.him.most[3] = 200.0
    helpy, buttons = b.deadly()
    assert not helpy and MACT_CAM_2 in buttons and MACT_CAM_7 in buttons
    b.him.odds[3] = 0.0  # unless he is known to be elsewhere
    assert b.deadly() == (False, [])


def test_whoever_would_have_killed_by_now_is_not_there() -> None:
    him = Whereabouts()
    for _ in range(26):
        him.step([True, False, False, False], 15)
    assert him.odds[1] < 0.03 and him.place == 0
    for _ in range(600):  # and while nothing shows he goes to and fro
        him.step([False] * 4, 15)
        him.see(0.0)
    assert abs(him.odds[1] - 1 / 6) < 0.03 and abs(sum(him.odds) - 1.0) < 1e-6


def test_a_view_that_has_drifted_comes_back() -> None:
    b = Body(20)
    _run(b, 80, {60: [("move", 1500, 500)], 75: [("move", 960, 500)]})
    was = b.pan
    assert was > 100
    for k in range(405):
        b.step()
        b.look(b.loop - 3, _seen(pan=was - 40), clear=True)
        assert k > 380 or b.pan == was  # not at once: the network is wrong more often than the reckoning
    assert abs(b.pan - (was - 40)) < 2
    b.step([("move", 1902, 60)])
    for _ in range(30):  # at the right end the picture is read a little short of it
        b.step()
        b.look(b.loop - 3, _seen(pan=562), clear=True)
    assert b.pan == own.SCROLL_MAX


def test_the_tenths_on_the_screen_say_when_the_night_began() -> None:
    def picture(t: int) -> np.ndarray:
        return np.concatenate([np.where(np.arange(n) == v, 20.0, 0.0) for n, v in zip(SPLITS, (50, 0, 60, t // 600, t // 100 % 6, t // 10 % 10, t % 10))])

    c, began = NightTime(), 1000.0
    for loop in range(400, 700, 2):  # it is found in the middle of a night, too; half of the pictures are missed
        c.update(picture((loop - 1) // 6), began + loop / 60.0)
    assert len(c.marks) > 20 and abs(c.begin - began) < 0.02
    for loop in range(1, 120):  # and the next night starts over
        c.update(picture(max(0, loop - 1) // 6), began + 60.0 + loop / 60.0)
    assert abs(c.begin - began - 60.0) < 0.01


def test_pictures_that_come_late_do_not_put_the_nights_beginning_off() -> None:
    def picture(t: int) -> np.ndarray:
        return np.concatenate([np.where(np.arange(n) == v, 20.0, 0.0) for n, v in zip(SPLITS, (50, 0, 60, t // 600, t // 100 % 6, t // 10 % 10, t % 10))])

    for share in (0.0, 0.6, 0.85):  # of the pictures, a quarter of a loop late
        c, rng = NightTime(), np.random.default_rng(3)
        for loop in range(100, 1300):
            c.update(picture((loop - 1) // 6), 1000.0 + (loop + 0.3 * (rng.random() < share)) / 60.0)
        assert abs(c.begin - 1000.0) * 60.0 < 0.05, share
    c.marks[-4:] = [1000.0 - 0.9 / 60.0] * 4  # the game was a loop ahead for a moment
    assert abs(c.begin - 1000.0) * 60.0 < 0.05


def test_a_misread_clock_does_not_begin_another_night() -> None:
    def picture(t: int) -> np.ndarray:
        return np.concatenate([np.where(np.arange(n) == v, 20.0, 0.0) for n, v in zip(SPLITS, (50, 0, 60, t // 600, t // 100 % 6, t // 10 % 10, t % 10))])

    c, began = NightTime(), 1000.0
    for loop in range(10200, 10620):
        c.update(picture((loop - 1) // 6), began + loop / 60.0)
    assert abs(c.begin - began) < 0.02
    for wrong in (-1200, -900):  # 2:57 read as 0:57 for five seconds; or something else for two
        for loop in range(10620, 10620 + (300 if wrong == -1200 else 120)):
            c.update(picture((loop - 1) // 6 + wrong), began + loop / 60.0)
            assert abs(c.begin - began) < 0.02
    began += 200.0  # whoever has died waits longer than that for the next night
    for loop in range(1, 60):
        c.update(picture((loop - 1) // 6), began + loop / 60.0)
    assert abs(c.begin - began) < 0.02


class _Eyes:
    def __init__(self) -> None:
        self.night, self.own, self.button, self.office = (0.0, 0, 0.0), (0.0, _seen(), False), None, 0
        self.pan, self.sign, self.face, self.digits = (-1.0, 0.0, 0.0), 0, 0, 255.0


def test_the_reader_plays_a_night_without_the_games_memory() -> None:
    eyes = _Eyes()
    r = OwnReader(eyes, 70, lambda: (100, 50, 1280, 720))
    assert not r.snapshot().in_night and r.loop_count() is None
    now = time.perf_counter()
    eyes.night = (now - 1.0, 5, now)
    s = r.snapshot()
    assert s.in_night and abs(s.loop - 60) <= 1
    r.sent("key", "A", True)
    r.sent("move", 100 + 1000, 50 + 300)
    time.sleep(0.05)
    eyes.night = (now - 1.0, 5, time.perf_counter())
    s = r.snapshot()
    st = decode_state(s, None, now=time.perf_counter())
    assert r.body.doors["A"][0] == own.CLOSING and abs(r.body.x - 1500) < 2 and st.in_night and st.fan and not st.mon_up
    assert not differences(s, s)
    r.body.doors["A"] = [OPEN, 0]
    assert differences(s, r.snapshot())["left door status"] == (1, 0)  # (the game counts a door as shut from the press on)


def test_an_ad_over_the_clock_does_not_end_the_night() -> None:
    eyes = _Eyes()
    r = OwnReader(eyes, 70, lambda: (0, 0, 1280, 720))
    now = time.perf_counter()
    for marks, unseen, goes_on in ((90, 5.2, True), (90, 9.0, False), (5, 2.0, False)):
        eyes.night = (now - 200.0, marks, now - unseen)
        assert r.snapshot().in_night == goes_on


def test_nothing_is_pressed_behind_a_death() -> None:
    eyes = _Eyes()
    r = OwnReader(eyes, 70, lambda: (0, 0, 1280, 720))
    now = time.perf_counter()
    for loop, unseen, quiet in ((500, 0.5, False), (500, 2.5, True), (12100, 4.0, False), (12100 + 270, 5.4, True), (12100 + 270, 1.9, False), (14700 + 130, 2.5, False), (14700 + 180, 3.2, True)):  # (an ad comes at 12000, Funtime Chica at 14700)
        eyes.night = (now - loop / 60.0, 90, now - unseen)
        assert r.quiet() == quiet, (loop, unseen)
    eyes.night, r.over = (now - 12100 / 60.0, 90, now - 0.1), lambda: True  # whoever starts the nights says so
    assert r.quiet()


def test_the_night_behind_a_death_is_joined_early() -> None:
    def picture(t: int) -> np.ndarray:
        return np.concatenate([np.where(np.arange(n) == v, 20.0, 0.0) for n, v in zip(SPLITS, (50, 0, 60, t // 600, t // 100 % 6, t // 10 % 10, t % 10))])

    c, began = NightTime(), 1000.0
    for loop in range(1, 2400):
        c.update(picture((loop - 1) // 6), began + loop / 60.0)
    began += 2400 / 60.0 + 5.0  # dead, and five seconds later the next night
    for loop in range(16, 100):
        c.update(picture((loop - 1) // 6), began + loop / 60.0)
        if abs(c.begin - began) < 0.05:
            break
    assert loop < 38


def test_no_input_goes_out_in_the_moment_in_which_the_game_reads(monkeypatch) -> None:
    eyes, now = _Eyes(), [500.0]
    monkeypatch.setattr(own.time, "perf_counter", lambda: now[0])
    monkeypatch.setattr(own.time, "sleep", lambda s: now.__setitem__(0, now[0] + s))
    r = OwnReader(eyes, 70, lambda: (0, 0, 1280, 720))
    r.steady()
    assert now[0] == 500.0  # (no night)
    for k in range(40):
        now[0] = 500.0 + k * 0.0007
        eyes.night = (490.0, 9, now[0])
        was = now[0]
        r.steady()
        assert 0.23 < ((now[0] - 490.0) * 60.0 + own.READS) % 1.0 < 0.85 and now[0] - was < 0.0075


def test_the_first_s_behind_a_lock_waits_one_loop(monkeypatch) -> None:
    """The lock ends in its loop or in the one before, and nobody can say which (13 recorded nights)."""
    eyes, now = _Eyes(), [500.0]
    monkeypatch.setattr(own.time, "perf_counter", lambda: now[0])
    monkeypatch.setattr(own.time, "sleep", lambda s: now.__setitem__(0, now[0] + s))
    r = OwnReader(eyes, 70, lambda: (0, 0, 1280, 720))
    begin, free = 400.0, next(k for k in range(400, 1400) if not r.body.locked(k))
    for key, reads, waits in (("S", free, True), ("S", free + 1, False), ("S", free - 1, False), ("A", free, False)):
        now[0] = begin + (reads - 1 + 0.5 - own.READS) / 60.0
        eyes.night, was = (begin, 90, now[0]), now[0]
        r.steady(key)
        assert (now[0] - was > 0.016) == waits, (key, reads - free)


def test_no_raise_comes_up_on_a_half_second(monkeypatch) -> None:
    eyes, now = _Eyes(), [500.0]
    monkeypatch.setattr(own.time, "perf_counter", lambda: now[0])
    monkeypatch.setattr(own.time, "sleep", lambda s: now.__setitem__(0, now[0] + s))

    def read(ai: int, reads: int, screen: int = own.DOWN, flip: int = 0, key: str = "S") -> int:
        """-> the loop in which the game reads a key that was to go out for the loop ``reads``."""
        r = OwnReader(eyes, ai, lambda: (0, 0, 1280, 720))
        r.body.screen, r.body.flip, r.body.loop = screen, flip, reads - 1
        now[0] = 400.0 + (reads - 1 + 0.5 - own.READS) / 60.0
        eyes.night = (400.0, 90, now[0])
        r.steady(key)
        return int((now[0] - 400.0) * 60.0 + own.READS + 1e-6) + 1

    assert read(55, 1278) == 1279 and read(55, 1277) == 1277 and read(55, 1279) == 1279  # up at 1291: loops are counted from 1, so that is the half second
    assert read(77, 1548, own.FALLING, 1) == 1549 and read(77, 1548, own.FALLING, 5) == 1548 and read(77, 1548, own.UP) == 1548
    assert read(65, 4997) == 4999  # first the lock, then the half second

    def behind(ai: int, lies: int) -> int:
        """-> how long an S for a half second waits when the screen has been down for so many loops: Golden Freddy may be there."""
        r, reads = OwnReader(eyes, ai, lambda: (0, 0, 1280, 720)), 1518 if ai == 77 else 1278
        r.body.loop, r.body.lowered_at = reads - 1, reads - lies - own.RISES
        now[0] = 400.0 + (reads - 1 + 0.5 - own.READS) / 60.0
        eyes.night = (400.0, 90, now[0])
        r.steady("S")
        return int((now[0] - 400.0) * 60.0 + own.READS + 1e-6) + 1 - reads

    assert behind(77, 1) == 0 and behind(77, 4) == 1  # the third loop is his (25.3 and 27.2 s at 77, session 123)
    assert behind(55, 1) == behind(55, 20) == 1 and behind(55, 23) == 0 and behind(55, 26) == 1
    assert read(20, 1278) == 1278 and read(55, 1278, key="A") == 1278 and read(55, 198) == 198


def test_whoever_hears_bonnet_knows_where_to_click_him() -> None:
    from ucnrl.bridge.cues import memory_targets

    eyes = _Eyes()
    r = OwnReader(eyes, 20, lambda: (0, 0, 1280, 720))
    now = time.perf_counter()
    eyes.night = (now - 2.0, 9, now)
    r.snapshot()
    b, heard = r.body, np.zeros(148)
    b.pan = 520.0
    for loop, there in ((3290, True), (3290 + 100, True), (3245, False)):  # he comes at loop 3242 (recorded: 3242 and 3243) at x 2800 and walks 10 px a loop
        b.loop, heard[108] = loop, 1.0
        s = r.notice(np.zeros(148), heard, False, 0, 100.0)
        at = memory_targets(s, decode_state(s)).get("BONNET_CENTER")
        assert (at is not None) == there  # (in his first loops he is still beyond the edge)
        if there:
            assert abs(at[0] * 1.5 - (2800 - 10 * (loop - 3242) + 58 - 25 - 520)) < 25 and abs(at[1] * 1.5 - 782) < 2
    heard[108], b.loop, seen = 0.0, 3290, np.zeros(148)
    s = r.notice(seen, heard, False, 0, 100.0)
    assert "BONNET_CENTER" not in memory_targets(s, decode_state(s))
    seen[108] = 1.0  # nobody heard him, but he is seen
    s = r.notice(seen, heard, False, 0, 100.0)
    assert "BONNET_CENTER" in memory_targets(s, decode_state(s))


def test_the_pointer_on_the_monitors_bar_raises_the_screen_like_s() -> None:
    b = Body(20)
    _run(b, 60, {30: [("move", 1246, 1035)]})
    assert b.screen == UP and b.raised_at == 31  # once per visit: it stays up while the pointer lies there
    b.step([("move", 850, 950)])
    b.step([("move", 1246, 1035)])
    assert b.screen == FALLING
    b = Body(20)
    _run(b, 60, {30: [("move", 850, 950)]})  # (above the mask bar)
    assert b.screen == DOWN


def test_only_the_red_triangles_undo_a_reset() -> None:
    from ucnrl.perception.sign import TRIANGLES, bad_air

    b = Body(45)
    b.air = 160.0
    _run(b, 60, _tap("S"))
    b.step([("move", 1700, 915), ("click",)])
    _run(b, 60, {0: [("key", "S", True)], 1: [("key", "S", False)]})
    assert b.screen == DOWN and b.air > 480

    def look(loops, warn):
        for k in range(loops):
            b.step()
            b.look(b.loop - 3, _seen(warn=int(warn(k))), clear=True)

    look(300, lambda k: k % 100 in (5, 6))  # a wrong picture now and then, and none of them says nothing
    assert b.air > 400
    look(60, lambda k: k % 20 < 10)
    assert 0.0 < b.air <= 195.0  # what it would be had that click done nothing
    b.air = 60.0
    look(400, lambda k: False)
    assert b.air <= 0.0
    img = np.full((720, 1280, 3), 20, np.uint8)
    assert not bad_air(img)
    for x, y in TRIANGLES:
        img[y - 6:y + 6, x - 6:x + 6] = (10, 15, 180)
    assert bad_air(img)
    img[:, 900:] = 20
    assert not bad_air(img)  # one of them alone is something else
    img[:] = (10, 15, 180)
    assert not bad_air(img)


def test_a_picture_that_stays_dark_undoes_a_reset() -> None:
    from ucnrl.perception.sign import digits

    def left(bright) -> float:
        b = Body(77)
        for _ in range(60):
            b.step()
        b.air, b.air_was, b.reset_at = 490.0, (b.loop, 58.0), b.loop
        for k in range(200):
            b.step()
            b.dark_air(b.loop - 2, bright(k))
        return b.air

    assert left(lambda k: 10.0) < 35.0  # 58 then, a sixth less a loop since
    assert left(lambda k: 200.0 if k % 130 == 100 else 10.0) > 400.0  # one bright picture, and it starts over
    assert left(lambda k: 200.0) > 400.0
    img = np.zeros((720, 1280, 3), np.uint8)
    img[600:630, 40:80] = 250
    assert digits(img) > 200 and digits(img // 20) < 25


def test_a_black_picture_moves_nothing() -> None:
    for air, moves in ((300.0, True), (19.0, False), (0.0, False)):
        b = Body(77)
        for _ in range(100):
            b.step()
        b.air, b.pan = air, 560.0
        b.past = collections.deque(((*p[:5], 560.0, p[6]) for p in b.past), maxlen=b.past.maxlen)
        said = []
        for _ in range(12):
            b.step()
            b.pan = 560.0 if not said else b.pan
            said += [x for x in [b.measured(b.loop - 2, 500.0, 1.0)] if x]
        assert bool(said) == moves, air
    b.air = 11.0
    assert b.black


def test_an_empty_music_box_and_a_refused_mask_tell_of_the_air() -> None:
    b = Body(60)
    _run(b, 60, {})
    b.air, b.box_out = 67.0, True
    for _ in range(40):
        b.step()
    assert abs(b.air - (67.0 - 40.0 - 40.0 / 6.0)) < 1.5  # (#363: one a loop on top of one in six)
    b.box_out = False
    b.step([("move", 850, 1030)])
    b.step([("move", 980, 264)])
    for _ in range(40):  # by the reckoning the mask is on now, in the picture it isn't
        b.step()
        b.look(b.loop - 2, _seen(mask=0), clear=True)
    assert b.mask == OPEN and b.air == 0.0
    b.step([("move", 850, 1030)])
    assert b.mask == OPEN


def test_a_click_on_the_desk_is_no_reset() -> None:
    """The MUTE CALL button may lie where Reset Ventilation is on the raised screen."""
    b = Body(20)
    for _ in range(900):
        b.step()
    air = b.air
    b.move((own.RESET[0] + own.RESET[2]) / 2, (own.RESET[1] + own.RESET[3]) / 2)
    assert b.click() is None and b.air == air


def test_only_light_that_surely_hits_a_standing_nightmare_bb_lays_him_down() -> None:
    for ai, there, pan, laid in ((20, ("nbb",), 254.0, False), (20, ("nbb",), 264.0, True), (20, (), 264.0, False), (45, (), 264.0, True)):  # (from AI 41 on he always stands)
        b = Body(ai)
        b.pan, b.there = pan, there
        b.step([("key", "Z", True)])
        assert b.laid == laid, (ai, there, pan)


def test_a_coin_count_that_lost_a_digit_is_put_right() -> None:
    r = OwnReader(_Eyes(), 45, lambda: (0, 0, 1280, 720))
    b = r.body

    def told(*reads, loop: int = 12000) -> list:
        out = []
        for k, v in enumerate(reads):
            b.loop = loop + 60 * k
            r.know((50.0, v, 60.0, 0.0), True)
            out.append(b.coins)
        return out

    b.coins, r._read = 24, 24
    assert told(4, 4, 5, 6) == [24, 24, 25, 26] and told(19, 19, loop=13000) == [26, 26]
    b.coins, r._read = 11, 11
    assert told(1, 2, loop=14000) == [11, 12]
    b.spent = 15000  # a plushie for ten
    assert told(2, 3, loop=15010) == [2, 3]
    b.coins, r._read, b.spent = 28, 28, 16000
    assert told(3, 4, loop=16010) == [23, 24]  # five are gone, and the digit too
    b.coins = r._read = 9
    assert told(4, loop=17000) == [4]  # below ten there is none to lose


def test_ten_coins_that_are_gone_were_the_death_coin() -> None:
    r = OwnReader(_Eyes(), 70, lambda: (0, 0, 1280, 720))
    r.body.loop, r.body.coins, r._read = 1400, 9, 9  # (one more than that had been missed)
    r.know((90.0, 1, 60.0, 0.0), True)
    assert r.body.coin == 0
    r.body.coins, r.body.pressed["buy"], r._read = 9, 1343, 9
    r.know((90.0, 0, 60.0, 0.0), True)
    assert r.body.coin == 1


def test_funtime_chica_covers_the_screen_only_while_her_flash_fades() -> None:
    r = OwnReader(_Eyes(), 70, lambda: (0, 0, 1280, 720))
    now = time.perf_counter()
    r.eyes.night = (now - 2.0, 9, now)
    r.snapshot()
    seen, flash = np.zeros(148), {}
    seen[97] = 1.0
    for loop in (2099, 2101, 2227, 2228, 2500):
        r.body.loop = loop
        r.notice(seen, np.zeros(148), False, 0, 100.0)
        flash[loop] = r.flash
    assert flash == {2099: False, 2101: True, 2227: True, 2228: False, 2500: False}


def test_whoever_has_been_paid_is_not_paid_again_while_the_eyes_still_see_him() -> None:
    eyes = _Eyes()
    r = OwnReader(eyes, 70, lambda: (0, 0, 1280, 720))
    now = time.perf_counter()
    eyes.night = (now - 2.0, 9, now)
    r.snapshot()
    b, seen = r.body, np.zeros(148)
    seen[90], b.coins, b.pan = 1.0, 12, 520.0
    r.notice(seen, np.zeros(148), False, 0, 100.0)
    assert r.there == ("freddy",)
    b.move(1625 + 72 - 520, 440)
    assert b.click() == "paid" and b.coins == 7
    s = r.notice(seen, np.zeros(148), False, 0, 100.0)
    assert r.there == () and s.alt("RFreddy", 0, 0) == 0 and b.click() is None and b.coins == 7
    b.loop += own.AGAIN + 1  # (it did nothing, then)
    r.notice(seen, np.zeros(148), False, 0, 100.0)
    assert r.there == ("freddy",)


def test_below_ai_50_the_fish_is_caught_or_the_monitor_is_locked() -> None:
    def night(ai: int, caught: int, until: int, shown=lambda l: True) -> Body:
        """His fish comes at loop 301; the eyes see it four loops late, and five loops after the catch (0: never) that it is gone."""
        b, n = Body(ai), 250 - 5 * ai
        for loop in range(1, until + 1):
            b.step([("key", "C", True)] if loop == caught else [])
            b.fishing((301 + 4 <= loop < (caught + 5 if caught else 301 + n + 4)) and shown(loop), True)
        return b

    b = night(20, 330, 700)
    assert not any(b.locked(x) for x in range(300, 700)) and b.visit == 630  # the clock starts anew with the catch
    b = night(20, 0, 460)
    assert not b.locked(449) and b.locked(450) and b.locked(948) and not b.locked(949)
    b = night(40, 0, 360)
    assert b.locked(350) and b.locked(1048) and not b.locked(1049)
    b = night(20, 0, 445, shown=lambda l: l < 420)  # lost from sight before the end, but nobody pressed C
    assert b.locked(460) or b.visit < 0  # (he may be gone or not; an S that is refused says so)
    b = night(20, 0, 500, shown=lambda l: False)
    assert not b.locked(480)  # below AI 30 he doesn't come on every tick, and nobody has seen him


def test_phantom_bb_takes_the_screen_down_below_ai_50_when_the_eyes_see_him() -> None:
    b = Body(20)
    b.step([("key", "S", True)])
    for _ in range(40):
        b.step()
    assert b.screen == own.UP
    b.startled(True)
    b.step()
    b.startled(True)
    assert b.screen == own.FALLING and b.loop - b.scared < 10
    for _ in range(12):
        b.step()
    assert b.screen == DOWN


def test_three_measurements_that_agree_put_the_view_right() -> None:
    b = Body(10)
    for _ in range(100):
        b.step()
    b.pan = 330.0
    for _ in range(8):
        b.step()
    assert not b.measured(b.loop - 3, 290.0, 0.01) and not b.measured(b.loop - 3, 290.0, 0.05) and not b.measured(b.loop - 2, 291.0, 0.05)
    assert b.measured(b.loop - 1, 288.0, 0.05) and b.pan == 290.0 and not b.measured(b.loop - 1, 288.0, 0.1)
    for pan in (290.0, 400.0, 290.0, 60.0, 290.0, 292.0):  # one that is far off changes nothing
        assert not b.measured(b.loop, pan, 0.1)
    assert b.pan == 290.0


def test_the_one_network_says_where_the_view_is() -> None:
    """... but only in the part of the office that it has learned."""
    for sharp, says, pan in ((False, 490.0, 540.0), (True, 490.0, 490.0), (True, 290.0, 540.0)):
        eyes = _Eyes()
        r = OwnReader(eyes, 20, lambda: (0, 0, 1280, 720))
        r.sharp, now = sharp, time.perf_counter()
        r.sent("move", 640, 300)
        eyes.night = (now - 2.0, 9, now)
        r.snapshot()
        r.body.pan = 540.0
        r.body.past = collections.deque(((*q[:5], 540.0, q[6]) for q in r.body.past), maxlen=r.body.past.maxlen)
        for k in range(6):
            time.sleep(0.02)
            now = time.perf_counter()
            eyes.night, eyes.own = (eyes.night[0], 9, now), (now - 0.02, {**_seen(), "pan": (says, 0.98 if k else 0.5)}, True)
            eyes.pan = (now - 0.02, 0.0, 0.0)
            r.snapshot()
        assert r.body.pan == pan


def test_a_view_that_never_stands_still_is_put_right_too() -> None:
    """It swings to and fro, the pictures are a loop and a half late, and the reckoning is 45 px off."""
    for lag, off in ((1.5, 45.0), (0.5, -45.0), (1.5, 0.0)):
        b, true, fixes = Body(20), {}, []
        for _ in range(60):
            b.step()
        b.pan = 300.0
        for k in range(120):
            b.step([("move", 700 if k // 12 % 2 else 1200, 300)])
            true[b.loop] = b.pan if fixes else b.pan + off
            at = b.loop - 0.5
            t = at - lag
            if k > 6 and k % 2:
                f = b.measured(at, true[int(t)] + (true[int(t) + 1] - true[int(t)]) * (t - int(t)), 0.03)
                fixes += [(k, f)] if f else []
        assert len(fixes) == (off != 0.0)
        assert not fixes or fixes[0][0] < 60


def test_a_screen_that_stands_is_not_moving_because_the_picture_says_so() -> None:
    """Plushtrap in the dark was taken for a falling screen for ten loops, and then the usage of the raised one was put down to the doors."""
    b = Body(20)
    for _ in range(100):
        b.step()
    b.screen = UP
    for _ in range(12):
        b.step()
        assert not b.look(b.loop - 2, _seen(usage=1, screen=FALLING), clear=True)
    assert b.screen == UP
    for _ in range(8):
        b.step()
        b.look(b.loop - 2, _seen(usage=1, screen=DOWN), clear=True)
    assert b.screen == DOWN
    b.doors["W"] = [CLOSED, 0]
    was = b.usage
    said = []
    for _ in range(50):
        b.step()
        said += b.look(b.loop - 2, _seen(usage=was + 1), clear=True)
    assert not said  # for a second behind that the usage says nothing about the doors


def test_a_vent_that_withered_chica_keeps_open_does_not_shut() -> None:
    b = Body(20)
    for _ in range(100):
        b.step()
    for k in range(120):  # she can't be seen behind the mask: the usage says that W did nothing
        b.step([("key", "W", True)] if k == 0 else [])
        b.look(b.loop - 2, _seen(usage=1), clear=True)
    assert b.jam == 1 and not b.shut("W") and b.fan
    b.step([("key", "W", False)])
    b.step([("key", "W", True)])
    assert not b.shut("W") and b.usage == 1
    for k in range(60):
        b.chica(k != 40, True)  # the eyes must be steady about it
        assert b.jam == 1
    b.chica(True, False)
    for _ in range(40):
        b.chica(True, True)
    assert b.jam == 2


def test_a_sign_that_the_double_click_did_not_move_is_noticed() -> None:
    from ucnrl.perception.sign import by_the_right_door

    b = Body(20)
    for _ in range(100):
        b.step()
    b.wet = 1
    said = [b.sign_seen(b.loop, v) for v in (-1, 0, -1, -1, 1, -1, -1, -1, -1, -1)]
    assert not any(said) and b.wet == 1  # one picture that shows it, and the count starts over
    assert b.sign_seen(b.loop, -1) and b.wet == 0 and not b.sign_seen(b.loop, -1)
    assert any([b.sign_seen(b.loop, 1) for _ in range(6)]) and b.wet == 1
    assert not any(b.sign_seen(b.loop, -1) for _ in range(20)) and b.wet == 1  # it was seen there: something dark lies over it
    img = np.full((720, 1280, 3), 30, np.uint8)
    img[500:660, 700:1100] = 4  # the floor
    assert by_the_right_door(img, 500.0) == -1 and by_the_right_door(img, 50.0) == 0
    img[545:630, 900:980] = (0, 170, 220)
    assert by_the_right_door(img, 500.0) == 1
    img[500:660, 700:1100] = 90  # something lies over it
    assert by_the_right_door(img, 500.0) == 0


def test_funtime_chicas_yellow_skirt_is_not_the_sign() -> None:
    for flash, side in ((True, 0), (False, 1)):  # she lies over its place by the right door on the 35 s ticks
        eyes = _Eyes()
        r = OwnReader(eyes, 70, lambda: (0, 0, 1280, 720))
        now = time.perf_counter()
        eyes.night = (now - 3.0, 9, now)
        r.sent("move", 640, 300)  # (or the view would follow the real pointer)
        r.snapshot()
        r.body.wet, r.flash, eyes.sign = 0, flash, 1
        for k in range(8):
            at = r._begin + (r.body.loop - 1) / 60.0 + k * 1e-5
            eyes.own, eyes.pan = (at, eyes.own[1], True), (at, 0.0, 0.0)
            r._look()
        assert r.body.wet == side, flash


def test_the_pan_is_measured_in_a_picture() -> None:
    from ucnrl.perception import pan

    m = pan.PanMeter()
    grey = np.clip(m.panos[0] * 25.0 + 110.0, 0, 255).astype(np.uint8)
    for p in (0, 150, 300, 480):
        a = p // pan.STEP
        img = np.repeat(grey[:, a:a + pan.SIZE[0], None], 3, axis=2)
        got, margin = m(img)
        assert abs(got - p - np.interp(p, *pan.BENT)) <= 6 and margin > pan.MARGIN  # (this picture isn't bent, the game's are)
    assert m(np.random.default_rng(1).integers(0, 255, (720, 1280, 3), dtype=np.uint8))[1] < pan.MARGIN


def test_the_lure_in_the_ducts_and_the_wet_floor_sign_are_remembered() -> None:
    from ucnrl.bridge.cues import memory_cues
    from ucnrl.bridge.ucn_state import decode_state

    b = Body(40)
    b.screen, b.was_up, b.system, b.pan = own.UP, True, 3, 480.0
    s = b.snapshot()
    assert memory_cues(s, decode_state(s)).reshape(-1)[29] == 0.0
    b.move(*own.LURES[0])
    assert b.click() == "lure"
    s = b.snapshot()
    v = memory_cues(s, decode_state(s)).reshape(-1)
    assert v[29] == 1.0 and v[28] == 0.0
    b.screen, b.was_up, b.loop = DOWN, False, 500
    b.move(own.SIGN[0][0] - 480.0, own.SIGN[0][1])
    assert b.click() is None and b.click() == "sign" and b.wet == 1


def test_a_screen_that_comes_down_by_itself_is_not_taken_for_an_open_door() -> None:
    b = Body(10)
    b.loop, b.screen, b.was_up = 400, own.UP, True
    b.doors["F"] = [own.CLOSED, 0]
    for _ in range(6):
        b.step()
    for _ in range(12):
        b.step()
        b.look(b.loop - 2, _seen(usage=1, screen=own.FALLING), clear=True)
    assert b.shut("F")


def test_helpy_is_clicked_where_he_sits_in_a_rare_office() -> None:
    b = Body(70)
    b.loop, b.pan, b.office, b.helpy = 90, 580.0, 2, True
    x, y = own.HELPY[2]
    b.move(own.HELPY[0][0] - 580, own.HELPY[0][1])
    assert b.click() is None and b.coins == 0
    b.move(x - 580, y)
    assert b.click() == "helpy" and b.coins == 1
    a = next(o for o in b.snapshot(there=("helpy",)).actives["Active 22"])
    assert (a.x, a.y) == (x, y)


def test_a_rare_office_is_told_from_the_first_pictures_only() -> None:
    from ucnrl.perception.office import SIZE, Office

    o, rng = Office(), np.random.default_rng(0)
    assert o.rare.shape == (3, SIZE[0] * SIZE[1] * 3)
    v = o.rare[1].reshape(SIZE[1], SIZE[0], 3)
    pic = np.clip(120.0 + 40.0 * v / v.std(), 0, 255).astype(np.uint8)
    noise = rng.integers(0, 255, (36, 64, 3), dtype=np.uint8)
    assert o.update(noise, 30.0) == 0 and o.update(pic, 5.0) == 0 and o.update(pic, 300.0) == 0
    assert o.update(pic, 30.0) == 2 and o.update(noise, 31.0) == 2  # it stays the same all night
    o.reset()
    assert o.now == 0


def test_the_networks_answers_are_taken_apart_by_name() -> None:
    z = np.full(sum(OUT.values()), -9.0)
    at = 0
    for k, n in OUT.items():
        z[at + (7 if k == "pan" else 1)] = 9.0
        at += n
    a = answers(z)
    assert set(a) == set(OUT) and abs(a["pan"][0] - 140.0) < 1 and all(v[0] == 1 for k, v in a.items() if k != "pan") and min(v[1] for v in a.values()) > 0.99
