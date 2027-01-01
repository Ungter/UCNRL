"""The eyes' and ears' own processes: the shared board, starting over, and leaving with the player."""

from __future__ import annotations

import time

import numpy as np

from ucnrl.perception.live import Eyes, Plushtrap, Reading, Visitor
from ucnrl.perception.outpost import ANSWERED, ASKED, COUNT, IN, OUT, READY, Outpost, answer, on_duty, told_to_start_over


def echo(board: np.ndarray, factor: float) -> None:
    have = -1.0
    board[READY] = 1
    while on_duty(board):
        if told_to_start_over(board, have):
            time.sleep(0.1)
            have = answer(board)
        board[OUT] = board[IN][0] * factor
        board[COUNT] += 1
        time.sleep(0.001)


def test_an_outpost_answers_starts_over_and_stops() -> None:
    o = Outpost(echo, 2.0)
    o.board[IN.start] = 21.0
    o.start()
    time.sleep(0.4)
    assert (o.out == 42.0).all() and o.board[COUNT] > 10
    o.ask()
    assert not o.out.any()  # nothing old is shown while it starts over
    time.sleep(0.4)
    assert (o.out == 42.0).all()
    o.stop()
    assert not o.proc.is_alive()


def test_the_clock_says_who_visits_and_where_he_stands() -> None:
    v, see = Visitor(), lambda **p: np.array([p.get(f"_{k}", 0.0) for k in range(148)])  # noqa: E731
    on = lambda loop, pan, p=see(), stare=True: v.update(stare, p, loop, pan).tolist()  # noqa: E731
    assert on(930, 580.0) == [0, 0, 0, 0, 0]  # half a second after 15 s: Toy Bonnie, still outside
    assert on(1080, 580.0) == [1, 0, 0, 0, 0] and on(1081, 580.0, see(_63=0.4)) == [1, 0, 0, 0, 0]
    assert on(1100, 580.0, see(_65=0.8)) == [1, 0, 0, 0, 1]  # a second visitor
    assert on(1160, 580.0) == [1, 1, 0, 0, 0]  # about to strike
    assert on(1170, 580.0, stare=False) == [0, 0, 0, 0, 0]
    assert on(1710, 0.0) == [0, 0, 0, 0, 0] and on(1850, 0.0) == [0, 0, 1, 0, 0]  # half a second after 28 s: Toy Chica, from the left
    assert on(1900, 0.0, stare=False) == [0] * 5 and on(2370, 0.0) == [0, 0, 0, 0, 1]  # 39 s: Withered Bonnie
    assert on(2400, 0.0, stare=False) == [0] * 5 and on(4000, 0.0) == [0] * 5  # nobody comes at 66 s ...
    assert on(4030, 0.0) == [0, 0, 0, 0, 1]  # ... but if the ears insist, Withered Bonnie came at 65 s and they missed it
    assert on(4100, 0.0, stare=False) == [0] * 5 and on(9040, 580.0) == [0] * 5 and on(9224, 580.0) == [1, 0, 0, 0, 0]
    assert on(9225, 0.0, stare=False) == [0] * 5 and on(9280, 580.0) == [0] * 5 and on(9400, 0.0) == [0, 0, 1, 0, 0]  # the next one is no pause
    assert on(9500, 0.0, stare=False) == [0] * 5 and on(12630, 0.0, see(_63=0.3)) == [0] * 5 and on(12800, 0.0) == [0, 0, 1, 0, 0]  # 210 s: the eyes decide
    assert on(12810, 0.0, stare=False) == [0] * 5 and on(12830, 0.0) == [0, 0, 1, 0, 0]  # the ears lost him for a moment


def test_plushtrap_comes_and_goes_by_the_clock() -> None:
    p = Plushtrap()
    see = lambda loop, cam6, xor=False, here=0.0, gone=0.0: p.update(here, gone, xor, loop, cam6)  # noqa: E731
    assert see(1000, True, here=0.6) == (False, False)  # a doubtful look before XOR came
    assert see(1010, False, xor=True) == (False, False) and see(1800, True) == (False, False)
    assert see(1830, True, gone=0.9) == (True, False)  # 14 s later he is there, and not gone yet whatever the eyes say
    for k in range(1831, 1910):
        assert see(k, True) == (True, False), k
    assert see(1911, False) == (False, False)  # another camera: nothing to see, and nothing counts
    last = [see(k, True) for k in range(1912, 1950)]
    assert last[0] == (True, False) and last[-1] == (False, True) and see(2500, True) == (False, True)
    p.reset()
    assert see(500, True, here=0.95) == (True, False)  # Dee Dee brought him
    assert see(700, True, xor=True) == (False, False) and see(1520, True) == (True, False)  # or not: he comes 14 s after XOR


def test_nightmare_bb_is_remembered_until_the_screen_or_the_light() -> None:
    r = Reading()

    def look(p, times=1, **own):
        own = {"stare": False, "xor": False, "cam": 0, "static": False, "loop": 500, "pan": 580.0, "desk": True, "mask": False, "light": False, **own}
        x = np.zeros(148)
        x[87] = p
        x[96] = own.pop("ad", 0.0)
        x[41] = own.pop("shown", 1.0)
        for _ in range(times):
            v = r.update(x, **own)
        return bool(v[87])

    assert not look(0.6) and look(0.95, 2)  # one doubtful picture isn't enough
    assert look(0.3) and not look(0.9, ad=0.9) and look(0.5)  # a gap, a covered screen
    assert not look(0.9, mask=True, pan=20.0) and look(0.9, mask=True, pan=300.0)  # the eyeholes
    assert not look(0.9, light=True) and not look(0.9)  # laid down: the last pictures of him don't count at once
    assert not look(0.0, 30) and not look(0.9)
    assert not look(0.0, desk=False) and not look(0.0, 6, shown=0.0) and look(0.95, 2)  # the screen came up: everything is open again


def test_nightmare_bb_does_not_get_up_behind_the_mask() -> None:
    def told(first: int, mask_from: int) -> list:
        r, x, out = Reading(), np.zeros(148), []
        x[41] = 1.0
        for k in range(60):
            x[87] = 0.95 if k >= first else 0.0
            if r.update(x, stare=False, xor=False, cam=0, static=False, loop=3000 + k, pan=495.0, desk=True, mask=k >= mask_from, light=False)[87]:
                out.append(k)
        return out

    assert not told(28, 4)  # he only gets up with a raise
    assert told(5, 3)[0] <= 10 and told(5, 3)[-1] == 59 and told(1, 12)[-1] == 59  # he was there from the landing on
    assert told(28, 99)[0] <= 36  # an open desk may always show him: something had covered him


def test_a_picture_of_the_view_before_says_nothing_about_this_one() -> None:
    x, own = np.zeros(148), dict(stare=False, xor=False, loop=900, pan=580.0, desk=False, mask=False, light=False, static=False)
    x[[43, 45, 54, 121]] = 1.0  # the screen, the cameras, CAM 07 and a coin on it
    assert Reading().update(x, cam=7, **own)[121] == 1.0
    assert Reading().update(x, cam=6, **own)[121] == 0.0  # already on CAM 06: that coin is gone
    assert Reading().update(x, cam=0, **{**own, "desk": True})[121] == 0.0


def test_nothing_is_seen_in_a_black_picture() -> None:
    e = Eyes("no such file", "nor this one")
    p, heard = np.zeros(148), np.zeros(148, np.float32)
    p[[41, 59, 66, 74, 79, 84, 86, 96]] = 1.0, 0.9, 0.9, 0.9, 0.7, 0.8, 0.8, 0.9
    heard[[73, 84, 108]] = 1.0, 0.4, 1.0
    e.board[OUT][:148] = p
    own = dict(stare=False, loop=900, pan=580.0, desk=True, mask=False, light=False, cam=0, static=False)
    assert e.cues(heard, (73, 84, 108), **own)[[74, 79, 86]].all()
    v = e.cues(heard, (73, 84, 108), black=True, **own)
    assert [k for k in range(148) if v[k] > 0] == [73, 84, 96, 108] and abs(v[84] - 0.4) < 1e-6


def test_eyes_and_ears_are_put_together() -> None:
    e = Eyes("no such file", "nor this one")  # never started: the board alone
    p, heard = np.zeros(148), np.zeros(148, np.float32)
    p[[41, 61, 63, 87, 89, 84]] = 1.0, 0.6, 0.4, 0.9, 0.45, 0.62
    p[20] = 1.0
    heard[73], heard[100] = 1.0, 1.0
    e.board[OUT][:148] = p
    own = dict(loop=500, pan=580.0, desk=True, mask=False, light=False, cam=0, static=False)
    loud, quiet, unknown = (e.cues(heard, (73,), stare=s, **own) for s in (True, False, None))
    assert loud[61] == 1 and not quiet[61:66].any() and unknown[61] == 1  # nobody of them is there without a stare
    for v in (loud, quiet, unknown):
        assert v[87] == 1 and v[89] == 0 and abs(v[84] - 0.6) < 1e-6 and v[73] == 1 and v[100] == 0 and v[20] == 0
    p[105] = 0.9
    e.board[OUT][:148] = p
    assert e.cues(heard, (73, 105), stare=False, **own)[105] == 0  # XOR is heard, not seen
    heard[90] = 0.5
    assert e.cues(heard, (73, 90), stare=False, **own)[90] == 1  # Rockstar Freddy is silent under the heater, but still there
    heard[90] = 0.0
    e.reset()
    assert e.board[ASKED] != e.board[ANSWERED] and e.cues(heard, (73,), stare=None, **own).sum() == 1  # a new night: only what is heard
