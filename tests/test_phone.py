"""Where the MUTE CALL button stands without being seen (bridge/phone.py)."""
import numpy as np

from ucnrl.bridge.own import Body
from ucnrl.bridge.phone import CORNER, HALF, PhoneButton, place, snap


def test_it_runs_along_its_path_and_back() -> None:
    assert np.allclose(place(0), CORNER) and np.allclose(place(40), place(0) + np.array([-802, 11]) * 40 * 12.434 / np.hypot(802, 11))
    there = 8797.43 / 12.434
    assert np.allclose(place(there - 30), place(there + 30), atol=1.0) and np.allclose(place(2 * there), CORNER, atol=1.0)


def test_it_stands_still_during_a_call_until_a_click_or_the_end() -> None:
    b = PhoneButton()
    assert b.at() is None
    b.rings(1240, 77)  # heard 40 loops behind the tick
    at = b.at()
    assert np.allclose(at, place(1200))
    b.step(1300)
    assert b.at() == at
    b.click(1260, at[0] + HALF[0] + 5, at[1])
    assert b.at() == at
    b.step(1261)
    b.click(1261, at[0] - 50, at[1] + 10)
    assert b.shown == 60 and np.allclose(b.at(), place(1202))  # a second click, a little further along
    b.step(1270)
    assert b.at() is None
    b.rings(1271, 77)  # the same call is told of for a while
    assert b.at() is None
    b.rings(2405, 77)
    assert np.allclose(b.at(), place(2400 - 60))
    b.step(2401 + 146)  # nobody muted it
    assert b.at() is None and b.shown == 206


def test_the_eyes_put_the_count_right() -> None:
    b = PhoneButton()
    b.rings(1240, 20)
    b.seen(*(place(1200) + 4))
    assert abs(b.shown) < 2
    b.step(1501)
    b.rings(2410, 20)
    real = 2400 - 45  # the click was a hit, and nobody noticed
    b.seen(*place(real))
    assert np.allclose(b.at(), place(real), atol=13.0)
    b.seen(5.0, 1000.0)  # nowhere near the path: a wrong sight
    assert np.allclose(b.at(), place(real), atol=13.0)


def test_a_sight_behind_the_click_still_puts_the_count_right() -> None:
    """At 77 the click is 4 loops behind the first sight, and the eyes' pictures are as old as that."""
    b = PhoneButton()
    b.step(1214)
    b.rings(1214, 77)
    b.shown = b.begun = -5.0  # the count is off by five loops
    b.click(1218, *b.at())
    assert b.since is None and b.at() is not None  # nobody saw it: a second click
    b.step(1219)
    b.seen(*place(1200))
    assert abs(b.shown - 17) < 1 and b.at() is None  # seen, so the first one was enough
    b.step(2410)
    b.rings(2410, 77)
    assert np.allclose(b.at(), place(2400 - 17), atol=13.0)
    b.click(2415, *b.at())
    b.step(2800)
    was = b.shown
    b.seen(*place(1200))  # much later: no longer that call
    assert b.shown == was


def test_what_the_eyes_say_is_moved_onto_the_path() -> None:
    """The flash at 140 s: right across, 17 to 35 px too high (sessions 121 to 124)."""
    for (x, y), (dx, dy) in (((552, 749), (-4, -20)), ((576, 749), (0, -30)), ((577, 749), (-2, -34)), ((351, 747), (-2, -27)), ((1002, 753), (2, -6))):
        u, v = snap(x + dx, y + dy)
        assert abs(u - x) < 10 and abs(v - y) < 6
    assert snap(700.0, 600.0) == (700.0, 600.0)  # nowhere near it


def test_the_player_follows_his_clicks() -> None:
    b = Body(77)
    while b.loop < 1240:
        b.step()
    b.phone.rings(b.loop, b.ai)
    x, y = b.phone.at()
    b.step([("move", x, y), ("click",)])
    assert b.phone.since is None and b.phone.shown == 40
