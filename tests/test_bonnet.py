"""Bonnet, seen though nobody heard him."""

import numpy as np

from ucnrl.perception.bonnet import Crossing, pink
from ucnrl.perception.live import Eyes
from ucnrl.perception.outpost import OUT, OWN


def test_he_is_told_of_when_he_is_seen_for_some_loops_and_nobody_heard_him() -> None:
    c = Crossing()
    told = [l for l in range(3243, 3543) if c.update(l, 0.9 if 3290 <= l < 3360 else 0.0, 0.0, False)]
    assert told == list(range(3298, 3372))  # eight loops of it, and twelve more when it is over
    assert not [l for l in range(3543, 7100) if c.update(l, 0.9, 0.5, False)]  # he can't be back yet
    assert [l for l in range(7143, 7443) if c.update(l, 0.0, 0.2, False)] == list(range(7191, 7359))  # pink is as good, and only while he can be in the picture


def test_the_ears_and_single_pictures_say_nothing_new() -> None:
    c = Crossing()
    assert not [l for l in range(3243, 3543) if c.update(l, 0.9, 0.5, 3267 <= l < 3300)]  # heard, and sent away at 3300
    c.reset()
    assert not [l for l in range(3243, 3543) if c.update(l, 0.9 * (l % 20 < 5), 0.0, False)]
    c.reset()
    assert [l for l in range(3243, 3543) if c.update(l, 0.9, 0.0, 3275 <= l < 3310)][0] == 3318  # only guessed at (cues.Unheard): then the eyes go on


def test_his_place_is_pink() -> None:
    img = np.full((720, 1280, 3), 20, np.uint8)
    assert pink(img, 3343, 510.0) == 0.0
    img[300:, 800:1100] = (110, 60, 210)
    assert pink(img, 3343, 510.0) > 0.5 and pink(img, 3243 + 20, 510.0) == 0.0 and pink(img, 3243 + 200, 510.0) < 0.1
    img[300:, 800:1100] = (40, 60, 210)  # red is not pink
    assert pink(img, 3343, 510.0) == 0.0


def test_the_eyes_tell_of_him_through_the_mask_by_the_network_alone() -> None:
    e, own = Eyes("no such file", "nor this one"), dict(stare=None, xor=False, pan=510.0, desk=True, light=False, cam=0, static=False)
    own.pop("xor")
    p, heard = np.zeros(148), np.zeros(148, np.float32)
    p[[41, 108]] = 1.0, 0.0
    e.board[OUT][:148], e.board[OWN][18], e.board[OWN][29] = p, 1.0, 0.2
    assert not [l for l in range(3290, 3320) if e.cues(heard, (108,), loop=l, mask=True, **own)[108]]
    assert [l for l in range(3320, 3340) if e.cues(heard, (108,), loop=l, mask=False, **own)[108]][0] == 3328
    e.crossing.reset()
    e.board[OUT][:148][108], e.board[OWN][29] = 0.9, 0.0
    assert [l for l in range(3350, 3370) if e.cues(heard, (108,), loop=l, mask=True, **own)[108]][0] == 3358
