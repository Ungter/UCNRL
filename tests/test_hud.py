"""The numbers on the screen: what is believed, and that the network's answers have the right shape."""

from __future__ import annotations

import numpy as np
import torch

from ucnrl.perception.hud import H, SPLITS, W, Hud, HudNet, Thermometer, crops


def _answer(power: int, coins: int, temp: int, tenths: int, sure: float = 20.0) -> np.ndarray:
    out = []
    for n, v in zip(SPLITS, (power, coins, temp, tenths // 600, tenths // 100 % 6, tenths // 10 % 10, tenths % 10)):
        out.append(np.where(np.arange(n) == v, sure, 0.0))
    return np.concatenate(out)


def test_a_number_is_believed_when_two_pictures_agree() -> None:
    h = Hud()
    assert h.update(_answer(99, 1, 61, 12)) == [100.0, 0.0, 60.0, 0.0]
    assert h.update(_answer(99, 2, 61, 13)) == [99.0, 0.0, 61.0, 1.3]  # the coins changed in between
    assert h.update(_answer(99, 2, 61, 13)) == [99.0, 2.0, 61.0, 1.3]
    for _ in range(3):
        assert h.update(_answer(50, 7, 90, 700, sure=1.0)) == [99.0, 2.0, 61.0, 1.3]  # a dark picture says nothing
    h.reset()
    assert h.now == [100.0, 0.0, 60.0, 0.0]


def test_power_only_falls_and_a_wild_number_needs_time() -> None:
    h = Hud()
    h.update(_answer(98, 0, 60, 10))
    assert h.update(_answer(98, 0, 60, 10))[0] == 98.0 and h.update(_answer(97, 0, 60, 10))[0] == 98.0 and h.update(_answer(97, 0, 60, 10))[0] == 97.0
    for _ in range(50):
        assert h.update(_answer(17, 0, 60, 10))[0] == 97.0  # 97 with half a digit in the dark
    assert h.update(_answer(96, 0, 60, 10))[0] == 97.0 and h.update(_answer(96, 0, 60, 10))[0] == 96.0
    for _ in range(130):
        h.update(_answer(50, 0, 60, 10))
    assert h.now[0] == 50.0


def test_a_coin_count_with_a_digit_too_many_is_not_believed() -> None:
    h = Hud()
    for coins in (1, 2, 3, 4):
        for _ in range(2):
            h.update(_answer(99, coins, 60, 10))
    for _ in range(300):
        assert h.update(_answer(99, 24, 60, 10))[1] == 4.0  # up to 261 pictures in a row
    for _ in range(35):
        assert h.update(_answer(99, 7, 60, 10))[1] in (4.0, 7.0)
    for coins, want in ((8, 8.0), (12, 8.0), (10, 10.0), (12, 12.0), (2, 2.0)):  # the Death Coin costs ten
        for _ in range(2):
            h.update(_answer(99, coins, 60, 10))
        assert h.now[1] == want, coins
    for _ in range(50):  # what was picked up in the dark is believed after a while
        h.update(_answer(99, 7, 60, 10))
    assert h.now[1] == 7.0


def test_the_temperature_follows_its_rules_and_ignores_nonsense() -> None:
    t = Thermometer()
    for _ in range(600):
        t.update(1.0, False, False, False, False, None)
    assert abs(t.t - 70.0) < 1e-6  # a degree a second with the fan off
    assert abs(t.update(150.0, True, False, False, False, None) - 65.0) < 1e-6 and abs(t.update(60.0, False, False, True, False, None) - 61.0) < 1e-6
    assert t.update(0.0, False, False, False, False, 63.0) == 63.0  # a reading close by corrects it
    assert t.update(0.0, False, False, False, False, 85.0) == 63.0  # 63 can't be 85


def test_the_network_answers_for_all_four_places() -> None:
    img = np.random.default_rng(0).integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    x = crops(img)
    assert x.shape == (4, H, W)
    assert HudNet().eval()(torch.from_numpy(np.stack([x, x]))).shape == (2, sum(SPLITS))
