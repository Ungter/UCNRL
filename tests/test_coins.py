"""Finding the Faz-Coins: the spots move with the pan, and a coin that was taken doesn't count until the next camera."""

from __future__ import annotations

import numpy as np
import torch

from ucnrl.perception.coins import SIDE, SPOTS, CoinFinder, CoinNet, patches, places


def test_the_patches_follow_the_pan() -> None:
    img = np.zeros((720, 1280, 3), np.uint8)
    for k, (x, y) in enumerate(places(300.0)):
        if 0 <= x < 1280:
            img[int(round(y)), int(round(x))] = k + 1
    p = patches(img, 300.0)
    assert p.shape == (len(SPOTS), SIDE, SIDE, 3)
    middle = p[:, SIDE // 2, SIDE // 2, 0].tolist()
    assert middle == [k + 1 if 0 <= x < 1280 else 0 for k, (x, _) in enumerate(places(300.0))]
    assert CoinNet().eval()(torch.from_numpy(p)).shape == (len(SPOTS),)


def test_a_coin_is_taken_once_and_all_are_new_on_the_next_camera() -> None:
    f, p = CoinFinder(), np.zeros(11)
    assert f.update(p, 6, 0.0) == (0, None)
    p[[4, 6]] = 0.9
    n, goal = f.update(p, 6, 0.0)
    assert n == 2 and goal == (1063, 583)  # the one nearer to the map
    f.took()
    n, goal = f.update(p, 6, 0.0)  # the picture still shows both
    assert n == 1 and goal == (519, 557)
    assert f.update(p, 5, 0.0)[0] == 2 and f.update(p, None, 0.0) == (0, None)
    p[:] = 0.0
    p[0] = 0.9
    assert f.update(p, 6, 580.0) == (0, None)  # beyond the edge of the picture
