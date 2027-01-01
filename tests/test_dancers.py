"""The pan and Nightmarionne's place, read beside the Minireenas."""

import numpy as np

from ucnrl.perception.face import FaceFinder
from ucnrl.perception.pan import MARGIN, SIZE, STEP, PanMeter


def test_the_pan_is_read_beside_the_minireenas() -> None:
    m, f, rng = PanMeter(), FaceFinder(), np.random.default_rng(5)
    covered = m.beside < 0.5
    assert 0.6 < covered.mean() < 0.8
    they = rng.integers(60, 200, covered.shape).astype(np.uint8)
    grey = np.clip(m.panos[0] * 25.0 + 110.0, 0, 255).astype(np.uint8)
    for p in (459, 480, 540):
        a = p // STEP
        view = np.where(covered, they, grey[:, a:a + SIZE[0]]).astype(np.uint8)
        got, margin = m(np.repeat(view[:, :, None], 3, axis=2), 0, True)
        assert abs(got - p) <= 6 and margin > MARGIN
        there = m.seen.copy()
        k = f.where[3][:, a:a + SIZE[0]]
        there[k] = 0.5 * there[k] + 0.5 * f.look[3][:, a:a + SIZE[0]][k]
        assert f(there, float(p), m.beside)[0] in (0, 4) and f(m.seen, float(p), m.beside)[0] == 0
