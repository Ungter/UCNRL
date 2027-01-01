"""Nightmarionne's place, read from the picture."""

import numpy as np

from ucnrl.perception.face import FaceFinder


def test_his_face_is_found_where_it_is_and_nowhere_without_him() -> None:
    f, rng = FaceFinder(), np.random.default_rng(2)
    for pan in (150.0, 300.0, 450.0):
        k = round(pan / 3)
        bare = f.pano[:, k:k + 640]
        noise = 0.3 * rng.standard_normal(bare.shape).astype(np.float32)
        assert f(bare + noise, pan)[0] == 0
        for place in (1, 2, 3, 4):
            m = f.where[place - 1][:, k:k + 640]
            if m.sum() < 8000:  # hardly any of this place is in the picture
                continue
            there = np.where(m, 0.6 * bare + 0.4 * f.look[place - 1][:, k:k + 640], bare)
            assert f(there + noise, pan)[0] == place, (pan, place)
