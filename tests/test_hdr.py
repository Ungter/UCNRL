"""Tests for the colours of films made on an HDR desktop."""

from __future__ import annotations

import numpy as np
import pytest

hdr = pytest.importorskip("ucnrl.bridge.hdr")


@pytest.mark.parametrize("nits", [80, 240, 284, 480])
def test_every_shade_comes_back_from_the_light_of_an_hdr_desktop(nits) -> None:
    v = np.arange(256) / 255
    light = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4) * nits / 80
    table = hdr.to_srgb(nits / 80)
    assert (table[light.astype(np.float16).view(np.uint16)] == np.arange(256)).all()
    odd = np.array([1000.0, np.inf, -0.5, -np.inf, np.nan], np.float16)  # brighter than white, outside of sRGB, nonsense
    assert table[odd.view(np.uint16)].tolist() == [255, 255, 0, 0, 0]


def test_an_unknown_screen_has_no_hdr() -> None:
    assert hdr.sdr_white("no such screen") is None
