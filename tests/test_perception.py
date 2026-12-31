"""Tests for the eyes and ears: causal sound features, streaming, fixed night split, sane reports."""

from __future__ import annotations

import numpy as np
import torch

from ucnrl.perception.data import AUDIO_SLOTS, MEL_BANDS, MEL_HOP, MEL_WIN, VISION_SLOTS, is_val, log_mel
from ucnrl.perception.nets import EarNet, EyeNet
from ucnrl.perception.train import SLOT_NAMES, draw_weights, report


def test_log_mel_never_hears_the_future_and_keeps_the_sides_apart() -> None:
    rng = np.random.default_rng(0)
    pcm = rng.normal(0, 0.1, (48000, 2)).astype(np.float32)
    a = log_mel(pcm)
    assert a.shape == (100, 2, MEL_BANDS)
    later = pcm.copy()
    later[50 * MEL_HOP:] = 0.0
    b = log_mel(later)
    assert np.allclose(a[:50], b[:50]) and not np.allclose(a[50:], b[50:])
    left = np.zeros((48000, 2), np.float32)
    left[:, 0] = np.sin(2 * np.pi * 1000 * np.arange(48000) / 48000)
    m = log_mel(left)
    assert m[50, 0].max() > 0 and np.allclose(m[50, 1], np.log(1e-6))


def test_sound_in_pieces_gives_the_same_features() -> None:
    pcm = np.random.default_rng(1).normal(0, 0.1, (24000, 2)).astype(np.float32)
    whole, before, parts = log_mel(pcm), None, []
    for a in range(0, 24000, 5 * MEL_HOP):
        parts.append(log_mel(pcm[a:a + 5 * MEL_HOP], before))
        before = np.concatenate([np.zeros((MEL_WIN, 2), np.float32), pcm[:a + 5 * MEL_HOP]])[-(MEL_WIN - MEL_HOP):]
    assert np.allclose(whole, np.concatenate(parts), atol=1e-5)


def test_readings_are_put_into_the_simulators_steps() -> None:
    from ucnrl.perception.live import tidy

    v = np.zeros(148, np.float32)
    v[59], v[66], v[84], v[114], v[121], v[79], v[116] = 0.8, 0.4, 0.57, 0.71, 0.2, 0.03, 0.62
    t = tidy(v)
    assert (t[59], t[66]) == (1.0, 0.0) and abs(t[84] - 0.6) < 1e-6 and abs(t[114] - 2 / 3) < 1e-6 and abs(t[121] - 2 / 11) < 1e-6
    assert t[79] == 0.0 and abs(t[116] - 0.62) < 1e-6


def test_ears_give_the_same_answer_streamed_as_in_one_piece() -> None:
    torch.manual_seed(0)
    net = EarNet().eval()
    mel = torch.randn(1, 200, 2, MEL_BANDS)
    with torch.no_grad():
        whole, _ = net(mel)
        h, parts = None, []
        for t in range(0, 200, net.STRIDE):
            y, h = net(mel[:, t:t + net.STRIDE], h)
            parts.append(y)
    assert whole.shape == (1, 200 // net.STRIDE, len(AUDIO_SLOTS))
    assert torch.allclose(whole, torch.cat(parts, 1), atol=1e-5)


def test_eyes_take_a_raw_picture() -> None:
    net = EyeNet(pretrained=False).eval()
    with torch.no_grad():
        assert net(torch.zeros(2, 360, 640, 3, dtype=torch.uint8)).shape == (2, len(VISION_SLOTS))


def test_split_is_fixed_and_every_cue_has_a_name() -> None:
    names = [f"2026{i:04d}_120000" for i in range(1000)]
    share = np.mean([is_val(n) for n in names])
    assert 0.15 < share < 0.25 and [is_val(n) for n in names] == [is_val(n) for n in names]
    assert all(s in SLOT_NAMES for s in VISION_SLOTS + AUDIO_SLOTS)
    assert len(set(VISION_SLOTS)) == len(VISION_SLOTS) and len(set(AUDIO_SLOTS)) == len(AUDIO_SLOTS)


def test_rare_cues_are_drawn_more_often_and_reported_apart() -> None:
    y = np.zeros((1000, len(VISION_SLOTS)), np.float32)
    y[:5, 3] = 1.0
    y[:, 4] = 1.0
    w = draw_weights(y)
    assert w[0] > 3 * w[500] and w[500] == 1.0
    p = np.zeros_like(y)
    p[:4, 3] = 1.0
    r = report(p, y, VISION_SLOTS)[3]
    assert r["n_on"] == 5 and r["hit"] == 0.8 and r["false"] == 0.0
