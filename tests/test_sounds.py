"""Hearing by matched filters, on made-up samples: the game's own are not in the repository."""

from __future__ import annotations

import numpy as np
import pytest

from ucnrl.perception import sounds as S


def _voice(seed: int, secs: float) -> np.ndarray:
    """Something with a spectrum like a sound's: noise, louder below 2 kHz, swelling and fading."""
    r = np.random.default_rng(seed)
    x = np.convolve(r.standard_normal(int(secs * S.RATE)), np.hanning(9), "same")
    return (0.2 * x / np.abs(x).max() * (0.6 + 0.4 * np.sin(np.arange(len(x)) / S.RATE * 7 + seed))).astype(np.float32)


@pytest.fixture(scope="module")
def game():
    raw = {n: _voice(i, 2.0) for i, n in enumerate(S.SHOTS)} | {n: _voice(100 + i, 12.0 + i) for i, n in enumerate(S.LOOPS)}
    return raw, S.prepare(raw)


START = 17 * S.Loops.STEP + S.Loops.PHASE  # 0.17 s after the night began: as late as in the last nights of a long session


def _night(raw, secs, shots=(), loops=(), volume=0.05):
    """shots: (time, name, left, right); loops: (name, from, to, left, right). The ambience always plays at 0.2. The loops begin at ``START``."""
    y = np.random.default_rng(1).standard_normal((int(secs * S.RATE), 2)).astype(np.float32) * 0.004
    t = np.arange(len(y))
    for n, a, b, l, r in (("ambiance2", 0.0, secs, 0.2, 0.2), *loops):
        x = raw[n]
        ahead, _ = S.Loops.PLACE[n]
        on = (t >= a * S.RATE) & (t < b * S.RATE)
        k = (t - START + int(ahead * S.RATE / 1000)) % len(x)
        y += (x[k] * on)[:, None] * np.array([l, r], np.float32)
    for a, n, l, r in shots:
        i = int(a * S.RATE)
        x = raw[n][: len(y) - i]
        y[i:i + len(x)] += x[:, None] * np.array([l, r], np.float32)
    return (y * volume).astype(np.float32)


def _listen(bank, y, doors=lambda t: (False, False, False)):
    h, out = S.Heard(bank), []
    for a in range(0, len(y) - S.HOP + 1, S.HOP):
        out.append(h.push(y[a:a + S.HOP], *doors(a / S.RATE)))
    return h, np.array(out)


def test_voices_are_found_on_their_side_at_any_volume_and_leave_with_the_door(game) -> None:
    raw, bank = game
    shots = [(0.5, "camera", 1, 1), (6.0, "Fredlaugh1", 1, 0), (6.4, "fnaf3scream", 1, 1), (9.0, "Ennard", 1, 1)]
    for volume in (1.0, 0.05):
        h, v = _listen(bank, _night(raw, 16, shots, volume=volume), lambda t: (t > 11.0, False, False))
        assert abs(h.shots.master / volume - 1) < 0.1
        at = lambda k: np.nonzero(v[:, k] > 0)[0] * S.HOP / S.RATE  # noqa: E731
        assert 6.0 < at(69)[0] < 7.7 and 11.3 < at(69)[-1] < 11.6  # Nightmare Fredbear, until the left door was shut for 0.5 s
        assert 9.0 < at(75)[0] < 9.7 and at(75)[-1] > 15.5  # Ennard stays: the front vent is open
        assert not len(at(70)) and not len(at(76)) and not len(at(73))


def test_loops_are_measured_and_ballora_counts_on(game) -> None:
    raw, bank = game
    ramp = [("CrumblingDreams", 14 + k / 60, 14 + (k + 1) / 60, 0, min(1, k / 100)) for k in range(0, 240, 1)]
    scream = [(14.1 + 0.3 * k, "fnaf3scream", 3, 3) for k in range(3)]  # louder than her, in both ears
    y = _night(raw, 20, [(0.5, "camera", 1, 1), *scream], [("Freddles", 5.5, 14, 0.3, 0.3), ("garble2", 6, 10, 0.3, 0.3), *ramp])
    h, v = _listen(bank, y, lambda t: (False, t > 16.2, False))
    sec = lambda t: int(t * S.RATE / S.HOP)  # noqa: E731
    assert h.loops.start is not None and abs(h.loops.start - START) <= 3
    assert (v[sec(7):sec(13), 84] == 3 / 5).mean() > 0.9  # three Freddles
    one_side = [(8.0 + 0.4 * k, "fnaf3scream", 1, 0) for k in range(4)]
    _, w = _listen(bank, _night(raw, 13, [(0.5, "camera", 1, 1), *one_side], [("Freddles", 5.5, 13, 0.7, 0.7)]))
    n = w[sec(7):sec(12.5), 84] * 5
    assert n.min() > 4.9 and n.max() < 7.1 and n[-1] > 6.9  # seven; somebody screaming in the left ear adds none, and hides two at most
    assert not v[:sec(6.9), 77].any() and v[sec(7.4):sec(9.9), 77].all() and not v[sec(10.6):sec(14), 77].any()  # Mangle
    b = v[:, 72] * 170
    assert not v[:, 71].any() and not b[:sec(14)].any() and b[sec(14.65)] > 0  # right side, noticed within 0.65 s
    assert abs(b[sec(15.5)] - 90) <= 4  # 1.5 s after she set out
    assert not b[sec(16.9):].any()  # the door was shut for half a second


def test_ballora_does_not_set_out_between_two_ticks(game) -> None:
    raw, bank = game
    song = lambda at: [("CrumblingDreams", at + k / 60, at + (k + 1) / 60, 0, min(1, (k + 60 * (at - 14)) / 100)) for k in range(0, 60, 1)]  # noqa: E731
    _, v = _listen(bank, _night(raw, 17, [(0.5, "camera", 1, 1)], song(15.2)))
    assert not v[:, 71:73].any()  # as loud as she would be by then, but nobody heard her come
    _, v = _listen(bank, _night(raw, 17, [(0.5, "camera", 1, 1)], song(14.0)))
    assert v[:, 72].any()


def test_a_lost_packet_leaves_no_hole_in_time() -> None:
    x = np.random.default_rng(4).standard_normal((4800, 2)).astype(np.float32)
    got, until = [], None
    for i in (0, 1, 2, 5, 6, 7, 8, 9):  # packets of 10 ms, two are lost
        p, t = x[480 * i:480 * (i + 1)], 7.0 + 0.01 * i + 0.0004 * (i % 2)
        got.append(S.unbroken(p, t, until))
        until = t + 0.01
    y = np.concatenate(got)
    assert abs(len(y) - 4800) < 48 and not y[1440:1440 + 900].any() and np.array_equal(y[-1920:], x[-1920:])


def test_piecewise_resampling_equals_the_whole(game) -> None:
    x = np.random.default_rng(3).standard_normal((48000, 2)).astype(np.float32)
    x = np.stack([np.convolve(x[:, k], np.hanning(31) / 15, "same") for k in range(2)], 1).astype(np.float32)
    whole, third, parts = S.to_16k(x), S._Third(), []
    for a, b in zip([0, 700, 1400, 9001, 20000], [700, 1400, 9001, 20000, 48000]):
        parts.append(third.push(x[a:b]))
    y = np.concatenate(parts)
    lag = max(range(-60, 61), key=lambda k: float((y[100 + k:15000 + k] * whole[100:15000]).sum()) if 100 + k >= 0 else -1e9)
    assert np.abs(y[100 + lag:15000 + lag] - whole[100:15000]).max() < 0.02
