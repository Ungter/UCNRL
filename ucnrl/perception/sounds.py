"""Hearing by the game's own samples: every sound the night plays is a known recording, so a matched filter finds it.

The mixer is linear (gain = channel volume / 100 times the session's volume, measured on two recorded nights), one-shot sounds
start at their beginning, and the loops all start with the night and only change their volume. So:

- ``Matcher`` slides the first third of a second of each one-shot sample over the stream and reports where it fits with the right
  loudness on the right side. The session's volume comes from the monitor's own two sounds.
- ``Loops`` knows where every loop is once it has found the ambience, and measures how loud each one is.
- ``Heard`` turns both into the observation slots, with the game's rules for how long something stays.

The samples come out of the player's own copy of the game (``UCNDump <game.exe> decomp/ucn_1033 --sounds``) and stay out of the
repository. No game memory is read here.
"""

from __future__ import annotations

import collections
import threading
import time
from math import gcd
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Tuple

import numpy as np

from ucnrl.perception.outpost import COUNT, IN, MS, OUT, READY, Outpost, answer, on_duty, told_to_start_over

SOUND_DIR = Path(__file__).resolve().parents[2] / "decomp" / "ucn_1033" / "sounds"
CACHE = Path(__file__).resolve().parents[2] / ".cache" / "sounds16k.npz"
RATE = 16000
HOP = RATE // 20  # 50 ms


class Shot(NamedTuple):
    side: int = 0  # -1 left, +1 right, 0 both
    secs: float = 0.30  # how much of it is compared
    within: float = 0.40  # the loudest stretch of that length that is over this many seconds after it starts
    volume: float = 1.0  # of its channel


# One-shot samples that say something (events of the night frame)
SHOTS: Dict[str, Shot] = {
    "camera": Shot(), "putdown": Shot(),  # the monitor going up and down: the measure of the session's volume
    "Fredlaugh1": Shot(-1, 1.0, 1.5), "Fredlaugh2": Shot(+1, 1.0, 1.5),  # Nightmare Fredbear, Nightmare (#275-#277)
    "ventbang": Shot(+1, 0.2, 0.2),  # Afton (#1007)
    "Ennard": Shot(0, 0.4, 0.5), "laugh1": Shot(0, 0.4, 0.8),  # Ennard and Molten Freddy at the front vent (#553, #554)
    "Cymbol": Shot(volume=0.4),  # Music Man (#395-#397)
    "newchallenger": Shot(), "XOR": Shot(),  # (#1226, #1294)
    "Bonnet04": Shot(), "nosepush": Shot(),  # (#1309, #1312)
    "giggle01": Shot(), "giggle02": Shot(), "giggle03": Shot(),  # Minireenas (#1321-#1323)
    "thankyou": Shot(0, 0.4, 0.8), "Deposit": Shot(0, 0.4, 0.8), "Deposit2": Shot(0, 0.4, 0.8),  # Rockstar Freddy (#1028-#1038)
    "cameraflash": Shot(0, 0.25, 0.25), "fish1": Shot(0, 0.12, 0.12), "airhorn3": Shot(),
    "call1": Shot(0, 0.4, 0.6), "call2": Shot(0, 0.4, 0.6), "call3": Shot(0, 0.4, 0.6), "call4": Shot(0, 0.4, 0.6), "call5": Shot(0, 0.4, 0.6),  # (#736-#740)
    "fnaf3scream": Shot(), "jackinthebox": Shot(0, 0.4, 0.8, 0.5), "blockc": Shot(0, 0.12, 0.12), "tone": Shot(0, 0.12, 0.12),
    "Forgotton_Sunday_Show": Shot(0, 0.5, 1.5),  # El Chip's ad (#755)
    "jumpscareshort": Shot(),  # Bonnie's curse has begun 11 loops before (#1090)
}
# Loops that start with the night, and their volume when on (#26, #567, #747, #890)
LOOPS: Dict[str, float] = {"ambiance2": 0.2, "stare": 0.5, "garble": 1.0, "garble2": 0.3, "Freddles": 0.5, "CrumblingDreams": 1.0}


def _load(name: str) -> np.ndarray:
    import soundfile
    from scipy.signal import resample_poly

    x, r = soundfile.read(SOUND_DIR / f"{name}.wav", dtype="float32", always_2d=True)
    g = gcd(RATE, r)
    return resample_poly(x.mean(1), RATE // g, r // g).astype(np.float32)


# The usual sound of a night: median spectrum of a recorded one, Hz -> dB
BACKGROUND: Dict[int, float] = {0: -49, 60: -46, 100: -48, 200: -50, 400: -55, 800: -55.5, 1500: -58, 3000: -64.5, 4500: -67, 6000: -70,
                                7000: -73, 8000: -76}
TAPS = 257


def _whitener() -> np.ndarray:
    """A filter that makes that flat, so that a sound is judged by the frequencies the background leaves free."""
    from scipy.signal import firwin2

    f = np.linspace(0, RATE / 2, 513)
    g = 10 ** (-np.interp(f, list(BACKGROUND), list(BACKGROUND.values())) / 20)
    g[f < 50] = 0.0
    h = firwin2(TAPS, f, g / g.max(), fs=RATE)
    return (h / np.sqrt((h ** 2).sum())).astype(np.float32)


def prepare(raw: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Samples at 16 kHz -> whitened, one-shots cut to the stretch that is compared. "fir" is the filter, "<name>.end" when that
    stretch ends, in seconds from the sample's start."""
    h = _whitener()
    out = {"fir": h}
    for n, x in raw.items():
        if n in LOOPS:  # the filter runs over the seam
            out[n] = np.convolve(np.concatenate([x[-(TAPS - 1):], x]), h, "valid").astype(np.float32)
            continue
        y, w = np.convolve(x[: 2 * RATE], h)[: 2 * RATE], int(SHOTS[n].secs * RATE)
        e = np.concatenate([[0.0], np.cumsum(y.astype(np.float64) ** 2)])
        w = min(w, len(y))
        at = int((e[w:] - e[:-w])[: max(1, int(SHOTS[n].within * RATE) - w + 1)].argmax())
        out[n], out[n + ".end"] = y[at:at + w].astype(np.float32), np.array((at + w) / RATE)
    return out


def bank() -> Dict[str, np.ndarray]:
    """``prepare`` for every sample used here (kept in a cache file)."""
    names = sorted(set(SHOTS) | set(LOOPS))
    if CACHE.exists():
        z = np.load(CACHE)
        if set(names) <= set(z.files):
            return {n: z[n] for n in z.files}
    out = prepare({n: _load(n) for n in names})  # none of them differs between its two channels
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, **out)
    return out


class Whiten:
    """The filter on the stream, one 50 ms piece of [HOP, 2] at a time -> [2, HOP]."""

    def __init__(self, samples: Dict[str, np.ndarray]) -> None:
        self.h, self.tail = samples["fir"], np.zeros((TAPS - 1, 2), np.float32)

    def push(self, x: np.ndarray) -> np.ndarray:
        from scipy.signal import fftconvolve

        y = np.concatenate([self.tail, x])
        self.tail = y[-(TAPS - 1):]
        return fftconvolve(y, self.h[:, None], "valid", axes=0).T.astype(np.float32)


def to_16k(pcm48: np.ndarray) -> np.ndarray:
    """[n, 2] at 48 kHz (n a multiple of 3) -> 16 kHz, for whole nights; ``Ears`` does it piece by piece."""
    from scipy.signal import resample_poly

    return resample_poly(pcm48.astype(np.float32), 1, 3, axis=0).astype(np.float32)


class Matcher:
    """push(50 ms of whitened sound [2, HOP]) -> [(name, seconds ago, loudness relative to its channel at full session volume)]."""

    # Least correlation of the stream with the template (how much of what is heard there the sample explains) and the loudness it
    # must have. Chance reaches 0.12-0.25 with short stretches but seldom at the right loudness, and hardly 0.08 with long ones,
    # so a long one may be buried under a scream and still count.
    FIT, FIT_LONG, LOUD, LOUD_LONG = 0.30, 0.085, (0.55, 1.4), (0.7, 1.2)
    FAINT = {"Bonnet04": 0.12, "XOR": 0.15}  # reported as "name?" from this fit on, for who knows when it can come

    def __init__(self, samples: Dict[str, np.ndarray], names=None) -> None:
        from scipy.fft import next_fast_len, rfft

        self.names = [n for n in (names or SHOTS) if n in samples]
        cut = [samples[n] for n in self.names]
        self.len = np.array([len(c) for c in cut])
        self.m = int(self.len.max())
        self.n = self.m + HOP
        self.nf = next_fast_len(self.n, real=True)
        T = np.zeros((len(cut), self.m), np.float32)
        for i, c in enumerate(cut):  # all templates end together
            T[i, self.m - len(c):] = c
        self.e = (T ** 2).sum(1)
        self.F = np.conj(rfft(T, self.nf, axis=1))
        self.lead = np.array([float(samples[n + ".end"]) for n in self.names])
        self.vol = np.array([SHOTS[n].volume for n in self.names])
        self.long = self.len >= 0.4 * RATE
        self.least = np.array([self.FAINT.get(n, self.FIT_LONG if q else self.FIT) for n, q in zip(self.names, self.long)])
        self.side = np.array([SHOTS[n].side for n in self.names])
        self.reset()

    def reset(self) -> None:
        self.buf = np.zeros((2, self.n), np.float32)
        self.quiet = np.full(len(self.names), 99)  # pieces since the last report
        self.level: List[float] = []
        self.master = 0.0  # the session's volume

    def push(self, y: np.ndarray) -> List[Tuple[str, float, float]]:
        from scipy.fft import irfft, rfft

        self.buf = np.concatenate([self.buf[:, HOP:], y], axis=1)
        c = irfft(rfft(self.buf, self.nf, axis=1)[None] * self.F[:, None], self.nf, axis=2)[:, :, 1:HOP + 1]  # [sample, ear, lag]
        E = np.concatenate([np.zeros((2, 1)), np.cumsum(self.buf.astype(np.float64) ** 2, axis=1)], axis=1)
        end = self.m + np.arange(1, HOP + 1)
        heard = np.stack([E[:, end] - E[:, end - k] for k in self.len])  # energy under the template
        i = np.arange(len(self.names))
        ear = np.where(self.side > 0, 1, 0)
        both = self.side == 0
        want = np.where(both[:, None], c.mean(1), c[i, ear])
        k = want.argmax(1)
        g = want[i, k] / self.e
        rho = g * np.sqrt(self.e / np.maximum(np.where(both, heard[i, :, k].mean(1), heard[i, ear, k]), 1e-12))
        off = np.abs(np.where(both, c[i, 0, k] - c[i, 1, k], 2 * c[i, 1 - ear, k])) / 2 / self.e
        self.quiet += 1
        out = []
        for j in np.nonzero((rho > self.least) & (off < 0.35 * g) & (self.quiet > 2))[0]:
            a, nm = float(g[j] / self.vol[j]), self.names[j]
            if nm in ("camera", "putdown") and rho[j] > 0.4:
                self.level = (self.level + [a])[-9:]
                self.master = float(np.median(self.level))
            lo, hi = self.LOUD_LONG if self.long[j] else self.LOUD
            ago = (HOP - 1 - int(k[j])) / RATE + self.lead[j]
            if self.master and lo < a / self.master < hi and rho[j] > (self.FIT_LONG if self.long[j] else self.FIT):
                self.quiet[j] = 0
                out.append((nm, ago, a / self.master))
            elif nm in self.FAINT and self.master and 0.25 < a / self.master < 1.8:
                out.append((nm + "?", ago, a / self.master))
        return out


class Loops:
    """How loud each loop is right now, 1 = its channel at 100 with the session's volume at 1.

    The mixer starts each of them on a 10 ms step soon after the night begins, and a loop loses a little at its seam (the MP3 is
    padded). So once the ambience is found, every loop can only be at a few places, and its loudness is one projection.

    Ballora's song plays in one ear only, so it is measured on left minus right: a scream or the ambience is the same in both and goes
    out. The song's places are 10 ms apart, and on the right one the sign of the difference tells the side."""

    # The ambience begins 0.07-0.18 s after the night (93 nights), later the longer a session goes on. Up to 2026-12-25 only 0.15 s were
    # searched, and in the last nights of long sessions every loop, Ballora's song too, was measured in the wrong place
    AFTER, SLACK = 0.13, int(0.13 * RATE)
    WIN = int(0.3 * RATE)
    REACH = int(0.1 * RATE)
    STEP, PHASE = RATE // 100, 40  # where a loop can begin, in samples from the capture's first one (all of 93 nights)
    SONG = (-320, -160, 0, 160, 320)  # places of Ballora's song around the one that ``PLACE`` gives: a night's sound may slip by 10-20 ms
    # loop: (ms ahead of the ambience, ms per pass through the seam), measured on two nights
    PLACE: Dict[str, Tuple[float, float]] = {"ambiance2": (0, 0), "stare": (51, 0), "garble": (51, 0), "garble2": (51, 0), "Freddles": (46, 0),
                                             "CrumblingDreams": (-10, -30.47)}

    def __init__(self, samples: Dict[str, np.ndarray]) -> None:
        self.x = {n: samples[n] for n in LOOPS}
        self.reset()

    def reset(self, began: float = 0.0) -> None:
        """``began``: how many seconds ago the night began, at the first sound pushed after this."""
        self.t = 0  # samples heard
        self.start: Optional[int] = None  # when the ambience began, in samples heard
        self.sure = False
        self.guess = int((self.AFTER - began) * RATE)
        self.y = np.zeros((2, RATE), np.float32)
        self.odds: np.ndarray = np.zeros(1)
        self.gain = {n: np.zeros(2) for n in LOOPS}
        self.fit = {n: 0.0 for n in LOOPS}  # share of what is heard that the loop explains

    @staticmethod
    def _corr(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Correlation of y with every place in x where it fits."""
        from scipy.fft import irfft, next_fast_len, rfft

        nf = next_fast_len(x.shape[-1] + y.shape[-1], real=True)
        return irfft(rfft(x, nf) * np.conj(rfft(y, nf)), nf)[..., : x.shape[-1] - y.shape[-1] + 1]

    def _find_start(self) -> None:
        """The exact place among the few possible ones; every half second of sound adds to the evidence."""
        x, y = self.x["ambiance2"], self.y[:, -RATE // 2:].mean(0)
        first = self.t - len(y) - self.guess - self.SLACK
        ref = x[np.arange(first, first + len(y) + 2 * self.SLACK) % len(x)]
        c = self._corr(ref, y)
        self.odds = self.odds + c / np.sqrt(((y ** 2).sum() + 1e-12) * ((ref ** 2).sum() + 1e-12) * len(y) / len(ref))
        at = self.guess + self.SLACK - np.arange(len(self.odds))
        k = int(self.odds.argmax())
        if self.t >= 2 * RATE and self.odds[k] > 5.5 * np.sqrt((self.odds ** 2).mean()):
            self.start, self.sure = int(at[k]), True
            return
        off = (at - self.PHASE + self.STEP // 2) % self.STEP - self.STEP // 2
        k = int(np.where(np.abs(off) <= 3, self.odds, -np.inf).argmax())
        lead = self.odds[k] - np.where((np.abs(off) <= 3) & (np.abs(at - at[k]) > self.STEP // 2), self.odds, -np.inf).max()
        if lead > 0.1:  # after 5 s it is the final answer in 93 % of the nights, the free search takes a minute or two
            self.start, self.sure = int(at[k]), lead > 1.0

    def push(self, y: np.ndarray) -> Dict[str, np.ndarray]:
        self.y = np.concatenate([self.y[:, HOP:], y], axis=1)
        self.t += HOP
        if not self.sure and self.t % (RATE // 2) == 0:
            self._find_start()
        start, slack = (self.guess, 0.05) if self.start is None else (self.start, 0.016)
        heard = self.y[:, -self.WIN:]
        e = (heard ** 2).sum(1)
        for n, (ahead, seam) in self.PLACE.items():
            x, at = self.x[n], self.t - start
            passes = max(0, at) // len(x)
            mid = (ahead + seam * passes) * RATE / 1000
            lo = int(at + mid) - self.WIN - self.REACH
            ref = x[np.arange(lo, lo + self.WIN + 2 * self.REACH) % len(x)]
            one = n == "CrumblingDreams"
            c = self._corr(ref, heard[:1] - heard[1:] if one else heard)  # [ear, lag]
            size = np.cumsum(np.concatenate([[0.0], ref.astype(np.float64) ** 2]))
            size = np.maximum(size[self.WIN:] - size[:-self.WIN], 1e-9)[: c.shape[1]]
            lag = np.arange(c.shape[1]) - self.REACH
            near = np.abs(lag) < slack * RATE
            if one:
                if self.start is not None:
                    near = np.min([np.abs(lag - s) for s in self.SONG], axis=0) <= 3
                k = int(np.where(near, c[0] ** 2 / size, 0.0).argmax())
                self.fit[n] = float(c[0, k] ** 2 / size[k] / max(1e-12, ((heard[0] - heard[1]) ** 2).sum()))
                self.gain[n] = np.maximum(0.0, np.array([c[0, k], -c[0, k]]) / size[k])
                continue
            q = np.where(near, (np.maximum(c, 0) ** 2).sum(0) / size, 0.0)
            k = int(q.argmax())
            self.fit[n] = float(q[k] / max(1e-12, e.sum()))
            self.gain[n] = np.maximum(0.0, c[:, k] / size[k])
        return self.gain


class Heard:
    """What the player knows from listening, as observation slots 59-110.

    A voice says that somebody came; when he is gone again follows from the game's rules and from the player's own doors. The
    visits of Toy Bonnie, Toy Chica and Withered Bonnie sound the same, so they come out as ``stranger``."""

    SLOTS = (69, 70, 71, 72, 73, 75, 76, 77, 81, 84, 88, 90, 95, 97, 101, 102, 104, 105, 108, 109, 110)
    # (Rockstar Freddy, 90: the eyes find him at his first word, the ears know that he is still there: 1 while he asks, 0.5 under the heater.)
    # Of these, what nobody can see. (Chica's pots, 103, are too quiet at the desk to be heard: always 0.)
    ONLY = (69, 70, 71, 72, 73, 75, 76, 77, 81, 95, 102, 103, 104)

    LATEST = 55  # loops behind a 14 s tick until which Ballora has to have been heard for the first time

    def __init__(self, samples: Optional[Dict[str, np.ndarray]] = None, level: int = 20) -> None:
        self.samples = samples or bank()
        self.level = level  # of the roster: some stays depend on it
        self.white, self.shots, self.loops = Whiten(self.samples), Matcher(self.samples), Loops(self.samples)
        self.new_night()

    def new_night(self, began: float = 0.0) -> None:
        self.loops.reset(began)
        self.began, self.t = began, 0.0
        self.at: Dict[str, float] = {}  # when each sample was last heard
        self.here: Dict[int, bool] = {k: False for k in (69, 70, 75, 76, 90, 108, 109)}
        self.shut = {k: 0.0 for k in (69, 70, 71, 72, 75, 76)}  # seconds the right door has been shut while he was there
        self.past: List[Dict[str, np.ndarray]] = []
        self.ballora = [0.0, 0.0]  # frames of her approach on each side
        self.came = False  # she has been heard since the last 14 s tick
        self.silent = 0.0  # seconds since her song was last heard there
        self.signs = 0  # pieces in a row in which it was heard: > 0 left, < 0 right
        self.gone = False  # she was sent away: nothing more until the next tick
        self.side = 0  # where she was heard last
        self.tick = 0.0
        self.stranger = False
        self.beat = 9.0
        self.call = 0.0
        self.garble = 0.0  # seconds Mangle's noise has been there
        self.freddles: collections.deque = collections.deque(maxlen=20)  # their loop in the quieter ear, piece by piece

    def push(self, pcm: np.ndarray, left: bool, right: bool, front: bool) -> np.ndarray:
        """50 ms of sound [HOP, 2] at 16 kHz and which doors are shut -> values of the 148 slots (only ``SLOTS`` are meant)."""
        y = self.white.push(pcm)
        dt = HOP / RATE
        self.t += dt
        now, new = self.t, set()
        for name, ago, loud in self.shots.push(y):
            if name == "XOR?":
                # He only comes in loop 662 or a multiple of 600 later. Under other sounds his fit went down to 0.31 on 39 recorded nights, and once he was missed
                # (101.2 s, session 108); on the 308 of these ticks without him nothing had his loudness
                if abs((self.began + now - ago - 662 / 60 + 5.0) % 10.0 - 5.0) > 0.2 or not 0.75 < loud < 1.35:
                    continue
                name = "XOR"
            if name == "Bonnet04?":
                # Bonnet comes only on a 5 s tick, 243 loops after a multiple of 300. There a faint voice is enough: 104 recorded visits had a
                # fit of 0.18 or more but for two that were silent, 222 ticks without him at most 0.15 and never a quarter of his loudness
                if abs((self.began + now - ago - 243 / 60 + 2.5) % 5.0 - 2.5) > 0.15:
                    continue
                name = "Bonnet04"
            gap = now - ago - self.at.get(name, -99.0)
            if gap > 0.1:
                new.add(name)
                if name == "Cymbol":
                    self.beat = gap
                self.at[name] = now - ago
        g = self.loops.push(y)
        self.past = (self.past + [{n: g[n].copy() for n in g}])[-7:]
        m = self.shots.master or 1e9  # nothing can be called loud before the session's volume is known (the first raise tells it)
        level = lambda n: np.median([q[n] for q in self.past], axis=0) / m  # noqa: E731
        since = lambda *ns: now - max(self.at.get(n, -99.0) for n in ns)  # noqa: E731
        v = np.zeros(148, np.float32)

        # half a second of the right door sends these four away (#273, #274, #542, #545)
        for k, name, door in ((69, "Fredlaugh1", left), (70, "Fredlaugh2", right), (75, "Ennard", front), (76, "laugh1", front)):
            if name in new:
                self.here[k], self.shut[k] = True, 0.0
            if self.here[k]:
                self.shut[k] += dt * door
                if self.shut[k] >= 0.5:
                    self.here[k] = False
            v[k] = self.here[k]
        # Ballora sets out on a 14 s tick only (#891), her song grows by 1 % a frame up to 100 and she kills at 170 (#893-#900): so the clock
        # says how near she is, and the ears only have to say that she comes and from where
        song, frames = g["CrumblingDreams"] / m, 60 * (self.began + now) % 840
        if frames < self.tick:
            self.ballora, self.signs, self.gone, self.came = [0.0, 0.0], 0, False, False
        self.tick, due = frames, min(1.0, max(0.0, (frames - 12) / 100))  # 12: half of the stretch that is measured
        i = int(song[1] > song[0])
        there = 18 <= frames < 170 and max(0.10, 0.4 * due) < song[i] < 1.6 * due + 0.15
        sign = 1 - 2 * i
        self.signs = 0 if not there else self.signs + sign if self.signs * sign >= 0 else sign
        # (a faint first piece can name the wrong ear: what is heard on the other side afterwards counts even when the first door has "sent her away".
        # It ended a night at 254.8 of 270 s at 50/70, 2026-12-26)
        # Whoever hasn't heard her by now won't: 813 of 813 visits were told of 24 to 45 loops behind the tick. 26 of 42 false ones began later, 19 of the 42 under Afton's bangs,
        # and one of those let go of the side vent two loops before he struck (30.1 s at 20, session 116)
        late = frames > self.LATEST and not self.came
        if self.ballora[i] <= 0 and not late and (abs(self.signs) >= 2 and not self.gone or abs(self.signs) >= 3 and i != self.side):
            self.ballora, self.side, self.gone, self.came = [0.0, 0.0], i, False, True
            self.ballora[i], self.shut[71 + i], self.silent = 1.0, 0.0, 0.0
        for i, door in enumerate((left, right)):
            if self.ballora[i] > 0:
                self.silent = 0.0 if there and sign == 1 - 2 * i else self.silent + dt
                self.shut[71 + i] += dt * door
                self.gone = self.shut[71 + i] >= 0.5  # she turns back and the song fades
                self.ballora[i] = 0.0 if self.gone or self.silent > 0.6 else min(170.0, frames)
            v[71 + i] = self.ballora[i] / 170.0
        v[34] = since("jumpscareshort") < 1.2  # (not one of SLOTS: for cues.Curse)
        v[73] = since("ventbang") < (130 - 3 * self.level) / 60.0
        # Mangle stays once she is in the office; for less than a second it was something else (four times a minute, 2026-12-25)
        self.garble = self.garble + dt if level("garble2").max() > 0.15 else 0.0
        v[77], v[81] = self.garble >= 1.0, level("garble").max() > 0.5
        # Every Freddle makes their loop louder by a tenth. It is the same in both ears and other sounds mostly are not, so the quieter ear counts, and of the last second the low
        # end: right on 70 % of the pieces, one off at most on 94 (sessions 102 to 104); the louder ear 55 and 78, and with nobody there it counted 1.6. Not capped: seven kill
        self.freddles.append(float(g["Freddles"].min()) / m)
        v[84] = round(10 * float(np.quantile(self.freddles, 0.1))) / 5.0
        v[88] = since("fish1") < 0.5
        if since("Cymbol") < 3.4:
            v[95] = 1.0 if self.beat < 1.5 else 0.67 if self.beat < 2.5 else 0.33
        # Rockstar Freddy asks every 3 s, later every second, and says thank you when he goes (#1028-#1038). He is silent under the heater: 0.5
        if since("Deposit", "Deposit2") < min(28.0, since("thankyou")):
            v[90] = 1.0 if since("Deposit", "Deposit2") < 3.8 else 0.5
        v[97] = since("cameraflash") < 1.5
        calls = [f"call{i}" for i in range(1, 6)]
        v[101] = since(*calls) < (300 - 2 * self.level) / 60.0
        v[102] = since(*calls) < 20.0
        v[104] = "jackinthebox" in self.at
        v[105] = since("XOR") < 400 / 60.0
        v[108] = since("Bonnet04") < min(4.3, now - self.at.get("nosepush", -99.0) + (0 if self.at.get("nosepush", -99.0) > self.at.get("Bonnet04", -99.0) else 99))
        v[109] = since("giggle01", "giggle02", "giggle03") < 9.0
        v[110] = since("tone") < 0.45
        self.stranger = bool(level("stare").min() > 0.38)  # 0.5 in both ears (#618-#620); 24 of 25 visits, 11 false ones in 13 minutes
        return v


class _Third:
    """48 kHz -> 16 kHz piece by piece, the way ``to_16k`` does it for a whole night."""

    def __init__(self) -> None:
        from scipy.signal import firwin

        self.h = firwin(121, 1 / 3, window=("kaiser", 5.0)).astype(np.float32)
        self.x = np.zeros((60, 2), np.float32)  # half the filter: no delay against ``to_16k``, which ``Loops.PHASE`` counts on

    def push(self, pcm: np.ndarray) -> np.ndarray:
        from scipy.signal import fftconvolve

        self.x = np.concatenate([self.x, pcm])
        n = (len(self.x) - 120) // 3 * 3
        if n <= 0:
            return np.zeros((0, 2), np.float32)
        y = fftconvolve(self.x[: 120 + n], self.h[:, None], "valid", axes=0)[: n: 3]
        self.x = self.x[n:]
        return y.astype(np.float32)


class Ears(Outpost):
    """``Heard`` on the running game's own sound (nothing else on the computer is heard), in a process of its own."""

    def __init__(self, pid: int, level: int = 20) -> None:
        super().__init__(listen, pid, level)

    def doors(self, left: bool, right: bool, front: bool) -> None:
        """Which of the left door, the right door and the front vent are shut: the player knows his own doors."""
        self.board[IN][1:4] = left, right, front

    def new_night(self, at: float, level: int = 0) -> None:
        """A night began at ``at`` (perf_counter), with this highest AI level (0: the one given at the start)."""
        self.board[IN.start], self.board[IN][4] = at, level
        self.ask()

    @property
    def now(self) -> np.ndarray:
        """The latest values of the slots."""
        return self.out[:148]

    @property
    def stranger(self) -> bool:
        return bool(self.out[148])


def unbroken(pcm: np.ndarray, t: float, until: Optional[float]) -> np.ndarray:
    """A packet (48 kHz) that was played at ``t``, with silence in front of it for what was lost since ``until``. ``Loops`` counts samples: with 20 ms missing it measures Ballora's song a
    wave beside its place, where it has the other sign, and so on the other side. Packets are 10 ms and come to the tenth of a millisecond; a busy processor loses some of them (up to 80 ms
    at a time on 10 of 37 recorded nights). Ballora ended a night behind the right door while the ears swore to the left one (114.8 s at 45, session 113)."""
    lost = 0.0 if until is None else t - until
    return np.concatenate([np.zeros((round(lost * 48000), pcm.shape[1]), pcm.dtype), pcm]) if 0.005 < lost < 10.0 else pcm


def listen(board: np.ndarray, pid: int, level: int) -> None:
    """The ears' process. IN: when the night began, the three doors, the night's level. OUT: the slots, and whether a stare is heard."""
    from ucnrl.bridge.process_audio import ProcessAudioCapture

    heard, sound, new = Heard(level=level), collections.deque(), threading.Event()

    def take(pcm: np.ndarray, t: float, gap: bool) -> None:
        sound.append((t, pcm))
        new.set()

    capture = ProcessAudioCapture(pid, take)
    capture.start()
    third, left, until, have = _Third(), np.zeros((0, 2), np.float32), None, 0.0
    board[READY] = 1
    while on_duty(board):
        new.wait(0.2)
        new.clear()
        while sound:
            t, pcm = sound.popleft()
            left = np.concatenate([left, third.push(unbroken(pcm, t, until))])
            until = t + len(pcm) / 48000.0  # when the last of it was played
        if told_to_start_over(board, have) and until is not None:
            heard.level = int(board[IN][4]) or level
            heard.new_night(until - len(left) / RATE - board[IN.start])
            have = answer(board)
        while len(left) >= HOP:
            v = heard.push(left[:HOP], *(board[IN][1:4] > 0.5))
            left = left[HOP:]
            board[OUT][:149] = np.append(v, heard.stranger)
            board[COUNT] += 1
            board[MS] = max(0.0, time.perf_counter() - until + len(left) / RATE) * 1000.0  # how far behind the game
    capture.stop()
