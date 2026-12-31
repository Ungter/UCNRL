"""Film nights as ordinary videos to watch: from the character screen through the night to its end, one MP4 per night.

    python -m ucnrl.bridge.film                     (or double-click film_ucn.bat) and then just play; Ctrl+C stops
    python -m ucnrl.bridge.film --bot --nights 3    the bot plays three nights by itself, from opening the game on; F8 stops it

Without ``--bot`` it only watches: no key and no click is ever sent. It can be started before or after the game. Which screen the game shows and how a
night ended is read from the game's memory; picture and sound are the game's own (nothing else on the computer is heard, and while
another window is in front the picture stands still instead of showing the desktop). Time spent idle on the character screen is left out.
The keys and mouse buttons in use are shown at the bottom left, above the power meter (``--no-keys`` leaves them out), and the mouse pointer where it
is, with the way it has just come and a ring for each click (``--no-pointer``): Windows doesn't put it into the pictures it hands out.

``--bot --until-win --nights 20`` plays until a night is won, twenty at most, and keeps only that one.

``--data`` also keeps what ``ucnrl.bridge.recorder`` does (game memory and inputs per game loop), to analyse a night later.
"""

from __future__ import annotations

import argparse
import collections
import queue
import re
import shutil
import threading
import time
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from typing import Dict, FrozenSet, List, NamedTuple, Optional, Tuple

import numpy as np

from ucnrl.bridge.recorder import DEFAULT_OUT, KEYS, KILLERS, roster_of

OUT = DEFAULT_OUT / "my_nights"
PART = "filming now.mp4"  # playable up to its last second even if the computer goes off
FPS, RATE = 60, 48000
IDLE_S = 20.0    # without any input for so long on the character screen: not filmed
AFTER_S = 25.0   # of what follows a night (the killer's lines, the 6 AM screen), unless the character screen is back sooner
FIRST_S = 3.0    # so early in a night its clock and its ending can still be those of the night before (1 of 24 recorded nights)
MIN_FREE_GB = 5.0


class Seen(NamedTuple):
    """What the game shows right now."""
    screen: str = "closed"  # collect.screen_of: menu, controls, night, game over, other, loading; or closed
    clock: float = 0.0      # seconds into the night
    scare: int = 0          # the "jumpscare" counter: who ended the night, 100 = 6 AM
    roster: Dict[str, int] = {}


class Director:
    """Decides from the game's screens what is filmed. ``step`` says what to do now: None (nothing), "roll", "hold" (filming, but this stretch
    is left out), "keep" (the film is finished) or "drop" (there was no night on it). After "keep" and "drop" comes a new film."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.on = False
        self.night = False   # there is a night on this film ...
        self.began = 0.0     # ... which began at this time ...
        self.ended = 0.0     # ... which was over at this time
        self.next = ""       # the first screen after it
        self.clock, self.scare = 0.0, 0
        self.roster: Dict[str, int] = {}

    def step(self, s: Seen, t: float, idle: bool) -> Optional[str]:
        if s.screen == "closed":
            return ("keep" if self.night else "drop") if self.on else None
        if not self.on:
            if s.screen not in ("menu", "controls", "night"):
                return None
            self.on = True
        if s.screen == "night":
            if not self.night:
                self.night, self.began = True, t
            back = s.clock + 1.0 < self.clock
            if self.ended or (back and t - self.began > FIRST_S):  # the next one began without a character screen in between
                return "keep"
            self.clock, self.scare = s.clock, s.scare or (0 if back else self.scare)
            if len(s.roster) > len(self.roster):
                self.roster = dict(s.roster)
            return "roll"
        if self.night and s.screen != "loading":
            if not self.ended:
                self.ended, self.next = t, s.screen
            if s.screen == "menu" or t - self.ended > AFTER_S:
                return "keep"
            return "roll"
        return "hold" if idle and s.screen == "menu" else "roll"

    @property
    def result(self) -> str:
        at = f"{int(self.clock) // 60}m{int(self.clock) % 60:02d}s"
        if self.scare == 100:
            return "won"
        if self.scare:
            return f"killed by {KILLERS.get(self.scare, f'number {self.scare}')} at {at}"
        return f"left at {at}" if self.next in ("menu", "") else f"killed by Golden Freddy at {at}"  # he never sets the counter (#168)

    def title(self, when: datetime) -> str:
        ai = sorted(self.roster.values())
        who = f"{len(ai)} characters, AI {ai[0]}" + (f" to {ai[-1]}" if ai[-1] != ai[0] else "") if ai else "nobody"
        return re.sub(r'[<>:"/\\|?*]', "", f"{when:%Y-%m-%d %H.%M.%S} - {who} - {self.result}")


class Cut:
    """The film's clock: perf_counter times -> seconds of film, without the stretches that are left out."""

    def __init__(self, t0: float) -> None:
        self.t0, self.held = t0, None

    def hold(self, t: float) -> None:
        if self.held is None:
            self.held = t

    def roll(self, t: float) -> None:
        if self.held is not None:
            self.t0 += t - self.held
            self.resumed, self.held = t, None

    resumed = -1e9

    def at(self, t: float) -> Optional[float]:
        """None: before the film, or in a stretch that is left out."""
        if t < max(self.t0, self.resumed) or (self.held is not None and t >= self.held):
            return None
        return t - self.t0


def encoder(size: Tuple[int, int], codec: str = "auto") -> Tuple[str, dict]:
    """The first encoder that opens; NVENC leaves the processor to the game."""
    import av

    for name, opts in (("h264_nvenc", {"preset": "p5", "rc": "vbr", "cq": "18", "b": "0"}), ("libx264", {"preset": "veryfast", "crf": "17"})):
        if codec not in ("auto", name):
            continue
        try:
            c = av.CodecContext.create(name, "w")
            c.width, c.height, c.pix_fmt, c.time_base, c.options = size[0], size[1], "yuv420p", Fraction(1, FPS), dict(opts)
            c.open()
            return name, opts
        except Exception:
            continue
    raise RuntimeError(f"no usable video encoder for {codec!r}")


class KeyLog(threading.Thread):
    """Which of the game's keys and mouse buttons are down, 250 times a second. Only these, and only while the game is in front: what is
    typed elsewhere is none of the film's business."""

    LINGER_S = 0.10  # a key stays lit this long after it was let go: a tap can be shorter than one picture
    TRAIL_S = 0.12   # so much of the pointer's way is shown: the bot crosses the desk in two or three pictures

    def __init__(self, front=lambda: True) -> None:
        super().__init__(daemon=True, name="film-keys")
        self.front, self._halt = front, threading.Event()
        self.way: collections.deque = collections.deque(maxlen=256)  # (time, x, y) of the pointer on the desktop, the last second
        self.down: Dict[str, float] = {}  # key -> when it went down
        self.up: Dict[str, float] = {}    # ... and when it was last let go

    def note(self, held: FrozenSet[str], t: float) -> None:
        for k in held - self.down.keys():
            self.down[k] = t
        for k in self.down.keys() - held:
            del self.down[k]
            self.up[k] = t

    def lit(self, t: float) -> FrozenSet[str]:
        return frozenset(self.down) | {k for k, u in list(self.up.items()) if t - u < self.LINGER_S}

    def pointer(self, t: float, rect: Tuple[int, int, int, int], size: Tuple[int, int]) -> List[Tuple[int, int]]:
        """Where the pointer was in a picture of this size taken at ``t``, and before that: its way, the latest place last. Empty: not in the picture."""
        x0, y0, w, h = rect
        way = [(x, y) for at, x, y in list(self.way) if t - self.TRAIL_S <= at <= t]
        if not way or not (x0 <= way[-1][0] < x0 + w and y0 <= way[-1][1] < y0 + h):
            return []
        return [(round((x - x0) * size[0] / w), round((y - y0) * size[1] / h)) for x, y in way]

    def run(self) -> None:
        import ctypes

        from ucnrl.bridge.controller import get_cursor_pos

        state = ctypes.windll.user32.GetAsyncKeyState
        while not self._halt.is_set():
            here = self.front()
            self.note(frozenset(k for k in PLATES if state(KEYS[k]) & 0x8000) if here else frozenset(), time.perf_counter())
            if here:
                self.way.append((time.perf_counter(), *get_cursor_pos()))
            time.sleep(0.004)

    def stop(self) -> None:
        self._halt.set()
        self.join(timeout=1.0)


# The keyboard in the picture: key -> (x, y, width) in key widths, laid out like the real one. The mouse is drawn beside it.
PLATES: Dict[str, Tuple[float, float, float]] = {
    **{str(i + 1): (i, 0, 1) for i in range(6)}, "W": (1.5, 1, 1), "O": (5.5, 1, 1), "A": (0.75, 2, 1), "S": (1.75, 2, 1), "D": (2.75, 2, 1),
    "F": (3.75, 2, 1), "L": (5.75, 2, 1), "Z": (1.25, 3, 1), "X": (2.25, 3, 1), "C": (3.25, 3, 1), "ENTER": (4.75, 3, 2), "SPACE": (1.25, 4, 4),
    "LMB": (7.35, 1, 0.85), "RMB": (8.2, 1, 0.85),
}


class Keyboard:
    """Draws the keys at the bottom left of a picture, just above the game's power, usage and noise meters; those in use are lit. There is nothing behind
    them, and the others are see-through."""

    UNIT, GAP = 0.0385, 0.10        # a key, as a share of the picture's height; the gap between two, of a key
    LEFT, BOTTOM = 0.018, 0.172     # distances from the edges, as shares of the height: the meters begin at 0.162

    def __init__(self, size: Tuple[int, int]) -> None:
        u = self.u = max(14, round(size[1] * self.UNIT))
        pad = u // 4
        w, h = round(9.05 * u) + 2 * pad, 5 * u + 2 * pad
        self.x, self.y = round(size[1] * self.LEFT), size[1] - round(size[1] * self.BOTTOM) - h
        self.off, self.on = self._plate((w, h), pad, False), self._plate((w, h), pad, True)  # (colour x opacity, 1 - opacity)
        self.box = {}
        for k, (x, y, wide) in PLATES.items():
            tall = 1.55 if k in ("LMB", "RMB") else 1.0
            self.box[k] = slice(pad + round(y * u), pad + round((y + tall) * u)), slice(pad + round(x * u), pad + round((x + wide) * u))
        self.last: Tuple[Optional[FrozenSet[str]], Optional[tuple]] = (None, None)

    def _plate(self, size: Tuple[int, int], pad: int, lit: bool) -> Tuple[np.ndarray, np.ndarray]:
        from PIL import Image, ImageDraw, ImageFont

        z, u = 4, self.u * 4  # drawn four times as large, for smooth edges
        img = Image.new("RGBA", (size[0] * z, size[1] * z), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        fill, edge, ink = ((255, 214, 64, 245), (255, 236, 160, 255), (20, 20, 20, 255)) if lit else ((20, 22, 28, 95), (215, 220, 228, 215), (245, 247, 250, 245))

        def font(px: float):
            try:
                return ImageFont.truetype("segoeuib.ttf", round(px))
            except OSError:
                return ImageFont.load_default(round(px))

        g = u * self.GAP / 2
        for k, (x, y, wide) in PLATES.items():
            x0, y0 = pad * z + x * u, pad * z + y * u
            if k in ("LMB", "RMB"):
                left = k == "LMB"
                d.rounded_rectangle((x0 + (g if left else g / 2), y0 + g, x0 + wide * u - (g / 2 if left else g), y0 + 1.55 * u - g), radius=u * 0.42,
                                    fill=fill, outline=edge, width=z, corners=(left, not left, False, False))
                continue
            d.rounded_rectangle((x0 + g, y0 + g, x0 + wide * u - g, y0 + u - g), radius=u * 0.16, fill=fill, outline=edge, width=z)
            d.text((x0 + wide * u / 2, y0 + u / 2), k, font=font(u * (0.50 if len(k) == 1 else 0.36)), fill=ink, anchor="mm")
        x0, y0 = pad * z + PLATES["LMB"][0] * u, pad * z + PLATES["LMB"][1] * u  # the mouse's body, never lit
        d.rounded_rectangle((x0 + g, y0 + 1.55 * u + g / 2, x0 + 1.7 * u - g, y0 + 3.2 * u), radius=u * 0.75, fill=(20, 22, 28, 95), outline=(215, 220, 228, 215),
                            width=z, corners=(False, False, True, True))
        rgba = np.asarray(img.resize(size, Image.Resampling.BOX), np.float32)  # (transparent pixels are black: the edges get a hair darker)
        a = rgba[:, :, 3:] / 255.0
        return rgba[:, :, 2::-1] * a, 1.0 - a

    def draw(self, img: np.ndarray, lit: FrozenSet[str]) -> np.ndarray:
        """Draws in place -> what was there before, to put back with ``undo``."""
        if lit != self.last[0]:
            col, thru = self.off[0].copy(), self.off[1].copy()
            for k in lit:
                col[self.box[k]], thru[self.box[k]] = self.on[0][self.box[k]], self.on[1][self.box[k]]
            self.last = lit, (col, thru)
        col, thru = self.last[1]
        spot = img[self.y:self.y + len(col), self.x:self.x + col.shape[1]]
        was = spot.copy()
        spot[:] = (spot * thru + col).astype(np.uint8)
        return was

    def undo(self, img: np.ndarray, was: np.ndarray) -> None:
        img[self.y:self.y + was.shape[0], self.x:self.x + was.shape[1]] = was


class Pointer:
    """Draws the mouse pointer into a picture: an arrow, a fading line where it has just been, and a ring while a button is down."""

    ARROW = np.array([(0, 0), (0, 17), (4, 13.4), (6.6, 19.4), (9.2, 18.3), (6.6, 12.4), (12, 12)], np.float32)

    def __init__(self, size: Tuple[int, int]) -> None:
        self.k = size[1] / 720.0 * 1.5  # one and a half times as large as Windows draws it

    def draw(self, img: np.ndarray, way: List[Tuple[int, int]], lit: FrozenSet[str] = frozenset()) -> Optional[Tuple[int, int, np.ndarray]]:
        """Draws in place -> what was there before, to put back with ``undo``."""
        import cv2

        if not way:
            return None
        room, (h, w) = int(26 * self.k), img.shape[:2]
        xs, ys = [p[0] for p in way], [p[1] for p in way]
        x0, y0, x1, y1 = max(0, min(xs) - room), max(0, min(ys) - room), min(w, max(xs) + room), min(h, max(ys) + room)
        if x1 <= x0 or y1 <= y0:
            return None
        spot = img[y0:y1, x0:x1]
        was, at = spot.copy(), np.array(way, np.float32) - (x0, y0)
        if max(xs) - min(xs) + max(ys) - min(ys) > 6 * self.k:  # (it lies still otherwise)
            line = spot.copy()
            for k in range(1, len(at)):
                cv2.line(line, tuple(int(v) for v in at[k - 1]), tuple(int(v) for v in at[k]), (64, 214, 255), max(1, round(self.k * (0.8 + 2.4 * k / len(at)))), cv2.LINE_AA)
            cv2.addWeighted(line, 0.75, spot, 0.25, 0, spot)
        tip = at[-1]
        for button, colour in (("LMB", (64, 214, 255)), ("RMB", (255, 180, 90))):
            if button in lit:
                cv2.circle(spot, tuple(int(v) for v in tip), int(15 * self.k), (0, 0, 0), max(2, round(3.4 * self.k)), cv2.LINE_AA)
                cv2.circle(spot, tuple(int(v) for v in tip), int(15 * self.k), colour, max(1, round(1.9 * self.k)), cv2.LINE_AA)
        arrow = np.round((self.ARROW * self.k + tip) * 16).astype(np.int32)
        cv2.fillPoly(spot, [arrow], (255, 255, 255), cv2.LINE_AA, 4)
        cv2.polylines(spot, [arrow], True, (0, 0, 0), max(1, round(1.2 * self.k)), cv2.LINE_AA, 4)
        return x0, y0, was

    @staticmethod
    def undo(img: np.ndarray, was: Optional[Tuple[int, int, np.ndarray]]) -> None:
        if was is not None:
            x, y, old = was
            img[y:y + old.shape[0], x:x + old.shape[1]] = old


class Worker(threading.Thread):
    """Does jobs in order on a thread of its own. A picture takes 2 ms to scale, 7 to draw the keys on and convert, 6 to compress: one thread
    would hardly keep up with the 16.7 ms between two pictures, three do."""

    def __init__(self, name: str) -> None:
        super().__init__(daemon=True, name=name)
        self.error: Optional[Exception] = None
        self.jobs: queue.Queue = queue.Queue(maxsize=40)  # two thirds of a second
        self.start()

    def run(self) -> None:
        for job, args in iter(self.jobs.get, None):
            try:
                if self.error is None:
                    job(*args)
            except Exception as exc:  # noqa: BLE001 (raised by ``close``; the disk may be full)
                self.error = exc

    def do(self, job, *args) -> None:
        self.jobs.put((job, args))

    def close(self) -> None:
        self.jobs.put(None)
        self.join()
        if self.error is not None:
            raise self.error


class Film:
    """An MP4 of 60 pictures a second with the game's sound. While it is written it consists of pieces, each playable, so that a crash costs
    a second; closing it makes it an ordinary file."""

    def __init__(self, path: Path, size: Tuple[int, int], codec: Tuple[str, dict], keyboard: Optional[Keyboard] = None,
                 pointer: Optional[Pointer] = None) -> None:
        import av
        from av.video.reformatter import Colorspace

        self.keyboard, self.lit = keyboard, frozenset()
        self.pointer, self.way = pointer, []
        self.av, self.path, self.size = av, path, size
        self.bt709 = Colorspace.ITU709
        self.box = av.open(str(path), "w", options={"movflags": "hybrid_fragmented"})
        self.v = self.box.add_stream(codec[0], rate=FPS, options=dict(codec[1]))
        self.v.width, self.v.height, self.v.pix_fmt = size[0], size[1], "yuv420p"
        ctx = self.v.codec_context
        ctx.time_base, ctx.gop_size, ctx.max_b_frames = Fraction(1, FPS), FPS, 0
        ctx.color_range, ctx.color_primaries, ctx.color_trc, ctx.colorspace = 1, 1, 1, 1  # BT.709: what players take HD video for
        self.a = self.box.add_stream("aac", rate=RATE)
        self.a.codec_context.bit_rate, self.a.codec_context.layout = 192000, "stereo"
        self.n = 0                     # pictures written
        self.img: Optional[np.ndarray] = None
        self.samples = 0               # of sound, written or waiting in ``rest``
        self.rest = np.zeros((0, 2), np.float32)
        self.block = 1024
        self.peak = 0.0
        self.press = Worker("film-press")

    def _put(self, stream, frame) -> None:
        self.box.mux(stream.encode(frame))

    def _picture(self, img: np.ndarray) -> None:
        was = self.keyboard.draw(img, self.lit) if self.keyboard is not None else None
        under = self.pointer.draw(img, self.way, self.lit) if self.pointer is not None else None
        f = self.av.VideoFrame.from_ndarray(img, format="bgr24").reformat(format="yuv420p", dst_colorspace=self.bt709, dst_color_range=1)
        f.pts, f.time_base = self.n, Fraction(1, FPS)
        self.press.do(self._put, self.v, f)
        self.n += 1
        if under is not None:
            self.pointer.undo(img, under)
        if was is not None:
            self.keyboard.undo(img, was)

    def show(self, img: Optional[np.ndarray], at: float, lit: FrozenSet[str] = frozenset(), way: Optional[List[Tuple[int, int]]] = None) -> None:
        """A new picture at ``at`` seconds, or None: still the last one. ``lit``: the keys in use then; ``way``: the pointer's (KeyLog.pointer)."""
        self.lit, self.way = lit, way or []
        while self.img is not None and at * FPS > self.n + 1.5:
            self._picture(self.img)
        if img is None:
            return
        self.img = img
        if at * FPS > self.n - 1.0:
            self._picture(img)

    def sound(self, pcm: np.ndarray, at: float) -> None:
        """Sound whose first sample plays at ``at`` seconds: holes become silence, what overlaps is dropped."""
        first = int(round(at * RATE)) - self.samples
        if first > RATE // 50:
            self._write(np.zeros((first, 2), np.float32))
        elif first < -RATE // 50:
            pcm = pcm[-first:]
        if len(pcm):
            self.peak = max(self.peak, float(np.abs(pcm).max()))
            self._write(np.clip(pcm, -1.0, 1.0))

    def _write(self, pcm: np.ndarray, last: bool = False) -> None:
        self.samples += len(pcm)
        self.rest = np.concatenate([self.rest, pcm.astype(np.float32)])
        while len(self.rest) >= self.block or (last and len(self.rest)):
            now, self.rest = self.rest[: self.block], self.rest[self.block:]
            f = self.av.AudioFrame.from_ndarray(np.ascontiguousarray(now.T), format="fltp", layout="stereo")
            f.sample_rate, f.time_base, f.pts = RATE, Fraction(1, RATE), self.samples - len(self.rest) - len(now)
            self.press.do(self._put, self.a, f)

    def quiet_until(self, at: float) -> None:
        """No sound came for a while (the game's sound device is asleep): silence, so that picture and sound are stored side by side."""
        n = int(at * RATE) - self.samples
        if n > 0:
            self._write(np.zeros((n, 2), np.float32))

    def close(self) -> None:
        self._write(np.zeros((0, 2), np.float32), last=True)
        for stream in (self.v, self.a):
            self.press.do(self._put, stream, None)
        try:
            self.press.close()
        finally:
            self.box.close()


def settle(part: Path, title: str) -> Path:
    """Gives the finished film its name."""
    out, k = part.with_name(f"{title}.mp4"), 2
    while out.exists():
        out, k = part.with_name(f"{title} ({k}).mp4"), k + 1
    part.replace(out)
    return out


def louder(pcm: np.ndarray, volume: Optional[float]) -> np.ndarray:
    """The game's sound is caught behind its volume in Windows' mixer, and the bot plays at 5 %. Turned up again to what half volume gives;
    what is louder than the film can hold is rounded off instead of cut."""
    if not volume or volume >= 0.5:
        return pcm
    x = pcm * (0.5 / volume)
    a = np.abs(x)
    return np.where(a > 0.7, np.sign(x) * (0.7 + 0.3 * np.tanh((a - 0.7) / 0.3)), x).astype(np.float32)


class Watcher(threading.Thread):
    """Reads twenty times a second which screen the game shows, and now and then its volume."""

    def __init__(self) -> None:
        super().__init__(daemon=True, name="film-watcher")
        self.seen = Seen()
        self.volume: Optional[float] = None
        self.error = ""
        self._halt = threading.Event()

    def run(self) -> None:
        from ucnrl.bridge.collect import CARD_NAMES, screen_of
        from ucnrl.bridge.ucn_memory import UCNMemoryReader
        from ucnrl.bridge.volume import game_volume

        reader, looked, n = UCNMemoryReader(active_names=CARD_NAMES), 0.0, 0
        while not self._halt.is_set():
            if n % 20 == 0 and reader.mem is not None:
                try:
                    self.volume = game_volume(reader.mem.pid)
                except Exception:  # noqa: BLE001 (no sound device)
                    self.volume = None
            n += 1
            try:
                if reader.mem is None or not reader.mem.alive():
                    self.seen = Seen()
                    if time.perf_counter() - looked > 1.0:
                        looked = time.perf_counter()
                        reader.attach(scan_fallback=False)
                else:
                    s = reader.snapshot()
                    scr = screen_of(s)
                    if scr == "night" and s.loop > 16200 + 600:  # the first reading of a night can still carry the menu's loop count
                        scr = "loading"
                    self.seen, self.error = Seen(scr, s.clock_sec, int(s.c("jumpscare", 0) or 0), roster_of(s)) if scr == "night" else Seen(scr), ""
            except Exception as exc:  # noqa: BLE001 (the game closed in the middle of a read)
                self.seen, self.error = Seen(), repr(exc)
            time.sleep(0.05)
        reader.close()

    def stop(self) -> None:
        self._halt.set()
        self.join(timeout=2.0)


class Bot(threading.Thread):
    """Lets the bot play (``collect``), from opening the game to the end of the last night. It takes over mouse and keyboard."""

    def __init__(self, nights: int, ai: str, out: Path, data: bool = False, unlocked: bool = False, **player) -> None:
        """``player``: what is to be different from the best bot for these levels (arguments of ``collect``)."""
        super().__init__(daemon=True, name="film-bot")
        self.player = player
        self.args = dict(nights=nights, rosters=[x for x in ai.split(",") if x.strip()], out=out, record=data, unlocked=unlocked)
        self.ready, self.halt = threading.Event(), threading.Event()

    def run(self) -> None:
        from ucnrl.bridge.collect import Stopped, best_for, collect

        try:
            collect(**self.args, **{**best_for(self.args["rosters"], self.args["unlocked"]), **self.player}, insist=True, ready=self.ready, halt=self.halt)
        except (Stopped, SystemExit) as e:
            print(f"[FILM] the bot could not play: {e}", flush=True)


def film(out: Path = OUT, height: int = 1080, codec: str = "auto", capture: str = "auto", nights: int = 0, keys: bool = True,
         say=print, bot: Optional[Bot] = None, leave: Optional[threading.Event] = None, pointer: bool = True, until_win: bool = False) -> List[Path]:
    """Films until Ctrl+C (or ``leave``), or until so many nights are done; with a bot until it has stopped playing. ``until_win``: or until a night is won, and
    only that film is kept."""
    import ctypes

    from ucnrl.bridge.capture import create_capturer, find_ucn_window, window_info
    from ucnrl.bridge.collect import idle_seconds, put_back
    from ucnrl.bridge.process_audio import ProcessAudioCapture
    from ucnrl.bridge.ucn_memory import find_game_pid

    out.mkdir(parents=True, exist_ok=True)
    part = out / PART
    if part.exists():
        try:
            say(f"[FILM] saved what was left of an interrupted film: {settle(part, f'{datetime.fromtimestamp(part.stat().st_mtime):%Y-%m-%d %H.%M.%S} - interrupted').name}")
        except Exception:  # nothing usable in it
            part.unlink()
    size = (height * 16 // 9, height)
    enc = encoder(size, codec)
    say(f"[FILM] {size[0]}x{size[1]}, {enc[0]}; videos go to {out}")
    if bot is None:
        say("[FILM] ready: go to the character screen and play. Ctrl+C here stops.")
    else:
        say("[FILM] the bot takes over mouse and keyboard now. F8, or switching to another window, stops it.")
        bot.start()
    front = lambda hwnd: ctypes.windll.user32.GetForegroundWindow() == hwnd  # noqa: E731
    watch, direct, done = Watcher(), Director(), []
    watch.start()
    cap = create_capturer(capture, size, True)
    board, hand = Keyboard(size) if keys else None, Pointer(size) if pointer else None
    over = 0  # films of nights that weren't won, with until_win
    packets: collections.deque = collections.deque(maxlen=4000)
    ears = win = desk = reel = cut = None
    began, looked, told = datetime.now(), 0.0, ""
    busy, why, excuse = time.perf_counter(), "", ""  # when it last filmed, and why it doesn't now
    log = KeyLog(lambda: win is not None and front(win.hwnd))
    if keys or pointer:
        log.start()

    def end(keep: bool) -> None:
        nonlocal desk, reel, cut, over
        title, was, won = direct.title(began), reel, direct.result == "won"
        keep = keep and (won or direct.clock > 0.5)  # (a night that began by itself behind the last one, and was left at once, is nobody's)
        if was is not None:
            try:
                desk.close()
            except Exception as exc:  # noqa: BLE001
                say(f"[FILM] this film broke off: {exc!r}")
        desk = reel = cut = None
        direct.reset()
        if was is None:
            return
        try:
            was.close()
        except Exception as exc:  # noqa: BLE001
            say(f"[FILM] this film broke off: {exc!r}")
        if keep and until_win and not won:
            over += 1
            part.unlink(missing_ok=True)
            say(f"[FILM] not won, not kept: {title}")
        elif keep:
            path = settle(part, title)
            done.append(path)
            say(f"[FILM] saved: {path.name} ({was.n / FPS / 60:.1f} min, {path.stat().st_size / 1e6:.0f} MB)"
                + ("  - it has no sound: is the game muted in Windows' mixer?" if was.peak < 1e-4 else ""))
        else:
            part.unlink(missing_ok=True)

    try:
        while not (nights and len(done) + over >= nights) and not (until_win and done) and not (leave is not None and leave.is_set()):
            t, s = time.perf_counter(), watch.seen
            if bot is not None:
                if not bot.is_alive() and not (direct.night and direct.ended):  # after its last night the end is still filmed
                    break
                if not bot.ready.is_set():  # still loading; a night that was running is left without being filmed
                    busy = t
                    time.sleep(0.05)
                    continue
            if s.screen == "closed":
                if ears is not None:
                    ears.stop()
                    ears = win = None
            elif ears is None or (ears.error and t - looked > 5.0):
                looked, pid = t, find_game_pid()
                if pid is not None:
                    packets.clear()
                    ears = ProcessAudioCapture(pid, lambda pcm, at, gap: packets.append((pcm, at)))
                    ears.start()
                    if bot is None:
                        put_back()
            if s.screen != "closed" and (win is None or t - looked > 2.0):
                looked, win = t, find_ucn_window()
            elif win is not None:
                win = window_info(win.hwnd)  # it may have been moved or made smaller since the last picture
            here = win is not None and front(win.hwnd)
            order = direct.step(s, t, idle=not here or idle_seconds() > IDLE_S)
            why = {"closed": "the game isn't open", "loading": "the game is loading", "other": "this is neither the character screen nor a night",
                   "game over": "waiting for the character screen"}.get(s.screen, "the game isn't in front" if not here else "")
            why += f" ({watch.error})" if watch.error else ""
            if reel is not None or not why or (bot is None and s.screen == "closed"):
                busy, excuse = t, ""
            elif t - busy > 20.0 and why != excuse:
                excuse = why
                say(f"[FILM] not filming right now: {why}")
            if order in ("keep", "drop"):
                end(order == "keep")
                continue
            if order is None:
                packets.clear()
                time.sleep(0.05)
                continue
            if desk is None:
                if shutil.disk_usage(out).free < MIN_FREE_GB * 1e9:
                    say(f"[FILM] less than {MIN_FREE_GB:.0f} GB free: stopping")
                    break
                if not here:  # nothing to show yet
                    packets.clear()
                    time.sleep(0.05)
                    continue
                desk, reel, cut, began = Worker("film-desk"), Film(part, size, enc, board, hand), Cut(t), datetime.now()
            if s.screen != told:
                told = s.screen
                if told in ("menu", "night"):
                    say(f"[FILM] filming: {'character screen' if told == 'menu' else 'the night'}")
            (cut.hold if order == "hold" else cut.roll)(t)
            while packets:
                pcm, at = packets.popleft()
                x = cut.at(at)
                if x is not None:
                    desk.do(reel.sound, louder(pcm, watch.volume), x)
            if order == "hold":
                time.sleep(0.05)
                continue
            img, at = None, t
            if here:
                img = cap.grab_1280x720(win.content_rect)
                at = getattr(cap, "present_t", 0.0) or time.perf_counter()
                if not getattr(cap, "fresh", True):
                    img, at = None, time.perf_counter() - 1.5 / FPS
                else:
                    img = img.copy()
            else:
                time.sleep(0.008)
            x = cut.at(at)
            if x is not None:
                desk.do(reel.show, img, x, log.lit(at), log.pointer(at, win.content_rect, size) if pointer and win is not None else None)
                desk.do(reel.quiet_until, x - 1.0)
    except KeyboardInterrupt:
        pass
    finally:
        if bot is not None:
            bot.halt.set()
        try:
            end(direct.night)
        finally:
            if bot is not None:
                bot.join(timeout=90.0)
            watch.stop()
            if keys or pointer:
                log.stop()
            if ears is not None:
                ears.stop()
            cap.close()
    if not done:
        say("[FILM] no video was saved" + (f": {why}" if why else ""))
    return done


def on_close(leave: threading.Event, left: threading.Event) -> object:
    """Closing the console window kills a program after five seconds. In that time the film is finished and the bot stops and puts the game's
    volume and window back. Keep what this returns: Windows calls it."""
    import ctypes

    @ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_uint)
    def handler(event: int) -> int:
        if event not in (2, 5, 6):  # close, log off, shut down; Ctrl+C goes its own way
            return 0
        leave.set()
        left.wait(4.7)
        return 1

    ctypes.windll.kernel32.SetConsoleCtrlHandler(handler, True)
    return handler


class DataToo(threading.Thread):
    """``recorder.record`` beside the film, whenever the game is open."""

    def __init__(self, out: Path) -> None:
        super().__init__(name="film-data")
        self.out, self.halt = out, threading.Event()

    def run(self) -> None:
        from ucnrl.bridge.recorder import record
        from ucnrl.bridge.ucn_memory import find_game_pid

        while not self.halt.wait(1.0):
            if find_game_pid() is not None:
                record(self.out, stop=self.halt, label="filmed by film.py: played by a person")


def main(argv: Optional[Tuple[str, ...]] = None) -> None:
    p = argparse.ArgumentParser(description="Film UCN nights, from the character screen to the end, one MP4 each. You play, or with --bot the bot does.")
    p.add_argument("--bot", action="store_true", help="The bot opens the game and plays by itself (takes over mouse and keyboard)")
    p.add_argument("--unlocked", action="store_true", help="With --bot, play UCN Unlocked instead of the Steam game: AI levels up to 77")
    p.add_argument("--ai", type=str, default="20", help="With --bot, the AI levels: 20 = everyone at 20, r15@10 = 15 random characters at 10; "
                   "several, separated by commas, take turns")
    p.add_argument("--out", type=str, default=str(OUT))
    p.add_argument("--height", type=int, choices=(720, 1080, 1440), default=None, help="of the video: 1080, with --bot 720 (it plays in a small window)")
    p.add_argument("--nights", type=int, default=None, help="How many nights, each a video of its own (with --bot 1, otherwise until Ctrl+C)")
    p.add_argument("--no-keys", action="store_true", help="Without the keyboard at the bottom left")
    p.add_argument("--no-pointer", action="store_true", help="Without the mouse pointer")
    p.add_argument("--until-win", action="store_true", help="Stop after the first night that is won, and keep only its film")
    p.add_argument("--ckpt", type=str, default="", help="With --bot, another player than the best one for these levels")
    p.add_argument("--data", action="store_true", help="Also keep game memory and inputs of each night, for an analysis later")
    p.add_argument("--codec", choices=("auto", "h264_nvenc", "libx264"), default="auto")
    p.add_argument("--capture", choices=("auto", "dxgi", "gdi"), default="auto")
    a = p.parse_args(argv)
    bot = None
    if a.bot:
        from ucnrl.bridge.collect import parse_roster

        a.nights = 1 if a.nights is None else a.nights
        if a.nights < 1:
            p.error("--bot needs --nights 1 or more")
        for x in a.ai.split(","):
            try:
                parse_roster(x, unlocked=a.unlocked)  # a typo should not surface after the game has opened
            except (ValueError, IndexError):
                p.error(f"--ai {x.strip()}: a level from 0 to {77 if a.unlocked else '20 (up to 77 with --unlocked)'}, or like r15@10")
        bot = Bot(a.nights, a.ai, Path(a.out) / "data", a.data, a.unlocked, **({"ckpt": a.ckpt} if a.ckpt else {}))  # (it records its own nights)
    data = DataToo(Path(a.out) / "data") if a.data and bot is None else None
    if data is not None:
        data.start()
    leave, left = threading.Event(), threading.Event()
    keep = on_close(leave, left)
    try:
        film(Path(a.out), a.height or (720 if a.bot else 1080), a.codec, a.capture, a.nights or 0, keys=not a.no_keys, bot=bot, leave=leave,
             pointer=not a.no_pointer, until_win=a.until_win)
    finally:
        if data is not None:
            data.halt.set()
            data.join(timeout=30.0)
        left.set()
        del keep


if __name__ == "__main__":
    main()
