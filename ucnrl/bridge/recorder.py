"""Record live UCN nights for training a vision / audio network: video, the game's own sound, game memory and inputs.

    python -m ucnrl.bridge.recorder                      record every night until Ctrl+C (whoever plays)
    python -m ucnrl.bridge.recorder --nights 5 --out recordings/test

Runs next to the player (``play_mod``, ``collect`` or a person) and never sends input. One folder per night:

    video.mkv        1280x720 at the game's frame rate, in the game's own colours (``true_colors`` in the manifest; nights before 2026-12-31 lack it
                     and have the clipped colours of an HDR desktop, see hdr.py)
    frames.csv       per video frame: when Windows presented it and the game-loop count at that moment
    audio.flac       48 kHz stereo of the game's process only; audio.csv maps sample index -> time
    state.jsonl.gz   per game loop: every counter and active (position, size, image, visibility, values), as changes
    inputs.csv       game keys, mouse buttons and pointer moves as Windows saw them, polled at ~250 Hz
    manifest.json    what was recorded, the roster, how the night ended

Every time is ``time.perf_counter()``, one clock shared by all processes, and state and video also carry the game's own
loop count. Nothing is recorded while another window is in front, so the desktop never ends up in a recording.
``ucnrl.bridge.recording`` reads the folders back (it needs no Windows API).
"""

from __future__ import annotations

import argparse
import ctypes
import gzip
import json
import multiprocessing as mp
import shutil
import threading
import time
from ctypes import wintypes
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ucnrl.bridge.ucn_memory import ActiveObj, UCNMemoryReader, UCNSnapshot, find_game_pid, raise_priority
from ucnrl.paths import ROOT

SCHEMA = 1
DEFAULT_OUT = ROOT / "recordings"
FULL_EVERY = 600       # loops between complete state records, so a damaged stretch costs at most ten seconds
SETTLE_S = 0.004       # after the loop counter moves, let the game finish its step before reading the objects
MIN_FREE_GB = 10.0
KEYS: Dict[str, int] = {**{k: ord(k) for k in "123456WASDFZXCLO"}, "SPACE": 0x20, "ENTER": 0x0D, "ESC": 0x1B,
                        "LMB": 0x01, "RMB": 0x02}


# The game's "jumpscare" counter: who ended the night (event sheet of the night frame); 100 = reached 6 AM. Golden Freddy
# never sets it: he jumps straight to his own frame (#168).
KILLERS: Dict[int, str] = {
    1: "Nightmare Fredbear", 2: "Nightmare", 3: "Marionette", 4: "Nightmarionne", 5: "Music Man", 6: "Nightmare BB",
    7: "Happy Frog", 8: "Mr. Hippo", 9: "Pigpatch", 10: "Nedd Bear", 11: "Orville Elephant", 12: "Ennard", 13: "Mangle",
    14: "Springtrap", 15: "Withered Chica", 16: "Molten Freddy", 17: "Toy Bonnie", 18: "Toy Chica", 19: "Jack-O-Chica",
    20: "Rockstar Chica", 21: "Freddy", 22: "Nightmare Freddy", 23: "Chica", 24: "Lefty", 25: "Withered Bonnie", 26: "Toy Freddy",
    27: "Funtime Foxy", 28: "Ballora", 29: "Rockstar Bonnie", 30: "Rockstar Foxy", 31: "Nightmare Bonnie", 32: "Circus Baby",
    33: "Nightmare Mangle", 34: "Afton", 35: "Scrap Baby", 36: "Rockstar Freddy", 37: "Foxy", 38: "Plushtrap",
    39: "Nightmare Chica", 40: "Bonnet",
}


def pack_active(a: ActiveObj) -> list:
    n = len(a.values)
    while n and a.values[n - 1] == 0:  # trailing zeros are dropped: ``ActiveObj.val`` reads a missing value as 0
        n -= 1
    return [a.x, a.y, a.w, a.h, a.hot_x, a.hot_y, a.layer, a.image, a.sprite, a.effect, a.effect_param, a.flags, list(a.values[:n])]


def unpack_active(name: str, p: list) -> ActiveObj:
    return ActiveObj(name=name, x=p[0], y=p[1], w=p[2], h=p[3], hot_x=p[4], hot_y=p[5], layer=p[6], image=p[7], sprite=p[8],
                     effect=p[9], effect_param=p[10], flags=p[11], values=tuple(p[12]))


class StateEncoder:
    """Snapshot -> record holding only what changed since the last one (``cx`` / ``ax`` list names that disappeared)."""

    def __init__(self) -> None:
        self.c: Dict[str, object] = {}
        self.a: Dict[str, List[ActiveObj]] = {}
        self.n = 0

    def encode(self, s: UCNSnapshot) -> dict:
        cur = s.actives
        full = self.n % FULL_EVERY == 0
        self.n += 1
        rec = {"q": round(s.t_read, 6), "loop": s.loop, "ms": s.timer_ms, "sx": s.scroll_x, "read": round(s.read_ms, 2)}
        if s.torn:
            rec["torn"] = 1
        if full:
            rec.update(full=1, c=s.counters, a={k: [pack_active(a) for a in v] for k, v in cur.items()})
        else:
            rec["c"] = {k: v for k, v in s.counters.items() if k not in self.c or self.c[k] != v}
            rec["a"] = {k: [pack_active(a) for a in v] for k, v in cur.items() if self.a.get(k) != v}
            for key, old, new in (("cx", self.c, s.counters), ("ax", self.a, cur)):
                gone = [k for k in old if k not in new]
                if gone:
                    rec[key] = gone
        self.c, self.a = dict(s.counters), dict(cur)
        return rec


class StateDecoder:
    """Inverse of :class:`StateEncoder`: records -> snapshots usable by ``ucn_state.decode_state``."""

    def __init__(self) -> None:
        self.c: Dict[str, object] = {}
        self.a: Dict[str, List[ActiveObj]] = {}

    def decode(self, rec: dict) -> UCNSnapshot:
        if rec.get("full"):
            self.c, self.a = {}, {}
        self.c.update(rec["c"])
        self.a.update({k: [unpack_active(k, p) for p in v] for k, v in rec["a"].items()})
        for k in rec.get("cx", ()):
            self.c.pop(k, None)
        for k in rec.get("ax", ()):
            self.a.pop(k, None)
        return UCNSnapshot(t_wall=0.0, frame_key=0, scroll_x=rec["sx"], counters=dict(self.c), actives=dict(self.a),
                           read_ms=rec.get("read", 0.0), loop=rec["loop"], timer_ms=rec["ms"], t_read=rec["q"],
                           torn=bool(rec.get("torn")))


def _foreground_is(hwnd: int) -> bool:
    return bool(hwnd) and ctypes.windll.user32.GetForegroundWindow() == hwnd


class InputLog(threading.Thread):
    """Polls the game's keys and the pointer while the game is in front, and logs every change with its time."""

    def __init__(self, path: Path, hwnd) -> None:
        super().__init__(daemon=True, name="input-log")
        self.fh = path.open("w", encoding="utf-8", newline="")
        self.fh.write("t,event,a,b\n")  # down/up,<key>,  |  move,<screen x>,<screen y>
        self.hwnd, self._halt = hwnd, threading.Event()

    def run(self) -> None:
        user32 = ctypes.windll.user32
        pt = wintypes.POINT()
        held, last = {k: False for k in KEYS}, None
        while not self._halt.is_set():
            t = time.perf_counter()
            front = _foreground_is(self.hwnd.value)
            for k, vk in KEYS.items():
                d = front and bool(user32.GetAsyncKeyState(vk) & 0x8000)
                if d != held[k]:
                    held[k] = d
                    self.fh.write(f"{t:.6f},{'down' if d else 'up'},{k},\n")
            if front:
                user32.GetCursorPos(ctypes.byref(pt))
                if (pt.x, pt.y) != last:
                    last = (pt.x, pt.y)
                    self.fh.write(f"{t:.6f},move,{pt.x},{pt.y}\n")
            time.sleep(0.004)
        self.fh.close()

    def stop(self) -> None:
        self._halt.set()
        self.join(timeout=1.0)


def _video_codec(name: str):
    """(codec name, options) for the first encoder that opens: NVENC keeps the CPU free for the player."""
    import av

    for codec, opts in (("h264_nvenc", {"preset": "p4", "rc": "constqp", "qp": "21"}),
                        ("libx264", {"preset": "veryfast", "crf": "19"})):
        if name not in ("auto", codec):
            continue
        try:
            c = av.CodecContext.create(codec, "w")
            c.width, c.height, c.pix_fmt = 1280, 720, "yuv420p"
            from fractions import Fraction

            c.time_base, c.options = Fraction(1, 60), dict(opts)
            c.open()
            return codec, opts
        except Exception:
            continue
    raise RuntimeError(f"no usable video encoder for {name!r}")


class _NightVideo:
    def __init__(self, folder: Path, codec: str, opts: dict) -> None:
        import av
        from fractions import Fraction

        self.av, self.t0 = av, None
        self.box = av.open(str(folder / "video.mkv"), "w")
        self.st = self.box.add_stream(codec, rate=60, options=dict(opts))
        self.st.width, self.st.height, self.st.pix_fmt = 1280, 720, "yuv420p"
        self.st.codec_context.time_base = Fraction(1, 100000)
        self.st.codec_context.gop_size, self.st.codec_context.max_b_frames = 60, 0
        self.csv = (folder / "frames.csv").open("w", encoding="utf-8", newline="")
        self.csv.write("i,present,grabbed,loop\n")
        self.n, self.last_pts, self.loop, self.over = 0, -1, 0, False

    def add(self, bgr, present: float, grabbed: float, loop: int) -> None:
        if self.t0 is None:
            self.t0 = present
        f = self.av.VideoFrame.from_ndarray(bgr, format="bgr24")
        f.pts = self.last_pts = max(self.last_pts + 1, int(round((present - self.t0) * 100000)))
        for pkt in self.st.encode(f):
            self.box.mux(pkt)
        self.csv.write(f"{self.n},{present:.6f},{grabbed:.6f},{loop}\n")
        self.n += 1
        self.loop = loop

    def close(self) -> None:
        for pkt in self.st.encode():
            self.box.mux(pkt)
        self.box.close()
        self.csv.close()


class _NightAudio:
    """FLAC of the packets, plus one row per packet; holes are padded with silence so sample index keeps real time."""

    def __init__(self, folder: Path) -> None:
        import soundfile as sf

        from ucnrl.bridge.process_audio import CHANNELS, RATE

        self.rate = RATE
        self.sf = sf.SoundFile(str(folder / "audio.flac"), "w", samplerate=RATE, channels=CHANNELS, subtype="PCM_16")
        self.csv = (folder / "audio.csv").open("w", encoding="utf-8", newline="")
        self.csv.write("sample,t,n,padded\n")
        self.t0: Optional[float] = None
        self.n = self.padded = 0
        self.peak = 0.0

    def add(self, pcm, t: float) -> None:
        import numpy as np

        if self.t0 is None:
            self.t0 = t
        hole = int(round((t - self.t0) * self.rate)) - self.n
        pad = hole if hole > self.rate // 50 else 0  # > 20 ms missing: a real gap, not clock jitter
        if pad:
            self.sf.write(np.zeros((pad, pcm.shape[1]), dtype=np.float32))
            self.n += pad
            self.padded += pad
        self.csv.write(f"{self.n},{t:.6f},{len(pcm)},{pad}\n")
        self.sf.write(np.clip(pcm, -1.0, 1.0))
        self.n += len(pcm)
        self.peak = max(self.peak, float(np.abs(pcm).max(initial=0.0)))

    def close(self) -> None:
        self.sf.close()
        self.csv.close()


def _media_process(night, folder_q, hwnd, stop, codec: str, capture: str, pid: int, stats_q) -> None:
    """Video on this process's main thread, audio on the capture thread's callback (buffered, written here)."""
    import collections

    from ucnrl.bridge.capture import create_capturer, find_ucn_window
    from ucnrl.bridge.process_audio import ProcessAudioCapture

    codec_name, opts = _video_codec(codec)
    packets: collections.deque = collections.deque()
    audio_in = ProcessAudioCapture(pid, lambda pcm, t, gap: packets.append((pcm, t)))
    audio_in.start()
    audio_in.ready.wait(6.0)
    reader = UCNMemoryReader(active_names=())
    reader.attach()
    cap = create_capturer(capture, true_colors=True)
    vid: Optional[_NightVideo] = None
    aud: Optional[_NightAudio] = None
    cur, behind, began = 0, 0, 0.0

    def finish() -> None:
        nonlocal vid, aud
        if vid is None:
            return
        vid.close()
        aud.close()
        stats_q.put((cur, dict(frames=vid.n, repeats=behind, codec=codec_name, capture=cap.backend, true_colors=True, audio_samples=aud.n,
                               audio_padded=aud.padded, audio_peak=round(aud.peak, 4),
                               audio_error=audio_in.error)))
        vid = aud = None

    try:
        while not stop.is_set():
            want = night.value
            if want != cur:
                finish()
                cur, behind = want, 0
                if want:
                    path, began = folder_q.get(timeout=5.0)
                    folder = Path(path)
                    vid, aud = _NightVideo(folder, codec_name, opts), _NightAudio(folder)
                    packets.clear()
            if vid is None:
                while len(packets) > 50:
                    packets.popleft()
                time.sleep(0.002)
                w = find_ucn_window() if not hwnd.value else None
                if w is not None:
                    hwnd.value = w.hwnd
                continue
            if vid.over:  # the night's last frame is stored; wait for the state process to close it
                packets.clear()
                time.sleep(0.002)
                continue
            while packets:
                aud.add(*packets.popleft())
            if not _foreground_is(hwnd.value):
                time.sleep(0.01)
                continue
            if vid.n % 120 == 0:
                w = find_ucn_window()
                rect = w.content_rect if w is not None else rect  # noqa: F821 (set on the first frame)
            img = cap.grab_1280x720(rect)
            now = time.perf_counter()
            present = getattr(cap, "present_t", 0.0) or now
            if not getattr(cap, "fresh", True) or present < began:  # unchanged, or still the loading screen
                behind += 1
                continue
            reader._rh = reader.runheader()
            loop = reader.loop_count()
            if loop is None or loop < vid.loop:  # the counter restarts when the game leaves the night
                vid.over = True
                continue
            vid.add(img, present, now, loop)
    except KeyboardInterrupt:
        pass
    finally:
        finish()
        audio_in.stop()
        cap.close()


def roster_of(s: UCNSnapshot) -> Dict[str, int]:
    """AI per roster portrait ("cschar N", alterable D), only those above 0."""
    out = {}
    for name in s.actives:
        if name.startswith("cschar "):
            ai = s.alt(name, 3)
            if ai:
                out[name] = int(ai)
    return out


def record(out: Path, nights: int = 0, codec: str = "auto", capture: str = "auto", stop=None, label: str = "",
           on_night=None) -> List[Path]:
    """Record nights until ``nights`` are done (0 = until ``stop`` is set, the game closes or Ctrl+C)."""
    out.mkdir(parents=True, exist_ok=True)
    pid = find_game_pid()
    if pid is None:
        raise SystemExit("Ultimate Custom Night is not running")
    raise_priority(high=False)  # above everything but the player
    reader = UCNMemoryReader(detail=True)
    if not reader.attach():
        raise SystemExit(reader.attach_info)
    ctx = mp.get_context("spawn")
    night, hwnd, halt = ctx.Value("i", 0), ctx.Value("q", 0), ctx.Event()
    folder_q, stats_q = ctx.Queue(), ctx.Queue()
    media = ctx.Process(target=_media_process, args=(night, folder_q, hwnd, halt, codec, capture, pid, stats_q), daemon=True)
    media.start()
    done: List[Path] = []
    folder: Optional[Path] = None
    fh = enc = inputs = None
    first: Optional[UCNSnapshot] = None
    last: Optional[UCNSnapshot] = None
    n_states = n_torn = n_skipped = 0
    prev_loop, nid = -1, 0
    entered = -1  # loop count of the last reading in a night that isn't being recorded yet
    scare = 0  # the night's jumpscare number: the last snapshot is often taken while the game already clears it away

    def close_night() -> None:
        nonlocal folder
        night.value = 0
        fh.close()
        inputs.stop()
        try:
            _, media_stats = stats_q.get(timeout=20.0)
        except Exception:
            media_stats = {"error": "no reply from the video process"}
        c = last.counters
        code = c.get("jumpscare") or scare
        killer = None if code == 100 else KILLERS.get(code, "Golden Freddy, or the night was abandoned" if not code else f"code {code}")
        man = dict(schema=SCHEMA, label=label, started=started, seconds=round(last.t_read - first.t_read, 2),
                   night_clock=last.clock_sec, won=code == 100, killer=killer,
                   roster=roster_of(first), states=n_states, states_torn=n_torn, loops_missed=n_skipped,
                   content_rect=rect, final_counters=c, **media_stats)
        (folder / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
        done.append(folder)
        print(f"[REC] {folder.name}: {man['seconds']:.0f} s, clock {man['night_clock']:.1f} s, {man.get('frames')} frames, "
              f"{n_states} states ({n_torn} torn, {n_skipped} loops missed), {'won' if man['won'] else 'killed by ' + str(killer)}, audio peak {man.get('audio_peak')}"
              f"{', AUDIO ERROR ' + str(man['audio_error']) if man.get('audio_error') else ''}", flush=True)
        if on_night is not None:
            on_night(folder, man)
        folder = None

    try:
        while not (stop is not None and stop.is_set()):
            if folder is None and not media.is_alive():  # it stopped in the middle of a night once: the next nights need a new one
                print("[REC] the video process stopped; starting another", flush=True)
                folder_q, stats_q, night.value = ctx.Queue(), ctx.Queue(), 0
                media = ctx.Process(target=_media_process, args=(night, folder_q, hwnd, halt, codec, capture, pid, stats_q), daemon=True)
                media.start()
            loop = reader.loop_count() if folder is not None else None
            if folder is not None and loop == prev_loop and time.perf_counter() - last.t_read < 0.3:
                time.sleep(0.0005)
                continue  # (a night that was won can leave its loop counter behind in memory: then a whole snapshot tells)
            if folder is not None:
                time.sleep(SETTLE_S)
            snap = reader.snapshot()
            if snap is None:
                if folder is not None and time.perf_counter() - last.t_read > 0.3:  # leaving the night: loading
                    close_night()
                    if nights and len(done) >= nights:
                        break
                if find_game_pid() is None:
                    print("[REC] the game closed")
                    break
                time.sleep(0.05)
                continue
            if snap.in_night and folder is not None and snap.loop == prev_loop:  # the game stands still
                continue
            if snap.in_night and folder is not None and snap.loop < prev_loop:  # a new night without a menu in between
                close_night()
            if snap.in_night and folder is None:
                # the first reading of a night can still carry the menu's loop count, thousands ahead: start on the second one
                fresh, entered = not 0 <= snap.loop - entered <= 60, snap.loop
                if fresh:
                    time.sleep(0.002)
                    continue
                if shutil.disk_usage(out).free < MIN_FREE_GB * 1e9:
                    print(f"[REC] less than {MIN_FREE_GB:.0f} GB free: stopping")
                    break
                started = datetime.now().astimezone().isoformat(timespec="seconds")
                nid += 1
                folder = out / f"{datetime.now():%Y%m%d_%H%M%S}"
                folder.mkdir()
                from ucnrl.bridge.capture import find_ucn_window

                w = find_ucn_window()
                hwnd.value, rect = (w.hwnd, w.content_rect) if w is not None else (0, None)
                folder_q.put((str(folder), snap.t_read))
                night.value = nid
                fh = gzip.open(folder / "state.jsonl.gz", "wt", encoding="utf-8", compresslevel=2)
                enc, first, n_states, n_torn, n_skipped, scare = StateEncoder(), snap, 0, 0, 0, 0
                inputs = InputLog(folder / "inputs.csv", hwnd)
                inputs.start()
                prev_loop = snap.loop
            elif not snap.in_night and folder is not None:
                close_night()
                if nights and len(done) >= nights:
                    break
            if folder is None:
                time.sleep(0.05)
                continue
            n_skipped += max(0, snap.loop - prev_loop - 1)
            prev_loop, last, scare = snap.loop, snap, int(snap.c("jumpscare", 0) or scare)
            n_states += 1
            n_torn += snap.torn
            fh.write(json.dumps(enc.encode(snap), separators=(",", ":")) + "\n")
    except KeyboardInterrupt:
        pass
    finally:
        if folder is not None:
            close_night()
        halt.set()
        media.join(timeout=10.0)
        if media.is_alive():
            media.terminate()
        reader.close()
    return done


def main(argv: Optional[Tuple[str, ...]] = None) -> None:
    p = argparse.ArgumentParser(description="Record live UCN nights (video, game sound, memory, inputs). Sends no input.")
    p.add_argument("--out", type=str, default=str(DEFAULT_OUT))
    p.add_argument("--nights", type=int, default=0, help="Stop after this many nights (0 = until Ctrl+C)")
    p.add_argument("--label", type=str, default="", help="Free text kept in each manifest (who plays, why)")
    p.add_argument("--codec", choices=("auto", "h264_nvenc", "libx264"), default="auto")
    p.add_argument("--capture", choices=("auto", "dxgi", "gdi"), default="auto")
    a = p.parse_args(argv)
    print(f"[REC] waiting for nights; saving to {a.out} (Ctrl+C stops)")
    record(Path(a.out), nights=a.nights, codec=a.codec, capture=a.capture, label=a.label)


if __name__ == "__main__":
    main()
