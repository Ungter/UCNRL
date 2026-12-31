"""Read recorded nights (``ucnrl.bridge.recorder``) and check that picture, sound, memory and inputs line up.

    python -m ucnrl.bridge.recording NIGHT_DIR [NIGHT_DIR ...]      one quality report per night
    python -m ucnrl.bridge.recording NIGHT_DIR --overlay OUT_DIR    also draw memory's boxes on sample frames

No Windows API is used, so recordings can be read on the training machine.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np

from ucnrl.bridge.recorder import StateDecoder
from ucnrl.bridge.ucn_memory import GAME_W, UCNSnapshot


def _csv(path: Path) -> List[dict]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


# The picture is older than the memory read next to it: one game step normally, three for the first seconds of some nights
# (the game's present queue starts full). ``picture_lags`` measures it from the clock drawn in the HUD; this is the default.
PICTURE_LAG = 1


class Night:
    def __init__(self, folder) -> None:
        self.dir = Path(folder)
        self.manifest: dict = json.loads((self.dir / "manifest.json").read_text(encoding="utf-8"))
        rows = _csv(self.dir / "frames.csv")
        self.frame_t = np.array([float(r["present"]) for r in rows])
        self.frame_loop = np.array([int(r["loop"]) for r in rows], dtype=np.int64)

    def states(self) -> Iterator[UCNSnapshot]:
        """Every recorded game loop as the snapshot the live bridge would have read."""
        dec = StateDecoder()
        with gzip.open(self.dir / "state.jsonl.gz", "rt", encoding="utf-8") as fh:
            for line in fh:
                yield dec.decode(json.loads(line))

    def frames(self) -> Iterator[np.ndarray]:
        """Video frames in order, 720 x 1280 x 3 BGR uint8."""
        import av

        with av.open(str(self.dir / "video.mkv")) as box:
            for f in box.decode(video=0):
                yield f.to_ndarray(format="bgr24")

    def audio(self) -> Tuple[np.ndarray, int, float]:
        """(samples [n, 2] float32, rate, perf_counter time of sample 0)."""
        import soundfile as sf

        pcm, rate = sf.read(str(self.dir / "audio.flac"), dtype="float32", always_2d=True)
        rows = _csv(self.dir / "audio.csv")
        return pcm, rate, float(rows[0]["t"]) if rows else 0.0

    def inputs(self) -> List[Tuple[float, str, str, str]]:
        return [(float(r["t"]), r["event"], r["a"], r["b"]) for r in _csv(self.dir / "inputs.csv")]

    def state_for_frame(self, state_loops: np.ndarray, lag=PICTURE_LAG) -> np.ndarray:
        """Index of the state each video frame shows: the last recorded loop <= the frame's loop count - ``lag`` (one number,
        or one per frame from ``picture_lags``)."""
        return np.clip(np.searchsorted(state_loops, self.frame_loop - lag, side="right") - 1, 0, len(state_loops) - 1)


def on_screen_box(a, scroll_x: int, coef: float = 1.0) -> Tuple[int, int, int, int]:
    """Active -> (x0, y0, x1, y1) in 1280x720 pixels; ``coef`` = how far its layer moves with the office pan."""
    k = 1280.0 / GAME_W
    x0, y0 = a.x - a.hot_x - coef * scroll_x, a.y - a.hot_y
    return int(x0 * k), int(y0 * k), int((x0 + a.w) * k), int((y0 + a.h) * k)


# Game counter that shows each toggle key's effect
KEY_EFFECTS = (("A", "left door status"), ("D", "right door status"), ("W", "upper door staus"), ("F", "side door status"),
               ("SPACE", "fan on/off"))


def key_delays(night: Night, snaps: List[UCNSnapshot]) -> Dict[str, List[int]]:
    """Game loops from a physical key press to the first state that shows its effect (at most 30 loops later)."""
    t = np.array([s.t_read for s in snaps])
    out: Dict[str, List[int]] = {}
    keys = dict(KEY_EFFECTS)
    for when, event, key, _ in night.inputs():
        if event != "down" or key not in keys:
            continue
        i = int(np.searchsorted(t, when))
        if i == 0 or i >= len(snaps):
            continue
        name, before = keys[key], snaps[i - 1]
        for s in snaps[i:i + 30]:
            if s.counters.get(name) != before.counters.get(name):
                out.setdefault(key, []).append(s.loop - before.loop)
                break
    return out


def _flip_state(s: UCNSnapshot):
    a = s.active("Active 15")  # the monitor's flip animation
    return (a.image, a.visible) if a is not None else None


def decision_delays(night: Night, snaps: List[UCNSnapshot], player_log: Path) -> Dict[str, List[int]]:
    """Extra game frames between the policy's decision and its effect, in the sim's unit (``action_delay_frames``).

    The sim applies an action on the frame after the one it was decided on: effect loop = decision loop + 1 + delay. Keys
    only: doors, vents and fan by their counters, the monitor by the start of its flip. Decisions the game was already
    showing, and effects later than 30 loops (a dropped press that had to be sent again), are left out.
    """
    loops = np.array([s.loop for s in snaps])
    t0, t1 = snaps[0].t_read, snaps[-1].t_read
    out: Dict[str, List[int]] = {}
    prev: Optional[list] = None
    with Path(player_log).open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            act = r.get("act")
            if act is None or "loop" not in r or not t0 <= r["q"] <= t1:
                prev = None if act is None else prev
                continue
            i = int(np.searchsorted(loops, r["loop"]))
            if prev is not None and i < len(snaps):
                for head, (key, name) in enumerate(KEY_EFFECTS):
                    if act[head] != prev[head] and snaps[i].counters.get(name) != act[head]:
                        for s in snaps[i:i + 30]:
                            if s.counters.get(name) == act[head]:
                                out.setdefault(key, []).append(s.loop - r["loop"] - 1)
                                break
                if act[9] == 1 and prev[9] != 1:
                    before = _flip_state(snaps[i])
                    for s in snaps[i:i + 30]:
                        if _flip_state(s) != before:
                            out.setdefault("S", []).append(s.loop - r["loop"] - 1)
                            break
            prev = act
    return out


def picture_lags(night: Night, snaps: List[UCNSnapshot], window: int = 200) -> Tuple[np.ndarray, float, int]:
    """(lag in game loops for every video frame, share of read frames that then match memory, frames read).

    Reads seconds and tenths of the clock drawn in the picture and picks, per ``window`` frames, the lag at which they agree
    with memory most often. The minutes digit is ignored: camera static and the mask often spoil it.
    """
    import cv2

    from ucnrl.bridge.hud_ocr import ClickteamHUDOCR

    n = len(night.frame_t)
    lags = np.full(n, PICTURE_LAG, dtype=np.int64)
    ocr = ClickteamHUDOCR()
    if not ocr.ready:
        return lags, 0.0, 0
    drawn = np.full(n, -1)
    for i, img in enumerate(night.frames()):
        v = ocr.read_clock_sec(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)) if i < n else None
        if v is not None:
            drawn[i] = int(round(v * 10)) % 100
    tenths = np.array([int(round(s.clock_sec * 10)) % 100 for s in snaps])
    loops = np.array([s.loop for s in snaps])
    read = drawn >= 0
    same = np.array([tenths[night.state_for_frame(loops, k)] == drawn for k in range(6)])
    cur = PICTURE_LAG
    for w0 in range(0, n, window):
        w = slice(w0, w0 + window)
        if read[w].sum() >= 20:
            score = (same[:, w] & read[w]).sum(1)
            if score.max() > score[cur]:
                cur = int(score.argmax())
        lags[w] = cur
    ok = same[lags, np.arange(n)] & read
    return lags, float(ok.sum() / max(1, read.sum())), int(read.sum())


def _delays(d: Dict[str, List[int]]) -> dict:
    return {k: {"n": len(v), "median": float(np.median(v)), "p90": float(np.percentile(v, 90)), "max": int(max(v))} for k, v in d.items()}


def check(folder) -> dict:
    n = Night(folder)
    snaps = list(n.states())
    loops = np.array([s.loop for s in snaps])
    dt = np.diff(n.frame_t)
    pcm, rate, a0 = n.audio()
    secs = max(1e-6, n.frame_t[-1] - n.frame_t[0]) if len(n.frame_t) > 1 else 1e-6
    lags, agree, read = picture_lags(n, snaps)
    shown = np.diff(n.frame_loop)
    rep = {
        "night": n.dir.name, "seconds": n.manifest["seconds"], "clock": n.manifest["night_clock"], "won": n.manifest["won"], "killer": n.manifest.get("killer"),
        "video_fps": round(len(n.frame_t) / secs, 2), "video_gaps_over_50ms": int((dt > 0.05).sum()),
        "game_loops_without_a_frame_pct": round(100 * float(np.maximum(shown - 1, 0).sum()) / max(1, n.frame_loop[-1] - n.frame_loop[0]), 2),
        "states_per_loop_pct": round(100 * len(snaps) / max(1, loops[-1] - loops[0] + 1), 2),
        "torn_pct": round(100 * float(np.mean([s.torn for s in snaps])), 2),
        "audio_seconds": round(len(pcm) / rate, 2), "audio_padded_s": round(n.manifest.get("audio_padded", 0) / rate, 3),
        "audio_peak": n.manifest.get("audio_peak"), "audio_starts_after_video_ms": round(1000 * (a0 - n.frame_t[0]), 1),
        "picture_lag_loops": {int(k): int(v) for k, v in zip(*np.unique(lags, return_counts=True))}, "picture_agrees_pct": round(100 * agree, 1), "clock_frames_read": read,
        "key_to_effect_loops": _delays(key_delays(n, snaps)),
        "size_mb": round(sum(f.stat().st_size for f in n.dir.iterdir()) / 1e6, 1),
    }
    for log in sorted(n.dir.parent.glob("player_*.jsonl")):  # the player's own log, if it played this night
        d = decision_delays(n, snaps, log)
        if d:
            rep["decision_delay_frames"] = _delays(d)
    return rep


def overlay(folder, out: Path, every_s: float = 5.0) -> int:
    """Draw every visible object of a sprite's size on sample frames: the quick look that says the labels sit right."""
    import cv2

    n = Night(folder)
    snaps = list(n.states())
    idx = n.state_for_frame(np.array([s.loop for s in snaps]))
    out.mkdir(parents=True, exist_ok=True)
    step, made = max(1, int(every_s * 60)), 0
    for i, img in enumerate(n.frames()):
        if i % step or i >= len(idx):
            continue
        s = snaps[idx[i]]
        img = img.copy()
        for name, lst in s.actives.items():
            for a in lst:
                x0, y0, x1, y1 = on_screen_box(a, s.scroll_x)
                if not a.visible or x1 <= 0 or x0 >= 1280 or y1 <= 0 or y0 >= 720 or (x1 - x0) > 1000 or (x1 - x0) < 6:
                    continue
                cv2.rectangle(img, (x0, y0), (x1, y1), (0, 255, 255), 1)
                cv2.putText(img, name, (max(0, x0), max(10, y0 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.putText(img, f"memory clock {s.clock_sec:.1f}s loop {s.loop} scroll {s.scroll_x}", (10, 710), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 0), 1, cv2.LINE_AA)
        cv2.imwrite(str(out / f"{n.dir.name}_{i:06d}.jpg"), img)
        made += 1
    return made


def main() -> None:
    p = argparse.ArgumentParser(description="Check recorded UCN nights")
    p.add_argument("nights", nargs="+")
    p.add_argument("--overlay", type=str, default="", help="Also write sample frames with memory's object boxes here")
    a = p.parse_args()
    for d in a.nights:
        print(json.dumps(check(d), indent=1), flush=True)
        if a.overlay:
            print(f"{overlay(d, Path(a.overlay))} overlay frames in {a.overlay}")


if __name__ == "__main__":
    main()
