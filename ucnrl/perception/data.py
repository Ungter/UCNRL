"""Turn recorded nights into training examples: pictures with visible-cue labels, sound with audible-cue labels.

    python -m ucnrl.perception.data recordings/session* --out recordings/shards

One folder per night: ``frames.bin`` (JPEG pictures, 640x360), ``vision.npz`` (offsets, labels, state) and ``audio.npz``
(log-mel sound at 100 steps a second, labels). A night is either training or validation as a whole (``is_val``), never both:
neighbouring frames are near copies of each other.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from ucnrl.bridge.cues import AUDIO_CUES, VISUAL_CUES, memory_cues
from ucnrl.bridge.recording import Night, picture_lags
from ucnrl.bridge.ucn_state import build_obs, decode_state
from ucnrl.paths import ROOT

SHARD_VERSION = 6  # 3: the screen's movement from the game, nothing on the desk is labelled during it; 4: the Toys only on screen; 5: only coins in the picture, the office pan while a camera is up; 6: nothing is seen behind Funtime Chica's flash
FRAME_W, FRAME_H = 640, 360
EVERY = 6          # keep every 6th frame (10 a second) ...
AROUND_CHANGE = 2  # ... and this many frames on both sides of any change in a visible cue

# Slots read from the picture: the ventilation warning and darkness, noise and usage bars, flashlight-disabled and similar
# states with a visible sign, mask, monitor state, system, camera, every visible cue, and the office pan. Not here: digits
# (clock, power, coins, temperature: ``hud_ocr`` reads them) and the player's own switches (doors, fan, tools), which it knows.
VISION_SLOTS: Tuple[int, ...] = (12, 13, 17, 18, 24, 25) + tuple(range(41, 56)) + VISUAL_CUES + (147,)
# Slots read from the sound. XOR, the Toys and Withered Bonnie are also seen, but often heard first.
AUDIO_SLOTS: Tuple[int, ...] = AUDIO_CUES + (61, 63, 65, 77, 81, 83, 105)
MEL_BANDS, MEL_HOP, MEL_WIN, MEL_RATE = 64, 480, 2048, 48000


def is_val(name: str, share: float = 0.2) -> bool:
    """Fixed split by night name, so a night never moves between training and validation."""
    return int(hashlib.sha1(name.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < share


def _mel_filters(n_fft: int = MEL_WIN, bands: int = MEL_BANDS, rate: int = MEL_RATE, lo: float = 60.0, hi: float = 16000.0) -> np.ndarray:
    mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)  # noqa: E731
    pts = 700.0 * (10.0 ** (np.linspace(mel(lo), mel(hi), bands + 2) / 2595.0) - 1.0)
    f = np.fft.rfftfreq(n_fft, 1.0 / rate)
    up = (f[None] - pts[:-2, None]) / (pts[1:-1] - pts[:-2])[:, None]
    down = (pts[2:, None] - f[None]) / (pts[2:] - pts[1:-1])[:, None]
    return np.maximum(0.0, np.minimum(up, down)).astype(np.float32)


_MEL = None


def log_mel(pcm: np.ndarray, before: Optional[np.ndarray] = None) -> np.ndarray:
    """[n, 2] sound -> [steps, 2, bands] log-mel, one step per 10 ms; step t uses only samples up to its own end (causal).
    ``before``: the MEL_WIN - MEL_HOP samples played before it (silence if omitted), for sound that comes in pieces."""
    global _MEL
    if _MEL is None:
        _MEL = _mel_filters().T
    pad = np.concatenate([np.zeros((MEL_WIN - MEL_HOP, 2)) if before is None else before, pcm]).astype(np.float32)
    steps = len(pcm) // MEL_HOP
    win = np.hanning(MEL_WIN).astype(np.float32)
    out = np.empty((steps, 2, MEL_BANDS), np.float32)
    for ch in range(2):
        x = np.lib.stride_tricks.sliding_window_view(pad[:, ch], MEL_WIN)[::MEL_HOP][:steps]
        for a in range(0, steps, 2000):
            p = np.abs(np.fft.rfft(x[a:a + 2000] * win, axis=1)) ** 2
            out[a:a + 2000, ch] = np.log(p.astype(np.float32) @ _MEL + 1e-6)
    return out


def _labels(night: Night) -> Tuple[np.ndarray, np.ndarray, list]:
    """Per recorded state: what could be seen (mask and static applied), what is true (for sounds), and the snapshots."""
    seen, true, snaps = [], [], []
    for s in night.states():
        st = decode_state(s)
        cue = memory_cues(s, st)
        seen.append(build_obs(st, cue, mask_blind=True, cam_static=True)[0])
        true.append(build_obs(st, cue)[0])
        snaps.append(s)
    return np.asarray(seen, np.float32), np.asarray(true, np.float32), snaps


def extract(folder, out: Path, force: bool = False) -> dict:
    import cv2

    night = Night(folder)
    dst = Path(out) / night.dir.name
    if (dst / "audio.npz").exists() and not force:
        z = np.load(dst / "vision.npz")
        if int(z["version"]) == SHARD_VERSION:
            return {"night": night.dir.name, "frames": len(z["labels"]), "cached": True}
    dst.mkdir(parents=True, exist_ok=True)
    seen, true, snaps = _labels(night)
    loops = np.array([s.loop for s in snaps])
    lags, agree, _ = picture_lags(night, snaps)
    idx = night.state_for_frame(loops, lags)
    dead = next((i for i, s in enumerate(snaps) if s.c("jumpscare") not in (0, 100)), len(snaps))  # no jumpscare pictures
    lab = seen[idx][:, list(VISION_SLOTS)]
    keep = np.zeros(len(idx), dtype=bool)
    keep[::EVERY] = True
    change = np.nonzero((np.abs(np.diff(lab, axis=0)) > 0.3).any(1))[0]
    for d in range(-AROUND_CHANGE + 1, AROUND_CHANGE + 1):
        keep[np.clip(change + d, 0, len(idx) - 1)] = True
    keep &= idx < dead
    keep[:1] = False  # in the first sessions this frame still showed the loading screen
    offsets, rows, pos = [0], [], 0
    with (dst / "frames.bin").open("wb") as fh:
        for i, img in enumerate(night.frames()):
            if i >= len(idx) or not keep[i]:
                continue
            ok, jpg = cv2.imencode(".jpg", cv2.resize(img, (FRAME_W, FRAME_H), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 92])
            assert ok
            fh.write(jpg.tobytes())
            pos += len(jpg)
            offsets.append(pos)
            rows.append(i)
    rows = np.asarray(rows, dtype=np.int64)
    np.savez_compressed(dst / "vision.npz", version=SHARD_VERSION, offsets=np.asarray(offsets, np.int64), slots=np.asarray(VISION_SLOTS),
                        labels=lab[rows].astype(np.float16), clock=np.array([snaps[k].clock_sec for k in idx[rows]], np.float32),
                        agree=agree)
    pcm, rate, t0 = night.audio()
    assert rate == MEL_RATE
    mel = log_mel(pcm)
    t = t0 + (np.arange(len(mel)) + 1) * MEL_HOP / rate  # when the last sample of the step was played
    ts = np.array([s.t_read for s in snaps])
    j = np.clip(np.searchsorted(ts, t, side="right") - 1, 0, len(ts) - 1)
    end = int(np.searchsorted(t, ts[min(dead, len(ts) - 1)]))
    np.savez_compressed(dst / "audio.npz", version=SHARD_VERSION, mel=mel[:end].astype(np.float16), slots=np.asarray(AUDIO_SLOTS),
                        labels=true[j][:end][:, list(AUDIO_SLOTS)].astype(np.float16))
    return {"night": night.dir.name, "frames": len(rows), "audio_s": round(end / 100, 1), "agree": round(agree, 3),
            "mb": round(sum(f.stat().st_size for f in dst.iterdir()) / 1e6, 1)}


def find_nights(patterns: List[str], any_colours: bool = False) -> List[Path]:
    """Recorded nights in these folders. Those in the game's own colours (from 2026-12-31 on) are for fused.py only (``any_colours``): the six older networks learned from the
    clipped picture of an HDR desktop and still get that one at play."""
    import json

    out = []
    for p in patterns:
        for d in sorted(glob.glob(p)):
            out += [Path(d)] if (Path(d) / "manifest.json").exists() else [f.parent for f in sorted(Path(d).glob("*/manifest.json"))]
    return [d for d in out if any_colours or not json.loads((d / "manifest.json").read_text(encoding="utf-8")).get("true_colors")]


def main() -> None:
    p = argparse.ArgumentParser(description="Recorded nights -> training shards")
    p.add_argument("nights", nargs="+", help="night folders, or sessions holding them (globs work)")
    p.add_argument("--out", type=str, default=str(ROOT / "recordings" / "shards"))
    p.add_argument("--force", action="store_true")
    p.add_argument("--min-seconds", type=float, default=5.0)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    import json
    from concurrent.futures import ProcessPoolExecutor

    todo = [d for d in find_nights(a.nights) if json.loads((d / "manifest.json").read_text(encoding="utf-8"))["seconds"] >= a.min_seconds]
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(extract, d, Path(a.out), a.force) for d in todo]
        for d, f in zip(todo, futs):
            try:
                r = f.result()
                print(r, "VAL" if is_val(r["night"]) else "", flush=True)
            except Exception as e:  # one broken night must not lose the rest
                print(f"{d.name}: FAILED {e!r}", flush=True)


if __name__ == "__main__":
    main()
