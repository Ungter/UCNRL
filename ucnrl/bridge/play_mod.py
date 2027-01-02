"""Play Steam Ultimate Custom Night with the policy fed live game state from memory, and watch it.

The "mod" reads UCN's own variables out of the running game every tick (read-only, see
``ucn_memory.py``), turns them into the same 147-dim observation the simulator produces
(``ucn_state.py``) and drives the game through the existing smooth SendInput controller.
A live HUD window shows the game state the model receives and the action it takes.

Sources (``--state``):
  hybrid  (default) memory for every verified variable, vision/audio perception for the rest
  memory  memory only (unmapped character cues stay 0): isolates policy bugs from perception bugs

Night start/end is detected from memory, so the policy re-arms itself each night (``--manual-arm``
restores the F6 flow).  Hotkeys: F6 arm/re-arm, F7 pause, F8 emergency stop (releases all keys).
Default is a dry run: nothing is sent to the game until ``--live``.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

from ucnrl.agents.policy import check_mem_version, policy_from_state_dict
from ucnrl.bridge.capture import Win32ScreenCapturer, create_capturer, find_ucn_window
from ucnrl.bridge.collect import READY
from ucnrl.bridge.controller import (
    KEY_HOLD_S,
    VK_F6,
    VK_F7,
    VK_F8,
    AsyncInputRunner,
    FlipTimer,
    SmoothSendInputController,
    is_vk_pressed,
    set_focus_guard,
    VIEW_NEAR,
    view_speed,
)
from ucnrl.bridge.coords import DEFAULT_CALIB_PATH, SKIP_BTN_TPL_PATH, load_points
from ucnrl.bridge.cues import CUE_ACTIVES, CUE_DETAIL, Averted, Curse, Jaws, Stays, Unheard, has_death_coin, memory_cues, memory_mask, memory_targets, nightmarionne_place
from ucnrl.bridge.own import cam_pan
from ucnrl.bridge.recorder import roster_of
from ucnrl.bridge.ucn_memory import UCNMemoryReader, find_game_pid, raise_priority
from ucnrl.bridge.ucn_state import (
    M_FLASH_ON,
    M_MON,
    M_OFF,
    DeskMemory,
    GAME_TO_BASE,
    STATE_ACTIVES,
    ControllerStateSync,
    MemoryGameState,
    MonitorToggleGuard,
    NightClock,
    build_mask,
    build_obs,
    coverage_report,
    decode_state,
    sync_perception,
)
from ucnrl.perception.coins import CoinFinder
from ucnrl.perception.hud import Thermometer
from ucnrl.perception.outpost import COUNT, MS
from ucnrl.sim import constants as K
from ucnrl.sim.reflex import PlushtrapReflex, TracedReflex
from ucnrl.sim.public_memory import PublicMemory
from ucnrl.viz.live_viewer import discover_checkpoints

TOOL_NAMES = ("none", "GEN", "SILENT VENT", "HEATER", "POWER AC", "MUSIC BOX")
SYS_NAMES = ("CAMS", "VENTS", "DUCTS")
OFF_NAMES = {v: n[4:] for n, v in vars(K).items() if n.startswith("OFF_") and isinstance(v, int)}
MON_NAMES = {v: n[5:] for n, v in vars(K).items() if n.startswith("MACT_") and isinstance(v, int)}
HEAD_LABELS = ("L-DOOR", "R-DOOR", "F-VENT", "S-VENT", "FAN", "TOOL", "MASK", "FLASH")

PANEL_W, PANEL_H = 560, 360
GREEN, RED, GREY, CYAN, YELLOW, WHITE = (90, 230, 120), (70, 70, 235), (120, 125, 135), (230, 210, 80), (60, 210, 255), (225, 230, 235)


class ModHudWindow:
    """Tkinter window that shows a BGR image (no OpenCV GUI needed)."""

    def __init__(self, title: str) -> None:
        import tkinter as tk
        from PIL import Image, ImageTk

        self._Image, self._ImageTk = Image, ImageTk
        self.closed = False
        self.root = tk.Tk()
        self.root.title(title)
        self.root.configure(bg="#0b0f17")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.lbl = tk.Label(self.root, bg="#0b0f17")
        self.lbl.pack()
        self._photo = None

    def _on_close(self) -> None:
        self.closed = True

    def show(self, bgr: np.ndarray) -> None:
        if self.closed:
            return
        self._photo = self._ImageTk.PhotoImage(image=self._Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        self.lbl.configure(image=self._photo)
        try:
            self.root.update_idletasks()
            self.root.update()
        except Exception:
            self.closed = True

    def pump(self) -> None:
        """Keep the window responsive while no new image is drawn."""
        if self.closed:
            return
        try:
            self.root.update()
        except Exception:
            self.closed = True

    def close(self) -> None:
        try:
            self.root.destroy()
        except Exception:
            pass


def describe_action(act: Optional[List[int]]) -> str:
    if act is None:
        return "-"
    parts = [HEAD_LABELS[i] for i in (0, 1, 2, 3) if act[i]]
    if not act[4]:
        parts.append("FAN OFF")
    if act[5]:
        parts.append(f"TOOL={TOOL_NAMES[act[5]]}")
    if act[6]:
        parts.append("MASK")
    if act[7]:
        parts.append("FLASH")
    if act[8]:
        parts.append(f"OFF:{OFF_NAMES.get(act[8], act[8])}")
    if act[9]:
        parts.append(f"MON:{MON_NAMES.get(act[9], act[9])}")
    return " ".join(parts) or "idle"


def _txt(img: np.ndarray, s: str, x: int, y: int, color=WHITE, scale: float = 0.45) -> None:
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def _chip(img: np.ndarray, label: str, on: bool, x: int, y: int) -> int:
    w = 10 + 8 * len(label)
    cv2.rectangle(img, (x, y - 14), (x + w, y + 5), GREEN if on else (45, 50, 60), -1 if on else 1)
    _txt(img, label, x + 5, y, (15, 20, 25) if on else GREY, 0.4)
    return x + w + 6


def render_panel(st: MemoryGameState, status: str, act: Optional[List[int]], ctrl_desc: str, alerts: List[str],
                 fixes: List[str], read_ms: float, loop_ms: float, source: str, vision_ms: float = 0.0) -> np.ndarray:
    img = np.full((PANEL_H, PANEL_W, 3), (23, 17, 11), dtype=np.uint8)
    col = GREEN if status.startswith("LIVE") else (YELLOW if status.startswith("DRY") else GREY)
    vis = f"  vision {vision_ms:.0f}ms" if vision_ms else ""
    _txt(img, f"[{status}]  state={source}  mem {read_ms:.1f}ms  loop {loop_ms:.1f}ms{vis}", 10, 20, col, 0.45)
    if not st.in_night:
        _txt(img, "Waiting for a night to start (menu / game over).", 10, 60, GREY, 0.5)
        return img
    hour = 12 if st.hour == 0 else st.hour
    m, s = divmod(st.clock_sec, 60.0)
    _txt(img, f"{hour} AM   {int(m)}:{s:04.1f}   frame {st.frame}", 10, 46, WHITE, 0.55)
    _txt(img, f"POWER {st.power:6.2f}%   USAGE {st.usage}/6   NOISE {st.noise}/6   COINS {st.faz_coins}", 10, 70, CYAN, 0.47)
    vf = max(0.0, min(1.0, st.vent / 500.0))
    cv2.rectangle(img, (70, 80), (270, 92), (60, 60, 60), 1)
    cv2.rectangle(img, (70, 80), (70 + int(200 * vf), 92), GREEN if st.vent >= 150 else RED, -1)
    _txt(img, "VENT", 10, 91, WHITE, 0.42)
    _txt(img, f"{st.vent:.0f}/500   scroll {st.scroll_game}/580", 280, 91, GREY, 0.42)
    x = 10
    for label, on in (("L-DOOR", st.left_door), ("R-DOOR", st.right_door), ("F-VENT", st.front_vent),
                      ("S-VENT", st.side_vent), ("FAN", st.fan), ("MASK", st.mask_target), ("MON", st.mon_up)):
        x = _chip(img, label, on, x, 118)
    view = f"{SYS_NAMES[st.sys_view]}" + (f" CAM {st.cam_id + 1:02d}" if st.sys_view == K.SYS_CAMS else "")
    snare = "-" if st.vent_snare is None else ("L", "TOP", "R")[st.vent_snare]
    _txt(img, f"TOOL {TOOL_NAMES[st.tool]:<11} MONITOR {'UP ' + view if st.mon_up else 'down'}   SNARE {snare}", 10, 142, WHITE, 0.45)
    cv2.line(img, (10, 152), (PANEL_W - 10, 152), (60, 60, 70), 1)
    _txt(img, "MODEL", 10, 172, YELLOW, 0.47)
    _txt(img, describe_action(act)[:62], 70, 172, YELLOW, 0.45)
    _txt(img, f"input: {ctrl_desc[:70]}", 10, 192, GREY, 0.4)
    if alerts:
        _txt(img, "vision: " + " ".join(alerts)[:72], 10, 210, (255, 200, 120), 0.4)
    cv2.line(img, (10, 220), (PANEL_W - 10, 220), (60, 60, 70), 1)
    named = [(k, v) for k, v in st.named.items() if v]
    for i, (k, v) in enumerate(named[:20]):
        cx, cy = 10 + (i % 2) * 275, 240 + (i // 2) * 17
        _txt(img, f"{k[:20]}: {v:g}" if isinstance(v, float) else f"{k[:20]}: {v}", cx, cy, WHITE, 0.4)
    if fixes:
        _txt(img, "resynced from game: " + ",".join(fixes), 10, PANEL_H - 10, RED, 0.4)
    return img


class Recorder:
    """JSON-lines log: full counters on frame change, then only the counters that changed."""

    def __init__(self, path: Path, with_actives: bool) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = path.open("w", encoding="utf-8")
        self.with_actives = with_actives
        self._prev_c: Dict[str, object] = {}
        self._prev_a: Dict[str, object] = {}
        self._frame = None

    def write(self, snap, st: MemoryGameState, act: Optional[List[int]], extra: Optional[dict] = None) -> None:
        full = snap.frame_key != self._frame
        self._frame = snap.frame_key
        rec = {"t": round(snap.t_wall, 4), "q": round(snap.t_read, 6), "loop": snap.loop, "clock": st.clock_sec, "frame": st.frame, "scroll": snap.scroll_x,
               "act": act, "full": full}
        if extra:
            rec.update(extra)
        rec["c"] = snap.counters if full else {k: v for k, v in snap.counters.items() if self._prev_c.get(k) != v}
        self._prev_c = dict(snap.counters)
        if self.with_actives:
            cur = {n: [[a.x, a.y, a.flags, list(a.values)] for a in lst] for n, lst in snap.actives.items()}
            rec["a"] = cur if full else {k: v for k, v in cur.items() if self._prev_a.get(k) != v}
            self._prev_a = cur
        self.fh.write(json.dumps(rec, separators=(",", ":")) + "\n")

    def close(self) -> None:
        self.fh.close()


SKIP_BTN_THRESHOLD = 0.6  # SKIP template: >=0.89 on every ad variant seen, <=0.32 on all other frames
# Obs slots filled by the office/camera detectors (audio cues 69-73, 75, 76, 95 are left alone).
VISION_OFFICE_OBS = (59, 61, 63, 65, 66, 67, 68, 74, 80, 81, 82, 84, 86, 87, 88, 89, 90, 91, 92, 93,
                     99, 100, 101, 106, 107, 108, 110)


def skip_button_score(img: np.ndarray, tpl: Optional[np.ndarray]) -> float:
    """Match El Chip's SKIP button at its fixed spot. Every ad variant (orange buffet, purple pinata, ...)
    shares that button, unlike the ad artwork the perception's El Chip check keys on."""
    if tpl is None:
        return 0.0
    roi = cv2.cvtColor(img[540:640, 555:730], cv2.COLOR_BGR2GRAY)
    return float(cv2.minMaxLoc(cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED))[1])


def blind_vision_under_ad(out: dict) -> None:
    """The ad covers the whole screen and its artwork trips other detectors (Lolbit, Bonnet, Toy Chica,
    Nightmarionne...): drop every visual detection, flag El Chip and leave only the skip as an office action."""
    obs, mask = out["obs"], out["mask"]
    obs[0, list(VISION_OFFICE_OBS)] = 0.0
    obs[0, 111:] = 0.0
    obs[0, 96] = 1.0
    off0 = 20
    for a in range(K.NUM_OFFICE_ACTIONS):
        mask[0, off0 + a] = a in (K.OFF_NOOP, K.OFF_LOOK_LEFT, K.OFF_LOOK_RIGHT, K.OFF_DISMISS_EL_CHIP)
    out.update(alerts=["ELCHIP"], targets={}, elchip=True, nbb=False, mask_threat=False)


class VisionWorker(threading.Thread):
    """Capture + CV/audio perception off the 60 Hz control loop; publishes its latest result.

    With DXGI capture (~4 ms) plus the detectors (~11 ms) it keeps pace with the game's 60 FPS; with GDI
    BitBlt it drops to ~20 Hz.  Either way the memory + policy loop stays at 60 Hz and reads the latest
    result.  With ``perc=None`` it only grabs HUD preview frames.
    The worker owns ``perc``: memory truth and the actions sent are handed over through ``push``.
    """

    def __init__(self, cap: Win32ScreenCapturer, get_rect, perc=None, audio=None, audio_ok: bool = False,
                 preview_only_hz: float = 15.0) -> None:
        super().__init__(daemon=True, name="ucn-vision")
        self.cap, self.get_rect, self.perc, self.audio, self.audio_ok = cap, get_rect, perc, audio, audio_ok
        self.preview_dt = 1.0 / preview_only_hz
        self._lock = threading.Lock()
        self._state: Optional[MemoryGameState] = None
        self._acts: List[Tuple[List[int], bool, bool]] = []
        self._reset = False
        self._halt = threading.Event()
        self.out: Optional[dict] = None
        self.small: Optional[np.ndarray] = None
        self.cycle_ms = 0.0
        self._skip_tpl = cv2.imread(str(SKIP_BTN_TPL_PATH), cv2.IMREAD_GRAYSCALE) if SKIP_BTN_TPL_PATH.exists() else None
        self.ad_up = False
        self.ad_score = 0.0

    def push(self, st: MemoryGameState, act: Optional[List[int]] = None, ctrl_mask: bool = False,
             ctrl_flash: bool = False) -> None:
        with self._lock:
            self._state = st
            if act is not None:
                self._acts.append((act, ctrl_mask, ctrl_flash))

    def request_reset(self) -> None:
        with self._lock:
            self._reset = True
            self._acts = []
            self.out = None

    def stop(self) -> None:
        self._halt.set()

    def run(self) -> None:
        while not self._halt.is_set():
            t0 = time.perf_counter()
            with self._lock:
                st, acts, rst = self._state, self._acts, self._reset
                self._acts, self._reset = [], False
            perc = self.perc
            if rst and perc is not None:
                perc.reset()
                if self.audio is not None:
                    self.audio.reset()
            try:
                img = self.cap.grab_1280x720(self.get_rect())
            except Exception:
                time.sleep(0.05)
                continue
            in_night = st is not None and st.in_night
            self.ad_score = skip_button_score(img, self._skip_tpl) if in_night else 0.0
            self.ad_up = self.ad_score >= SKIP_BTN_THRESHOLD
            if perc is not None and in_night:
                for a, m, f in acts:
                    perc.update_from_action(a)
                    perc.mask, perc.flashlight = m, f
                sync_perception(perc, st)
                if self.audio is not None:
                    self.audio.set_night_time(st.clock_sec)
                obs_v, mask_v = perc.extract(img, audio=self.audio.snapshot() if self.audio_ok else None)
                sync_perception(perc, st)
                out = {
                    "obs": obs_v.cpu().numpy(), "mask": mask_v.cpu().numpy(), "alerts": list(perc.active_alerts),
                    "targets": dict(perc.dynamic_targets),
                    "elchip": bool(perc.elchip_vis), "nbb": bool(perc.nbb_vis),
                    "mask_threat": bool(perc.tb_vis or perc.tc_vis or perc.wb_vis or perc.gf_vis),
                    "has_dc": bool(perc.has_dc), "dc_used": bool(perc.dc_used),
                }
                if self.ad_up:
                    blind_vision_under_ad(out)
                with self._lock:
                    if not self._reset:
                        self.out = out
            self.small = cv2.resize(img, (640, 360))
            self.cycle_ms = (time.perf_counter() - t0) * 1000.0
            if perc is None or st is None or not st.in_night:
                time.sleep(max(0.0, self.preview_dt - (time.perf_counter() - t0)))


_LIVE_LOCK = None


# The night's first ~12 loops stutter (one pause of over 100 ms, then several at once) and swallow short key presses. A missed
# first raise spoiled the coin opening in 15 of 24 recorded nights, and a first decision at loop 18 often waited two seconds
# (the sims always start at 0): decide at once, but hold a first S until the game must have seen it.
START_LOOP, YOUNG_LOOPS, FIRST_S_HOLD_S = 3, 20, 0.35
LOOK_EDGE, LOOK_LEAVE = 4, 2  # the sims turn the view from the 4th look in a row (mouse travel 3 + 1); our glide takes 2.4 frames
SENSED = slice(59, 147)  # the observation slots the eyes and ears fill
FIRST_S_LOOP = 50  # without game memory: no S before this loop
BLIND_LOOPS = 12  # a night fades in from the loading screen, in which the eyes saw a dozen things that weren't there; the first raise takes 14
READ_AFTER_LOOP_S = 0.0015  # the game is done changing its objects this long after its loop counter moves


def wait_next_loop(reader, loop: int, timeout_s: float = 0.034) -> None:
    """Sleep until the game has finished its next step, so every decision starts right after a step.

    The next step begins ~14 ms later and the decision needs ~8, so its keys act on the very next frame (the sims' delay 0).
    On a free-running 60 Hz timer the same keys arrived anywhere from zero to three frames later.
    """
    end = time.perf_counter() + timeout_s
    while time.perf_counter() < end:
        now = reader.loop_count()
        if now is None:
            time.sleep(0.005)  # the night is being left
        elif now != loop:
            time.sleep(READ_AFTER_LOOP_S)
            return
        else:
            time.sleep(0.0005)


def acquire_live_lock() -> bool:
    """Allow only one process to drive the game's keyboard/mouse at a time (named Win32 mutex)."""
    global _LIVE_LOCK
    import ctypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateMutexW.restype = ctypes.c_void_p
    handle = k32.CreateMutexW(None, False, "Local\\UCNRL_live_input")
    if not handle:
        return True
    if ctypes.get_last_error() == 183:  # ERROR_ALREADY_EXISTS
        k32.CloseHandle(ctypes.c_void_p(handle))
        return False
    _LIVE_LOCK = handle
    return True


def main() -> None:
    p = argparse.ArgumentParser(description="Play Steam UCN with the policy fed live game memory (UCN mod mode)")
    p.add_argument("--ckpt", type=str, default="", help="Policy checkpoint (auto-detects best if omitted)")
    p.add_argument("--live", action="store_true", help="Send mouse & keyboard input to UCN (default: dry run)")
    p.add_argument("--state", choices=("hybrid", "memory", "cues", "senses"), default="hybrid",
                   help="Observation source; cues = every cue from game memory (for recording long training nights); senses = every "
                        "cue from the picture, by the network of --eyes, and with --hear from the sound")
    p.add_argument("--eyes", type=str, default="checkpoints/live/eyes_v5.pt", help="Vision network for --state senses")
    p.add_argument("--fetch-coin", type=int, default=0, help="Fetch a Death Coin after a poor opening also with a policy that trained without")
    p.add_argument("--hud", type=str, default="", help="Network that reads power, coins and temperature from the screen (none: from memory)")
    p.add_argument("--coins", type=str, default="", help="Network that finds the coins on the camera pictures (none: seen by --eyes, clicked from memory)")
    p.add_argument("--hud-shadow", action="store_true", help="Read the numbers and count how often they are right, but play from memory")
    p.add_argument("--closer", type=str, default="checkpoints/perception/closer_v2/latest.pt", help="Its closer look at Nightmare BB")
    p.add_argument("--hear", action="store_true", help="Really listen to the game for what can only be heard (perception/sounds.py) "
                   "instead of reading it from memory")
    p.add_argument("--window-title", type=str, default="Ultimate Custom Night")
    p.add_argument("--glide-ms", type=float, default=40.0)
    p.add_argument("--stochastic", action="store_true", help="Sample actions instead of argmax")
    p.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--no-preview", action="store_true", help="No HUD window (console line only)")
    p.add_argument("--script", action="store_true",
                   help="agents/windows.py plays, on the same inputs, as in tools/probes/copy_eval.py: the network only fills in what it leaves open (needs memory version 8)")
    p.add_argument("--no-memory", action="store_true", help="Read nothing from the game's memory: the time from the clock on the screen, the player's own switches "
                   "from his inputs (own.py), everything else by --eyes, --hud, --coins, --body, --button and --hear")
    p.add_argument("--own-shadow", action="store_true", help="Play with the memory and check beside it what a player without it would think (own.py)")
    p.add_argument("--level", type=int, default=0, help="Highest AI level on the character screen, for --no-memory and for the ears (0: read it from memory)")
    p.add_argument("--level-file", type=str, default="", help="Where whoever sets the character screen writes that level down before each night")
    p.add_argument("--body", type=str, default="checkpoints/perception/body_v2/latest.pt", help="Network that checks the player's own state on the picture")
    p.add_argument("--button", type=str, default="checkpoints/perception/button_v1/latest.pt", help="Network that finds the MUTE CALL button")
    p.add_argument("--no-audio", action="store_true", help="Disable WASAPI audio cues (hybrid)")
    p.add_argument("--no-auto-pan", action="store_true")
    p.add_argument("--manual-arm", action="store_true", help="Wait for F6 each night instead of auto-arming")
    p.add_argument("--record", type=str, default="", help="Write a JSON-lines memory log (state + actions) here")
    p.add_argument("--record-actives", action="store_true", help="Also log every active's position & alterable values")
    p.add_argument("--record-obs", action="store_true", help="Also log the policy's obs vector, action mask and vision alerts")
    p.add_argument("--no-auto-skip-ad", action="store_true",
                   help="Leave El Chip ads to the policy (it rarely skips them: in the sim the ad hides nothing)")
    p.add_argument("--capture", choices=("auto", "dxgi", "gdi"), default="auto",
                   help="Screen capture: DXGI duplication (~60 Hz CV, colors matched to GDI) or GDI BitBlt (~20 Hz)")
    args = p.parse_args()
    if args.live:
        raise_priority()
    torch.set_num_threads(1)  # one row at a time: handing it to other threads takes longer than the work

    ckpts = discover_checkpoints()
    ckpt_path = args.ckpt or (ckpts[0] if ckpts else "")
    if not ckpt_path or not Path(ckpt_path).exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path!r}")
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    check_mem_version(ckpt)
    policy = policy_from_state_dict(ckpt["policy"], device).eval()  # pre-pan / 31-action checkpoints adapt; memory kept
    if policy.action_hold:
        raise SystemExit("hold-head checkpoints are not supported on the bridge")
    # The actor's public memory runs on the same obs the policy sees (the sims' tracker, reset each night)
    mem = PublicMemory(1, "cpu", version=policy.mem_version) if policy.mem_version > 0 else None
    script = None
    if args.script:
        from ucnrl.agents.windows import TracedScript, WindowTeacher
        script = TracedScript(WindowTeacher(mem, "cpu", fast=bool((ckpt.get("cfg") or {}).get("fall_acts", False))), policy.obs_dim)
    cfg = ckpt.get("cfg") or {}
    early_clicks = int(cfg.get("early_clicks", 0))  # the actuator the policy trained on
    flip_light, fall_acts = bool(cfg.get("flip_light", False)), bool(cfg.get("fall_acts", False))
    routines = [bool(cfg.get(k, False)) for k in ("late_pause", "foxy_look")]
    reflex = None  # and its routines for Plushtrap and Foxy
    if cfg.get("pt_reflex", False):
        reflex = TracedReflex(PlushtrapReflex(1, "cpu", *routines, late_eyes=args.state == "senses", fetch_coin=args.fetch_coin or int(cfg.get("fetch_coin", 0)),
                                              foxy_glimpse=bool(cfg.get("foxy_glimpse", False)), foxy_flips=bool(cfg.get("foxy_flips", False)), quiet=args.hear), policy.obs_dim, K.TOTAL_ACTION_LOGITS)
    # with every cue known the policy steers the view itself, as in the sims; the helper glances are for the detectors
    auto_pan = not (args.no_auto_pan or args.state in ("cues", "senses") or cfg.get("mask_pointer", False))
    view = dict(mask_blind=bool(cfg.get("mask_blind", False)), cam_static=bool(cfg.get("cam_static", False)))  # and its view
    print(f"[UCN MOD] policy obs {policy.obs_dim} (public memory v{policy.mem_version or '-'}, early clicks {early_clicks}, Plushtrap routine {reflex is not None})")
    screen = {"v": "down"}  # latest screen state for the input thread's early clicks: "up" / "rising" / "down"
    det = not args.stochastic
    by_senses = args.state == "senses"
    all_cues = args.state == "cues" or by_senses  # by_senses: HUD digits, own switches and click positions still come from memory
    hybrid = args.state == "hybrid"
    if args.live and not acquire_live_lock():
        print("[UCN MOD] another live UCN bot already holds the game input (play_mod --live). "
              "Close it first: two bots cancel each other's key presses.")
        return

    print("=" * 72)
    print(f"[UCN MOD] {'LIVE INPUT' if args.live else 'DRY RUN (no input sent)'} | state={args.state} | {coverage_report()}")
    print(f"  Checkpoint : {ckpt_path} (upd={ckpt.get('update')}, stg={ckpt.get('stage_idx')})")
    print("  Hotkeys    : F6 arm | F7 pause | F8 EMERGENCY STOP")
    print("=" * 72)

    reader = cards = None
    if args.no_memory:
        if not (by_senses and args.hear and args.hud and args.coins and args.level and mem is not None and mem.version >= 8):
            raise SystemExit("--no-memory needs --state senses, --hear, --hud, --coins, --level and a policy with public memory v8")
    else:
        reader = UCNMemoryReader(active_names=None if args.record_actives else (CUE_ACTIVES if all_cues else STATE_ACTIVES),
                                 detail_names=CUE_DETAIL if all_cues else ())
        cards = UCNMemoryReader(active_names=tuple(f"cschar {i}" for i in range(1, 51)))
        while not reader.attach():
            if is_vk_pressed(VK_F8):
                return
            print(f"\r[UCN MOD] waiting for game: {reader.attach_info}   ", end="", flush=True)
            time.sleep(1.0)
        print(f"\n[UCN MOD] attached: {reader.attach_info}")
    win = None
    while win is None:
        if is_vk_pressed(VK_F8):
            return
        win = find_ucn_window(args.window_title)
        if win is None:
            print(f"\r[UCN MOD] waiting for a visible window titled {args.window_title!r}   ", end="", flush=True)
            time.sleep(0.5)

    points = load_points(DEFAULT_CALIB_PATH)
    cap = create_capturer(args.capture)
    print(f"[UCN MOD] screen capture: {cap.backend} (colors are matched to GDI on the first frames)")
    perc = audio = None
    audio_ok = False
    if hybrid:
        from ucnrl.bridge.audio import WASAPIStereoAudioTracker
        from ucnrl.bridge.perception import SteamUCNPerception

        perc = SteamUCNPerception(points, device)
        audio = WASAPIStereoAudioTracker(enabled=not args.no_audio)
        audio_ok = audio.start()
    senses = None
    if by_senses:
        from ucnrl.perception.data import AUDIO_SLOTS
        from ucnrl.perception.live import Eyes

        senses = Eyes(args.eyes, args.closer, args.hud, args.coins, args.capture, *((args.body, args.button) if args.no_memory or args.own_shadow else ()))
        senses.look_at(win.content_rect)
        senses.start()
    ctrl = SmoothSendInputController(points, win.content_rect, dry_run=not args.live, glide_ms=args.glide_ms,
                                     trust_mask=bool(cfg.get("mask_pointer", False)),
                                     rest_near_mask=int(cfg.get("mask_pointer", 0)) == 2)
    ctrl.fall_acts = fall_acts
    own = shadow = None
    if args.no_memory or args.own_shadow:
        from ucnrl.bridge import controller, own as own_module
        from ucnrl.perception.fused import is_fused

        own = own_module.OwnReader(senses, args.level, lambda: ctrl.content_rect)
        own.sharp = is_fused(args.eyes)
        if args.level_file:
            own.over = Path(args.level_file).with_suffix(".over").exists
        controller.TAP, controller.STEADY, controller.QUIET = own.sent, own.steady, own.quiet
        if args.own_shadow:
            shadow, own = own_module.Shadow(own), None
        else:
            reader = own
            ctrl.nm_risk = lambda: own.body.him.risk
            print(f"[UCN MOD] {reader.attach_info}")
    if args.live:
        set_focus_guard(win.hwnd)  # nothing is typed or clicked while another window is in front
    worker: Optional[VisionWorker] = None
    if hybrid or not args.no_preview:
        worker = VisionWorker(cap, lambda: ctrl.content_rect, perc=perc, audio=audio, audio_ok=audio_ok)
        worker.start()
    ears = None
    if args.hear:
        from ucnrl.perception.sounds import Ears, Heard

        ears = Ears(find_game_pid(), args.level or 20)
        ears.start()
    key_sync = ControllerStateSync(fields=ControllerStateSync.KEY_FIELDS)  # toggles sent from this thread
    mask_sync = ControllerStateSync(fields=("mask",))                      # mask hover runs on the input thread
    runner = AsyncInputRunner(ctrl, pre=lambda c, s: mask_sync.before(c, s, time.perf_counter()),
                              post=lambda c: mask_sync.after(c, time.perf_counter()))
    # Where the game keeps the screen's state and the air, for quick looks. A new night has new objects, and often under the same run header: with last night's
    # addresses the timer of the S key was blind on every night behind a session's first (2026-12-27: 3 of 3 first nights won, 0 of 6 others)
    where = {"rh": None, "addr": None, "air_rh": None, "air": None}
    if early_clicks >= 3:
        sys.setswitchinterval(0.001)  # the watching thread must get its turn several times in a game loop

        def flip_state():
            if where["rh"] != reader._rh or where["addr"] is None:  # a new night has new objects
                where.update(rh=reader._rh, addr=reader.value_address("Active 15", 0))
            return None if where["addr"] is None else reader.quick_value(where["addr"])

        def air() -> Optional[float]:
            if where["air_rh"] != reader._rh or where["air"] is None:
                where.update(air_rh=reader._rh, air=reader.value_address("pass out", 0))
            return None if where["air"] is None else float(reader.quick_value(where["air"])[1])

        ctrl.air = air
        ctrl.flips = FlipTimer(flip_state, ctrl.lower_now, lambda: runner.early_click_waiting)
        ctrl.flips.start()
    mon_guard = MonitorToggleGuard()
    clock = NightClock()
    hud = None if args.no_preview else ModHudWindow("UCN Mod - live model view (F8 stops)")
    rec = Recorder(Path(args.record), args.record_actives) if args.record else None

    h_a, _ = policy.init_hidden(1, device)
    prev_act = torch.zeros((1, K.NUM_ACTION_HEADS), dtype=torch.int64, device=device)
    prev_done = torch.ones(1, dtype=torch.bool, device=device)
    armed, paused, f6_prev, f7_prev = False, False, False, False
    prev_in_night, prev_clock = False, 0.0
    mem_loop = -1  # game loop of the last memory update (-1: the night's first observation is pending)
    tick_loop = -1
    desk = DeskMemory() if int(cfg.get("mask_blind", 0)) == 2 else None
    moving, moved = None, 0  # which way the screen moves, and since which loop
    view_at, looked = None, 0  # where the simulator's view would be (up to AI 40, while the real one is on its way there), and the loop in which it was last told to turn
    look_pos = 0  # the sims' pointer place between rest (0) and the left (-) / right (+) edge, in frames of travel
    finder, warmth, warm_loop = CoinFinder(), Thermometer(), 0
    rang, mutes = False, 0  # a call is heard; steps in which its button was clicked
    blind_call = False  # ... and the eyes don't see it
    rang_at, curse, averted, jaws, unheard, stays = -9999, Curse(), Averted(), Jaws(), Unheard(), Stays()
    paying = (-9999, 0, 10 ** 9)  # Rockstar Freddy: when he was last offered coins, how many there were, and when he had them
    box_out = 0  # looks (two a step) for which the music box, as counted, has been empty
    heated = asked = -9999  # when the heater was last on, and when Rockstar Freddy last asked for his coins
    call_spot, muted_at = (None, 0), -99  # where the eyes see that button, and for how many steps; when it was last clicked
    hud_steps = [0, 0, 0, 0]  # steps of this night, and on how many the read numbers were right
    frame_deltas = collections.Counter()  # game loops advanced per tick (0 / 1 / 2+): live-test diagnostic
    last_frame_key, last_frame_night = 0, False
    req_before = 0  # frame of the reset before the last one
    ad_was_up, ad_skipped = False, (-1, 0)  # ... (10 s tick, loop) of the last ad that was sent away
    act_list: Optional[List[int]] = None
    ctrl_desc, fixes, fixes_t = "-", [], 0.0
    blank = np.zeros((360, 640, 3), np.uint8)
    frame_dt = 1.0 / float(K.FPS)
    tick, loop_ms = 0, 0.0

    def observation(st: MemoryGameState, vis: Optional[dict]) -> np.ndarray:
        nonlocal box_out
        if own is not None and ears is not None:
            # The ears count the Freddles, and build_obs says which of them lie in the picture, as the simulator does. The eyes said one or two for five: from three on the
            # network turns to them on 60 to 90 % of the steps, live it did so on 0 to 30, and seven of them ended nights at 12 and 29 s (AI 20, sessions 102 and 103)
            st.freddles = int(round(5.0 * float(ears.now[84])))
        o = build_obs(st, vis["obs"] if vis else None, **view)
        if senses is not None:
            # the networks already report only what can be seen; what was heard and remembered goes by the simulator's rules
            raw = [k for k in range(SENSED.start, SENSED.stop) if (ears is None or k not in Heard.SLOTS) and (k != 107 or jaws.px is None)]  # (counted, they go by build_obs)
            o[0, raw] = vis["obs"][0, raw]
        if ears is not None:
            o[0, list(Heard.ONLY)] = ears.now[list(Heard.ONLY)]
            if mem is not None and mem.version >= 8:
                # As in training (sim/hearing.py): that a call goes on is never told. The ears believe it for 20 s after every muted one, and here that overwrote
                # the 0 of the cues on 20 to 60 % of all loops: in the simulator 70 -> 48 % of the nights, with the noise of that call 42 (2026-12-31)
                o[0, 102] = 0.0
                if own is not None:
                    # The music box as counted is right within 8 of 100 (21 nights, sessions 108 to 110). The ears heard its end twice where it was not, once at 2,310 and for the
                    # rest of the night, and not at all on the two nights on which it did run out
                    box_out = box_out + 1 if float(mem.box[0]) <= 0.0 else 0
                    o[0, 104] = float(box_out > 160)
        if view_at is not None and not st.mon_up:
            # The view goes on for some loops behind the word to stop, and the network, which has learned that it stands at once, stopped 60 to 140 px too late and turned back,
            # over and over (sessions 103 and 104). So it is told where the simulator's view would be, and the hand brings the real one there within four loops
            o[0, 147] = view_at / K.SCROLL_MAX
        if own is not None and o[0, 86] < 0.12:  # a faint Nightmarionne: the eyes say so on half of all loops, the ones the network learned with on one in six
            o[0, 86] = 0.0
        if desk is not None:
            desk(o, st)
        return o

    def pointer_busy(st: MemoryGameState) -> bool:
        return bool(runner.click_pending) and not (flip_light and runner.click_out(st.mon_ready_up))

    def chosen() -> int:
        """The level the player set on the character screen for this night."""
        try:
            return int(Path(args.level_file).read_text())
        except (OSError, ValueError):
            return args.level

    def new_night() -> None:
        nonlocal h_a, armed, fixes, mem_loop, look_pos, ad_skipped, warm_loop, muted_at, rang_at, view_at, heated, asked, paying, box_out
        box_out = 0
        view_at = ctrl.view_goal = None
        muted_at = rang_at = heated = asked = -9999
        paying = (-9999, 0, 10 ** 9)
        curse.reset()
        averted.reset()
        stays.reset()
        jaws.reset()
        unheard.reset()
        look_pos, ad_skipped = 0, (-1, 0)
        where.update(rh=None, addr=None, air_rh=None, air=None)
        if desk is not None:
            desk.reset()
        h_a, _ = policy.init_hidden(1, device)
        if mem is not None:
            if own is not None:
                mem.set_ai(chosen())
                own.body.ai = chosen()
            elif mem.version >= 7 and cards.attach(scan_fallback=False):  # the level the player chose on the character screen
                seen = cards.snapshot()  # (None: the game was just changing its objects)
                levels = roster_of(seen) if seen is not None else {}
                mem.set_ai(max(levels.values(), default=args.level or 20))
                if shadow is not None:
                    shadow.own.body.ai = int(mem.ai[0])
                print(f"\n[UCN MOD] {len(levels)} characters, highest AI level {int(mem.ai[0])}")
            mem.reset()
            ctrl.level = int(mem.ai[0])
            if script is not None:
                script.reset(torch.ones(1, dtype=torch.bool))
            ctrl.drain_landed()
        if reflex is not None:
            reflex.advance(torch.ones(1, dtype=torch.bool), 0.0)
        mem_loop = -1
        prev_act.zero_()
        prev_done.fill_(True)
        clock.reset()
        runner.reset()
        key_sync.reset()
        mask_sync.reset()
        mon_guard.reset()
        fixes = []
        ctrl.reset_state()
        warmth.reset()  # (a player without game memory joins the night at loop 25: the last night's heat stayed, 2026-12-27)
        warm_loop = snap.loop
        if worker is not None:
            worker.request_reset()
        if senses is not None:
            senses.reset()
        if ears is not None:
            ears.new_night(snap.t_read - snap.loop / float(K.FPS), int(mem.ai[0]) if mem is not None and mem.version >= 7 else 0)
        armed = not args.manual_arm

    print(READY, flush=True)
    try:
        while True:
            t0 = time.perf_counter()
            if ctrl.check_kill_switch():
                print("\n[EMERGENCY STOP] F8 / corner failsafe. All keys released.")
                break
            if hud is not None and hud.closed:
                break
            if tick % 30 == 0:
                w_now = find_ucn_window(args.window_title)
                if w_now is not None:
                    ctrl.content_rect = w_now.content_rect
                    if senses is not None:
                        senses.look_at(w_now.content_rect)

            snap = reader.snapshot()
            if snap is None:
                if hud is not None:
                    hud.pump()
                if not reader.attach(scan_fallback=False):
                    print(f"\r[UCN MOD] game lost: {reader.attach_info}   ", end="", flush=True)
                    time.sleep(0.5)
                else:
                    time.sleep(frame_dt)
                continue
            if snap.frame_key != last_frame_key or snap.in_night != last_frame_night:
                print(f"\n[UCN MOD] game frame 0x{snap.frame_key:x}: {'NIGHT' if snap.in_night else 'menu/other'} "
                      f"({len(snap.counters)} counters)")
                last_frame_key, last_frame_night = snap.frame_key, snap.in_night
            st = mon_guard.apply(decode_state(snap, clock, now=t0), t0)
            ctrl.loop = snap.loop
            if own is not None:
                st.nbb_laid = own.body.laid
            elif where["addr"] is not None and st.in_night:  # is that still the screen's state?
                at, screen_now = reader.quick_value(where["addr"])
                if at == snap.loop and int(screen_now) != int(snap.alt("Active 15", 0)):
                    where.update(rh=None, addr=None, air_rh=None, air=None)
                    print(f"\n[UCN MOD] loop {at}: the screen's state is somewhere else now", flush=True)
            if st.mon_flip != moving or snap.loop < moved:
                moving, moved = st.mon_flip, snap.loop
            st.flip_left = max(1, K.MON_FLIP_FRAMES - (snap.loop - moved)) if st.mon_flip is not None else 0
            # The first reading of a night can still carry the menu's loop count, thousands ahead: start over when it drops. Before anything is read off the
            # screen: with last night's power and heat in its first look, the network played the whole opening as if the night were nearly over, saved power
            # instead of taking coins, and died at 5.1, 21.8 or 61.0 s (5 of 10 nights without game memory, 2026-12-27)
            if st.in_night and (not prev_in_night or st.clock_sec + 1.0 < prev_clock or snap.loop < tick_loop):
                new_night()
                print(f"\n[NIGHT START] {'auto-armed' if armed else 'press F6 to arm'}")
            if args.hud and senses is not None and st.in_night:
                true = (float(np.floor(st.power)), float(st.faz_coins), snap.c("power left 3", 60))  # (without game memory: what was read before)
                numbers = list(senses.numbers)
                if snap.loop < BLIND_LOOPS:
                    warmth.reset()
                numbers[2] = np.floor(warmth.update(max(0, min(60, snap.loop - warm_loop)), st.fan, st.tool == K.TOOL_SILENT_VENT, st.tool == K.TOOL_POWER_AC,
                                                    st.tool == K.TOOL_HEATER, senses.temperature))
                warm_loop = snap.loop
                if not args.hud_shadow:
                    st.power, st.faz_coins = numbers[0], int(numbers[1])
                if own is not None:
                    own.know(numbers, senses.fresh_coins)
                    st.power_out = own.body.dark
                if shadow is not None:
                    shadow.own.know(numbers, senses.fresh_coins)
                    shadow.step(snap)
                hud_steps[:] = [q + r for q, r in zip(hud_steps, (1, *(a == b for a, b in zip(true, numbers))))]
            if ears is not None:
                ears.doors(st.left_door, st.right_door, st.front_vent)
            ctrl.air_out = st.in_night and st.vent <= 0.0
            screen["v"] = "up" if st.mon_up else ("rising" if st.mon_flip == K.MON_FLIP_UP else "down")
            if st.mon_up and runner.early_click_waiting:
                # as in the sims, the decision on the first raised frame already knows that the waiting click landed (the game
                # takes a click at once, so it can't be sent before the screen is there)
                t_end = time.perf_counter() + 0.004
                while not ctrl.landed_clicks and time.perf_counter() < t_end:
                    time.sleep(0.0003)

            if prev_in_night and not st.in_night:
                runner.reset()
                ctrl.release_all()
                print(f"\n[NIGHT END] at {prev_clock:.1f}s")
                if shadow is not None:
                    print(f"[OWN] {shadow.report()}")
                    shadow.reset()
            prev_in_night, prev_clock = st.in_night, st.clock_sec

            f6 = is_vk_pressed(VK_F6)
            if f6 and not f6_prev and st.in_night:
                new_night()
                armed, paused = True, False
                print("\n[ARMED]")
            f6_prev = f6
            f7 = is_vk_pressed(VK_F7)
            if f7 and not f7_prev and armed:
                paused = not paused
                if paused:
                    runner.reset()
                    ctrl.release_all()
                    ctrl.drain_landed()
                    prev_act.zero_()  # the first memory step after resuming must not replay a stale command
                print(f"\n[{'PAUSED' if paused else 'RESUMED'}]")
            f7_prev = f7

            vis = worker.out if (worker is not None and perc is not None) else None
            cursed = False
            if own is not None and st.in_night:
                cursed, covers = curse.update(snap.loop, st.on_cams and st.cam_id == 4, float(mem.foxy_p[0]), int(mem.ai[0]), bool(ears.now[34] > 0.5) if ears is not None else None)
                if covers and st.mon_ready_up:
                    st.static_a = -100
            if all_cues and st.in_night:
                cue = memory_cues(snap, st)
                if senses is not None:
                    if snap.loop < BLIND_LOOPS:
                        senses.reset()
                    heard = (ears.now, Heard.SLOTS) if ears is not None else (cue[0], AUDIO_SLOTS)
                    if own is not None:
                        cue[0, 34] = cursed
                    if ears is not None and own is not None and unheard.update(snap.loop, bool(heard[0][108] > 0.5)):
                        heard[0][108] = 1.0
                    if ears is not None:
                        # Rockstar Freddy asks every 3 s and is silent only under the heater. Without it, and five seconds without a word, he is gone, though nobody heard his
                        # thank-you: he was believed in for 26 s more, and the heater ran for four of them (212.8 s, session 107)
                        if st.tool == K.TOOL_HEATER:
                            heated = snap.loop
                        if heard[0][90] > 0.9:
                            asked = snap.loop
                        # The ears miss his thank-you behind a payment: he is paid when the coins fall by five, and only a voice of later brings him back (4 nights lost 6 to
                        # 13 % of their power to a heater against nobody, sessions 101 to 108)
                        if prev_act[0, 8] == K.OFF_PAY_ROCKSTAR_FREDDY:
                            if snap.loop - paying[0] > 60:
                                paying = (snap.loop, st.faz_coins, paying[2])
                            else:
                                paying = (snap.loop, paying[1], paying[2])
                        if snap.loop - paying[0] <= 60 and st.faz_coins <= paying[1] - 4:
                            paying = (paying[0], paying[1], snap.loop)
                        if snap.loop - max(heated, asked) > 300 or 0 <= snap.loop - paying[2] <= 240 or (0 <= snap.loop - paying[2] and asked <= paying[2] + 240):
                            heard[0][90] = 0.0
                    if args.hud and not args.hud_shadow:
                        cue[0, 11] = min(1.0, max(0.0, (numbers[2] - 60.0) / 60.0))
                    cue[0, SENSED] = senses.cues(*heard, black=own is not None and own.body.black, stare=ears.stranger if ears is not None else None, loop=snap.loop, pan=float(snap.scroll_x),
                                                 desk=st.mon_ready_down, mask=st.mask_raw != 0, light=bool(cue[0, 26]),
                                                 cam=(st.cam_id + 1 if st.on_cams else -1) if st.mon_ready_up else 0, static=st.static_a < K.STATIC_CLEAR)[SENSED]
                    if own is not None and mem is not None and int(mem.ai[0]) == 20 and bool(mem.seen_xor[0]):
                        cue[0, 107] = jaws.update(snap.loop, int(mem.xor_frame[0]) + 1, st.tool == K.TOOL_POWER_AC)
                    # El Chip's ad comes on the 10 s ticks and lasts 5 s, or until it is skipped: at any other time it is a scare that looks like one
                    if prev_act[0, 8] == K.OFF_DISMISS_EL_CHIP and ad_skipped[0] != snap.loop // 600:
                        ad_skipped = (snap.loop // 600, snap.loop)
                    if snap.loop < 600 or snap.loop % 600 > 305 or (ad_skipped[0] == snap.loop // 600 and snap.loop - ad_skipped[1] > 25):
                        cue[0, 96] = 0.0
                    # A muted call is over: the ears only know that one began (in the simulator both cues end with the click)
                    if ears is not None:
                        ringing = bool(heard[0][101] > 0.5)
                        if ringing and not rang:
                            mutes, rang_at = 0, snap.loop
                        rang, mutes = ringing, mutes + int(prev_act[0, 8] == K.OFF_MUTE_PHONE)
                        # Six steps are one click. Where the eyes don't have the button it goes to the place where it must be, and there are two (bridge/phone.py)
                        blind_call = own is not None and senses.button is None and own.body.phone.at() is not None
                        if mutes > (11 if blind_call else 5):
                            cue[0, [101, 102]] = 0.0
                        # Phone Guy only calls on the 20 s ticks, so the eyes look for his button then, heard or not: under Phantom BB's scream the ears missed the
                        # call at 140 s on 2 of 2 nights, it rang to the end, and the heat killed (2026-12-27)
                        senses.look_for_button(snap.loop >= 1200 and snap.loop % 1200 < 330)
                        spot, old = senses.button, call_spot[0]
                        if spot is None or old is None or max(abs(spot[0] - old[0]), abs(spot[1] - old[1])) > 15:
                            call_spot = (spot, 0)
                        else:
                            call_spot = (old, call_spot[1] + 1)
                        if prev_act[0, 8] == K.OFF_MUTE_PHONE:
                            muted_at = snap.loop
                        if call_spot[1] >= 6 and not 0 <= snap.loop - muted_at < 15:  # (it is still there after a click: that click did nothing)
                            cue[0, 101] = 1.0
                        if muted_at > rang_at and snap.loop - muted_at >= 12 and call_spot[0] is None:  # its button is gone behind the click: no call, and no noise of it
                            heard[0][102] = 0.0
                        if mem is not None and mem.version >= 8:
                            cue[0, 102] = 0.0  # (as in training: see sim/hearing.py)
                        if reflex is not None and float(reflex.reflex.box) > 30.0:  # it can't have run out: 3 of 24 nights heard it under a call or an ad
                            cue[0, 104] = 0.0
                for who in filter(None, (own, shadow and shadow.own)):  # who was just seen or heard can be clicked, and where
                    told = who.notice(cue[0], heard[0], bool(mem.helpy_due[0]), int(mem.pf_js[0]), float(mem.box[0]))
                    if own is not None:
                        snap = told
                        st.covered = decode_state(snap, now=t0).covered
                owned, spent = has_death_coin(snap)
                seen = vis or {"alerts": [], "targets": {}}
                targets = {**seen["targets"], **memory_targets(snap, st)}
                if fall_acts:
                    # The Death Coin's button in the shop. The camera's own pan counts from the second raised loop on: a click in the first one still meets the
                    # shop where the office's pan puts it (300 px beside; no coin was ever bought in a raise of one loop, 2026-12-27)
                    pans = float(snap.scroll_x) + 10.0 if st.mon_flip == K.MON_FLIP_UP else cam_pan(snap.loop)
                    targets["BUY_DC"] = (int(round((1202.0 - pans) * GAME_TO_BASE)), 496)
                    for k, (x, y) in enumerate(((1183, 409), (1231, 357), (1294, 419))):  # Toy Freddy's three doors on CAM 08 move with the camera, too
                        targets[f"TF_DOOR_{k}"] = (int(round((x - pans) * GAME_TO_BASE)), int(round(y * GAME_TO_BASE)))
                if senses is not None and args.coins:
                    if K.MACT_COLLECT_COINS in ctrl.landed_clicks:
                        finder.took()
                    n_coins, goal = finder.update(senses.coins, st.cam_id if st.on_cams and st.mon_ready_up else None, float(snap.scroll_x))
                    cue[0, 121] = n_coins / 11.0
                    targets.pop("CAM_COIN_CENTER", None)
                    if goal is not None:
                        targets["CAM_COIN_CENTER"] = goal
                vis = dict(seen, obs=cue, mask=memory_mask(snap, st, cue), targets=targets,
                           elchip=bool(cue[0, 96]), nbb=bool(cue[0, 87]), mask_threat=bool(cue[0, [61, 63, 65, 66]].any()),
                           has_dc=owned, dc_used=spent)
            skip_btn = snap.active("skip")  # El Chip SKIP button object (position only)
            ad_src = [s for s, on in (("skip button", bool(worker is not None and worker.ad_up)),
                                      ("ad artwork", bool(vis and vis["elchip"]))) if on]
            ad_up = st.in_night and bool(ad_src)
            if ad_up and not ad_was_up:
                print(f"\n[EL CHIP] ad on screen ({' + '.join(ad_src)})"
                      + ("" if args.no_auto_skip_ad else " -> Enter + SKIP click"))
            ad_was_up = ad_up
            act_list = None
            obs_np = mask_np = None
            # One decision (and one memory step) per game loop, as in the sim: deciding twice on the same loop would count the
            # Plushtrap watch twice and step the GRU twice.
            new_frame = st.in_night and snap.loop > mem_loop and snap.loop >= START_LOOP
            if st.in_night and tick_loop >= 0:
                frame_deltas[min(2, max(0, snap.loop - tick_loop))] += 1
            tick_loop = snap.loop if st.in_night else -1
            if st.in_night and armed and paused and mem is not None and new_frame and mem_loop >= 0:
                # paused: keep the memory current with zero commands so the night's cues aren't missed
                mem.observe(torch.from_numpy(observation(st, vis)),
                            torch.zeros((1, K.NUM_ACTION_HEADS), dtype=torch.long), snap.loop - mem_loop,
                            landed=torch.tensor([-1]), busy=torch.tensor([False]))
                mem_loop = snap.loop
            if st.in_night and armed and not paused and new_frame:
                obs_np, landed_now = observation(st, vis), []
                if mem is not None:
                    obs_t = torch.from_numpy(obs_np)
                    if mem_loop < 0:  # the night's first frame (as after a sim reset)
                        mem.observe(obs_t)
                        if mem.version >= 7:  # the game's loop L is the sims' frame L - 1: its ticks and locks are counted to the frame
                            left = snap.loop - 1
                            while left > 0:  # (in steps shorter than Phantom Freddy's 15 loops: one step counts one of his at most)
                                mem.observe(obs_t, torch.zeros((1, K.NUM_ACTION_HEADS), dtype=torch.long), min(12, left),
                                            landed=torch.tensor([-1]), busy=torch.tensor([False]))
                                left -= 12
                    else:  # after the previous decision: its commands, the game frames since, clicks that landed
                        landed_now = ctrl.drain_landed()
                        buys = [a for a in landed_now if a in K.BUY_PLUSH_ACTIONS]  # v5 latches purchases (rare: first)
                        if K.MACT_RESET_VENT in landed_now:
                            ctrl.reset_failed, req_before = False, int(mem.req_frame[0])
                        elif ctrl.reset_failed:  # two nights at 50/70 suffocated because their memory said that the air had just been renewed
                            ctrl.reset_failed, mem.req_frame[0] = False, req_before
                        landed_t = torch.tensor([200 + buys[0] if buys else (
                            200 + K.MACT_RESET_VENT if K.MACT_RESET_VENT in landed_now else
                            (200 + landed_now[0] if landed_now else -1))])
                        mem.observe(obs_t, prev_act.cpu(), snap.loop - mem_loop, landed=landed_t,
                                    busy=torch.tensor([pointer_busy(st)]))
                        if own is not None and mem.version >= 8:
                            for wrong in filter(None, (averted.update(mem, float(obs_np[0, 79])), stays.update(mem, bool(obs_np[0, 66] > 0.5 and obs_np[0, 41] > 0.5 and obs_np[0, 24] < 0.5)))):
                                print(f"\n[OWN] loop {snap.loop}: {wrong}", flush=True)
                        if script is not None:
                            script.observe(obs_t, prev_act.cpu(), {}, torch.zeros(1, dtype=torch.bool))
                    obs_np = np.concatenate([obs_np, mem.features().numpy()], axis=1).astype(np.float32)
                if reflex is not None and mem_loop >= 0:
                    reflex.advance(frames=float(snap.loop - mem_loop))
                mem_loop = snap.loop
                if own is not None:
                    st.faz_coins = own.body.coins  # with those he has just picked up, which the picture shows a moment later
                mask_np = build_mask(st, vis["mask"] if vis else None, has_dc=bool(vis and vis["has_dc"]),
                                     dc_used=bool(vis and vis["dc_used"]), mouse_busy=pointer_busy(st),
                                     busy_act=runner.aimed_action if flip_light else runner.running_action, blind=bool(vis and vis["elchip"]),
                                     early_clicks=early_clicks,
                                     click_waits=runner.early_click_waiting, fall_acts=fall_acts,
                                     s_free=not (ctrl.flips is not None and ctrl.flips.ahead) if st.mon_flip == K.MON_FLIP_DOWN else not ctrl.lower_behind_click,
                                     air_back=K.MACT_RESET_VENT in landed_now, flip_light=flip_light,
                                     helpy_due=mem is not None and mem.version >= 7 and bool(mem.helpy_due[0]),
                                     fish_due=mem is not None and mem.version >= 11 and bool(mem.fish_due[0]), **view)
                if mem is not None:
                    mask_np = mem.guard(torch.from_numpy(mask_np)).numpy()
                if own is not None or shadow is not None:  # the hand keeps off what may be his death (own.Body.deadly)
                    no_helpy, no_buttons = (own or shadow.own).body.deadly()
                    mask_np[0, M_OFF + K.OFF_CLICK_HELPY] &= not no_helpy
                    mask_np[0, [M_MON + a for a in no_buttons]] = False
                if own is not None:
                    # He joins the night at loop 25, and the network has no past then: on 4 of 22 nights it raised the screen in its very first steps, 30 loops
                    # before anybody it learned from would, and Golden Freddy and the coins were out of step for the whole opening
                    mask_np[0, M_MON + K.MACT_TOGGLE_MON] &= snap.loop >= FIRST_S_LOOP
                    if mem is not None and mem.version >= 8 and int(mem.pf_js[0]) > K.PF_SCARE_FRAMES - 4 and not (int(mem.ai[0]) > 40 and bool(mem.nbb[0])):
                        # His scare has just begun, as the memory counts it. The game is a loop behind now and then, and light in that loop would put him off (cues.Averted)
                        # (but for a Nightmare BB who stands: above 40 he is lit in the first loops of the falling screen or not at all. At 77 both fall on loop 1385 of every night, and he
                        # ended one at 23.5 s, session 115: light 0.97 to 1.00 likely where it was forbidden, 0.04 as soon as it was allowed)
                        mask_np[0, M_FLASH_ON] = False
                if reflex is not None:
                    mask_np = reflex.restrict(torch.from_numpy(obs_np), torch.from_numpy(mask_np)).numpy()
                left_open = torch.from_numpy(mask_np) if script is None else script.act(torch.from_numpy(obs_np), torch.from_numpy(mask_np), prev_act.cpu())[1]
                with torch.no_grad():
                    acts, h_a = policy.act_only(torch.from_numpy(obs_np).to(device), left_open.to(device),
                                                prev_act, h_a, prev_done, deterministic=det)
                if script is None and own is not None and mem is not None and int(mem.ai[0]) <= 40 and 0.0 < own.body.air < 60.0 and not bool(mem.late_xor()[1][0]):  # (not where the air runs down on purpose)
                    # Out of air is out of everything, and 5 of 16 nights at 20 ended that way: the network's S stayed likely and never the likeliest (0.13 for 240 loops with all
                    # doors shut, 101.2 s, session 108). So with 6 s left he raises the screen once everything is shut, and renews the air
                    if st.mon_ready_down and mask_np[0, M_MON + K.MACT_TOGGLE_MON] and all(own.body.shut(k) for k in "ADWF"):
                        acts[0, 9] = K.MACT_TOGGLE_MON
                    elif st.mon_ready_up and mask_np[0, M_MON + K.MACT_RESET_VENT] and acts[0, 9] != K.MACT_RESET_VENT:
                        acts[0, 9] = K.MACT_RESET_VENT
                act_list = acts[0].tolist()
                # The second click on a MUTE CALL button that nobody sees: the network has only ever needed one
                if blind_call and 5 < mutes < 12 and act_list[8] == K.OFF_NOOP and mask_np[0, M_OFF + K.OFF_MUTE_PHONE]:
                    act_list[8] = K.OFF_MUTE_PHONE
                    acts = acts.clone()
                    acts[0, 8] = K.OFF_MUTE_PHONE
                # Reflex: in the sim El Chip's ad hides none of the model's inputs, so the policy learned to let it
                # time out (it skips ~14% of ads at 50/20). In the game the ad covers the screen and its artwork
                # fakes other cues (it made the model type L-O-L for whole ads), so the skip replaces any office action.
                if not args.no_auto_skip_ad and ad_up and act_list[8] != K.OFF_DISMISS_EL_CHIP:
                    act_list[8] = K.OFF_DISMISS_EL_CHIP
                    acts = acts.clone()
                    acts[0, 8] = K.OFF_DISMISS_EL_CHIP
                now = time.perf_counter()
                new_fixes = key_sync.before(ctrl, st, now) + mask_sync.last_fixed
                mask_sync.last_fixed = []
                if new_fixes:
                    fixes, fixes_t = new_fixes, now
                t_decide = time.perf_counter()  # clicks chosen now are dropped if an S goes out later (``_click_guard``)
                key_notes = ctrl.apply_keys(act_list)  # doors/vents/fan/tools: instant, non-blocking
                key_notes += ctrl.apply_flashlight(act_list, st.mon_ready_down or (flip_light and st.mon_flip == K.MON_FLIP_DOWN), st.nbb_laid or bool(
                    st.nbb_standing if st.nbb_standing is not None else vis and vis["nbb"]), snap.scroll_x)
                first_s = FIRST_S_HOLD_S if snap.loop < YOUNG_LOOPS else 0.0
                rising = early_clicks >= 2 and st.mon_flip == K.MON_FLIP_UP
                falling = fall_acts and st.mon_flip == K.MON_FLIP_DOWN
                key_notes += ctrl.apply_monitor_key(act_list, first_s or KEY_HOLD_S, rising, falling)  # S is a key too: never queued behind a glide
                if ctrl.flips is not None and act_list[9] == K.MACT_TOGGLE_MON and st.mon_ready_down:
                    ctrl.flips.raised()
                key_sync.after(ctrl, time.perf_counter())
                targets = dict(vis["targets"]) if vis else {}
                if skip_btn is not None:  # screen-fixed: frame x minus scroll
                    targets["SKIP_AD"] = (int(round((skip_btn.x - snap.scroll_x) * GAME_TO_BASE)),
                                          int(round(skip_btn.y * GAME_TO_BASE)))
                worker_act = list(act_list)
                if worker_act[9] in (K.MACT_TOGGLE_MON, K.MACT_ZERO_FLIP):
                    worker_act[9] = K.MACT_NOOP  # already sent above
                # One frame of looking is not a trip to the edge: the pointer leaves so that it gets there when the sims' does
                look = {K.OFF_LOOK_RIGHT: 1, K.OFF_LOOK_LEFT: -1}.get(act_list[8], 0)
                follows = flip_light and fall_acts and 0 < ctrl.level <= 40  # the view goes exactly where the simulator's would be (above that it stands at the right end)
                if follows and not look and snap.loop < K.OPENING_LOOPS and not st.mon_up:
                    look = 1  # there the pointer rests at the right edge in the opening
                if runner.click_pending:
                    look_pos = 0
                elif look:
                    look_pos = max(-LOOK_EDGE, min(LOOK_EDGE, look_pos + look))
                elif look_pos:
                    look_pos -= 1 if look_pos > 0 else -1
                if look and look_pos * look < LOOK_LEAVE:
                    worker_act[8] = K.OFF_NOOP
                if follows:
                    # ``view_at``: where the simulator's view would be now. The network is told that, and the hand follows, some loops behind
                    if runner.click_pending or st.mon_up:
                        view_at = None
                    elif look and look_pos * look >= LOOK_LEAVE:
                        view_at, looked = float(snap.scroll_x) if view_at is None else view_at, snap.loop
                        if look_pos * look >= LOOK_EDGE:
                            view_at = min(K.SCROLL_MAX, max(0.0, view_at + K.PAN_SPEED * look))
                    elif view_at is not None and not look and (snap.loop - looked > 40 or abs(view_at - snap.scroll_x) < VIEW_NEAR and not view_speed(ctrl.cur_u)):
                        view_at = None
                    # (it takes the pointer as long to get to the edge as the simulator's: so it sets out for the first step before that is due)
                    early = K.PAN_SPEED * look * (LOOK_LEAVE <= look_pos * look < LOOK_EDGE)
                    ctrl.view_goal = None if view_at is None else min(K.SCROLL_MAX, max(0.0, view_at + early))
                if st.mon_flip is not None:
                    worker_act[6] = int(ctrl.mask)  # the mask bar is dead while the screen moves (#606, #609)
                runner.submit(worker_act, dict(  # mask and clicks: on the input thread
                    observed_mon_up=st.mon_up,
                    office_scroll_x=st.office_scroll_x,
                    dynamic_targets=targets,
                    scroll_reader=lambda: int(round((reader.scroll_x() or 0) * GAME_TO_BASE)),
                    auto_pan=auto_pan,
                    elchip_vis=ad_up,
                    mask_threat_vis=bool(vis and vis["mask_threat"]),
                    decided_at=t_decide,
                    rising=early_clicks > 0 and st.mon_flip == K.MON_FLIP_UP,
                    screen_reader=lambda: screen["v"],
                    nm_face=nightmarionne_place(snap) if all_cues else 0,
                ), payload=st)
                ctrl_desc = " ".join(key_notes + [runner.last_desc])
                if act_list[9] == K.MACT_TOGGLE_MON and not rising and not falling:
                    mon_guard.sent(st, time.perf_counter(), first_s)
                prev_act = acts
                prev_done.zero_()
            if worker is not None:
                worker.push(st, act_list, ctrl.mask, ctrl.flashlight)

            if rec is not None and st.in_night:
                extra = None
                if args.record_obs:
                    extra = {"alerts": vis["alerts"] if vis else [], "ad": ad_src,
                             "input": ctrl_desc if act_list is not None else None,
                             "obs": None if obs_np is None else [round(float(v), 3) for v in obs_np[0]],
                             "mask": None if mask_np is None else "".join("1" if b else "0" for b in mask_np[0])}
                rec.write(snap, st, act_list, extra)

            if tick % 3 == 0:
                status = ("PAUSED" if paused else ("LIVE" if args.live else "DRY RUN")) if armed else "WAIT F6"
                if not st.in_night and frame_deltas:
                    print(f"\n[FRAMES] game frames per tick last night: 0={frame_deltas[0]} 1={frame_deltas[1]} "
                          f"2+={frame_deltas[2]}")
                    for name, s in (("EYES", senses), ("EARS", ears)):
                        if s is not None:
                            print(f"[{name}] {s.board[COUNT]:.0f} pieces so far, {s.board[MS]:.0f} ms behind")
                    frame_deltas.clear()
                    if hud_steps[0]:
                        print("[HUD] power / coins / temperature as in memory on", " / ".join(f"{q / hud_steps[0]:.1%}" for q in hud_steps[1:]), "of the steps")
                        hud_steps[:] = [0, 0, 0, 0]
                if not st.in_night:
                    status = "MENU"
                if hud is not None:
                    recent = fixes if (time.perf_counter() - fixes_t) < 2.0 else []
                    hud_alerts = (vis["alerts"] if vis else []) + (["EL CHIP AD -> SKIP"] if ad_up else [])
                    panel = render_panel(st, status, act_list, ctrl_desc, hud_alerts, recent,
                                         snap.read_ms, loop_ms, args.state, worker.cycle_ms if worker else 0.0)
                    small = worker.small.copy() if (worker is not None and worker.small is not None) else blank.copy()
                    cv2.circle(small, (int(ctrl.cur_u * 0.5), int(ctrl.cur_v * 0.5)), 7, (0, 255, 255), 2)
                    hud.show(np.hstack([small, panel]))
                elif tick % 30 == 0 and st.in_night:
                    vis_ms = f" vision={worker.cycle_ms:.0f}ms" if worker is not None else ""
                    print(f"\r  {st.clock_sec:6.1f}s PWR={st.power:6.2f}% VENT={st.vent:3.0f} MON={'UP' if st.mon_up else 'DN'} "
                          f"CAM{st.cam_id + 1:02d} mem={snap.read_ms:.1f}ms loop={loop_ms:.1f}ms{vis_ms} "
                          f"ACT={describe_action(act_list)[:40]:<40}", end="", flush=True)

            tick += 1
            loop_ms = (time.perf_counter() - t0) * 1000.0
            if st.in_night:
                wait_next_loop(reader, snap.loop)
            elif loop_ms < frame_dt * 1000.0:
                time.sleep(frame_dt - loop_ms / 1000.0)
    finally:
        runner.stop()
        ctrl.release_all()
        if senses is not None:
            senses.stop()
        if ears is not None:
            ears.stop()
        if worker is not None:
            worker.stop()
            worker.join(timeout=1.0)
        if audio is not None:
            audio.stop()
        cap.close()
        reader.close()
        if rec is not None:
            rec.close()
        if hud is not None:
            hud.close()

if __name__ == "__main__":
    main()
