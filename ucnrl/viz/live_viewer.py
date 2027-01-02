"""Real-time 60 FPS interactive visual viewer for trained UCNRL agents.

Runs a single-env 60 FPS simulator on CPU by default (zero contention with GPU training)
and renders the UCN Office, Camera/Vent/Duct Monitor, active threats, keyboard reflexes,
smooth curved interpolated mouse cursor + trail, and live event feed in real time.

Usage:
    python -m ucnrl.viz.live_viewer
    python -m ucnrl.viz.live_viewer --mode 50/20 --ckpt checkpoints/NAME/best.pt
    python -m ucnrl.viz.live_viewer --mode 50/40 --speed 1.0 --seed 99999
"""

from __future__ import annotations

import argparse
import glob
import math
import time
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

from ucnrl.agents.policy import AsymmetricRecurrentActorCritic, adapt_input_dims
from ucnrl.paths import ROOT
from ucnrl.sim.constants import (
    CHAR_CIRCUS_BABY,
    CHAR_FREDDY,
    CHAR_FUNTIME_FOXY,
    CHAR_NAMES,
    CHAR_NIGHTMARE_BONNIE,
    CHAR_NIGHTMARE_MANGLE,
    CHAR_NIGHTMARIONNE,
    CHAR_SPRINGTRAP,
    FPS,
    HOUR_FRAMES,
    MACT_BUY_DEATH_COIN,
    MACT_BUY_PLUSHIE,
    MACT_CAM_1,
    MACT_CAM_8,
    MACT_CHANGE_MUSIC,
    MACT_CLICK_GUITAR,
    MACT_COLLECT_COINS,
    MACT_DUCT_CLOSE_L,
    MACT_DUCT_CLOSE_R,
    MACT_DUCT_LURE_L,
    MACT_DUCT_LURE_R,
    MACT_RESET_VENT,
    MACT_SYS_DUCTS,
    MACT_SYS_VENTS,
    MACT_TF_DOOR_0,
    MACT_TF_DOOR_2,
    MACT_TOGGLE_MON,
    MACT_USE_DEATH_COIN,
    MACT_VENT_SNARE_0,
    MACT_VENT_SNARE_2,
    MACT_WIND_MUSIC_BOX,
    MACT_ZERO_FLIP,
    MON_DOWN,
    MON_FLIP_DOWN,
    MON_FLIP_UP,
    MON_UP,
    NUM_ACTION_HEADS,
    NUM_MAIN_CHARS,
    OFF_CLICK_BONNET,
    OFF_CLICK_HELPY,
    OFF_CLICK_PARROT,
    OFF_MUTE_PHONE,
    OFF_PAY_ROCKSTAR_FREDDY,
    OFF_SHOCK_SCRAP_BABY,
    OFF_TOGGLE_WET_FLOOR,
    OFF_TYPE_LOL,
    STAGE_2_CHARS,
    SYS_CAMS,
    SYS_DUCTS,
    SYS_VENTS,
)
from ucnrl.sim.env import SimConfig, VectorizedUCNEnv

CAM_NAMES = (
    "CAM 01 — Left Hall",
    "CAM 02 — Right Hall (Plushies)",
    "CAM 03 — Lefty's Closet",
    "CAM 04 — Kitchen (Music Box / Chica)",
    "CAM 05 — Pirate Cove (Foxy / Bonnie)",
    "CAM 06 — Funtime Cove (FT Foxy / Plushtrap)",
    "CAM 07 — Prize Corner (Death Coin)",
    "CAM 08 — Parts & Service (Toy Freddy)",
)

PRESET_MODES: Dict[str, Tuple[int, int, Optional[Tuple[int, ...]]]] = {
    "10/5": (10, 5, None),
    "25/10": (25, 10, None),
    "45/20": (45, 20, tuple(STAGE_2_CHARS)),
    "50/20": (50, 20, None),
    "50/30": (50, 30, None),
    "50/40": (50, 40, None),
    "50/50": (50, 50, None),
    "50/60": (50, 60, None),
    "50/70": (50, 70, None),
}

TOOL_LABELS = ["OFF", "1:GEN", "2:SIL-V", "3:HEAT", "4:A/C", "5:GMB"]
TOOL_COLORS = ["#444b5a", "#f59e0b", "#38bdf8", "#ef4444", "#22d3ee", "#a855f7"]

# Pixel anchors inside the 840x520 viewport for smooth curved mouse interpolation
VP_W, VP_H = 840, 520
OFFICE_ANCHORS: Dict[str, Tuple[float, float]] = {
    "SAFE": (175.0, 265.0),
    "HELPY": (515.0, 325.0),
    "WET_L": (225.0, 405.0),
    "WET_R": (615.0, 405.0),
    "SHOCK": (645.0, 330.0),
    "BONNET": (450.0, 275.0),
    "PAY_RF": (420.0, 240.0),
    "MUTE": (110.0, 80.0),
    "PARROT": (580.0, 175.0),
    "MON_BAR": (520.0, 492.0),
}
CAM_BTN_POS: Dict[int, Tuple[float, float]] = {
    0: (585.0, 425.0),  # CAM 01 Left Hall
    1: (675.0, 425.0),  # CAM 02 Right Hall
    2: (545.0, 345.0),  # CAM 03 Closet
    3: (725.0, 345.0),  # CAM 04 Kitchen
    4: (545.0, 275.0),  # CAM 05 Pirate Cove
    5: (635.0, 275.0),  # CAM 06 Funtime Cove
    6: (725.0, 275.0),  # CAM 07 Prize Corner
    7: (635.0, 345.0),  # CAM 08 Parts & Service
}
MON_ANCHORS: Dict[str, Tuple[float, float]] = {
    "RESET_VENT": (745.0, 470.0),
    "SYS_VENTS": (555.0, 470.0),
    "SYS_DUCTS": (645.0, 470.0),
    "SNARE_0": (250.0, 235.0),
    "SNARE_1": (395.0, 210.0),
    "SNARE_2": (160.0, 210.0),
    "LURE_L": (215.0, 265.0),
    "LURE_R": (420.0, 265.0),
    "DCLOSE_L": (215.0, 395.0),
    "DCLOSE_R": (420.0, 395.0),
    "WIND": (185.0, 415.0),
    "CHGMUS": (345.0, 415.0),
    "TF_0": (150.0, 385.0),
    "TF_1": (275.0, 385.0),
    "TF_2": (400.0, 385.0),
    "COINS": (265.0, 250.0),
    "BUY_DC": (185.0, 370.0),
    "USE_DC": (115.0, 95.0),
    "GUITAR": (310.0, 310.0),
    "BUY_PLUSH": (355.0, 370.0),
    "MON_BAR": (520.0, 492.0),
}
NM_ZONES: Dict[int, Tuple[float, float, float, float]] = {
    1: (40, 120, 230, 380),
    2: (590, 120, 790, 380),
    3: (240, 110, 420, 360),
    4: (420, 110, 590, 360),
}


def discover_checkpoints(root: str = (ROOT / "checkpoints").as_posix()) -> List[str]:
    preferred = [
        f"{root}/ucn_60hz_50_20_to_70_v4/stage_S11_50x40.pt",
        f"{root}/ucn_60hz_50_20_to_70_v4/stage_S10_50x30.pt",
        f"{root}/ucn_60hz_50_20_to_70_v4/stage_S9_50x20_PURE.pt",
        f"{root}/ucn_60hz_50_20_to_70_v4/best_50x40.pt",
        f"{root}/ucn_60hz_50_20_to_70_v4/best_50x30.pt",
        f"{root}/ucn_60hz_50_20_to_70_v4/best_50x20.pt",
        f"{root}/ucn_60hz_50_20_to_70_v4/latest.pt",
        f"{root}/ucn_60hz_50_20_to_70_v3/best_50x20.pt",
        f"{root}/ucn_50_20_v26/best.pt",
    ]
    found: List[str] = []
    seen = set()
    for p in preferred:
        if Path(p).exists():
            norm = str(Path(p)).replace("\\", "/")
            found.append(norm)
            seen.add(norm.lower())
    for p in sorted(glob.glob(f"{glob.escape(root)}/**/*.pt", recursive=True)):
        norm = str(Path(p)).replace("\\", "/")
        if norm.lower() not in seen:
            found.append(norm)
            seen.add(norm.lower())
    return found


def build_mode_roster(mode: str, seed: int, device: torch.device) -> torch.Tensor:
    n_chars, ai_lv, fixed = PRESET_MODES.get(mode, (50, 20, None))
    if n_chars >= NUM_MAIN_CHARS:
        return torch.full((1, NUM_MAIN_CHARS), ai_lv, dtype=torch.int32, device=device)
    ai = torch.zeros((1, NUM_MAIN_CHARS), dtype=torch.int32, device=device)
    if fixed is not None:
        ai[0, list(fixed)] = ai_lv
        return ai
    gen = torch.Generator(device="cpu").manual_seed(seed + 1337)
    perm = torch.randperm(NUM_MAIN_CHARS, generator=gen)[:n_chars]
    ai[0, perm.to(device)] = ai_lv
    return ai


def fmt_time(frame: int) -> str:
    sec = frame / float(FPS)
    m = int(sec // 60)
    s = sec % 60.0
    return f"{m}:{s:04.1f}"


def fmt_hour(frame: int) -> str:
    hr = min(6, frame // HOUR_FRAMES)
    return "12 AM" if hr == 0 else f"{hr} AM"


class SmoothCursor:
    """Visual smooth quadratic Bezier mouse cursor with fading trail & click ripples."""

    def __init__(self, travel_frames: int = 3) -> None:
        self.travel_frames = max(1, travel_frames)
        self.x, self.y = OFFICE_ANCHORS["SAFE"]
        self.sx, self.sy = self.x, self.y
        self.cx, self.cy = self.x, self.y
        self.tx, self.ty = self.x, self.y
        self.t = self.travel_frames
        self.trail: deque[Tuple[float, float]] = deque(maxlen=14)
        self.ripples: List[List[float]] = []  # [x, y, age_frames]

    def move_to(self, tx: float, ty: float, avoid_zone: Optional[Tuple[float, float, float, float]] = None, click: bool = False) -> None:
        dist = math.hypot(tx - self.x, ty - self.y)
        if dist > 6.0:
            self.sx, self.sy = self.x, self.y
            self.tx, self.ty = tx, ty
            mx, my = (self.sx + tx) * 0.5, (self.sy + ty) * 0.5
            # Slight natural human-like arc, curving away from Nightmarionne if needed
            dx, dy = tx - self.sx, ty - self.sy
            nx, ny = -dy / (dist + 1e-6), dx / (dist + 1e-6)
            arc = min(48.0, dist * 0.22)
            cx, cy = mx + nx * arc, my + ny * arc
            if avoid_zone is not None:
                x0, y0, x1, y1 = avoid_zone
                if x0 <= cx <= x1 and y0 <= cy <= y1:
                    cx, cy = mx - nx * max(arc, 65.0), my - ny * max(arc, 65.0)
            self.cx, self.cy = max(15.0, min(VP_W - 15.0, cx)), max(15.0, min(VP_H - 15.0, cy))
            self.t = 0
        if click:
            self.ripples.append([tx, ty, 0.0])

    def tick(self) -> None:
        if self.t < self.travel_frames:
            self.t += 1
            u = self.t / float(self.travel_frames)
            # Smoothstep ease-in-out on quadratic Bezier
            u = u * u * (3.0 - 2.0 * u)
            inv = 1.0 - u
            self.x = inv * inv * self.sx + 2.0 * inv * u * self.cx + u * u * self.tx
            self.y = inv * inv * self.sy + 2.0 * inv * u * self.cy + u * u * self.ty
        self.trail.append((self.x, self.y))
        alive_r = []
        for r in self.ripples:
            r[2] += 1.0
            if r[2] < 14.0:
                alive_r.append(r)
        self.ripples = alive_r


class LiveSession:
    """Single-episode real-time controller wrapping VectorizedUCNEnv(N=1) and fair-play Actor."""

    def __init__(
        self,
        ckpt_path: str,
        mode: str = "50/20",
        seed: int = 99999,
        deterministic: bool = True,
        mouse_travel_frames: int = 2,
        device_str: str = "cpu",
    ) -> None:
        self.device = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")
        self.mode = mode
        self.seed = seed
        self.deterministic = deterministic
        self.mouse_travel_frames = mouse_travel_frames
        self.ckpt_path = ckpt_path
        self.ckpt_meta = ""
        self.policy = AsymmetricRecurrentActorCritic().to(self.device).eval()
        self.load_checkpoint(ckpt_path)

        self.env: Optional[VectorizedUCNEnv] = None
        self.obs: Optional[torch.Tensor] = None
        self.mask: Optional[torch.Tensor] = None
        self.h_a: Optional[torch.Tensor] = None
        self.prev_act: Optional[torch.Tensor] = None
        self.prev_done: Optional[torch.Tensor] = None
        self.last_act = [0] * NUM_ACTION_HEADS
        self.done = False
        self.won = False
        self.death_cause = -1
        self.events: deque[Tuple[str, str, str]] = deque(maxlen=24)  # (time, text, color)
        self.cursor = SmoothCursor(travel_frames=max(2, mouse_travel_frames + 1))

        # Previous milestone trackers for event feed
        self._prev_flags: Dict[str, int] = {}
        self.reset(seed=seed)

    def load_checkpoint(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.policy.load_state_dict(adapt_input_dims(ckpt["policy"], self.policy))  # older obs / action layouts
        self.policy.eval()
        self.ckpt_path = path
        upd = ckpt.get("update", "?")
        stg = ckpt.get("stage_idx", "?")
        fskip = ckpt.get("cfg", {}).get("frame_skip", 1)
        self.ckpt_meta = f"{Path(path).parent.name}/{Path(path).name} (upd={upd}, stg={stg}, {60//max(1,int(fskip))}Hz)"

    def reset(self, mode: Optional[str] = None, seed: Optional[int] = None) -> None:
        if mode is not None:
            self.mode = mode
        if seed is not None:
            self.seed = seed
        ai = build_mode_roster(self.mode, self.seed, self.device)
        cfg = SimConfig(
            num_envs=1,
            frame_skip=1,
            device=str(self.device),
            high_ai_mode="unlocked_mod",
            enable_xor=True,
            auto_reset=False,
            shaping_weight=0.0,
            mouse_travel_frames=self.mouse_travel_frames,
            seed=self.seed,
        )
        self.env = VectorizedUCNEnv(cfg, ai_levels=ai)
        self.obs, _, self.mask = self.env.get_observations()
        self.h_a, _ = self.policy.init_hidden(1, self.device)
        self.prev_act = torch.zeros((1, NUM_ACTION_HEADS), dtype=torch.int64, device=self.device)
        self.prev_done = torch.ones(1, dtype=torch.bool, device=self.device)
        self.last_act = [0] * NUM_ACTION_HEADS
        self.done = False
        self.won = False
        self.death_cause = -1
        self.events.clear()
        self.cursor = SmoothCursor(travel_frames=max(2, self.mouse_travel_frames + 1))
        self._prev_flags = {
            "has_dc": 0,
            "dc_used": 0,
            "xor": 0,
            "pt_act": 0,
            "pt_ban": 0,
            "nc_act": 0,
            "nc_ban": 0,
            "lure": 0,
            "coins": 0,
            "cam2_lock": 0,
            "hour": 0,
        }
        self._log("0:00.0", f"Night started: {self.mode} (seed={self.seed})", "#94a3b8")

    def _log(self, t_str: str, msg: str, color: str = "#e2e8f0") -> None:
        self.events.appendleft((t_str, msg, color))

    def _update_cursor_target(self, act: List[int]) -> None:
        assert self.env is not None
        e = self.env
        mon_st = int(e.mon_state[0].item())
        mon_up = mon_st == MON_UP
        nm_z = int(e.nm_zone[0].item())
        avoid = NM_ZONES.get(nm_z) if (not mon_up and int(e.ai[0, CHAR_NIGHTMARIONNE].item()) > 0) else None

        a_off, a_mon = act[8], act[9]
        if a_mon in (MACT_TOGGLE_MON, MACT_ZERO_FLIP):
            self.cursor.move_to(*MON_ANCHORS["MON_BAR"], avoid_zone=avoid, click=True)
        elif mon_up:
            if MACT_CAM_1 <= a_mon <= MACT_CAM_8:
                self.cursor.move_to(*CAM_BTN_POS[a_mon - MACT_CAM_1], click=True)
            elif a_mon == MACT_RESET_VENT:
                self.cursor.move_to(*MON_ANCHORS["RESET_VENT"], click=True)
            elif a_mon == MACT_SYS_VENTS:
                self.cursor.move_to(*MON_ANCHORS["SYS_VENTS"], click=True)
            elif a_mon == MACT_SYS_DUCTS:
                self.cursor.move_to(*MON_ANCHORS["SYS_DUCTS"], click=True)
            elif MACT_VENT_SNARE_0 <= a_mon <= MACT_VENT_SNARE_2:
                self.cursor.move_to(*MON_ANCHORS[f"SNARE_{a_mon - MACT_VENT_SNARE_0}"], click=True)
            elif a_mon == MACT_DUCT_LURE_L:
                self.cursor.move_to(*MON_ANCHORS["LURE_L"], click=True)
            elif a_mon == MACT_DUCT_LURE_R:
                self.cursor.move_to(*MON_ANCHORS["LURE_R"], click=True)
            elif a_mon == MACT_DUCT_CLOSE_L:
                self.cursor.move_to(*MON_ANCHORS["DCLOSE_L"], click=True)
            elif a_mon == MACT_DUCT_CLOSE_R:
                self.cursor.move_to(*MON_ANCHORS["DCLOSE_R"], click=True)
            elif a_mon == MACT_WIND_MUSIC_BOX:
                self.cursor.move_to(*MON_ANCHORS["WIND"], click=False)
            elif a_mon == MACT_CHANGE_MUSIC:
                self.cursor.move_to(*MON_ANCHORS["CHGMUS"], click=True)
            elif MACT_TF_DOOR_0 <= a_mon <= MACT_TF_DOOR_2:
                self.cursor.move_to(*MON_ANCHORS[f"TF_{a_mon - MACT_TF_DOOR_0}"], click=True)
            elif a_mon == MACT_COLLECT_COINS:
                self.cursor.move_to(*MON_ANCHORS["COINS"], click=True)
            elif a_mon == MACT_BUY_DEATH_COIN:
                self.cursor.move_to(*MON_ANCHORS["BUY_DC"], click=True)
            elif a_mon == MACT_USE_DEATH_COIN:
                self.cursor.move_to(*MON_ANCHORS["USE_DC"], click=True)
            elif a_mon == MACT_CLICK_GUITAR:
                self.cursor.move_to(*MON_ANCHORS["GUITAR"], click=True)
            elif a_mon == MACT_BUY_PLUSHIE:
                self.cursor.move_to(*MON_ANCHORS["BUY_PLUSH"], click=True)
        else:
            if a_off == OFF_CLICK_HELPY:
                self.cursor.move_to(*OFFICE_ANCHORS["HELPY"], avoid_zone=avoid, click=True)
            elif a_off == OFF_TOGGLE_WET_FLOOR:
                key = "WET_R" if int(e.wet_floor_side[0].item()) == 0 else "WET_L"
                self.cursor.move_to(*OFFICE_ANCHORS[key], avoid_zone=avoid, click=True)
            elif a_off == OFF_SHOCK_SCRAP_BABY:
                self.cursor.move_to(*OFFICE_ANCHORS["SHOCK"], avoid_zone=avoid, click=True)
            elif a_off == OFF_CLICK_BONNET:
                self.cursor.move_to(*OFFICE_ANCHORS["BONNET"], avoid_zone=avoid, click=True)
            elif a_off == OFF_PAY_ROCKSTAR_FREDDY:
                self.cursor.move_to(*OFFICE_ANCHORS["PAY_RF"], avoid_zone=avoid, click=True)
            elif a_off == OFF_MUTE_PHONE:
                self.cursor.move_to(*OFFICE_ANCHORS["MUTE"], avoid_zone=avoid, click=True)
            elif a_off == OFF_CLICK_PARROT:
                self.cursor.move_to(*OFFICE_ANCHORS["PARROT"], avoid_zone=avoid, click=True)
            else:
                # Park cursor smoothly in safe Nightmarionne-free zone
                sx, sy = OFFICE_ANCHORS["SAFE"]
                if avoid is not None and avoid[0] <= sx <= avoid[2] and avoid[1] <= sy <= avoid[3]:
                    sx, sy = 760.0, 440.0
                self.cursor.move_to(sx, sy, avoid_zone=avoid, click=False)

    @torch.no_grad()
    def step_frame(self) -> None:
        if self.done:
            return
        assert self.env is not None and self.obs is not None and self.mask is not None
        assert self.h_a is not None and self.prev_act is not None and self.prev_done is not None

        acts, self.h_a = self.policy.act_only(
            self.obs, self.mask, self.prev_act, self.h_a, self.prev_done, deterministic=self.deterministic
        )
        act_list = acts[0].tolist()
        self.last_act = act_list
        self._update_cursor_target(act_list)

        self.obs, _, self.mask, _, dones, info = self.env.step(acts)
        self.prev_act = acts
        self.prev_done = dones
        self.cursor.tick()

        e = self.env
        f = int(e.frame[0].item())
        ts = fmt_time(f)

        # Log major events
        hr = min(6, f // HOUR_FRAMES)
        if hr > self._prev_flags["hour"] and hr < 6:
            self._prev_flags["hour"] = hr
            self._log(ts, f"Clock struck {hr} AM (Power {e.power[0].item()/100.0:.0f}%)", "#38bdf8")

        if int(e.duct_lure_placed[0].item()) and not self._prev_flags["lure"]:
            self._prev_flags["lure"] = 1
            side = "LEFT" if int(e.duct_lure_side[0].item()) == 0 else "RIGHT"
            self._log(ts, f"Placed Duct Audio Lure ({side})", "#a3e635")

        if int(e.has_death_coin[0].item()) and not self._prev_flags["has_dc"]:
            self._prev_flags["has_dc"] = 1
            self._log(ts, "Bought Death Coin on CAM 07!", "#facc15")

        if int(e.death_coin_used[0].item()) and not self._prev_flags["dc_used"]:
            self._prev_flags["dc_used"] = 1
            deleted = [CHAR_NAMES[i] for i in range(NUM_MAIN_CHARS) if bool(e.deleted[0, i].item())]
            who = ", ".join(deleted) if deleted else "Target"
            self._log(ts, f"DEATH COINED {who}!", "#f97316")

        if bool(e.xor_spawned[0].item()) and not self._prev_flags["xor"]:
            self._prev_flags["xor"] = 1
            self._log(ts, "XOR appeared! (6 secret challengers incoming)", "#c084fc")

        if bool(e.plushtrap_active[0].item()) and not self._prev_flags["pt_act"]:
            self._prev_flags["pt_act"] = 1
            self._log(ts, "Plushtrap spawned on CAM 06!", "#f472b6")

        if bool(e.plushtrap_banished[0].item()) and not self._prev_flags["pt_ban"]:
            self._prev_flags["pt_ban"] = 1
            self._log(ts, "Banished Plushtrap (100f watched)!", "#4ade80")

        if bool(e.nchica_active[0].item()) and not self._prev_flags["nc_act"]:
            self._prev_flags["nc_act"] = 1
            self._log(ts, "Nightmare Chica jaws closing — needs Power A/C!", "#fb7185")

        if bool(e.nchica_banished[0].item()) and not self._prev_flags["nc_ban"]:
            self._prev_flags["nc_ban"] = 1
            self._log(ts, "Banished Nightmare Chica with Power A/C!", "#22d3ee")

        if (
            self._prev_flags["pt_ban"]
            and not self._prev_flags["cam2_lock"]
            and int(e.mon_state[0].item()) == MON_UP
            and int(e.sys_view[0].item()) == SYS_CAMS
            and int(e.cam_id[0].item()) == 1
        ):
            self._prev_flags["cam2_lock"] = 1
            self._log(ts, "Locked CAM 02 (Plushie Trio stalled)!", "#4ade80")

        if act_list[8] == OFF_TYPE_LOL and not bool(e.lolbit_active[0].item()):
            self._log(ts, "Typed L-O-L (dismissed Lolbit)", "#c084fc")
        elif act_list[8] == OFF_CLICK_BONNET and not bool(e.bonnet_active[0].item()):
            self._log(ts, "Booped Bonnet's nose!", "#f472b6")
        elif act_list[8] == OFF_SHOCK_SCRAP_BABY:
            self._log(ts, "Controlled Shock on Scrap Baby!", "#fde047")
        elif act_list[9] == MACT_RESET_VENT and int(e.mon_state[0].item()) == MON_UP:
            self._log(ts, "Reset Ventilation -> 100%", "#38bdf8")

        if bool(dones[0].item()):
            self.done = True
            self.won = bool(info["won"][0].item())
            self.death_cause = int(info["death_cause"][0].item())
            if self.won:
                pwr = e.power[0].item() / 100.0
                self._log(ts, f"6:00 AM VICTORY! Power remaining: {pwr:.1f}%", "#4ade80")
            else:
                who = CHAR_NAMES[self.death_cause] if 0 <= self.death_cause < len(CHAR_NAMES) else "Power Out"
                self._log(ts, f"JUMPSCARE by {who}!", "#ef4444")


def run_gui(args: argparse.Namespace) -> None:
    import tkinter as tk
    from tkinter import ttk

    ckpts = discover_checkpoints()
    ckpt_path = args.ckpt or (ckpts[0] if ckpts else "")
    if not ckpt_path or not Path(ckpt_path).exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path!r}. Pass --ckpt <path>.")

    session = LiveSession(
        ckpt_path=ckpt_path,
        mode=args.mode,
        seed=args.seed,
        deterministic=not args.stochastic,
        mouse_travel_frames=args.mouse_travel_frames,
        device_str=args.device,
    )

    root = tk.Tk()
    root.title("UCNRL — Real-Time 60 FPS Agent Viewer")
    root.configure(bg="#0b0f17")
    root.geometry("1285x760")
    root.resizable(False, False)

    # ---- Top HUD Bar ----
    top = tk.Frame(root, bg="#111827", height=54, padx=12, pady=6)
    top.pack(fill=tk.X)
    lbl_clock = tk.Label(top, text="12 AM  0:00.0", fg="#f8fafc", bg="#111827", font=("Consolas", 18, "bold"))
    lbl_clock.pack(side=tk.LEFT, padx=(0, 18))
    lbl_stats = tk.Label(top, text="", fg="#cbd5e1", bg="#111827", font=("Consolas", 11, "bold"))
    lbl_stats.pack(side=tk.LEFT, padx=8)
    lbl_ckpt = tk.Label(top, text=session.ckpt_meta, fg="#94a3b8", bg="#111827", font=("Consolas", 9))
    lbl_ckpt.pack(side=tk.RIGHT)

    # ---- Center Split: Main Viewport (Left) + Telemetry (Right) ----
    body = tk.Frame(root, bg="#0b0f17", padx=10, pady=8)
    body.pack(fill=tk.BOTH, expand=True)

    canvas = tk.Canvas(body, width=VP_W, height=VP_H, bg="#090d14", highlightthickness=1, highlightbackground="#1f2937")
    canvas.pack(side=tk.LEFT, padx=(0, 10))

    side = tk.Canvas(body, width=415, height=VP_H, bg="#111827", highlightthickness=1, highlightbackground="#1f2937")
    side.pack(side=tk.LEFT, fill=tk.Y)

    # ---- Bottom Controls ----
    ctrl = tk.Frame(root, bg="#111827", height=58, padx=12, pady=8)
    ctrl.pack(fill=tk.X, side=tk.BOTTOM)

    paused = [False]
    speed = [float(args.speed)]
    accum = [0.0]
    last_wall = [time.perf_counter()]
    fps_est = [60.0]

    def toggle_pause(_ev=None) -> None:
        paused[0] = not paused[0]
        btn_play.configure(text="▶ Play" if paused[0] else "⏸ Pause")

    def step_once(_ev=None) -> None:
        paused[0] = True
        btn_play.configure(text="▶ Play")
        session.step_frame()
        render()

    def restart_same(_ev=None) -> None:
        session.reset(mode=mode_var.get(), seed=session.seed)
        render()

    def next_seed(_ev=None) -> None:
        session.reset(mode=mode_var.get(), seed=session.seed + 1)
        render()

    def set_speed(val: float) -> None:
        speed[0] = val
        for s_val, b in speed_btns.items():
            b.configure(bg="#2563eb" if abs(s_val - val) < 1e-6 else "#1f2937")

    def on_mode_change(_ev=None) -> None:
        session.reset(mode=mode_var.get(), seed=session.seed)
        render()

    def on_ckpt_change(_ev=None) -> None:
        sel = ckpt_var.get()
        if sel and Path(sel).exists():
            session.load_checkpoint(sel)
            lbl_ckpt.configure(text=session.ckpt_meta)
            session.reset(mode=mode_var.get(), seed=session.seed)
            render()

    def toggle_det() -> None:
        session.deterministic = not session.deterministic
        btn_det.configure(text="DET" if session.deterministic else "STOCH", bg="#16a34a" if session.deterministic else "#d97706")

    btn_play = tk.Button(ctrl, text="⏸ Pause", command=toggle_pause, bg="#2563eb", fg="white", font=("Segoe UI", 9, "bold"), relief=tk.FLAT, padx=10)
    btn_play.pack(side=tk.LEFT, padx=(0, 6))
    tk.Button(ctrl, text="⏭ +1f", command=step_once, bg="#1f2937", fg="#e2e8f0", font=("Segoe UI", 9), relief=tk.FLAT, padx=8).pack(side=tk.LEFT, padx=(0, 6))
    tk.Button(ctrl, text="↺ Restart", command=restart_same, bg="#1f2937", fg="#e2e8f0", font=("Segoe UI", 9), relief=tk.FLAT, padx=8).pack(side=tk.LEFT, padx=(0, 6))
    tk.Button(ctrl, text="🎲 Next Seed", command=next_seed, bg="#1f2937", fg="#e2e8f0", font=("Segoe UI", 9), relief=tk.FLAT, padx=8).pack(side=tk.LEFT, padx=(0, 12))

    speed_btns: Dict[float, tk.Button] = {}
    for sv in (0.25, 0.5, 1.0, 2.0, 4.0):
        b = tk.Button(
            ctrl,
            text=f"{sv:g}x",
            command=lambda v=sv: set_speed(v),
            bg="#2563eb" if abs(sv - speed[0]) < 1e-6 else "#1f2937",
            fg="white",
            font=("Consolas", 9, "bold"),
            relief=tk.FLAT,
            padx=6,
        )
        b.pack(side=tk.LEFT, padx=2)
        speed_btns[sv] = b

    tk.Label(ctrl, text="  Mode:", fg="#94a3b8", bg="#111827", font=("Segoe UI", 9)).pack(side=tk.LEFT)
    mode_var = tk.StringVar(value=session.mode)
    cb_mode = ttk.Combobox(ctrl, textvariable=mode_var, values=list(PRESET_MODES.keys()), width=7, state="readonly")
    cb_mode.pack(side=tk.LEFT, padx=4)
    cb_mode.bind("<<ComboboxSelected>>", on_mode_change)

    btn_det = tk.Button(
        ctrl,
        text="DET" if session.deterministic else "STOCH",
        command=toggle_det,
        bg="#16a34a" if session.deterministic else "#d97706",
        fg="white",
        font=("Consolas", 9, "bold"),
        relief=tk.FLAT,
        padx=8,
    )
    btn_det.pack(side=tk.LEFT, padx=6)

    tk.Label(ctrl, text="Ckpt:", fg="#94a3b8", bg="#111827", font=("Segoe UI", 9)).pack(side=tk.LEFT, padx=(8, 2))
    ckpt_list = ckpts if ckpt_path in ckpts else [ckpt_path] + ckpts
    ckpt_var = tk.StringVar(value=ckpt_path)
    cb_ckpt = ttk.Combobox(ctrl, textvariable=ckpt_var, values=ckpt_list, width=42, state="readonly")
    cb_ckpt.pack(side=tk.LEFT, padx=4)
    cb_ckpt.bind("<<ComboboxSelected>>", on_ckpt_change)

    root.bind("<space>", toggle_pause)
    root.bind("p", toggle_pause)
    root.bind(".", step_once)
    root.bind("r", restart_same)
    root.bind("n", next_seed)

    def render() -> None:
        e = session.env
        assert e is not None
        f = int(e.frame[0].item())
        pwr = max(0.0, min(100.0, e.power[0].item() / 100.0))
        usg = int(e.usage[0].item())
        nse = int(e.noise[0].item())
        tmp = e.temp[0].item()
        vnt = max(0.0, min(100.0, e.vent[0].item() / 5.0))
        coins = int(e.faz_coins[0].item())
        has_dc = bool(e.has_death_coin[0].item())
        dc_used = bool(e.death_coin_used[0].item())
        mon_st = int(e.mon_state[0].item())
        mon_up = mon_st == MON_UP

        dc_str = "DC:READY" if has_dc else ("DC:USED" if dc_used else "DC:--")
        lbl_clock.configure(text=f"{fmt_hour(f)}  {fmt_time(f)}")
        lbl_stats.configure(
            text=(
                f"MODE {session.mode} | SEED {session.seed} | "
                f"PWR {pwr:5.1f}% | USG {usg}/6 | NOISE {nse}/6 | "
                f"TEMP {tmp:5.1f}°F | VENT {vnt:4.0f}% | COINS {coins:2d} | {dc_str}"
            )
        )

        # ---- Draw Main Viewport ----
        canvas.delete("all")
        if mon_up:
            _draw_monitor(canvas, e)
        else:
            _draw_office(canvas, e, mon_st)

        # Smooth curved mouse cursor + trail + click ripples
        pts = list(session.cursor.trail)
        for idx_p in range(1, len(pts)):
            x0, y0 = pts[idx_p - 1]
            x1, y1 = pts[idx_p]
            shade = int(40 + 180 * (idx_p / max(1, len(pts))))
            col = f"#00{shade:02x}{min(255, shade + 35):02x}"
            canvas.create_line(x0, y0, x1, y1, fill=col, width=max(1, idx_p // 4))
        for rx, ry, age in session.cursor.ripples:
            rad = 4.0 + age * 2.1
            canvas.create_oval(rx - rad, ry - rad, rx + rad, ry + rad, outline="#38bdf8", width=2)
        cx, cy = session.cursor.x, session.cursor.y
        canvas.create_polygon(
            cx, cy, cx + 14, cy + 10, cx + 6, cy + 11, cx + 4, cy + 18,
            fill="#f8fafc", outline="#0284c7", width=2,
        )

        # Victory / Death overlay
        if session.done:
            canvas.create_rectangle(140, 180, 700, 330, fill="#0b0f17", outline="#4ade80" if session.won else "#ef4444", width=3)
            if session.won:
                canvas.create_text(420, 232, text="★ 6:00 AM — NIGHT CLEARED! ★", fill="#4ade80", font=("Consolas", 22, "bold"))
                canvas.create_text(420, 278, text=f"Mode {session.mode} | Remaining Power: {pwr:.1f}% | Press N for Next Seed", fill="#e2e8f0", font=("Consolas", 12))
            else:
                who = CHAR_NAMES[session.death_cause] if 0 <= session.death_cause < len(CHAR_NAMES) else "Power Out"
                canvas.create_text(420, 232, text=f"☠ JUMPSCARE: {who.upper()}", fill="#ef4444", font=("Consolas", 20, "bold"))
                canvas.create_text(420, 278, text=f"Survived {fmt_time(f)} / 4:30.0 | Power {pwr:.1f}% | Press R or N", fill="#e2e8f0", font=("Consolas", 12))

        # ---- Draw Right Telemetry Panel ----
        _draw_sidebar(side, e, session, fps_est[0], speed[0])

    def loop() -> None:
        now = time.perf_counter()
        dt = min(0.1, now - last_wall[0])
        last_wall[0] = now
        if not paused[0] and not session.done:
            accum[0] += dt * FPS * speed[0]
            steps = min(8, int(accum[0]))
            if steps > 0:
                accum[0] -= steps
                for _ in range(steps):
                    session.step_frame()
                    if session.done:
                        break
        fps_est[0] = 0.9 * fps_est[0] + 0.1 * (1.0 / max(1e-4, dt))
        render()
        root.after(16, loop)

    render()
    root.after(16, loop)
    root.mainloop()


def _draw_office(c, e: VectorizedUCNEnv, mon_st: int) -> None:
    # Background gradient-like office walls
    bg = "#080b12" if not bool(e.power_out[0].item()) else "#030407"
    c.create_rectangle(0, 0, VP_W, VP_H, fill=bg, outline="")
    c.create_rectangle(145, 70, 695, 445, fill="#111827", outline="#1e293b", width=2)

    # Nightmarionne danger zone indicator
    if int(e.ai[0, CHAR_NIGHTMARIONNE].item()) > 0:
        nz = int(e.nm_zone[0].item())
        if nz in NM_ZONES:
            x0, y0, x1, y1 = NM_ZONES[nz]
            vis = e.nm_vis[0].item()
            col = "#dc2626" if vis < 180 else "#3b1d2e"
            c.create_rectangle(x0, y0, x1, y1, outline=col, dash=(4, 4), width=2)
            c.create_text((x0 + x1) / 2, y0 + 12, text=f"Nightmarionne Z{nz}", fill="#f43f5e", font=("Consolas", 8))

    # Left Door (A)
    ld = bool(e.left_door[0].item())
    c.create_rectangle(20, 85, 135, 440, fill="#991b1b" if ld else "#0f172a", outline="#f87171" if ld else "#334155", width=3)
    c.create_text(77, 108, text="LEFT [A]", fill="#f8fafc", font=("Consolas", 11, "bold"))
    c.create_text(77, 132, text="CLOSED" if ld else "OPEN", fill="#fca5a5" if ld else "#64748b", font=("Consolas", 10, "bold"))
    l_threats = []
    if e.freddy_prog[0].item() >= 200 and int(e.ai[0, CHAR_FREDDY].item()) > 0:
        l_threats.append(f"Freddy {int(e.freddy_prog[0].item()/5)}%")
    if bool(e.nfbnm_active[0, 0].item()):
        l_threats.append(f"NFB ({int(e.nfbnm_timer[0,0].item())}f)")
    if bool(e.ballora_active[0].item()) and int(e.ballora_side[0].item()) == 0:
        l_threats.append(f"Ballora {170-int(e.ballora_timer[0].item())}f")
    if bool(e.rc_active[0].item()) and int(e.rc_side[0].item()) == 0:
        l_threats.append("R.Chica L")
    for idx, t in enumerate(l_threats):
        c.create_text(77, 180 + idx * 24, text=t, fill="#fbbf24", font=("Consolas", 9, "bold"))

    # Right Door (D)
    rd = bool(e.right_door[0].item())
    c.create_rectangle(705, 85, 820, 440, fill="#991b1b" if rd else "#0f172a", outline="#f87171" if rd else "#334155", width=3)
    c.create_text(762, 108, text="RIGHT [D]", fill="#f8fafc", font=("Consolas", 11, "bold"))
    c.create_text(762, 132, text="CLOSED" if rd else "OPEN", fill="#fca5a5" if rd else "#64748b", font=("Consolas", 10, "bold"))
    r_threats = []
    if bool(e.nfbnm_active[0, 1].item()):
        r_threats.append(f"Nightm ({int(e.nfbnm_timer[0,1].item())}f)")
    if bool(e.ballora_active[0].item()) and int(e.ballora_side[0].item()) == 1:
        r_threats.append(f"Ballora {170-int(e.ballora_timer[0].item())}f")
    if bool(e.rc_active[0].item()) and int(e.rc_side[0].item()) == 1:
        r_threats.append("R.Chica R")
    for idx, t in enumerate(r_threats):
        c.create_text(762, 180 + idx * 24, text=t, fill="#fbbf24", font=("Consolas", 9, "bold"))

    # Front Vent (W) — Top Center
    fv = bool(e.front_vent[0].item())
    jam = bool(e.wchica_jammed[0].item())
    c.create_rectangle(315, 14, 525, 76, fill="#7f1d1d" if fv else ("#713f12" if jam else "#0f172a"), outline="#f87171" if fv else "#475569", width=2)
    c.create_text(420, 32, text="FRONT VENT [W]", fill="#f8fafc", font=("Consolas", 10, "bold"))
    fv_txt = "JAMMED (W.CHICA)" if jam else ("CLOSED" if fv else "OPEN")
    v_alerts = []
    if e.vent_pos[0, 2].item() >= 279.0 and int(e.ai[0, CHAR_SPRINGTRAP].item()) > 0:
        v_alerts.append("SPRINGTRAP!")
    if bool(e.ennard_squeak[0].item()):
        v_alerts.append("ENNARD!")
    if bool(e.molten_laugh[0].item()):
        v_alerts.append("MOLTEN!")
    if v_alerts:
        fv_txt = " ".join(v_alerts)
    c.create_text(420, 56, text=fv_txt, fill="#facc15" if v_alerts else ("#fca5a5" if fv else "#64748b"), font=("Consolas", 9, "bold"))

    # Side Vent (F) — Bottom Right
    sv = bool(e.side_vent[0].item())
    c.create_rectangle(565, 345, 688, 435, fill="#7f1d1d" if sv else "#0f172a", outline="#f87171" if sv else "#475569", width=2)
    c.create_text(626, 365, text="SIDE VENT [F]", fill="#f8fafc", font=("Consolas", 9, "bold"))
    sv_alerts = []
    if bool(e.bbjj_active[0, 0].item()):
        sv_alerts.append("BB")
    if bool(e.bbjj_active[0, 1].item()):
        sv_alerts.append("JJ")
    if bool(e.afton_active[0].item()):
        sv_alerts.append(f"AFTON {int(e.afton_timer[0].item())}f!")
    c.create_text(626, 395, text=" ".join(sv_alerts) if sv_alerts else ("CLOSED" if sv else "OPEN"), fill="#fb7185" if sv_alerts else "#94a3b8", font=("Consolas", 9, "bold"))

    # Desk & Figurine & Wet Floor Sign & Fan
    c.create_rectangle(240, 315, 555, 425, fill="#1e293b", outline="#334155", width=2)
    fan_on = bool(e.fan[0].item())
    c.create_oval(372, 330, 428, 386, fill="#0284c7" if fan_on else "#1f2937", outline="#38bdf8" if fan_on else "#475569", width=2)
    c.create_text(400, 358, text="FAN\nON" if fan_on else "FAN\nOFF", fill="#f8fafc", font=("Consolas", 8, "bold"))

    # Bonnie vs Foxy desk figurine
    fig_foxy = bool(e.figurine_foxy[0].item())
    fp = max(0, min(5, int(e.foxy_stage[0].item()) - 4))
    c.create_rectangle(256, 330, 355, 395, fill="#7f1d1d" if fig_foxy else "#3b0764", outline="#ef4444" if fig_foxy else "#a855f7", width=2)
    c.create_text(305, 350, text="FOXY FIG" if fig_foxy else "BONNIE FIG", fill="#f8fafc", font=("Consolas", 8, "bold"))
    c.create_text(305, 374, text=f"Pieces: {fp}/5", fill="#fca5a5" if fp > 0 else "#cbd5e1", font=("Consolas", 8))

    # Helpy on desk
    if bool(e.helpy_active[0].item()):
        c.create_rectangle(475, 300, 548, 352, fill="#ec4899", outline="#fbcfe8", width=2)
        c.create_text(511, 326, text="HELPY!\n(CLICK)", fill="white", font=("Consolas", 8, "bold"))

    # Wet floor sign
    wfs = int(e.wet_floor_side[0].item())
    wx = 225 if wfs == 0 else 615
    c.create_polygon(wx, 385, wx - 20, 425, wx + 20, 425, fill="#eab308", outline="#fef08a", width=2)
    c.create_text(wx, 412, text="WET", fill="#111827", font=("Consolas", 8, "bold"))

    # Active Office Entities Banner Chips
    chips: List[Tuple[str, str]] = []
    if bool(e.gf_active[0].item()):
        chips.append((f"⚠ GOLDEN FREDDY ({int(e.gf_timer[0].item())}f!)", "#facc15"))
    if bool(e.tbc_active[0, 0].item()):
        chips.append((f"TOY BONNIE ({int(e.tbc_timer[0,0].item())}f)", "#38bdf8"))
    if bool(e.tbc_active[0, 1].item()):
        chips.append((f"TOY CHICA ({int(e.tbc_timer[0,1].item())}f)", "#fbbf24"))
    if bool(e.wbonnie_active[0].item()):
        chips.append((f"WITHERED BONNIE ({int(e.wbonnie_timer[0].item())}f)", "#818cf8"))
    if bool(e.nbb_standing[0].item()):
        chips.append(("⚠ NIGHTMARE BB STANDING (FLASH!)", "#f97316"))
    if int(e.freddles[0].item()) > 0:
        chips.append((f"Freddles: {int(e.freddles[0].item())}/7", "#fb923c"))
    if int(e.sbaby_stage[0].item()) > 0:
        st = int(e.sbaby_stage[0].item())
        chips.append((f"Scrap Baby Stg {st}" + (" (SHOCK!)" if st == 2 else ""), "#f43f5e"))
    if bool(e.rf_active[0].item()):
        chips.append(("R.Freddy: PLEASE DEPOSIT 5 COINS", "#fbbf24"))
    if bool(e.rb_active[0].item()):
        chips.append((f"R.Bonnie (Guitar CAM {int(e.rb_guitar_cam[0].item())+1})", "#60a5fa"))
    if bool(e.omc_active[0].item()):
        chips.append(("OMC FISH [C]!", "#ef4444"))
    if bool(e.bonnet_active[0].item()):
        chips.append(("BONNET CROSSING (CLICK)!", "#f472b6"))
    if bool(e.lolbit_active[0].item()):
        chips.append(("LOLBIT (+3 NOISE — TYPE LOL!)", "#c084fc"))
    if bool(e.nchica_active[0].item()):
        pct = max(0, min(100, int((710.0 + e.nchica_beak[0].item()) / 7.1)))
        chips.append((f"NIGHTMARE CHICA JAWS {pct}% (USE A/C!)", "#fb7185"))
    if int(e.elchip_timer[0].item()) > 0:
        chips.append(("EL CHIP AD [ENTER]", "#fb923c"))
    if int(e.phone_mute_t[0].item()) > 0:
        chips.append(("PHONE GUY (MUTE!)", "#94a3b8"))
    if bool(e.mangle_in_office[0].item()):
        chips.append(("MANGLE IN OFFICE (+1 NOISE)", "#e879f9"))

    for idx, (txt, col) in enumerate(chips[:8]):
        row, col_i = divmod(idx, 2)
        x0 = 165 + col_i * 265
        y0 = 105 + row * 44
        c.create_rectangle(x0, y0, x0 + 250, y0 + 34, fill="#1e293b", outline=col, width=2)
        c.create_text(x0 + 125, y0 + 17, text=txt, fill=col, font=("Consolas", 9, "bold"))

    # Flashlight beam
    if bool(e.flashlight[0].item()):
        c.create_polygon(420, 445, 250, 120, 590, 120, fill="", outline="#fef08a", width=2, dash=(6, 4))
        c.create_text(420, 92, text="☀ FLASHLIGHT ON [Z]", fill="#fef08a", font=("Consolas", 9, "bold"))

    # Freddy Mask overlay
    if bool(e.mask_target[0].item()):
        full = int(e.mask_anim[0].item()) >= 12
        c.create_rectangle(8, 8, VP_W - 8, VP_H - 8, outline="#a16207", width=12 if full else 5)
        c.create_text(420, 290, text="🐻 FREDDY MASK ON [SPACE]" if full else "PULLING MASK...", fill="#fde047", font=("Consolas", 14, "bold"))

    # Monitor flip bar at bottom
    bar_txt = "▲ FLIPPING MONITOR UP..." if mon_st == MON_FLIP_UP else ("▼ FLIPPING DOWN..." if mon_st == MON_FLIP_DOWN else "═════════ MONITOR BAR [S] ═════════")
    c.create_rectangle(250, 474, 790, 508, fill="#1e293b", outline="#38bdf8" if mon_st != MON_DOWN else "#475569", width=2)
    c.create_text(520, 491, text=bar_txt, fill="#e2e8f0", font=("Consolas", 10, "bold"))


def _draw_monitor(c, e: VectorizedUCNEnv) -> None:
    c.create_rectangle(0, 0, VP_W, VP_H, fill="#06120e", outline="")
    c.create_rectangle(10, 10, VP_W - 10, VP_H - 10, outline="#10b981", width=2)

    sys_v = int(e.sys_view[0].item())
    cam_id = int(e.cam_id[0].item())
    sys_title = CAM_NAMES[cam_id] if sys_v == SYS_CAMS else ("VENT SYSTEM" if sys_v == SYS_VENTS else "DUCT SYSTEM")
    c.create_text(28, 30, text=f"● REC  |  {sys_title}", anchor="w", fill="#34d399", font=("Consolas", 14, "bold"))

    if sys_v == SYS_CAMS:
        # Left camera feed content box
        c.create_rectangle(24, 58, 495, 452, fill="#091a14", outline="#065f46", width=2)
        lines: List[Tuple[str, str]] = []
        if int(e.bonnie_scramble_t[0].item()) > 0:
            lines.append(("⚠ CAMERA FEED SCRAMBLED (BONNIE)", "#ef4444"))
        if bool(e.pmangle_cam[0].item()):
            lines.append(("⚠ PHANTOM MANGLE ON SCREEN!", "#e879f9"))
        if bool(e.pbb_cam[0].item()):
            lines.append(("⚠ PHANTOM BB ON SCREEN! (SWITCH!)", "#facc15"))
        if int(e.cam_coins[0].item()) > 0:
            lines.append((f"🪙 {int(e.cam_coins[0].item())} Faz-Coins visible on camera", "#fde047"))
        if bool(e.rb_active[0].item()) and int(e.rb_guitar_cam[0].item()) == cam_id:
            lines.append(("🎸 ROCKSTAR BONNIE'S GUITAR HERE!", "#60a5fa"))

        if cam_id == 0:
            lines.append((f"Freddy Fazbear progress: {e.freddy_prog[0].item()/5.0:.0f}%", "#f59e0b"))
            if bool(e.rc_active[0].item()) and int(e.rc_side[0].item()) == 0:
                lines.append(("Rockstar Chica in Left Hall", "#fbbf24"))
        elif cam_id == 1:
            pl_any = any(bool(e.plush_active[0, i].item()) for i in range(3))
            lines.append(("CAM 02 PLUSHIE STALL ACTIVE!" if pl_any else "Right Hall (CAM 02)", "#4ade80"))
            for idx, cid in enumerate((CHAR_NIGHTMARE_BONNIE, CHAR_NIGHTMARE_MANGLE, CHAR_CIRCUS_BABY)):
                st = "BOUGHT" if bool(e.plush_bought[0, idx].item()) else ("STALLED ✓" if bool(e.plush_active[0, idx].item()) else f"Hour {int(e.plush_spawn_hour[0, idx].item())} AM")
                lines.append((f"  • {CHAR_NAMES[cid]}: {st}", "#a7f3d0"))
        elif cam_id == 2:
            lines.append((f"Lefty Irritation: {e.lefty_irrit[0].item()/18.0:.0f}%", "#c084fc"))
        elif cam_id == 3:
            lines.append((f"Marionette Music Box: {e.music_box[0].item():.0f}%", "#38bdf8"))
            lines.append((f"Chica Kitchen Stage: {int(e.chica_stage[0].item())}/2", "#facc15"))
        elif cam_id == 4:
            lines.append((f"Pirate Cove — Foxy Stage {int(e.foxy_stage[0].item())}/10", "#f87171"))
        elif cam_id == 5:
            ftf_del = bool(e.deleted[0, CHAR_FUNTIME_FOXY].item())
            lines.append(("Funtime Foxy: DELETED BY DEATH COIN ✓" if ftf_del else f"Funtime Foxy Showtime: {int(e.ftfoxy_show_hour[0].item())} AM", "#4ade80" if ftf_del else "#f472b6"))
            if bool(e.plushtrap_banished[0].item()):
                lines.append(("Plushtrap: BANISHED ✓", "#4ade80"))
            elif bool(e.plushtrap_active[0].item()):
                w = int(e.plushtrap_watched[0].item())
                lines.append((f"Plushtrap ON CHAIR! Watch: {w}/100f", "#facc15"))
                # Draw live watch progress bar
                c.create_rectangle(60, 355, 455, 385, fill="#1f2937", outline="#facc15", width=2)
                c.create_rectangle(62, 357, 62 + int(391 * min(1.0, w / 100.0)), 383, fill="#4ade80", outline="")
            else:
                lines.append(("Plushtrap: Waiting for XOR + 14s...", "#94a3b8"))
        elif cam_id == 6:
            lines.append(("PRIZE CORNER", "#facc15"))
            lines.append((f"  Death Coin (10 coins): {'OWNED' if bool(e.has_death_coin[0].item()) else ('USED' if bool(e.death_coin_used[0].item()) else 'AVAILABLE')}", "#fde047"))
            lines.append((f"  Your Faz-Coins: {int(e.faz_coins[0].item())}", "#e2e8f0"))
        elif cam_id == 7:
            lines.append((f"Toy Freddy — Mr. Hugs Door {int(e.tf_mrhugs_door[0].item())+1} | Closed Door {int(e.tf_closed_door[0].item())+1}", "#fb923c"))
            if bool(e.tf_gameover[0].item()):
                lines.append(("⚠ TOY FREDDY GAME OVER!", "#ef4444"))

        for i, (txt, col) in enumerate(lines[:10]):
            c.create_text(44, 92 + i * 28, text=txt, anchor="w", fill=col, font=("Consolas", 11, "bold"))

    elif sys_v == SYS_VENTS:
        c.create_rectangle(24, 58, 495, 452, fill="#091a14", outline="#065f46", width=2)
        c.create_text(260, 82, text="VENT RADAR (SNARE & CRAWLERS)", fill="#34d399", font=("Consolas", 11, "bold"))
        snare = int(e.vent_snare[0].item())
        for lane in range(3):
            x = 120 + lane * 140
            c.create_line(x, 110, x, 415, fill="#1f2937", width=18)
            if lane == snare:
                c.create_rectangle(x - 22, 200, x + 22, 224, fill="#dc2626", outline="#fca5a5")
                c.create_text(x, 212, text="SNARE", fill="white", font=("Consolas", 7, "bold"))
        v_names = ["Mangle", "W.Chica", "Spring", "Ennard", "Molten"]
        v_cols = ["#f472b6", "#facc15", "#84cc16", "#e2e8f0", "#fb923c"]
        v_lens = [127.0, 242.0, 279.0]
        for vi in range(5):
            path_i = int(e.vent_path[0, vi].item())
            frac = min(1.0, e.vent_pos[0, vi].item() / v_lens[path_i])
            x = 120 + path_i * 140
            y = 115 + frac * 295
            c.create_oval(x - 10, y - 10, x + 10, y + 10, fill=v_cols[vi], outline="black")
            c.create_text(x + 28, y, text=v_names[vi], fill=v_cols[vi], font=("Consolas", 8, "bold"))

    else:  # SYS_DUCTS
        c.create_rectangle(24, 58, 495, 452, fill="#091a14", outline="#065f46", width=2)
        c.create_text(260, 82, text="DUCT RADAR (AUDIO LURE & DUCT DOOR)", fill="#34d399", font=("Consolas", 11, "bold"))
        for lane, lx in ((0, 175), (1, 355)):
            c.create_line(lx, 110, lx, 415, fill="#1f2937", width=26)
            if bool(e.duct_lure_placed[0].item()) and int(e.duct_lure_side[0].item()) == lane:
                c.create_oval(lx - 26, 235, lx + 26, 287, outline="#4ade80", width=3)
                c.create_text(lx, 261, text="LURE", fill="#4ade80", font=("Consolas", 9, "bold"))
            if int(e.duct_closed_side[0].item()) == lane:
                c.create_rectangle(lx - 32, 385, lx + 32, 408, fill="#dc2626", outline="#fca5a5")
                c.create_text(lx, 396, text="CLOSED", fill="white", font=("Consolas", 8, "bold"))
        d_names = ["HFrog", "Hippo", "Pigp", "Nedd", "Orv"]
        for di in range(5):
            ln = int(e.duct_lane[0, di].item())
            pos = int(e.duct_pos[0, di].item())
            lx = 175 if ln == 0 else 355
            ly = 125 + pos * 68 + (di - 2) * 5
            c.create_oval(lx - 8, ly - 8, lx + 8, ly + 8, fill="#f59e0b", outline="black")
            c.create_text(lx + 36, ly, text=d_names[di], fill="#fde68a", font=("Consolas", 8, "bold"))

    # Right Mini Camera Map
    c.create_rectangle(512, 238, 815, 498, fill="#0b1512", outline="#10b981", width=1)
    for cid, (bx, by) in CAM_BTN_POS.items():
        active = (sys_v == SYS_CAMS) and (cam_id == cid)
        c.create_rectangle(bx - 34, by - 16, bx + 34, by + 16, fill="#10b981" if active else "#111827", outline="#34d399", width=1)
        c.create_text(bx, by, text=f"CAM 0{cid+1}", fill="#022c22" if active else "#a7f3d0", font=("Consolas", 8, "bold"))

    for key, label, act_on in (
        ("SYS_VENTS", "VENTS", sys_v == SYS_VENTS),
        ("SYS_DUCTS", "DUCTS", sys_v == SYS_DUCTS),
        ("RESET_VENT", "RST VENT", False),
    ):
        bx, by = MON_ANCHORS[key]
        c.create_rectangle(bx - 40, by - 15, bx + 40, by + 15, fill="#0284c7" if act_on else "#1e293b", outline="#38bdf8", width=1)
        c.create_text(bx, by, text=label, fill="white", font=("Consolas", 8, "bold"))


def _draw_sidebar(s, e: VectorizedUCNEnv, session: LiveSession, fps_val: float, spd: float) -> None:
    s.delete("all")
    s.create_text(14, 16, text=f"AGENT TELEMETRY  ({fps_val:4.0f} UI fps | {spd:g}x)", anchor="w", fill="#94a3b8", font=("Consolas", 9, "bold"))

    # 1. Active Tool Selector
    cur_tool = int(e.tool[0].item())
    s.create_text(14, 40, text="OFFICE TOOL:", anchor="w", fill="#64748b", font=("Consolas", 8, "bold"))
    for ti in range(6):
        x0 = 14 + ti * 65
        on = ti == cur_tool
        s.create_rectangle(x0, 52, x0 + 60, 78, fill=TOOL_COLORS[ti] if on else "#1f2937", outline="#f8fafc" if on else "#334155", width=2 if on else 1)
        s.create_text(x0 + 30, 65, text=TOOL_LABELS[ti], fill="#0b0f17" if on else "#94a3b8", font=("Consolas", 8, "bold"))

    # 2. Keyboard Reflex LEDs
    a = session.last_act
    keys = [
        ("A:LD", bool(e.left_door[0].item())),
        ("D:RD", bool(e.right_door[0].item())),
        ("W:FV", bool(e.front_vent[0].item())),
        ("F:SV", bool(e.side_vent[0].item())),
        ("SPC", bool(e.mask_target[0].item())),
        ("Z:FL", bool(e.flashlight[0].item())),
        ("FAN", bool(e.fan[0].item())),
        ("MON", int(e.mon_state[0].item()) != MON_DOWN),
    ]
    s.create_text(14, 96, text="CONTROLS (60 Hz INSTANT):", anchor="w", fill="#64748b", font=("Consolas", 8, "bold"))
    for ki, (ktxt, kon) in enumerate(keys):
        x0 = 14 + ki * 49
        s.create_rectangle(x0, 108, x0 + 45, 132, fill="#ef4444" if kon else "#1f2937", outline="#fca5a5" if kon else "#334155")
        s.create_text(x0 + 22, 120, text=ktxt, fill="white" if kon else "#64748b", font=("Consolas", 8, "bold"))

    # 3. Key Gauges (Power, Vent, Music Box, Music Man, Lefty, Phantom Freddy)
    s.create_text(14, 150, text="SYSTEM & THREAT METERS:", anchor="w", fill="#64748b", font=("Consolas", 8, "bold"))
    gauges = [
        ("Power", max(0.0, e.power[0].item() / 10100.0), f"{e.power[0].item()/100.0:.1f}%", "#22c55e" if e.power[0].item() > 2500 else "#ef4444"),
        ("Ventilation", max(0.0, e.vent[0].item() / 500.0), f"{e.vent[0].item()/5.0:.0f}%", "#38bdf8"),
        ("Music Box", max(0.0, e.music_box[0].item() / 100.0), f"{e.music_box[0].item():.0f}%", "#a855f7"),
        ("Music Man", min(1.0, e.mm_irrit[0].item() / 10000.0), f"{e.mm_irrit[0].item()/100.0:.0f}%", "#f59e0b" if e.mm_irrit[0].item() < 6500 else "#ef4444"),
        ("Lefty", min(1.0, e.lefty_irrit[0].item() / 1800.0), f"{e.lefty_irrit[0].item()/18.0:.0f}%", "#c084fc"),
        ("P.Freddy", max(0.0, min(1.0, e.pfreddy_val[0].item() / 255.0)), f"{int(e.pfreddy_val[0].item())}", "#fb923c"),
    ]
    for gi, (gname, frac, val_txt, gcol) in enumerate(gauges):
        y = 164 + gi * 22
        s.create_text(14, y + 7, text=gname, anchor="w", fill="#cbd5e1", font=("Consolas", 8))
        s.create_rectangle(100, y + 1, 345, y + 14, fill="#0f172a", outline="#334155")
        s.create_rectangle(101, y + 2, 101 + int(243 * max(0.0, min(1.0, frac))), y + 13, fill=gcol, outline="")
        s.create_text(398, y + 7, text=val_txt, anchor="e", fill="#e2e8f0", font=("Consolas", 8, "bold"))

    # 4. Macro Checklist Badges
    s.create_text(14, 304, text="50/20+ MACRO CHECKLIST:", anchor="w", fill="#64748b", font=("Consolas", 8, "bold"))
    badges = [
        ("Duct Lure", bool(e.duct_lure_placed[0].item())),
        ("DC Bought", bool(e.has_death_coin[0].item()) or bool(e.death_coin_used[0].item())),
        ("FTF Deleted", bool(e.deleted[0, CHAR_FUNTIME_FOXY].item())),
        ("PT Banished", bool(e.plushtrap_banished[0].item())),
        ("NC Banished", bool(e.nchica_banished[0].item())),
        ("CAM02 Stall", int(e.cam_id[0].item()) == 1 and bool(e.plushtrap_banished[0].item())),
    ]
    for bi, (btxt, bdone) in enumerate(badges):
        row, col_i = divmod(bi, 3)
        x0 = 14 + col_i * 130
        y0 = 316 + row * 24
        s.create_rectangle(x0, y0, x0 + 124, y0 + 20, fill="#14532d" if bdone else "#1f2937", outline="#4ade80" if bdone else "#334155")
        s.create_text(x0 + 62, y0 + 10, text=("✓ " if bdone else "· ") + btxt, fill="#bbf7d0" if bdone else "#64748b", font=("Consolas", 8, "bold"))

    # 5. Live Event Log
    s.create_text(14, 376, text="LIVE ACTION & EVENT FEED:", anchor="w", fill="#64748b", font=("Consolas", 8, "bold"))
    s.create_rectangle(12, 388, 403, 510, fill="#090d14", outline="#1e293b")
    for ei, (et, emsg, ecol) in enumerate(list(session.events)[:7]):
        s.create_text(18, 400 + ei * 16, text=f"[{et}] {emsg[:44]}", anchor="w", fill=ecol, font=("Consolas", 8))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Real-time 60 FPS interactive viewer for trained UCNRL agents")
    p.add_argument("--ckpt", type=str, default="", help="Path to policy .pt checkpoint (auto-detects latest if omitted)")
    p.add_argument("--mode", type=str, default="50/20", choices=list(PRESET_MODES.keys()), help="Difficulty preset")
    p.add_argument("--seed", type=int, default=99999, help="Night RNG seed")
    p.add_argument("--stochastic", action="store_true", help="Use stochastic sampling instead of deterministic argmax")
    p.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier (1.0 = real-time 60 FPS)")
    p.add_argument("--mouse-travel-frames", type=int, default=2, help="Smooth-mouse glide travel frames")
    p.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"], help="Inference device (cpu avoids GPU contention)")
    p.add_argument("--headless-smoke", action="store_true", help="Run 120 frames headlessly to verify and print FPS")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.headless_smoke:
        ckpts = discover_checkpoints()
        ckpt = args.ckpt or ckpts[0]
        sess = LiveSession(ckpt, mode=args.mode, seed=args.seed, deterministic=not args.stochastic, mouse_travel_frames=args.mouse_travel_frames, device_str=args.device)
        t0 = time.perf_counter()
        for _ in range(180):
            sess.step_frame()
        dt = time.perf_counter() - t0
        print(f"[SMOKE OK] ckpt={sess.ckpt_meta} mode={args.mode} 180 frames in {dt:.3f}s ({180/dt:.1f} FPS on {args.device})")
        for et, em, _ in list(sess.events)[:6]:
            print(f"  [{et}] {em}")
        return
    run_gui(args)


if __name__ == "__main__":
    main()
