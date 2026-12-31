"""Real-time CV + state-mirroring perception: converts 1280x720 Steam UCN BGR frames into obs[147] + mask[64]."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import torch

from ucnrl.bridge.audio import AudioCueState
from ucnrl.bridge.coords import (
    SHOP_OFFSETS,
    CAM7_BABY_TPL_PATH,
    DC_ICON_TPL_PATH,
    ENNARD_ANCHOR_PATH,
    ENNARD_ANCHOR_WORLD_X,
    FAZCOIN_TPL_PATH,
    FREDDLE_TPL_PATHS,
    GUITAR_TPL_PATH,
    MUTE_CALL_TPL_PATH,
    OFFICE_MAX_SCROLL,
    PAY5_TPL_PATH,
    SHOCK_TPL_PATH,
    SPRINGTRAP_TPL_PATH,
    TF_MAP_TPL_PATH,
)
from ucnrl.bridge.hud_ocr import ClickteamHUDOCR

from ucnrl.sim.constants import (
    BUY_PLUSH_ACTIONS,
    CLOCK_TICK_FRAMES,
    MACT_VENT_SNARE_0,
    MACT_VENT_SNARE_2,
    MACT_SYS_CAMS,
    NUM_MONITOR_ACTIONS,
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
    MACT_WIND_MUSIC_BOX,
    MACT_ZERO_FLIP,
    MON_DOWN,
    MON_UP,
    NIGHT_FRAMES,
    OFF_CLICK_BONNET,
    OFF_CLICK_HELPY,
    OFF_CLICK_PARROT,
    OFF_DISMISS_EL_CHIP,
    OFF_LOOK_LEFT,
    OFF_LOOK_RIGHT,
    OFF_MUTE_PHONE,
    OFF_OMC_CATCH,
    OFF_PAY_ROCKSTAR_FREDDY,
    OFF_SHOCK_SCRAP_BABY,
    OFF_TOGGLE_WET_FLOOR,
    OFF_TYPE_LOL,
    SYS_CAMS,
    SYS_DUCTS,
    SYS_VENTS,
    TOOL_GMB,
    TOOL_HEATER,
    TOOL_NONE,
    TOOL_POWER_AC,
    TOOL_POWER_GEN,
    TOOL_SILENT_VENT,
    TOTAL_ACTION_LOGITS,
)


class SteamUCNPerception:
    """Extracts 147-dim fair-play observation + 64-dim action mask from live 1280x720 UCN frames.

    Combines direct visual cues (monitor state, active camera highlight, vent warning, blackout,
    yellow/gold alerts, Nightmare Chica jaws) with synchronized physical mirrors of the UCN
    power/temp/vent/control model so the recurrent policy receives a well-formed 60 Hz stream.
    """

    OBS_DIM = 148  # 147 = office pan (sim obs layout)

    def __init__(self, points: Dict[str, Tuple[int, int]], device: torch.device) -> None:
        self.points = points
        self.device = device
        self._ennard_tpl: Optional[np.ndarray] = (
            cv2.imread(str(ENNARD_ANCHOR_PATH), cv2.IMREAD_GRAYSCALE) if ENNARD_ANCHOR_PATH.exists() else None
        )
        self._cam7_tpl: Optional[np.ndarray] = (
            cv2.imread(str(CAM7_BABY_TPL_PATH), cv2.IMREAD_GRAYSCALE) if CAM7_BABY_TPL_PATH.exists() else None
        )
        self._tf_tpl: Optional[np.ndarray] = (
            cv2.imread(str(TF_MAP_TPL_PATH), cv2.IMREAD_GRAYSCALE) if TF_MAP_TPL_PATH.exists() else None
        )
        self._coin_tpl: Optional[np.ndarray] = (
            cv2.resize(cv2.imread(str(FAZCOIN_TPL_PATH), cv2.IMREAD_GRAYSCALE), (0, 0), fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            if FAZCOIN_TPL_PATH.exists()
            else None
        )
        self._mute_tpl_full: Optional[np.ndarray] = (
            cv2.imread(str(MUTE_CALL_TPL_PATH), cv2.IMREAD_GRAYSCALE) if MUTE_CALL_TPL_PATH.exists() else None
        )
        self._mute_tpl: Optional[np.ndarray] = (
            cv2.resize(self._mute_tpl_full, (0, 0), fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            if self._mute_tpl_full is not None
            else None
        )
        self._st_tpl: Optional[np.ndarray] = (
            cv2.imread(str(SPRINGTRAP_TPL_PATH), cv2.IMREAD_GRAYSCALE) if SPRINGTRAP_TPL_PATH.exists() else None
        )
        self._dc_tpl: Optional[np.ndarray] = (
            cv2.imread(str(DC_ICON_TPL_PATH), cv2.IMREAD_GRAYSCALE) if DC_ICON_TPL_PATH.exists() else None
        )
        self._shock_tpl: Optional[np.ndarray] = (
            cv2.imread(str(SHOCK_TPL_PATH), cv2.IMREAD_GRAYSCALE) if SHOCK_TPL_PATH.exists() else None
        )
        self._pay5_tpl: Optional[np.ndarray] = (
            cv2.imread(str(PAY5_TPL_PATH), cv2.IMREAD_GRAYSCALE) if PAY5_TPL_PATH.exists() else None
        )
        self._guitar_tpl: Optional[np.ndarray] = (
            cv2.imread(str(GUITAR_TPL_PATH), cv2.IMREAD_GRAYSCALE) if GUITAR_TPL_PATH.exists() else None
        )
        self._freddle_spots = (
            (550, 645, 510, 610),
            (705, 810, 305, 425),
            (1315, 1415, 510, 635),
        )
        self._freddle_tpls = [
            cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) if p.exists() else None for p in FREDDLE_TPL_PATHS
        ]
        self.ocr = ClickteamHUDOCR()
        self.reset()

    def reset(self) -> None:
        self.frame = 0
        self.power = 100.0
        self.temp = 60.0
        self.vent = 500.0
        self.faz_coins = 0
        self.has_dc = False
        self.dc_used = False

        self.mon_up = False
        self.sys_view = SYS_CAMS
        self.cam_id = 0
        self.vent_snare = 0
        self.duct_lure_side = 0
        self.duct_lure_placed = False
        self.duct_closed_side = 1
        self.wet_floor_side = 0

        self.left_door = False
        self.right_door = False
        self.front_vent = False
        self.side_vent = False
        self.fan = True
        self.tool = TOOL_NONE
        self.mask = False
        self.flashlight = False

        self.office_scroll_x = OFFICE_MAX_SCROLL // 2
        self.music_box_pct = 100.0
        self.fig_foxy = False
        self.cam_coins = 0
        self.dynamic_targets: Dict[str, Tuple[int, int]] = {}
        self.active_alerts: list[str] = []
        self.last_luma = 0.0
        self.vent_warn = False
        self.blackout_flicker = False
        self.nchica_vis = 0.0
        self.elchip_vis = False
        self.lolbit_vis = False
        self.mute_vis = False
        self.gf_vis = False
        self.nbb_vis = False
        self.helpy_vis = False
        self.omc_vis = False
        self.st_vent_vis = False
        self.bb_vent_vis = False
        self.jj_vent_vis = False
        self.sb_stage = 0
        self.rf_vis = False
        self.tb_vis = False
        self.tc_vis = False
        self.wb_vis = False
        self.freddles_count = 0
        self.nm_vis_level = 0.0
        self.nightmarionne_bbox: Optional[Tuple[int, int, int, int]] = None
        self.pm_cam_vis = False
        self.pm_office_vis = False
        self.pbb_cam_vis = False
        self.rc_cam_vis = False
        self.rc_side_seen: Optional[int] = None
        self.guitar_vis = False
        self.rb_active_latch = False
        self.freddy_c1_prog = 0.0
        self.pt_cam6_vis = False
        self.pt_watch_frames = 0
        self.rxq_vis = False
        self.bonnet_vis = False
        self._prev_mon_up = False
        self._prev_mask = False
        self._flicker_suppress_frames = 30

    def _patch_mean_bgr(self, img: np.ndarray, cx: int, cy: int, r: int = 12) -> Tuple[float, float, float]:
        x0, x1 = max(0, cx - r), min(img.shape[1], cx + r)
        y0, y1 = max(0, cy - r), min(img.shape[0], cy + r)
        patch = img[y0:y1, x0:x1]
        if patch.size == 0:
            return 0.0, 0.0, 0.0
        m = patch.reshape(-1, 3).mean(axis=0)
        return float(m[0]), float(m[1]), float(m[2])

    def update_from_action(self, act: list[int]) -> None:
        """Advance synchronized control/physics mirror by 1/60s after applying an action."""
        self.frame += 1
        self.left_door = bool(act[0])
        self.right_door = bool(act[1])
        self.front_vent = bool(act[2])
        self.side_vent = bool(act[3])
        self.fan = bool(act[4])
        self.tool = int(act[5])
        self.mask = bool(act[6]) and not self.mon_up
        self.flashlight = bool(act[7]) and not self.mon_up

        a_off, a_mon = int(act[8]), int(act[9])
        if a_off == OFF_TOGGLE_WET_FLOOR and not self.mon_up:
            self.wet_floor_side = 1 - self.wet_floor_side

        if self.mon_up:
            if a_mon == MACT_RESET_VENT:
                self.vent = 500.0
            elif MACT_CAM_1 <= a_mon <= MACT_CAM_8:
                self.cam_id = a_mon - MACT_CAM_1
                self.sys_view = SYS_CAMS
            elif a_mon == MACT_SYS_VENTS:
                self.sys_view = SYS_VENTS
            elif a_mon == MACT_SYS_DUCTS:
                self.sys_view = SYS_DUCTS
            elif a_mon == MACT_SYS_CAMS:
                self.sys_view = SYS_CAMS
            elif a_mon == MACT_DUCT_LURE_L:
                self.duct_lure_side = 0
                self.duct_lure_placed = True
                self.sys_view = SYS_DUCTS
            elif a_mon == MACT_DUCT_LURE_R:
                self.duct_lure_side = 1
                self.duct_lure_placed = True
                self.sys_view = SYS_DUCTS
            elif a_mon == MACT_DUCT_CLOSE_L:
                self.duct_closed_side = 0
                self.sys_view = SYS_DUCTS
            elif a_mon == MACT_DUCT_CLOSE_R:
                self.duct_closed_side = 1
                self.sys_view = SYS_DUCTS
            elif a_mon == MACT_BUY_DEATH_COIN and self.faz_coins >= 10:
                self.faz_coins -= 10
                self.has_dc = True
            elif a_mon == MACT_USE_DEATH_COIN and self.has_dc:
                self.has_dc = False
                self.dc_used = True
            elif a_mon == MACT_CLICK_GUITAR:
                self.rb_active_latch = False

        # Approximate real UCN power/temp/vent physics (kept in sync with HUD cues)
        non_gen = 1 if (self.tool not in (TOOL_NONE, TOOL_POWER_GEN)) else 0
        usage = min(6, int(self.left_door) + int(self.right_door) + int(self.front_vent) + int(self.side_vent) + int(self.fan) + non_gen + int(self.mon_up) + int(self.flashlight))
        eff_u = max(0, usage + 1 - (1 if self.tool == TOOL_POWER_GEN else 0))
        self.power = max(0.0, self.power - (eff_u * eff_u) / (7.2 * 100.0))

        # Temp update (exact Clickteam rates per second / 60)
        d_temp = 0.0
        if self.tool == TOOL_POWER_AC:
            d_temp = -4.0 / FPS
        elif self.fan and self.tool == TOOL_SILENT_VENT:
            d_temp = -2.5 / FPS
        elif self.fan:
            d_temp = -2.0 / FPS
        elif self.tool == TOOL_SILENT_VENT:
            d_temp = 0.5 / FPS
        else:
            d_temp = 1.0 / FPS
        if self.tool == TOOL_HEATER:
            d_temp += 4.0 / FPS
        self.temp = max(60.0, min(120.0, self.temp + d_temp))

        # Vent drain
        self.vent = max(0.0, self.vent - (20.0 if self.temp >= 119.5 else 10.0) / FPS)

    def measure_scroll_x(self, bgr_1280x720: np.ndarray) -> int:
        """Fast (<0.2ms) live horizontal office pan offset readout for closed-loop auto-pan."""
        if self._ennard_tpl is not None:
            strip = cv2.cvtColor(bgr_1280x720[95:220, :], cv2.COLOR_BGR2GRAY)
            res = cv2.matchTemplate(strip, self._ennard_tpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if max_val > 0.45:
                self.office_scroll_x = max(0, min(OFFICE_MAX_SCROLL, int(ENNARD_ANCHOR_WORLD_X - max_loc[0])))
        return self.office_scroll_x

    def _crop_world(self, img: np.ndarray, wx0: int, wx1: int, y0: int, y1: int) -> Optional[np.ndarray]:
        x0 = max(0, wx0 - self.office_scroll_x)
        x1 = min(img.shape[1], wx1 - self.office_scroll_x)
        if x1 - x0 < 20:
            return None
        return img[y0:y1, x0:x1]

    def extract(self, bgr_1280x720: np.ndarray, audio: Optional[AudioCueState] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Analyze a live 1280x720 BGR frame (+ optional WASAPI stereo audio) and build `(obs[1,147], mask[1,64])`."""
        # Zero-copy 2x subsampled BGR view (640x360) for fast <0.2ms color/mask checks!
        b2 = bgr_1280x720[::2, ::2]
        gray = cv2.cvtColor(bgr_1280x720, cv2.COLOR_BGR2GRAY)
        self.dynamic_targets.clear()
        self.active_alerts.clear()
        self.mute_vis = False
        self.gf_vis = False
        self.nbb_vis = False
        self.helpy_vis = False
        self.omc_vis = False
        self.st_vent_vis = False
        self.bb_vent_vis = False
        self.jj_vent_vis = False
        self.sb_stage = 0
        self.rf_vis = False
        self.tb_vis = False
        self.tc_vis = False
        self.wb_vis = False
        self.freddles_count = 0
        self.nm_vis_level = 0.0
        self.nightmarionne_bbox = None
        self.pm_cam_vis = False
        self.pm_office_vis = False
        self.pbb_cam_vis = False
        self.rc_cam_vis = False
        self.guitar_vis = False
        self.freddy_c1_prog = 0.0
        self.pt_cam6_vis = False
        self.rxq_vis = False
        self.bonnet_vis = False
        self.elchip_vis = False
        self.lolbit_vis = False
        self.cam_coins = 0

        # 0. Exact Clickteam HUD Bitmap OCR (<0.4ms): real Power %, Clock, Faz-Coins, Temp!
        if self.ocr.ready:
            p_ocr = self.ocr.read_power(gray)
            if p_ocr is not None:
                self.power = float(p_ocr)
            c_ocr = self.ocr.read_clock_sec(gray)
            if c_ocr is not None:
                # Sync internal 60 FPS frame counter cleanly to UCN's real clock
                new_f = int(round(c_ocr * FPS))
                if abs(new_f - self.frame) > 6:
                    self.frame = new_f
            cn_ocr = self.ocr.read_coins(gray)
            if cn_ocr is not None:
                self.faz_coins = int(cn_ocr)
            t_ocr = self.ocr.read_temp(gray)
            if t_ocr is not None:
                self.temp = float(t_ocr)

        # 0a. Global visual Death Coin owned check (top-left (D) icon at 28..80, 92..144)
        if self._dc_tpl is not None:
            _, dc_v, _, _ = cv2.minMaxLoc(cv2.matchTemplate(gray[84:154, 20:90], self._dc_tpl, cv2.TM_CCOEFF_NORMED))
            if dc_v > 0.65:
                self.has_dc = True
                self.active_alerts.append("DC")
            elif self.has_dc and dc_v < 0.45:
                self.has_dc = False
                self.dc_used = True

        # 0b. Coarse-to-fine random-position MUTE CALL detector (~0.5ms, works in office & cams!)
        gray_half = cv2.resize(gray, (640, 360), interpolation=cv2.INTER_AREA)
        if self._mute_tpl is not None and self._mute_tpl_full is not None:
            _, mc_v, _, mc_loc = cv2.minMaxLoc(cv2.matchTemplate(gray_half, self._mute_tpl, cv2.TM_CCOEFF_NORMED))
            if mc_v > 0.56:
                fh, fw = self._mute_tpl_full.shape
                rx0, ry0 = max(0, mc_loc[0] * 2 - 12), max(0, mc_loc[1] * 2 - 12)
                rx1, ry1 = min(gray.shape[1], rx0 + fw + 24), min(gray.shape[0], ry0 + fh + 24)
                if (rx1 - rx0) >= fw and (ry1 - ry0) >= fh:
                    _, fv, _, floc = cv2.minMaxLoc(cv2.matchTemplate(gray[ry0:ry1, rx0:rx1], self._mute_tpl_full, cv2.TM_CCOEFF_NORMED))
                    if fv > 0.78:
                        self.mute_vis = True
                        self.dynamic_targets["MUTE_CALL"] = (int(rx0 + floc[0] + fw // 2), int(ry0 + floc[1] + fh // 2))
                        self.active_alerts.append("MUTE")

        # 1. Detect Monitor UP + exact System View via the 3 top-right teal tabs:
        tab_active = []
        for key in ("SYS_CAMS", "SYS_VENTS", "SYS_DUCTS"):
            b, g, r = self._patch_mean_bgr(bgr_1280x720, *self.points[key], r=18)
            is_teal = (g > 115.0) and (b > 80.0) and (r < 90.0) and ((g - r) > 55.0)
            tab_active.append(is_teal)

        if any(tab_active):
            self.mon_up = True
            self.sys_view = int(np.argmax(tab_active))
            # Self-sync active tool from far-right teal indicator boxes (y=86,120,154,188,222,256 at x=1108)
            tool_ys = (256, 86, 120, 154, 188, 222)  # 0=OFF, 1=GEN, 2=SV, 3=HEAT, 4=AC, 5=GMB
            t_scores = []
            for ty in tool_ys:
                tb, tg, tr = self._patch_mean_bgr(bgr_1280x720, 1108, ty, r=5)
                t_scores.append(tg + tb - 1.5 * tr)
            best_t = int(np.argmax(t_scores))
            if t_scores[best_t] > 180.0:
                self.tool = best_t
        else:
            self.mon_up = False

        # 2. System-specific visual detectors
        if self.mon_up and self.sys_view == SYS_CAMS:
            cam_scores = []
            for cid in range(1, 9):
                b, g, r = self._patch_mean_bgr(bgr_1280x720, *self.points[f"CAM_{cid}"], r=10)
                cam_scores.append((g + 0.7 * r) - 2.0 * b)
            best_cam = int(np.argmax(cam_scores))
            if cam_scores[best_cam] > 140.0:
                self.cam_id = best_cam

            # Full-screen silver '·F·' Faz-Coin template finder (half-res -> ~1ms across whole cam feed!)
            if self._coin_tpl is not None:
                res_fc = cv2.matchTemplate(gray_half[35:325, :], self._coin_tpl, cv2.TM_CCOEFF_NORMED)
                res_fc[:, 525:] = 0.0  # exclude right HUD buttons
                ch, cw = self._coin_tpl.shape
                ys, xs = np.where(res_fc > 0.56)
                found_coins = []
                for py, px in zip(ys, xs):
                    pt = (int((px + cw * 0.5) * 2), int((py + 35 + ch * 0.5) * 2))
                    if not any(abs(pt[0] - q[0]) < 40 and abs(pt[1] - q[1]) < 40 for q in found_coins):
                        found_coins.append(pt)
                if found_coins:
                    self.cam_coins = len(found_coins)
                    self.dynamic_targets["CAM_COIN_CENTER"] = found_coins[0]
                    self.active_alerts.append(f"COINS:{self.cam_coins}")

            # Phantom Mangle on CAM: vivid green-yellow upper-left (x=200..680, y=20..340 -> half 100..340, 10..170)
            pmc = b2[10:170, 100:340]
            pb_c, pg_c, pr_c = pmc[:, :, 0].astype(np.int16), pmc[:, :, 1].astype(np.int16), pmc[:, :, 2].astype(np.int16)
            if float(((pg_c > 55) & ((pg_c - pb_c) > 25) & ((pg_c - pr_c) > 5)).mean()) > 0.032:
                self.pm_cam_vis = True
                self.active_alerts.append("PM-CAM")

            # Phantom BB on CAM: olive face lower-right (x=540..1080, y=220..660 -> half 270..540, 110..330)
            pbb_c = b2[110:330, 270:540]
            qb_c, qg_c, qr_c = pbb_c[:, :, 0].astype(np.int16), pbb_c[:, :, 1].astype(np.int16), pbb_c[:, :, 2].astype(np.int16)
            pbb_olive = (qg_c > 55) & (qr_c > 45) & ((qg_c - qb_c) > 30) & ((qr_c - qb_c) > 20) & ~((qg_c > 150) & (qr_c > 115) & (qb_c < 25))
            if float(pbb_olive.mean()) > 0.085:
                self.pbb_cam_vis = True
                self.active_alerts.append("PBB-CAM")

            # Rockstar Bonnie's Guitar on any CAM (template match in cam feed 40..800, y=150..620)
            if self._guitar_tpl is not None:
                _, gt_v, _, gt_loc = cv2.minMaxLoc(cv2.matchTemplate(gray[150:620, 40:800], self._guitar_tpl, cv2.TM_CCOEFF_NORMED))
                if gt_v > 0.80:
                    gh, gw = self._guitar_tpl.shape
                    self.guitar_vis = True
                    self.rb_active_latch = True
                    self.dynamic_targets["GUITAR_CENTER"] = (40 + int(gt_loc[0]) + gw // 2, 150 + int(gt_loc[1]) + gh // 2)
                    self.active_alerts.append("GUITAR!")

            # CAM 01 (Left Hall): Rockstar Chica left & Freddy Fazbear approach
            if self.cam_id == 0:
                rcc = b2[70:310, 360:590]
                rb_c, rg_c, rr_c = rcc[:, :, 0].astype(np.int16), rcc[:, :, 1].astype(np.int16), rcc[:, :, 2].astype(np.int16)
                if float(((rr_c > 105) & (rg_c > 75) & ((rr_c - rb_c) > 55) & ((rr_c - rg_c) > 12)).mean()) > 0.015:
                    self.rc_cam_vis = True
                    self.rc_side_seen = 0
                    self.active_alerts.append("RC-L")
                if not self.rc_cam_vis:
                    f1c = b2[17:170, 270:430]
                    fb1, fg1, fr1 = f1c[:, :, 0].astype(np.int16), f1c[:, :, 1].astype(np.int16), f1c[:, :, 2].astype(np.int16)
                    f1_v = float(((fr1 > 40) & (fr1 > fg1 + 8) & (fg1 > fb1 + 6) & (fr1 < 120)).mean())
                    if f1_v > 0.015:
                        self.freddy_c1_prog = min(1.0, 0.25 + f1_v / 0.10)
                        self.active_alerts.append(f"FRDY:{int(self.freddy_c1_prog * 100)}%")

            # CAM 02 (Right Hall): Rockstar Chica right
            elif self.cam_id == 1:
                rcc = b2[70:310, 360:590]
                rb_c, rg_c, rr_c = rcc[:, :, 0].astype(np.int16), rcc[:, :, 1].astype(np.int16), rcc[:, :, 2].astype(np.int16)
                if float(((rr_c > 105) & (rg_c > 75) & ((rr_c - rb_c) > 55) & ((rr_c - rg_c) > 12)).mean()) > 0.015:
                    self.rc_cam_vis = True
                    self.rc_side_seen = 1
                    self.active_alerts.append("RC-R")

            # CAM 04 (Kitchen): read live Marionette Music Box % from the white bar inside WIND MUSIC BOX
            elif self.cam_id == 3:
                mb_row = bgr_1280x720[316:328, 1110:1242].mean(axis=(0, 2))
                self.music_box_pct = float((mb_row > 190.0).mean() * 100.0)

            # CAM 06 (Funtime Cove): Plushtrap sitting on his bright right-side wooden chair
            elif self.cam_id == 5:
                if float(b2[180:290, 520:635].mean()) > 32.0:
                    self.pt_cam6_vis = True
                    self.pt_watch_frames += 1
                    self.active_alerts.append("PLUSHTRAP")

            # CAM 07 (Prize Corner): track horizontal pan via Circus Baby shelf anchor -> live BUY_DC / BUY_PLUSH
            elif self.cam_id == 6 and self._cam7_tpl is not None:
                res = cv2.matchTemplate(gray[85:300, 250:950], self._cam7_tpl, cv2.TM_CCOEFF_NORMED)
                _, mv, _, ml = cv2.minMaxLoc(res)
                if mv > 0.20:
                    ox = 250 + int(ml[0])
                    bx = max(120, min(900, ox + 134))
                    self.dynamic_targets["BUY_DC"] = (bx, 497)
                    self.dynamic_targets["BUY_PLUSH"] = (bx, 497)
                    for key, (dx, dy) in SHOP_OFFSETS.items():  # plushie buttons move with the shelf
                        self.dynamic_targets[key] = (bx + dx, 497 + dy)

            # CAM 08 (Toy Freddy): track monitor pan via mini-map template -> live TF_DOOR_0/1/2
            elif self.cam_id == 7 and self._tf_tpl is not None:
                res = cv2.matchTemplate(gray[185:305, 350:900], self._tf_tpl, cv2.TM_CCOEFF_NORMED)
                _, mv, _, ml = cv2.minMaxLoc(res)
                if mv > 0.35:
                    ox, oy = 350 + int(ml[0]), 185 + int(ml[1])
                    self.dynamic_targets["TF_DOOR_0"] = (ox + 20, oy + 74)
                    self.dynamic_targets["TF_DOOR_1"] = (ox + 51, oy + 36)
                    self.dynamic_targets["TF_DOOR_2"] = (ox + 93, oy + 77)
        elif self.mon_up and self.sys_view == SYS_DUCTS:
            # Read which duct button is brighter (closed duct has brighter border)
            bl = float(gray[544:582, 112:328].mean())
            br = float(gray[544:582, 570:785].mean())
            if abs(bl - br) > 8.0:
                self.duct_closed_side = 0 if bl > br else 1
        elif not self.mon_up:
            # El Chip bright warm orange/yellow fullscreen ad (check first so ad doesn't trigger behind-office cues!)
            ec_roi = b2[50:310, 75:565]
            ec_mean = float(ec_roi.mean())
            ec_rb = float(ec_roi[:, :, 2].mean() - ec_roi[:, :, 0].mean())
            if ec_mean > 110.0 and ec_rb > 45.0:
                self.elchip_vis = True
                self.active_alerts.append("ELCHIP")

            # Track live horizontal office pan offset (office_scroll_x in 0..395) in <0.2ms
            if not self.elchip_vis and self._ennard_tpl is not None:
                res = cv2.matchTemplate(gray[95:220, :], self._ennard_tpl, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, max_loc = cv2.minMaxLoc(res)
                if max_val > 0.45:
                    self.office_scroll_x = max(0, min(OFFICE_MAX_SCROLL, int(ENNARD_ANCHOR_WORLD_X - max_loc[0])))

            if not self.elchip_vis:
                # OMC red-on-black fixed overlay (255..565, 165..340 -> half 128..282, 82..170)
                om_c = b2[82:170, 128:282]
                if float((om_c.mean(axis=2) < 12).mean()) > 0.70:
                    ob, og, orr = om_c[:, :, 0].astype(np.int16), om_c[:, :, 1].astype(np.int16), om_c[:, :, 2].astype(np.int16)
                    if float(((orr > 130) & (og < 45) & (ob < 45)).mean()) * 100.0 > 0.35:
                        self.omc_vis = True
                        self.active_alerts.append("OMC")

                # Scrap Baby shock box (world 580..690, y=515..620) + head-raised check (world 680..790, y=270..330)
                if self._shock_tpl is not None:
                    sx0, sx1 = max(0, 580 - self.office_scroll_x), min(1280, 690 - self.office_scroll_x)
                    if sx1 - sx0 >= self._shock_tpl.shape[1] + 2:
                        _, sb_v, _, sb_loc = cv2.minMaxLoc(cv2.matchTemplate(gray[515:620, sx0:sx1], self._shock_tpl, cv2.TM_CCOEFF_NORMED))
                        if sb_v > 0.72:
                            sh, sw = self._shock_tpl.shape
                            self.dynamic_targets["SHOCK_BTN"] = (sx0 + int(sb_loc[0]) + sw // 2, 515 + int(sb_loc[1]) + sh // 2)
                            self.sb_stage = 1
                            eye_c = self._crop_world(bgr_1280x720, 680, 790, 270, 330)
                            if eye_c is not None and float((cv2.cvtColor(eye_c, cv2.COLOR_BGR2GRAY) > 50).mean()) > 0.09:
                                self.sb_stage = 2
                                self.active_alerts.append("SB-UP!")
                            else:
                                self.active_alerts.append("SB")

                # Rockstar Freddy "Pay 5 Coins" button (narrow y=240..330 band -> 0.2ms!)
                if self._pay5_tpl is not None:
                    _, p5_v, _, p5_loc = cv2.minMaxLoc(cv2.matchTemplate(gray[240:330, :], self._pay5_tpl, cv2.TM_CCOEFF_NORMED))
                    if p5_v > 0.70:
                        ph, pw = self._pay5_tpl.shape
                        self.rf_vis = True
                        self.dynamic_targets["PAY_RF"] = (int(p5_loc[0]) + pw // 2, 240 + int(p5_loc[1]) + ph // 2)
                        self.active_alerts.append("PAY5!")

                # Toy Bonnie (cyan-blue right side half x=410..635, y=60..340)
                tbc = b2[60:340, 410:635]
                tbb, tbg, tbr = tbc[:, :, 0].astype(np.int16), tbc[:, :, 1].astype(np.int16), tbc[:, :, 2].astype(np.int16)
                if float(((tbb > tbg - 5) & (tbb > tbr + 12) & (tbb > 35)).mean()) > 0.16:
                    self.tb_vis = True
                    self.active_alerts.append("TB!")

                # Toy Chica (warm yellow left side half x=40..325, y=60..340)
                tcc = b2[60:340, 40:325]
                tcb, tcg, tcr = tcc[:, :, 0].astype(np.int16), tcc[:, :, 1].astype(np.int16), tcc[:, :, 2].astype(np.int16)
                if float(((tcr > 45) & (tcg > 35) & (tcr > tcb + 22) & (tcg > tcb + 15)).mean()) > 0.20:
                    self.tc_vis = True
                    self.active_alerts.append("TC!")

                # Withered Bonnie (distinct violet-indigo center eyehole strip half x=230..410, y=110..220; b-r > 5.5 avoids dark mask!)
                wbc = b2[110:220, 230:410]
                if float(wbc.mean()) < 22.0 and float(wbc[:, :, 0].mean() - wbc[:, :, 2].mean()) > 5.5:
                    self.wb_vis = True
                    self.active_alerts.append("WB!")

                # Freddles (3 exact world-space templates on desk & left shelf)
                fr_hits = 0
                for (wx0, wx1, y0, y1), ftpl in zip(self._freddle_spots, self._freddle_tpls):
                    if ftpl is None:
                        continue
                    fx0, fx1 = max(0, wx0 - self.office_scroll_x), min(1280, wx1 - self.office_scroll_x)
                    if fx1 - fx0 >= ftpl.shape[1] + 2:
                        _, fv, _, _ = cv2.minMaxLoc(cv2.matchTemplate(gray[y0:y1, fx0:fx1], ftpl, cv2.TM_CCOEFF_NORMED))
                        if fv > 0.52:
                            fr_hits += 1
                self.freddles_count = fr_hits
                if fr_hits > 0:
                    self.active_alerts.append(f"FRDL:{fr_hits}")

                # Nightmarionne (huge pale-white low-saturation puppet face + live avoid bbox, on half-res!)
                nm_roi = b2[60:290, 60:580]
                nmb, nmg, nmr = nm_roi[:, :, 0].astype(np.int16), nm_roi[:, :, 1].astype(np.int16), nm_roi[:, :, 2].astype(np.int16)
                nm_mask = ((nmb > 135) & (nmg > 135) & (nmr > 135) & (np.abs(nmr - nmb) < 35)).astype(np.uint8) * 255
                cnts, _ = cv2.findContours(nm_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if cnts:
                    best_c = max(cnts, key=cv2.contourArea)
                    nm_area = float(cv2.contourArea(best_c)) * 4.0  # scale back to 1280x720 px²
                    if nm_area > 6000.0:
                        nx, ny, nw, nh = cv2.boundingRect(best_c)
                        self.nm_vis_level = min(1.0, nm_area / 26000.0)
                        self.nightmarionne_bbox = (120 + nx * 2, 120 + ny * 2, 120 + (nx + nw) * 2, 120 + (ny + nh) * 2)
                        self.active_alerts.append("NMAR!")

                # Phantom Mangle in office (bottom-left green ears half x=60..225, y=255..350)
                pmo = b2[255:350, 60:225]
                pmb, pmg, pmr = pmo[:, :, 0].astype(np.int16), pmo[:, :, 1].astype(np.int16), pmo[:, :, 2].astype(np.int16)
                if float(((pmg > 55) & ((pmg - pmb) > 25) & ((pmg - pmr) > 8)).mean()) > 0.045:
                    self.pm_office_vis = True
                    self.active_alerts.append("PM-OFF")

                # Golden Freddy (bright gold bear on left desk, world 430..640, y=330..570; skip when Toy Chica covers left!)
                if not self.tc_vis:
                    gf_c = self._crop_world(bgr_1280x720, 430, 640, 330, 570)
                    if gf_c is not None:
                        gf_s = gf_c[::2, ::2]
                        gb, gg, gr = gf_s[:, :, 0].astype(np.int16), gf_s[:, :, 1].astype(np.int16), gf_s[:, :, 2].astype(np.int16)
                        if float(((gr > 120) & (gg > 85) & ((gr - gb) > 75)).mean()) > 0.03:
                            self.gf_vis = True
                            self.active_alerts.append("GF!")

                # Nightmare BB standing behind right side of desk fan (world 980..1150, y=340..560)
                nb_c = self._crop_world(bgr_1280x720, 980, 1150, 340, 560)
                if nb_c is not None:
                    nb_s = nb_c[::2, ::2]
                    nb, ng, nr = nb_s[:, :, 0].astype(np.int16), nb_s[:, :, 1].astype(np.int16), nb_s[:, :, 2].astype(np.int16)
                    if float((((nr > 140) & (ng < 85) & (nb < 85)) | ((nb > 120) & (nr < 65) & (ng < 85))).mean()) > 0.012:
                        self.nbb_vis = True
                        self.active_alerts.append("NBB!")

                # Helpy sitting on top of left monitor (world 645..725, y=245..340)
                hp_c = self._crop_world(bgr_1280x720, 645, 725, 245, 340)
                if hp_c is not None:
                    hp_s = hp_c[::2, ::2]
                    hb, hg, hr = hp_s[:, :, 0].astype(np.int16), hp_s[:, :, 1].astype(np.int16), hp_s[:, :, 2].astype(np.int16)
                    if float(((hr > 140) & (hb > 125) & ((hr - hg) > 25)).mean()) > 0.015:
                        self.helpy_vis = True
                        self.active_alerts.append("HELPY")

                # Springtrap face peeking from top front vent (world 645..775, y=105..190)
                if self._st_tpl is not None:
                    sx0, sx1 = max(0, 645 - self.office_scroll_x), min(1280, 775 - self.office_scroll_x)
                    if sx1 - sx0 >= self._st_tpl.shape[1] + 2:
                        _, st_v, _, _ = cv2.minMaxLoc(cv2.matchTemplate(gray[105:190, sx0:sx1], self._st_tpl, cv2.TM_CCOEFF_NORMED))
                        if st_v > 0.55:
                            self.st_vent_vis = True
                            self.active_alerts.append("ST-VENT")

                # BB & JJ peeking in bottom-right side vent (world 1580..1675, y=580..695)
                sv_c = self._crop_world(bgr_1280x720, 1580, 1675, 580, 695)
                if sv_c is not None and float((sv_c.mean(axis=2) > 55).mean()) > 0.20:
                    vb, vg, vr = sv_c[:, :, 0].astype(np.int16), sv_c[:, :, 1].astype(np.int16), sv_c[:, :, 2].astype(np.int16)
                    jj_score = float(((vb > 115) & (vr > 90) & (vg < 110)).mean())
                    if jj_score > 0.013:
                        self.jj_vent_vis = True
                        self.active_alerts.append("JJ-VENT")
                    else:
                        self.bb_vent_vis = True
                        self.active_alerts.append("BB-VENT")

                # Bonnie vs Foxy desk figurine (world 495..565, y=460..585; skip when GF covers desk)
                if not self.gf_vis:
                    fg_c = self._crop_world(bgr_1280x720, 495, 565, 460, 585)
                    if fg_c is not None:
                        fb, fg, fr = fg_c[:, :, 0].astype(np.int16), fg_c[:, :, 1].astype(np.int16), fg_c[:, :, 2].astype(np.int16)
                        bon_v = float(((fb > 65) & (fr > 55) & (fg < 70) & ((fb - fg) > 20)).mean())
                        fox_v = float(((fr > 75) & ((fr - fg) > 40) & ((fr - fb) > 40)).mean())
                        if fox_v > 0.025 and fox_v > bon_v:
                            self.fig_foxy = True
                        elif bon_v > 0.018 and bon_v > fox_v:
                            self.fig_foxy = False

                # Live yellow Wet Floor Sign centroid tracker (half-res!)
                wf_roi = b2[255:348, 35:605]
                b_w, g_w, r_w = wf_roi[:, :, 0], wf_roi[:, :, 1], wf_roi[:, :, 2]
                ymask = (r_w > 145) & (g_w > 135) & (b_w < 80)
                ys, xs = np.where(ymask)
                if len(xs) >= 30:
                    self.dynamic_targets["WET_FLOOR_LIVE"] = (70 + int(xs.mean()) * 2, 510 + int(ys.mean()) * 2)

                # Live hot-pink Bonnet centroid tracker in lower-center office (half-res, >=30px excludes Helpy!)
                bn_roi = b2[130:290, 70:570]
                b_n, g_n, r_n = bn_roi[:, :, 0].astype(np.int16), bn_roi[:, :, 1].astype(np.int16), bn_roi[:, :, 2].astype(np.int16)
                pmask = (r_n > 175) & (b_n > 110) & (g_n < 105) & ((r_n - g_n) > 80)
                ys_b, xs_b = np.where(pmask)
                if len(xs_b) >= 30:
                    self.bonnet_vis = True
                    self.dynamic_targets["BONNET_CENTER"] = (140 + int(xs_b.mean()) * 2, 260 + int(ys_b.mean()) * 2)
                    self.active_alerts.append("BONNET!")

                # Lolbit "PLEASE STAND BY" overlay (half-res center x=160..480, y=50..310)
                lb_roi = b2[50:310, 160:480]
                lb_b, lb_g, lb_r = lb_roi[:, :, 0].astype(np.int16), lb_roi[:, :, 1].astype(np.int16), lb_roi[:, :, 2].astype(np.int16)
                lb_ora = float(((lb_r > 175) & (lb_g > 65) & (lb_b < 55) & ((lb_r - lb_b) > 120)).mean())
                lb_wht = float(((lb_r > 210) & (lb_g > 210) & (lb_b > 210)).mean())
                if lb_ora > 0.015 and lb_wht > 0.04:
                    self.lolbit_vis = True
                    self.active_alerts.append("LOLBIT!")

                # Nightmare Chica jaws: solid pitch-black top teeth border (y=0..38) while mid office lit (skip while Freddy mask covers top edge!)
                if not self.mask:
                    top_blk = float((gray[0:38:2, 150:1120:2] < 8).mean())
                    mid_lit = float(gray[240:480:2, 200:1080:2].mean())
                    if top_blk > 0.65 and mid_lit > 25.0:
                        self.nchica_vis = min(1.0, max(0.75, self.nchica_vis + 0.08))
                        self.active_alerts.append("NCHICA!")
                    else:
                        self.nchica_vis = max(0.0, self.nchica_vis - 0.15)
                else:
                    self.nchica_vis = max(0.0, self.nchica_vis - 0.15)

        # 3. Read real Usage (1..6) and Noise (0..6) directly from the bottom-left white HUD bars
        usage_row = bgr_1280x720[642:651, 26:158].mean(axis=(0, 2))
        noise_row = bgr_1280x720[676:688, 26:158].mean(axis=(0, 2))
        usage_vis = int(round((usage_row > 180.0).mean() * 6.0))
        noise_vis = int(round((noise_row > 180.0).mean() * 6.0))

        # 4. Detect red Ventilation warning triangle (lower-right area)
        vb, vg, vr = self._patch_mean_bgr(bgr_1280x720, 1147, 560, r=28)
        self.vent_warn = (vr > 130.0 and vr > vg * 1.7 and vr > vb * 1.7)
        if self.vent_warn and self.vent > 150.0:
            self.vent = 140.0

        # 5. Office brightness, blackout flicker (suppressed across monitor/mask transitions!), & RXQ check
        if self.mon_up != self._prev_mon_up or self.mask != self._prev_mask:
            self._flicker_suppress_frames = 30  # 0.50s grace so monitor/mask fade never false-triggers Toy Bonnie!
        self._prev_mon_up = self.mon_up
        self._prev_mask = self.mask
        if self._flicker_suppress_frames > 0:
            self._flicker_suppress_frames -= 1

        luma = float(b2[90:270, 130:510].mean())
        self.blackout_flicker = (
            (not self.mon_up)
            and (not self.mask)
            and (not self.elchip_vis)
            and (self._flicker_suppress_frames == 0)
            and (abs(luma - self.last_luma) > 22.0)
            and (luma < 55.0)
        )
        if (
            (not self.mon_up)
            and (not self.mask)
            and (not self.elchip_vis)
            and (self._flicker_suppress_frames == 0)
            and (luma < 7.0)
            and (not self.wb_vis)
            and (not self.tb_vis)
            and (not self.tc_vis)
        ):
            self.rxq_vis = True
            self.active_alerts.append("RXQ")
        self.last_luma = luma

        # ---- Assemble exact 147-dim observation vector ----
        obs = np.zeros((1, self.OBS_DIM), dtype=np.float32)
        f = float((int(self.frame) // CLOCK_TICK_FRAMES) * CLOCK_TICK_FRAMES)  # HUD clock resolution, as in the sims
        usage = max(1, min(6, usage_vis)) if usage_vis > 0 else 1
        noise = max(0, min(6, noise_vis))

        k = 0
        # 1. HUD (19: 0..18)
        obs[0, k] = f / float(NIGHT_FRAMES); k += 1
        obs[0, k] = math.fmod(f, float(HOUR_FRAMES)) / float(HOUR_FRAMES); k += 1
        obs[0, k] = math.fmod(f, 30.0) / 30.0; k += 1
        obs[0, k] = math.fmod(f, 300.0) / 300.0; k += 1
        obs[0, k] = math.fmod(f, 600.0) / 600.0; k += 1
        obs[0, k] = math.fmod(f, 780.0) / 780.0; k += 1
        obs[0, k] = math.fmod(f, 840.0) / 840.0; k += 1
        obs[0, k] = math.fmod(f, 900.0) / 900.0; k += 1
        obs[0, k] = math.fmod(f, 1740.0) / 1740.0; k += 1
        obs[0, k] = math.floor(self.power) / 100.0; k += 1
        obs[0, k] = 1.0 if self.power <= 0.0 else 0.0; k += 1
        obs[0, k] = (self.temp - 60.0) / 60.0; k += 1
        obs[0, k] = noise / 6.0; k += 1
        obs[0, k] = usage / 6.0; k += 1
        obs[0, k] = min(float(self.faz_coins), 50.0) / 50.0; k += 1
        obs[0, k] = 1.0 if self.has_dc else 0.0; k += 1
        obs[0, k] = 1.0 if self.dc_used else 0.0; k += 1
        obs[0, k] = max(0.0, min(1.0, (200.0 - self.vent) / 200.0)); k += 1
        obs[0, k] = 1.0 if (self.vent < 200.0 or self.vent_warn) else 0.0; k += 1  # #370 warning below 200

        # 2. Controls (40: 19..58)
        obs[0, k] = float(self.left_door); k += 1
        obs[0, k] = float(self.right_door); k += 1
        obs[0, k] = float(self.front_vent); k += 1
        obs[0, k] = float(self.side_vent); k += 1
        obs[0, k] = float(self.fan); k += 1
        obs[0, k] = float(self.mask); k += 1
        obs[0, k] = float(self.mask); k += 1
        obs[0, k] = float(self.flashlight); k += 1
        obs[0, k] = float(self.wet_floor_side); k += 1
        obs[0, k] = float(self.duct_lure_side); k += 1
        obs[0, k] = float(self.duct_lure_placed); k += 1
        obs[0, k] = float(self.duct_closed_side); k += 1
        k += 4  # bb_dis, jj_dis, omc_lock, bonnie_scr
        obs[0, k + self.tool] = 1.0; k += 6
        obs[0, k + (MON_UP if self.mon_up else MON_DOWN)] = 1.0; k += 4
        obs[0, k + self.sys_view] = 1.0; k += 3
        obs[0, k + self.cam_id] = 1.0; k += 8
        obs[0, k + self.vent_snare] = 1.0; k += 3

        # 3. Threats (52: 59..110) — 100% exact index match with ucnrl/sim/env.py lines 2517..2572!
        if self.fig_foxy and not self.mon_up:
            obs[0, 59] = 1.0  # Foxy desk figurine
        if self.tb_vis or self.blackout_flicker:
            obs[0, 61] = 1.0  # Toy Bonnie (or blackout flicker -> triggers Mask reflex)
        if self.tc_vis:
            obs[0, 63] = 1.0  # Toy Chica
        if self.wb_vis:
            obs[0, 65] = 1.0  # Withered Bonnie
        if self.gf_vis:
            obs[0, 66] = 1.0  # Golden Freddy in office
        if self.bb_vent_vis:
            obs[0, 67] = 1.0  # BB peeking in side vent
        if self.jj_vent_vis:
            obs[0, 68] = 1.0  # JJ peeking in side vent
        if self.st_vent_vis:
            obs[0, 74] = 1.0  # Springtrap peeking in front vent
        if self.pm_cam_vis:
            obs[0, 80] = 1.0  # Phantom Mangle on CAM
        if self.pm_office_vis:
            obs[0, 81] = 1.0  # Phantom Mangle in office
        if self.pbb_cam_vis:
            obs[0, 82] = 1.0  # Phantom BB on CAM
        if self.freddles_count > 0:
            obs[0, 84] = min(1.0, (self.freddles_count + (1 if self.freddles_count >= 3 else 0)) / 5.0)
        if self.nm_vis_level > 0.0:
            obs[0, 86] = self.nm_vis_level  # Nightmarionne visibility
        if self.nbb_vis:
            obs[0, 87] = 1.0  # Nightmare BB standing
        if self.omc_vis:
            obs[0, 88] = 1.0  # OMC fishing prompt
        if self.helpy_vis:
            obs[0, 89] = 1.0  # Helpy on desk
        if self.rf_vis:
            obs[0, 90] = 1.0  # Rockstar Freddy ("Pay 5 Coins")
        if self.rb_active_latch and not self.mon_up:
            obs[0, 91] = 1.0  # Rockstar Bonnie active
        if self.rc_side_seen == 0 and not self.mon_up:
            obs[0, 92] = 1.0  # Rockstar Chica seen on CAM 01 (left)
        elif self.rc_side_seen == 1 and not self.mon_up:
            obs[0, 93] = 1.0  # Rockstar Chica seen on CAM 02 (right)
        if self.elchip_vis:
            obs[0, 96] = 1.0  # El Chip ad
        if self.sb_stage >= 1:
            obs[0, 99] = 1.0  # Scrap Baby present
        if self.sb_stage == 2:
            obs[0, 100] = 1.0  # Scrap Baby head UP -> shock!
        if self.mute_vis:
            obs[0, 101] = 1.0  # Phone Guy MUTE CALL button visible
        if self.rxq_vis:
            obs[0, 106] = 1.0  # Shadow Bonnie office blackout
        if self.nchica_vis > 0.2:
            obs[0, 107] = self.nchica_vis  # Nightmare Chica jaws
        if self.bonnet_vis:
            obs[0, 108] = 1.0  # Bonnet crossing office
        if self.lolbit_vis:
            obs[0, 110] = 1.0  # Lolbit overlay

        # 3b. Merge real-time WASAPI stereo audio cues (Ballora L/R, NFB/NM, Afton, Ennard, Molten, Music Man)
        if audio is not None and audio.available:
            if audio.nfb_left:
                obs[0, 69] = 1.0
                self.active_alerts.append("NFB-L")
            if audio.nm_right:
                obs[0, 70] = 1.0
                self.active_alerts.append("NM-R")
            if audio.bal_left > 0.0:
                obs[0, 71] = audio.bal_left
                self.active_alerts.append("BAL-L")
            if audio.bal_right > 0.0:
                obs[0, 72] = audio.bal_right
                self.active_alerts.append("BAL-R")
            if audio.afton_bang:
                obs[0, 73] = 1.0
                self.active_alerts.append("AFTON")
            if audio.ennard_squeak:
                obs[0, 75] = 1.0
                self.active_alerts.append("ENNARD")
            if audio.molten_laugh:
                obs[0, 76] = 1.0
                self.active_alerts.append("MOLTEN")
            if audio.mm_tier > 0.0:
                obs[0, 95] = audio.mm_tier
                self.active_alerts.append(f"MM:{int(audio.mm_tier*100)}%")

        # 4. Camera-gated obs (111..146) — 100% exact index match with ucnrl/sim/env.py lines 2606..2629!
        if self.mon_up and self.sys_view == SYS_CAMS:
            if self.cam_id == 0:
                obs[0, 111] = self.freddy_c1_prog
                if self.rc_cam_vis:
                    obs[0, 112] = 1.0
            elif self.cam_id == 1:
                if self.rc_cam_vis:
                    obs[0, 113] = 1.0
            elif self.cam_id == 3:
                obs[0, 116] = max(0.0, min(1.0, self.music_box_pct / 100.0))
            elif self.cam_id == 5:
                if self.pt_cam6_vis:
                    obs[0, 119] = 1.0
                if self.pt_watch_frames > 100:
                    obs[0, 120] = 1.0  # scared off (sim slot 120 = his retreat pose)
            elif self.cam_id == 6:
                obs[0, 125] = 1.0
            obs[0, 121] = min(float(self.cam_coins), 11.0) / 11.0
            if self.guitar_vis:
                obs[0, 122] = 1.0

        obs[0, 147] = max(0.0, min(1.0, self.office_scroll_x / float(OFFICE_MAX_SCROLL)))  # office pan

        # ---- Assemble valid 64-dim action mask ----
        mask = np.ones((1, TOTAL_ACTION_LOGITS), dtype=bool)
        mon_down = not self.mon_up
        on_cams = self.mon_up and (self.sys_view == SYS_CAMS)
        mask[0, 17] = mon_down  # mask
        mask[0, 20 + OFF_LOOK_LEFT] = mon_down
        mask[0, 20 + OFF_LOOK_RIGHT] = mon_down
        mask[0, 20 + OFF_CLICK_HELPY] = mon_down and self.helpy_vis
        mask[0, 20 + OFF_TOGGLE_WET_FLOOR] = mon_down
        mask[0, 20 + OFF_SHOCK_SCRAP_BABY] = mon_down and (self.sb_stage >= 1)
        mask[0, 20 + OFF_OMC_CATCH] = self.omc_vis
        mask[0, 20 + OFF_DISMISS_EL_CHIP] = self.elchip_vis
        mask[0, 20 + OFF_TYPE_LOL] = self.lolbit_vis
        mask[0, 20 + OFF_CLICK_BONNET] = mon_down and self.bonnet_vis
        mask[0, 20 + OFF_PAY_ROCKSTAR_FREDDY] = mon_down and self.rf_vis and (self.faz_coins >= 5)
        mask[0, 20 + OFF_MUTE_PHONE] = self.mute_vis
        mask[0, 20 + OFF_CLICK_PARROT] = False

        mask[0, 33 + MACT_TOGGLE_MON] = True
        mask[0, 33 + MACT_ZERO_FLIP] = False  # retired in the sims (no game input)
        for i in range(MACT_RESET_VENT, NUM_MONITOR_ACTIONS):
            mask[0, 33 + i] = self.mon_up
        for i in range(MACT_CAM_1, MACT_CAM_8 + 1):  # buttons need their system on screen
            mask[0, 33 + i] = on_cams
        for i in range(MACT_VENT_SNARE_0, MACT_VENT_SNARE_2 + 1):
            mask[0, 33 + i] = self.mon_up and self.sys_view == SYS_VENTS
        for i in range(MACT_DUCT_LURE_L, MACT_DUCT_CLOSE_R + 1):
            mask[0, 33 + i] = self.mon_up and self.sys_view == SYS_DUCTS
        for a in (MACT_SYS_CAMS, MACT_SYS_VENTS, MACT_SYS_DUCTS):  # the three tabs are always shown
            mask[0, 33 + a] = self.mon_up
        mask[0, 33 + MACT_WIND_MUSIC_BOX] = on_cams and (self.cam_id == 3)
        mask[0, 33 + MACT_CHANGE_MUSIC] = on_cams and (self.cam_id == 3)
        for i in range(MACT_TF_DOOR_0, MACT_TF_DOOR_2 + 1):
            mask[0, 33 + i] = on_cams and (self.cam_id == 7)
        mask[0, 33 + MACT_COLLECT_COINS] = on_cams and (self.cam_coins > 0)
        mask[0, 33 + MACT_BUY_DEATH_COIN] = on_cams and (self.cam_id == 6) and (not self.has_dc) and (not self.dc_used) and (self.faz_coins >= 10)
        mask[0, 33 + MACT_USE_DEATH_COIN] = self.has_dc and ((on_cams and (self.cam_id in (2, 3, 4, 5, 7))) or (mon_down and self.rb_active_latch))
        mask[0, 33 + MACT_CLICK_GUITAR] = on_cams and self.guitar_vis
        for a in BUY_PLUSH_ACTIONS:  # no bought-flag / price reading on the vision path yet (play_mod reads memory)
            mask[0, 33 + a] = False
        if self.power <= 0.0:  # power out: the monitor key and powered buttons do nothing (Death Coin use excepted)
            mask[0, 33 + MACT_TOGGLE_MON] = False
            for i in range(MACT_RESET_VENT, NUM_MONITOR_ACTIONS):
                if i != MACT_USE_DEATH_COIN:
                    mask[0, 33 + i] = False
            mask[0, 20 + OFF_OMC_CATCH] = False
        if self.elchip_vis:  # by-sight clicks are hidden under the ad
            for i in (MACT_COLLECT_COINS, MACT_CLICK_GUITAR, MACT_BUY_DEATH_COIN):
                mask[0, 33 + i] = False

        return torch.from_numpy(obs).to(self.device), torch.from_numpy(mask).to(self.device)
