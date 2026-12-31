"""Vectorized fair-play scripted reference bot for UCN 50/20 and high-AI validation.

Uses ONLY observable simulator outputs (plus lightweight per-env phase memory,
matching what a human player tracks from the HUD clock) to execute the standard
50/20 -> 50/70 strategy:
  1. Open-night setup: place Left Duct Audio Lure, keep Right Duct closed,
     go to CAM 07 to buy Death Coin (10 Faz-Coins from bonks/coins),
     Death Coin Funtime Foxy on CAM 06, watch Plushtrap when XOR spawns,
     then park on CAM 02 (Plushie cam-stall) for the rest of the night.
  2. GMB / Power-Gen+Fan cycle around Chica's 15s intervals & Puppet box drain
     (auto-adapts GMB duty cycle for high AI >= 50!).
  3. Immediate reactions to all audio/visual threats (Golden Freddy 0-frame flip,
     Toy Bonnie/Toy Chica/Withered Bonnie mask, Ballora/NFB/NM/Afton/BB/JJ doors,
     Nightmare Chica Power A/C, Rockstar Freddy/Nedd/Orville Heater pulses,
     Phantom Freddy/Freddles/Nightmare BB flashlight, Helpy/Bonnet/OMC/Phone/LOL).
"""

from __future__ import annotations

import torch

from ucnrl.sim.constants import (
    CAM_02_RIGHT_HALL,
    CAM_06_FUNTIME_COVE,
    CAM_07_PRIZE_CORNER,
    CAM_08_TOY_FREDDY,
    FPS,
    MACT_BUY_DEATH_COIN,
    MACT_CAM_1,
    MACT_CAM_2,
    MACT_CAM_6,
    MACT_CAM_7,
    MACT_CAM_8,
    MACT_CLICK_GUITAR,
    MACT_COLLECT_COINS,
    MACT_DUCT_CLOSE_R,
    MACT_DUCT_LURE_L,
    MACT_NOOP,
    MACT_RESET_VENT,
    MACT_TF_DOOR_0,
    MACT_TOGGLE_MON,
    MACT_USE_DEATH_COIN,
    MACT_VENT_SNARE_2,
    MACT_SYS_CAMS,
    MACT_SYS_DUCTS,
    MACT_SYS_VENTS,
    MON_DOWN,
    MON_UP,
    NUM_ACTION_HEADS,
    OFF_CLICK_BONNET,
    OFF_CLICK_HELPY,
    OFF_DISMISS_EL_CHIP,
    OFF_LOOK_LEFT,
    OFF_LOOK_RIGHT,
    OFF_MUTE_PHONE,
    OFF_NOOP,
    OFF_OMC_CATCH,
    OFF_SHOCK_SCRAP_BABY,
    OFF_TOGGLE_WET_FLOOR,
    OFF_TYPE_LOL,
    SYS_CAMS,
    TOOL_GMB,
    TOOL_HEATER,
    TOOL_NONE,
    TOOL_POWER_AC,
    TOOL_POWER_GEN,
)
from ucnrl.sim.env import VectorizedUCNEnv


class ScriptedUCNBot:
    """Fair-play vectorized scripted bot for validating simulator solvability & warm-starting."""

    def __init__(self, env: VectorizedUCNEnv, high_ai: int = 20) -> None:
        self.env = env
        self.N = env.N
        self.device = env.device
        self.high_ai = high_ai
        self.reset()

    def reset(self, mask: torch.Tensor | None = None) -> None:
        if mask is None:
            self.setup_done = torch.zeros(self.N, dtype=torch.bool, device=self.device)
            self.snare_set = torch.zeros(self.N, dtype=torch.bool, device=self.device)
            self.plushtrap_done = torch.zeros(self.N, dtype=torch.bool, device=self.device)
            self.xor_seen_frame = torch.full((self.N,), -1, dtype=torch.int32, device=self.device)
            self.heater_pulse_end = torch.zeros(self.N, dtype=torch.int32, device=self.device)
            self.last_zero_flip = torch.full((self.N,), -200, dtype=torch.int32, device=self.device)
            self.last_vent_reset = torch.zeros(self.N, dtype=torch.int32, device=self.device)
            self.dc_used_flag = torch.zeros(self.N, dtype=torch.bool, device=self.device)
            self.cam2_parked = torch.zeros(self.N, dtype=torch.bool, device=self.device)
            self.wet_toggled_rc = torch.zeros(self.N, dtype=torch.bool, device=self.device)
            self.pbb_prev = torch.zeros(self.N, dtype=torch.bool, device=self.device)
            self.pre_flip_heat_t = torch.zeros(self.N, dtype=torch.int32, device=self.device)
            self.heated_for_flip = torch.zeros(self.N, dtype=torch.bool, device=self.device)
        else:
            self.setup_done[mask] = False
            self.snare_set[mask] = False
            self.plushtrap_done[mask] = False
            self.xor_seen_frame[mask] = -1
            self.heater_pulse_end[mask] = 0
            self.last_zero_flip[mask] = -200
            self.last_vent_reset[mask] = 0
            self.dc_used_flag[mask] = False
            self.cam2_parked[mask] = False
            self.wet_toggled_rc[mask] = False
            self.pbb_prev[mask] = False
            self.pre_flip_heat_t[mask] = 0
            self.heated_for_flip[mask] = False

    @torch.no_grad()
    def act(self, obs: torch.Tensor) -> torch.Tensor:
        """Compute strictly observable `int64[N, 10]` actions from `obs`."""
        N, dev = self.N, self.device
        e = self.env
        # Reset internal memory on freshly reset envs: the HUD clock drops back to 0 (it reads 0 for the first 0.1 s,
        # so only the edge counts)
        if not hasattr(self, "_last_t"):
            self._last_t = torch.full((N,), -1.0, device=dev)
        just_reset = (obs[:, 0] == 0.0) & (self._last_t != 0.0)
        self._last_t = obs[:, 0].clone()
        if just_reset.any():
            self.reset(just_reset)

        # Parse strictly observable HUD / cue fields from `obs`
        # (Using exact same indices built by VectorizedUCNEnv.get_observations!)
        frame = (obs[:, 0] * 16200.0).round().to(torch.int32)
        sec = frame.float() / float(FPS)
        temp = obs[:, 11] * 60.0 + 60.0
        noise = (obs[:, 12] * 6.0).round().to(torch.int32)
        coins = (obs[:, 14] * 50.0).round().to(torch.int32)
        has_dc = obs[:, 15] > 0.5
        dc_used = obs[:, 16] > 0.5
        vent_dark = obs[:, 17]
        vent_warn = obs[:, 18] > 0.5

        # Controls slice starts at index 19
        wet_side = (obs[:, 27] > 0.5).to(torch.int32)
        lure_placed = obs[:, 29] > 0.5
        mon_down = obs[:, 41] > 0.5
        mon_up = obs[:, 43] > 0.5
        sys_cams = obs[:, 45] > 0.5
        cam_id = obs[:, 48:56].argmax(dim=1).to(torch.int32)

        # Threats slice starts at index 59
        t_idx = 59
        fig_foxy = obs[:, t_idx + 0] > 0.5
        tb_active = obs[:, t_idx + 2] > 0.5
        tc_active = obs[:, t_idx + 4] > 0.5
        wb_active = obs[:, t_idx + 6] > 0.5
        gf_active = obs[:, t_idx + 7] > 0.5
        bb_vent = obs[:, t_idx + 8] > 0.5
        jj_vent = obs[:, t_idx + 9] > 0.5
        nfb_left = obs[:, t_idx + 10] > 0.5
        nm_right = obs[:, t_idx + 11] > 0.5
        bal_left = obs[:, t_idx + 12] > 0.01
        bal_right = obs[:, t_idx + 13] > 0.01
        afton_cue = obs[:, t_idx + 14] > 0.5
        st_vent = obs[:, t_idx + 15] > 0.5
        enn_vent = obs[:, t_idx + 16] > 0.5
        molt_vent = obs[:, t_idx + 17] > 0.5
        pfreddy_vis = obs[:, t_idx + 20]
        pbb_js = obs[:, t_idx + 24] > 0.5
        freddles = obs[:, t_idx + 25]
        joc_vis = obs[:, t_idx + 26]
        nm_vis = obs[:, t_idx + 27]
        nbb_stand = obs[:, t_idx + 28] > 0.5
        omc_act = obs[:, t_idx + 29] > 0.5
        helpy_act = obs[:, t_idx + 30] > 0.5
        rf_demand = obs[:, t_idx + 31] > 0.5
        rb_active = obs[:, t_idx + 32] > 0.5
        rc_left = obs[:, t_idx + 33] > 0.5
        rc_right = obs[:, t_idx + 34] > 0.5
        mm_tier = obs[:, t_idx + 36]
        elchip_act = obs[:, t_idx + 37] > 0.5
        sbaby_up = obs[:, t_idx + 41] > 0.5
        phone_mute = obs[:, t_idx + 42] > 0.5
        xor_cue = obs[:, t_idx + 46] > 0.005
        nchica_vis = obs[:, t_idx + 48] > 0.001
        bonnet_act = obs[:, t_idx + 49] > 0.5
        lolbit_act = obs[:, t_idx + 51] > 0.5

        # Cam-gated obs starts at index 111
        c_idx = 111
        pt_on_c6 = obs[:, c_idx + 8] > 0.5
        pt_watched = obs[:, c_idx + 9]
        cam_coins_vis = obs[:, c_idx + 10] > 0.01
        guitar_vis = obs[:, c_idx + 11] > 0.5
        tf_hugs_oh = obs[:, c_idx + 15 : c_idx + 18]
        tf_door_oh = obs[:, c_idx + 18 : c_idx + 21]
        tf_hugs_door = tf_hugs_oh.argmax(dim=1).to(torch.int32)
        tf_door_cur = tf_door_oh.argmax(dim=1).to(torch.int32)
        tf_hugs_vis = tf_hugs_oh.sum(dim=1) > 0.5
        tf_need_door = tf_hugs_vis & (tf_hugs_door != tf_door_cur)

        # Track XOR spawn time from observable XOR cue
        new_xor = xor_cue & (self.xor_seen_frame < 0)
        self.xor_seen_frame = torch.where(new_xor, frame, self.xor_seen_frame)
        xor_elapsed = torch.where(self.xor_seen_frame >= 0, frame - self.xor_seen_frame, -1)
        need_plushtrap = (xor_elapsed >= 850) & (~self.plushtrap_done)
        # Mark plushtrap done if we've been on CAM 06 past XOR+14s and plushtrap is no longer visible
        on_c6 = mon_up & sys_cams & (cam_id == CAM_06_FUNTIME_COVE)
        self.plushtrap_done |= on_c6 & (xor_elapsed >= 860) & (~pt_on_c6)

        acts = torch.zeros((N, NUM_ACTION_HEADS), dtype=torch.int64, device=dev)

        # ---- 1. Timing windows to avoid dangerous camera-up intervals ----
        # Avoid 13s (W.Bonnie/R.Bonnie), 5s (NFB/NM/Scrap Baby), and 0.5s (Toy Freddy/Chica)
        mod_13 = frame % 780
        mod_5 = frame % 300
        mod_05 = frame % 30
        mod_29 = frame % 1740
        near_13 = (mod_13 >= 755) | (mod_13 <= 12)
        near_5 = (mod_5 >= 285) | (mod_5 <= 8)
        # Open right after a 0.5s tick (mod_05 in 1..10) so a 6-frame flip+reset finishes BEFORE next 0.5s tick!
        good_05_open = (mod_05 >= 1) & (mod_05 <= 12)
        safe_to_flip = (~near_13) & (~near_5) & good_05_open & (~nbb_stand) & (~sbaby_up)

        # ---- 2. Determine Monitor & Camera Intent ----
        need_lure = ~lure_placed
        need_tf_block = (sec >= 0.3) & (sec <= 11.5) & (frame < 700)
        need_buy_dc = (~dc_used) & (~has_dc) & (coins >= 10)
        need_use_dc = has_dc
        need_vent_reset = vent_warn | ((frame - self.last_vent_reset) >= 2200)
        need_park_c2 = dc_used & (~need_plushtrap) & (cam_id != CAM_02_RIGHT_HALL)
        need_coin_farm = (~dc_used) & (~has_dc) & (coins < 10) & (sec < 36.0) & (~need_tf_block)

        want_mon_up = (
            need_lure
            | need_buy_dc
            | need_use_dc
            | need_plushtrap
            | need_park_c2
            | need_vent_reset
            | rb_active
        )

        # Handle Golden Freddy FIRST (0-frame flip beats AI 70 AND AI 77!)
        pbb_rising = pbb_js & (~self.pbb_prev)
        self.pbb_prev = pbb_js.clone()
        need_gf_flip = mon_down & (gf_active | pbb_rising)
        need_foxy_flip = mon_down & fig_foxy & ((frame - self.last_zero_flip) >= 135) & (~tb_active) & (~tc_active) & (~wb_active) & (~nbb_stand)

        mact = torch.full((N,), MACT_NOOP, dtype=torch.int64, device=dev)
        do_zflip = need_gf_flip | need_foxy_flip
        self.last_zero_flip = torch.where(do_zflip, frame, self.last_zero_flip)
        mact = torch.where(do_zflip, MACT_TOGGLE_MON, mact)  # short raise: up, then closed on the first up frame

        # Pre-flip 2.5s (150f) Heater burst to push Nedd Bear & Orville back to top of ducts!
        want_heat_before = (want_mon_up & (~need_lure) & (~need_coin_farm) & (~need_buy_dc) & (~need_use_dc)) | need_plushtrap
        start_pre_heat = mon_down & want_heat_before & (~self.heated_for_flip) & (self.pre_flip_heat_t == 0) & (temp < 86.0) & (vent_dark < 0.85)
        self.pre_flip_heat_t = torch.where(start_pre_heat, 150, (self.pre_flip_heat_t - self.env.frame_skip).clamp(min=0))
        self.heated_for_flip |= start_pre_heat
        self.heated_for_flip &= ~mon_up
        heating_for_flip = self.pre_flip_heat_t > 0

        # NEVER open monitor while standing Nightmare BB or Scrap Baby looking up or blinded by Phantom BB!
        mask_urgent = tb_active | tc_active | wb_active
        hard_block_open = do_zflip | mask_urgent | pbb_js | nbb_stand | sbaby_up
        open_urgent = mon_down & (~hard_block_open) & (
            (want_mon_up & safe_to_flip & (~heating_for_flip))
            | (vent_dark > 0.85)
            | (need_coin_farm & safe_to_flip)
            | (need_tf_block & (~near_5) & (~near_13) & (sec < 1.0))
        )
        mact = torch.where(open_urgent, MACT_TOGGLE_MON, mact)

        on_c7 = mon_up & sys_cams & (cam_id == CAM_07_PRIZE_CORNER)
        on_c2 = mon_up & sys_cams & (cam_id == CAM_02_RIGHT_HALL)
        on_c8 = mon_up & sys_cams & (cam_id == CAM_08_TOY_FREDDY)

        up_act = torch.full((N,), MACT_TOGGLE_MON, dtype=torch.int64, device=dev)  # default: close ASAP!
        # Reverse priority assignment
        # Block Toy Freddy early (< 11s) so he stays calm through Plushtrap
        up_act = torch.where(need_tf_block & (~on_c8), MACT_CAM_8, up_act)
        up_act = torch.where(need_tf_block & on_c8 & tf_need_door, MACT_TF_DOOR_0 + tf_hugs_door.long(), up_act)
        # Farm coins on CAM 07
        up_act = torch.where(need_coin_farm & (~on_c7), MACT_CAM_7, up_act)
        up_act = torch.where(need_coin_farm & on_c7 & (~cam_coins_vis), MACT_CAM_6, up_act)
        up_act = torch.where(need_coin_farm & on_c7 & cam_coins_vis, MACT_COLLECT_COINS, up_act)
        # Park on CAM 02
        up_act = torch.where(need_park_c2 & (~on_c2), MACT_CAM_2, up_act)
        # Rockstar Bonnie guitar
        up_act = torch.where(rb_active & (~guitar_vis), MACT_CAM_2, up_act)
        up_act = torch.where(rb_active & guitar_vis, MACT_CLICK_GUITAR, up_act)
        # Watch Plushtrap on CAM 06
        up_act = torch.where(need_plushtrap & (~on_c6), MACT_CAM_6, up_act)
        up_act = torch.where(need_plushtrap & on_c6 & pt_on_c6, MACT_NOOP, up_act)
        # Use Death Coin on CAM 06
        up_act = torch.where(need_use_dc & (~on_c6), MACT_CAM_6, up_act)
        up_act = torch.where(need_use_dc & on_c6, MACT_USE_DEATH_COIN, up_act)
        # Buy Death Coin on CAM 07
        up_act = torch.where(need_buy_dc & (~on_c7), MACT_CAM_7, up_act)
        up_act = torch.where(need_buy_dc & on_c7, MACT_BUY_DEATH_COIN, up_act)
        # Set Vent Snare on long path once (the snare buttons are on the vent system)
        sys_vents = obs[:, 46] > 0.5
        sys_ducts = obs[:, 47] > 0.5
        up_act = torch.where((~self.snare_set), torch.where(sys_vents, MACT_VENT_SNARE_2, MACT_SYS_VENTS), up_act)
        self.snare_set |= obs[:, 58] > 0.5  # confirmed by the snare indicator (slot 58), not by the request
        # Place Duct Lure on Left once (duct buttons are on the duct system)
        up_act = torch.where(need_lure, torch.where(sys_ducts, MACT_DUCT_LURE_L, MACT_SYS_DUCTS), up_act)
        # Camera buttons only exist on the camera system: go back through the cameras tab first
        cam_req = (up_act >= MACT_CAM_1) & (up_act <= MACT_CAM_8)
        up_act = torch.where(cam_req & (~sys_cams), MACT_SYS_CAMS, up_act)
        # Reset ventilation (HIGHEST priority before closing!)
        do_vreset = mon_up & (vent_warn | ((frame - self.last_vent_reset) >= 1200))
        up_act = torch.where(do_vreset, MACT_RESET_VENT, up_act)
        self.last_vent_reset = torch.where(do_vreset, frame, self.last_vent_reset)
        # Emergency close right before 13s or 5s interval (only if not resetting vent on this exact step!)
        emerg_close = mon_up & (~do_vreset) & (near_13 | near_5 | ((mod_05 >= 24) & dc_used)) & (~(need_plushtrap & on_c6 & pt_on_c6))
        up_act = torch.where(emerg_close, MACT_TOGGLE_MON, up_act)

        mact = torch.where(mon_up, up_act, mact)
        acts[:, 9] = mact

        # ---- 3. Doors & Vents (Pre-close on every camera flip + forced-vent backup + reactive counters!) ----
        flipping_or_up = mon_up | open_urgent | (obs[:, 42] > 0.5) | (vent_dark > 0.88)
        # Left Door: close on cam flip (blocks Freddy + NFB), Ballora Left, NFB Left, or Jack-O-Chica > 0.5
        ld = flipping_or_up | bal_left | nfb_left | (joc_vis > 0.45) | (rc_left & flipping_or_up)
        # Right Door: Ballora Right, Nightmare Right, Jack-O-Chica > 0.45, or Rockstar Chica right on cam flip
        rd = bal_right | nm_right | (joc_vis > 0.45) | (rc_right & flipping_or_up)
        # Front Vent: ALWAYS close on cam flip (blocks Mangle, W.Chica, Springtrap, Ennard, Molten!) or when vent audio/visual cue active!
        fv = flipping_or_up | st_vent | enn_vent | molt_vent
        # Side Vent: close when BB/JJ in vent, Afton cue active, OR preemptively on 29s interval (Afton!) OR while farming coins!
        pre_afton = (mod_29 >= 1730) | (mod_29 <= 15)
        sv = bb_vent | jj_vent | afton_cue | pre_afton | (need_coin_farm & flipping_or_up)

        acts[:, 0] = ld.long()
        acts[:, 1] = rd.long()
        acts[:, 2] = fv.long()
        acts[:, 3] = sv.long()

        # ---- 4. Tools & Fan: GMB Cycle + AC (Nightmare Chica) + Heater (Rockstar Freddy / Orville & Nedd) ----
        # Standard 50/20 cycle: GMB on [14..31s] and [44..61s] of every 60s (covers every 15s Chica interval + Puppet!)
        # For high AI (>= 50): Puppet drains 12..16/s vs GMB +5/s -> need GMB on ~75% of the time!
        sec_mod_30 = sec % 30.0
        if self.high_ai >= 50:
            # 22s GMB / 8s PowerGen+Fan per 30s (always covers 15s and 30s Chica marks!)
            gmb_window = (sec_mod_30 >= 7.0) | (sec_mod_30 <= 1.0)
        else:
            # 17s GMB / 13s PowerGen+Fan per 30s (covers 15s and 30s Chica marks!)
            gmb_window = (sec_mod_30 >= 13.5) | (sec_mod_30 <= 1.0)

        # Trigger short 1.5s heater pulse periodically (every 20s during power-gen phase) to push back Nedd Bear & Orville,
        # OR whenever Rockstar Freddy is demanding coins!
        start_pulse = (~gmb_window) & ((frame % 1200) == 120) & (temp < 82.0)
        self.heater_pulse_end = torch.where(start_pulse, frame + 90, self.heater_pulse_end)
        want_heater = rf_demand | heating_for_flip | (frame < self.heater_pulse_end)
        want_ac = nchica_vis | (temp >= 88.0)

        # Priority: Power A/C (Nightmare Chica / high heat) > Heater (Rockstar Freddy / pre-flip ducts) > GMB window > Power Gen
        tool = torch.where(
            want_ac,
            TOOL_POWER_AC,
            torch.where(
                want_heater,
                TOOL_HEATER,
                torch.where(gmb_window | (mm_tier >= 0.67), TOOL_GMB, TOOL_POWER_GEN),
            ),
        )
        # Fan ON only during Power Gen when temp > 61 (NEVER fan + GMB together — wastes power!)
        fan = (tool == TOOL_POWER_GEN) & (temp > 61.0) & (mm_tier < 0.33)

        acts[:, 4] = fan.long()
        acts[:, 5] = tool.long()

        # ---- 5. Mask & Flashlight ----
        # Mask for Toy Bonnie, Toy Chica, Withered Bonnie (NOT Golden Freddy — 0-frame flip handles GF!)
        need_mask = mon_down & (tb_active | tc_active | wb_active)
        acts[:, 6] = need_mask.long()

        # Flashlight for Phantom Freddy, Freddles, or standing Nightmare BB (NEVER when NBB sitting & looking right!)
        need_flash = mon_down & ((pfreddy_vis > 0.25) | (freddles > 0.05) | nbb_stand)
        acts[:, 7] = need_flash.long()

        # ---- 6. Office Action Head (Clicks, Mutes, Shocks, OMC, LOL, Look) ----
        off = torch.full((N,), OFF_NOOP, dtype=torch.int64, device=dev)
        # Look left for Toy Chica (+3/f), look right for Toy Bonnie (+2/f) ONLY if Nightmarionne isn't fading in!
        off = torch.where(mon_down & tb_active & (~need_flash) & (nm_vis < 0.08), OFF_LOOK_RIGHT, off)
        off = torch.where(mon_down & tc_active, OFF_LOOK_LEFT, off)
        # Toggle wet floor sign if Rockstar Chica visible on opposite side
        need_wet_toggle = mon_down & ((rc_left & (wet_side == 1)) | (rc_right & (wet_side == 0)))
        off = torch.where(need_wet_toggle, OFF_TOGGLE_WET_FLOOR, off)
        # High-priority office interactions
        off = torch.where(elchip_act, OFF_DISMISS_EL_CHIP, off)
        off = torch.where(phone_mute, OFF_MUTE_PHONE, off)
        off = torch.where(mon_down & helpy_act, OFF_CLICK_HELPY, off)
        off = torch.where(lolbit_act, OFF_TYPE_LOL, off)
        off = torch.where(omc_act, OFF_OMC_CATCH, off)
        off = torch.where(mon_down & sbaby_up, OFF_SHOCK_SCRAP_BABY, off)
        off = torch.where(mon_down & bonnet_act, OFF_CLICK_BONNET, off)

        acts[:, 8] = off
        return acts
