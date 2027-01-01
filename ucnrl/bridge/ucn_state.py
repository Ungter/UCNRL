"""Turn live UCN memory snapshots into the simulator's observation / action-mask layout.

Every obs index written here mirrors ``VectorizedUCNEnv.get_observations`` (``ucnrl/sim/env.py``).
Only features whose game variable was verified against the running Steam game (doors, vents, fan,
tools, monitor/system/camera, power, usage, noise, ventilation, mask, vent snares, clock) are taken
from memory; everything else stays with the vision/audio perception (hybrid mode) or zero (memory mode).

Memory also removes the office-pan mismatch between sim and game: the sim sees the whole office at
once, the game shows a 1920-px window over a 2500-px office.  Memory state does not depend on where
the view is panned, and the exact scroll offset (``RunHeader + 0xB0``) drives the controller's clicks.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from ucnrl.bridge.coords import GAME_TO_BASE, OFFICE_MAX_SCROLL
from ucnrl.bridge.ucn_memory import GAME_W, Number, UCNSnapshot
from ucnrl.sim.constants import (
    AHEAD_FRAMES,
    ALONE_FRAMES,
    MON_FLIP_FRAMES,
    BUY_PLUSH_ACTIONS,
    MACT_CAM_1,
    MACT_CAM_8,
    MACT_VENT_SNARE_0,
    MACT_VENT_SNARE_2,
    MACT_DUCT_LURE_L,
    MACT_SYS_CAMS,
    MACT_SYS_VENTS,
    MACT_SYS_DUCTS,
    CLOCK_TICK_FRAMES,
    FREDDLE_X0,
    MASK_FREDDLE_SCROLL,
    MASK_HIDDEN_OBS,
    MASK_JAWS_MIN,
    MASK_VIS_SCROLL,
    STATIC_CLEAR,
    WET_SIGN_RANGES,
    STATIC_HIDDEN_OBS,
    OBS_PAN_IDX,
    OFFICE_VIS_RANGES,
    OFFV_MIN_FRAC,
    SCROLL_MAX,
    VIEW_W,
    ACTION_HEAD_DIMS,
    CAM_04_KITCHEN,
    CAM_07_PRIZE_CORNER,
    CAM_08_TOY_FREDDY,
    FPS,
    HELPY_FROM,
    HOUR_FRAMES,
    MACT_BUY_DEATH_COIN,
    MACT_BUY_PLUSHIE,
    MACT_CHANGE_MUSIC,
    MACT_CLICK_GUITAR,
    MACT_COLLECT_COINS,
    MACT_DUCT_CLOSE_R,
    MACT_RESET_VENT,
    MACT_TF_DOOR_0,
    MACT_TF_DOOR_2,
    MACT_TOGGLE_MON,
    MACT_USE_DEATH_COIN,
    MACT_WIND_MUSIC_BOX,
    MACT_ZERO_FLIP,
    MON_DOWN,
    MON_FLIP_DOWN,
    MON_FLIP_UP,
    MON_UP,
    NIGHT_FRAMES,
    NUM_CAMS,
    NUM_TOOLS,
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
    TOOL_NONE,
    TOTAL_ACTION_LOGITS,
    EL_CHIP_AD_BLIND_OBS,
    OBS_CAM_GATED_START,
    OFFICE_CLICK_RANGES,
)

OBS_DIM = 148  # 147 = office pan
EARLY_CAMS = (MACT_CAM_1 + 1, MACT_CAM_1 + 4, MACT_CAM_1 + 5, MACT_CAM_1 + 6)  # can be aimed at while the screen rises (SimConfig.flip_light)

# Actives whose alterable values the mapper reads (passed to UCNMemoryReader to keep ticks cheap).
# Plushie shop (#962-#978), in BUY_PLUSH_ACTIONS' order (Nightmare Bonnie, Nightmare Mangle, Circus Baby): the item
# active whose alterable A turns 1 when bought, and the roster portrait whose alterable D is that plushie's AI. The game
# shows an item only while its plushie's AI > 0 (#967-#969) and prices it (AI // 10) * 5 + 10 (#962-#964); the price
# counters are only written on CAM 07, so they can be stale and are not read.
SHOP_ITEMS: Tuple[Tuple[str, str], ...] = (("buy bonnie", "cschar 47"), ("buy Mangle", "cschar 13"),
                                            ("buy Baby", "cschar 18"))
OFFICE_VIEW = "Active 2"  # its x - 960 is the office pan (#2-#10), also while a camera is up
NIGHTMARE_BB = "Active 28"  # alterable C: 1 = standing (#403-#407)
MONITOR = "Active 15"  # alterable A: 0 down, 1 rising, 2 up, 3 lowering (#92-#109); "screen up?" is only A = 2
STATE_ACTIVES: Tuple[str, ...] = (("pass out", "mask", MONITOR, OFFICE_VIEW, "left vent lock", "upper vent lock", "right vent lock", "skip", "static", NIGHTMARE_BB)
                                  + tuple(n for pair in SHOP_ITEMS for n in pair))

# Counters shown on the live HUD (named per-character state; not yet fed to the policy).
HUD_COUNTERS: Tuple[str, ...] = (
    "current threat", "kill timer", "jumpscare", "Freddle count", "chica location", "freddy cam",
    "Toy Freddy stage", "hugs location", "freddy door closed", "Ballora location", "Ballora volume",
    "RFoxy stage", "FF showtime", "FF get you", "NChica", "XOR", "Plushtrap", "RXQ", "Bonnet",
    "DeeDee", "play call", "music box timer", "F coin", "wet floor side", "duct open",
)

# Obs layout offsets (see env.get_observations)
I_TIME, I_POWER, I_POWER_OUT, I_TEMP, I_NOISE, I_USAGE, I_COINS, I_HAS_DC, I_DC_USED, I_VENT_DARK, I_VENT_WARN = (
    0, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18)
I_LDOOR, I_RDOOR, I_FVENT, I_SVENT, I_FAN, I_MASK_TGT, I_MASK_FULL = 19, 20, 21, 22, 23, 24, 25
I_TOOL, I_MON, I_SYS, I_CAM, I_SNARE = 35, 41, 45, 48, 56
I_FREDDLES, I_NBB, I_MUSIC_BOX, I_CAM7 = 84, 87, 116, 125
I_PLUSH_THREAT = 114  # CAM 02 slot: current plushie threat / 3 (sims: cuda_sim.cu write_obs_priv_mask)
# Office visuals the sim gates with vis_ok (monitor down): blank them whenever memory says the monitor is up.
OFFICE_VISUAL_INDICES: Tuple[int, ...] = (59, 60, 66, 67, 68, 74, 79, 84, 85, 86, 87, 89, 91, 92, 93, 94, 99, 100, 108)

MEMORY_OBS_INDICES: Tuple[int, ...] = tuple(sorted(
    list(range(0, 11)) + [I_NOISE, I_USAGE, I_COINS, I_VENT_DARK, I_VENT_WARN]
    + [I_LDOOR, I_RDOOR, I_FVENT, I_SVENT, I_FAN, I_MASK_TGT, I_MASK_FULL]
    + list(range(I_TOOL, I_SNARE + 3)) + [I_FREDDLES, I_NBB, I_MUSIC_BOX, I_CAM7]
))

_HEAD_OFF = [sum(ACTION_HEAD_DIMS[:i]) for i in range(len(ACTION_HEAD_DIMS))]
M_DOOR_CLOSE = tuple(_HEAD_OFF[h] + 1 for h in range(4))
M_FAN_ON = _HEAD_OFF[4] + 1
M_TOOLS = tuple(range(_HEAD_OFF[5] + 1, _HEAD_OFF[5] + NUM_TOOLS))
M_MASK_ON = _HEAD_OFF[6] + 1
M_FLASH_ON = _HEAD_OFF[7] + 1
M_OFF = _HEAD_OFF[8]
M_MON = _HEAD_OFF[9]
VISION_ONLY_OFFICE = (OFF_CLICK_HELPY, OFF_SHOCK_SCRAP_BABY, OFF_OMC_CATCH, OFF_DISMISS_EL_CHIP, OFF_TYPE_LOL,
                      OFF_CLICK_BONNET, OFF_PAY_ROCKSTAR_FREDDY, OFF_MUTE_PHONE, OFF_CLICK_PARROT)


@dataclass
class MemoryGameState:
    """Sim-aligned view of one memory snapshot (units match ``VectorizedUCNEnv`` state tensors)."""

    in_night: bool
    clock_sec: float = 0.0
    frame: int = 0
    hour: int = 0
    power: float = 100.0          # percent, 2 decimals (``real power left`` / 100)
    power_out: bool = False
    noise: int = 0
    usage: int = 0
    faz_coins: int = 0
    vent: float = 500.0           # ventilation meter (``pass out`` alterable A), 500 -> 0
    left_door: bool = False
    right_door: bool = False
    front_vent: bool = False
    side_vent: bool = False
    fan: bool = True
    tool: int = TOOL_NONE
    mask_raw: int = 0             # ``mask`` alterable A: 0 off, 2 on, other values mid-animation
    mon_up: bool = False
    sys_view: int = SYS_CAMS
    cam_id: int = 0
    vent_snare: Optional[int] = None
    music_box: float = 100.0
    freddles: int = 0
    scroll_game: int = 0
    mon_flip: Optional[int] = None  # MON_FLIP_UP / MON_FLIP_DOWN while the screen moves (or a sent toggle doesn't show yet)
    # per BUY_PLUSH_ACTIONS entry: the plushie's AI (0 = not in the roster or not read) and whether it's bought
    plush_ai: Tuple[int, int, int] = (0, 0, 0)
    plush_bought: Tuple[bool, bool, bool] = (False, False, False)
    static_a: int = 255                  # alpha coefficient of the camera static: 0 opaque .. 255 clear (#110)
    nbb_standing: Optional[bool] = None  # Nightmare BB sits up (None = not read): light on him then, never while slumped
    ad_up: bool = False  # El Chip's ad covers the screen
    covered: bool = False  # so does a scare, the airhorn or Funtime Chica's flash (the sims' vis_blind)
    flip_left: int = 0  # loops until the screen has arrived, while it moves
    nbb_laid: bool = False  # laid down by the light since the last raise: the light can't hurt until the next one (#407, #411-#412)

    def plush_price(self, i: int) -> int:
        """#962-#964: (AI // 10) * 5 + 10 coins."""
        return (self.plush_ai[i] // 10) * 5 + 10
    wet_side: int = 0                    # side of the wet floor sign: 0 left, 1 right
    named: Dict[str, Number] = field(default_factory=dict)

    @property
    def mon_ready_up(self) -> bool:
        """Monitor is up and not mid-toggle (sim: ``mon_state == MON_UP``)."""
        return self.mon_up and self.mon_flip is None

    @property
    def mon_ready_down(self) -> bool:
        """Monitor is down and not mid-toggle (sim: ``mon_state == MON_DOWN``)."""
        return (not self.mon_up) and self.mon_flip is None

    @property
    def mask_target(self) -> bool:
        return self.mask_raw > 0

    @property
    def mask_full(self) -> bool:
        return self.mask_raw >= 2

    @property
    def office_scroll_x(self) -> int:
        """Office pan in the bridge's 1280x720 coordinate space."""
        return max(0, min(OFFICE_MAX_SCROLL, int(round(self.scroll_game * GAME_TO_BASE))))

    @property
    def on_cams(self) -> bool:
        return self.mon_ready_up and self.sys_view == SYS_CAMS


class NightClock:
    """Interpolate UCN's 0.1 s HUD clock into a 60 FPS frame index."""

    def __init__(self) -> None:
        self._sec: Optional[float] = None
        self._t = 0.0

    def reset(self) -> None:
        self._sec = None

    def frame(self, clock_sec: float, now: float) -> int:
        if self._sec is None or clock_sec != self._sec:
            self._sec, self._t = clock_sec, now
        return int(round((self._sec + min(max(0.0, now - self._t), 0.099)) * FPS))


def decode_state(snap: UCNSnapshot, clock: Optional[NightClock] = None, now: Optional[float] = None) -> MemoryGameState:
    """Decode the verified UCN variables out of a snapshot."""
    if not snap.in_night:
        return MemoryGameState(in_night=False, scroll_game=snap.scroll_x)
    c = snap.c
    now = time.perf_counter() if now is None else now
    clock_sec = snap.clock_sec
    frame = clock.frame(clock_sec, now) if clock is not None else int(round(clock_sec * FPS))
    power = float(c("real power left", 10000)) / 100.0
    sel = int(c("special selected", 6))
    sys_raw = int(c("viewing system", 1))
    cam_raw = int(c("viewing cam", 1))
    snare = None
    for idx, name in enumerate(("left vent lock", "upper vent lock", "right vent lock")):
        if snap.alt(name, 0) == 1:
            snare = idx
    hour = int(c("time", 12))
    # With a camera up the display follows that camera's own slow pan ("cam follow", #4) and says nothing about the office
    office = snap.active(OFFICE_VIEW)
    pan = int(min(max(office.x - 960, 0), SCROLL_MAX)) if office is not None else snap.scroll_x
    return MemoryGameState(
        in_night=True,
        clock_sec=clock_sec,
        frame=max(0, min(NIGHT_FRAMES, frame)),
        hour=0 if hour == 12 else hour,
        power=max(0.0, power),
        power_out=power <= 0.0 or bool(c("power down", 0)),
        noise=int(c("noise", 0)),
        usage=int(c("useage", 0)),
        faz_coins=int(c("F coin", 0)),
        vent=min(500.0, max(0.0, float(snap.alt("pass out", 0, 500)))),
        left_door=bool(c("left door status", 0)),
        right_door=bool(c("right door status", 0)),
        front_vent=bool(c("upper door staus", 0)),
        side_vent=bool(c("side door status", 0)),
        fan=bool(c("fan on/off", 1)),
        tool=sel if 1 <= sel < NUM_TOOLS else TOOL_NONE,
        mask_raw=int(snap.alt("mask", 0, 0)),
        mon_up=bool(c("screen up?", 0)),
        mon_flip={1: MON_FLIP_UP, 3: MON_FLIP_DOWN}.get(int(snap.alt(MONITOR, 0))),
        sys_view={1: SYS_CAMS, 2: SYS_VENTS, 3: SYS_DUCTS}.get(sys_raw, SYS_CAMS),
        cam_id=max(0, min(NUM_CAMS - 1, cam_raw - 1)),
        vent_snare=snare,
        music_box=float(c("music box timer", 100)),
        freddles=int(c("Freddle count", 0)),
        scroll_game=pan,
        wet_side=int(bool(snap.c("wet floor side", 0))),
        named={k: snap.counters[k] for k in HUD_COUNTERS if k in snap.counters},
        plush_ai=tuple(int(snap.alt(portrait, 3, 0)) for _, portrait in SHOP_ITEMS),
        plush_bought=tuple(bool(snap.alt(item, 0, 0)) for item, _ in SHOP_ITEMS),
        static_a=int(snap.alt("static", 0, 255)),
        nbb_standing=(snap.alt(NIGHTMARE_BB, 2) == 1) if snap.active(NIGHTMARE_BB) is not None else None,
        nbb_laid=snap.alt(NIGHTMARE_BB, 5, 1) == 0,
        ad_up=snap.alt("Active 34", 0) > 0,
        covered=(snap.alt("Active 24", 0) > 0 or snap.alt("PhantomFscare", 0, 255) < 128 or snap.alt("PhantomFscare 2", 0, 255) < 128
                 or snap.alt("Active 35", 0, 255) < 128),
    )


def _view_of_index(idx: int) -> Optional[Tuple[int, Optional[int]]]:
    """(system, cam) an obs index is gated on in the sim, or None if it is not monitor-gated."""
    cam_of = {111: 0, 112: 0, 113: 1, 114: 1, 115: 2, 116: 3, 117: 4, 118: 5, 119: 5, 120: 5, 123: 7, 125: 6}
    if idx in cam_of:
        return SYS_CAMS, cam_of[idx]
    if idx in (121, 122, 124):
        return SYS_CAMS, None
    if 126 <= idx <= 131:
        return SYS_CAMS, 7
    if 132 <= idx <= 136:
        return SYS_VENTS, None
    if 137 <= idx <= 146:
        return SYS_DUCTS, None
    return None


_GATED = {i: v for i in range(111, OBS_PAN_IDX) if (v := _view_of_index(i)) is not None}


def on_screen(x0: float, x1: float, k: float, scroll: float) -> bool:
    """Same rule as the sims: at least OFFV_MIN_FRAC of a layer x-range with parallax k lies inside the 1920-px view."""
    ov = min(x1 - k * scroll, VIEW_W) - max(x0 - k * scroll, 0.0)
    return ov >= OFFV_MIN_FRAC * max(x1 - x0, 1.0)


def build_obs(st: MemoryGameState, base_obs: Optional[np.ndarray] = None, mask_blind: bool = False,
              cam_static: bool = False) -> np.ndarray:
    """Write memory-sourced features into a (1, 148) obs (copy of ``base_obs`` or zeros).

    ``mask_blind`` / ``cam_static``: also drop what Freddy's mask and the camera static hide, for a policy trained with
    those sim options."""
    obs = np.zeros((1, OBS_DIM), dtype=np.float32) if base_obs is None else np.array(base_obs, dtype=np.float32, copy=True).reshape(1, OBS_DIM)
    o = obs[0]
    f = float((int(st.frame) // CLOCK_TICK_FRAMES) * CLOCK_TICK_FRAMES)  # HUD clock resolution, as in the sims
    o[0:9] = (f / NIGHT_FRAMES, (f % HOUR_FRAMES) / HOUR_FRAMES, (f % 30.0) / 30.0, (f % 300.0) / 300.0,
              (f % 600.0) / 600.0, (f % 780.0) / 780.0, (f % 840.0) / 840.0, (f % 900.0) / 900.0, (f % 1740.0) / 1740.0)
    o[I_POWER] = np.floor(st.power) / 100.0
    o[I_POWER_OUT] = float(st.power_out)
    o[I_NOISE] = st.noise / 6.0
    o[I_USAGE] = st.usage / 6.0
    o[I_COINS] = min(st.faz_coins, 50) / 50.0
    o[I_VENT_DARK] = min(1.0, max(0.0, (200.0 - st.vent) / 200.0))
    o[I_VENT_WARN] = float(st.vent < 200.0)  # #370: the warning shows below 200
    o[I_LDOOR], o[I_RDOOR], o[I_FVENT], o[I_SVENT], o[I_FAN] = (
        float(st.left_door), float(st.right_door), float(st.front_vent), float(st.side_vent), float(st.fan))
    o[I_MASK_TGT], o[I_MASK_FULL] = float(st.mask_target), float(st.mask_full)
    o[I_TOOL:I_TOOL + NUM_TOOLS] = 0.0
    o[I_TOOL + st.tool] = 1.0
    o[I_MON:I_MON + 4] = 0.0
    o[I_MON + (st.mon_flip if st.mon_flip is not None else (MON_UP if st.mon_up else MON_DOWN))] = 1.0
    o[I_SYS:I_SYS + 3] = 0.0
    o[I_SYS + st.sys_view] = 1.0
    o[I_CAM:I_CAM + NUM_CAMS] = 0.0
    o[I_CAM + st.cam_id] = 1.0
    if st.vent_snare is not None:
        o[I_SNARE:I_SNARE + 3] = 0.0
        o[I_SNARE + st.vent_snare] = 1.0

    if st.nbb_standing is not None:
        o[I_NBB] = float(st.nbb_standing)  # gated on the screen and the pan below, like the vision reading it replaces

    # Monitor-gated features must agree with the real view: drop vision readings from any other view.
    for idx, (sys_req, cam_req) in _GATED.items():
        if not (st.mon_ready_up and st.sys_view == sys_req and (cam_req is None or st.cam_id == cam_req)):
            o[idx] = 0.0
    # Office pan (sim rules, constants.OFFICE_VIS_RANGES / FREDDLE_X0): only on-screen office cues count
    sc = float(min(max(st.scroll_game, 0), int(SCROLL_MAX)))
    o[OBS_PAN_IDX] = sc / SCROLL_MAX
    for slot, x0, x1, k in OFFICE_VIS_RANGES:
        if not on_screen(x0, x1, k, sc):
            o[slot] = 0.0
    if st.mon_ready_down:
        seen = sum(on_screen(x, x + 200.0, 1.0, sc) for x in FREDDLE_X0[:min(st.freddles, 5)])
        o[I_FREDDLES] = seen / 5.0
    else:
        o[list(OFFICE_VISUAL_INDICES)] = 0.0
    # Jack-O-Chica and Rockstar Chica are camera sprites (CAM 01 / 02); the sim keeps 92/93 empty
    if not (st.on_cams and st.cam_id in (0, 1)):
        o[85] = 0.0
    o[92] = o[93] = 0.0
    o[I_MUSIC_BOX] = st.music_box / 100.0 if (st.on_cams and st.cam_id == CAM_04_KITCHEN) else 0.0
    o[I_CAM7] = float(st.on_cams and st.cam_id == CAM_07_PRIZE_CORNER)
    # CAM 02 shows the current plushie threat (#681-#684): "current threat" / 3 (1 N. Bonnie, 2 Circus Baby, 3 N. Mangle)
    threat = int(st.named.get("current threat", 0) or 0)
    o[I_PLUSH_THREAT] = (min(max(threat, 0), 3) / 3.0) if (st.on_cams and st.cam_id == 1) else 0.0
    if mask_blind and not st.mon_ready_down:
        o[107] = 0.0  # Nightmare Chica's jaws are in the office
    if mask_blind and st.mask_raw != 0:
        o[list(MASK_HIDDEN_OBS)] = 0.0
        o[107] = o[107] if o[107] >= MASK_JAWS_MIN else 0.0
        for slot, lo, hi in MASK_VIS_SCROLL:
            if not lo <= sc <= hi:
                o[slot] = 0.0
        spots = MASK_FREDDLE_SCROLL[:min(st.freddles, 5)]
        o[I_FREDDLES] = min(o[I_FREDDLES], sum(a <= sc <= b or c <= sc <= d for a, b, c, d in spots) / 5.0)
    if cam_static and st.mon_ready_up and st.static_a < STATIC_CLEAR:
        o[list(STATIC_HIDDEN_OBS)] = 0.0
    if st.ad_up or st.covered:  # last: several of these slots are written here, whatever the cues said
        o[list(EL_CHIP_AD_BLIND_OBS)] = 0.0
        o[OBS_CAM_GATED_START:OBS_PAN_IDX] = 0.0
    return obs


MOUSE_CLICK_OFFICE = (OFF_CLICK_HELPY, OFF_TOGGLE_WET_FLOOR, OFF_SHOCK_SCRAP_BABY, OFF_CLICK_BONNET,
                      OFF_PAY_ROCKSTAR_FREDDY, OFF_MUTE_PHONE, OFF_CLICK_PARROT)


class DeskMemory:
    """SimConfig.mask_blind = 2: behind Freddy's mask the figurine and Foxy's parts (obs 59, 60) stay as last seen on the open
    desk. Both only change while the screen is up or going down, and the mask comes off for that."""

    def __init__(self) -> None:
        self.seen = np.zeros(2, dtype=np.float32)

    def reset(self) -> None:
        self.seen[:] = 0.0

    def __call__(self, obs: np.ndarray, st: MemoryGameState) -> None:
        o = obs[0]
        if st.mask_raw != 0:
            o[59:61] = self.seen
        elif st.mon_ready_down and not (o[83] or o[96] or o[97] or o[109]):
            self.seen[:] = o[59:61]


def build_mask(st: MemoryGameState, base_mask: Optional[np.ndarray] = None, has_dc: bool = False,
               dc_used: bool = False, mouse_busy: bool = False, busy_act: Optional[List[int]] = None,
               blind: bool = False, early_clicks: int = 0, mask_blind: bool = False,
               cam_static: bool = False, click_waits: bool = False, s_free: bool = True, air_back: bool = False, flip_light: bool = False,
               helpy_due: bool = False, fall_acts: bool = False, fish_due: bool = False) -> np.ndarray:
    """Apply memory-known availability to a (1, TOTAL_ACTION_LOGITS) action mask (vision mask or all-legal default).

    ``mouse_busy`` mirrors the sim's mouse-travel rule: while the pointer is still gliding to a target,
    every other click target is unavailable (choosing the one in flight again stays legal).
    ``blind``: a full-screen overlay (El Chip's ad) covers the screen, so by-sight clicks are unavailable (sim rule).
    ``click_waits``: a Reset Ventilation click is waiting for the rising screen; ``s_free``: no S was chosen for its arrival yet. With the
    click S is MACT_TOGGLE_MON (``early_clicks`` 2), without it MACT_ZERO_FLIP (3).
    ``air_back``: a Reset Ventilation click went out since the last decision; ``st`` was read before it.
    ``flip_light``: as in SimConfig; ``helpy_due``: Helpy may be clicked unseen (PublicMemory.helpy_due);
    ``fish_due``: C may be pressed though nobody sees the fish (PublicMemory.fish_due).
    ``fall_acts``: as in SimConfig: Helpy and the next S (free: ``s_free``) while the screen goes down, the Death Coin while it rises.
    ``mask_blind`` / ``cam_static``: as in ``build_obs``; what they hide can't show in the available actions either.
    While a scare, the airhorn or a flash covers the screen (``st.covered``) the sims keep every office click legal. The policy knows
    such a moment by that: it pays Rockstar Freddy at once and then shuts the front vent against whoever the scare lets in.
    The power and overlay filters run last, after every vision and memory merge.
    """
    if base_mask is None:
        mask = np.ones((1, TOTAL_ACTION_LOGITS), dtype=bool)
        for a in VISION_ONLY_OFFICE:
            mask[0, M_OFF + a] = False
        for a in (MACT_COLLECT_COINS, MACT_USE_DEATH_COIN, MACT_CLICK_GUITAR) + BUY_PLUSH_ACTIONS:
            mask[0, M_MON + a] = False
    else:
        mask = np.array(base_mask, dtype=bool, copy=True).reshape(1, TOTAL_ACTION_LOGITS)
    m = mask[0]
    mon_down = st.mon_ready_down
    mon_up = st.mon_ready_up
    live = not st.power_out
    for i in M_DOOR_CLOSE:
        m[i] = m[i] and live
    m[M_FAN_ON] = live
    for i in M_TOOLS:
        m[i] = live
    m[M_MASK_ON] = mon_down and live and (st.vent > 0.0 or st.mask_raw != 0)  # without air the game takes no mask (#606), and every try leads the pointer over the office
    m[M_FLASH_ON] = m[M_FLASH_ON] and live
    for a in (OFF_LOOK_LEFT, OFF_LOOK_RIGHT):
        m[M_OFF + a] = mon_down or (flip_light and st.mon_flip == MON_FLIP_DOWN)
    if helpy_due and st.scroll_game >= HELPY_FROM:
        m[M_OFF + OFF_CLICK_HELPY] = True
    falls = fall_acts and st.mon_flip == MON_FLIP_DOWN and live
    helpy = bool(m[M_OFF + OFF_CLICK_HELPY]) and falls and st.flip_left < MON_FLIP_FRAMES
    m[M_OFF + OFF_TOGGLE_WET_FLOOR] = m[M_OFF + OFF_TOGGLE_WET_FLOOR] and mon_down
    for a in (OFF_CLICK_HELPY, OFF_SHOCK_SCRAP_BABY, OFF_CLICK_BONNET, OFF_PAY_ROCKSTAR_FREDDY, OFF_CLICK_PARROT):
        m[M_OFF + a] = m[M_OFF + a] and mon_down
    if st.covered:
        for a in (OFF_CLICK_HELPY, OFF_SHOCK_SCRAP_BABY):
            m[M_OFF + a] = mon_down and live
        m[M_OFF + OFF_TOGGLE_WET_FLOOR] = mon_down
        helpy = falls and st.flip_left < MON_FLIP_FRAMES
        m[M_OFF + OFF_OMC_CATCH], m[M_OFF + OFF_TYPE_LOL], m[M_OFF + OFF_CLICK_BONNET] = live, True, mon_down
        m[M_OFF + OFF_PAY_ROCKSTAR_FREDDY] = (mon_down and st.faz_coins >= 5
                                              and on_screen(*OFFICE_CLICK_RANGES[OFF_PAY_ROCKSTAR_FREDDY], float(st.scroll_game)))
    elif mask_blind and st.mask_raw != 0:  # what the mask hides can't be aimed at (Bonnet is heard)
        for a in (OFF_SHOCK_SCRAP_BABY,) + ((OFF_CLICK_HELPY,) if st.scroll_game < 100.0 else ()):
            m[M_OFF + a] = False
    if not on_screen(*WET_SIGN_RANGES[st.wet_side], 1.0, float(st.scroll_game)):
        m[M_OFF + OFF_TOGGLE_WET_FLOOR] = False  # the sign is outside the view
    if st.power_out:
        m[M_OFF + OFF_CLICK_HELPY] = False
        m[M_OFF + OFF_SHOCK_SCRAP_BABY] = False
    elif helpy:
        m[M_OFF + OFF_CLICK_HELPY] = True
    m[M_MON + MACT_ZERO_FLIP] = False
    if falls:
        m[M_MON + MACT_TOGGLE_MON] = s_free and st.flip_left <= AHEAD_FRAMES
    elif st.mon_flip is not None:
        m[M_MON + MACT_TOGGLE_MON] = False  # a second S tap before the game shows the first one would undo it
    if mon_down:  # the game ignores S until the mask is fully off, and at zero ventilation (#93; sim: can_open)
        m[M_MON + MACT_TOGGLE_MON] = m[M_MON + MACT_TOGGLE_MON] and st.mask_raw == 0 and st.vent > 0.0
    if mon_up and st.vent <= 0.0 and not air_back:  # nor does it go down again before the air is back (#97; sim: can_close). S would do
        m[M_MON + MACT_TOGGLE_MON] = False           # nothing but cancel the click that brings it: 6 of 58 nights ended on a screen that stayed up (2026-12-25)
    # Plain monitor buttons depend only on the monitor being up (sim semantics): memory decides, not the
    # vision mask, whose monitor detection lags a frame grab behind and would block e.g. Reset Ventilation.
    for a in range(MACT_RESET_VENT, MACT_DUCT_CLOSE_R + 1):
        m[M_MON + a] = mon_up
    for a in range(MACT_DUCT_CLOSE_R + 1, len(m) - M_MON):
        m[M_MON + a] = m[M_MON + a] and mon_up
    on_cams = st.on_cams
    # Each button needs its system on screen (sim rule): camera buttons on cameras, snares on vents, ducts on ducts
    for a in range(MACT_CAM_1, MACT_CAM_8 + 1):
        m[M_MON + a] = on_cams
    for a in range(MACT_VENT_SNARE_0, MACT_VENT_SNARE_2 + 1):
        m[M_MON + a] = mon_up and st.sys_view == SYS_VENTS
    for a in range(MACT_DUCT_LURE_L, MACT_DUCT_CLOSE_R + 1):
        m[M_MON + a] = mon_up and st.sys_view == SYS_DUCTS
    for a in (MACT_SYS_CAMS, MACT_SYS_VENTS, MACT_SYS_DUCTS):  # tabs always shown; powered buttons (#374-#376)
        m[M_MON + a] = mon_up and live
    # Plushie shop buttons on CAM 07 (#967-#969, #976-#978): plushie in the roster (AI > 0, the game's visibility test
    # and the sim's), not bought, enough coins, powered. Not live-validated yet.
    for i, a in enumerate(BUY_PLUSH_ACTIONS):
        m[M_MON + a] = (on_cams and st.cam_id == CAM_07_PRIZE_CORNER and live and st.plush_ai[i] > 0
                        and not st.plush_bought[i] and st.faz_coins >= st.plush_price(i))
    # Vision-supplied availability only counts on the view it was seen in (a stale positive from another view must not
    # survive a tab switch); the Death Coin also works on Rockstar Bonnie in the office (#1162)
    m[M_MON + MACT_COLLECT_COINS] = m[M_MON + MACT_COLLECT_COINS] and on_cams
    m[M_MON + MACT_CLICK_GUITAR] = m[M_MON + MACT_CLICK_GUITAR] and on_cams
    if cam_static and st.static_a < STATIC_CLEAR:
        m[M_MON + MACT_CLICK_GUITAR] = False
    # Death Coin on a camera target only (the controller has no office Rockstar Bonnie click for #1162 yet)
    m[M_MON + MACT_USE_DEATH_COIN] = (has_dc and on_cams and st.cam_id in (2, 3, 4, 5, 7))
    m[M_MON + MACT_WIND_MUSIC_BOX] = on_cams and st.cam_id == CAM_04_KITCHEN
    m[M_MON + MACT_CHANGE_MUSIC] = on_cams and st.cam_id == CAM_04_KITCHEN
    for a in range(MACT_TF_DOOR_0, MACT_TF_DOOR_2 + 1):
        m[M_MON + a] = on_cams and st.cam_id == CAM_08_TOY_FREDDY
    m[M_MON + MACT_BUY_DEATH_COIN] = (on_cams and st.cam_id == CAM_07_PRIZE_CORNER and not has_dc and not dc_used
                                      and st.faz_coins >= 10)
    # Early clicks (sims' early_clicks): while a sent raise is still rising, Reset Ventilation is offered; the controller
    # glides now and clicks when memory reads the screen up
    if early_clicks and st.mon_flip == MON_FLIP_UP and live:
        m[M_MON + MACT_RESET_VENT] = True
        if flip_light and early_clicks >= 3 and st.sys_view == SYS_CAMS:
            for a in EARLY_CAMS:
                m[M_MON + a] = True
            if fall_acts:
                m[M_MON + MACT_BUY_DEATH_COIN] = st.cam_id == CAM_07_PRIZE_CORNER and not has_dc and not dc_used and st.faz_coins >= 10
                m[M_MON + MACT_USE_DEATH_COIN] = has_dc and st.cam_id in (2, 3, 4, 5, 7)
        m[M_MON + MACT_TOGGLE_MON] = early_clicks >= 2 and s_free and (click_waits or (fall_acts and st.flip_left <= MON_FLIP_FRAMES - ALONE_FRAMES))
        m[M_MON + MACT_ZERO_FLIP] = early_clicks >= 3 and s_free and not click_waits
    # Power filter (sim rule): during an outage the monitor key and every powered button do nothing; Death Coin use
    # is the exception (#1155-#1162)
    if st.power_out:
        m[M_MON + MACT_TOGGLE_MON] = False
        for a in range(MACT_RESET_VENT, len(m) - M_MON):
            if a != MACT_USE_DEATH_COIN:
                m[M_MON + a] = False
        m[M_OFF + OFF_OMC_CATCH] = False
    # Overlay filter: coins, the guitar and the shop are clicked by sight
    buys = fall_acts and st.mon_flip == MON_FLIP_UP and bool(m[M_MON + MACT_BUY_DEATH_COIN])  # (aimed at blindly: its place is known)
    if blind or st.covered:
        for a in (MACT_COLLECT_COINS, MACT_CLICK_GUITAR, MACT_BUY_DEATH_COIN) + BUY_PLUSH_ACTIONS:
            m[M_MON + a] = False
    m[M_MON + MACT_BUY_DEATH_COIN] |= buys
    if mouse_busy:
        cur_off = busy_act[8] if busy_act else None
        cur_mon = busy_act[9] if busy_act else None
        for a in MOUSE_CLICK_OFFICE:
            if a != cur_off:
                m[M_OFF + a] = False
        for a in range(MACT_RESET_VENT, len(m) - M_MON):
            if a != cur_mon or a == MACT_COLLECT_COINS:  # every coin is a new move: it waits, as in the sims
                m[M_MON + a] = False
    if fish_due and live:
        m[M_OFF + OFF_OMC_CATCH] = True
    return mask


def sync_perception(perc, st: MemoryGameState) -> None:
    """Push memory truth into ``SteamUCNPerception``'s mirrored state (keeps its gating & HUD consistent)."""
    if not st.in_night:
        return
    perc.frame = st.frame
    perc.power = st.power
    perc.faz_coins = st.faz_coins
    perc.vent = st.vent
    perc.mon_up = st.mon_up
    perc.sys_view = st.sys_view
    perc.cam_id = st.cam_id
    if st.vent_snare is not None:
        perc.vent_snare = st.vent_snare
    perc.left_door, perc.right_door = st.left_door, st.right_door
    perc.front_vent, perc.side_vent = st.front_vent, st.side_vent
    perc.fan = st.fan
    perc.tool = st.tool
    perc.mask = st.mask_target
    perc.office_scroll_x = st.office_scroll_x
    perc.music_box_pct = st.music_box


class MonitorToggleGuard:
    """Show the sim's flip state for the frame or two between a sent monitor toggle and the game's screen starting to move.

    In the sim the monitor is MON_FLIP_UP on the very next frame after ``S``. From then on the game's own state says so
    (``MONITOR``). A press the game ignored is forgotten after ``timeout_s``, one that can't work because the air is out after
    ``airless_s``: every raised frame counts then.
    """

    def __init__(self, timeout_s: float = 0.1, airless_s: float = 0.04) -> None:
        self.timeout_s, self.airless_s = timeout_s, airless_s
        self._target: Optional[bool] = None
        self._t = 0.0
        self._airless = False

    def reset(self) -> None:
        self._target = None

    def sent(self, st: MemoryGameState, now: float, wait_s: float = 0.0) -> None:
        """Call after the controller pressed the monitor toggle based on state ``st``. ``wait_s``: the key is held longer than
        usual, so the game may take that much longer to react."""
        self._target = not st.mon_up
        self._t = now + wait_s
        self._airless = False

    def apply(self, st: MemoryGameState, now: float) -> MemoryGameState:
        if self._target is None or not st.in_night:
            return st
        self._airless = self._airless or (st.mon_up and st.vent <= 0.0 and now > self._t)
        if st.mon_flip is not None or st.mon_up == self._target or (now - self._t) > (self.airless_s if self._airless else self.timeout_s):
            self._target = None
            return st
        st.mon_flip = MON_FLIP_UP if self._target else MON_FLIP_DOWN
        return st


class ControllerStateSync:
    """Re-align the controller's tracked toggles with the game when they drift (dropped/duplicated keys).

    The controller only sends keys on a difference between the policy's wish and its own tracked state.
    If memory disagrees with that tracked state for longer than ``settle_s`` after the controller last
    changed it, the tracked value is replaced by the real one, so the next action re-sends the key.
    The mask needs hardly any waiting: when its gesture ends, a mask that reacted is already moving (``mask_raw`` 1 or 3), and
    one that didn't must be tried again at once (Golden Freddy leaves 65 frames at AI 15; 0.8 s of waiting lost a night to him).
    """

    FIELDS: Tuple[str, ...] = ("left_door", "right_door", "front_vent", "side_vent", "fan", "tool", "mask")
    KEY_FIELDS: Tuple[str, ...] = ("left_door", "right_door", "front_vent", "side_vent", "fan", "tool")

    def __init__(self, settle_s: float = 0.30, mask_settle_s: float = 0.05,
                 fields: Optional[Tuple[str, ...]] = None) -> None:
        self.settle_s = settle_s
        self.mask_settle_s = mask_settle_s
        self.fields = tuple(fields) if fields is not None else self.FIELDS
        self._changed_at: Dict[str, float] = {f: 0.0 for f in self.fields}
        self._before: Dict[str, object] = {}
        self.last_fixed: List[str] = []

    def reset(self) -> None:
        self._changed_at = {f: 0.0 for f in self.fields}

    def before(self, ctrl, st: MemoryGameState, now: float) -> List[str]:
        fixed: List[str] = []
        if st.in_night:
            for f in self.fields:
                if f == "mask":
                    if st.mask_raw not in (0, 2) or st.mon_up:
                        continue
                    mem_v: object = st.mask_target
                    settle = self.mask_settle_s
                else:
                    mem_v = getattr(st, f)
                    settle = self.settle_s
                if getattr(ctrl, f) != mem_v and (now - self._changed_at[f]) > settle:
                    setattr(ctrl, f, mem_v)
                    fixed.append(f)
        self._before = {f: getattr(ctrl, f) for f in self.fields}
        if fixed:
            self.last_fixed = fixed
        return fixed

    def after(self, ctrl, now: float) -> None:
        for f in self.fields:
            if getattr(ctrl, f) != self._before.get(f):
                self._changed_at[f] = now


def coverage_report() -> str:
    return (f"memory-sourced obs dims: {len(MEMORY_OBS_INDICES)}/{OBS_DIM} "
            f"(+ view gating of {len(_GATED)} monitor dims); rest from vision/audio")
