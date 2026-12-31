"""Constants, character roster, camera/tool/action definitions, and difficulty presets for UCN."""

from __future__ import annotations

from typing import Dict, List, Tuple

# Native Clickteam Fusion 2.5 simulation timing
FPS: int = 60
HOUR_SECONDS: int = 45
HOUR_FRAMES: int = FPS * HOUR_SECONDS  # 2,700 frames per in-game hour
NIGHT_HOURS: int = 6
NIGHT_SECONDS: int = HOUR_SECONDS * NIGHT_HOURS  # 270 seconds (4m 30s)
NIGHT_FRAMES: int = FPS * NIGHT_SECONDS  # 16,200 frames

# 50 selectable animatronics (exact UCN menu order: 5 rows x 10 cols)
CHAR_FREDDY = 0
CHAR_BONNIE = 1
CHAR_CHICA = 2
CHAR_FOXY = 3
CHAR_TOY_FREDDY = 4
CHAR_TOY_BONNIE = 5
CHAR_TOY_CHICA = 6
CHAR_MANGLE = 7
CHAR_BB = 8
CHAR_JJ = 9

CHAR_WITHERED_CHICA = 10
CHAR_WITHERED_BONNIE = 11
CHAR_MARIONETTE = 12
CHAR_GOLDEN_FREDDY = 13
CHAR_SPRINGTRAP = 14
CHAR_PHANTOM_MANGLE = 15
CHAR_PHANTOM_FREDDY = 16
CHAR_PHANTOM_BB = 17
CHAR_NIGHTMARE_FREDDY = 18
CHAR_NIGHTMARE_BONNIE = 19

CHAR_NIGHTMARE_FREDBEAR = 20
CHAR_NIGHTMARE = 21
CHAR_JACK_O_CHICA = 22
CHAR_NIGHTMARE_MANGLE = 23
CHAR_NIGHTMARIONNE = 24
CHAR_NIGHTMARE_BB = 25
CHAR_OMC = 26
CHAR_CIRCUS_BABY = 27
CHAR_BALLORA = 28
CHAR_FUNTIME_FOXY = 29

CHAR_ENNARD = 30
CHAR_TRASH_GANG = 31
CHAR_HELPY = 32
CHAR_HAPPY_FROG = 33
CHAR_MR_HIPPO = 34
CHAR_PIGPATCH = 35
CHAR_NEDD_BEAR = 36
CHAR_ORVILLE = 37
CHAR_ROCKSTAR_FREDDY = 38
CHAR_ROCKSTAR_BONNIE = 39

CHAR_ROCKSTAR_CHICA = 40
CHAR_ROCKSTAR_FOXY = 41
CHAR_MUSIC_MAN = 42
CHAR_EL_CHIP = 43
CHAR_FUNTIME_CHICA = 44
CHAR_MOLTEN_FREDDY = 45
CHAR_SCRAP_BABY = 46
CHAR_AFTON = 47
CHAR_LEFTY = 48
CHAR_PHONE_GUY = 49

NUM_MAIN_CHARS = 50

# 6 secret characters spawned by XOR / Dee Dee
CHAR_RXQ = 50
CHAR_PLUSHTRAP = 51
CHAR_NIGHTMARE_CHICA = 52
CHAR_BONNET = 53
CHAR_MINIREENAS = 54
CHAR_LOLBIT = 55

NUM_TOTAL_CHARS = 56
DEATH_NONE = -1
FOXY_RISK, FOXY_STAY = -2, 0.9  # SimConfig.foxy_soft: this frame Foxy would have killed on 1 of 10 nights; the share that lives on
DEATH_POWER_OUT = 56  # Fallback if power runs out and Freddy/power-out timer finishes

CHAR_NAMES: Tuple[str, ...] = (
    "Freddy Fazbear",
    "Bonnie",
    "Chica",
    "Foxy",
    "Toy Freddy",
    "Toy Bonnie",
    "Toy Chica",
    "Mangle",
    "BB",
    "JJ",
    "Withered Chica",
    "Withered Bonnie",
    "Marionette",
    "Golden Freddy",
    "Springtrap",
    "Phantom Mangle",
    "Phantom Freddy",
    "Phantom BB",
    "Nightmare Freddy",
    "Nightmare Bonnie",
    "Nightmare Fredbear",
    "Nightmare",
    "Jack-O-Chica",
    "Nightmare Mangle",
    "Nightmarionne",
    "Nightmare BB",
    "OMC",
    "Circus Baby",
    "Ballora",
    "Funtime Foxy",
    "Ennard",
    "Trash and the Gang",
    "Helpy",
    "Happy Frog",
    "Mr. Hippo",
    "Pigpatch",
    "Nedd Bear",
    "Orville Elephant",
    "Rockstar Freddy",
    "Rockstar Bonnie",
    "Rockstar Chica",
    "Rockstar Foxy",
    "Music Man",
    "El Chip",
    "Funtime Chica",
    "Molten Freddy",
    "Scrap Baby",
    "Afton",
    "Lefty",
    "Phone Guy",
    "RXQFSFASXC",
    "Plushtrap",
    "Nightmare Chica",
    "Bonnet",
    "Minireenas 2",
    "Lolbit",
    "Power Out",
)

# Monitor states
MON_DOWN = 0
MON_FLIP_UP = 1
MON_UP = 2
MON_FLIP_DOWN = 3

# Monitor sub-systems
SYS_CAMS = 0
SYS_VENTS = 1
SYS_DUCTS = 2

# Cameras (0-indexed: 0..7 correspond to CAM 01..08)
CAM_01_LEFT_HALL = 0
CAM_02_RIGHT_HALL = 1
CAM_03_LEFTY = 2
CAM_04_KITCHEN = 3
CAM_05_PIRATE_COVE = 4
CAM_06_FUNTIME_COVE = 5
CAM_07_PRIZE_CORNER = 6
CAM_08_TOY_FREDDY = 7
NUM_CAMS = 8

# Tools (mutually exclusive 1-of-6)
TOOL_NONE = 0
TOOL_POWER_GEN = 1
TOOL_SILENT_VENT = 2
TOOL_HEATER = 3
TOOL_POWER_AC = 4
TOOL_GMB = 5
NUM_TOOLS = 6

# Office look / click action head (13 discrete choices)
OFF_NOOP = 0
OFF_LOOK_LEFT = 1       # Look left (speeds up Toy Chica mask removal, cursor left-safe)
OFF_LOOK_RIGHT = 2      # Look right (speeds up Toy Bonnie mask removal)
OFF_CLICK_HELPY = 3     # Click Helpy on desk
OFF_TOGGLE_WET_FLOOR = 4  # Double-click wet floor sign (L <-> R)
OFF_SHOCK_SCRAP_BABY = 5  # Controlled shock (-1% power)
OFF_OMC_CATCH = 6       # Press C to catch OMC's fish
OFF_DISMISS_EL_CHIP = 7  # Press Enter / skip El Chip ad
OFF_TYPE_LOL = 8        # Type L-O-L for Lolbit
OFF_CLICK_BONNET = 9    # Click Bonnet's nose
OFF_PAY_ROCKSTAR_FREDDY = 10  # Deposit 5 Faz-Coins
OFF_MUTE_PHONE = 11     # Click Mute Call button
OFF_CLICK_PARROT = 12   # Click Rockstar Foxy's parrot
NUM_OFFICE_ACTIONS = 13

# Office pan (decompiled #2-#10, #24/#25; layer XCoeff read from the Steam exe). Mirrored in cuda_sim.cu.
# The 2500-px office is seen through a 1920-px window; scroll = "Active 2".X - 960 in [0, 580]. The look actions hold
# the cursor in the outermost edge zone (10 + 15 + 15 px/frame). Panning waits for the night's fade-in and stops while
# the screen is up. An object at layer x-range [x0, x1) with parallax k is drawn at screen [x0 - k*scroll, x1 - k*scroll)
# (layer XCoeff: L0 1, L1 0.6, L2 0.8; "ScrollingIndependant" objects 0).
VIEW_W = 1920.0
SCROLL_MAX = 580.0
HELPY_FROM = 100.0  # the pan from which on Helpy is in the picture
PAN_SPEED = 40.0
PAN_LOCK_FRAMES = 52
OBS_PAN_IDX = 147
OFFV_MIN_FRAC = 0.2  # a cue with less of its sprite width on screen is not perceived (same rule as the Minireenas)
PAN_CENTRE_RANGE = (145.0, 435.0)  # Minireena measurement bins: centre, else panned
NO_PAN = -10000.0
# (obs slot, layer x0, layer x1, parallax k), sorted by slot; several ranges per slot = visible if any is
OFFICE_VIS_RANGES: Tuple[Tuple[int, float, float, float], ...] = ((67, 2295.0, 2570.0, 1.0), (68, 2294.0, 2640.0, 1.0), (69, 245.0, 365.0, 1.0), (70, 2100.0, 2220.0, 1.0))
# Static cues that a pan can hide (docs/pan_audit): BB / JJ in the side vent, Nightmare Fredbear's eyes (left door),
# Nightmare's eyes (right door). Every other office sprite stays on screen at every pan or is audio / a screen overlay.
# Per office action: click target (layer x0, x1, k); (NO_PAN, NO_PAN, 0) = not tied to the pan
OFFICE_CLICK_RANGES: Tuple[Tuple[float, float, float], ...] = (
    (NO_PAN, NO_PAN, 0.0), (NO_PAN, NO_PAN, 0.0), (NO_PAN, NO_PAN, 0.0),
    (962.0, 1076.0, 1.0),  # Helpy (default setting; settings 1-3 sit at 967 / 975 / 581, all visible at every pan)
    (NO_PAN, NO_PAN, 0.0),  # wet floor: the current sign, handled in the sims (WET_SIGN_RANGES)
    (890.0, 1017.0, 0.8),  # Scrap Baby shock panel
    (NO_PAN, NO_PAN, 0.0), (NO_PAN, NO_PAN, 0.0), (NO_PAN, NO_PAN, 0.0),  # OMC (C), El Chip (Enter), Lolbit (L-O-L)
    (NO_PAN, NO_PAN, 0.0),  # Bonnet's nose moves: handled in the sims
    (1625.0, 1769.0, 1.0),  # Rockstar Freddy "pay 5"
    (NO_PAN, NO_PAN, 0.0), (NO_PAN, NO_PAN, 0.0),  # mute call (HUD), parrot (masked out)
)

# Freddy's mask covers the screen except two eyeholes (14 % of it, screen px x 396-903 / 1038-1541, y 318-707; measured on
# recorded nights, 2026-12-22). With ``SimConfig.mask_blind`` a cue shows only where at least OFFV_MIN_FRAC of its sprite
# falls inside them. Never through the mask, at any pan: figurine (59), Foxy's office parts (60), BB / JJ in the side vent
# (67, 68), Nightmare Fredbear's and Nightmare's eyes (69, 70), Springtrap's face (74), Withered Chica in the front vent (78),
# Bonnet (108; but he plays his music when he comes, #1309, and stays until his nose is pressed). Cues that are also heard (Toys, Withered Bonnie, Mangle), full-screen ones and the HUD are unaffected.
MASK_HIDDEN_OBS: Tuple[int, ...] = (59, 60, 67, 68, 74, 78)  # not 69 / 70: those two arrive with a laugh on their side
MASK_JAWS_MIN = 0.45  # Nightmare Chica's jaws (107) are above the eyeholes until they have come this far down
# Clickteam's "Every N seconds" is a countdown that only runs while the conditions listed above it in its event hold; otherwise
# it waits, and it never restarts (proved on the music box's drops in 57 recorded nights). Events that start with "Every" share the
# night's clock; these have their own: name -> (frames, how many). The CUDA sim's list with event numbers: EveryEvent.
EVERY_EVENTS: Dict[str, Tuple[int, int]] = {
    "vent_up": (60, 1), "vent_down": (60, 1), "power": (30, 1), "freddy": (60, 1), "fig_up": (120, 1), "fig_down": (120, 1),
    "snare": (30, 3), "snare_wc": (30, 1), "vent_door": (30, 4), "mangle": (60, 1), "wchica": (60, 1), "bbjj": (30, 2),
    "box": (30, 1), "gmb": (60, 1), "wind": (18, 1), "puppet": (60, 1), "pf": (15, 1), "pf_hot": (3, 1), "nfb": (30, 2),
    "joc": (60, 1), "nm": (60, 1), "omc": (300, 1), "ballora": (30, 2), "crate": (180, 1), "duct_heat": (6, 1),
    "duct_return": (1800, 5), "duct_kill": (30, 5), "rchica": (600, 1), "xor": (600, 1), "bonnet": (300, 1), "lolbit": (300, 1),
}

# (obs slot, scroll from, scroll to): visible through the mask only at these pans: Golden Freddy, standing Nightmare BB, Helpy
MASK_VIS_SCROLL: Tuple[Tuple[int, float, float], ...] = ((66, 0.0, 460.0), (87, 40.0, 580.0), (89, 100.0, 580.0))
# Per Freddle spot (FREDDLE_X0 order): two scroll ranges at which it shows through the mask; the last three never do
MASK_FREDDLE_SCROLL: Tuple[Tuple[float, float, float, float], ...] = (
    (0.0, 140.0, 230.0, 580.0), (0.0, 510.0, 1.0, 0.0), (1.0, 0.0, 1.0, 0.0), (1.0, 0.0, 1.0, 0.0), (1.0, 0.0, 1.0, 0.0))

# Camera static (object "static", layer 10, over every camera, vent and duct view; #102-#111, #374-#376, #661): its alpha
# coefficient is set to 50 by a raise or a map click and 100 by a tab click, then clears by 10 a frame (0 = opaque, 255 =
# clear). Ballora's approach holds it at 0 (#902); a new plushie threat, Rockstar Bonnie and Freddy's moves set it below 0.
# With ``SimConfig.cam_static`` a view can be read once the static is at most half opaque, the rule the sims use for every
# other overlay: 8 frames after a map click. Coins and the HUD are drawn over it.
STATIC_CLEAR = 128
STATIC_MAP, STATIC_TAB, STATIC_STEP = 50, 100, 10  # a map click or a finished raise, a tab click, cleared per frame
STATIC_THREAT, STATIC_RBONNIE, STATIC_FREDDY, STATIC_FREDDY_BLOCK = -100, -50, -100, -200
# Every camera / vent / duct reading but the coins, the music box dial (both drawn over the static) and the view flag; 85 =
# Jack-O-Chica on CAM 01 / 02
STATIC_HIDDEN_OBS: Tuple[int, ...] = (85,) + tuple(i for i in range(111, 147) if i not in (116, 121, 125))
STATIC_CURSE_FRAME = 50  # Bonnie's curse keeps every view covered from the frame after this one until it ends (#1089-#1092)

# El Chip's ad (decompiled night frame #748-#757, object "Active 34" on layer 15 of 16) covers the whole screen for
# 300 frames: office, monitor feeds and HUD gauges vanish; only the clock and top-layer flashes stay visible.
# Obs slots a player cannot perceive under it (vision threats + every camera/vent/duct-gated slot from
# OBS_CAM_GATED_START on). Audio cues are kept. Mirrored in cuda_sim.cu (write_obs_priv_mask).
OBS_CAM_GATED_START = 111
EL_CHIP_AD_BLIND_OBS: Tuple[int, ...] = (
    59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 74, 79, 80, 81, 82, 84, 85, 86, 87, 88,
    89, 90, 91, 92, 93, 94, 99, 100, 101, 106, 107, 108, 110,
)
# Office clicks the ad leaves reachable (the shock panel is explicitly gated on the ad's SKIP being hidden, #1018/#1019).
EL_CHIP_AD_OFFICE_ACTIONS: Tuple[int, ...] = (OFF_NOOP, OFF_LOOK_LEFT, OFF_LOOK_RIGHT, OFF_DISMISS_EL_CHIP)

# Monitor / Camera action head (34 discrete choices). Every click needs its UI on screen: camera buttons only on the
# camera system (#661), snares on the vent system (#374-#376), duct buttons on the duct system (#644-#645).
MACT_NOOP = 0
MACT_TOGGLE_MON = 1      # S key: flip monitor up or down
MACT_ZERO_FLIP = 2       # During the flip-up: S so that it ends in the flip-down (SimConfig.early_clicks 3); otherwise masked
                         # (#93/#97 ignore presses mid-flip); a short raise is two timed MACT_TOGGLE_MON presses
MACT_RESET_VENT = 3      # Click Reset Ventilation (while MON_UP)
MACT_CAM_1 = 4           # Switch to SYS_CAMS + CAM 01 (Left Hall)
MACT_CAM_2 = 5           # CAM 02 (Right Hall - Plushie cam-stall)
MACT_CAM_3 = 6           # CAM 03 (Lefty)
MACT_CAM_4 = 7           # CAM 04 (Kitchen / Music Box / Chica)
MACT_CAM_5 = 8           # CAM 05 (Pirate Cove - Foxy / Bonnie)
MACT_CAM_6 = 9           # CAM 06 (Funtime Cove - Funtime Foxy / Plushtrap)
MACT_CAM_7 = 10          # CAM 07 (Prize Corner - Death Coin / Plushies)
MACT_CAM_8 = 11          # CAM 08 (Toy Freddy's Room)
MACT_SYS_VENTS = 12      # Switch to Vents system view
MACT_SYS_DUCTS = 13      # Switch to Ducts system view
MACT_VENT_SNARE_0 = 14   # Set vent snare on short path (0)
MACT_VENT_SNARE_1 = 15   # Set vent snare on mid path (1)
MACT_VENT_SNARE_2 = 16   # Set vent snare on long path (2)
MACT_DUCT_LURE_L = 17    # Place audio lure on Left duct
MACT_DUCT_LURE_R = 18    # Place audio lure on Right duct
MACT_DUCT_CLOSE_L = 19   # Close Left duct door (opens Right)
MACT_DUCT_CLOSE_R = 20   # Close Right duct door (opens Left)
MACT_WIND_MUSIC_BOX = 21 # Hold Wind Music Box on CAM 04
MACT_CHANGE_MUSIC = 22   # Click Change Music on CAM 04 (calms Chica)
MACT_TF_DOOR_0 = 23      # Close Toy Freddy door 0 (CAM 08)
MACT_TF_DOOR_1 = 24      # Close Toy Freddy door 1 (CAM 08)
MACT_TF_DOOR_2 = 25      # Close Toy Freddy door 2 (CAM 08)
MACT_COLLECT_COINS = 26  # Hover one visible Faz-Coin on the camera screen (#975; each coin is its own mouse target)
MACT_BUY_DEATH_COIN = 27 # Buy Death Coin on CAM 07 (10 Faz-Coins)
MACT_USE_DEATH_COIN = 28 # Use Death Coin on current valid target
MACT_CLICK_GUITAR = 29   # Click Rockstar Bonnie's guitar on current cam
MACT_BUY_PLUSH_NBONNIE = 30  # CAM 07 shop button "buy 1": Nightmare Bonnie plushie (#976)
MACT_BUY_PLUSH_BABY = 31     # "buy 2": Circus Baby plushie (#977)
MACT_BUY_PLUSH_NMANGLE = 32  # "buy 3": Nightmare Mangle plushie (#978)
MACT_SYS_CAMS = 33       # Switch back to the camera system (cameras tab)
MACT_BUY_PLUSHIE = MACT_BUY_PLUSH_NBONNIE  # legacy name
NUM_MONITOR_ACTIONS = 34
# Shop button per plushie, in the sims' plushie order (PLUSH_CHARS: N.Bonnie, N.Mangle, Circus Baby)
BUY_PLUSH_ACTIONS: Tuple[int, ...] = (MACT_BUY_PLUSH_NBONNIE, MACT_BUY_PLUSH_NMANGLE, MACT_BUY_PLUSH_BABY)
COIN_SPOTS = 11          # "F coin 2" instances (#660: each rolls Random(20), visible at 1)
COIN_ROLL = 20
XOR_CUE_FRAMES = 400     # XOR's sprite / sound onset window (#1294-#1308)
CLOCK_TICK_FRAMES = 6    # the HUD clock shows tenths: phase features are quantized to 0.1 s
PRIV_PLUSH_IDX = 276     # three priv slots in the sims' plushie order: -1 bought, otherwise the grace left (1 = 20 s)
PRIV_PT_IDX = 300        # priv slot: Plushtrap state (-1 banished, >0 active); used by the training temperature gate

# Factored Multi-Discrete action heads:
# [left_door(2), right_door(2), front_vent(2), side_vent(2),
#  fan(2), tool(6), mask(2), flashlight(2), office_action(13), monitor_action(31)]
ACTION_HEAD_DIMS: Tuple[int, ...] = (
    2,  # 0: left_door (0=open, 1=closed)
    2,  # 1: right_door
    2,  # 2: front_vent
    2,  # 3: side_vent
    2,  # 4: fan
    NUM_TOOLS,           # 5: tool (0..5)
    2,  # 6: mask
    2,  # 7: flashlight
    NUM_OFFICE_ACTIONS,  # 8: office_action
    NUM_MONITOR_ACTIONS, # 9: monitor_action
)
NUM_ACTION_HEADS = len(ACTION_HEAD_DIMS)
TOTAL_ACTION_LOGITS = sum(ACTION_HEAD_DIMS)

# Policy-level commitment ("hold") heads (ucnrl/sim/action_hold.py), appended after the simulator's 10 heads; the
# simulator never sees them. Choosing N > 0 freezes a head for the next N decisions: the monitor head on NOOP (view and
# screen state kept), the fan head on the state chosen with the hold. Option 0 = no hold (full 60 Hz control).
HOLD_MON_FRAMES: Tuple[int, ...] = (0, 30, 105, 300)
HOLD_FAN_FRAMES: Tuple[int, ...] = (0, 60, 300, 900)
HOLD_HEAD_DIMS: Tuple[int, ...] = (len(HOLD_MON_FRAMES), len(HOLD_FAN_FRAMES))
HOLD_ACTION_HEAD_DIMS: Tuple[int, ...] = ACTION_HEAD_DIMS + HOLD_HEAD_DIMS
HOLD_NUM_ACTION_HEADS = len(HOLD_ACTION_HEAD_DIMS)
HOLD_TOTAL_ACTION_LOGITS = sum(HOLD_ACTION_HEAD_DIMS)
HOLD_OBS_DIM = 2  # remaining monitor-hold and fan-hold frames, appended to the actor's observations

# Simulated mouse model, recorded with every held-out test: 1 = a new UI target clicked at once (after the input delay)
# and only the next click waited mouse_travel_frames (until ~2026-12-13 06:30 ET); 2 = glide first, the click lands when
# the glide ends (the bridge's behaviour). Scores under different models are not comparable.
MOUSE_MODEL = 2
# Observation model, recorded with every held-out test: 1 = obs 114 "a plushie is active" on CAM 02; 2 = obs 114 = the
# current plushie threat / 3 as CAM 02 shows it (#681-#684, from 2026-12-13 12:07 ET). Not comparable across models.
OBS_MODEL = 2

# Valid Death Coin camera/office targets
DEATH_COIN_CAM_TARGETS: Dict[int, int] = {
    CAM_03_LEFTY: CHAR_LEFTY,
    CAM_04_KITCHEN: CHAR_MARIONETTE,
    CAM_05_PIRATE_COVE: CHAR_BONNIE,  # Also disables Foxy if not yet left cove!
    CAM_06_FUNTIME_COVE: CHAR_FUNTIME_FOXY,
    CAM_08_TOY_FREDDY: CHAR_TOY_FREDDY,
}

# Vent system indices (for batched (N, 5) vent crawler tensor)
VENT_CHARS: Tuple[int, ...] = (
    CHAR_MANGLE,
    CHAR_WITHERED_CHICA,
    CHAR_SPRINGTRAP,
    CHAR_ENNARD,
    CHAR_MOLTEN_FREDDY,
)
# Decompiled vent path movements (tools/ucn_decomp, docs/DECOMP_SIM_AUDIT.md): path length / 7.5 px per speed-unit-second.
# Paths 0..2 = Mangle's three paths (2 also W.Chica & Springtrap), 3 = Ennard & Molten Freddy. Mirrored in cuda_sim.cu.
VENT_PATH_LENGTHS: Tuple[float, ...] = (127.2, 227.7333, 277.3333, 225.2)
VENT_NSEG: Tuple[int, ...] = (4, 6, 6, 6)
# Cumulative node positions per path; every node resets the crawler's speed to VENT_CORNER_RESET_SPEEDS
VENT_SEG_ENDS: Tuple[Tuple[float, ...], ...] = (
    (44.1333, 87.3333, 112.1333, 127.2, 127.2, 127.2),
    (32.4, 56.0, 119.8667, 146.4, 172.8, 227.7333),
    (32.5333, 56.5333, 144.8, 211.3333, 262.9333, 277.3333),
    (32.4, 56.0, 119.2, 145.0667, 171.3333, 225.2),
)
VENT_DEFAULT_PATHS: Tuple[int, ...] = (0, 2, 2, 3, 3)  # Mangle's path is re-rolled (0..2) on reset and every bonk
VENT_START_SPEEDS: Tuple[int, ...] = (3, 6, 5, 1, 8)
VENT_CORNER_RESET_SPEEDS: Tuple[int, ...] = (1, 1, 1, 5, 5)
VENT_SNARE_AFFECTED: Tuple[bool, ...] = (True, True, False, False, False)

# Monitor / mask / tool-key / door animation timings (decompiled; mirrored in cuda_sim.cu)
ALONE_FRAMES: int = 3  # from this frame of the flip-up on S can be given without a click (SimConfig.fall_acts; the S that raises the screen comes up to two late)
AHEAD_FRAMES: int = 8  # of the flip-down in which the next S can be given (SimConfig.fall_acts; an S meant for the raised screen comes up to two frames late)
MON_FLIP_FRAMES: int = 13     # "Active 15" anims 12/13: 11 frames @ speed 90 -> ceil(12.2) (#93-#109)
PF_FORCE_OFFSET: int = 18     # Phantom Freddy vent force fires at pf_js_t == PF_SCARE_FRAMES - 18 (alpha == 40)
MASK_ANIM_FRAMES: int = 10    # "mask" anims 14/12 (#606-#610): off or on for 9 loops in 95 % of 2,929 live flips
TOOL_KEY_COOLDOWN: int = 10   # "RFreddy".AltVal[H] = 10 on every tool key (#119-#132, #1052)
DOOR_CLOSE_FRAMES: Tuple[int, ...] = (22, 22, 14, 12)  # left door, right door, front vent, side vent (#31-#67)
DOOR_OPEN_FRAMES: Tuple[int, ...] = (24, 24, 14, 12)
PF_SCARE_FRAMES: int = 64     # PhantomFscare alpha 0 -> 128 at +2/frame
PBB_SCARE_FRAMES: int = 89    # PhantomFscare 2 alpha -50 -> 128 at +2/frame
PBB_HIDE_FRAMES: int = 152    # ... and until it is back at 255 (#736) Phantom BB can't come again: the next raise is free of him
HELPY_HORN_FRAMES: int = 100  # #173 airhorn
FTC_BLIND_FRAMES: int = 127   # Funtime Chica: her pose fades in 43 frames, the white flash behind it ("Active 35", +1/frame, #820) in 127

# Dee Dee's 22 roster slots (night-frame events #1196-#1217); slots 23..28 = RXQ, Plushtrap, N.Chica, Bonnet,
# Minireenas, Lolbit
DEEDEE_CHARS: Tuple[int, ...] = (0, 3, 4, 5, 6, 7, 8, 9, 18, 22, 20, 11, 28, 39, 31, 24, 37, 47, 13, 42, 41, 12)
DEEDEE_SLOTS: int = 28
DEEDEE_INTERVAL_FRAMES: int = 2700

# Duct system indices (for batched (N, 5) Mediocre Melodies tensor)
DUCT_CHARS: Tuple[int, ...] = (
    CHAR_HAPPY_FROG,
    CHAR_MR_HIPPO,
    CHAR_PIGPATCH,
    CHAR_NEDD_BEAR,
    CHAR_ORVILLE,
)
# Exact movement opportunity intervals in frames (at 60 FPS): 1.00s, 0.95s, 0.90s, 0.85s, 0.80s
DUCT_INTERVAL_FRAMES: Tuple[int, ...] = (60, 57, 54, 51, 48)
DUCT_LURE_FOOL_PROB: Tuple[float, ...] = (1.0, 1.0, 1.0, 0.5, 0.1)
DUCT_LURE_PCT: Tuple[int, ...] = (100, 100, 100, 50, 10)  # Rand(100) < pct
DUCT_SHOW_FRAMES: Tuple[int, ...] = (50, 50, 50, 30, 50)  # "B": viewing frames an icon stays drawn after a move
# Duct map: 40 "move node" objects. A roll moves the icon to a random node overlapping its 100x130 range box
# (own node included). CSR adjacency; exits are the two bottom nodes; lure L/R sit at the lower side corners.
DUCT_N: int = 40
DUCT_EXIT_L: int = 38
DUCT_EXIT_R: int = 39
DUCT_START_L: int = 0
DUCT_START_R: int = 1
DUCT_RETURN: int = 8
DUCT_LURE_L: int = 19  # lure L/R sit on the middle-row side intersections (the lure holds whatever its box reaches)
DUCT_LURE_R: int = 24
DUCT_START_NODES: Tuple[int, ...] = (0, 1, 0, 1, 1)  # Frog/Pigpatch left, Hippo/Nedd/Orville right
DUCT_OFF: Tuple[int, ...] = (
    0, 3, 5, 10, 15, 18, 22, 27, 32, 37, 42, 45, 50, 54, 61, 67, 73, 77, 82, 87, 91,
    95, 99, 102, 108, 113, 118, 121, 124, 130, 136, 140, 144, 147, 152, 155, 158, 161, 166, 169, 172,
)
DUCT_ADJ: Tuple[int, ...] = (
    0, 2, 4, 1, 3, 0, 2, 4, 6, 7, 1, 3, 9, 10, 11, 4, 6, 7, 5, 6, 14, 16, 4, 5, 6, 14, 16, 4, 7, 8, 13, 17, 7, 8, 9,
    13, 17, 8, 9, 10, 13, 17, 9, 10, 11, 10, 11, 12, 15, 18, 11, 12, 15, 18, 7, 8, 9, 13, 17, 20, 21, 5, 6, 14, 16,
    19, 25, 11, 12, 15, 18, 23, 24, 14, 16, 19, 25, 13, 17, 20, 21, 27, 15, 18, 23, 24, 28, 19, 25, 29, 31, 17, 20,
    21, 27, 17, 20, 21, 22, 21, 22, 23, 18, 22, 23, 24, 28, 30, 18, 23, 24, 28, 30, 19, 25, 26, 29, 31, 25, 26, 27,
    20, 26, 27, 23, 24, 28, 30, 35, 37, 19, 25, 29, 31, 32, 33, 28, 30, 35, 37, 29, 31, 32, 33, 31, 32, 33, 31, 32,
    33, 34, 38, 33, 34, 38, 30, 35, 37, 36, 37, 39, 30, 35, 36, 37, 39, 33, 34, 38, 36, 37, 39,
)
DUCT_LURE_OK: Tuple[Tuple[int, ...], ...] = (
    (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
)
DUCT_PROG: Tuple[float, ...] = (
    0.0, 0.0, 0.1077, 0.1077, 0.2308, 0.2385, 0.2385, 0.2385, 0.2385, 0.2385, 0.2385, 0.2385, 0.2385, 0.3385,
    0.3462, 0.3462, 0.4462, 0.4538, 0.4615, 0.5692, 0.5692, 0.5692, 0.5692, 0.5692, 0.5692, 0.5769, 0.5769,
    0.5769, 0.6769, 0.6846, 0.7846, 0.7923, 0.8769, 0.8769, 0.8769, 0.8769, 0.8846, 0.8846, 0.9923, 1.0,
)
DUCT_LANE: Tuple[int, ...] = (
    0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0, 1,
)

# Plushie trio indices (for batched (N, 3) plushie tensor)
PLUSH_CHARS: Tuple[int, ...] = (
    CHAR_NIGHTMARE_BONNIE,
    CHAR_NIGHTMARE_MANGLE,
    CHAR_CIRCUS_BABY,
)

# Rockstar Bonnie guitar spawn cameras
GUITAR_CAMS: Tuple[int, ...] = (
    CAM_01_LEFT_HALL,
    CAM_02_RIGHT_HALL,
    CAM_06_FUNTIME_COVE,
    CAM_08_TOY_FREDDY,
)

# Curriculum stage rosters (ordered from core office fundamentals -> full 50/20 -> 50/70+)
# Stage 0: Core office, doors, mask, flashlight, ventilation, power/temp
STAGE_0_CHARS: List[int] = [
    CHAR_FREDDY, CHAR_TOY_BONNIE, CHAR_TOY_CHICA, CHAR_BB, CHAR_JJ,
    CHAR_GOLDEN_FREDDY, CHAR_PHANTOM_FREDDY, CHAR_NIGHTMARE_FREDDY,
    CHAR_NIGHTMARE_FREDBEAR, CHAR_NIGHTMARE, CHAR_BALLORA, CHAR_HELPY,
    CHAR_EL_CHIP, CHAR_FUNTIME_CHICA, CHAR_PHONE_GUY,
]
# Stage 1: Add vents, ducts, GMB/music/temp/noise management (35 chars)
STAGE_1_CHARS: List[int] = STAGE_0_CHARS + [
    CHAR_CHICA, CHAR_MARIONETTE, CHAR_MANGLE, CHAR_WITHERED_CHICA, CHAR_SPRINGTRAP,
    CHAR_ENNARD, CHAR_MOLTEN_FREDDY, CHAR_HAPPY_FROG, CHAR_MR_HIPPO, CHAR_PIGPATCH,
    CHAR_JACK_O_CHICA, CHAR_MUSIC_MAN, CHAR_LEFTY, CHAR_ROCKSTAR_FREDDY,
    CHAR_ROCKSTAR_CHICA, CHAR_ROCKSTAR_FOXY, CHAR_TRASH_GANG, CHAR_AFTON,
    CHAR_NIGHTMARIONNE, CHAR_NIGHTMARE_BB,
]
# Stage 2: Add high-skill camera/timing chars (45 chars — excludes Foxy/Toy Freddy/Funtime Foxy/Nedd/Orville)
STAGE_2_CHARS: List[int] = STAGE_1_CHARS + [
    CHAR_BONNIE, CHAR_WITHERED_BONNIE, CHAR_PHANTOM_MANGLE, CHAR_PHANTOM_BB,
    CHAR_NIGHTMARE_BONNIE, CHAR_NIGHTMARE_MANGLE, CHAR_CIRCUS_BABY,
    CHAR_OMC, CHAR_ROCKSTAR_BONNIE, CHAR_SCRAP_BABY,
]
# Stage 3: Full 50 roster (+ Foxy, Toy Freddy, Funtime Foxy, Nedd Bear, Orville) + XOR!
ALL_50_CHARS: List[int] = list(range(NUM_MAIN_CHARS))

# Moving / multi-part office cues (docs/pan_audit; opaque sprite columns from the exe). Mirrored in cuda_sim.cu.
FOXY_PART_RANGES: Tuple[Tuple[float, float, float], ...] = (  # (x0, x1, k), drawn from stage 4, 5, 6, 7, 8 (#5915-#5939)
    (275.0, 675.0, 1.0), (190.0, 519.0, 1.0), (1980.0, 2235.0, 1.0), (2030.0, 2317.0, 1.0), (965.0, 1399.0, 0.8),
)
FREDDLE_X0: Tuple[float, ...] = (1050.0, 1420.0, 830.0, 370.0, 1905.0)  # L0, 200 wide, in spawn order
TOY_K = 0.8                                # both Toys and Bonnet are on layer 2
TOY_BONNIE_X = (2500.0, 1100.0, 7.0)       # start, stop, px per frame (slides left, #621)
TOY_CHICA_X = (0.0, 1400.0, 7.0)           # slides right (#622)
TOY_BONNIE_BODY = (54.0, 800.0)            # opaque columns relative to its x
TOY_BONNIE_LOOK = (124.0, 560.0)           # opaque columns inside the look target's rows
TOY_CHICA_BODY = (-902.0, -64.0)
TOY_CHICA_LOOK = (-762.0, -134.0)
LOOK_TARGET_SCREEN = (782.0, 1142.0)       # screen-fixed "look target" (#624/#626 add +1 / +2 while it overlaps)
# Pans (from, to) at which Nightmarionne's places 1-3 reach the mask bar, and the pointer's rest just above it at (850, 950);
# place 4 reaches neither (from the pointer and his fading in sessions 10-17)
NM_BAR_PANS = {1: (0.0, 130.0), 2: (100.0, 1e9), 3: (360.0, 1e9)}
NM_NEAR_PANS = {1: (0.0, 180.0), 2: (150.0, 1e9), 3: (435.0, 1e9)}
# Old Man Consequences' fish in his box: from, to, the target, how far from it C still catches, and the frames of one way there and back. It swims all night long, seen or
# not, and began at the right end: every night it is at the same place in the same frame (13 recorded nights, 1 px off on average, 5 at most after 270 s; 2026-12-30)
OMC_FISH = (106, 358, 244, 39, 100.7655)


def omc_fish_x(loop):
    """Where the fish is in the game's loop ``loop`` (the sims' frame + 1): a number, an array or a tensor."""
    lo, hi, _, _, turn = OMC_FISH
    return lo + (hi - lo) * 2.0 / turn * abs(loop % turn - 0.5 * turn)
# Click targets that Nightmarionne covers at his places 1-4: one bit for every 20 px of pan (from his sprites, bridge/nightmarionne.npz; Reset Ventilation
# only where no part of its wide button is free). And the share of a flick's frames in which it crosses him, going around him where it can
NM_COVERS = {
    200 + MACT_RESET_VENT: (0x0, 0x0, 0x7FF, 0x0),
    200 + MACT_CAM_2: (0x0, 0xF, 0x3FFFFFFF, 0x3C0),
    200 + MACT_CAM_5: (0x0, 0x1FF, 0x3C000000, 0x3FFFFF80),
    200 + MACT_CAM_6: (0x0, 0x0, 0x3FFFC00, 0x1FFF),
    200 + MACT_CAM_7: (0x0, 0x1, 0x3FFF8000, 0x3FFFF),
    200 + MACT_BUY_DEATH_COIN: (0x0, 0x1FFFF, 0x20000000, 0x3FFFC000),
    200 + MACT_USE_DEATH_COIN: (0x3FC00000, 0x0, 0x0, 0x0),
    100 + OFF_CLICK_HELPY: (0x0, 0x3FFFFFFF, 0x0, 0x0),
}
NM_CROSSES = 3  # of 10
# In a night's first seconds nobody needs the mask, a raise follows every 28 frames, and at every other resting spot he stands on one night in six: there the
# pointer rests at the right edge (coords.PARKING), which none of his places covers. That turns the view all the way to the right (SimConfig.fall_acts; from AI 41 on: below it
# has to stay where the light finds a standing Nightmare BB and misses one who lies)
# Later it rests there, too, or from SAFE_PAN on, without turning the view, on the one spot of the office that no place of his covers (world x, y in game px)
SAFE_PAN, SAFE_WORLD = 430.0, (1492, 264)
NM_RIGHT_ABOVE = 0  # the pointer does that at AI levels above this one. (Up to 2026-12-28: 40. With the view in the middle, at pans of 220 to 360, every spot where the
# pointer can rest is covered by one of his places, and he ended five of seven live nights at 10 to 40)
OPENING_LOOPS = 310  # until Old Man Consequences' first lock: then the view goes back
NM_SEEN_FRAMES = 8  # the player's eyes find him so many frames after he has begun to show; so long the pointer stays on him
NM_AWAY_FRAMES = 60                         # it stays away from there until a second after he has faded
NBB_HIT_STAND = 254.0                      # scroll >= this: the fixed light target meets a standing NBB (#407)
NBB_HIT_LIE = ((337.0, 372.0), (385.0, 580.0))  # ... a slumped NBB (#411)
BONNET_X = (2694.0, 10.0)                  # spawn x, px per frame leftwards (#1309-#1311)
BONNET_BODY = (-250.0, 450.0)
BONNET_NOSE = (-28.0, 136.0)
BONNET_KILL_FRAMES = 265                   # body overlaps "Bonnet trigger" [-341, -199) once x < 51 (#1316)
WET_SIGN_RANGES: Tuple[Tuple[float, float], ...] = ((475.0, 601.0), (1850.0, 1975.0))  # L0 signs, side 0 / 1
