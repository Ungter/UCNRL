"""Canonical 1280x720 Clickteam Fusion 2.5 UCN UI coordinates with JSON calibration override."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

BASE_W = 1280
BASE_H = 720
GAME_TO_BASE = BASE_W / 1920.0  # the game draws at 1920x1080
OFFICE_MAX_SCROLL = 395       # Measured horizontal pan range (1675px panorama - 1280px viewport)
ENNARD_ANCHOR_WORLD_X = 865   # Ennard+hazard template X when scroll_x == 0 (panned full left)
DEFAULT_CALIB_PATH = Path("F:/UCNRL/bridge_calibration.json")
ENNARD_ANCHOR_PATH = Path("F:/UCNRL/calibration_frames/ennard_anchor.png")
CAM7_BABY_TPL_PATH = Path("F:/UCNRL/calibration_frames/cam7_baby_tpl.png")
TF_MAP_TPL_PATH = Path("F:/UCNRL/calibration_frames/tf_map_tpl.png")
FAZCOIN_TPL_PATH = Path("F:/UCNRL/calibration_frames/fazcoin_tpl.png")
MUTE_CALL_TPL_PATH = Path("F:/UCNRL/calibration_frames/mute_call_tpl.png")
SPRINGTRAP_TPL_PATH = Path("F:/UCNRL/calibration_frames/springtrap_face_tpl.png")
DC_ICON_TPL_PATH = Path("F:/UCNRL/calibration_frames/dc_icon_tpl.png")
SHOCK_TPL_PATH = Path("F:/UCNRL/calibration_frames/shock_tpl.png")
PAY5_TPL_PATH = Path("F:/UCNRL/calibration_frames/pay5_tpl.png")
GUITAR_TPL_PATH = Path("F:/UCNRL/calibration_frames/guitar_tpl.png")
SKIP_BTN_TPL_PATH = Path("F:/UCNRL/calibration_frames/skip_btn_tpl.png")  # El Chip SKIP button (same on every ad)
FREDDLE_TPL_PATHS = tuple(Path(f"F:/UCNRL/calibration_frames/freddle_{i}_tpl.png") for i in range(3))

# World-space (1675x720 panorama) coordinates for static office props that pan with office_scroll_x.
# Live screen_x = world_x - office_scroll_x.
OFFICE_WORLD_POINTS: Dict[str, Tuple[int, int]] = {
    "WET_FLOOR_L": (336, 600),
    "WET_FLOOR_R": (1405, 600),
    "HELPY": (684, 283),             # Pixel-verified on left desk monitor from helpy.png!
    "SHOCK_BTN": (635, 569),         # Pixel-verified from scrapbb_down.png & scrapbb_up.png!
    "PAY_RF": (1150, 285),           # Pixel-verified from rockstar_fred_depo.png!
    "PARROT": (1050, 255),
}

# Where the pointer can stay, in game px (1920x1080). Nightmarionne shows up in one of four places in the office and kills a
# pointer that lies on him for about a second (#381-#389). Per place (1-4 = "Active 20"'s B; 0 = he isn't visible) a spot
# that is off him at every pan: from his sprites in the exe with their black parts filled in, which explain three quarters of
# the recorded drains and 5-9 % of the other frames. rest: columns that don't turn the view (833..1083, #5-#10); left / right:
# the outermost edge zones; mask: on the mask bar (353..971 x 986..1090), where a short visit on him can't always be avoided.
PARKING: Dict[str, Dict[int, Tuple[int, int]]] = {
    "near": {0: (850, 950)},  # above the mask bar: a flick away from it, but three of his places reach it at some pans
    "rest": {0: (850, 40), 1: (1066, 592), 2: (1066, 40), 3: (850, 40), 4: (850, 950)},
    "left": {0: (12, 60)},
    "right": {0: (1902, 60)},
    "mask": {0: (850, 1030), 1: (946, 1000), 3: (850, 1000), 4: (850, 1066)},
}


@lru_cache(maxsize=1)
def _nightmarionne() -> np.ndarray:
    """[place 1-4, y, x] in quarter game px of the whole office: his sprites, with the black parts inside them, and where 38,000 recorded hits say that he
    reaches a little farther (97 % of the hits lie in it, and 0.3 % of the other loops)."""
    z = np.load(Path(__file__).with_name("nightmarionne.npz"))
    n, h, w = z["shape"]
    return np.unpackbits(z["bits"], axis=2)[:, :, :w].reshape(n, h, w).astype(bool)


def on_nightmarionne(place: int, u, v, scroll_px: float) -> np.ndarray:
    """Which of these pointer positions (1280x720) lie on him while he stands at ``place`` (1-4)."""
    x = (np.asarray(u, float) + scroll_px) / GAME_TO_BASE / 4.0
    y = np.asarray(v, float) / GAME_TO_BASE / 4.0
    m = _nightmarionne()[place - 1]
    return m[np.clip(y, 0, m.shape[0] - 1).astype(int), np.clip(x, 0, m.shape[1] - 1).astype(int)]


def parking_spot(spot: str, scroll_px: float, face: int = 0) -> Tuple[float, float]:
    """Pointer position (1280x720) for a ``PARKING`` spot. While he can't be seen the resting spot is off three of his places."""
    x, y = PARKING[spot].get(face, PARKING[spot][0])
    if spot == "rest" and face == 0 and scroll_px < 100:
        x = 1066  # place 1 reaches up to 850 there
    return x * GAME_TO_BASE, y * GAME_TO_BASE


# Native 1280x720 Clickteam Fusion UCN screen coordinates (u, v) in pixels.
# Calibrated directly against real Steam Ultimate Custom Night 1280x720 captures.
# Can be fine-tuned per display/DPI via F:/UCNRL/bridge_calibration.json (`--calibrate`).
DEFAULT_POINTS_1280x720: Dict[str, Tuple[int, int]] = {
    # Bottom bars (hover to toggle)
    "MON_BAR": (846, 677),           # Bottom-right gray Camera Monitor bar
    "PAN_LEFT": (110, 340),          # Smooth office pan left (safe from (0,0) kill-switch & bottom bars)
    "PAN_RIGHT": (1170, 340),        # Smooth office pan right (safe from edges & bottom bars)
    # Office clickable targets
    "HELPY": (830, 490),             # Helpy sitting on right side of desk
    "WET_FLOOR_L": (165, 612),       # Wet Floor Sign (left door)
    "WET_FLOOR_R": (1115, 612),      # Wet Floor Sign (right door)
    "SHOCK_BTN": (930, 505),         # Scrap Baby controlled shock desk button
    "BONNET_CENTER": (640, 420),     # Bonnet crossing office center
    "PAY_RF": (640, 360),            # Rockstar Freddy coin deposit
    "MUTE_CALL": (105, 52),          # Top-left Mute Call button
    "PARROT": (880, 260),            # Rockstar Foxy's parrot
    # Monitor: 8 Camera buttons (pixel-verified from real Steam UCN 1280x720 map)
    "CAM_1": (755, 603),             # CAM 01 Left Hall
    "CAM_2": (919, 603),             # CAM 02 Right Hall (Plushie stall)
    "CAM_3": (712, 550),             # CAM 03 Lefty's Closet
    "CAM_4": (992, 510),             # CAM 04 Kitchen (Music Box / Chica)
    "CAM_5": (746, 446),             # CAM 05 Pirate Cove (Foxy / Bonnie)
    "CAM_6": (946, 393),             # CAM 06 Funtime Cove (Funtime Foxy / Plushtrap)
    "CAM_7": (852, 336),             # CAM 07 Prize Corner (Death Coin / Plushies)
    "CAM_8": (659, 330),             # CAM 08 Parts & Service (Toy Freddy)
    # Monitor: System tabs & Reset Vent (pixel-verified from real Steam UCN)
    "SYS_CAMS": (977, 105),          # CAM SYSTEM tab
    "SYS_VENTS": (977, 176),         # VENT SYSTEM tab
    "SYS_DUCTS": (977, 247),         # DUCT SYSTEM tab
    "RESET_VENT": (1147, 609),       # RESET VENTILATION button
    # Vent Snares (pixel-verified from real Steam UCN vent_raw.png)
    "VENT_SNARE_0": (367, 431),      # Left / short vent snare node
    "VENT_SNARE_1": (436, 357),      # Top / mid vent snare node
    "VENT_SNARE_2": (499, 432),      # Right / long vent snare node
    # Duct Lure & Duct Doors (pixel-verified from real Steam UCN ducts_raw.png)
    "DUCT_LURE_L": (260, 313),       # Audio Lure left duct pipe junction
    "DUCT_LURE_R": (622, 313),       # Audio Lure right duct pipe junction
    "DUCT_OPEN_L": (220, 563),       # "open left" (#455)
    "DUCT_OPEN_R": (677, 563),       # "open rght" (#456)
    # Camera-specific buttons (CAM 04 fixed; CAM 07/08 updated live by pan templates!)
    "WIND_BOX": (1176, 310),         # CAM 04 Wind Music Box (pixel-verified)
    "CHANGE_MUSIC": (1176, 355),     # CAM 04 Change Music (pixel-verified)
    "TF_DOOR_0": (608, 274),         # CAM 08 Toy Freddy Door 1 (fallback; tracked live!)
    "TF_DOOR_1": (639, 236),         # CAM 08 Toy Freddy Door 2 (fallback; tracked live!)
    "TF_DOOR_2": (681, 277),         # CAM 08 Toy Freddy Door 3 (fallback; tracked live!)
    "BUY_DC": (650, 497),            # CAM 07 Prize Corner Buy Death Coin (fallback; tracked live!)
    "BUY_PLUSH": (650, 497),         # legacy single plushie target (kept for old logs); use the three below
    # CAM 07 shop buttons "buy 1/2/3" (#976-#978): the decompiled frame (frames.json, layer 9) puts the four 128x128
    # buttons (hotspot at the centre) at buy 1 (705, 415), buy 2 (1000, 400), buy 3 (860, 735), buy 4 = Death Coin
    # (1195, 730) in 1920x1080 frame px; scaled by 2/3 their offsets from the Death Coin button are SHOP_OFFSETS, so
    # they follow the live-tracked BUY_DC point (not yet live-validated)
    "BUY_PL_NBONNIE": (323, 287),    # buy 1: Nightmare Bonnie plushie
    "BUY_PL_BABY": (520, 277),       # buy 2: Circus Baby plushie
    "BUY_PL_NMANGLE": (427, 500),    # buy 3: Nightmare Mangle plushie
    "USE_DC": (54, 118),             # Top-left (D) Death Coin icon (pixel-verified from deathcoin.png!)
    "CAM_COIN_CENTER": (440, 380),   # Fallback; tracked live across entire cam via fazcoin_tpl!
    "GUITAR_CENTER": (480, 430),     # Rockstar Bonnie guitar click spot
    "SKIP_AD": (641, 589),           # El Chip ad SKIP button center (pixel-verified: box 590..692 x 567..611 in el_chip.png)
}


# Plushie shop buttons relative to the Death Coin button on CAM 07 (1280x720 px; see BUY_PL_* above)
SHOP_OFFSETS: Dict[str, Tuple[int, int]] = {
    "BUY_PL_NBONNIE": (-327, -210),
    "BUY_PL_BABY": (-130, -220),
    "BUY_PL_NMANGLE": (-223, 3),
}


def load_points(calib_path: Path = DEFAULT_CALIB_PATH) -> Dict[str, Tuple[int, int]]:
    pts = dict(DEFAULT_POINTS_1280x720)
    if calib_path.exists():
        try:
            data = json.loads(calib_path.read_text(encoding="utf-8"))
            for k, v in data.items():
                if isinstance(v, (list, tuple)) and len(v) == 2:
                    pts[k] = (int(v[0]), int(v[1]))
        except Exception:
            pass
    return pts


def save_points(pts: Dict[str, Tuple[int, int]], calib_path: Path = DEFAULT_CALIB_PATH) -> None:
    calib_path.parent.mkdir(parents=True, exist_ok=True)
    calib_path.write_text(json.dumps({k: [int(v[0]), int(v[1])] for k, v in pts.items()}, indent=2), encoding="utf-8")


def game_to_screen(
    u: float,
    v: float,
    content_rect: Tuple[int, int, int, int],
) -> Tuple[int, int]:
    """Map canonical 1280x720 UCN `(u, v)` into Windows desktop pixel `(sx, sy)`."""
    x0, y0, w, h = content_rect
    sx = int(round(x0 + (u / float(BASE_W)) * w))
    sy = int(round(y0 + (v / float(BASE_H)) * h))
    return sx, sy
