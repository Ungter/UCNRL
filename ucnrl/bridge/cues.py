"""Every cue of the policy's observation, read from the game's own variables (event numbers: Steam 1.033 night frame).

Two uses, both for training only; the finished player sees and hears instead:
  * labels for the vision / audio network, from the state records of recorded nights;
  * ``play_mod --state cues``, a player that knows exactly what the simulator would tell it, so recorded nights get long.

``memory_cues`` returns the sims' 148-wide layout, gated by view and pan like ``write_obs_priv_mask``. What the mask and the
camera static hide on top is applied by ``build_obs(mask_blind=, cam_static=)``.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from ucnrl.bridge.ucn_memory import UCNSnapshot
from ucnrl.bridge.ucn_state import GAME_TO_BASE, STATE_ACTIVES, MemoryGameState, on_screen
from ucnrl.sim.constants import (
    BUY_PLUSH_ACTIONS,
    DUCT_LANE,
    DUCT_PROG,
    FOXY_PART_RANGES,
    MACT_CLICK_GUITAR,
    MACT_COLLECT_COINS,
    MACT_USE_DEATH_COIN,
    NUM_ACTION_HEADS,
    OFF_CLICK_BONNET,
    OFF_CLICK_HELPY,
    OFF_CLICK_PARROT,
    OFF_TOGGLE_WET_FLOOR,
    OFF_DISMISS_EL_CHIP,
    OFF_MUTE_PHONE,
    OFF_OMC_CATCH,
    OFF_PAY_ROCKSTAR_FREDDY,
    OFF_SHOCK_SCRAP_BABY,
    OFF_TYPE_LOL,
    PF_SCARE_FRAMES,
    SCROLL_MAX,
    TOTAL_ACTION_LOGITS,
    TOY_BONNIE_BODY,
    TOY_CHICA_BODY,
    WET_SIGN_RANGES,
)

A, B, C, D, E, F, G, K = 0, 1, 2, 3, 4, 5, 6, 10  # alterable values
_FOXY_PARTS = tuple(f"Foxy part {i}" for i in range(1, 6))
# Actives read only for their position or because an event asks whether the object is visible
CUE_DETAIL: Tuple[str, ...] = ("Active 22", "phantom mangle", "Phantom BB") + _FOXY_PARTS
CUE_ACTIVES: Tuple[str, ...] = STATE_ACTIVES + CUE_DETAIL + (
    "figurine", "Toy Bonnie", "Toy Bonnie 2", "W Bonnie", "Active 21", "BB in vent", "JJ in vent", "Fredeyes", "Nightmare eyes",
    "springtrap", "Ennard path", "Molten path", "mangle", "Chica-in", "Phantom Freddy", "PhantomFscare", "PhantomFscare 2",
    "Freddy 4", "JackOChica", "Active 20", "Active 24", "Active 25", "RFreddy", "Rockstar Bonnie", "RockstarChica", "parrot",
    "Active 34", "Active 35", "crate big", "SBaby", "XOR 2", "top jaw", "Active 45", "minreenas", "Stand by", "F coin 2", "Cando", "Dcoin", "buy Dcoin",
    "cschar 3", "cschar 8", "cschar 11", "cschar 20", "cschar 27", "cschar 28", "cschar 29", "cschar 30", "cschar 31", "cschar 32", "cschar 34", "cschar 36", "cschar 38", "cschar 39", "cschar 40", "cschar 45", "cschar 48", "cschar 49",
    "create path objects", "end 2", "Mangle icon", "mangle path", "W Chica icon", "Springtrap icon", "Ennard icon", "Molten icon",
    "green alert", "green alert 2", "pink alert", "brown alert", "brown alert 2",
    "lure", "nose", "pay 5", "mute call", "guitar", "shock panel", "wet floor", "wet floor 2", "buy 1", "buy 2", "buy 3", "buy 4",
)
# Vent map: the icons walk along these paths (dx, dy per step, from objects.json); 0-2 are Mangle's, 2 is also Withered Chica's
# and Springtrap's, 3 Ennard's and Molten Freddy's. Order of the slots 132-136: Mangle, W. Chica, Springtrap, Ennard, Molten.
_VENT_PATHS = (
    ((331, 0), (0, 324), (186, 0), (0, 113)),
    ((243, 1), (0, -177), (479, 0), (-3, 199), (-198, 4), (0, 412)),
    ((244, 0), (1, -180), (662, 4), (-2, 499), (-387, 3), (0, 108)),
    ((243, 0), (0, -177), (474, 0), (0, 194), (-197, 0), (0, 404)),
)
_VENT_ICONS = (("Mangle icon", 8), ("W Chica icon", 31), ("Springtrap icon", 11), ("Ennard icon", 20), ("Molten icon", 27))
# Duct map: 40 crossings ("move node"), top to bottom and left to right as in the sims
_DUCT_NODES = np.array(sorted((y, x) for x, y in (
    (540, 95), (540, 165), (540, 245), (805, 95), (805, 165), (805, 250), (670, 250), (415, 250), (930, 250), (670, 315), (415, 385),
    (415, 465), (550, 470), (675, 465), (810, 465), (930, 465), (675, 390), (930, 320), (930, 395), (415, 320), (415, 540),
    (415, 610), (415, 665), (485, 665), (930, 535), (930, 605), (930, 665), (860, 670), (545, 665), (795, 670), (545, 740),
    (795, 745), (480, 250), (480, 470), (605, 250), (610, 470), (735, 250), (740, 465), (865, 250), (870, 465))), dtype=np.float64)
_DUCT_ICONS = (("green alert", 28), ("green alert 2", 29), ("pink alert", 30), ("brown alert", 48), ("brown alert 2", 45))
# Heard, not seen: Nightmare Fredbear's / Nightmare's laugh, Ballora left / right, Afton, Ennard, Molten Freddy, Music Man, the
# phone call, Chica's pots, the music box running out. XOR and the Toys / Withered Bonnie are both seen and heard.
AUDIO_CUES: Tuple[int, ...] = (69, 70, 71, 72, 73, 75, 76, 95, 102, 103, 104)
VISUAL_CUES: Tuple[int, ...] = tuple(i for i in range(59, 147) if i not in AUDIO_CUES and i not in (92, 93))


def blinded(s: UCNSnapshot) -> bool:
    """A full-screen overlay at least half opaque covers everything but the clock (sims: AD_BLIND)."""
    return (s.alt("Active 34", A) > 0 or s.alt("Active 24", A) > 0 or s.alt("PhantomFscare", A, 255) < 128
            or s.alt("PhantomFscare 2", A, 255) < 128 or s.alt("Active 35", A, 255) < 128)


def vent_progress(dx: float, dy: float, path: int) -> float:
    """How far along its path (0..1) an icon is that sits (dx, dy) from the path's start."""
    x = y = done = 0.0
    best = (1e9, 0.0)
    for sx, sy in _VENT_PATHS[path]:
        n = float(np.hypot(sx, sy))
        t = min(1.0, max(0.0, ((dx - x) * sx + (dy - y) * sy) / (n * n)))
        best = min(best, (float(np.hypot(dx - x - t * sx, dy - y - t * sy)), done + t * n))
        x, y, done = x + sx, y + sy, done + n
    return best[1] / done


def _map_icons(s: UCNSnapshot, st: MemoryGameState, v: np.ndarray) -> None:
    """Slots 132-136 (vent map) and 137-146 (duct map: progress, then side); the maps move with the view (x minus pan)."""
    if not st.mon_ready_up:
        return
    if st.sys_view == 1:
        org, end = s.active("create path objects"), s.active("end 2")
        for i, (name, cid) in enumerate(_VENT_ICONS):
            a = s.active(name)
            if a is None or org is None or s.alt(f"cschar {cid}", D) <= 0 or (i == 3 and a.val(E) <= 0):
                continue
            path = (0, 2, 2, 3, 3)[i]
            if i == 0:
                path = min(2, max(0, int(s.alt("mangle path", A, 1)) - 1))
            at_end = end is not None and abs(a.x - end.x) <= 6 and abs(a.y - end.y) <= 6
            v[132 + i] = 1.0 if at_end else vent_progress(a.x - org.x - 65, a.y - org.y - 60, path)
    elif st.sys_view == 2:
        for i, (name, cid) in enumerate(_DUCT_ICONS):
            a = s.active(name)
            if a is None or s.alt(f"cschar {cid}", D) <= 0 or (a.val(B) <= 0 and a.val(C) <= 0):
                continue
            k = int(np.argmin(np.hypot(_DUCT_NODES[:, 0] - a.y, _DUCT_NODES[:, 1] - (a.x - s.scroll_x))))
            v[137 + i], v[142 + i] = DUCT_PROG[k], DUCT_LANE[k]


def memory_cues(s: UCNSnapshot, st: MemoryGameState) -> np.ndarray:
    """(1, 148) observation base: HUD, controls and slots 59-131 from memory; ``build_obs`` fills the rest and gates the views."""
    o = np.zeros((1, 148), dtype=np.float32)
    v = o[0]
    if not st.in_night:
        return o
    alt, c = s.alt, s.c
    desk, cams, cam = st.mon_ready_down, st.on_cams, st.cam_id + 1
    sc = float(min(max(s.scroll_x, 0), int(SCROLL_MAX)))
    seen = lambda name: (lambda a: a is not None and a.visible)(s.active(name))  # noqa: E731

    # ---- HUD and controls build_obs doesn't read itself ----
    v[11] = min(1.0, max(0.0, (c("power left 3", 60) - 60) / 60.0))  # the temperature, despite its name (#720)
    owned, spent = has_death_coin(s)
    v[15], v[16] = owned, spent
    v[26] = c("flashlight on?") == 1
    v[27] = c("wet floor side")
    lure = s.active("lure")
    if lure is not None and lure.y > 0:  # above the picture until it is placed; two crossings are clicked (#465)
        v[28], v[29] = lure.x - s.scroll_x > 670, 1.0
    v[30] = c("duct open", 1) == 1  # 1 = left open, so the right one is closed
    v[31], v[32] = alt("BB in vent", C) > 0, alt("JJ in vent", C) > 0  # light / doors disabled (#206-#210)
    v[33] = alt("Active 25", B) > 0  # monitor locked by Old Man Consequences
    v[34] = alt("figurine", K) > 0  # Bonnie's camera scramble (#1088-#1091)

    # ---- Office (59-110); build_obs blanks the purely visual ones while the monitor is up ----
    if desk:
        v[59] = alt("figurine", A) == 2  # 1 Bonnie, 2 Foxy (#1084-#1085)
        shown = [i + 1 for i, name in enumerate(_FOXY_PARTS) if seen(name) and on_screen(*FOXY_PART_RANGES[i], sc)]
        v[60] = max(shown, default=0) / 5.0  # #1103-#1107
        v[66] = alt("Active 21", E) > 0  # Golden Freddy (#163-#168)
        v[67], v[68] = alt("BB in vent", B) > 0, alt("JJ in vent", B) > 0  # #191
        v[74] = alt("springtrap", A, 255) < 128  # fades in over 13 frames (#558)
        v[79] = min(1.0, max(0.0, (255 - alt("Phantom Freddy", A, 255)) / 255.0))
        v[86] = min(1.0, max(0.0, (255 - alt("Active 20", A, 255)) / 255.0))  # Nightmarionne
        v[87] = alt("Active 28", C) == 1
        v[89] = seen("Active 22")  # Helpy
        v[91] = alt("Rockstar Bonnie", B) > 0
        v[94] = bool(s.actives.get("parrot"))
        baby = alt("SBaby", A)
        v[99], v[100] = 1 <= baby < 7, 3 <= baby < 7  # 7 = already shocked away (#1014-#1020)
        bonnet = s.active("Active 45")
        v[108] = bonnet is not None and bonnet.val(A) == 0
    for slot, name, (b0, b1) in ((61, "Toy Bonnie", TOY_BONNIE_BODY), (63, "Toy Bonnie 2", TOY_CHICA_BODY)):  # they slide in from the sides
        toy = s.active(name)
        here = toy is not None and toy.val(A) == 1 and on_screen(toy.x + b0, toy.x + b1, 1.0, float(s.scroll_x))
        v[slot], v[slot + 1] = here, here and toy.val(C) > 250
    v[65] = alt("W Bonnie", B) > 0  # counts up while he is there (#825)
    v[69], v[70] = alt("Fredeyes", A) > 0, alt("Nightmare eyes", A) > 0
    side, vol = c("Ballora location"), min(1.0, c("Ballora volume") / 170.0)
    v[71], v[72] = vol * (side == 1), vol * (side == 2)
    v[73] = alt("cschar 32", F) > 0  # Afton's vent bang (#1003-#1007)
    v[75] = alt("cschar 20", D) > 0 and not s.actives.get("Ennard path")  # at the vent opening (#546, #553)
    v[76] = alt("cschar 27", D) > 0 and not s.actives.get("Molten path")
    v[77], v[78] = alt("mangle", A) == 1, alt("Chica-in", A) == 1
    v[80] = st.mon_ready_up and seen("phantom mangle")
    v[81] = alt("phantom mangle", C) > 0
    v[82] = cams and seen("Phantom BB")
    v[83] = alt("PhantomFscare 2", A, 255) < 128
    if cams and cam in (1, 2):
        v[85] = min(1.0, max(0.0, alt("JackOChica", A) / 500.0))
    v[88] = alt("Active 25", A) > 0  # Old Man Consequences' fishing minigame
    v[90] = alt("RFreddy", A) == 2
    irritation = alt("cschar 34", C)  # Music Man (#395-#397)
    v[95] = 1.0 if irritation >= 8000 else (0.67 if irritation >= 6500 else (0.33 if irritation >= 5000 else 0.0))
    v[96] = alt("Active 34", A) > 0
    v[97] = alt("cschar 36", E) > 0  # Funtime Chica's visit
    v[98] = alt("crate big", A) > 0
    v[101] = alt("cschar 40", E) > 0  # MUTE CALL is on screen (#742)
    v[102] = c("play call") > 0
    v[103] = alt("cschar 3", D) > 0 and c("chica location") == 0  # her pots and pans
    v[104] = alt("cschar 38", D) > 0 and c("music box timer", 100) <= 0
    v[105] = alt("XOR 2", A) > 0
    v[106] = c("RXQ") == 4  # Shadow Bonnie's darkness (#1242-#1243)
    jaw = s.active("top jaw")
    v[107] = min(1.0, max(0.0, (710 + jaw.y) / 710.0)) if c("NChica") == 1 and jaw is not None else 0.0
    v[109] = alt("minreenas", A) == 2
    v[110] = 1 <= alt("Stand by", F) < 4  # Lolbit waits for L-O-L (#1331-#1333)

    # ---- Cameras (111-131) ----
    if cams:
        if cam == 1:
            v[111] = min(1.0, alt("Freddy 4", B) / 500.0)
            v[112] = alt("RockstarChica", B) == 1
        elif cam == 2:
            v[113] = alt("RockstarChica", B) == 2
        elif cam == 3:
            v[115] = min(1.0, alt("cschar 39", E) / 1800.0)  # Lefty
        elif cam == 5:
            v[117] = min(4, alt("figurine", G)) / 10.0 if alt("figurine", A) == 2 else 0.0
        elif cam == 6:
            v[118] = c("FF showtime") / 6.0 if alt("cschar 49", D) > 0 else 0.0
            v[119], v[120] = c("Plushtrap") == 1, c("Plushtrap") >= 2
        elif cam == 8:
            stage = c("Toy Freddy stage")
            v[123] = stage == 1
            for i in range(3):
                v[126 + i] = c("hugs location") == i + 1
                v[129 + i] = c("freddy door closed") == i + 1
        v[121] = len(_coins_in_view(s)) / 11.0
        v[122] = {1: 1, 2: 2, 3: 6, 4: 8}.get(alt("Rockstar Bonnie", A)) == cam  # the guitar's camera (#909-#916)
        v[124] = alt("Cando", A) == cam
    _map_icons(s, st, v)
    if blinded(s):
        keep = list(AUDIO_CUES) + [61, 63, 65, 77, 81, 83, 96, 97, 101]
        hidden = np.ones(148, dtype=bool)
        hidden[keep] = False
        hidden[:59] = False
        v[hidden] = 0.0
    return o


def nightmarionne_place(s: UCNSnapshot) -> int:
    """1-4: where he stands, once he has faded in far enough to be seen; 0 otherwise."""
    b = max(1, int(s.alt("Active 20", B, 5)))
    return b if b <= 4 and s.alt("Active 20", A, 255) < 240 else 0


class Curse:
    """Bonnie's curse (#1088-#1092): whoever looks at CAM 05 while his figurine stands on the desk loses every camera picture for 300 + 20 x AI loops. The
    simulator tells the network so (slot 34); without game memory it follows from what the desk showed last. All 20 curses in 29 recorded nights were known
    that way. From AI 41 on the first raises come before the eyes have made out the figurine, so nothing is said before loop 600 there.
    There the screen is hardly down between two raises, and whose figurine it is stays a guess. But a real one makes a sound 11 loops after it has begun (#1090), known to the ears within
    45 on 11 of 13 and never without a curse: without it the curse is taken back. 25 recorded nights above 40: 9,200 loops of made up curses -> 900, of missed ones 1,300 -> 2,900."""

    COVERS = 50  # loops until the static comes
    SILENT = 55  # loops after which the sound would have been heard

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.began, self.until, self.sure = -1, -1, False

    def update(self, loop: int, on_cam5: bool, foxy: float, ai: int, sound: Optional[bool] = None) -> Tuple[bool, bool]:
        """``foxy``: how likely the figurine is his (PublicMemory.foxy_p); ``sound``: the ears have its sound, None without ears -> (cursed, static covers the cameras)."""
        if loop >= self.until and on_cam5 and foxy < 0.5 and (ai <= 40 or loop >= 600):
            self.began, self.until, self.sure = loop, loop + 300 + 20 * ai, False
        if sound and loop < self.until:
            self.sure = True
        if sound is False and ai > 40 and not self.sure and self.SILENT < loop - self.began < self.SILENT + 60:
            self.until = min(self.until, loop)
        cursed = loop < self.until
        return cursed, cursed and loop - self.began > self.COVERS


class Unheard:
    """When Bonnet may be there without having been heard: on 4 of 60 visits another sound had his channel, and each of them ended the night (183.6 s in session 108; 243.6, 183.6 and
    128.6 s in session 109), while whoever is told of him has always sent him away. He comes on a 5 s tick (loop 300 k + 243), again 3,900 loops behind the visit before at the earliest,
    and from then on in every second tick on average (41 visits at 20). So on up to four such ticks he is said to be there once his voice is overdue, and the network clicks."""

    TICK, EVERY, AGAIN, SAY, TRIES = 243, 300, 3880, (32, 66), 4

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.came, self.tried = None, 0  # tick of his last visit; ticks since he was due again on which nobody heard him

    def update(self, loop: int, heard: bool) -> bool:
        since = (loop - self.TICK) % self.EVERY
        tick = loop - since
        if heard:
            if since < 200:
                self.came, self.tried = tick, 0
            return False
        if self.came is None or tick - self.came < self.AGAIN or tick == self.came:
            return False
        if since == self.SAY[1] + 1:
            self.tried += 1
            if self.tried >= self.TRIES:  # he must have come and gone
                self.came, self.tried = tick - self.EVERY, 0
        return self.SAY[0] <= since <= self.SAY[1]


class Jaws:
    """How far Nightmare Chica's jaws have closed (slot 107), counted: she comes 1,261 loops behind XOR, who comes in loop 662 or a multiple of 600 later, closes them by 1 px a loop and
    opens them by 4 while the air conditioner runs, death at 710, gone below 0 (#1284-#1287). Within 6 px on 23 recorded nights. The eyes told her on half of the loops while the
    office was dark, else hardly ever: she was let go two loops before she was gone, came back unseen and ended a night (79.1 s, session 107)."""

    FIRST, EVERY, COMES = 662, 600, 1261
    SPARE = 8  # px of more air conditioning than needed. (The count was exact to the loop on all 41 recorded nights at 20. With 60 the network let go when she was gone, at -5 to -45,
    # and she was believed in for the rest of the night: 3,800 to 7,200 loops told wrongly on 6 of 21 nights, a quarter of them cooled, sessions 108 to 110)

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.px, self.loop, self.gone = None, 0, False

    def update(self, loop: int, xor: int, cooled: bool) -> float:
        """``xor``: the loop in which he was heard; ``cooled``: the air conditioner is on -> 0 (not there) to 1 (death), what the desk and the mask hide left in."""
        comes = self.FIRST + max(0, (xor - self.FIRST) // self.EVERY) * self.EVERY + self.COMES
        if loop < comes:
            return 0.0
        if self.px is None:
            self.px, self.loop = 0.0, comes - 1
        n, self.loop = max(0, loop - self.loop), loop
        if not self.gone:
            self.px += -4.0 * n if cooled else n
            self.gone = self.px < -self.SPARE
        return 0.0 if self.gone else min(1.0, max(0.005, self.px / 710.0))


class Averted:
    """Phantom Freddy scares when his clock has run out, which public memory counts to the loop: 207 of 210 times in the nights of sessions 97 to 106. The other three times light fell on him in that
    very loop. Then he goes on coming nearer while the memory has him gone for 15 s: the next scare came unawares, and Ennard with it, through the open front vent (10.8 s at 70, session 102).
    A real scare hides him from its first loop on, so whoever still sees him then was wrong. But the count can be a tick (15 loops) early as well: he is seen until the scare that comes after all.
    Looking from the 4th loop to the 12th took that for light, gave him 60 to 180 loops too many, and every later scare of the night came that much too soon: 4 of 28 nights, sessions 107 to 110.
    Withered Chica got into the open front vent at one of them (90.0 s, session 108)."""

    FROM, UNTIL = 22, 28  # loops behind the counted scare in which he has to be seen
    NEARER = 0.05  # the eyes have him so much farther away than he is when he is close; early costs nothing, late a night

    def __init__(self) -> None:
        self.looks = 0

    def reset(self) -> None:
        self.looks = 0

    def update(self, mem, seen: float) -> str:
        """``mem``: PublicMemory of one row, put right in place; ``seen``: how near he is as the eyes have it (slot 79). -> what was changed."""
        ago = PF_SCARE_FRAMES - int(mem.pf_js[0])
        if not self.FROM <= ago <= self.UNTIL:
            self.looks = 0
            return ""
        self.looks = self.looks + 1 if seen > 0.4 else -99
        if ago < self.UNTIL or self.looks < self.UNTIL - self.FROM - 1:
            return ""
        mem.pf[0], mem.pf_js[0] = max(1, round(255.0 * (1.0 - seen - self.NEARER))), 0
        return "Phantom Freddy did not scare, he is still there"


class Stays:
    """Golden Freddy goes with the next raise, and public memory counts him away with it. But he only takes notice of it when the screen has been down for a loop before (#165 to #167: F), and an S
    that the game reads in the very loop in which the screen lands leaves him none: he sat there in plain sight, told of by the eyes, and the network, which goes by its memory where he comes
    with every raise, did nothing until he jumped (20.7 s at 50 and 90.0 s at 40, session 113). With him put back into the memory it raises, or puts on the mask, at once (both nights replayed)."""

    EVERY = 39  # from this level on he comes with every raise (#162, #163). Below, the memory can't know, in training neither, and the network goes by the eyes
    LOOKS = 3  # steps in a row in which the eyes have him on the open desk

    def __init__(self) -> None:
        self.looks = 0

    def reset(self) -> None:
        self.looks = 0

    def update(self, mem, seen: bool) -> str:
        """``mem``: PublicMemory of one row, put right in place; ``seen``: the eyes see him, the screen is down and the mask isn't on its way. -> what was changed."""
        self.looks = self.looks + 1 if seen else 0
        if self.looks < self.LOOKS or bool(mem.gf[0]) or int(mem.ai[0]) < self.EVERY:
            return ""
        mem.gf[0] = True
        return "Golden Freddy is still there"


def has_death_coin(s: UCNSnapshot) -> Tuple[bool, bool]:
    """(owned, already spent) from the coin icon and the shop item (#1137-#1162)."""
    icon = s.alt("Dcoin", A)  # it comes with the next event after the one that takes the coins: a reading between the two showed neither (2 of 4 nights)
    owned = icon == 1 or (icon == 0 and s.alt("buy Dcoin", A) > 0)
    return owned, (not owned) and s.alt("Dcoin", A) > 1


def _coins_in_view(s: UCNSnapshot) -> List[Tuple[float, float]]:
    """Coins on the screen, in game px: the camera pans, and a coin beyond its edge can't be seen or picked up (every try for
    one sent the pointer to the middle of the screen for nothing)."""
    at = [(float(a.x - s.scroll_x), float(a.y)) for a in s.actives.get("F coin 2", ()) if a.val(A) == 1]
    return [(x, y) for x, y in at if 10.0 <= x <= 1910.0]


def memory_mask(s: UCNSnapshot, st: MemoryGameState, cues: np.ndarray) -> np.ndarray:
    """(1, TOTAL_ACTION_LOGITS) base mask for ``build_mask``: by-sight clicks are offered when their target is there."""
    m = np.ones((1, TOTAL_ACTION_LOGITS), dtype=bool)
    v, off, mon = cues[0], 20, 33
    assert NUM_ACTION_HEADS == 10
    for act, there in ((OFF_CLICK_HELPY, v[89]), (OFF_SHOCK_SCRAP_BABY, v[99]), (OFF_OMC_CATCH, v[88]), (OFF_DISMISS_EL_CHIP, v[96]),
                       (OFF_TYPE_LOL, v[110]), (OFF_CLICK_BONNET, v[108]), (OFF_PAY_ROCKSTAR_FREDDY, v[90] and st.faz_coins >= 5),
                       (OFF_MUTE_PHONE, v[101]), (OFF_CLICK_PARROT, False)):
        m[0, off + act] = bool(there)
    # Nightmarionne's places 1 and 3 lie on the wet floor sign (as in the sims): clicking it while he stands there killed 4 of 12 nights
    m[0, off + OFF_TOGGLE_WET_FLOOR] = nightmarionne_place(s) != (3 if st.wet_side else 1)
    # JJ switches the doors off, Withered Chica blocks the front vent (not known behind the mask): closing is not offered, as in the sims
    m[0, 1:8:2] = not v[32]
    # (she only gets in through an open one: whoever has it shut and sees her is wrong. The eyes did so for two loops of a raise now and then, the only choice left was
    # to open the vent, and Ennard ended the night: 45, session 99, and by the look of it 5 and 45, session 97)
    m[0, 5] = m[0, 5] and not (v[78] and st.mask_raw == 0 and not st.front_vent)
    m[0, mon + MACT_COLLECT_COINS] = v[121] > 0
    m[0, mon + MACT_CLICK_GUITAR] = v[122] > 0 and "GUITAR_CENTER" in memory_targets(s, st)
    m[0, mon + MACT_USE_DEATH_COIN] = has_death_coin(s)[0]
    for a in BUY_PLUSH_ACTIONS:
        m[0, mon + a] = False  # build_mask decides from the shop items
    return m


# Click target -> (object, offset from its position to the middle of the button in game px). Screen x = object x minus pan for
# every layer: the game itself moves the objects of slower layers along (23 clicks aimed with their parallax all missed
# Bonnet). She walks 10 px a frame to the left and a click takes about three frames.
_TARGETS: Dict[str, Tuple[str, int, int]] = {
    "HELPY": ("Active 22", 2, -2), "SHOCK_BTN": ("shock panel", 0, 0), "BONNET_CENTER": ("nose", -25, 4),
    "PAY_RF": ("pay 5", 72, 20), "MUTE_CALL": ("mute call", 0, 0), "GUITAR_CENTER": ("guitar", 125, 300),
    "BUY_DC": ("buy 4", 4, 4), "BUY_PL_NBONNIE": ("buy 1", 4, 4), "BUY_PL_BABY": ("buy 2", 4, 4), "BUY_PL_NMANGLE": ("buy 3", 4, 4),
}


def memory_targets(s: UCNSnapshot, st: MemoryGameState) -> Dict[str, Tuple[int, int]]:
    """Click targets in 1280x720 screen pixels, only those that are there and inside the picture right now."""
    out: Dict[str, Tuple[int, int]] = {}
    helpy, bonnet = s.active("Active 22"), s.active("Active 45")
    gone = {"HELPY": helpy is None or not helpy.visible, "SHOCK_BTN": not 1 <= s.alt("SBaby", A) < 7,
            "BONNET_CENTER": bonnet is None or bonnet.val(A) != 0, "PAY_RF": s.alt("RFreddy", A) != 2,
            "MUTE_CALL": s.alt("cschar 40", E) <= 0}

    def put(key: str, x: float, y: float) -> None:
        u, w = int(round(x * GAME_TO_BASE)), int(round(y * GAME_TO_BASE))
        if 4 <= u <= 1275 and 4 <= w <= 715:
            out[key] = (u, w)

    for key, (name, dx, dy) in _TARGETS.items():
        a = s.active(name)
        if a is not None and not gone.get(key, False):
            put(key, a.x + dx - s.scroll_x, a.y + dy)
    coins = _coins_in_view(s)
    if coins:
        put("CAM_COIN_CENTER", *coins[0])
    sign = s.active("wet floor 2" if int(s.c("wet floor side", 0)) == 0 else "wet floor")
    if sign is not None:
        out["WET_FLOOR_AT"] = (int(sign.x), int(sign.y))  # in the office's own game px (controller: the last correction)
        # The part of the sign that is on the screen: with its middle beyond the edge only 17 % of 234 clicks worked (81 % otherwise)
        lo, hi = WET_SIGN_RANGES[int(s.c("wet floor side", 0)) and 1]
        # On its way there and between its two clicks the pointer turns the view, 40 px a loop: aimed at the middle, the second click fell beside the sign, and 6 of 10 of
        # these double clicks did nothing (72 up to AI 40, sessions 97 to 104). From 0 to 80 px ahead of the middle all of them worked
        ahead = min(90.0, s.scroll_x) if sign.x < 960 else -min(90.0, SCROLL_MAX - s.scroll_x)
        x = sign.x - s.scroll_x + ahead
        a, b = max(lo - s.scroll_x + ahead, 0.0) + 10.0, min(hi - s.scroll_x + ahead, 1920.0) - 10.0
        if min(hi - s.scroll_x, 1920.0) - max(lo - s.scroll_x, 0.0) >= 20.0:
            put("WET_FLOOR_LIVE", min(max(x, a), b), sign.y + (0 if a <= x <= b else 30))  # it is widest at the bottom
    return out


def snapshot_labels(s: UCNSnapshot, st: Optional[MemoryGameState] = None, mask_blind: bool = True, cam_static: bool = True) -> np.ndarray:
    """(148,) observation a perfect pair of eyes and ears would report for this moment."""
    from ucnrl.bridge.ucn_state import build_obs, decode_state

    st = decode_state(s) if st is None else st
    return build_obs(st, memory_cues(s, st), mask_blind=mask_blind, cam_static=cam_static)[0]
