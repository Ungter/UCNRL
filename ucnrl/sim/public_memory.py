"""Causal memory features built only from the actor's own observations and commands (docs/FOXY_PLATEAU.md §4).

The same tracker must run on the public cue stream in simulation, validation and Steam: it reads the 148 actor
observations and the monitor-head command the policy issued, never critic-only state. Appended after obs 147 as
`MEM_DIM` extra actor inputs (the critic's privileged layout is unchanged).

    0  seen Plushtrap on CAM 06 this night (obs 119)       6  figurine never credibly seen this night
    1  seen his scared-off pose (obs 120)                   7  age of the last credible figurine sighting (/30 s)
    2  CAM 02 shown (screen up) after seeing obs 120        8  time since the screen last started lowering (/30 s)
    3  steps with Plushtrap shown on CAM 06 (/101, capped)    9  1 - (2/3)^k, k = rolls since that drop (priming belief):
    4  last credible figurine: Foxy (obs 59 = 1)               one per 2 s fully up (#1080), one per 2 s fully down (#1081)
    5  last credible figurine: Bonnie (obs 59 = 0)         10  time since the last Reset Ventilation command (/50 s)
                                                            11  time since the warning last cleared (/50 s)
  v3 adds:
   12  XOR's arrival seen this night (obs 105)             13  time since XOR arrived (/30 s; Plushtrap comes 14 s
                                                               after him, #1265), 0 before
  v4 (glide-then-click actuator): 10 counts only Reset Ventilation clicks that took effect (controller state
  `landed`: the click landed on a raised, powered monitor), not commands; ~94 % of commands never land under the glide
  model and v3 told the actor each one reset the vent. Adds
   14  the pointer is still gliding (controller state `busy`: a click is pending)
  v5 (obs model 2: CAM 02 keeps showing a threat after it is bought, #682) adds what the player sees when buying, the
  item leaving the shelf (#970-#972) and the coins dropping, as three latches in BUY_PLUSH_ACTIONS' order:
   15  Nightmare Bonnie plushie bought    16  Nightmare Mangle plushie bought    17  Circus Baby plushie bought
  (a shop click that took effect, controller state `landed`, in a step where the coin count fell)
  v6 adds
   18  probability that Foxy's figurine is on the desk: 1 or 0 after a credible look, 1/2 at the start; every lowering swaps the
       owner with the odds in 9, so it blurs while the Minireenas or the mask hide the desk
    v7 (any AI level; docs/UNLOCKED_GAME.md) adds what a player of the harder modes counts along. The critic gets these too.
     19  AI level of the night / 77 (the player set it)
     20  the music box as counted: -(AI // 10 + 1) per half second without the Global Music Box, +5 per second with it
     21  frames the monitor stays locked after Old Man Consequences got away (300 + 10 x AI in all), /1100    22  ... the last 60
     23  frames of the 5 s that he leaves the monitor free, /300                                             24  ... the last 60
     25  frames the screen has been down, /120    26  ... the first 12
     27  frames since the screen was last up (a zero-loop raise doesn't count), /300    28  frames it has been up, /60
     29, 30  frames to the next half and whole second
     31- the same for the 5, 10, 13, 14, 15, 20, 29, 30, 35 and 45 s ticks on which most characters roll: /period, the last 60, the last 12
    v8 (AI 50 and up; below that these visits are a matter of luck) adds who is waiting after the last raise, as counted from the player's own keys:
     61  Golden Freddy waits    62  Nightmare BB stands    63  Helpy sits there    64  this raise will turn around before the screen is up
     65, 66  frames the screen has been rising / falling, /13
     67  frames to Phantom Freddy's next scare without light, /1000    68  ... the last 60    69  ... the last 20    70  frames left of his scare, /64
     71  frames since Phantom BB's scare, /152 (until then he can't come again)    72  ... until it has faded, /89
     73  Toy Bonnie or Toy Chica is here, also while an ad or a scare hides them
     74  frames since the left door sent Freddy back, /600    75  frames it has been shut, /66
    v9 counts the windows, the times in which Old Man Consequences leaves the monitor free. The air lasts for two of them, so it is renewed in every second one, and
    in which ones changes from one AI level to the next (the 11th is the last at 65 to 75, the 10th at 76). Without this the network carried what is right at 76
    over to 70 and forgot CAM 02 there: 16 of 100 nights died of a plushie at 65 s, the script lost one:
     76  the window it is, or the next one while the monitor is locked, /13    77  windows to go until the last one that brings air, /13
     78  this one brings air    79  ... and so does the second one, with the coin chain
    v10 is for one network at all levels, which has less practice at each. It counts what the script goes by and the network kept losing: at 70 Toy Chica ended a third of
    its nights at 56 s, at 76 Toy Bonnie four in ten at 225 s, at 25 a plushie three in ten behind 65 s:
     80  frames since Toy Bonnie or Toy Chica came, /310    81  how much of his time behind the mask is done, /200
     82  while another camera than CAM 02 is on the screen: frames to 64 s, /600, when it has to be CAM 02 (0 with CAM 02)    83  it is, and 64 s are over
     84  frames for which this camera has been shown, /12    85  frames for which the desk has been in clear view, /36    86  Nightmare BB was seen and not lit since
     87  frames for which the left door and both vents have been shut, /12

    v11 (AI 30 to 49) is about Old Man Consequences' fish and the front vent:
     88  C may catch him now, seen or not
    v12 is about the times for a raise. The script's air at 41 to 49 comes at four moments of the night (agents/windows.py), and the network, which reads the night's time from
    one number between 0 and 1, went on raising the screen at the old ones after 100 updates (45: 21 % of the nights instead of 74):
     89  the air is due by that plan and hasn't been renewed    90  frames until the next of the four, /300    91  ... the last 60
       92  an S now brings the screen up at a good moment between two half seconds, and not on a five-second tick
      v13 is about the levels up to 40, most of all 20 with XOR. The script goes by these, and at 20 the network missed its presses and raised the screen for itself above all where they matter:
       93  Toy Freddy has lost his game (from then on he kills on every half second with the screen up, 1 in 10: raises go between two of them)    94  how much of his time is gone since Mr.
           Hugs was seen behind a shut door    95  the desk has been in clear view for 40 frames    96, 97, 98  frames since the left door, the right one and the front vent were let go, /24
       99  Plushtrap has yet to be watched tonight (20 only)    100  ... now    101  an S now brings the screen up at a good moment for a stay on the cameras (92 is for short raises)

      v14 is about whose figurine stands on the desk, which 18 is wrong about on a fifth of the loops at 20: it takes a desk in clear view without Foxy's for Bonnie's at once, though the eyes
      need up to 38 frames to make it out, and it doesn't know the script's count. (Toy Freddy's clock is 93 and 94.)
       102  the odds that it is Foxy's, by what the eyes reported and how long they took    103  the script's guess: the lowering that is sure to turn it over does, a sight of Foxy's says so at once,
           Bonnie's after 36 frames of clear desk    104, 105  frames of lowered screen since that last sure turn, /120, /600    106  the next lowering is one    107  frames since the last clear sight, /600

Missing evidence is not completion: 3 counts one per step where Plushtrap was visibly on CAM 06 (a lower bound on the
game's watch count, also with frame skip); 4/5 update only on a credible desk view (screen down, no Phantom BB jumpscare,
El Chip ad, Funtime Chica visit or Minireenas; from v5 on also not from behind the mask). Known gap: the Phantom Freddy / Helpy horn / Funtime Chica flash
blinds have no public obs slot, so a desk view under them reads as Bonnie's figurine; so do rows with Bonnie and Foxy
both off. The priming count restarts when the screen starts lowering (the swap happens then, #1082). The game
counts screen-up and screen-down time separately and carries the rest of a count over; it also stops both once a swap is primed,
which nobody can see and the belief leaves out. Time is the tracker's own game-frame count since the night began: `observe(obs, cmds, frames)` after
a real step advances it by `frames`; `observe(obs)` without commands (a reset or a re-read) changes nothing. (Obs 0 is
the HUD clock in 6-frame tenths, too coarse to count CAM 06 ticks.) The bridge passes the game frames elapsed.
"""

from __future__ import annotations

import math
from typing import Optional

import torch

from ucnrl.sim.constants import (
    ACTION_HEAD_DIMS,
    BUY_PLUSH_ACTIONS,
    MACT_NOOP,
    MACT_RESET_VENT,
    MACT_TOGGLE_MON,
    MACT_ZERO_FLIP,
    MASK_ANIM_FRAMES,
    MON_FLIP_FRAMES,
    NBB_HIT_LIE,
    NBB_HIT_STAND,
    NIGHT_FRAMES,
    OFF_LOOK_RIGHT,
    OFF_OMC_CATCH,
    OMC_FISH,
    PBB_HIDE_FRAMES,
    PBB_SCARE_FRAMES,
    PF_SCARE_FRAMES,
    SCROLL_MAX,
    omc_fish_x,
)

TICKS = (300, 600, 780, 840, 900, 1200, 1740, 1800, 2100, 2700)  # frames; v7
MEM_DIMS = {2: 12, 3: 14, 4: 15, 5: 18, 6: 19, 7: 31 + 3 * len(TICKS), 8: 31 + 3 * len(TICKS) + 15, 9: 31 + 3 * len(TICKS) + 19, 10: 31 + 3 * len(TICKS) + 27, 11: 31 + 3 * len(TICKS) + 28, 12: 31 + 3 * len(TICKS) + 32, 13: 31 + 3 * len(TICKS) + 41, 14: 31 + 3 * len(TICKS) + 47}  # supported revisions -> feature count (v1, the first V8 launch, is retired)
MEM_VERSION = 6  # the default revision; weights trained on one revision are not valid on another
V7_FROM = 19  # the features from here on are the critic's too
MEM_DIM = MEM_DIMS[MEM_VERSION]
SIM_OBS_DIM = 148  # simulator actor observations the memory is appended to (FastCUDAUCNEnv.OBS_DIM)

# v8: who comes on every raise from AI 41 or 50 on, and what sends them away, is counted from the player's own keys
_O_CTRL_LEFT, _O_MASK_ON, _O_LIGHT, _O_TB, _O_TC, _O_NBB, _O_HELPY, _O_PAN = 19, 25, 26, 61, 63, 87, 89, 147
DOWN, RISING, UP, FALLING = 0, 1, 2, 3
_PF_START, _PF_AGAIN = 255, 1000
_FLASH_ON = sum(ACTION_HEAD_DIMS[:7]) + 1
_LOOK_RIGHT = sum(ACTION_HEAD_DIMS[:8]) + OFF_LOOK_RIGHT
_MON = sum(ACTION_HEAD_DIMS[:9])
_FRONT_OPEN = sum(ACTION_HEAD_DIMS[:2])
C2_DUE = 3840  # from 65 s on the first camera on the screen has to be CAM 02 (a plushie that nobody bought looks for the player on the others)
AIR, LAST_AIR = 3000, 12502  # frames that a full ventilation lasts; what is renewed from this frame on lasts long enough for the night

# actor observation slots used (see cuda_sim.cu write_obs_priv_mask)
_O_WARN, _O_DOWN, _O_UP, _O_CAMS, _O_CAM0 = 18, 41, 43, 45, 48
_O_FLIP_DOWN, _O_FIG, _O_PBB_JS, _O_ELCHIP, _O_FTCHICA, _O_MINIREENA = 44, 59, 83, 96, 97, 109
_O_PT, _O_PT_GONE, _O_XOR = 119, 120, 105
_O_MASK = 24  # mask on or going on
_O_COINS = 14  # coins / 50 (capped at 50 coins)
_O_LOCK, _O_GMB, _O_FISH = 33, 40, 88  # monitor locked; Global Music Box chosen; Old Man Consequences on the screen
_O_DARK = 106  # RXQ's darkness: the eyes can't make the figurine out
_O_USED, _O_HUGS = 16, 126  # the Death Coin is used; CAM 08: where Mr. Hugs stands (3), which door is shut (3)
_CAM_02, _MON_HEAD = 1, 9
_OMC_FREE = 300
_PRIME_TICK, _FIG_AGE, _VENT_AGE, _WATCH_REQ = 120, 1800.0, 3000.0, 101.0


def mem_version_for_dim(mem_dim: int) -> int:
    """The supported tracker revision with this many features (v2 and v3 differ in width)."""
    for v, d in MEM_DIMS.items():
        if d == mem_dim:
            return v
    raise ValueError(f"no public-memory revision has {mem_dim} features")


def critic_extra(mem: Optional["PublicMemory"]) -> int:
    """How many of a tracker's features the critic gets behind its privileged state."""
    return mem.dim - V7_FROM if mem is not None and mem.version >= 7 else 0


class PublicMemory:
    FISH_AHEAD, FISH_AFTER = 8, 13  # C is legal so many frames before Old Man Consequences' tick, and so many behind the catch: his clock may run a little behind ours
    LOW = 40  # up to this level the script looks before it raises (agents/windows.py)
    CLEAR = 36  # frames of clear desk before a raise, up to AI 20 (the script waits 40)
    # v14, Foxy's figurine (sim/seeing.py, eye_errors.json of 2027-01-01): seen first 0 to 7 frames after the desk is in clear view, 1 in 60 not then but some 15 frames later; lost from
    # sight 0.0087 times a frame, for 3; seen where Bonnie's stands 0.0002 times a frame, for 28. TURNS: frames of lowered screen behind which the next lowering turns it over (behind the
    # Minireenas the script waits less)
    SEEN_BY, SEEN_LATE, LOSES, BLIND, FAKE, FAKE_ENDS, TURNS = 7.5, 1 / 15, 0.0087, 1 / 3.4, 2e-4, 1 / 27.8, (460, 600)
    SURE = 8  # v14: frames of clear desk without a sight of Foxy's behind which the guess says Bonnie's

    def __init__(self, n: int, device, version: int = MEM_VERSION) -> None:
        if version not in MEM_DIMS:
            raise ValueError(f"public-memory v{version} is not supported (have {sorted(MEM_DIMS)})")
        self.version, self.dim = int(version), MEM_DIMS[version]
        self.n, self.dev = int(n), torch.device(device)
        z = lambda dt: torch.zeros(self.n, dtype=dt, device=self.dev)  # noqa: E731
        self.seen_pt, self.seen_gone, self.c2_after = z(torch.bool), z(torch.bool), z(torch.bool)
        self.seen_xor, self.xor_frame = z(torch.bool), z(torch.long)
        self.busy = z(torch.bool)
        self.bought = torch.zeros((self.n, 3), dtype=torch.bool, device=self.dev)
        self.asked = torch.zeros((self.n, 3), dtype=torch.long, device=self.dev)  # last click on each plushie's button
        self.prev_coins = z(torch.float32)
        self.watch = z(torch.long)
        self.owner = z(torch.long)  # -1 unknown, 0 Bonnie, 1 Foxy
        self.foxy_p = z(torch.float32)
        self.fig_frame, self.drop_frame, self.elig = z(torch.long), z(torch.long), z(torch.long)
        self.req_frame, self.evid_frame = z(torch.long), z(torch.long)
        self.fresh = z(torch.bool)  # reset since the last step: its next observation is the night's first frame
        self.prev_down, self.prev_up, self.prev_warn = z(torch.bool), z(torch.bool), z(torch.bool)
        self.prev_lowering = z(torch.bool)
        self.frame = z(torch.long)
        self.up_t, self.down_t = z(torch.long), z(torch.long)  # frames with the screen fully up / fully down this night
        self.masked_at = z(torch.long)  # last frame with the mask on or going on
        self.ai = torch.full((self.n,), 20, dtype=torch.long, device=self.dev)  # v7: the night's highest AI level
        self.counts_from = 0 if self.version >= 9 else 20  # above this level Helpy may be clicked unseen and the toys are counted as if they always came
        self.box, self.box_t, self.gmb_t = z(torch.float32), z(torch.long), z(torch.long)
        self.lock_left, self.free_left, self.locked = z(torch.long), z(torch.long), z(torch.bool)
        self.fish_wait, self.hooked_t = z(torch.long), z(torch.long)  # v11: for how many frames he has been there; frames for which C goes on behind a catch
        self.ahead, self.sealed_in = z(torch.bool), z(torch.bool)  # v11: the next raise has been asked for while the screen still comes down; the front vent is shut
        self.asked_t, self.opened_t = z(torch.long), z(torch.long) + 999  # v11: frames for which an S may still be on its way; since the front vent was let go
        self.down_at, self.up_at, self.last_up = z(torch.long), z(torch.long), z(torch.long)
        self.pan, self.still, self.lit = z(torch.float32), z(torch.long), z(torch.bool)  # v9: the view, for how many frames it has been still; the light is on
        self.stands, self.stood = z(torch.bool), z(torch.bool)  # v9: Nightmare BB is seen standing; was, and no light has been on him since
        self.camera, self.view_t, self.sealed = z(torch.long), z(torch.long), z(torch.long)  # v10: chosen camera, for how many frames it has been shown; ... all shut
        self.helpy_seen = z(torch.long)  # v9: 1 + the frame in which Helpy was last seen since the last raise, or 0
        self.desk_was = z(torch.long)  # v9: frames for which the desk has been in clear view, or was before this raise
        self.scr, self.scr_t = z(torch.long), z(torch.long)  # v8: down, rising, up or falling, and for how many frames
        self.gf, self.nbb, self.helpy = z(torch.bool), z(torch.bool), z(torch.bool)  # Golden Freddy waits, Nightmare BB stands, Helpy sits there
        self.turned = z(torch.bool)  # this raise turns around before the screen is up
        self.pf, self.pf_t, self.pf_js = z(torch.long), z(torch.long), z(torch.long)  # Phantom Freddy: 255 -> 0, his clock, frames left of his scare
        self.scare = z(torch.long)  # frame of Phantom BB's last scare
        self.toys = z(torch.bool)  # Toy Bonnie or Toy Chica is here
        # Bonnie, Chica: frames since they came, their count to 200, frames out of sight; frames here (0 = gone)
        self.toy_t, self.toy_m, self.toy_u, self.toy_in = (torch.zeros((self.n, 2), dtype=torch.long, device=self.dev) for _ in range(4))
        self.toy_every = torch.tensor([[900, 840]], device=self.dev)
        self.hugs_t, self.lost8, self.low_t, self.used = z(torch.long), z(torch.bool), z(torch.long), z(torch.bool)  # v13: ... since Mr. Hugs was seen behind a shut door; Toy Freddy has lost; frames of lowered screen since the last raise; the Death Coin is used
        self.open_l, self.open_r = z(torch.long) + 999, z(torch.long) + 999  # v13: frames since the left and the right door were let go
        self.shut_t, self.freddy = z(torch.long), z(torch.long)  # frames the left door has been shut; when that last sent Freddy back
        self.fig_l, self.fig_g = z(torch.float32), z(torch.bool)  # v14: log odds that the figurine is Foxy's; the script's guess
        self.fig_dn, self.fig_k, self.fig_off = z(torch.long), z(torch.long), z(torch.long)  # ... frames of lowered screen since it turned for sure; of clear desk; of clear desk without a sight of Foxy's
        self.fig_dolls = z(torch.bool)  # ... the Minireenas are in front of it
        self.fig_on, self.fig_had, self.fig_at = z(torch.bool), z(torch.bool), z(torch.long)  # ... in sight now; since the last lowering; frame of the last clear sight
        self.reset()

    @torch.no_grad()
    def set_ai(self, levels: torch.Tensor, rows: Optional[torch.Tensor] = None) -> None:
        """levels: [n, 50], [50] or a number; what the player chose on the character screen."""
        t = torch.as_tensor(levels, device=self.dev).long()
        t = t.amax(-1).expand(self.n) if t.ndim else t.expand(self.n)
        self.ai.copy_(t if rows is None else torch.where(rows.to(self.dev).bool(), t, self.ai))

    @torch.no_grad()
    def reset(self, rows: Optional[torch.Tensor] = None) -> None:
        """Start a new night for `rows` (bool mask; None = all). The monitor starts down, ventilation full."""
        m = torch.ones(self.n, dtype=torch.bool, device=self.dev) if rows is None else rows.to(self.dev).bool()
        for t in (self.seen_pt, self.seen_gone, self.c2_after, self.prev_up, self.prev_warn, self.prev_lowering,
                  self.seen_xor, self.busy):
            t.masked_fill_(m, False)
        self.prev_down.masked_fill_(m, True)
        for t in (self.watch, self.fig_frame, self.drop_frame, self.elig, self.req_frame, self.evid_frame, self.frame,
                  self.xor_frame, self.up_t, self.down_t):
            t.masked_fill_(m, 0)
        self.bought &= ~m.unsqueeze(1)
        self.asked.masked_fill_(m.unsqueeze(1), -999)
        self.masked_at.masked_fill_(m, -MASK_ANIM_FRAMES)
        self.prev_coins.masked_fill_(m, 0.0)
        self.owner.masked_fill_(m, -1)
        self.foxy_p.masked_fill_(m, 0.5)
        self.fresh.masked_fill_(m, True)
        self.box.masked_fill_(m, 100.0)
        self.free_left.masked_fill_(m, _OMC_FREE)
        for t in (self.box_t, self.gmb_t, self.lock_left, self.down_at, self.up_at, self.fish_wait, self.hooked_t):
            t.masked_fill_(m, 0)
        self.last_up.masked_fill_(m, -300)
        self.asked_t.masked_fill_(m, 0)
        for t in (self.opened_t, self.open_l, self.open_r):
            t.masked_fill_(m, 999)
        for t in (self.hugs_t, self.low_t):
            t.masked_fill_(m, 0)
        for t in (self.lost8, self.used, self.fig_g, self.fig_on, self.fig_had, self.fig_dolls):
            t.masked_fill_(m, False)
        for t in (self.fig_l, self.fig_dn, self.fig_k, self.fig_off, self.fig_at):
            t.masked_fill_(m, 0)
        self.locked.masked_fill_(m, False)
        for t in (self.gf, self.nbb, self.helpy, self.turned, self.toys, self.lit, self.stands, self.stood, self.ahead, self.sealed_in):
            t.masked_fill_(m, False)
        for t in (self.scr, self.scr_t, self.pf_js, self.shut_t, self.freddy, self.pan, self.still, self.desk_was, self.camera, self.view_t, self.sealed, self.helpy_seen):
            t.masked_fill_(m, 0)
        self.toy_t.masked_fill_(m.unsqueeze(1), 0)
        self.toy_m.masked_fill_(m.unsqueeze(1), 0)
        self.toy_u.masked_fill_(m.unsqueeze(1), 0)
        self.toy_in.masked_fill_(m.unsqueeze(1), 0)
        self.pf.masked_fill_(m, _PF_START)
        self.pf_t.masked_fill_(m, 15)
        self.scare.masked_fill_(m, -PBB_HIDE_FRAMES)

    @torch.no_grad()
    def grant(self, bought: torch.Tensor) -> None:
        """Training aid (SimConfig.plush_share): plushies a fresh night starts with, [n, 3] bool. Call before ``observe``."""
        self.bought |= bought.to(self.dev) & self.fresh.unsqueeze(1)

    @torch.no_grad()
    def observe(self, obs: torch.Tensor, cmds: Optional[torch.Tensor] = None, frames: int = 1,
                landed: Optional[torch.Tensor] = None, busy: Optional[torch.Tensor] = None) -> None:
        """obs: [n, >=148] public observations after a step; cmds: [n, heads] the commands issued for that step
        (before any input delay), or None at a reset / re-read; frames: game frames the step covered; landed / busy:
        controller state for v4 (the monitor click that took effect this step as 200 + action or -1; pointer gliding)."""
        prev = self.frame
        stepped = torch.zeros_like(self.fresh) if cmds is None else ~self.fresh
        frame = prev + stepped.long() * int(frames)
        new = stepped
        down, up = obs[:, _O_DOWN] > 0.5, obs[:, _O_UP] > 0.5
        on_c2 = up & (obs[:, _O_CAMS] > 0.5) & (obs[:, _O_CAM0 + _CAM_02] > 0.5)
        pt, gone = obs[:, _O_PT] > 0.5, obs[:, _O_PT_GONE] > 0.5
        if self.version >= 9:  # (one false sight of an empty cove, and he was thought to be gone for good)
            on_c6 = up & (obs[:, _O_CAMS] > 0.5) & (obs[:, _O_CAM0 + 5] > 0.5)
            pt, gone = pt & on_c6, gone & on_c6
        xor = (obs[:, _O_XOR] > 0.5) & ~self.seen_xor
        self.xor_frame = torch.where(xor, frame, self.xor_frame)
        self.seen_xor |= xor
        self.seen_pt |= pt
        self.seen_gone |= gone
        self.c2_after |= self.seen_gone & on_c2
        self.watch += (pt & new).long()
        cred = (down & (obs[:, _O_PBB_JS] < 0.5) & (obs[:, _O_ELCHIP] < 0.5) & (obs[:, _O_FTCHICA] < 0.5)
                & (obs[:, _O_MINIREENA] < 0.5))
        if self.version >= 5:  # behind Freddy's mask the desk can't be seen (SimConfig.mask_blind)
            # ... until it is fully off again: 9 frames, in which the observation already says "mask off"
            self.masked_at = torch.where(obs[:, _O_MASK] > 0.5, frame, self.masked_at)
            cred &= frame - self.masked_at >= MASK_ANIM_FRAMES
        self.owner = torch.where(cred, (obs[:, _O_FIG] > 0.5).long(), self.owner)
        self.fig_frame = torch.where(cred, frame, self.fig_frame)
        lowering = obs[:, _O_FLIP_DOWN] > 0.5
        dropped = (lowering & ~self.prev_lowering) | (down & self.prev_up)  # start of a flip-down (or a skipped one)
        self.drop_frame = torch.where(dropped, frame, self.drop_frame)
        rolls = torch.zeros_like(self.elig)
        for held, t in ((up, self.up_t), (down, self.down_t)):
            before = t // _PRIME_TICK
            t += (new & held).long() * int(frames)
            rolls += t // _PRIME_TICK - before
        swap = 1.0 - torch.pow(2.0 / 3.0, (self.elig + rolls).float())  # odds that this lowering changed the figurine
        self.foxy_p = torch.where(dropped, self.foxy_p + swap * (1.0 - 2.0 * self.foxy_p), self.foxy_p)
        self.foxy_p = torch.where(cred, self.owner.float(), self.foxy_p)
        self.elig = torch.where(dropped, 0, self.elig + rolls)
        if self.version >= 4:
            if landed is not None:  # only resets that took effect (no controller state: nothing counts)
                req = stepped & (landed.to(self.dev) == 200 + MACT_RESET_VENT)
                self.req_frame = torch.where(req, frame, self.req_frame)
            if busy is not None:
                self.busy = busy.to(self.dev).bool() & ~self.fresh
        elif cmds is not None:  # v2 / v3: commands count as requests
            req = stepped & self.prev_up & (cmds[:, _MON_HEAD].to(self.dev) == MACT_RESET_VENT)
            self.req_frame = torch.where(req, frame, self.req_frame)
        if self.version >= 5:
            coins = obs[:, _O_COINS].to(self.dev).float()
            if landed is not None:
                fell = stepped & (coins < self.prev_coins - 1e-6)
                lt = landed.to(self.dev)
                for k, act in enumerate(BUY_PLUSH_ACTIONS):  # who reads the coins from the screen sees them fall some frames later
                    self.asked[:, k] = torch.where(lt == 200 + act, frame, self.asked[:, k])
                    self.bought[:, k] |= fell & (frame - self.asked[:, k] <= 20)
            self.prev_coins = coins
        if self.version >= 7:
            n = stepped.long() * int(frames)
            gmb = obs[:, _O_GMB] > 0.5
            # "Every" counts on only while its conditions hold (constants.EVERY_EVENTS): one clock with the tool, one without
            self.gmb_t, self.box_t = self.gmb_t + n * (gmb & (self.box > 0.0) & (self.box < 100.0)), self.box_t + n * ~gmb
            gain = (self.gmb_t // 60).float() * 5.0 * (self.box > 0.0)
            loss = (self.box_t // 30).float() * (self.ai // 10 + 1)
            self.gmb_t, self.box_t = self.gmb_t % 60, self.box_t % 30
            self.box = (self.box + gain - loss).clamp(0.0, 100.0)
            lock = obs[:, _O_LOCK] > 0.5
            self.lock_left = torch.where(lock, torch.where(self.locked, self.lock_left - n, 299 + 10 * self.ai), 0).clamp(min=0)
            here = lock | ((obs[:, _O_FISH] > 0.5) & (self.ai < 50))  # (from 50 on he is never to be seen before the lock: such a sight is wrong, and his clock began anew with 40 frames left)  # his clock starts anew when he has come, and waits until he is gone
            left = self.free_left - n
            # v11: from AI 30 to 49 he comes on every tick, and where his fish swims follows from the time (constants.omc_fish_x). So the player knows from his own C when he
            # was caught. What the eyes say doesn't count: they are late (at 47 to 49 he stays for 4 to 14 frames), and a fish seen where there was none put the clock wrong before
            # 4 of 100 visits. Whoever is wrong about a catch learns it from the lock
            sure = (self.ai >= 30) & (self.ai < 50) & (self.version >= 11)
            there = self.fish_wait > 0
            over = (omc_fish_x(frame) - OMC_FISH[2]).abs() < OMC_FISH[3]
            hooked = (cmds[:, 8].to(self.dev) == OFF_OMC_CATCH) if cmds is not None else torch.zeros_like(there)
            caught = there & over & hooked & stepped
            missed = self.fish_wait > 253 - 5 * self.ai  # no lock has come, so he was caught by then
            self.fish_wait = torch.where(lock | ~sure | caught | missed, 0, torch.where(there, self.fish_wait + n, (left <= 0).long()))
            self.hooked_t = torch.where(caught & sure, self.FISH_AFTER, (self.hooked_t - n).clamp(min=0))
            known = torch.where(lock, _OMC_FREE, torch.where(caught | missed, _OMC_FREE - 1, torch.where(self.fish_wait > 0, 0, left)))
            self.free_left = torch.where(sure, known, torch.where(here, _OMC_FREE, torch.where(left <= 0, left + _OMC_FREE, left)))
            self.locked = lock
            self.down_at = torch.where(down, self.down_at, frame)
            self.up_at = torch.where(up, self.up_at, frame)
            self.last_up = torch.where(up, frame, self.last_up)
        if self.version >= 8:
            if self.version >= 11:  # an S sent while the screen comes down raises it again as soon as it is there
                asked = stepped & (cmds[:, _MON_HEAD].to(self.dev) == MACT_TOGGLE_MON) if cmds is not None else stepped
                self.ahead = (self.ahead | (asked & (self.scr == FALLING))) & ((obs[:, _O_FLIP_DOWN] > 0.5) | (self.scr == FALLING))
                self.asked_t = torch.where(asked & (self.scr == DOWN), 4, (self.asked_t - int(frames)).clamp(min=0))  # (an S is on its way for up to three frames)
                self.sealed_in = obs[:, _O_CTRL_LEFT + 2] > 0.5
                self.opened_t = torch.where(self.sealed_in, 0, self.opened_t + stepped.long() * int(frames))
            self._count(obs, cmds, stepped, frame, int(frames))
        if self.version >= 9:
            pan = obs[:, _O_PAN].to(self.dev).float() * SCROLL_MAX
            self.still = torch.where((pan - self.pan).abs() > 0.5, 0, self.still + stepped.long() * int(frames))
            on = lambda k: obs[:, k].to(self.dev) > 0.5  # noqa: E731
            self.pan, self.lit, self.stands = pan, on(_O_LIGHT), on(_O_NBB)
            # Helpy's horn covers the desk for 100 frames if nobody clicks him in time (#173-#178). Nothing says so but that he was there until then
            came, here = self.helpy_seen, on(_O_HELPY)
            self.helpy_seen = torch.where((self.scr == UP) | (frame - self.last_up > 620), 0, torch.where(here, 1 + frame, came))
            patience = (500 - 5 * self.ai).clamp(min=0)
            waited = frame - self.last_up
            horn = (self.helpy_seen > 0) & (self.helpy_seen - 1 - self.last_up > patience - 40) & (waited >= patience) & (waited < patience + 110) & ~here
            flash = on(_O_FTCHICA) & (frame % 2100 < 135)  # (she stays for up to 500 frames, her flash for 127)
            hidden = on(_O_PBB_JS) | on(_O_ELCHIP) | flash | horn | (self.pf_js > 0) | on(_O_MASK) | on(_O_MASK_ON)
            self.stood = (self.stood | self.stands) & (self.scr != UP) & ~(self.lit & (self.scr == DOWN) & (pan >= NBB_HIT_STAND))
            camera = obs[:, _O_CAM0:_O_CAM0 + 8].to(self.dev).argmax(1)
            self.view_t = torch.where((self.scr == UP) & (camera == self.camera), self.view_t + stepped.long() * int(frames), 0)
            self.camera = camera
            self.sealed = torch.where(on(_O_CTRL_LEFT) & on(_O_CTRL_LEFT + 2) & on(_O_CTRL_LEFT + 3), self.sealed + stepped.long() * int(frames), 0)
            self.desk_was = torch.where(self.scr == DOWN, torch.where(stepped & ~hidden, self.desk_was + int(frames), torch.where(stepped, 0, self.desk_was)),
                                        torch.where(self.scr == RISING, self.desk_was, 0))
        if self.version >= 13:
            n = stepped.long() * int(frames)
            stands, shuts = obs[:, _O_HUGS:_O_HUGS + 3], obs[:, _O_HUGS + 3:_O_HUGS + 6]
            held = (self.scr == UP) & on(_O_CAMS) & (self.camera == 7) & (stands.amax(1) > 0.5) & (shuts.amax(1) > 0.5) & (stands.argmax(1) == shuts.argmax(1))
            self.hugs_t = torch.where(held, 0, self.hugs_t + n)
            self.lost8 = self.lost8 | (self.hugs_t > 985 - 5 * self.ai)
            self.open_l = torch.where(on(_O_CTRL_LEFT), 0, self.open_l + n)
            self.open_r = torch.where(on(_O_CTRL_LEFT + 1), 0, self.open_r + n)
            self.low_t = torch.where(self.scr == RISING, 0, self.low_t + n * (self.scr == DOWN))
            self.used = on(_O_USED)
        if self.version >= 14:
            self._figurine(on(_O_FIG), on(_O_MINIREENA) & (self.ai <= self.LOW), on(_O_DARK), dropped, swap, stepped, frame, int(frames))
        warn = obs[:, _O_WARN] > 0.5
        self.evid_frame = torch.where(self.prev_warn & ~warn, frame, self.evid_frame)
        self.frame = frame
        self.fresh.zero_()  # an auto-reset row's post-step obs is its frame 0; after a plain reset the next step is frame 1
        self.prev_down, self.prev_up, self.prev_warn, self.prev_lowering = down, up, warn, lowering

    def _figurine(self, fig: torch.Tensor, dolls: torch.Tensor, dark: torch.Tensor, dropped: torch.Tensor, swap: torch.Tensor, stepped: torch.Tensor, frame: torch.Tensor, n: int) -> None:
        """v14: a step of ``n`` frames. ``swap``: odds that a lowering turns the figurine over by the time alone (as in 18). It turns with a lowering only, so whoever was seen since then still stands there."""
        p = torch.sigmoid(self.fig_l)
        p = torch.where(dropped, p + swap * (1.0 - 2.0 * p), p).clamp(0.005, 0.995)
        turns = stepped & (self.scr == FALLING) & (self.scr_t <= n) & (self.fig_dn > torch.where(dolls, *self.TURNS))
        self.fig_dn = torch.where(turns, 0, self.fig_dn + n * (stepped & (self.scr == DOWN)).long())
        clear = stepped & (self.scr == DOWN) & (self.desk_was > 0) & ~dolls & ~dark & (frame - self.masked_at >= MASK_ANIM_FRAMES)
        here, self.fig_dolls = clear & fig, dolls
        self.fig_k = torch.where(clear, self.fig_k + n, torch.where(stepped, 0, self.fig_k))
        self.fig_off = torch.where(clear & ~fig, self.fig_off + n, torch.where(stepped, 0, self.fig_off))
        had = self.fig_had & (self.scr == DOWN)
        k = self.fig_k.float()
        comes = torch.where(had, self.BLIND, torch.where(k < self.SEEN_BY - 1.5, 1.0 / (self.SEEN_BY - k).clamp(min=2.0), self.SEEN_LATE))  # if it is Foxy's: odds of a sight now
        stays, ends = math.log((1.0 - self.LOSES) / (1.0 - self.FAKE_ENDS)), math.log(self.LOSES / self.FAKE_ENDS)
        says = torch.where(fig, torch.where(self.fig_on, n * stays, torch.log(comes / self.FAKE)), torch.where(self.fig_on, ends, n * torch.log1p(-comes)))
        self.fig_l = (torch.logit(p) + torch.where(clear, says, 0.0)).clamp(-5.3, 5.3)
        self.fig_on = torch.where(stepped, here, self.fig_on)
        self.fig_had = had | here
        bonnie = self.fig_off > self.SURE
        self.fig_g = ((self.fig_g ^ turns) | here) & ~bonnie
        self.fig_at = torch.where(here | (bonnie & clear), frame, self.fig_at)

    def _count(self, obs: torch.Tensor, cmds: Optional[torch.Tensor], stepped: torch.Tensor, frame: torch.Tensor, n: int) -> None:
        """v8: a step of ``n`` frames. Live a raise of one frame can fall between two looks; without an S for turning around it was one."""
        on = lambda k: obs[:, k] > 0.5  # noqa: E731
        scr = obs[:, _O_DOWN:_O_DOWN + 4].argmax(1)
        new = stepped & (scr != self.scr)
        if cmds is not None:
            asked = (cmds[:, _MON_HEAD].to(self.dev) == MACT_ZERO_FLIP) & (self.scr == RISING)
            self.turned = (self.turned | (stepped & asked)) & ~(new & (scr == RISING))
        cut = self.turned | (obs[:, _O_LOCK] > 0.5)  # Old Man Consequences' lock turns it around just the same
        # (a rise that is over after a few frames never was one: the game didn't take the S)
        passed = new & (self.scr == RISING) & ((scr == FALLING) | ((scr == DOWN) & (n >= MON_FLIP_FRAMES + 1))) & ~cut
        up = (new & (scr == UP)) | passed
        # Golden Freddy comes on a raise; the next one, turned around or not, sends him away, and so does the mask
        self.gf = torch.where(up, ~self.gf, self.gf & ~(new & (self.scr == RISING) & (scr == FALLING) & cut)) & ~on(_O_MASK_ON)
        self.scare = torch.where(up & on(_O_CAMS) & (frame - self.scare >= PBB_HIDE_FRAMES), frame, self.scare)
        self.helpy = (self.helpy | up) & ~(new & (scr == RISING)) & ~((scr == DOWN) & (self.scr_t > 12) & (self.scr == DOWN))
        desk = (scr == DOWN) | (scr == FALLING)
        light = on(_O_LIGHT) & desk
        t = torch.where(new, n, self.scr_t + n * stepped.long())
        back = (scr == DOWN) | (t >= 5)  # the view is not back yet in the first two frames of the flip-down, and live they are counted one early
        self.nbb = (self.nbb | up) & ~(light & back & (obs[:, _O_PAN] * SCROLL_MAX >= NBB_HIT_STAND))
        self.pf_js = (self.pf_js - n * stepped.long()).clamp(min=0)
        dark = stepped & ~light
        self.pf_t = self.pf_t - n * dark.long()
        tick = self.pf_t <= 0
        self.pf_t = self.pf_t + 15 * tick.long()
        # (from 400 on light only stops his clock, #326: after a scare he starts at 1000)
        self.pf = torch.where(light & stepped & (self.pf < 400), self.pf + 5 * torch.clamp((404 - self.pf) // 5, max=int(n)), self.pf - tick.long() * (self.ai // 5 + 1))
        scared = self.pf <= 0
        self.pf, self.pf_js = torch.where(scared, _PF_AGAIN, self.pf), torch.where(scared, PF_SCARE_FRAMES, self.pf_js)
        hidden = on(_O_ELCHIP) | on(_O_FTCHICA) | (self.pf_js > 0) | (frame - self.scare < PBB_SCARE_FRAMES)
        # From AI 60 on Toy Bonnie comes every 15 s and Toy Chica every 14 s. They go when 200 is reached: a random start below 100, 1 for every
        # frame behind the mask, 1 or 2 more while they stand in the middle of the picture (#623-#626). So a count from 0 says when they are gone for
        # sure, about 185 and 200 frames after they came, and nobody has to see them. Below that they come on AI / 60 of the ticks:
        # down to 21 the count goes on as if they came on each (whoever waits to see them is late), up to 20 they are here while they are seen
        seen = torch.stack([on(_O_TB), on(_O_TC)], 1)
        now, sure = frame.unsqueeze(1), (self.ai > self.counts_from).unsqueeze(1)
        comes = stepped.unsqueeze(1) & (now // self.toy_every > (now - n) // self.toy_every) & sure
        t2 = torch.where(self.toy_t > 0, self.toy_t + n * stepped.long().unsqueeze(1), torch.where(comes, 1, torch.where(seen & ~sure, 120, 0)))
        x, view = 7.0 * t2.float(), 0.8 * SCROLL_MAX * obs[:, _O_PAN]
        bonnie, chica = (2500.0 - x[:, 0]).clamp(min=1100.0) - view, x[:, 1].clamp(max=1400.0) - view
        middle = torch.stack([((bonnie + 560.0 > 782.0) & (bonnie + 124.0 < 1142.0)).long(), 2 * ((chica - 134.0 > 782.0) & (chica - 762.0 < 1142.0)).long()], 1)
        self.toy_m = (self.toy_m + n * (stepped & on(_O_MASK_ON)).long().unsqueeze(1) * (1 + middle)) * (t2 > 0)
        self.toy_u = torch.where(seen | hidden.unsqueeze(1) | sure, 0, self.toy_u + n)
        self.toy_t = torch.where((t2 > 310) | (self.toy_u > 15), 0, t2)
        self.toy_in = self.toy_t * (self.toy_m <= 200)
        self.toys = (self.toy_in > 0).any(1)
        self.shut_t = torch.where(on(_O_CTRL_LEFT), self.shut_t + n * stepped.long(), 0)
        self.freddy = torch.where(self.shut_t >= 66, frame, self.freddy)
        self.scr, self.scr_t = scr, t

    def guard(self, mask: torch.Tensor) -> torch.Tensor:
        """v9, up to AI 40: no light where it would find a slumped Nightmare BB, which is death (#414), and no turning to the right with the light on. He may
        stand after a raise or not, the eyes need up to 40 frames to say so, and at pans up to 336 the light only finds him if he stands: so there (with the
        view still and no click under way, which could turn it), seen or not: the eyes see him where he isn't about twice a night. Without this half of the nights at low levels ended in their
        first 40 s while the network learned to aim.
        And a raise while he may still stand, which is death as well (#413), turns around before the screen is up: from AI 21 on he counts as standing after
        every raise until the light was on him; up to 20, where it is one raise in five or ten, he does while he was seen and not lit since, and while the
        desk hasn't been in clear view for CLEAR frames. ``mask`` is changed in place."""
        if self.version >= 9:
            free = (self.ai > 40) | (self.last_up < 0)  # (before the first raise he does nothing)
            mask[:, _FLASH_ON] &= free | ((self.pan < NBB_HIT_LIE[0][0] - 0.5) & (self.still >= 1) & ~self.busy)
            mask[:, _LOOK_RIGHT] &= free | (self.pan < 200.0) | ~self.lit
            low = self.ai <= self.LOW
            risky = torch.where(low, self.stood | ((self.ai >= 2) & (self.desk_was < self.CLEAR)), self.nbb)
            turns = ~free & (self.scr == RISING) & ~self.turned & risky
            mon = mask[:, _MON:]
            only = torch.zeros_like(mon)
            only[:, MACT_ZERO_FLIP] = mon[:, MACT_ZERO_FLIP]
            only[:, MACT_NOOP] = (self.scr_t < 6) | ~mon[:, MACT_ZERO_FLIP]
            mask[:, _MON:] = torch.where(turns.unsqueeze(1), only, mon)
        if self.version >= 11:
            # A raise that turns around before the top takes no click any more. Live a camera chosen then waited for the screen, and the S waited for the click: the screen came up
            # over an open vent (60, session 99)
            back = self.turned & (self.scr == RISING)
            mon = mask[:, _MON:]
            still = torch.zeros_like(mon)
            still[:, MACT_NOOP] = True
            mask[:, _MON:] = torch.where(back.unsqueeze(1), still, mon)
            # Under a screen that comes up the front vent is shut, as the script has it: from AI 41 on an open one is death on every raise (#535), below whenever somebody is in
            # there. The network let go of it two loops too early now and then (at AI 5 and 45, session 97), or right before a raise that it had asked for already: it takes 24
            # frames until it can be shut again (at 45, session 98). So it is shut from the 8th frame of the rise on, and stays shut from the S on
            rises = (self.scr == RISING) & ~self.turned
            covers = (rises & ((self.scr_t >= 8) | self.sealed_in)) | (self.scr == UP) | ((self.ahead | (self.asked_t > 0)) & self.sealed_in)
            mask[:, _FRONT_OPEN] &= ~(covers & ((self.ai > 40) | (self.frame > 900)) & mask[:, _FRONT_OPEN + 1])
            # ... and below 50 no raise right behind letting it go: it is open for 12 frames then, and the screen is up after 13 (3 to 7 of 100 nights at 41 to 49). From 50 on such a
            # raise turns around before the top, to send Golden Freddy away: without it he ended a third of the nights at 77 at 26 s
            mask[:, _MON + MACT_TOGGLE_MON] &= ~((self.opened_t >= 1) & (self.opened_t <= 4) & ((self.scr == DOWN) | (self.scr == FALLING)) & (self.ai < 50) & ((self.ai > 40) | (self.frame > 900)))
            # From AI 60 on a screen that is up on a five-second tick is death (tests/test_unlocked.py). At 77 the monitor gets free 16 frames before the tick at 160 s, and the
            # network, which raises it at once in every other window, did so there in every other night
            tick = (self.frame + MON_FLIP_FRAMES + 3) % 300
            mask[:, _MON + MACT_TOGGLE_MON] &= ~((self.ai >= 60) & (self.scr == DOWN) & (tick < 3))
        return mask

    @property
    def ghost(self) -> torch.Tensor:
        """v8: frames to Phantom Freddy's next scare without light."""
        return torch.div(self.pf - 1, self.ai // 5 + 1, rounding_mode="floor") * 15 + self.pf_t

    @property
    def fish_due(self) -> torch.Tensor:
        """v11: from AI 30 to 49 Old Man Consequences' fish may be there now, seen or not. C is legal then, whether he is there or not, so the mask says nothing about him."""
        return (self.ai >= 30) & (self.ai < 50) & ~self.locked & ((self.free_left <= self.FISH_AHEAD) | (self.fish_wait > 0) | (self.hooked_t > 0))

    @property
    def helpy_due(self) -> torch.Tensor:
        """v7: above AI 40 Helpy comes on every raise (from 21 on so often that a blind click costs nothing), always to the same place: rows whose screen has just come down, or does so now, know that he
        sits there."""
        here = (self.frame - self.down_at <= 12) & (self.frame > 12)
        return (self.ai > self.counts_from) & (here | ((self.scr == FALLING) & self.helpy) if self.version >= 8 else here)

    @torch.no_grad()
    def features(self) -> torch.Tensor:
        f = self.frame
        age = lambda since, scale: ((f - since).clamp(min=0).float() / scale).clamp(max=1.0)  # noqa: E731
        unknown = self.owner < 0
        cols = [
            self.seen_pt.float(), self.seen_gone.float(), self.c2_after.float(),
            (self.watch.float() / _WATCH_REQ).clamp(max=1.0),
            (self.owner == 1).float(), (self.owner == 0).float(), unknown.float(),
            torch.where(unknown, 1.0, age(self.fig_frame, _FIG_AGE)),
            age(self.drop_frame, _FIG_AGE),
            1.0 - torch.pow(2.0 / 3.0, self.elig.float()),
            age(self.req_frame, _VENT_AGE), age(self.evid_frame, _VENT_AGE),
        ]
        if self.version >= 3:
            cols += [self.seen_xor.float(), torch.where(self.seen_xor, age(self.xor_frame, _FIG_AGE), 0.0)]
        if self.version >= 4:
            cols.append(self.busy.float())
        if self.version >= 5:
            cols += [self.bought[:, k].float() for k in range(3)]
        if self.version >= 6:
            cols.append(self.foxy_p)
        if self.version >= 7:
            cols += self._counted()
        if self.version >= 8:
            part = lambda x, most: x.clamp(0, most).float() / most  # noqa: E731
            t, ghost, since = self.scr_t, self.ghost, f - self.scare
            cols += [self.gf.float(), self.nbb.float(), (self.helpy & (self.scr == DOWN)).float(), self.turned.float(),
                     torch.where(self.scr == RISING, part(t, MON_FLIP_FRAMES), 0.0), torch.where(self.scr == FALLING, part(t, MON_FLIP_FRAMES), 0.0),
                     part(ghost, 1000), part(ghost, 60), part(ghost, 20), part(self.pf_js, PF_SCARE_FRAMES), part(since, PBB_HIDE_FRAMES),
                     part(PBB_SCARE_FRAMES - since, PBB_SCARE_FRAMES), self.toys.float(), part(f - self.freddy, 600), part(self.shut_t, 66)]
        if self.version >= 9:
            k, goal = self.windows()
            cols += [part(k, 13), part(goal - k, 13), ((goal >= k) & ((goal - k) % 2 == 0)).float(), (goal % 2 == 1).float()]
        if self.version >= 10:
            off = self.camera != _CAM_02
            cols += [part(self.toy_in.amax(1), 310), part(self.toy_m.amax(1), 200) * self.toys, part(C2_DUE - f, 600) * off, (off & (f >= C2_DUE)).float(),
                     part(self.view_t, 12), part(self.desk_was, 36), self.stood.float(), part(self.sealed, 12)]
        if self.version >= 11:
            cols.append(self.fish_due.float())
        if self.version >= 12:
            due, wait = self.slots()
            u = f + MON_FLIP_FRAMES + 1  # the screen is up
            fits = torch.where(self.ai < 50, (u % 30 >= 4) & (u % 30 <= 20), (u % 30 >= 1) & (u % 30 <= 27) & ((u % 300 >= 1) & (u % 300 <= 297) | (self.ai < 60)))
            cols += [due.float(), part(wait, 300), part(wait, 60), fits.float()]
        if self.version >= 13:
            due, now = self.watching()
            open_ = lambda t: part(t, 24)  # noqa: E731
            cols += [self.lost8.float(), (self.hugs_t.float() / (985 - 5 * self.ai).clamp(min=60)).clamp(max=1.0), (self.desk_was >= 40).float(), open_(self.open_l), open_(self.open_r), open_(self.opened_t),
                     due.float(), now.float(), self.stay_fits().float()]
        if self.version >= 14:
            ripe = self.fig_dn > torch.where(self.fig_dolls, *self.TURNS)
            cols += [torch.sigmoid(self.fig_l), self.fig_g.float(), part(self.fig_dn, 120), part(self.fig_dn, 600), ripe.float(), part(f - self.fig_at, 600)]
        return torch.stack(cols, dim=1)

    # XOR comes on the ticks at 11, 21, 31 s ... Plushtrap is there 840 frames later and kills at the earliest 700 behind that, on a raise that shows another camera than CAM 06.
    # Is the tick 61 s or later, he comes when only CAM 02 is safe (65 to 135 s). From 135 to 155 s no plushie does anything, and there he is watched
    LATE_XOR, FREE_FROM, FREE_TO = 3600, 8086, 9240

    def late_xor(self) -> tuple:
        """At 50/20, for an XOR at 61 s or later: (it is one, no raise now, a raise that renews the air, a raise that leaves CAM 06 on the screen, frame of the first of the two)."""
        f = self.frame
        tick = torch.div(self.xor_frame - 660, 600, rounding_mode="floor") * 600 + 660  # (heard half a second late)
        late = (self.ai == 20) & self.used & self.seen_xor & (tick >= self.LATE_XOR) & (tick < 8200)
        tight = late & (tick < 6700) & ~self.seen_gone  # he can kill before he can be watched: from then on the screen stays down
        ends = tick + 1540
        begin = (ends - 600).clamp(min=5016)  # the air of this raise lasts until 133.5 s, and a screen that comes up without air does so on CAM 06
        # (he kills between 700 and 1,200 frames after he came: a raise that is late is a risk, none at all is death at 135 s)
        quiet = tight & (f + MON_FLIP_FRAMES + 3 >= ends + torch.where(self.camera == 5, 0, 480)) & (f < self.FREE_FROM)
        last = tight & ~quiet & (f >= begin)
        air = last & (self.req_frame < begin)
        return late, quiet, air, last & ~air & (self.camera == _CAM_02) & (f < 7800), torch.where(tight, begin, 9999)

    def watching(self) -> tuple:
        """v13: (XOR's Plushtrap has yet to be watched on CAM 06, now is the time), as the script has it at 50/20. Behind a late XOR also: no raise until then."""
        f, since = self.frame, self.frame - self.xor_frame
        due = (self.ai == 20) & self.used & ~self.seen_gone & (((f > 2900) & ~self.seen_xor) | self.seen_pt | (self.seen_xor & (since > 700))) & (f < torch.where(self.seen_xor | self.seen_pt, 3700, 3500))
        now = due & ((self.seen_xor & (since > 815)) | self.seen_pt | ((f > 2900) & ~self.seen_xor & ((self.scr == UP) | (self.scr == RISING) | (self.low_t > 200))))
        late, quiet, _, _, _ = self.late_xor()
        then = late & ~self.seen_gone & (f >= self.FREE_FROM - 16) & (f < self.FREE_TO)
        return (due & ~late) | quiet | then, (now & ~late) | (then & ((since > 815) | self.seen_pt))

    def stay_fits(self) -> torch.Tensor:
        """v13: up to 40 the screen stays up between two ticks of 5 and 13 s, and once Toy Freddy has lost between two half seconds."""
        half = self.lost8 & ~(self.watching()[1] & (self.xor_frame > 2300) & (self.xor_frame < self.LATE_XOR))
        room = lambda x: torch.where(half, 30 - x % 30, torch.minimum(300 - x % 300, 780 - x % 780))  # noqa: E731
        u = self.frame + MON_FLIP_FRAMES + 1
        return (self.ai <= self.LOW) & (room(u) > torch.where(half, 25, 60)) & (room(u - 1) > 1)

    SLOTS, SLOT_LEVELS = (4450, 7365, 10290, 13150), (41, 49)  # when the script renews the air behind 65 s, and at which levels
    # ... and up to 40: four raises, the last one right when it lasts until 6 AM. Whenever 10 s were left it took five on three nights of ten, and Foxy, who has his chance in ten on each of them
    # from stage 9 on, ended 6.0 % of the nights at 20 instead of 4.8 (800 pairs in the simulator)
    LOW_SLOTS = (5300, 7900, 10500, 13112)

    def slots(self) -> tuple:
        """v12: (the air is due by the plan, frames until the plan's next time), from AI 1 to 49; behind a late XOR at 50/20 the two raises of late_xor instead."""
        f = self.frame
        _, _, air, parks, begin = self.late_xor()
        low = (self.ai >= 1) & (self.ai <= self.LOW) & self.used & (begin == 9999)
        due, wait = torch.zeros_like(self.locked), torch.full_like(self.frame, 9999)
        for plan, here in ((self.SLOTS, ~low), (self.LOW_SLOTS, low)):
            for a, b in zip(plan, (*plan[1:], NIGHT_FRAMES)):
                due = due | (here & (f >= a) & (f < b) & (self.req_frame < a - 60))
                wait = torch.where(here & (f < a), torch.minimum(wait, a - f), wait)
        on = low | ((self.ai >= self.SLOT_LEVELS[0]) & (self.ai <= self.SLOT_LEVELS[1]))
        return (due & on) | air | parks, torch.where(on, wait, torch.where(f < begin, (begin - f).clamp(max=9999), 9999))

    def windows(self) -> tuple:
        """(the window that is open, or the next one while the monitor is locked, from 0; the last one that brings air)."""
        cycle = 599 + 10 * self.ai
        k = torch.div(self.frame + self.lock_left, cycle, rounding_mode="floor")
        closes = 300 + torch.div(NIGHT_FRAMES - MON_FLIP_FRAMES - 4, cycle, rounding_mode="floor") * cycle
        last = torch.where(closes > LAST_AIR - 7 + AIR, closes.clamp(max=NIGHT_FRAMES), LAST_AIR - 7 + AIR)
        return k, -torch.div(-(last - AIR + 17 - 300), cycle, rounding_mode="floor")

    def _counted(self) -> list:
        """v7: from ``V7_FROM`` on."""
        f = self.frame
        part = lambda x, most: x.clamp(0, most).float() / most  # noqa: E731
        cols = [self.ai.float() / 77.0, self.box / 100.0, part(self.lock_left, 1100), part(self.lock_left, 60), part(self.free_left, 300),
                part(self.free_left, 60), part(f - self.down_at, 120), part(f - self.down_at, 12), part(f - self.last_up, 300), part(f - self.up_at, 60)]
        cols += [part(p - f % p, p) for p in (30, 60)]
        for p in TICKS:
            left = p - f % p  # 1: the next step is the tick
            cols += [part(left, p), part(left, 60), part(left, 12)]
        return cols
