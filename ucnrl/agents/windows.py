"""A scripted player for UCN Unlocked, AI 21 to 77: a teacher for training, never at play.

From AI 50 Old Man Consequences locks the monitor for 300 + 10 x AI frames after every 5 s, and every raise brings Golden Freddy (gone only if the screen
moves again within 80 - AI frames), Nightmare BB, Helpy and Phantom BB. A learner that starts there finds out in a minute that never raising the screen
lives longest, and stays with it: no Death Coin, no air, dead by 90 s. What works was found in the simulator by the reviewer (docs/UNLOCKED_GAME.md, 5):

- raises of a single frame, for the coin that Helpy pays each time: 32 frames a round, ten coins and the Death Coin on Funtime Foxy at about 24 s;
- with ``fast`` (SimConfig.fall_acts) Helpy is clicked while the screen goes down and the next S is given ahead: 28 frames a round, and Golden Freddy is
  sent away in the first loop in which that is possible, which is the only way from AI 72 on;
- light on Nightmare BB while the screen goes down, the view to the right;
- Golden Freddy sent away by the next raise, or by one that turns around before the screen is up (MACT_ZERO_FLIP), which counts as none;
- no raise on a multiple of half a second, both vents shut, from 10 s on both doors too;
- CAM 05 on the screen for the first 5 s if Foxy's figurine stands on the desk: without it he kills at 22 s on 15 of 100 nights;
- afterwards only the raises that the air needs, with CAM 02 on the screen, and one that turns around when Foxy's figurine is up after a lock;
- as few of these as the night allows: Foxy rolls 1 in 10 on each of them from stage 9 on, and nobody else ends as many nights. In which windows they fall
  follows from the level (``act``);
- the side vent shut on Afton's ticks, and the Global Music Box on for three quarters of the time.

Below AI 50 the fish can be caught (C, over and over), so the monitor is free but for the times when that fails: ten coins are there after 7 to 20 s, the air is
renewed when it is needed, and under Foxy's figurine a raise that turns around follows behind every two seconds of lowered screen until Bonnie's is back. Up
to AI 40 Nightmare BB, Golden Freddy and Helpy don't come on every raise, and the eyes are too slow to say who did: the light goes on at pans where it only
finds a Nightmare BB who stands, Helpy is clicked unseen, and the next raise sends Golden Freddy away whether he is there or not. XOR (50/20 only) brings
Plushtrap: he is watched on CAM 06 before 65 s or, if XOR comes at 61 s or later, from 135 s on (PublicMemory.late_xor).

``act`` says what it would do in the present situation of every row, so it can both show a night (rows in ``guide`` do as it says) and correct the learner in
his own. It speaks for the monitor always, for doors, mask, light and clicks only around a raise; -1 = no opinion. It sees the desk as the simulator
has it, but nothing of the input delay.
"""

from __future__ import annotations

from typing import List

import torch

from ucnrl.agents.policy import _HEAD_SLICES
from ucnrl.sim.constants import (
    HELPY_FROM,
    MACT_COLLECT_COINS,
    MACT_BUY_PLUSH_BABY,
    MACT_BUY_PLUSH_NBONNIE,
    MACT_BUY_PLUSH_NMANGLE,
    MACT_CAM_8,
    MACT_TF_DOOR_0,
    MACT_DUCT_LURE_L,
    MACT_SYS_DUCTS,
    MACT_BUY_DEATH_COIN,
    MACT_CAM_2,
    MACT_CAM_5,
    MACT_CAM_6,
    MACT_CAM_7,
    MACT_NOOP,
    MACT_RESET_VENT,
    MACT_SYS_CAMS,
    MACT_TOGGLE_MON,
    MACT_USE_DEATH_COIN,
    MACT_ZERO_FLIP,
    MON_FLIP_FRAMES,
    NBB_HIT_LIE,
    NBB_HIT_STAND,
    PAN_SPEED,
    NIGHT_FRAMES,
    OFF_CLICK_BONNET,
    OFF_CLICK_HELPY,
    OFF_DISMISS_EL_CHIP,
    OFF_LOOK_LEFT,
    OFF_LOOK_RIGHT,
    OFF_MUTE_PHONE,
    OFF_TOGGLE_WET_FLOOR,
    OFF_TYPE_LOL,
    OFF_NOOP,
    OFF_OMC_CATCH,
    OFF_PAY_ROCKSTAR_FREDDY,
    PBB_HIDE_FRAMES,
    PBB_SCARE_FRAMES,
    SCROLL_MAX,
    TOOL_GMB,
    TOOL_HEATER,
    TOOL_POWER_AC,
    TOOL_NONE,
    TOOL_POWER_GEN,
    TOTAL_ACTION_LOGITS,
)
from ucnrl.sim.public_memory import DOWN, FALLING, RISING, UP, PublicMemory

_CAMS, _CAM, _COINS, _HAS, _USED, _SCROLL = 45, 48, 14, 15, 16, 147
_PBB, _AD, _MASK, _MASK_ON, _LOCK, _FIG, _DIM, _TEMP, _NM = 83, 96, 24, 25, 33, 59, 17, 11, 86
_GF, _NBB, _FISH, _HELPY, _TB, _TC, _BONNET, _FTC, _JAWS = 66, 87, 88, 89, 61, 63, 108, 97, 107
_LEFT, _FRONT, _SIDE, _BAL, _PAY, _MUSIC_MAN, _PHONE, _LOLBIT = 19, 21, 22, 71, 90, 95, 101, 110


class WindowTeacher:
    sees_all = True
    FIRST = 40  # frame of the first S, if the view has turned (it is locked until frame 52, and Nightmare BB has to be lit before the second raise)
    UNTIL = 3840  # Funtime Foxy is given up on after this frame: from 65 s on only CAM 02 is safe
    AIR = 3000  # frames that a full ventilation lasts
    LAST = 12502  # a reset from this frame on lasts until 15,502: Toy Bonnie, who comes at 15,300, is gone by then, and whoever comes later is too late
    WIDE = 470.0  # the view is turned at least so far to the right (constants.SAFE_PAN, and room for a click that turns it back)
    AIM = (8, 10)  # frames of the flip-up in which a click is chosen: it takes 3 to get there and up to 2 more to begin
    SPARE = 600  # frames of air that are left when it is renewed, up to 40
    COVE = 3300  # until then every raise up to 40 is one on CAM 05
    SEEN = 0  # up to this level the toys are met when they are seen. Counting costs no more nights than seeing, and live the eyes were once 166 frames late, which was a death
    AHEAD = 650  # frames of air that are left when it is first renewed behind the Death Coin, up to 40
    EARLY = 2700  # ... but not before this frame
    BUY = 0  # up to this level the plushie of 1 AM is bought, so that CAM 05 can stay on the screen until 148 s
    MID = 49  # from 41 up to this level Funtime Foxy's coin still comes from Helpy, but behind it the night goes by the rules of the levels below
    BEAT = 49  # up to this level a raise is up 4 to 20 frames behind a half second, not 1 to 27: live S is a frame or two early or late
    # From 41 to FEW CAM 05 stays on the screen until COVE_MID, and from 65 s on the air is renewed in four raises, as late as they can come and between the visits of the toys.
    # Foxy climbs with every one of them, because the screen that comes down behind it brings his figurine back, and from stage 9 on each is his chance in ten: with five or six
    # he took 13 to 20 % of the nights, with four 6 to 11. It leaves no room for a lock: a fish that gets away at the wrong time costs the night
    FEW, COVE_MID, SLOTS = 49, 3480, (4450, 7365, 10290, 13150)
    LOW = PublicMemory.LOW  # up to this level the coins come from the cameras and the eyes are quick enough for whoever comes
    LONG = 24  # frames up that buying, CAM 06, using and CAM 02 take

    def __init__(self, mem: PublicMemory, device, fast: bool = False) -> None:
        self.fast = fast
        self._mem = [mem]  # (not an attribute of its own: its tensors belong to the environment)
        n = mem.n
        z = lambda dt=torch.bool: torch.zeros(n, dtype=dt, device=device)  # noqa: E731
        self.zero, self.quick = z(), z()  # this flip turns around; this raise is a short one
        self.foxy = z()  # Foxy's figurine was on the desk when it was last to be seen
        self.fish, self.lowered = z(torch.long), z(torch.long)  # frames that the fish has been there; of lowered screen since the last S
        self.came = z()  # the screen was up and nothing has sent Golden Freddy away since, if he came
        self.turns, self.calm = z(torch.long), z(torch.long)  # frames of looking that are still to come (left < 0); since the view moved or was told to
        self.pan = z(torch.float32)
        self.hot, self.shoo = z(torch.float32), z()  # Jack-O-Chica's way so far, about (500 = death); both doors are shut against her
        self.jaws = z()  # the air conditioner runs against Nightmare Chica
        self.sits = z(torch.long)  # frames that Helpy has been there
        self.sent = z(torch.long)  # frames in which an S may still be on its way
        self.due = z(torch.long)  # frames in which the fish may be there although nothing can be seen
        self.heat, self.asked = z(torch.long), z(torch.long)  # frames for which the heater stays on; for which Rockstar Freddy has asked in vain
        self.opened, self.vented = z(torch.long), z(torch.long)  # frames since the left door was opened; since the front vent was
        self.bonnie = z()  # Bonnie's figurine stood there when the second window opened: Foxy is at stage 0
        self.dn = z(torch.long)  # frames of lowered screen since the figurine last changed for sure
        self.cool = z()  # the music box is full enough for another tool
        self.face = z(torch.float32)  # how far Nightmarionne had faded in when he was last to be seen, less what he has faded out since
        self.view, self.view_t, self.took = z(torch.long), z(torch.long), z()  # up to 20: camera on the screen, for how many frames, and whether a coin was seen there
        self.crawl, self.fear = z(torch.long), z(torch.long)  # frames for which the front vent stays shut: somebody is there; Phantom Freddy scares
        self.sealed = z(torch.long)  # frames for which the left door and both vents have been shut
        self.threat = z(torch.long)  # the plushie that CAM 02 showed after 1 AM: 1 Nightmare Bonnie, 2 Circus Baby, 3 Nightmare Mangle
        self.hugs_t, self.lost8 = z(torch.long), z()  # frames since Mr. Hugs was seen behind a shut door; Toy Freddy has lost his game
        self.both = z()  # this raise chooses CAM 02 and renews the air
        self.signed = z(torch.long)  # frames until the wet floor sign may be clicked again: a second click behind the first turns it back
        self.horn = z(torch.long)  # frames for which Helpy's horn covers the screen
        self.fled = z()  # Plushtrap was seen to go, on CAM 06
        self.stands = z()  # Nightmare BB was seen to stand and no light has hit him since
        self.desk = z(torch.long)  # frames for which the desk has been in clear view
        self.opened_r = z(torch.long)  # frames since the right door was opened
        self.toy = z(torch.long)  # frames for which a toy that was seen still counts as here
        self.guide = z()  # rows that do as it says
        self.reset(torch.ones(n, dtype=torch.bool, device=device))

    @property
    def owners(self) -> List[object]:
        """What holds tensors between steps (for StepGraph)."""
        return [self]

    @torch.no_grad()
    def reset(self, rows: torch.Tensor) -> None:
        self.zero, self.quick, self.foxy = (x & ~rows for x in (self.zero, self.quick, self.foxy))
        self.cool = self.cool | rows
        self.bonnie, self.dn = self.bonnie & ~rows, torch.where(rows, 0, self.dn)
        self.fish, self.lowered = torch.where(rows, 0, self.fish), torch.where(rows, 0, self.lowered)
        self.came, self.opened = self.came & ~rows, torch.where(rows, 0, self.opened)
        self.turns, self.calm, self.pan = torch.where(rows, 0, self.turns), torch.where(rows, 0, self.calm), self.pan * ~rows
        self.sent, self.due, self.heat, self.asked, self.vented = (torch.where(rows, 0, x) for x in (self.sent, self.due, self.heat, self.asked, self.vented))
        self.face = self.face * ~rows
        self.hot, self.shoo, self.jaws = self.hot * ~rows, self.shoo & ~rows, self.jaws & ~rows
        self.sits, self.toy = torch.where(rows, 0, self.sits), torch.where(rows, 0, self.toy)
        self.crawl, self.fear, self.sealed = (torch.where(rows, 0, x) for x in (self.crawl, self.fear, self.sealed))
        self.signed = torch.where(rows, 0, self.signed)
        self.both, self.lost8 = self.both & ~rows, self.lost8 & ~rows
        self.threat, self.hugs_t = torch.where(rows, 0, self.threat), torch.where(rows, 0, self.hugs_t)
        self.stands, self.fled, self.horn = self.stands & ~rows, self.fled & ~rows, torch.where(rows, 0, self.horn)
        self.desk, self.opened_r = torch.where(rows, 0, self.desk), torch.where(rows, 0, self.opened_r)
        self.view, self.view_t, self.took = torch.where(rows, 0, self.view), torch.where(rows, 0, self.view_t), self.took & ~rows

    @torch.no_grad()
    def observe(self, true_obs: torch.Tensor, cmds: torch.Tensor, info: dict, done: torch.Tensor) -> None:
        """After a step: ``true_obs`` as the simulator has them."""
        self.reset(done)
        mem, on = self._mem[0], lambda k: true_obs[:, k] > 0.5  # noqa: E731
        flash = on(_FTC) | ((mem.frame % 2100 < 135) & (mem.frame > 2100))  # Funtime Chica
        hidden = on(_PBB) | on(_AD) | flash | (mem.pf_js > 0)
        self.fish = torch.where(on(_FISH), self.fish + 1, 0)
        self.opened = torch.where(on(_LEFT), 0, self.opened + 1)
        self.opened_r = torch.where(on(_LEFT + 1), 0, self.opened_r + 1)
        self.hugs_t = self.hugs_t + 1
        self.lost8 = self.lost8 | (self.hugs_t > 985 - 5 * mem.ai)
        self.sealed = torch.where(on(_LEFT) & on(_FRONT) & on(_SIDE), self.sealed + 1, 0)
        cam = true_obs[:, _CAM:_CAM + 8].argmax(1)
        same = (cam == self.view) & (mem.scr == UP)
        self.view, self.view_t = cam, torch.where(same, self.view_t + 1, 0)
        self.took = self.took & same
        gone = ((mem.scr == DOWN) | (mem.scr == FALLING)) & ~hidden & ~on(_HELPY)
        self.sits = torch.where(gone, 0, self.sits + ((self.sits > 0) | (mem.scr == UP)).long())
        self.vented = torch.where(on(_FRONT), 0, self.vented + 1)
        self.lowered = torch.where(mem.scr == RISING, 0, self.lowered + (mem.scr == DOWN).long())
        self.came = (self.came | (mem.scr == UP)) & (mem.scr != RISING) & ~on(_MASK_ON)
        pan = true_obs[:, _SCROLL].float() * SCROLL_MAX
        self.calm, self.pan = torch.where(((pan - self.pan).abs() > 0.5) | (self.turns != 0), 0, self.calm + 1), pan
        clear = (mem.scr == DOWN) & ~hidden & ~on(_MASK) & ~on(_MASK_ON)
        # the first lowering after a lock changes the figurine, 96 times in 100, whether it can be seen or not (the mask, a scare)
        sure = (mem.scr == FALLING) & (mem.scr_t == 1) & (self.dn > torch.where(on(109) & (mem.ai <= self.LOW), 460, 600))
        self.foxy = self.foxy ^ sure
        self.dn = torch.where(sure, 0, self.dn + (mem.scr == DOWN).long())
        # (behind the Minireenas the figurine can't be made out: then the count says whose it is)
        dolls = on(109) & (mem.ai <= self.LOW)
        self.foxy = torch.where(clear & ~dolls, on(_FIG), self.foxy)
        # (Funtime Chica's flash covers the desk for 127 frames of her visit; Helpy's horn for 100, when he has sat there for too long)
        self.horn = torch.where(self.sits == 500 - 5 * mem.ai, 104, (self.horn - 1).clamp(min=0))
        flash = (mem.frame % 2100 < 135) & (mem.frame > 2100)
        clear = (mem.scr == DOWN) & ~(on(_PBB) | on(_AD) | flash | (mem.pf_js > 0) | (self.horn > 0)) & ~on(_MASK) & ~on(_MASK_ON)
        self.desk = torch.where(clear, self.desk + 1, 0)
        self.face = torch.where((mem.scr == DOWN) & ~hidden, true_obs[:, _NM].float(), (self.face - 1.0 / 255.0).clamp(min=0.0))

    NOTES = 45

    def notes(self) -> torch.Tensor:
        """[n, NOTES] between 0 and 1: what it keeps in mind behind ``act``. Not an input of the network: while it learns, it has to be able to say this from its own memory
        (policy.RecurrentHeadNet), because the script goes by it and neither the picture nor the public memory shows it."""
        part = lambda x, m: (x.float() / m).clamp(0.0, 1.0)  # noqa: E731
        flags = (self.zero, self.quick, self.foxy, self.came, self.bonnie, self.cool, self.stands, self.lost8, self.both, self.fled, self.jaws, self.shoo, self.took)
        return torch.stack([x.float() for x in flags]
                           + [part(self.fish, 250), part(self.lowered, 120), part(self.lowered, 600), part(self.dn, 120), part(self.dn, 600), part(self.sits, 500), part(self.sits, 40),
                              part(self.opened, 24), part(self.opened_r, 24), part(self.vented, 24), part(self.sealed, 12), part(self.desk, 40), part(self.turns + 14, 28), part(self.calm, 12),
                              part(self.face, 1), part(self.hot, 500), part(self.heat, 40), part(self.asked, 900), part(self.crawl, 8), part(self.fear, 15), part(self.signed, 20),
                              part(self.horn, 104), part(self.toy, 60), part(self.sent, 3), part(self.due, 250), part(self.hugs_t, 985), part(self.view_t, 45), part(self.view_t, 12),
                              part(self.lowered, 24)]
                           + [(self.threat == k).float() for k in (1, 2, 3)], 1)

    @torch.no_grad()
    def act(self, obs: torch.Tensor, true_obs: torch.Tensor, mask: torch.Tensor, prev: torch.Tensor) -> torch.Tensor:
        """-> [n, heads] what it would do, -1 = no opinion."""
        o, mem = true_obs, self._mem[0]
        warm = o[:, _TEMP] * 60.0 + 60.0
        st, t = mem.scr, mem.scr_t
        f, ai = mem.frame, mem.ai
        on = lambda k: o[:, k] > 0.5  # noqa: E731
        see = lambda k: obs[:, k] > 0.5  # noqa: E731  (as the actor sees it)
        # Three regimes. From 50 on Old Man Consequences can't be caught, and the monitor is free for 5 s at a time. Below, his fish is there for 250 - 5 x AI
        # frames: caught for certain up to 41, on two of three visits at 45, one of three at 49. Up to 40 not every raise brings Golden Freddy,
        # Nightmare BB and Helpy, and the eyes are too slow to say who came. So it does what helps if they came and does no harm if they didn't
        free, sight = ai < 50, ai <= 40
        fast = torch.ones_like(free) if self.fast else torch.zeros_like(free)  # (a tensor, because ``TracedScript`` can't record a tensor & a Python bool)
        lock = 300 + 10 * ai
        left = torch.where(on(_LOCK), 0, mem.free_left)  # frames until the monitor is locked
        soon = torch.where(on(_LOCK), mem.lock_left, 0)  # ... until it is free again
        nibble = (250 - 5 * ai).clamp(min=1)
        fish = see(_FISH)
        left = torch.where(free & ~on(_LOCK), torch.where(fish, (nibble - self.fish).clamp(min=0), mem.free_left + nibble - 2), left)
        coins, has, used = (o[:, _COINS] * 50.0).round(), on(_HAS), on(_USED)
        # (behind the first lock he is caught at every tick, so nothing has to wait for him, unless he stays)
        left = torch.where((ai > 40) & (ai <= self.FEW) & used & (f > 1200) & ~on(_LOCK) & (self.fish < 8), 999, left)
        cams = on(_CAMS)
        cam = torch.where(cams, o[:, _CAM:_CAM + 8].argmax(1), -1)
        low = ai <= self.LOW
        mid = (ai > 40) & (ai <= self.MID)
        new = low | mid
        bank = torch.where(low, (obs[:, _COINS] * 50.0).round(), coins)
        # XOR's Plushtrap (50/20) comes 840 frames after him, kills at the earliest 700 later on a raise that shows another camera than CAM 06, and is gone once he has been
        # watched there for 101 frames, in as many raises as it takes. From 65 s on CAM 06 is a plushie's; he is there in time on 15 of 16 nights
        # (at 50/20 he is sure to come, and XOR isn't always noticed: then a look every 200 frames from 48 s on. Whoever has heard him knows when to look: the looks before that
        # ended 15 of 72 nights with a late XOR)
        self.fled = self.fled | (see(120) & (st == UP) & (cam == 5))
        # He is gone, or there is no time left for him: CAM 02 is chosen in the same raise, because it has to be before 65 s, and until then the toys are met when they are seen
        # (XOR at 61 s or later: 54.8 +- 2.7 % of these nights instead of none. The air is renewed right before he can kill, one more raise leaves CAM 06 on the screen, and it
        # stays down until 135 s)
        late_xor, quiet, last_air, parks, _ = mem.late_xor()
        late_xor = late_xor & low
        quiet, last_air, parks = (x & low & ~self.fled for x in (quiet, last_air, parks))
        home = low & (ai == 20) & used & (cam == 5) & (((f > 3000) & (f < 3900)) | (late_xor & (f > 8100) & (f < 9290)))
        due20 = low & (ai == 20) & used & ~self.fled & (((f > 2900) & ~mem.seen_xor) | mem.seen_pt | (mem.seen_xor & (f - mem.xor_frame > 700))) & (f < torch.where(mem.seen_xor | mem.seen_pt, 3700, 3500))
        due20 = (due20 & ~late_xor) | (late_xor & ~self.fled & (f >= mem.FREE_FROM - 16) & (f < mem.FREE_TO))
        watch = due20 & ((mem.seen_xor & (f - mem.xor_frame > 815)) | mem.seen_pt | ((f > 2900) & ~mem.seen_xor & ((st == UP) | (st == RISING) | (self.lowered > 200))))
        # The plushie that comes at 1 AM (from 65 s on a raise on another camera than CAM 02 is his) costs less than the stages that Foxy climbs behind it: with him bought
        # every raise under Foxy's figurine takes him back to the start until the next one comes at 3 AM
        buyer = ai <= self.BUY
        price = torch.div(ai, 10, rounding_mode="floor") * 5 + 10
        got = buyer & (((self.threat == 1) & mem.bought[:, 0]) | ((self.threat == 2) & mem.bought[:, 2]) | ((self.threat == 3) & mem.bought[:, 1]))
        saves = buyer & used & ~got & (bank < price) & (f < 2500)
        trip = buyer & used & ~got & (bank >= price) & (f > 2706) & (f < 3650)
        until = torch.where(got, 8900, torch.where(mid, torch.where(ai <= self.FEW, self.COVE_MID, torch.where(ai >= 44, 3475 - lock, 3000)), (mem.req_frame + self.AIR - self.AHEAD).clamp(self.EARLY, 3200)))  # so long CAM 05 stays on the screen
        # Without the coin at 45 s: on one night in three Funtime Foxy shows himself then, and he lets whoever has the screen up on CAM 06 in that very frame live. The coins
        # go on afterwards until the plushie is dangerous
        nocoin = low & ~used & (f < 3700)
        eve = nocoin & (f >= 2540) & (f < 2712)
        spree = nocoin | watch | saves | trip  # up to 20 the monitor stays up for the coins that lie on the cameras: a camera chosen anew shows one on two of five
        hunt = ~used & (f < self.UNTIL) & ~low
        chain = hunt & (has | (coins > 9.5))  # everything is there for the Death Coin
        dim = o[:, _DIM]  # (200 - air) / 200 once it shows; 6 frames for one of 500, 3 at 120 degrees
        lasts = torch.where(dim > 0.01, ((1.0 - dim) * torch.where(o[:, _TEMP] > 0.99, 600.0, 1200.0)).long(), self.AIR - (f - mem.req_frame))
        # the next window of the monitor and the one after it; one in which both toys come is no use, they need the mask
        now_end = left + soon + torch.where(on(_LOCK), 300, 0)
        first, second = now_end + lock, now_end + 2 * lock + 300
        use = torch.where(self._free(f + first, ai), first, second)
        cycle = lock + 299
        k = torch.div(f + soon, cycle, rounding_mode="floor")  # the window, from 0; during a lock the next one
        # Air lasts for two windows. Foxy rolls on every raise, so the fewer the better: count back in twos from the first window that can bring the night's
        # last air (50-55: the 13th, 56-64: the 12th, 65-75: the 11th, 76 and 77: the end of the 10th). If that leads to the second window, the coin chain brings the air
        # there and the third needs no raise at all; otherwise the third brings the first one, when he is ready on half of the nights
        # End of the night's last window: without air the screen would come up in it by itself. At 75 a window opens 12 frames before the end, which is too late
        # for that and doesn't count: with the music box on until then, 4 of 100 nights ended in the dark
        closes = 300 + torch.div(NIGHT_FRAMES - MON_FLIP_FRAMES - 4, cycle, rounding_mode="floor") * cycle
        last = torch.where(closes > self.LAST - 7 + self.AIR, closes.clamp(max=NIGHT_FRAMES), self.LAST - 7 + self.AIR)
        goal = -torch.div(-(last - self.AIR + 17 - 300), cycle, rounding_mode="floor")
        chained = goal % 2 == 1
        last = torch.where(free, NIGHT_FRAMES, last)  # (nothing keeps the screen down there once the air is gone)
        air = (f > 400) & (lasts < use + 240) & (f + lasts < last) & ~((k == goal) & (f + MON_FLIP_FRAMES + 1 < self.LAST))
        air = air | (torch.where(chained, (k == 1) & used & (f > lock + 300), k == 2) & (f - mem.req_frame > 700) & (left + soon < 360))
        # (as long as the fish is caught, raise when it is needed, with room for one lock)
        few, slot = mid & used & (ai <= self.FEW), torch.zeros_like(free)
        for a, b in zip(self.SLOTS, (*self.SLOTS[1:], NIGHT_FRAMES)):
            slot = slot | ((f >= a) & (f < b) & (mem.req_frame < a - 60) & ((lasts < 2300) | (f < 5000)))
        # (when the power won't last, one more raise right before it is gone: in the dark the air goes seven times as fast, and what is left of the last raise's is gone in two seconds)
        juice = o[:, 9] * 100.0
        breath = few & (f > 13500) & (juice <= 3.5) & (juice - 1.0 < 0.3 * (NIGHT_FRAMES - f) / 60.0) & (lasts < 2600)
        slot = slot & few & (f + lasts < NIGHT_FRAMES - 45)
        # Up to 40 at fixed times, too (mem.LOW_SLOTS: +1.3 +- 0.4 points at 20, 800 pairs; +1.2 to 1.9 at 1, 10, 32 and 40, 300 pairs each)
        plan = low & used & (f >= 3900) & ~(late_xor & ~self.fled & (mem.xor_frame < 6700))
        planned = torch.zeros_like(free)
        for a, b in zip(mem.LOW_SLOTS, (*mem.LOW_SLOTS[1:], NIGHT_FRAMES)):
            planned = planned | ((f >= a) & (f < b) & (mem.req_frame < a - 60))
        air = torch.where(free, (f > 400) & ~spree & (lasts < torch.where(plan, torch.where(planned, self.AIR, 250), torch.where(low, torch.where((f > until) & (f < 3780) & (cam != 1) & ~got, 2300, torch.where(ai >= 39, 850, 600)), torch.where(sight, self.SPARE, torch.where((ai <= 41) & ~mid, 500, torch.where(few, torch.where((f > until) & (f < 3900) & (cam != 1), 1250, torch.where(slot, self.AIR, torch.where(f < 4300, 1000, 160))), torch.where(mid & used & (f > until) & (f < 3780), 2300, left + lock + 45))))))) & (f + lasts < torch.where(low, NIGHT_FRAMES - 90, NIGHT_FRAMES)) & (~fish | few | (lasts < torch.where(low, 250, 60))), air)
        air = ((air | breath) & ~quiet & ~parks) | last_air
        # Behind the coin chain, if Foxy is at stage 0: CAM 05 is chosen instead of CAM 02, and one more raise shows it as late as his first stage allows.
        # He then starts the next lock from nothing (#1101)
        behind = ~free & (k == 1) & (soon == 0) & (f > lock + 300) & used & self.bonnie & fast
        again = (10 * ai - 699).clamp(min=45)
        waits5 = behind & (cam == 4) & (left > again)
        away = ~hunt & ~spree & (cam != 1) & (f < torch.where(got, 9240, 3840)) & ~waits5  # from 65 s on a raise on another camera than CAM 02 is a plushie's
        # (Rockstar Freddy comes every 30 s and wants five coins: up to 40 they are earned while Foxy is still far away)
        # (until the plushies come CAM 05 stays on the screen, and every raise under Foxy's figurine takes him back to the start)
        cove = (sight | mid) & used & (f < torch.where(new, until, self.COVE)) & ~due20 & ~(low & (cam == 1))
        away = away & ~(due20 & (cam == 5))
        away = away & ~(cove & ((cam == 4) | (new & ~self.foxy)))  # (a look at CAM 05 under Bonnie's figurine would blind it for 5 s and more)
        # A raise comes up on the camera that was chosen in the one before: a click counts one frame too late to save it. So CAM 02 is chosen by a raise that is up before 65 s, or in
        # the 20 s behind the next plushie's hour, in which none of them does anything, and between them no raise comes up on another camera
        calm = lambda x: (x < 3899) | ((x >= 8100) & (x < 9299)) | ((x >= 13500) & (x < 14699))  # noqa: E731
        wrong = (cam != 1) & ~calm(f + MON_FLIP_FRAMES + 2)
        away = away | (~hunt & ~spree & ~waits5 & ~due20 & ~(cove & ((cam == 4) | (new & ~self.foxy))) & (cam != 1) & (((f >= 3840) & (f < 3872)) | ((f >= 8087) & (f < 9250)) | ((f >= 13487) & (f < 14650))))
        want = hunt | air | away | (cove & (cam == 4) & self.foxy & (self.lowered >= 100)) | (sight & ~low & used & (coins < 5) & (f < 6000))
        want = (want & ~quiet) | parks
        # they need the mask, but not at once. Below 60 they come on AI / 60 of the ticks only, but whoever waits to see them is late (19 of 100 nights at
        # 50 with the errors of the eyes), so the mask goes on at every tick
        toys = mem.toy_in.amax(1) > 45
        # (up to 20 seeing them is early enough: whoever has the mask on by 100 frames after they came is rid of them in time. While something hides them, they count as come)
        self.toy = torch.where(see(_TB) | see(_TC), 60, (self.toy - 1).clamp(min=0))
        lately = torch.minimum(f % 840, f % 900)
        covered = on(_PBB) | on(_AD) | on(_FTC) | (mem.pf_js > 0) | ((f % 2100 < 135) & (f > 2100))
        here = (self.toy > 0) | (covered & (f > 800) & (lately > 30) & (lately < 200))
        # (while Plushtrap has to be watched they are met when they are seen: at 50/20 they come on one tick in three, and by count the mask was on from 57 to 63 s, the
        # watch stayed unfinished and he killed on the raise at 64 s, 23 of 288 nights)
        sighted = due20 | home | (late_xor & ~self.fled & (mem.xor_frame < 6700) & (f > 4990) & (f < 5400))  # (the last two raises have to get through)
        here = torch.where((ai > self.SEEN) & ~sighted, toys | see(_TB) | see(_TC), here)
        toys = torch.where(low, here, toys)
        # From 50 on a toy must not hold up the raise without which the air won't last until the next window. At 68 both come so that the whole window at 43 s is spent behind the mask, and
        # Toy Chica ended 58 % of the nights 20 s later, when nobody could wear it any more (21.9 -> 65.2 %). Whoever has worn it since a toy came can do without it for some 85 of the toy's
        # 300 frames: 200 behind the mask send every one away
        stay = ((200 - mem.toy_m) * (mem.toy_in > 0)).amax(1)  # frames until both are gone for sure
        spares = ((mem.toy_in == 0) | (300 - mem.toy_t - torch.where(on(_MASK), 80, 60).unsqueeze(1) >= 200 - mem.toy_m)).all(1)
        toys = toys & ~(~free & used & air & (left > 0) & (lasts < left + lock + 30) & (stay + 75 > left) & spares)
        masked = on(_MASK) | on(_MASK_ON)

        gone = (80 - ai).clamp(min=2)  # Golden Freddy kills in the last of so many frames of lowered screen
        turn = torch.ones_like(gone) if self.fast else (gone - 5).clamp(1, 5)  # S goes out after this one
        u = f + MON_FLIP_FRAMES + 1  # the screen is up (with no input delay)
        beat = u % 30
        # Toy Freddy, Chica at the door and Lefty act on every half second once they are ready, a Freddle comes with every whole one
        # (a short raise is up for one frame, 0 to 2 frames later than ``u``)
        short_ok = torch.where(f < 540, (u % 60 >= 1) & (u % 60 <= 57), (beat >= torch.where(ai <= self.BEAT, 4, 1)) & (beat <= torch.where(ai <= self.BEAT, 20, 27)))
        long_ok = (beat >= 1) & (beat <= 8)
        since = u - mem.scare
        quiet = (since > PBB_SCARE_FRAMES + 1) & (since < PBB_HIDE_FRAMES - 3)  # his scare has faded and he can't come again yet (he only comes when the screen comes up)
        faded = (since > PBB_SCARE_FRAMES + 1)
        after = 2 * MON_FLIP_FRAMES + turn + 6  # flip up, flip down, and Golden Freddy sent away before the lock
        gf = torch.where(sight, self.came, mem.gf)
        # Up to 20 the screen goes up so seldom that there is time to look. The light goes on only when Nightmare BB is seen to stand: then it is right at every pan from
        # 254 px on, and an error of some frames or pixels costs nothing. Lying he is death at the wrong pan, and the player who lights at every raise finds him so
        # (the eyes lose sight of him now and then: he stands until the light has been on him, and for ten seconds BB may have the batteries)
        self.stands = (self.stands | (see(_NBB) & low)) & ~(on(26) & (st == DOWN) & (o[:, _SCROLL] * SCROLL_MAX >= NBB_HIT_STAND))
        nbb = torch.where(low, self.stands, mem.nbb)
        self.crawl = torch.where(see(75) | see(76), 8, (self.crawl - 1).clamp(min=0))
        self.fear = torch.where((mem.ghost <= 45) | (mem.pf_js > 0), 15, (self.fear - 1).clamp(min=0))
        settled = (t >= 5) | ~mem.helpy  # Helpy's click has had its time
        # (a door that has just been opened can't be shut again for 24 frames, and Freddy waits behind the left one)
        # (after a second of shut door he should be gone; below 65 he is often not near enough yet for that before the coin chain)
        watch_left = (f - mem.freddy > 600) | free | ((ai < 65) & (f < lock + 600))
        # With Foxy's figurine on the desk he is ready when the second window opens, from 75 on: the coin chain raises five times and more there. His figurine
        # may change with the first lowering behind 120 frames of lowered screen, 1 time in 3, and then he stands still for the whole lock. That costs two
        # coins, and at 77, where the second window starts later still, as much as it brings
        slow = self.foxy & (ai >= 75) & (ai <= 76) & (f < 300) & fast
        ready = (f >= torch.where(slow & (mem.last_up < 0), 121, self.FIRST)) & ((self.opened >= 17) | on(_LEFT) | ~watch_left | (f < 540)) & ~masked & ~nbb & (left > 0) & (o[:, _SCROLL] * SCROLL_MAX >= 200.0)
        # (the front vent, too, can't be shut again while it opens, and it opens behind every scare of Phantom Freddy's: Ennard or Mangle is in)
        ready = ready & (~sight | on(_FRONT) | (self.vented >= 10) | (f < 540))
        laughs = low & (see(69) | see(70))  # Nightmare Fredbear and Nightmare go when their door is shut for half a second
        ready = ready & (~low | on(_LEFT + 1) | (self.opened_r >= 17)) & ~laughs & ~(spree & ((obs[:, 84] > 0.5) | ((ai >= 8) & (t < 13) & (f > 280)))) & (~low | (ai < 2) | (mem.last_up < 0) | (self.desk >= 40))
        pre = (st == DOWN) & ((low & ~spree) | (mid & used)) & want & (ready | (slot & ~nbb & (left > 0) & ~on(_LOCK))) & ~toys & ~(slot & (self.sealed == 0) & (beat >= 9) & (beat < 21))  # the doors and vents are shut before the S, not behind it
        ready = ready & (~((low & ~spree) | (mid & used)) | (self.sealed >= 12))
        # (if it hasn't changed, the window's last two raises come as late as they can: the last one takes him back to the start)
        next_up = torch.where(st == FALLING, f + 2 * MON_FLIP_FRAMES + 2 - t, u)
        ready = ready & ~(slow & ~gf & (next_up > 214) & (next_up < 267))
        clear = (st == DOWN) & ready
        ghost = mem.ghost  # frames to Phantom Freddy's next scare, which hides the shop
        unseen = (mem.pf_js <= MON_FLIP_FRAMES + 1) & (ghost > MON_FLIP_FRAMES + self.LONG)
        short = ~chain | fast  # with fast the coin is bought and used in raises of one frame, too
        shop = chain & quiet & ~short & (left > after + self.LONG) & unseen  # whoever raises the screen now, on whatever beat, goes for the Death Coin
        go_long = clear & shop & long_ok
        go_short = clear & want & (short | (~(chain & faded & (since < PBB_HIDE_FRAMES)) & ~(chain & ~faded & ~gf))) & short_ok & (left > after + 2) & settled & ~toys
        must = (st == DOWN) & gf & ~(low & toys) & (t >= torch.where(parks & ~toys, 50, torch.where(sight & want & ~toys, 22, turn))) & (left > 0)
        go = torch.where(gf, (go_long | go_short) & (t >= turn), go_long | go_short)
        # after a lock the figurine is ready to change with the next lowering, 96 times in 100: Foxy's goes, for a raise that counts as none
        swap = (st == DOWN) & self.foxy & ~want & ~masked & ~toys & (left > 2 * MON_FLIP_FRAMES) & (f - mem.drop_frame > 600)
        # below 50 there is time for it all night: under Foxy's figurine a raise that counts as none behind every 120 frames of lowered screen
        swap = torch.where(free, (st == DOWN) & self.foxy & ~want & ~masked & ~toys & ~gf & ~fish & (left > 45) & (self.lowered >= torch.where(low & on(109), 460, 120)) & (f > 330), swap)
        # ... and at the end of a window its clock has fired once or twice since: 1 in 3 or 5 in 9 that it is ready to change again
        swap = swap | ((st == DOWN) & self.foxy & ~want & ~masked & ~toys & ~gf & ~free & (left > 0) & (left <= 5) & (self.dn >= 120) & (f > 400) & (f < 6000))
        swap = swap & (free | (f + lasts < last))  # (whoever needs no more air doesn't raise the screen again, and Foxy may do what he likes)
        # (the air is due under Bonnie's figurine with CAM 05 on the screen: the raise would show Bonnie, whose static hides the cove for 20 s, and bring Foxy's figurine. So a raise
        # that counts as none brings it first, and the one behind it takes his progress away)
        about = few & cove & (cam == 4) & ~self.foxy & (self.dn >= 600) & air & (lasts > 200)
        swap = swap | (about & (st == DOWN) & ready & ~gf & ~toys & (left > 45))
        go = go & ~about
        press = go | must | swap
        # (up again until the next tick of 5 or 13 s, on which Nightmare Fredbear, Nightmare, Withered and Rockstar Bonnie or Scrap Baby would come)
        # (Toy Freddy kills on every half second once his door has been open for long enough, 1 in 10: then the screen stays up between two of them)
        half = low & self.lost8 & ~(watch & (mem.xor_frame > 2300) & ~late_xor)  # (after a late XOR there is no time for five short looks)
        rooms = lambda x: torch.where(half, 30 - x % 30, torch.minimum(300 - x % 300, 780 - x % 780))  # noqa: E731
        room = lambda x: torch.where(nocoin & (x < 2540), torch.minimum(rooms(x), 2540 - x), rooms(x))  # noqa: E731
        fetch = clear & spree & settled & ~toys & (room(u) > torch.where(half, 25, 60)) & (room(u - 1) > 1) & (left > 0)
        fetch = torch.where(eve, clear & settled & ~toys & (f >= 2668) & (f <= 2682) & (left > 0), fetch)
        press = torch.where(spree, fetch, press)
        go, must = torch.where(spree, fetch, go), torch.where(spree, (st == DOWN) & gf & ~toys & ~masked & (t >= gone - 14) & (left > 0) & ~fetch, must)
        press = press | (spree & must)
        swap = swap & ~spree & ~(low & nbb)
        go, press = go & ~wrong, torch.where(wrong, must | swap, press)
        decides = st == DOWN
        if self.fast:
            # Near the end of the flip-down the next S is given: read in the second loop of the lowered screen, up 14 after that
            ahead = (st == FALLING) & (t >= 10)
            u2 = f + 2 * MON_FLIP_FRAMES + 2 - t
            b2, wait = u2 % 30, u2 - f  # (``wait``: frames until the screen is up)
            short2 = torch.where(f < 540, (u2 % 60 >= 1) & (u2 % 60 <= 57), (b2 >= torch.where(ai <= self.BEAT, 4, 1)) & (b2 <= torch.where(ai <= self.BEAT, 20, 27))) & (left > wait + torch.where(slow & mem.gf, -2, MON_FLIP_FRAMES + 4))
            go2 = ready & want & short2 & ~toys & ~about
            must2 = gf & ~(sight & want & ~toys) & (left > MON_FLIP_FRAMES + 3 - t)
            go2 = go2 & ~wrong
            given = ahead & (go2 | must2) & ~spree
            press, decides = press | given, decides & (t > 1) | given
            go, must = torch.where(ahead, go2, go), torch.where(ahead, must2, must)
        # (an S that has just gone out stays what it was: a fish that shows up in the meantime once turned a raise that counts as none into a real one)
        decides = decides & ~(sight & (self.sent > 0))
        self.sent = torch.where(press & decides, 3, (self.sent - 1).clamp(min=0))
        self.zero = torch.where(decides, (must | swap) & ~go, self.zero)
        self.quick = torch.where(decides, ~shop & ~spree, self.quick)
        # (masks, ads and a lock can leave room for a single raise between the last look at Foxy and 65 s: it does both)
        self.both = torch.where(decides, ((low & ~spree) | (mid & used)) & go & torch.where(cove, (cam != 4) & self.foxy, (cam != 1) & (f >= until) & (few | (lasts < 2300))), self.both & (st != FALLING))
        farewell = few & ~cove & self.foxy & (cam == 4)  # the last look at Foxy: his progress goes before CAM 02 is chosen

        c2 = ~hunt & (cam != 1) & ~(new & cove & (cam == 4))
        look = hunt & ~chain & self.foxy & (f >= 190) & (f < 330) & (cam != 4) & (self.face < 0.4)  # his progress starts again; under Bonnie's figurine it would cost half a minute of static
        aim = torch.where(chain & has & (cam != 5), MACT_CAM_6, torch.where((chain | (hunt & (f > 600) & ~air)) & ~has & (cam != 6), MACT_CAM_7, torch.where(c2 & ~(air & (f < 3600)), MACT_CAM_2, MACT_RESET_VENT)))
        self.bonnie = torch.where((f > 1000) & (soon > 0) & (f < lock + 300), ~self.foxy, self.bonnie)
        aim = torch.where(cove & (cam != 4) & ~(new & air & ~self.foxy), MACT_CAM_5, aim)
        if self.fast:  # a camera chosen behind one raise is on the screen in the next: CAM 05 for Foxy in the first window's last one, CAM 07 behind that
            aim = torch.where(hunt & ~chain & (f >= torch.where(slow, 274, 225)) & (f <= 600) & cams, torch.where(look & (f < 250), MACT_CAM_5, torch.where(cam != 6, MACT_CAM_7, aim)), aim)
            # with Foxy's figurine on the desk CAM 05 from the first raise on: every raise there takes him back to the start (#1101)
            aim = torch.where(hunt & ~chain & cams & self.foxy & (f < torch.where(slow, 274, 250)), torch.where((cam != 4) & (self.face < 0.4), MACT_CAM_5, MACT_RESET_VENT), aim)
            aim = torch.where(behind & (cam != 4) & ~air & (left > again + 45), MACT_CAM_5, aim)
            look = torch.zeros_like(look)
            # (the way to Reset Ventilation turns the view all the way to the right: up to 40 only for air. Without a click S goes out when the screen is up)
            aim = torch.where(sight & (aim == MACT_RESET_VENT) & ~air & (lasts > 900), MACT_NOOP, aim)
            aim = torch.where(chain & has & (cam == 5), MACT_USE_DEATH_COIN, torch.where(chain & ~has & (cam == 6), MACT_BUY_DEATH_COIN, aim))
        # (S for turning around has to be out well before the screen is up: in the last frame it lowers a raised one)
        # (and once it is out, by whatever thought of his own, he has to leave the monitor alone: a click behind it would let the screen come up)
        aim = torch.where(parks, MACT_CAM_6, aim)
        turns = self.zero | mem.turned
        # (Nightmarionne's third place lies on the button of CAM 05: the pointer goes there late. Behind the click S would lower the screen before the
        # camera has changed, so it waits for the screen)
        late = torch.where((t >= 7) & (t <= 10), MACT_CAM_5, MACT_NOOP)
        rising = torch.where(turns, torch.where(~mem.turned & (t <= 7), MACT_ZERO_FLIP, MACT_NOOP), torch.where(look & cams, late, torch.where(t <= 5, torch.where(cams | (aim == MACT_RESET_VENT), aim, MACT_RESET_VENT),
                                                                   torch.where(self.quick, MACT_TOGGLE_MON, MACT_NOOP))))
        if self.fast:
            # The pointer leaves for its target late: Nightmarionne covers most buttons at one of his places or another, and ten frames of waiting there on
            # each raise were his death blow in the first 25 s on 2 of 14 nights at 70 and 1 of 3 at 76 (live, 2026-12-26/27)
            rising = torch.where(~turns, torch.where(t < self.AIM[0], MACT_NOOP, torch.where(t <= self.AIM[1], torch.where(cams | (aim == MACT_RESET_VENT), aim, MACT_RESET_VENT),
                                                                                              torch.where(self.quick, MACT_TOGGLE_MON, MACT_NOOP))), rising)
            # While the air needs no reset: S alone, and the pointer stays where it is. Every flick to the button and back crosses Nightmarionne's third
            # place, and with one on each of the coin chain's raises he killed at 24 s (3 of 3 live nights, 2026-12-27)
            rising = torch.where(~turns & self.quick & cams & (aim == MACT_RESET_VENT) & ~(air & (f > 600)), MACT_TOGGLE_MON, rising)
        blind = on(_PBB) | on(_AD)
        lower = self.quick | blind | ((f % 30 >= 26) & ((t > 6) | ~chain)) | (left < 36)
        job = torch.where(~cams, MACT_SYS_CAMS,
                          torch.where(chain & has, torch.where(cam != 5, MACT_CAM_6, MACT_USE_DEATH_COIN),
                                      torch.where(chain, torch.where(cam != 6, MACT_CAM_7, MACT_BUY_DEATH_COIN),
                                                  MACT_TOGGLE_MON)))  # (CAM 02 is for the next short raise: whoever waits at the open duct counts the raised frames)
        raised = torch.where(lower, MACT_TOGGLE_MON, job)
        mon = torch.where((st == DOWN) | (fast & (st == FALLING)), torch.where(press, MACT_TOGGLE_MON, MACT_NOOP),
                          torch.where(st == RISING, rising, torch.where(st == UP, raised, MACT_NOOP)))

        # The coins on the cameras: CAM 07, where the shop is, and CAM 02 by turns (CAM 05 instead under Foxy's figurine: he starts again)
        lies = mask[:, _HEAD_SLICES[9][0] + MACT_COLLECT_COINS]
        self.took = self.took | (lies & (st == UP))
        turn_to = torch.where(cam == 6, torch.where(self.foxy, MACT_CAM_5, MACT_CAM_2), MACT_CAM_7)
        # (from AI 20 on Phantom BB and Phantom Mangle come on so many raises that the first two clicks, a tab and a camera, send them away unseen)
        done = self.took | (self.view_t >= 12) | (self.view == 0) | ((ai >= 20) & (self.view_t >= t - 1))
        buys = torch.where(has, torch.where(cam != 5, MACT_CAM_6, MACT_USE_DEATH_COIN), torch.where(cam != 6, MACT_CAM_7, MACT_BUY_DEATH_COIN))
        # Mr. Hugs: seen on CAM 08 and shut in every now and then while there is much to collect
        shown = (obs[:, 114] * 3.0).round().long() * ((cam == 1) & (st == UP) & (f > 2706) & (f < 8000))
        self.threat = torch.where((self.threat == 0) & (shown > 0), shown, self.threat)
        stands8, shuts8 = obs[:, 126:129], obs[:, 129:132]
        there8 = (cam == 7) & (st == UP) & (stands8.amax(1) > 0.5)
        right8 = there8 & (shuts8.amax(1) > 0.5) & (stands8.argmax(1) == shuts8.argmax(1))
        self.hugs_t = torch.where(right8, 0, self.hugs_t)
        slow8 = saves | (low & ~used & ~has & (f > 520) & (bank < 8))
        door8 = slow8 & (cam == 7) & ~right8 & (self.hugs_t > 60) & (self.view_t < 45)
        turn_to = torch.where(slow8 & ~self.lost8 & (self.hugs_t > 420) & (cam != 7), MACT_CAM_8, turn_to)
        plush = torch.where(self.threat == 1, MACT_BUY_PLUSH_NBONNIE, torch.where(self.threat == 2, MACT_BUY_PLUSH_BABY, MACT_BUY_PLUSH_NMANGLE))
        done = done & ~door8
        shops = torch.where(has | (~used & (bank > 9.5)), buys, torch.where(lies, MACT_COLLECT_COINS, torch.where(done, turn_to, MACT_NOOP)))
        shops = torch.where(door8 & there8, MACT_TF_DOOR_0 + stands8.argmax(1), shops)
        shops = torch.where((ai >= 20) & cams & (t <= 2) & ~has, MACT_SYS_CAMS, shops)
        shops = torch.where(trip, torch.where(self.threat == 0, torch.where(cam == 1, MACT_NOOP, MACT_CAM_2), torch.where(cam == 6, plush, MACT_CAM_7)), shops)
        shops = torch.where(watch, torch.where(cam != 5, MACT_CAM_6, torch.where(lasts < 1200, MACT_RESET_VENT, MACT_NOOP)), shops)
        shops = torch.where((lasts < 1400) & ~has & (t >= 4) & ~door8, MACT_RESET_VENT, shops)
        shops = torch.where(has & (lasts < 2700) & cams, MACT_RESET_VENT, shops)  # (the night's first air ends at 50 s, when a lock or a mask may be in the way)
        # (a lure on the side of the open duct holds Happy Frog, Mr. Hippo and Pigpatch for the whole night)
        lures = low & (ai >= 12) & (o[:, 29] < 0.5) & (self.view_t >= 1)
        shops = torch.where(lures, torch.where(on(47), MACT_DUCT_LURE_L, MACT_SYS_DUCTS), torch.where(~cams, MACT_SYS_CAMS, shops))
        shops = torch.where(eve & ~has, torch.where(cam != 5, MACT_CAM_6, MACT_NOOP), shops)
        shops = torch.where((~eve & (room(f) <= torch.where(half, 5, 8))) | (eve & (f >= 2705)) | here, MACT_TOGGLE_MON, torch.where(~eve & ~half & (room(f) <= 14), MACT_NOOP, shops))
        mon = torch.where(spree & (st == UP), shops, torch.where(spree & (st == RISING) & ~turns, torch.where((t >= 8) & (t <= 10) & cams & half, torch.where(watch, torch.where(cam != 5, MACT_CAM_6, MACT_NOOP), torch.where(trip, torch.where(self.threat == 0, torch.where(cam == 1, MACT_NOOP, MACT_CAM_2), torch.where(cam == 6, MACT_NOOP, MACT_CAM_7)), turn_to)), MACT_NOOP), mon))

        mon = torch.where(self.both & (st == RISING), torch.where((t >= self.AIM[0]) & (t <= self.AIM[1]) & ~farewell, torch.where(cove, MACT_CAM_5, MACT_CAM_2), MACT_NOOP), mon)
        there = torch.where(cove, cam == 4, cam == 1)
        mon = torch.where(self.both & (st == UP), torch.where(t > 14, MACT_TOGGLE_MON, torch.where(~there, torch.where(cove, MACT_CAM_5, MACT_CAM_2), torch.where(air | (~cove & (lasts < torch.where(few, 1250, 2300))), MACT_RESET_VENT, MACT_TOGGLE_MON))), mon)

        mon = torch.where(home & (st == UP) & (self.fled | (f >= torch.where(late_xor, 9200, 3690))), MACT_CAM_2, mon)

        # The other heads. Usage counts squared and the music box alone takes nine tenths of the power, so everything else is on for as few frames
        # as will do: shut counts from the moment the key is pressed, and only the frames with the screen up have to be covered.
        shut = (((st == RISING) & (t >= torch.where(f < 540, 5, 8))) | (st == UP)) & ~turns
        # As the actor hears her. Labelled by the truth, the network shut both doors on her tick, before anybody can know the side: twice the time with
        # a door shut, 6 % of the power, and two nights ended at 255 s in the dark (live, 2026-12-26)
        stay = shut & spree & (f < 1480)
        shut = shut & ~stay
        ballora = lambda k: (obs[:, k] * 170.0 > 25.0) | (o[:, k] * 170.0 > 80.0)  # noqa: E731
        first_lock = torch.where(free, (f > 1150) & (f < 1222), (f < lock + 600) & (soon <= 78) & (mem.freddy < lock + 234)) & (f > 600)  # Freddy is sent back before the second window, and leaves a coin
        # a door takes 22 frames to shut and 24 to open and can't turn around: what the next raise needs shut stays shut
        # (that raise waits for the last moment with CAM 05 on the screen: at 77 for a few frames only, and a door let go meanwhile was opening when it came.
        # Rockstar Chica ended 7 of 100 nights there)
        more = (st != DOWN) | gf | (want & (t <= 12) & (left > after)) | (behind & (cam == 4) & (left <= again + 30))
        left_door = ballora(_BAL) | first_lock | ((shut | ((low | (mid & used)) & (st == RISING) & ~turns) | (on(_LEFT) & more)) & (f > 540) & watch_left)
        signs = on(27)  # the wet floor sign stands on the right: Rockstar Chica only comes on the left, where the door is shut on every raise
        left_door = left_door | (low & see(69)) | pre
        # (both doors shut for a moment take Jack-O-Chica back to the start, but only below 100 degrees)
        jack = sight & (warm > 90.0) & (warm < 100.0) & (f % 480 < 32) & (st == DOWN)
        # From 41 on: above 90 degrees she comes AI - 1 of 500 steps a second nearer on average, and both doors shut take 10 a frame off
        both = on(_LEFT) & on(_LEFT + 1) & (warm < 100.0)
        self.hot = torch.where(both, self.hot - 10.0, self.hot + (warm > 90.0) * (ai - 1.0) / 60.0).clamp(min=-50.0)
        self.shoo = (ai > 40) & (warm < 99.5) & torch.where(self.shoo, self.hot > -30.0, self.hot > 180.0)
        jack = jack | (self.shoo & (st == DOWN))
        left_door = left_door | jack
        right_door = jack | ballora(_BAL + 1) | ((shut | (on(_LEFT + 1) & more)) & (f > 1500) & ((cam != 1) | spree) & ~(new & signs))
        right_door = right_door | (low & see(70)) | (pre & (cam != 1) & ~signs)
        hour = low & ~used & (f >= 2680) & (f < 2745)  # Nightmare Fredbear and Nightmare come on that tick, too
        left_door, right_door = left_door | hour, right_door | hour
        # Phantom Freddy's scare opens the way for the crawlers for one frame (46). A vent that is still opening then can't be shut, so it stays shut if he is close
        # (``want`` can end with the S: a vent let go then opens under the raise, and can't be shut again in time)
        front = shut | (on(_FRONT) & sight & (st == RISING) & ~turns) | (on(_FRONT) & ((f >= 1300) | fast) & want & (left > 0) & ~low) | ((mem.pf_js >= 45) & (mem.pf_js <= 56)) | (on(_FRONT) & ((mem.pf <= 45) | (mem.pf_js >= 46)))
        afton = f % 1740
        # (raise upon raise there are 28 frames for 12 of shutting, 12 of opening and the player's own delays: opened in between, it was open again at the
        # fourth or the tenth raise, and BB took the light with which Nightmare BB is laid down (3 of 4 live nights, 2026-12-27))
        side = shut | (on(_SIDE) & fast & ((want & (left > 0)) | (afton >= 1740 - 45))) | ((f > 1000) & ((afton >= 1740 - 4) | (afton <= (131 - 3 * ai).clamp(min=1))))
        front, side = front | (stay & (f > 900)), side | stay
        front = front | (mid & (pre | (used & (st == RISING) & ~turns))) | (low & (((st == RISING) & ~turns & (f > 900)) | ((self.crawl > 0) & (ai <= 20)) | ((self.fear > 0) & (f > 700) & (ai <= 20)) | pre))
        side = torch.where(low, stay | shut | (st == RISING) | pre | (spree & (f > 20) & (ai <= 20)) | see(73) | ((f > 1000) & ((afton >= 1740 - 10) | (afton <= 140 - 3 * ai))), side | (mid & (pre | (used & (st == RISING) & ~turns))))
        # some light in the first lock puts the scare off that would hide the shop when the Death Coin is due
        due = ghost - soon  # frames after the second window has opened
        pan = o[:, _SCROLL] * SCROLL_MAX
        at_desk = (st == DOWN) | (st == FALLING)
        # Up to 40 he may just as well lie there, and nobody can tell in time (the eyes take 4 to 40 frames, and miss him at first one time in seven). At
        # these pans the light finds him if he stands and misses him if he lies, so nobody has to know
        safe = (pan >= NBB_HIT_STAND) & (pan <= NBB_HIT_LIE[0][0] - 1.0) & (self.turns == 0) & (self.calm >= 1)
        # The call at every 20 s tick can be muted for 300 - 2 x AI frames, and that takes 14 with a clear view. If Phantom Freddy scares in the part in which it
        # is just coming free behind Phantom BB, nobody gets to it (5 of 37 nights at 75, 180 s): some light puts him off until the click is done
        spot = (f + ghost) % 1200 - (300 - 2 * ai)
        calls = (st == DOWN) & (ai >= 41) & (f > 1000) & (ghost < 120) & (spot >= -80) & (spot <= -38)
        light = calls | torch.where(low, nbb & (st == DOWN) & (pan >= NBB_HIT_STAND) & (pan <= 330.0), nbb & at_desk & (~sight | safe)) | ((st == DOWN) & (soon > 0) & (f < lock + 300) & (due > 40) & (due < 185))
        light = light | (low & (obs[:, 84] > 0.5) & ((st == DOWN) | ((st == FALLING) & (t >= 6))) & safe & (pan <= 315.0))
        # Every trip to the mask bar crosses one of Nightmarionne's places, and four in a short time are death if he stands there: if the other one is
        # about to come, the mask stays on
        near = torch.minimum(840 - f % 840, 900 - f % 900) <= 100
        stays = torch.where(low & ((ai <= self.SEEN) | sighted), here, mem.toys | (on(_MASK) & near & (f > 800)))
        # (while he is to be seen, a trip that can wait waits)
        ghosted = o[:, _NM] > 0.3
        stays = torch.where(on(_MASK), stays | (ghosted & ~(want & (left + soon < 420)) & (f > 800)), stays & (~ghosted | toys))
        put_on = stays & ~(want & ~toys & (left > after)) & (st == DOWN) & ~gf & ~(go | must)
        put_on = put_on | (low & here & (st == DOWN))
        # if the lock catches Golden Freddy on the desk, only the mask is left, and it is fast enough up to 69
        put_on = put_on | ((st == DOWN) & gf & on(_LOCK) & (ai < 70))
        # One press for Helpy, then hands off: Nightmarionne may be anywhere a restless pointer goes, and 17 frames of him are death at AI 70
        # The view: far enough right to light Nightmare BB, no farther, or the way to the mask bar crosses two of Nightmarionne's six places
        # (on its way to Reset Ventilation the pointer turns the view all the way to the right: back again while the monitor is locked)
        if self.fast:  # far to the right all night: from there the pointer rests where none of Nightmarionne's places reaches, and nobody has to know where he stands
            # (farther still in the coin chain, where the pointer goes back and forth: there he covers least of the way to Helpy)
            wide = torch.where((f > lock + 180) & (f < lock + 700) & (ai >= 60), 541.0, self.WIDE)
            office = torch.where(at_desk & (pan < wide), OFF_LOOK_RIGHT, OFF_NOOP)
        else:
            office = torch.where(at_desk & (pan < NBB_HIT_STAND), OFF_LOOK_RIGHT, torch.where((st == DOWN) & ((soon > 40) | (~want & ~gf & ~nbb & (t > 12))) & (pan > 390.0), OFF_LOOK_LEFT, OFF_NOOP))
        # (up to 40 the light needs the view within 82 px, two frames of turning: a turn is counted out beforehand, three frames to the edge and one for
        # every 40 px, and the next one waits until this one has been seen to end)
        steps = torch.round((295.0 - pan) / PAN_SPEED)
        steps = torch.where(steps == 0, torch.sign(295.0 - pan), steps)
        # Up to LOW the view rests far to the right, like above 40: at pans from 220 to 360 every spot for the pointer lies on one of Nightmarionne's places. It turns to the
        # middle only for the light on a Nightmare BB who is seen to stand, or on three Freddles: the eyes see him twice a night when he isn't there, and there the light can't kill
        peek = low & (st == DOWN) & (self.stands | (obs[:, 84] > 0.5))
        self.turns = torch.where(low & ~peek, 0, self.turns)
        starts = sight & (~low | peek) & at_desk & (self.turns == 0) & (self.calm >= 4) & ((pan < 262.0) | (pan > torch.where(low, 316.0, 328.0))) & (f >= 49) & (~masked | (low & on(_MASK) & on(_MASK_ON))) & ~((st == FALLING) & (t <= 5) & mem.helpy)
        self.turns = torch.where(starts, (steps + 3 * torch.sign(steps)).long(), self.turns)
        office = torch.where(sight & (~low | peek), torch.where(at_desk & (self.turns > 0), OFF_LOOK_RIGHT, torch.where(at_desk & (self.turns < 0), OFF_LOOK_LEFT, OFF_NOOP)), office)
        pays = (coins >= 5) & ~(buyer & ~got & (f < 3650) & (coins < price + 5))  # (what the plushie costs isn't given away: the heater sends Rockstar Freddy off, too)
        sign = low & (st == DOWN) & (t >= 3) & (f > 330) & ~on(27) & (self.signed == 0) & ~masked & (office == OFF_NOOP) & mask[:, _HEAD_SLICES[8][0] + OFF_TOGGLE_WET_FLOOR]
        self.signed = torch.where(sign, 20, (self.signed - 1).clamp(min=0))
        office = torch.where(sign, OFF_TOGGLE_WET_FLOOR, office)
        office = torch.where((st == DOWN) & (obs[:, _LOLBIT] > 0.5), OFF_TYPE_LOL, office)  # (Dee Dee may bring him; his noise lets Music Man out in 6 s)
        office = torch.where((st == DOWN) & on(_PAY) & pays, OFF_PAY_ROCKSTAR_FREDDY, office)
        office = torch.where((st == DOWN) & (obs[:, _PHONE] > 0.5), OFF_MUTE_PHONE, office)  # (what is clicked has to be seen; at 140 s Funtime Chica's
        # flash hides both buttons, and at AI 76 this one is gone 20 frames later)
        # (his second and fourth place lie on Helpy or on the way there: three and two frames of him a click, 17 are death)
        waits = (st == DOWN) & mem.helpy & (self.face < 0.45) & (o[:, _SCROLL] * SCROLL_MAX >= HELPY_FROM)
        if self.fast:
            waits = (st == FALLING) & (t >= 2) & mem.helpy & (self.face < 0.45) & (pan >= HELPY_FROM)
            # Every trip to him crosses Nightmarionne's places, and seven in a row are death at the second one (7 of 45 live nights at 70, 24 s). So once there
            # are ten coins he may sit there as long as raises follow, but not until he blows his horn. (Below 60 the coins he pays there are needed: with
            # fewer than five Rockstar Freddy gets the heater instead, and Jack-O-Chica comes: 2 % of the nights at 50)
            patience = (500 - 5 * ai).clamp(min=30)
            follows = want & (left > after + 14) & ~toys & (ai >= 60) & (f > 600) & (f < lock + 700)
            waits = waits & ~(follows & ~(hunt & ~has & (coins < 9.5)) & (self.sits + 40 < patience))
            late_click = (st == DOWN) & see(_HELPY) & (self.sits + 45 > patience) & (self.face < 0.45) & (pan >= HELPY_FROM) & ~masked & (f > 600) & (ai >= 60)
        office = torch.where(waits & (t <= 5), torch.where(t <= (3 if self.fast else 2), OFF_CLICK_HELPY, OFF_NOOP), office)
        if self.fast:
            office = torch.where(late_click, OFF_CLICK_HELPY, office)
        office = torch.where(low & (st == DOWN) & (t <= 60) & see(_HELPY) & (self.face < 0.45) & (pan >= HELPY_FROM) & ~masked, OFF_CLICK_HELPY, office)
        bonnet = (st == DOWN) & see(_BONNET)
        office = torch.where(bonnet, OFF_CLICK_BONNET, office)  # (Dee Dee may bring him, too)
        covered = on(_PBB) | on(_FTC) | (mem.pf_js > 0) | ((f % 2100 < 135) & (f > 2100))  # by a scare or a flash
        expects = mem.fish_due if mem.version >= 11 else torch.zeros_like(free)  # (C from shortly before his tick on)
        self.due = torch.where(mem.free_left <= 1, nibble, (self.due - 1).clamp(min=0)) * ~(fish | on(_LOCK))
        office = torch.where(free & (fish | (mem.free_left <= 1) | expects | (sight & covered & (self.due > 0))) & ~(low & bonnet & (f % 6 < 2)), OFF_OMC_CATCH, office)  # C, over and over: it works in the first frame in which the fish touches the target
        office = torch.where(on(_AD) & ~(expects & (f % 2 == 0)), OFF_DISMISS_EL_CHIP, office)
        turned = sight & (~low | peek)
        self.turns = self.turns - (office == OFF_LOOK_RIGHT).long() * turned + (office == OFF_LOOK_LEFT).long() * turned
        # The music box loses 16 % a second and wins 5 with its tool; empty, it lets the puppet out, who uses up the air in seconds. Full, it can spare
        # the tool for a while when the monitor is free: for the generator with the fan, which costs nothing together, or against the heat for the
        # air conditioner. (Above 90 degrees Jack-O-Chica comes, and the music box after it adds 16.) At the end of the night it may run out
        # (at 20 the heater and the generator need its time before Plushtrap: until 65 s it is wound again from 40 on, while nothing is shut)
        # (empty, it takes 60 of 500 units of air a second more: it has to last until what is left of the air reaches into the night's last lock)
        hold = (last + 10 - 428.6 - mem.req_frame / 7.0) * 7.0 / 6.0
        enough = mem.box * 30.0 / (ai // 10 + 1) >= hold - f
        self.cool = enough | (sight & (mem.box <= 0.0)) | torch.where(self.cool, mem.box > torch.where((ai == 20) & (f < 3900) & (st == DOWN) & ~(left_door | right_door | front | side), 40.0, 16.0), ((mem.box >= 95.0) & ((left > 0) | (soon <= 10))) | (mem.box >= 99.5))
        # (a call that nobody muted makes both of them loud enough for Music Man: 20 % of the nights at AI 76, in the long lock at the end)
        # The office may be warm at the end: once the box needs no more music, only what would go above 90 degrees is cooled
        rest = (NIGHT_FRAMES - f) / 60.0
        line = torch.where(enough & ~sight, (90.0 - rest).clamp(min=65.0), 65.0 + 8.0 * f / NIGHT_FRAMES)
        # Usage counts squared, and the generator takes one thing off before that: a door shut beside the music box costs 9 a tick, beside the generator 1. So
        # the generator runs whenever something is shut, and the box spares that time in its next pause. 5 % of the power at 70 to 76
        n_shut = left_door.long() + right_door.long() + front.long() + side.long()
        busy = ((n_shut >= 1) & (~sight | low)) | (low & (st == UP))
        ac = self.cool & (warm > line) & (o[:, _MUSIC_MAN] < 0.5) & (~busy | (warm > 84.0))
        gen = self.cool & ~ac & (o[:, _MUSIC_MAN] < (0.3 if self.fast else 0.5))
        # Nightmare Chica (Dee Dee brings her) kills 710 frames after she came; the air conditioner takes four of them back a frame, until she is gone
        jaws = obs[:, _JAWS]
        self.jaws = ((jaws > 0.2) | (self.jaws & ((jaws > 0.0) | (st != DOWN)))) & (mem.box > 8.0)
        ac = ac | self.jaws | (low & (warm > 84.0) & (mem.box > 25.0))
        gen = (gen | (busy & ~ac & (mem.box > torch.where(low & (ai >= 20) & ((st == RISING) | (st == UP)), 12.0, 24.0)) & (o[:, _MUSIC_MAN] < 0.5))) & ~self.jaws
        tool = torch.where(ac, TOOL_POWER_AC, torch.where(gen, TOOL_POWER_GEN, torch.where(self.cool, TOOL_NONE, TOOL_GMB)))
        # Rockstar Freddy wants five coins; whoever hasn't got them turns the heater on until he goes
        asks = (obs[:, _PAY] > 0.5) & ~pays
        # (he goes only if it has run for a second without a break, and the eyes lose sight of him now and then. It takes a few seconds, in which the music box
        # must not run empty; he waits for 27)
        self.asked = torch.where(asks, self.asked + 1, torch.where(self.heat > 0, self.asked, 0))
        spare = (mem.box > torch.where(low, 25.0, 55.0)) | ((self.heat > 0) & (mem.box > 12.0)) | (self.asked > 900)
        spare = spare & ~(low & (warm > 86.0) & (self.asked < 900))
        self.heat = torch.where(asks & spare, 40, torch.where(spare, (self.heat - 1).clamp(min=0), 0))
        # (above 40, too: at once, with the box nearly empty, he let the puppet out at 65 to 67 before 48 s, and the air was gone at 54 s. The coins for him come meanwhile)
        tool = torch.where((self.heat > 0) & ~pays, TOOL_HEATER, tool)
        # The heater takes Pigpatch, Mr. Hippo, Nedd Bear and Orville back to the top of the ducts before Plushtrap has to be watched
        warms = low & (ai == 20) & mem.seen_xor & ~self.fled & (f - mem.xor_frame > 640) & (f < 3700) & ((st == DOWN) | (st == RISING)) & (warm < 82.0) & (mem.box > 18.0)
        warms = warms | (late_xor & ~self.fled & (f > 7930) & (f < 9000) & ((st == DOWN) | (st == RISING)) & (warm < 86.0) & (mem.box > 20.0))
        tool = torch.where(warms, TOOL_HEATER, tool)
        fan = gen & ~warms & torch.where(sight, ~shut, (n_shut <= 1) & ~(enough & (warm + rest < 88.0))) & (warm > 61.0)
        # (beside the music box it is a little dearer than the air conditioner for the same degrees, but that one takes the box's time)
        fan = fan | (~sight & ~self.cool & ~gen & (n_shut < 1) & (warm > 82.0 + 4.0 * f / NIGHT_FRAMES) & (o[:, _MUSIC_MAN] < 0.3) & (tool != TOOL_HEATER))
        # (2 to 7 of 100 nights ended in the dark in their last ten seconds: the fan beside the music box costs 0.4 % a second)
        fan = fan & ~(few & (self.cool == 0) & (o[:, 9] * 100.0 < 0.3 * rest + 3.0) & (warm < 89.0))
        fan = fan & ~(low & (st == UP))
        out = torch.stack([x.long() for x in (left_door, right_door, front, side, fan, tool, put_on, light, office, mon)], 1)
        legal = mask.gather(1, (_HEAD_SLICES[9][0] + mon).unsqueeze(1))
        out[:, 9:] = torch.where(legal, out[:, 9:], MACT_NOOP)
        out[:, 8] = torch.where(mask.gather(1, (_HEAD_SLICES[8][0] + out[:, 8]).unsqueeze(1)).squeeze(1), out[:, 8], OFF_NOOP)
        return torch.where((ai > 0).unsqueeze(1), out, -1)

    @staticmethod
    def _free(start: torch.Tensor, ai: torch.Tensor) -> torch.Tensor:
        """Whether a window that opens at this frame has room for an S. Toy Chica comes every 14 s and Toy Bonnie every 15 s; either can wait for the mask for
        45 frames, and is gone after 160 as a rule."""
        at = start.unsqueeze(1) + torch.arange(0, 241, 10, device=start.device)
        there = lambda x, p: (x % p > 45) & (x % p < 160) & (x > p)  # noqa: E731
        return (~there(at, 840) & ~there(at, 900) & ~there(at + 10, 840) & ~there(at + 10, 900)).any(1) | (ai < 40)

    def force(self, mask: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        """The action mask with only the label's action left where a row is guided and the label is legal."""
        parts = []
        for h, (a, b) in enumerate(_HEAD_SLICES):
            want = torch.arange(b - a, device=mask.device).unsqueeze(0) == label[:, h:h + 1]
            does = self.guide & (want & mask[:, a:b]).any(1)
            parts.append(torch.where(does.unsqueeze(1), want, mask[:, a:b]))
        out = torch.cat(parts, 1)
        assert out.shape[1] == TOTAL_ACTION_LOGITS
        return out


class TracedScript:
    """The script for one row, recorded as one call (as sim/reflex.TracedReflex): a few hundred small steps took the live player 5 ms a decision."""

    def __init__(self, script: WindowTeacher, obs_dim: int) -> None:
        self.script, mem = script, script._mem[0]
        script.guide[:] = True
        names = lambda o: [k for k, v in vars(o).items() if isinstance(v, torch.Tensor)]  # noqa: E731
        self.own, self.mem = names(script), names(mem)

        def call(obs, mask, prev, *state):
            for o, k, v in zip([script] * len(self.own) + [mem] * len(self.mem), self.own + self.mem, state):
                setattr(o, k, v)
            out = script.act(obs, obs, mask, prev)
            return (out, script.force(mask, out), *(getattr(script, k) for k in self.own))

        now, n = self._state(), mem.n
        with torch.no_grad():
            args = torch.zeros(n, obs_dim), torch.ones(n, TOTAL_ACTION_LOGITS, dtype=torch.bool), torch.zeros(n, len(_HEAD_SLICES), dtype=torch.int64)
            self._call = torch.jit.trace(call, (*args, *now), check_trace=False)
            self._keep(now)
            for _ in range(5):  # (it is compiled in its first calls, which take a second)
                self._call(*args, *now)

    def _state(self) -> list:
        return [getattr(self.script, k) for k in self.own] + [getattr(self.script._mem[0], k) for k in self.mem]

    def _keep(self, state) -> None:
        for o, k, v in zip([self.script] * len(self.own) + [self.script._mem[0]] * len(self.mem), self.own + self.mem, state):
            setattr(o, k, v)

    def reset(self, rows: torch.Tensor) -> None:
        self.script.reset(rows)

    def observe(self, *a) -> None:
        self.script.observe(*a)

    @torch.inference_mode()
    def act(self, obs: torch.Tensor, mask: torch.Tensor, prev: torch.Tensor) -> tuple:
        """-> ([n, heads] what it would do, -1 = no opinion; the action mask with only that left where it is legal)."""
        label, forced, *state = self._call(obs, mask, prev, *self._state())
        self._keep(state)
        return label, forced
