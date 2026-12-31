"""Fixed routines for single situations, enforced through the action mask: scaring off Plushtrap, and one look at Foxy.

He leaves after 101 frames on CAM 06. With the screen up, Toy Freddy (once his game is lost), Chica, Lefty and the Freddles act on
the game's common 0.5 s clock, so the routine watches him in raises of about 21 frames that begin and end between two ticks. The
policy never found that rhythm (its raises were spread evenly over the clock, 2026-12-23) and could not be taught it by imitation
without losing the rest. While the routine runs, the monitor head and the mask head have one legal action each, as with the hold
heads (action_hold.py): no log-probability and no entropy in rollout and PPO replay alike. Every other head stays with the
policy, and so do both heads whenever the desk needs them.

With SimConfig.late_pause (memory v6, early_clicks 3) it also sits him out. After XOR at 61 s or later he comes when an unbought
plushie allows only CAM 02: watched on CAM 06 the plushie kills, not watched he does, on any raise from 700 to 1,199 frames after his
arrival on. So CAM 02 is selected before the first threat's 20 s end, the ventilation is reset once more just before he can kill,
another raise selects CAM 06 in the moment it ends, and the screen stays down until the next threat's 20 s allow every camera.
Zero-loop raises take Foxy's figurine off the desk meanwhile. A script doing this on a frozen policy won 156 of 768 such nights,
against 1 of 1,152 without (docs/EXPERIMENT_LOG.md, 2026-12-24).

With SimConfig.foxy_look (memory v6, early_clicks 3) Foxy is looked at once between 50 and 64.4 s, while every camera is still allowed: CAM 05
while his figurine stands on the desk, before any of his parts is in the office, sets his progress and his speed back to zero (#1093).
Zero-loop raises bring his figurine first; then the click on CAM 05 waits for the screen, CAM 02 is selected again and S goes out,
about eight raised frames between two ticks, behind closed doors.

With SimConfig.fetch_coin (2: also raises for missing coins) a Death Coin is bought and used on Funtime Foxy before 63 s as soon as ten coins are there. With eyes as late as the
real ones the opening often ends with 5-9 coins; the policy then collected the rest by the way but never went back to the shop: no coin on 39 %
of the nights, half of them with ten coins or more at 64 s, and not one of those nights was won (docs/EXPERIMENT_LOG.md, 2026-12-24).

It reads only what the actor sees (the 148 observations and the public memory), so the bridge can run the same object.
"""

from __future__ import annotations

from typing import Optional

import torch

from ucnrl.sim.constants import (
    MACT_CAM_1,
    MACT_CAM_2,
    MACT_CAM_5,
    MACT_BUY_DEATH_COIN,
    MACT_COLLECT_COINS,
    MACT_DUCT_LURE_L,
    MACT_CAM_6,
    MACT_CAM_7,
    MACT_NOOP,
    MACT_RESET_VENT,
    MACT_SYS_CAMS,
    MACT_SYS_DUCTS,
    MACT_TOGGLE_MON,
    MACT_USE_DEATH_COIN,
    MACT_ZERO_FLIP,
    MASK_VIS_SCROLL,
    NBB_HIT_STAND,
    NIGHT_FRAMES,
    NUM_MONITOR_ACTIONS,
    NUM_OFFICE_ACTIONS,
    NUM_TOOLS,
    OFF_LOOK_RIGHT,
    OFF_TYPE_LOL,
    SCROLL_MAX,
    TOOL_GMB,
    TOOL_POWER_GEN,
)

_OBS = 148  # the public memory (v3+) follows
_SEEN_PT, _SEEN_GONE, _XOR, _XOR_AGE, _BOUGHT = _OBS, _OBS + 1, _OBS + 12, _OBS + 13, _OBS + 15
_ODDS, _AIR_AGE, _FOXY_P = _OBS + 9, _OBS + 10, _OBS + 18  # figurine primed; since the last ventilation reset / 50 s; Foxy's is up (v6)
_THREAT = 114  # the current plushie threat / 3 as CAM 02 shows it: 1 Nightmare Bonnie, 2 Circus Baby, 3 Nightmare Mangle
_HOUR = 45 * 60
HOLES = next((a, b) for s, a, b in MASK_VIS_SCROLL if s == 87)  # pans at which the eyeholes show Nightmare BB
_TOOL_OBS, _TOOL_S = 35, 10  # the tool that is on, one-hot; the tool head's logits
_MASK_S, _LIGHT_S, _OFF_S, _MON_S = 16, 18, 20, 33  # logits of the mask and the light head (off, on), the office and the monitor head


class PlushtrapReflex:
    # Phases (next frame modulo 30) at which S goes out: up while the last digit of the HUD clock is 3 or 8, down at 4 or 9.
    # Whatever the input delay (0-2 frames) the screen is then up from frame 2-4 to frame 24-26 after a tick.
    RAISE, LOWER = (19, 25), 25
    ARRIVES_S = 14.0  # after XOR (#1265)
    COIN_LATE = 330  # 97 % of the policy's nights have used their Death Coin before this frame
    # A new plushie threat comes at 1, 3 and 5 AM and allows every camera for 20 s; after that only CAM 02 until its own plushie
    # is bought, whatever is unbought otherwise (#986-#1002)
    THREAT_HOURS, GRACE = (1, 3, 5), 19 * 60
    LIMIT = 700  # from this many frames after his arrival on he may kill a raised screen on another camera (#1266, #1267)
    LEAD = 140  # the two raises before the pause start this long before that
    AIR = 3000 + 60  # a full ventilation lasts 500 x 6 frames, and a second at 0 raises the screen (#362, #367)
    TO_CAM2 = (60 * 60, 64 * 60 + 30)  # no XOR before the first of these frames: he will be late, and CAM 02 has to be selected by 65 s
    WAIT, LONG, SURE, SHUT = 9.0, 0.0, 0.0, 33.0
    TICK, HUSH = 236.0, 20.0  # frames after a multiple of 300 from which on the doors rest, and how many
    HEAVY, KEEP, COAST = 3.0, 35.0, 4.0  # things on from which only the generator is used; music box it needs for that; how much of it may be left at the end
    BOX = (25.0, 45.0)  # below the first only the music box tool is legal, until the second
    GUARD, GUARD_FROM, LOCKED = True, 25 * 60, 14.0
    OPENING, ENOUGH, BLANK = 30, 410.0, 40.0
    FETCH = (400, 63 * 60)  # frames in which a Death Coin is fetched: after the opening, before other cameras than CAM 02 kill
    RUSH, PACE = 64 * 60 + 20, 60.0  # the last frame on CAM 06; frames that one raise between two ticks takes with all around it
    LOOK, LOOK_LAST = (50 * 60, 64 * 60 + 24), 170  # frames in which Foxy is looked at; no new look so shortly before the end

    # A raise under Foxy's figurine goes by CAM 05 in these frames: not in the opening, and early enough to be back on another camera by 65 s
    GLIMPSE = (420, 63 * 60)
    # Zero-loop raises bring Bonnie's figurine back in these frames: after the looks at Foxy, and while it can still matter
    FLIPS = (62 * 60, 262 * 60)
    # ... from this belief that Foxy's stands there, with these odds that it is primed: the mask is off, on, or the Minireenas hide the desk
    BELIEF, SWAPS = 0.7, (0.5, 0.9, 0.8)
    CLEAR = 20.0  # frames of open desk without Foxy's figurine after which it is Bonnie's, for eyes that are late

    # Eyes that answer 4-16 frames late (seeing.py) need so long a look at the desk before a raise. After each raise Nightmare BB stands up
    # with 19 / 40, and the next one kills: ten frames at the desk were too few to see him (live and in the simulator, 2026-12-24)
    LOOK_FIRST, DOUBT = 20, 40.0

    def __init__(self, n: int, device, late_pause: bool = False, foxy_look: bool = False, late_eyes: bool = False,
                 fetch_coin: int = 0, foxy_glimpse: bool = False, foxy_flips: bool = False, quiet: bool = False) -> None:
        dev = torch.device(device)
        self.quiet = bool(quiet)
        self.foxy_glimpse, self.foxy_flips = bool(foxy_glimpse), bool(foxy_flips)
        self.whose, self.swap = torch.full((n,), 0.5, device=dev), torch.zeros(n, device=dev)  # odds that Foxy's figurine stands there; that a lowering swaps it
        self.his = torch.zeros(n, dtype=torch.bool, device=dev)  # Foxy's has been seen since the last lowering
        self.falling = torch.zeros(n, dtype=torch.bool, device=dev)  # the screen was falling in the last frame
        self.clear = torch.zeros(n, device=dev)  # frames of open desk without a break
        self.visit = torch.zeros(n, dtype=torch.long, device=dev)  # CAM 05 on this raise: 0 not yet, 1 clicked, 2 there, 3 left again
        self.home = torch.zeros(n, dtype=torch.long, device=dev)  # the camera it came from (0-7)
        self.raise_t = torch.zeros(n, device=dev)  # frames the screen has been up in this raise
        self.flipping = torch.zeros(n, dtype=torch.bool, device=dev)  # the screen is on its way for a zero-loop raise
        self.flipped = torch.full((n,), -999.0, device=dev)  # frame of the last S for one
        self.begun = torch.zeros(n, dtype=torch.bool, device=dev)  # the mask is coming off for one
        self.late_pause, self.foxy_look, self.fetch_coin = bool(late_pause), bool(foxy_look), int(fetch_coin)
        self.show = torch.zeros(n, device=dev)  # the hour on Funtime Foxy's sign (0 = not seen yet, -1 = CAM 06 has none: he isn't there)
        self.cam_t, self.up_t = torch.zeros(n, device=dev), torch.zeros(n, device=dev)  # frames on this camera, frames with the screen up
        self.cam = torch.zeros(n, device=dev)
        self.box, self.winding = torch.full((n,), 100.0, device=dev), torch.zeros(n, dtype=torch.bool, device=dev)  # the music box as counted
        self.ajar = torch.full((n,), 99.0, device=dev)  # frames since the left door was opened
        self.shut_t = torch.zeros(n, device=dev)  # frames both doors have been shut
        self.stands = torch.zeros(n, dtype=torch.bool, device=dev)  # Nightmare BB, seen since the screen came down
        self.errand = torch.zeros(n, dtype=torch.bool, device=dev)  # the screen is up, or on its way, for the Death Coin
        self.sent = torch.full((n,), -999.0, device=dev)  # frame of the last S for it
        self.look_first = float(self.LOOK_FIRST if late_eyes else 0)
        self.desk_t = torch.zeros(n, device=dev)  # frames Nightmare BB's place has been in view since the screen came down
        self.stepped = torch.ones(n, device=dev)  # frames since the last call
        self.parts = torch.zeros(n, device=dev)  # most of Foxy's parts ever seen in the office
        self.looked = torch.zeros(n, dtype=torch.bool, device=dev)  # he has been looked at
        self.kind = torch.zeros(n, dtype=torch.long, device=dev)  # the raise on its way: 1 the look, 2 a zero-loop one, 3 back to CAM 02
        self.pressed = torch.full((n,), -999.0, device=dev)  # frame of the last S for one of them
        self.xor_at = torch.full((n,), -1.0, device=dev)  # frame of XOR's arrival (-1 = not yet)
        self.frame = torch.zeros(n, device=dev)  # game frame of the current observation
        self.threat = torch.zeros(n, device=dev)  # last threat seen on CAM 02 (0 = none yet) ...
        self.threat_nr = torch.zeros(n, device=dev)  # ... and whether it was the night's first, second or third

    @torch.no_grad()
    def advance(self, new_night: Optional[torch.Tensor] = None, frames: float = 1.0) -> None:
        """After a step of ``frames`` game frames; ``new_night``: bool rows that start over."""
        self.frame = self.frame + frames
        self.stepped = torch.full_like(self.stepped, float(frames))
        if new_night is not None:
            self.frame = torch.where(new_night, 0.0, self.frame)
            self.threat = torch.where(new_night, 0.0, self.threat)
            self.xor_at = torch.where(new_night, -1.0, self.xor_at)
            self.parts = torch.where(new_night, 0.0, self.parts)
            self.desk_t = torch.where(new_night, 0.0, self.desk_t)
            self.looked = self.looked & ~new_night
            self.show, self.errand = torch.where(new_night, 0.0, self.show), self.errand & ~new_night
            self.sent = torch.where(new_night, -999.0, self.sent)
            self.ajar = torch.where(new_night, 99.0, self.ajar)
            self.box, self.winding = torch.where(new_night, 100.0, self.box), self.winding & ~new_night
            self.kind = torch.where(new_night, 0, self.kind)
            self.pressed = torch.where(new_night, -999.0, self.pressed)
            self.whose, self.swap = torch.where(new_night, 0.5, self.whose), torch.where(new_night, 0.0, self.swap)
            self.clear, self.raise_t = torch.where(new_night, 0.0, self.clear), torch.where(new_night, 0.0, self.raise_t)
            self.his, self.falling = self.his & ~new_night, self.falling & ~new_night
            self.flipping, self.begun = self.flipping & ~new_night, self.begun & ~new_night
            self.visit, self.flipped = torch.where(new_night, 0, self.visit), torch.where(new_night, -999.0, self.flipped)

    def _threat_nr(self, clock: torch.Tensor) -> torch.Tensor:
        return sum((clock >= h * _HOUR).float() for h in self.THREAT_HOURS)

    @torch.no_grad()
    def cams_open(self, obs: torch.Tensor) -> torch.Tensor:
        """Rows on which cameras other than CAM 02 can be used without dying of a plushie."""
        clock = obs[:, 0].float() * NIGHT_FRAMES
        nr = self._threat_nr(clock)
        new = sum(((clock >= h * _HOUR) & (clock < h * _HOUR + self.GRACE)).float() for h in self.THREAT_HOURS) > 0.5
        now = (obs[:, _THREAT].float() * 3.0).round()  # 0 = not in view
        seen = (now > 0.5) & (self._threat_nr(clock - 30.0) == nr)  # not in the moment of the change
        self.threat = torch.where(seen, now, self.threat)
        self.threat_nr = torch.where(seen, nr, self.threat_nr)
        b = obs[:, _BOUGHT:_BOUGHT + 3] > 0.5  # Nightmare Bonnie, Nightmare Mangle, Circus Baby: also bought after that look
        paid = ((self.threat == 1) & b[:, 0]) | ((self.threat == 2) & b[:, 2]) | ((self.threat == 3) & b[:, 1])
        return (nr < 0.5) | new | (paid & (self.threat_nr == nr))

    @torch.no_grad()
    def active(self, obs: torch.Tensor) -> torch.Tensor:
        """Rows on which he must be there and may be watched."""
        due = (obs[:, _XOR] > 0.5) & (obs[:, _XOR_AGE] >= self.ARRIVES_S / 30.0)
        return (due | (obs[:, _SEEN_PT] > 0.5)) & (obs[:, _SEEN_GONE] < 0.5) & self.cams_open(obs) & (obs[:, 10] < 0.5)

    @torch.no_grad()
    def restrict(self, obs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """The policy's action mask with the routine's choice as the only legal one where it has something to say."""
        # the HUD clock shows tenths (6 frames): it puts the count right within six frames
        clock = (obs[:, 0].float() * (NIGHT_FRAMES / 6.0)).round() * 6.0
        self.frame = torch.where((self.frame >= clock) & (self.frame < clock + 6.0), self.frame, clock)
        phase = (self.frame + 1.0) % 30.0
        # Only frames that can show him count: nothing over the screen, and his place in the eyeholes; in the dark it takes twice as long
        pan, behind = obs[:, 147] * SCROLL_MAX, obs[:, 24] + obs[:, 25] > 0.5
        open_ = (obs[:, 83] + obs[:, 96] + obs[:, 97] < 0.5) & (~behind | ((pan >= HOLES[0]) & (pan <= HOLES[1])))
        gain = open_.float() * torch.where(obs[:, 106] > 0.5, 0.5, 1.0)
        self.desk_t = torch.where((obs[:, 41] > 0.5) & (gain > 0.0), self.desk_t + self.stepped * gain, 0.0)
        self.shut_t = torch.where(obs[:, 19:21].amin(1) > 0.5, self.shut_t + self.stepped, 0.0)
        dt, self.stepped = self.stepped, torch.zeros_like(self.stepped)
        looked = self.desk_t >= self.look_first
        mon = mask[:, _MON_S:_MON_S + NUM_MONITOR_ACTIONS]
        up, down, on = obs[:, 43] > 0.5, obs[:, 41] > 0.5, self.active(obs)
        # Toy Bonnie, Toy Chica, Withered Bonnie and Golden Freddy want the mask, a standing Nightmare BB the light
        # The eyeholes don't show Nightmare BB at every pan: who was seen standing stands until the light, a raise or a long look
        lit = (obs[:, 26] > 0.5) & (obs[:, 147] * SCROLL_MAX >= NBB_HIT_STAND)
        gone = (self.desk_t > self.DOUBT) & (obs[:, 87] < 0.5)  # his place in clear view for so long and not seen: it was a false alarm
        self.stands = (obs[:, 41] > 0.5) & ((obs[:, 87] > 0.5) | (self.stands & ~lit & ~gone))
        self.desk_t = torch.where(obs[:, 87] > 0.5, 0.0, self.desk_t)
        visitor = (obs[:, 61] + obs[:, 63] + obs[:, 65] + obs[:, 66] > 0.5) | self.stands
        if self.look_first:  # with him standing a raise is death, whoever wants it
            mon = torch.cat([mon[:, :MACT_TOGGLE_MON], mon[:, MACT_TOGGLE_MON:MACT_TOGGLE_MON + 1] & ~self.stands.unsqueeze(1), mon[:, MACT_TOGGLE_MON + 1:]], dim=1)
        # XOR at 41 s: he comes at 55 s and has to be gone by 65 s, when CAM 06 becomes deadly. If raises between two ticks can't make it any more
        # the rest is one long look (Toy Freddy kills on a tick with 1 in 10)
        left = (1.0 - obs[:, _OBS + 3]).clamp(min=0.0) * 101.0
        rush = (self.frame + left / 21.0 * self.PACE > self.RUSH) & (self.frame < self.RUSH)
        desk, watch, lower = on & down & (~visitor), on & up, (phase >= self.LOWER) & ~rush
        # A scare, a flash or the airhorn hides whoever stands there: every office click is legal then, L-O-L without Lolbit too.
        # So does El Chip's ad. Raising blind lost 119 of the 130 nights a Nightmare BB ended while Plushtrap was there.
        covered = (mask[:, _OFF_S + OFF_TYPE_LOL] & (obs[:, 110] < 0.5)) | (obs[:, 96] > 0.5)

        want = torch.full_like(self.frame, -1, dtype=torch.long)
        want = torch.where(desk & looked & (~covered) & (rush | ((phase >= self.RAISE[0]) & (phase < self.RAISE[1]))), MACT_TOGGLE_MON, want)
        cams, at6 = obs[:, 45] > 0.5, obs[:, 53] > 0.5
        want = torch.where(watch & (~at6), MACT_CAM_6, want)
        want = torch.where(watch & cams & at6 & (obs[:, 82] > 0.5), MACT_CAM_6, want)  # a map click sends Phantom BB away
        want = torch.where(watch & ((~cams) | (obs[:, 80] > 0.5)), MACT_SYS_CAMS, want)  # and a tab click Phantom Mangle
        want = torch.where(watch & lower, MACT_TOGGLE_MON, want)
        if self.late_pause:  # after the pause the ventilation is nearly empty, and at 0 the screen can't be lowered
            want = torch.where(on & (~down) & (obs[:, _AIR_AGE] > 0.94), MACT_RESET_VENT, want)
        # An owned Death Coin in front of Funtime Foxy is used, at the latest after a slow opening. The policy always does it in the simulator,
        # but once live it lowered the screen first, never came back to it and lost to him at 3 AM (2026-12-24)
        coin = mon[:, MACT_USE_DEATH_COIN] & up & cams & at6 & (self.frame >= self.COIN_LATE)
        want = torch.where(coin, MACT_USE_DEATH_COIN, want)
        want = torch.where((want >= 0) & mon.gather(1, want.clamp(min=0).unsqueeze(1)).squeeze(1), want, -1)

        k = torch.arange(NUM_MONITOR_ACTIONS, device=mask.device)
        wait = (k == MACT_NOOP) | (k == MACT_RESET_VENT)  # all else would leave CAM 06 or raise out of step
        forced = k.unsqueeze(0) == want.unsqueeze(1)
        new_mon = torch.where((want >= 0).unsqueeze(1), forced, torch.where((desk | watch).unsqueeze(1), mon & wait, mon))
        # the screen can't go up behind the mask; under a picture it stays down anyway, and the mask is what helps against Golden Freddy
        off = torch.stack([mask[:, _MASK_S], mask[:, _MASK_S + 1] & (~desk | covered)], dim=1)
        out = torch.cat([mask[:, :_MASK_S], off, mask[:, _MASK_S + 2:_MON_S], new_mon, mask[:, _MON_S + NUM_MONITOR_ACTIONS:]], dim=1)
        out = self._sit_out(obs, out, phase, covered) if self.late_pause else out
        out = self._look_at_foxy(obs, out, phase, covered) if self.foxy_look else out
        out = self._fetch_coin(obs, mask, out, phase, covered, on, dt) if self.fetch_coin else out
        if self.foxy_glimpse or self.foxy_flips:
            self._whose_figurine(obs, covered, dt)
        out = self._flip_back(obs, mask, out, covered, on) if self.foxy_flips else out
        out = self._glimpse(obs, mask, out, dt, on) if self.foxy_glimpse else out
        if not self.look_first:
            return out
        out = self._keep_the_music(obs, out, dt)
        out = self._shut_doors(obs, out, dt) if self.GUARD else out
        return self._listen_for_bonnet(obs, out) if self.quiet else out

    def _listen_for_bonnet(self, obs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """No door moves in the frames in which Bonnet can come: his voice and the doors share a channel (#1309, #31-#53), and a door within 10
        frames after him cuts it off. All 3 of 96 recorded visits that were not heard were like that, and no other. He comes on a 5 s tick, in the
        game always 241-244 loops after a multiple of 300; the simulator has another phase, so this is for the live player only."""
        still = ((self.frame + 1.0 - self.TICK) % 300.0 < self.HUSH) & (self.frame > 2400.0)
        is_shut = obs[:, 19:23] > 0.5
        opening, closing = mask[:, 0:8:2], mask[:, 1:8:2]
        stay = still.unsqueeze(1) & torch.where(is_shut, closing, opening)  # only where staying as it is is legal
        doors = torch.stack([opening & ~(stay & is_shut), closing & ~(stay & ~is_shut)], dim=2).flatten(1)
        return torch.cat([doors, mask[:, 8:]], dim=1)

    def _keep_the_music(self, obs: torch.Tensor, mask: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        """The music box is counted: 5 a second up with the global music box on, 6 a second down without it (#353, #356, Marionette at 20). When it
        runs low, only that tool is legal until it has recovered. With the box out the air lasts 8 s instead of 50; it ran out on one live night
        in five and on one simulated night in ten."""
        on = obs[:, _TOOL_OBS + TOOL_GMB] > 0.5
        self.box = torch.where(self.box > 0.0, (self.box + dt * torch.where(on, 5.0 / 60.0, -0.1)).clamp(max=100.0), 0.0)
        lasts = self.box > (NIGHT_FRAMES - self.frame) * 0.1 + self.COAST
        self.winding = (self.box > 0.0) & ~lasts & ((self.box < self.BOX[0]) | (self.winding & (self.box < self.BOX[1]))) & (obs[:, 10] < 0.5)
        at, k = _TOOL_S + TOOL_GMB, torch.arange(NUM_TOOLS, device=mask.device).unsqueeze(0)
        tools = torch.where((self.winding & mask[:, at]).unsqueeze(1), k == TOOL_GMB, mask[:, _TOOL_S:_MASK_S])
        return torch.cat([mask[:, :_TOOL_S], self._save_power(obs, tools, k), mask[:, _MASK_S:]], dim=1)

    def _save_power(self, obs: torch.Tensor, tools: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        """The game takes (things switched on + 1)^2 every 7.2 frames, the generator takes one off and needs none itself (#79). So with ``HEAVY`` or more
        doors, fan, screen and light on, only the generator is legal, unless the music box is low; and in the end the box is not wound further than
        it has to last."""
        load = obs[:, 19:24].sum(1) + obs[:, 26] + obs[:, 43]
        heavy = (load > self.HEAVY - 0.5) & (self.box > self.KEEP) & ~self.winding & tools[:, TOOL_POWER_GEN]
        tools = torch.where(heavy.unsqueeze(1), k == TOOL_POWER_GEN, tools)
        lasts = (self.box > (NIGHT_FRAMES - self.frame) * 0.1 + self.COAST) & tools[:, 0]
        return tools & ~(lasts.unsqueeze(1) & (k == TOOL_GMB))

    def _shut_doors(self, obs: torch.Tensor, mask: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        """The left door is shut when the screen is up: Freddy kills on the first frame of a raise if it isn't (#726). In the simulator that hardly
        happens; live 4 of 68 raises did it and 2 of 24 nights ended so, because a single sampled "open" locks the door for its whole
        animation. So it is closed, and stays so, while the screen rises, and nobody raises just after it was opened."""
        rising, down, late = obs[:, 42] > 0.5, obs[:, 41] > 0.5, self.frame > self.GUARD_FROM
        self.ajar = torch.where(obs[:, 19] > 0.5, 0.0, self.ajar + dt)
        hold = rising & late & mask[:, 1]
        at = _MON_S + MACT_TOGGLE_MON
        wait = down & late & (self.ajar < self.LOCKED) & (obs[:, 19] < 0.5) & mask[:, _MON_S + MACT_NOOP]
        return torch.cat([(mask[:, 0] & ~hold).unsqueeze(1), mask[:, 1:at], (mask[:, at] & ~wait).unsqueeze(1), mask[:, at + 1:]], dim=1)

    def _whose_figurine(self, obs: torch.Tensor, covered: torch.Tensor, dt: torch.Tensor) -> None:
        """The odds that Foxy's figurine stands on the desk. Like the public memory's (v6), but it can't change while the screen is down: once his
        has been seen, a gap in the sight means nothing, and Bonnie's is believed only after a long look at the open desk."""
        down, falling = obs[:, 41] > 0.5, obs[:, 44] > 0.5
        hidden = covered | (obs[:, 83] + obs[:, 97] + obs[:, 109] > 0.5)  # Phantom BB, Funtime Chica, the Minireenas
        drop = falling & ~self.falling
        self.falling = falling
        self.whose = torch.where(drop, self.whose + self.swap * (1.0 - 2.0 * self.whose), self.whose)
        self.swap = obs[:, _ODDS].to(self.swap.dtype, copy=True)  # the environments write every frame into the same buffer
        seen = down & (~hidden) & (obs[:, 59] > 0.5)
        self.his = (self.his & ~drop) | seen
        self.clear = torch.where(down & (~hidden) & (obs[:, 24] + obs[:, 25] + obs[:, 106] < 0.5), self.clear + dt, 0.0)
        self.whose = torch.where(seen, 1.0, torch.where((self.clear >= self.CLEAR) & ~self.his, 0.0, self.whose))
        self.parts = torch.maximum(self.parts, obs[:, 60].to(self.parts.dtype))

    def _glimpse(self, obs: torch.Tensor, legal: torch.Tensor, mask: torch.Tensor, dt: torch.Tensor, watching: torch.Tensor) -> torch.Tensor:
        """Every raise under Foxy's figurine goes by CAM 05: one frame there sets his progress and his speed back (#1093). The click waits for the
        rising screen, the next one brings the old camera back: about four frames. Not on the way to the Death Coin, and not while Plushtrap is
        watched: his time on CAM 06 is too short for it (four times as many nights ended by him, 2,048 nights). ``legal``: the simulator's
        mask, ``mask``: with the other routines' word."""
        f = self.frame + 1.0
        raw, mon = legal[:, _MON_S:_MON_S + NUM_MONITOR_ACTIONS], mask[:, _MON_S:_MON_S + NUM_MONITOR_ACTIONS]
        up, rising = obs[:, 43] > 0.5, obs[:, 42] > 0.5
        cams, on5 = obs[:, 45] > 0.5, (obs[:, 45] > 0.5) & (obs[:, 52] > 0.5)
        cam = (obs[:, 48:56] * torch.arange(8.0, device=obs.device)).sum(1).round().long()
        claimed = rising & raw[:, MACT_RESET_VENT] & (~mon[:, MACT_RESET_VENT])  # another routine has its own click for the rising screen
        start = (~claimed) & (~watching) & ((rising | (up & (self.raise_t < 12.0))) & (self.visit == 0) & cams & (self.whose > 0.9) & (self.parts < 0.01) & (obs[:, 10] < 0.5)
                 & (self.kind == 0) & (~self.flipping) & (~self.errand) & (f > self.GLIMPSE[0]) & (f < self.GLIMPSE[1]))
        self.raise_t = torch.where(up, self.raise_t + dt, 0.0)
        self.home = torch.where(start, torch.where(cam == 4, 1, cam), self.home)  # from CAM 05 itself on to CAM 02
        self.visit = torch.where(start, torch.where(cam == 4, 2, 1), self.visit)
        self.visit = torch.where((self.visit == 1) & up & on5, 2, self.visit)
        go = (self.visit == 1) & (rising | up)
        # Up, a routine that has its own next camera says so with one or two legal choices
        back = (self.visit == 2) & up & on5 & (mon.sum(1) > 2)
        self.visit = torch.where((self.visit == 2) & up & (~on5), 3, self.visit)
        want = torch.where(rising & raw[:, MACT_RESET_VENT], MACT_CAM_5, MACT_NOOP)
        want = torch.where(up & raw[:, MACT_CAM_5], MACT_CAM_5, want)
        home = self.home + MACT_CAM_1
        want = torch.where(back, torch.where(raw.gather(1, home.unsqueeze(1)).squeeze(1), home, MACT_NOOP), want)
        speaks = ((go & (~claimed)) | back) & (self.raise_t < 40.0)
        self.visit = torch.where(up | rising, self.visit, 0)
        k = torch.arange(NUM_MONITOR_ACTIONS, device=mask.device)
        new_mon = torch.where(speaks.unsqueeze(1), k.unsqueeze(0) == want.unsqueeze(1), mon)
        return torch.cat([mask[:, :_MON_S], new_mon, mask[:, _MON_S + NUM_MONITOR_ACTIONS:]], dim=1)

    def _flip_back(self, obs: torch.Tensor, legal: torch.Tensor, mask: torch.Tensor, covered: torch.Tensor, watching: torch.Tensor) -> torch.Tensor:
        """A zero-loop raise that brings Bonnie's figurine back. The policy raises once in 45 s after the looks, every raise swaps the figurine, and
        45 s of Foxy's are four stages, of Bonnie's none before stage 4 and two after it (#1094, #1101). The mask is off for about 45 frames;
        kept off longer, a frozen policy let the music box run out. The view, the doors and the tool stay with the policy."""
        f = self.frame + 1.0
        raw, mon = legal[:, _MON_S:_MON_S + NUM_MONITOR_ACTIONS], mask[:, _MON_S:_MON_S + NUM_MONITOR_ACTIONS]
        up, rising, down = obs[:, 43] > 0.5, obs[:, 42] > 0.5, obs[:, 41] > 0.5
        masked, dolls = obs[:, 24] + obs[:, 25] > 0.5, obs[:, 109] > 0.5
        others = ((mon != raw).sum(1) > 1) | (mask[:, _MASK_S:_LIGHT_S] != legal[:, _MASK_S:_LIGHT_S]).any(1) | self.errand | (self.kind > 0) | watching  # another routine speaks
        visitor = (obs[:, 61] + obs[:, 63] + obs[:, 65] + obs[:, 66] > 0.5) | self.stands
        # The pointer brushes Nightmarionne on its way to the mask bar: not while he shows, but what has begun goes on (on and off again kills)
        free = (obs[:, 86] < 0.03) | (((~masked) | self.begun) & (obs[:, 86] < 0.6))
        hidden = covered | (obs[:, 83] + obs[:, 97] > 0.5)
        odds = torch.where(dolls, self.SWAPS[2], torch.where(masked, self.SWAPS[1], self.SWAPS[0]))
        flip = (down & (~others) & (~visitor) & (~hidden) & free & (obs[:, 10] < 0.5) & (self.parts < 0.99) & (f >= self.FLIPS[0]) & (f < self.FLIPS[1])
                & (self.whose > self.BELIEF) & (obs[:, _ODDS] >= odds))
        self.begun = flip
        s = flip & mon[:, MACT_TOGGLE_MON]
        self.flipping = torch.where(down, s | (self.flipping & (f - self.flipped <= 3.0)), self.flipping)  # the input delay is up to two frames
        self.flipped = torch.where(s, f, self.flipped)
        mine = self.flipping & (~down)
        want = torch.where(rising & mon[:, MACT_ZERO_FLIP], MACT_ZERO_FLIP, torch.where((s | up) & mon[:, MACT_TOGGLE_MON], MACT_TOGGLE_MON, MACT_NOOP))
        k = torch.arange(NUM_MONITOR_ACTIONS, device=mask.device)
        new_mon = torch.where((flip | mine).unsqueeze(1), k.unsqueeze(0) == want.unsqueeze(1), mon)
        head = torch.stack([mask[:, _MASK_S], mask[:, _MASK_S + 1] & (~flip)], dim=1)
        return torch.cat([mask[:, :_MASK_S], head, mask[:, _MASK_S + 2:_MON_S], new_mon, mask[:, _MON_S + NUM_MONITOR_ACTIONS:]], dim=1)

    def _fetch_coin(self, obs: torch.Tensor, legal: torch.Tensor, mask: torch.Tensor, phase: torch.Tensor, covered: torch.Tensor,
                    watching: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        """Up between two ticks, CAM 07, buy, CAM 06, use, down; what doesn't fit into one raise is done in the next. ``legal``: the simulator's
        mask, ``mask``: with the other routines' word, which this one overrules except while Plushtrap is watched. ``dt``: frames since the last call."""
        f, mon = self.frame + 1.0, legal[:, _MON_S:_MON_S + NUM_MONITOR_ACTIONS]
        up, rising, down = obs[:, 43] > 0.5, obs[:, 42] > 0.5, obs[:, 41] > 0.5
        cams, at6, at7 = obs[:, 45] > 0.5, obs[:, 53] > 0.5, obs[:, 54] > 0.5
        owned, rich = obs[:, 15] > 0.5, obs[:, 14] * 50.0 > 9.5
        self.show = torch.where(obs[:, 118] > 0.02, (obs[:, 118] * 6.0).round(), self.show)
        cam = (obs[:, 48:56] * torch.arange(1.0, 9.0, device=obs.device)).sum(1)
        self.cam_t = torch.where(up & (cam == self.cam), self.cam_t + dt, 0.0)
        self.up_t = torch.where(up, self.up_t + dt, 0.0)
        self.cam = cam
        blank = up & cams & at6 & (self.cam_t > self.BLANK) & (obs[:, 118] < 0.02) & (self.show < 0.5) & (obs[:, 16] < 0.5)
        self.show = torch.where(blank, -1.0, self.show)
        need = (self.show > -0.5) & (obs[:, 16] < 0.5) & (f < self.FETCH[1]) & (obs[:, 10] < 0.5)
        hunt = need & ~(owned | rich)
        need = need if self.fetch_coin == 2 else need & (owned | rich)
        calm = need & down & (~watching) & (obs[:, 61] + obs[:, 63] + obs[:, 65] + obs[:, 66] < 0.5) & (~covered) & (f >= self.FETCH[0])
        ready, lay = calm & (~self.stands), calm & self.stands & (obs[:, 31] < 0.5)  # BB in the side vent has switched the light off
        can = legal[:, 1:6:2]  # left door, right door, front vent: closing is possible
        shut = ((obs[:, 19:22] > 0.5) | (~can)).all(dim=1)
        # Nightmare Fredbear and Nightmare come on a 5 s tick with the screen up and are heard only a second later: half a second of shut
        # doors sends them away before the next raise
        shut = shut & (self.shut_t >= self.SHUT)
        s = mon[:, MACT_TOGGLE_MON] & ready & shut & (self.desk_t >= max(self.look_first, self.SURE)) & (phase >= self.RAISE[0]) & (phase < self.RAISE[1])
        self.errand = torch.where(down, s | (self.errand & (f - self.sent <= 3.0)), self.errand)
        self.sent = torch.where(s, f, self.sent)
        mine = self.errand & (~down)

        there = torch.where(owned, at6, at7) & cams
        go = torch.where(owned | (hunt & at7), MACT_CAM_6, MACT_CAM_7)
        there = there & ~hunt
        top = torch.where(there, torch.where(owned, MACT_USE_DEATH_COIN, MACT_BUY_DEATH_COIN), torch.where(cams, go, MACT_SYS_CAMS))
        # Every click on another camera rolls the 11 coin spots anew, 1 in 20 each (#660, #973): stay until the eyes would have seen one
        top = torch.where(hunt & cams & (self.cam_t < self.WAIT), MACT_NOOP, top)
        top = torch.where(hunt & cams & mon[:, MACT_COLLECT_COINS], MACT_COLLECT_COINS, top)
        top = torch.where((~need) | ((phase >= self.LOWER) & (self.up_t >= self.LONG)), MACT_TOGGLE_MON, top)
        rise = torch.where(mon[:, MACT_RESET_VENT] & (~there), go, MACT_NOOP)
        want = torch.where(rising, rise, torch.where(up, top, torch.where(s, MACT_TOGGLE_MON, MACT_NOOP)))
        want = torch.where(rising | mon.gather(1, want.unsqueeze(1)).squeeze(1), want, MACT_NOOP)
        # A night opens on the cameras: on one live night in five the policy let the first second pass and then never raised the screen
        opens = down & (f <= self.OPENING) & (obs[:, 14] < 0.5) & (self.show == 0.0)
        want = torch.where(opens & mon[:, MACT_TOGGLE_MON], MACT_TOGGLE_MON, want)
        # ... and ends in time: a Freddle comes every second on the cameras with 2 in 3, the seventh kills (#764, #772), and the missing coins can
        # be fetched later. Down before the seventh second
        late = up & ~self.errand & (self.up_t >= self.ENOUGH) & (f < 600.0)
        want = torch.where(late & mon[:, MACT_TOGGLE_MON], MACT_TOGGLE_MON, want)
        # The duct lure is placed first. The policy does it within a second on 997 of 1,000 simulated nights, but skipped it on 6 of 36 live ones
        lure = up & ~self.errand & (f < 200.0) & (obs[:, 29] < 0.5)
        way = torch.where(obs[:, 47] > 0.5, MACT_DUCT_LURE_L, MACT_SYS_DUCTS)
        want = torch.where(lure, torch.where(mon.gather(1, way.unsqueeze(1)).squeeze(1), way, MACT_NOOP), want)
        speaks = ready | mine | opens | late | lure
        k = torch.arange(NUM_MONITOR_ACTIONS, device=mask.device)
        new_mon = torch.where(speaks.unsqueeze(1), k.unsqueeze(0) == want.unsqueeze(1), mask[:, _MON_S:_MON_S + NUM_MONITOR_ACTIONS])
        close = (ready | mine).unsqueeze(1) & can
        base = torch.where((speaks | lay).unsqueeze(1), legal, mask)
        light, office = self._lay(lay, obs, base)
        new_mon = torch.where(lay.unsqueeze(1), k.unsqueeze(0) == MACT_NOOP, new_mon)
        doors = torch.stack([base[:, 0:6:2] & (~close), base[:, 1:6:2]], dim=2).flatten(1)
        bare = torch.stack([base[:, _MASK_S], base[:, _MASK_S + 1] & (~(ready | lay))], dim=1)
        return torch.cat([doors, base[:, 6:_MASK_S], bare, light, office, new_mon, base[:, _MON_S + NUM_MONITOR_ACTIONS:]], dim=1)

    def _look_at_foxy(self, obs: torch.Tensor, mask: torch.Tensor, phase: torch.Tensor, covered: torch.Tensor) -> torch.Tensor:
        """One look at CAM 05 under Foxy's figurine. Only once Plushtrap is gone, so never together with the two others."""
        f = self.frame + 1.0
        mon = mask[:, _MON_S:_MON_S + NUM_MONITOR_ACTIONS]
        up, rising, down = obs[:, 43] > 0.5, obs[:, 42] > 0.5, obs[:, 41] > 0.5
        on2, on5, his, odds = obs[:, 49] > 0.5, obs[:, 52] > 0.5, obs[:, _FOXY_P], obs[:, _ODDS]
        open_ = (f >= self.LOOK[0]) & (f < self.LOOK[1])
        free = open_ & (obs[:, _SEEN_GONE] > 0.5) & (obs[:, 10] < 0.5) & (obs[:, 45] > 0.5)
        self.parts = torch.maximum(self.parts, obs[:, 60].to(self.parts.dtype))
        self.looked = self.looked | (open_ & up & on5 & (his > 0.99))
        due = free & (self.parts < 0.01) & (~self.looked) & (self.LOOK[1] - f > self.LOOK_LAST)
        look, flip, back = due & (his > 0.99), due & (his < 0.01) & (odds >= 0.5), free & on5 & (~due)

        toys = obs[:, 61] + obs[:, 63] + obs[:, 65] > 0.5  # they want the mask; so does Golden Freddy, and Nightmare BB the light
        quiet, standing = down & (~toys) & (~covered), self.stands
        ready = quiet & (look | back) & (~standing) & (obs[:, 66] < 0.5)
        flip = quiet & flip
        can = mask[:, 1:6:2]  # left door, right door, front vent: closing is possible
        shut = ((obs[:, 19:22] > 0.5) | (~can)).all(dim=1)
        # S from 18 to 5 frames after a tick: whatever the input delay the raised frames are not one of the 0.5 s ticks
        s = mon[:, MACT_TOGGLE_MON] & (flip | (ready & shut & (self.desk_t >= self.look_first) & ((phase >= 18.0) | (phase <= 5.0))))
        chosen = torch.where(flip, 2, torch.where(look, 1, 3))
        in_flight = f - self.pressed <= 3.0  # the S of up to three frames ago can still be on its way
        self.kind = torch.where(down, torch.where(s, chosen, torch.where(in_flight, self.kind, 0)), self.kind)
        self.kind = torch.where(open_, self.kind, 0)
        self.pressed = torch.where(s, f, self.pressed)
        is_look, is_flip, raised = self.kind == 1, self.kind == 2, self.kind > 0

        s_behind, early_ok = mon[:, MACT_TOGGLE_MON], mon[:, MACT_RESET_VENT]
        to5 = is_look & (~on5)
        rise = torch.where(early_ok, torch.where(to5, MACT_CAM_5, MACT_CAM_2), MACT_NOOP)
        rise = torch.where(s_behind, torch.where(to5, MACT_NOOP, MACT_TOGGLE_MON), rise)
        rise = torch.where(is_flip, torch.where(mon[:, MACT_ZERO_FLIP], MACT_ZERO_FLIP, MACT_NOOP), rise)
        top = torch.where(s_behind, MACT_TOGGLE_MON, MACT_NOOP)
        turn = is_look & (~on2) & (f - self.pressed < 40.0)
        top = torch.where(turn, torch.where(on5 & mon[:, MACT_CAM_2], MACT_CAM_2, MACT_NOOP), top)
        want = torch.where(rising, rise, torch.where(up, top, torch.where(s, MACT_TOGGLE_MON, MACT_NOOP)))
        speaks = ready | flip | ((~down) & raised)
        k = torch.arange(NUM_MONITOR_ACTIONS, device=mask.device)
        new_mon = torch.where(speaks.unsqueeze(1), k.unsqueeze(0) == want.unsqueeze(1), mon)

        close = (ready | ((~down) & raised & (~is_flip))).unsqueeze(1) & can
        doors = torch.stack([mask[:, 0:6:2] & (~close), mask[:, 1:6:2]], dim=2).flatten(1)
        bare = torch.stack([mask[:, _MASK_S], mask[:, _MASK_S + 1] & (~(ready | flip))], dim=1)
        light, office = self._lay(quiet & (look | back) & standing, obs, mask)
        return torch.cat([doors, mask[:, 6:_MASK_S], bare, light, office, new_mon, mask[:, _MON_S + NUM_MONITOR_ACTIONS:]], dim=1)

    @staticmethod
    def _lay(lay: torch.Tensor, obs: torch.Tensor, mask: torch.Tensor):
        """The light head and the office head: on the rows ``lay`` Nightmare BB is lit, and only where the light reaches him."""
        pan = obs[:, 147] * SCROLL_MAX
        lit = lay & (pan >= NBB_HIT_STAND) & mask[:, _LIGHT_S + 1]
        light = torch.stack([mask[:, _LIGHT_S] & (~lit), mask[:, _LIGHT_S + 1] & (lit | (~lay))], dim=1)
        right = lay & (pan < NBB_HIT_STAND + 20.0) & mask[:, _OFF_S + OFF_LOOK_RIGHT]
        office = torch.arange(NUM_OFFICE_ACTIONS, device=mask.device).unsqueeze(0) == OFF_LOOK_RIGHT
        return light, torch.where(right.unsqueeze(1), office, mask[:, _OFF_S:_MON_S])

    def _sit_out(self, obs: torch.Tensor, mask: torch.Tensor, phase: torch.Tensor, covered: torch.Tensor) -> torch.Tensor:
        """The pause until every camera is allowed again, and the raises before it. Never together with watching him."""
        f = self.frame + 1.0
        mon = mask[:, _MON_S:_MON_S + NUM_MONITOR_ACTIONS]
        up, rising, down = obs[:, 43] > 0.5, obs[:, 42] > 0.5, obs[:, 41] > 0.5
        seen = obs[:, _XOR] > 0.5
        self.xor_at = torch.where(seen & (self.xor_at < 0), self.frame - obs[:, _XOR_AGE] * 1800.0, self.xor_at)
        opens = torch.full_like(f, float(2 * NIGHT_FRAMES))
        for h in reversed(self.THREAT_HOURS):
            opens = torch.where(f < h * _HOUR, float(h * _HOUR), opens)
        limit = self.xor_at + self.ARRIVES_S * 60.0 + self.LIMIT
        first = opens - self.AIR + 10.0  # ventilation reset before this doesn't last until the cameras open
        stuck = (seen & (obs[:, _SEEN_GONE] < 0.5) & (~self.cams_open(obs)) & (obs[:, 10] < 0.5)
                 & (limit < opens) & (limit > first))
        cams, on6 = obs[:, 45] > 0.5, (obs[:, 45] > 0.5) & (obs[:, 53] > 0.5)
        turn = (cams & (obs[:, 49] < 0.5) & ((~seen) | (self.xor_at >= self.TO_CAM2[0])) & (obs[:, 10] < 0.5)
                & (f >= self.TO_CAM2[0]) & (f < self.TO_CAM2[1]))
        early, rest = turn | (stuck & (~on6) & (f >= torch.maximum(limit - self.LEAD, first))), stuck & on6 & (~turn)
        air = (~turn) & (obs[:, _AIR_AGE] * 3000.0 + opens - f > self.AIR - 5.0)  # the ventilation raise is still to come

        toys = obs[:, 61] + obs[:, 63] + obs[:, 65] > 0.5  # they want the mask; so does Golden Freddy, and Nightmare BB the light
        flip = rest & down & (~toys) & (~covered) & (obs[:, _FOXY_P] > 0.99) & (obs[:, _ODDS] > 0.3) & (f < opens - 45.0)
        ready = early & down & (~toys) & (~covered) & (obs[:, 66] < 0.5) & (~self.stands)
        # Freddy, the crawlers and Rockstar Chica kill on the first raised frame, and a door that still opens can't be closed at once
        can = mask[:, 1:6:2]  # left door, right door, front vent: closing is possible
        shut = ((obs[:, 19:22] > 0.5) | (~can)).all(dim=1)
        close = (ready | (early & (~down))).unsqueeze(1) & can
        s = flip | (ready & shut & (self.desk_t >= self.look_first) & ((phase < 15.0) | (phase > 17.0)))  # the raised frame is not one of the 0.5 s ticks

        s_behind, early_ok = mon[:, MACT_TOGGLE_MON], mon[:, MACT_RESET_VENT]
        want = torch.where(s & s_behind, MACT_TOGGLE_MON, MACT_NOOP)
        rise = torch.where(early_ok & air, MACT_RESET_VENT, torch.where(early_ok & (~air), torch.where(turn, MACT_CAM_2, MACT_CAM_6), MACT_NOOP))
        rise = torch.where(rest, torch.where(mon[:, MACT_ZERO_FLIP], MACT_ZERO_FLIP, MACT_NOOP), torch.where(s_behind, MACT_TOGGLE_MON, rise))
        want = torch.where(rising, rise, torch.where(up & s_behind, MACT_TOGGLE_MON, want))
        speaks = early | rest
        k = torch.arange(NUM_MONITOR_ACTIONS, device=mask.device)
        new_mon = torch.where(speaks.unsqueeze(1), k.unsqueeze(0) == want.unsqueeze(1), mon)
        # In the pause the mask stays on: put on and off for raises that don't come it crosses Nightmarionne
        bare = ready | flip
        on = rest & down & (~flip) & (f < opens - 30.0) & mask[:, _MASK_S + 1]
        head = torch.stack([mask[:, _MASK_S] & (~on), mask[:, _MASK_S + 1] & (~bare)], dim=1)
        doors = torch.stack([mask[:, 0:6:2] & (~close), mask[:, 1:6:2]], dim=2).flatten(1)
        return torch.cat([doors, mask[:, 6:_MASK_S], head, mask[:, _MASK_S + 2:_MON_S], new_mon, mask[:, _MON_S + NUM_MONITOR_ACTIONS:]], dim=1)


class TracedReflex:
    """The same routines for one row, recorded as one call: the live player waited 2 ms a decision for a few hundred small steps."""

    STATE = ("parts", "looked", "kind", "pressed", "xor_at", "frame", "threat", "threat_nr", "desk_t", "stepped", "show", "errand", "sent", "cam", "cam_t", "up_t", "stands", "shut_t",
             "whose", "swap", "his", "falling", "clear", "visit", "home", "raise_t", "flipping", "flipped", "begun", "ajar", "box", "winding")

    def __init__(self, reflex: PlushtrapReflex, obs_dim: int, mask_dim: int) -> None:
        self.reflex = reflex

        def call(obs, mask, *state):
            for k, v in zip(self.STATE, state):
                setattr(reflex, k, v)
            out = reflex.restrict(obs, mask)
            return (out, *(getattr(reflex, k) for k in self.STATE))

        now, n = self._state(), len(reflex.frame)
        with torch.no_grad():
            self._call = torch.jit.trace(call, (torch.zeros(n, obs_dim), torch.ones(n, mask_dim, dtype=torch.bool), *now), check_trace=False)
        self._keep(now)

    def _state(self) -> list:
        return [getattr(self.reflex, k) for k in self.STATE]

    def _keep(self, state) -> None:
        for k, v in zip(self.STATE, state):
            setattr(self.reflex, k, v)

    def advance(self, new_night: Optional[torch.Tensor] = None, frames: float = 1.0) -> None:
        self.reflex.advance(new_night, frames)

    @torch.no_grad()
    def restrict(self, obs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        out, *state = self._call(obs, mask, *self._state())
        self._keep(state)
        return out
