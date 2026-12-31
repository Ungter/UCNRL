"""The Plushtrap routine reads only what the actor sees and speaks through the action mask."""

from __future__ import annotations

import pytest
import torch

from ucnrl.sim.constants import (
    MACT_BUY_DEATH_COIN,
    MACT_CAM_2,
    MACT_CAM_5,
    MACT_CAM_6,
    MACT_CAM_7,
    MACT_COLLECT_COINS,
    MACT_DUCT_LURE_L,
    MACT_NOOP,
    MACT_RESET_VENT,
    MACT_SYS_CAMS,
    MACT_SYS_DUCTS,
    MACT_TOGGLE_MON,
    MACT_USE_DEATH_COIN,
    MACT_ZERO_FLIP,
    NIGHT_FRAMES,
    OFF_LOOK_RIGHT,
    OFF_TYPE_LOL,
    TOTAL_ACTION_LOGITS,
)
from ucnrl.sim.reflex import PlushtrapReflex, TracedReflex


ANY = [k for k in range(34) if k != MACT_USE_DEATH_COIN]  # every monitor action, without a Death Coin in hand


def _look(frame: int, up: bool = False, cam: int = 5, **cues):
    o = torch.zeros(1, 148 + 18)
    o[0, 0] = (frame // 6) * 6 / NIGHT_FRAMES
    o[0, 41], o[0, 43], o[0, 45], o[0, 48 + cam] = float(not up), float(up), 1.0, 1.0
    o[0, 148 + 12], o[0, 148 + 13] = 1.0, 0.6  # XOR came 18 s ago
    for k, v in cues.items():
        o[0, int(k[1:])] = v
    return o


def _all_legal() -> torch.Tensor:
    m = torch.ones(1, TOTAL_ACTION_LOGITS, dtype=torch.bool)
    m[0, 20 + OFF_TYPE_LOL] = False  # legal only with Lolbit there or the screen covered
    m[0, 33 + MACT_USE_DEATH_COIN] = False  # only with one in hand
    return m


def _choices(frame: int, legal=None, **kw):
    r = PlushtrapReflex(1, "cpu")
    r.frame[:] = frame
    m = _all_legal() if legal is None else legal
    out = r.restrict(_look(frame, **kw), m)[0]
    return out[33:].nonzero().flatten().tolist(), bool(out[17]), bool(torch.equal(out[:17], m[0, :17]) and torch.equal(out[18:33], m[0, 18:33]))


def test_the_screen_goes_up_and_down_between_two_ticks() -> None:
    wait = [MACT_NOOP, MACT_RESET_VENT]
    down = [_choices(1800 + k)[0] for k in range(30)]
    assert [k for k, c in enumerate(down) if c == [MACT_TOGGLE_MON]] == list(range(18, 24))
    assert all(c == wait for k, c in enumerate(down) if not 18 <= k < 24)
    up = [_choices(1800 + k, up=True)[0] for k in range(30)]
    assert [k for k, c in enumerate(up) if c == [MACT_TOGGLE_MON]] == list(range(24, 29)) and up[0] == up[23] == wait
    assert not _choices(1800)[1] and _choices(1800)[2]  # the mask comes off, every other head stays free


def test_late_eyes_need_a_long_look_at_the_desk_before_a_raise() -> None:
    def raises(late: bool, down: int, **cues) -> list:
        r, out = PlushtrapReflex(1, "cpu", late_eyes=late), []
        r.frame[:] = 1800 + down
        for k in range(down, 75):
            out += [k] if r.restrict(_look(1800 + k, **cues), _all_legal())[0, 33:].nonzero().flatten().tolist() == [MACT_TOGGLE_MON] else []
            r.advance()
        return out

    assert raises(False, 10) == [*range(18, 24), *range(48, 54)] and raises(True, 0) == [*range(19, 24), *range(48, 54)]
    assert raises(True, 10) == list(range(48, 54))  # seen for 8-14 frames only: not in this half second
    assert raises(True, 20, _106=1.0) == [] and not raises(True, 0, _97=1.0)  # in the dark a frame counts half, behind a flash not at all


def test_it_gets_the_camera_and_sends_phantoms_away() -> None:
    assert _choices(1803, up=True, cam=1)[0] == [MACT_CAM_6]
    assert _choices(1803, up=True, _45=0.0)[0] == [MACT_SYS_CAMS]
    assert _choices(1803, up=True, _80=1.0)[0] == [MACT_SYS_CAMS] and _choices(1803, up=True, _82=1.0)[0] == [MACT_CAM_6]


def test_it_says_nothing_when_he_is_not_there_or_the_desk_needs_the_policy() -> None:
    free = ANY
    assert _choices(1820, _160=0.0)[0] == free  # no XOR
    assert _choices(1820, _161=0.4)[0] == free  # 12 s after him: not there yet
    assert _choices(1820, _149=1.0) == (free, True, True)  # scared off
    assert _choices(1820, _87=1.0) == (free, True, True) and _choices(1820, _66=1.0)[0] == free  # Nightmare BB, Golden Freddy
    assert _choices(4820)[0] == free  # the first threat's 20 s are over: an unbought plushie allows no other camera now
    m = _all_legal()
    m[0, 33 + MACT_TOGGLE_MON] = False  # the mask is still coming off
    assert _choices(1820, legal=m)[0] == [MACT_NOOP, MACT_RESET_VENT]


def test_a_death_coin_in_hand_is_used_on_funtime_foxy() -> None:
    m = _all_legal()
    m[0, 33 + MACT_USE_DEATH_COIN] = True
    assert _choices(380, legal=m, up=True, _160=0.0)[0] == [MACT_USE_DEATH_COIN]
    assert _choices(380, legal=m, up=True, cam=6, _160=0.0)[0] != [MACT_USE_DEATH_COIN]  # not on another camera
    assert MACT_USE_DEATH_COIN not in _choices(380, up=True, _160=0.0)[0]
    assert len(_choices(300, legal=m, up=True, _160=0.0)[0]) == 34  # the opening is the policy's


def test_only_the_current_threats_plushie_opens_the_cameras() -> None:
    free, m = ANY, _all_legal()
    r = PlushtrapReflex(1, "cpu")

    def choice(frame, **kw):
        r.frame[:] = frame
        return r.restrict(_look(frame, **kw), m)[0, 33:].nonzero().flatten().tolist()

    on_cam2 = dict(up=True, cam=1, _114=2 / 3)  # Circus Baby
    choice(4900, **on_cam2, _163=1.0, _164=1.0)
    assert choice(4910, _163=1.0, _164=1.0) == free  # the two others are bought: no use
    assert choice(4938, _165=1.0) == [MACT_TOGGLE_MON]  # bought after that look
    assert choice(8118, _165=1.0) == [MACT_TOGGLE_MON]  # 3 AM: a new threat, 20 s for every camera
    assert choice(9258, _165=1.0) == free  # unknown and unpaid
    choice(9300, up=True, cam=1, _114=1.0, _165=1.0, _164=1.0)  # Nightmare Mangle
    assert choice(9318, _165=1.0, _164=1.0) == [MACT_TOGGLE_MON]
    r.advance(torch.tensor([True]))
    assert choice(4938) == free  # nothing carries over into the next night


def test_it_does_not_raise_while_a_picture_covers_the_desk() -> None:
    m = _all_legal()
    m[0, 20 + OFF_TYPE_LOL] = True
    assert _choices(1820, legal=m) == ([MACT_NOOP, MACT_RESET_VENT], True, True)  # a scare: wait, with the mask on if the policy likes
    assert _choices(1820, legal=m, _110=1.0)[0] == [MACT_TOGGLE_MON]  # only Lolbit
    assert _choices(1820, _96=1.0)[0] == [MACT_NOOP, MACT_RESET_VENT]  # El Chip's ad
    assert _choices(1826, legal=m, up=True)[0] == [MACT_TOGGLE_MON]  # the way down stays on time


def test_the_clock_on_the_screen_corrects_the_count() -> None:
    r, m = PlushtrapReflex(1, "cpu"), _all_legal()
    for frame in range(1795, 1830):  # started in the middle of a night with a wrong count
        r.restrict(_look(frame), m)
        got = float(r.frame)
        r.advance()
    assert got == 1829
    r.advance(torch.tensor([True]))
    assert float(r.frame) == 0


def _late(frame: int, cam: int = 1, state: str = "down", air: float = 1.0, legal=None, xor: int = 3661, late_pause: bool = True, **cues):
    """One look at a night with XOR at ``xor``: (monitor choices, mask head, door heads as (open, closed) legal, rest of the mask untouched)."""
    r = PlushtrapReflex(1, "cpu", late_pause)
    r.frame[:], r.xor_at[:] = frame, xor
    m = _all_legal() if legal is None else legal
    o = torch.cat([_look(frame, state == "up", cam), torch.zeros(1, 1)], 1)
    o[0, 41], o[0, 42] = float(state == "down"), float(state == "rising")
    o[0, 148 + 13], o[0, 148 + 10] = min((frame - xor) / 1800.0, 1.0), air
    for k, v in cues.items():
        o[0, int(k[1:])] = v
    out = r.restrict(o, m)[0]
    assert torch.equal(out[6:16], m[0, 6:16]) and torch.equal(out[18:33], m[0, 18:33])
    return out[33:].nonzero().flatten().tolist(), out[16:18].tolist(), out[:6].tolist()


def _rising(click_waits: bool = False) -> torch.Tensor:
    m = _all_legal()
    m[0, 33:] = False
    m[0, [33 + MACT_NOOP, 33 + (MACT_TOGGLE_MON if click_waits else MACT_ZERO_FLIP)]] = True
    m[0, 33 + MACT_RESET_VENT] = not click_waits
    return m


FREE = (ANY, [True, True], [True] * 6)
SHUT = dict(_19=1.0, _20=1.0, _21=1.0)


def test_cam02_is_selected_in_time_once_he_is_sure_to_be_late() -> None:
    for xor, seen in ((-1, 0.0), (3661, 1.0)):  # not there yet at 61 s, or just come
        assert _late(3680, cam=5, xor=xor, _160=seen) == ([MACT_NOOP], [True, False], [False, True] * 3)
        assert _late(3680, cam=5, xor=xor, _160=seen, **SHUT)[0] == [MACT_TOGGLE_MON]
        assert _late(3690, cam=5, xor=xor, _160=seen, state="rising", legal=_rising())[0] == [MACT_CAM_2]
        assert _late(3690, cam=5, xor=xor, _160=seen, state="rising", legal=_rising(True))[0] == [MACT_TOGGLE_MON]
        assert _late(3680, cam=1, xor=xor, _160=seen) == FREE == _late(3590, cam=5, xor=-1, _160=0.0)
    assert _late(3680, cam=5, xor=3061) == FREE and _late(3680, cam=5, late_pause=False) == FREE


def test_a_late_plushtrap_gets_two_short_raises_before_he_can_kill() -> None:
    assert _late(5055) == FREE  # he comes at 75 s and can kill from 86.7 s on: the raises start 140 frames before
    assert _late(5070) == ([MACT_NOOP], [True, False], [False, True] * 3)  # the doors first, and the mask off
    assert _late(5070, **SHUT)[0] == [MACT_TOGGLE_MON]
    assert _late(5085, **SHUT)[0] == [MACT_NOOP]  # the raised frame would be a tick of the 0.5 s clock
    assert _late(5070, **SHUT, _87=1.0) == ([MACT_NOOP], [True, True], [True] * 6)  # Nightmare BB stands: the policy's
    assert _late(5080, state="rising", legal=_rising())[0] == [MACT_RESET_VENT]  # first the ventilation ...
    assert _late(5080, state="rising", legal=_rising(True))[0] == [MACT_TOGGLE_MON]  # ... with S behind it
    assert _late(5120, state="rising", legal=_rising(), air=40 / 3000)[0] == [MACT_CAM_6]  # then CAM 06
    jj = _all_legal()
    jj[0, [1, 3, 5]] = False
    assert _late(5070, legal=jj) == ([MACT_TOGGLE_MON], [True, False], [True, False] * 3)  # JJ holds the doors open: raise all the same


def test_the_screen_stays_down_until_the_next_threat_opens_the_cameras() -> None:
    on6 = dict(cam=5, air=0.3)
    assert _late(6000, **on6) == ([MACT_NOOP], [False, True], [True] * 6)  # mask on, no raise, doors free
    foxy = dict(_166=1.0, _157=0.55)
    assert _late(6000, **on6, **foxy) == ([MACT_TOGGLE_MON], [True, False], [True] * 6)  # his figurine stands there and is probably primed
    assert _late(6010, **on6, state="rising", legal=_rising())[0] == [MACT_ZERO_FLIP]
    assert _late(6000, **on6, **foxy, _63=1.0) == ([MACT_NOOP], [False, True], [True] * 6)  # Toy Chica wants the mask
    assert _late(6000, **on6, _166=1.0, _157=0.0)[0] == [MACT_NOOP]
    assert _late(8080, **on6, **foxy) == ([MACT_NOOP], [True, True], [True] * 6)  # too late for a flip, time to take the mask off
    assert _late(8118, **on6)[0] == [MACT_TOGGLE_MON] and _late(8118, **on6, _149=1.0) == FREE  # 3 AM: watch him, unless he is gone
    assert _late(8120, cam=5, air=0.99, state="rising", legal=_rising())[0] == [MACT_RESET_VENT]


def test_the_pause_is_only_for_nights_on_which_it_can_work() -> None:
    for frame in range(4000, 8090, 45):
        assert _late(frame, xor=3061) == FREE  # XOR at 51 s: the ventilation can't last from his limit to 3 AM
        assert _late(frame, late_pause=False) == FREE
    assert _late(6018, _114=1 / 3, _163=1.0)[0] == [MACT_TOGGLE_MON] and _late(6018, _114=1 / 3)[0] == [MACT_NOOP]  # plushie bought: he is watched
    assert _late(6000, cam=5, _10=1.0) == FREE  # power out
    r = PlushtrapReflex(2, "cpu", True)
    r.xor_at[:] = 3661.0
    r.advance(torch.tensor([True, False]))
    assert r.xor_at.tolist() == [-1.0, 3661.0]


def _foxy(frame: int, state: str = "down", cam: int = 1, his: float = 1.0, odds: float = 0.0, legal=None, r=None, **cues):
    """The mask on a night on which Plushtrap is gone: (monitor choices, mask head, light head, office choices, door heads)."""
    r = PlushtrapReflex(1, "cpu", True, True) if r is None else r
    r.frame[:] = frame
    m = _all_legal() if legal is None else legal
    o = torch.cat([_look(frame, state == "up", cam), torch.zeros(1, 1)], 1)
    o[0, 41], o[0, 42], o[0, 149], o[0, 166], o[0, 157] = float(state == "down"), float(state == "rising"), 1.0, his, odds
    for k, v in cues.items():
        o[0, int(k[1:])] = v
    out = r.restrict(o, m)[0]
    assert torch.equal(out[6:16], m[0, 6:16])
    return out[33:].nonzero().flatten().tolist(), out[16:18].tolist(), out[18:20].tolist(), out[20:33].nonzero().flatten().tolist(), out[:6].tolist()


OFFICE = [k for k in range(13) if k != OFF_TYPE_LOL]
IDLE = (ANY, [True, True], [True, True], OFFICE, [True] * 6)


def test_foxy_is_looked_at_once_under_his_figurine() -> None:
    r = PlushtrapReflex(1, "cpu", True, True)
    assert _foxy(3018, r=r) == ([MACT_NOOP], [True, False], [True, True], OFFICE, [False, True] * 3)  # the doors first, and the mask off
    assert _foxy(3036, r=r, **SHUT)[0] == [MACT_NOOP]  # the raised frames would meet a tick
    assert _foxy(3048, r=r, **SHUT)[0] == [MACT_TOGGLE_MON]
    assert _foxy(3050, r=r, state="rising", legal=_rising())[0] == [MACT_CAM_5]
    assert _foxy(3055, r=r, state="rising", legal=_rising(True))[0] == [MACT_NOOP]  # no S behind this click
    assert _foxy(3062, r=r, state="up", cam=4)[0] == [MACT_CAM_2] and bool(r.looked)
    got = _foxy(3067, r=r, state="up", cam=1)
    assert got[0] == [MACT_TOGGLE_MON] and got[4] == [False, True] * 3  # the doors stay shut until the screen is down
    assert _foxy(3078, r=r, **SHUT)[0] == [MACT_NOOP] or _foxy(3108, r=r) == IDLE
    assert _foxy(3120, r=r) == IDLE  # once is enough
    r.advance(torch.tensor([True]))
    assert not r.looked.any() and not r.kind.any() and float(r.pressed) < 0


def test_free_flips_bring_foxys_figurine_for_the_look() -> None:
    r = PlushtrapReflex(1, "cpu", True, True)
    assert _foxy(3018, his=0.0, odds=0.6, r=r) == ([MACT_TOGGLE_MON], [True, False], [True, True], OFFICE, [True] * 6)  # no doors for this one
    assert _foxy(3025, his=0.0, odds=0.6, r=r, state="rising", legal=_rising())[0] == [MACT_ZERO_FLIP]
    assert _foxy(3018, his=0.0, odds=0.4) == IDLE == _foxy(3018, his=0.5, odds=0.9)  # hardly primed; or nobody knows whose it is


def test_a_press_that_is_still_on_its_way_keeps_its_raise() -> None:
    """The input delay is 0-2 frames: S goes out on the last allowed frame, and the screen only starts to rise when no new S would."""
    r = PlushtrapReflex(1, "cpu", True, True)
    assert _foxy(3034, r=r, **SHUT)[0] == [MACT_TOGGLE_MON]
    assert _foxy(3035, r=r, **SHUT)[0] == [MACT_NOOP] and int(r.kind) == 1
    assert _foxy(3036, r=r, state="rising", legal=_rising())[0] == [MACT_CAM_5]
    r = PlushtrapReflex(1, "cpu", True, True)
    _foxy(3034, r=r, **SHUT)
    assert _foxy(3040, r=r, **SHUT)[0] == [MACT_NOOP] and int(r.kind) == 0  # the game never took it


def test_the_look_leaves_the_policy_alone_otherwise() -> None:
    assert _foxy(2990) == IDLE == _foxy(3700)  # too early; too late to be back on CAM 02 at 65 s
    assert _foxy(3018, _149=0.0, _160=0.0) == IDLE  # Plushtrap is still to come
    assert _foxy(3018, _60=0.2) == IDLE == _foxy(3018, _10=1.0)  # one of his parts is in the office; power out
    assert _foxy(3018, _63=1.0) == IDLE == _foxy(3018, _66=1.0) and _foxy(3018, _96=1.0) == IDLE  # Toy Chica, Golden Freddy, an ad
    assert _foxy(3018, r=PlushtrapReflex(1, "cpu", True)) == IDLE
    nbb = _foxy(3018, _87=1.0, _147=100 / 580)  # Nightmare BB stands: turn to him, then light him; the raise comes later
    assert nbb == (ANY, [True, True], [True, False], [OFF_LOOK_RIGHT], [True] * 6)
    assert _foxy(3018, _87=1.0, _147=400 / 580) == (ANY, [True, True], [False, True], OFFICE, [True] * 6)


def test_every_head_keeps_a_choice() -> None:
    from ucnrl.sim.constants import ACTION_HEAD_DIMS

    n, g = 4096, torch.Generator().manual_seed(0)
    r = PlushtrapReflex(n, "cpu", True, True)
    for frame in range(3000, 9400, 31):
        o = (torch.rand(n, 167, generator=g) < 0.2).float()
        o[:, 0], o[:, 10], o[:, 160], o[:, 161] = (frame // 6) * 6 / NIGHT_FRAMES, 0.0, 1.0, min((frame - 3661) / 1800.0, 1.0)
        o[:, 41:45] = torch.nn.functional.one_hot(torch.randint(0, 4, (n,), generator=g), 4).float()
        m, s = torch.rand(n, TOTAL_ACTION_LOGITS, generator=g) < 0.5, 0
        for d in ACTION_HEAD_DIMS:  # doing nothing is always legal
            m[:, s], s = True, s + d
        out = r.restrict(o, m)
        s = 0
        for d in ACTION_HEAD_DIMS:
            assert out[:, s:s + d].any(1).all()
            s += d
        r.advance(frames=31.0)


def _errand(kind: int = 2):
    r = PlushtrapReflex(1, "cpu", late_eyes=True, fetch_coin=kind)
    r.show[:], r.desk_t[:], r.shut_t[:] = 2.0, 30.0, 40.0
    return r


def _fetch(frame: int, r, coins: int = 12, up: bool = False, cam: int = 5, rising: bool = False, legal=None, **cues):
    r.frame[:] = frame
    o = _look(frame, up=up, cam=cam, _160=0.0, _161=0.0, _19=1.0, _20=1.0, _21=1.0, _14=coins / 50.0, **cues)
    o[0, 42], o[0, 41] = float(rising), float(not up and not rising)
    out = r.restrict(o, _all_legal() if legal is None else legal)[0]
    r.advance()
    return out[33:].nonzero().flatten().tolist()


def test_the_death_coin_is_fetched_as_soon_as_ten_coins_are_there() -> None:
    r = _errand()
    assert _fetch(600, r) == [MACT_NOOP]  # not on one of the 0.5 s ticks ...
    assert _fetch(620, r) == [MACT_TOGGLE_MON]
    assert _fetch(625, r, rising=True) == [MACT_CAM_7]  # ... the click waits for the screen
    assert _fetch(634, r, up=True, cam=6) == [MACT_BUY_DEATH_COIN]
    assert _fetch(638, r, up=True, cam=6, coins=2, _15=1.0) == [MACT_CAM_6]
    m = _all_legal()
    m[0, 33 + MACT_USE_DEATH_COIN] = True
    assert _fetch(642, r, up=True, coins=2, legal=m, _15=1.0) == [MACT_USE_DEATH_COIN]
    assert _fetch(646, r, up=True, coins=2, _16=1.0) == [MACT_TOGGLE_MON]  # done: down
    assert len(_fetch(700, r, coins=2, _16=1.0)) > 30  # and never again
    assert len(_fetch(3800, _errand())) > 30  # too late: only CAM 02 is safe now


def test_a_night_opens_on_the_cameras_and_without_him_nothing_is_fetched() -> None:
    r = PlushtrapReflex(1, "cpu", late_eyes=True, fetch_coin=2)
    assert _fetch(4, r, coins=0) == [MACT_TOGGLE_MON]
    for k in range(60):
        _fetch(100 + k, r, coins=3, up=True)  # CAM 06 for a second, and no sign
    r.desk_t[:], r.shut_t[:] = 30.0, 40.0
    assert len(_fetch(620, r)) > 30


def test_missing_coins_are_looked_for_only_when_asked() -> None:
    assert len(_fetch(620, _errand(1), coins=8)) > 30 and _fetch(620, _errand(2), coins=8) == [MACT_TOGGLE_MON]
    r = _errand()
    r.errand[:] = True
    none = _all_legal()
    none[0, 33 + MACT_COLLECT_COINS] = False
    first = [_fetch(632 + k, r, coins=8, up=True, cam=6, legal=none) for k in range(12)]
    assert first[0] == [MACT_NOOP] and first[-1] == [MACT_CAM_6]  # no coin in sight for nine frames: the next camera
    assert _fetch(645, r, coins=8, up=True) == [MACT_COLLECT_COINS]


def test_no_door_moves_while_bonnet_may_speak() -> None:
    r = PlushtrapReflex(1, "cpu", late_eyes=True, quiet=True)

    def doors(frame, **cues):
        r.frame[:] = frame
        return r.restrict(_look(frame, _160=0.0, _161=0.0, **cues), _all_legal())[0, :8].tolist()

    assert doors(3240, _20=1.0) == [True, False, False, True, True, False, True, False]  # the right door stays shut, the others open
    assert doors(3230) == [True] * 8 == doors(3260) and doors(1140) == [True] * 8


def test_the_music_box_is_kept_from_running_out() -> None:
    r = PlushtrapReflex(1, "cpu", late_eyes=True)

    def tools(frame, tool):
        r.frame[:] = frame
        o = _look(frame, _160=0.0, _161=0.0)
        o[0, 35 + tool] = 1.0
        out = r.restrict(o, _all_legal())[0, 10:16].nonzero().flatten().tolist()
        r.advance()
        return out

    first = next(k for k in range(1200) if tools(3000 + k, 1) == [5])
    assert 740 <= first <= 760  # 100 down to 25 at 6 a second
    back = next(k for k in range(1200) if len(tools(4000 + k, 5)) == 6)
    assert 235 <= back <= 245 and abs(float(r.box) - 45.0) < 0.2


def test_the_generator_runs_while_much_is_on() -> None:
    r = PlushtrapReflex(1, "cpu", late_eyes=True)

    def tools(frame, box, on=(), tool=5):
        r.frame[:], r.box[:], r.winding[:] = frame, box, False
        o = _look(frame, _160=0.0, _161=0.0, **{f"_{k}": 1.0 for k in on})
        o[0, 35 + tool] = 1.0
        return r.restrict(o, _all_legal())[0, 10:16].nonzero().flatten().tolist()

    assert tools(5000, 80.0, (19, 20, 21)) == [1] and len(tools(5000, 80.0, (19, 20))) == 6  # three doors: 25 a tick with a tool, 9 with the generator
    assert len(tools(5000, 30.0, (19, 20, 21))) == 6 and tools(5000, 20.0, (19, 20, 21)) == [5]  # the music box goes first
    assert 5 not in tools(NIGHT_FRAMES - 300, 36.0) and len(tools(NIGHT_FRAMES - 300, 30.0)) == 6  # 5 s left: 30 is enough
    assert len(tools(NIGHT_FRAMES - 60, 12.0)) == 5  # and nobody winds it any more


def test_the_duct_lure_is_placed_first() -> None:
    r = PlushtrapReflex(1, "cpu", late_eyes=True, fetch_coin=2)
    assert _fetch(30, r, coins=0, up=True) == [MACT_SYS_DUCTS]
    assert _fetch(34, r, coins=0, up=True, _45=0.0, _47=1.0) == [MACT_DUCT_LURE_L]
    assert len(_fetch(40, r, coins=0, up=True, _29=1.0)) > 30 and len(_fetch(260, r, coins=0, up=True)) > 30


def test_the_left_door_is_shut_when_the_screen_is_up() -> None:
    r = PlushtrapReflex(1, "cpu", late_eyes=True)
    r.desk_t[:] = 50.0

    def step(frame, **cues):
        r.frame[:] = frame
        o = _look(frame, _160=0.0, _161=0.0, **cues)
        if cues.get("_42"):
            o[0, 41] = 0.0
        out = r.restrict(o, _all_legal())[0]
        r.advance()
        return out[0:2].tolist(), bool(out[33 + MACT_TOGGLE_MON])

    assert step(5000, _19=1.0) == ([True, True], True)
    assert step(5001) == ([True, True], False)  # just opened: it can't be shut again in time
    assert step(5020, _42=1.0)[0] == [False, True] == step(5021, _42=1.0, _19=1.0)[0]  # rising: shut, and it stays so
    for k in range(16):
        last = step(5030 + k)
    assert last == ([True, True], True)


def test_nobody_raises_the_screen_while_nightmare_bb_stands() -> None:
    r = PlushtrapReflex(1, "cpu", late_eyes=True)
    down = lambda frame, **cues: (r.restrict(_look(frame, _160=0.0, _161=0.0, **cues), _all_legal())[0, 33 + MACT_TOGGLE_MON].item(), r.advance())[0]  # noqa: E731
    assert down(900) and not down(901, _87=1.0)
    assert not down(902, _25=1.0)  # behind the mask at pan 0 the eyeholes don't show him
    assert down(903, _26=1.0, _147=1.0)  # the light laid him down
    assert not down(904, _87=1.0) and not any(down(905 + k) for k in range(40)) and down(960)  # a false alarm is forgotten


def _crowd(frame: int, n: int, g: torch.Generator) -> torch.Tensor:
    o = (torch.rand(n, 167, generator=g) < 0.15).float()
    o[:, 0], o[:, 10] = (frame // 6) * 6 / NIGHT_FRAMES, 0.0
    o[:, 160], o[:, 161] = (torch.arange(n) % 7 > 0).float(), min(max(frame - 3661, 0) / 1800.0, 1.0)
    o[:, 41:45] = torch.nn.functional.one_hot(torch.randint(0, 4, (n,), generator=g), 4).float()
    return o


def test_the_live_players_traced_routines_match_the_plain_ones() -> None:
    n, g = 256, torch.Generator().manual_seed(2)
    plain = PlushtrapReflex(n, "cpu", True, True, True, 2)
    traced = TracedReflex(PlushtrapReflex(n, "cpu", True, True, True, 2), 167, TOTAL_ACTION_LOGITS)
    spoken = 0
    for k, frame in enumerate(range(2951, 9400, 29)):
        o, new, m = _crowd(frame, n, g), torch.arange(n) % 97 == k, torch.rand(n, TOTAL_ACTION_LOGITS, generator=g) < 0.7
        out = plain.restrict(o, m)
        assert torch.equal(traced.restrict(o, m), out), frame
        for r in (plain, traced):
            r.advance(new, 29.0)
        spoken += int((out != m).any(1).sum())
    assert spoken > 1000 and all(torch.equal(getattr(plain, k), getattr(traced.reflex, k)) for k in TracedReflex.STATE)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="records on the GPU")
def test_a_recorded_pause_matches_the_plain_one() -> None:
    from ucnrl.train.step_graph import StepGraph

    n, dev, g = 512, torch.device("cuda"), torch.Generator().manual_seed(1)
    plain, recorded = PlushtrapReflex(n, dev, True, True), PlushtrapReflex(n, dev, True, True)
    m = torch.rand(n, TOTAL_ACTION_LOGITS, generator=g).to(dev) < 0.7

    def body(s):
        s["out"] = recorded.restrict(s["obs"], m)
        recorded.advance(s["new"], 29.0)
        return s

    graph = StepGraph(body, {"obs": _crowd(3001, n, g).to(dev), "out": m.clone(), "new": torch.zeros(n, dtype=torch.bool, device=dev)}, [recorded])
    spoken = 0
    for k, frame in enumerate(range(3001, 9400, 29)):
        o, new = _crowd(frame, n, g).to(dev), torch.arange(n, device=dev) % 97 == k
        graph.load(obs=o, new=new)
        out = plain.restrict(o, m)
        plain.advance(new, 29.0)
        assert torch.equal(graph.run()["out"], out), frame
        spoken += int((out != m).any(1).sum())
    assert spoken > 1000


def _own(r, frame: int, state: str = "down", cam: int = 1, legal=None, **cues):
    """One frame of a quiet night: (monitor choices, mask head)."""
    r.frame[:], r.box[:] = frame, 40.0
    o = _look(frame, state == "up", cam, _160=0.0, _161=0.0)
    o[0, 41], o[0, 42], o[0, 44] = float(state == "down"), float(state == "rising"), float(state == "falling")
    for k, v in cues.items():
        o[0, int(k[1:])] = v
    m = _all_legal() if legal is None else legal
    out = r.restrict(o, m)[0]
    r.advance()
    assert bool(out[0]) == (state != "rising" or frame <= PlushtrapReflex.GUARD_FROM)  # the left door is shut while the screen goes up, whoever raised it
    assert torch.equal(out[1:16], m[0, 1:16]) and torch.equal(out[18:33], m[0, 18:33])  # the rest of the doors, tool, light and view stay with the policy
    return out[33:].nonzero().flatten().tolist(), out[16:18].tolist()


def test_a_raise_under_foxys_figurine_goes_by_cam05() -> None:
    make = lambda: PlushtrapReflex(1, "cpu", late_eyes=True, foxy_glimpse=True)  # noqa: E731
    r = make()
    assert _own(r, 1000, _59=1.0) == (ANY, [True, True])
    assert _own(r, 1005, "rising", cam=5, legal=_rising())[0] == [MACT_CAM_5]
    assert _own(r, 1010, "rising", cam=5, legal=_rising(True))[0] == [MACT_NOOP]  # the click waits for the screen
    assert _own(r, 1018, "up", cam=5)[0] == [MACT_CAM_5]  # it came too late: again
    assert _own(r, 1022, "up", cam=4)[0] == [MACT_CAM_6]  # there, and back to where it came from
    assert _own(r, 1026, "up", cam=5)[0] == ANY == _own(r, 1030, "up", cam=5)[0]  # once in a raise
    _own(r, 1040, "falling", cam=5)
    _own(r, 1060, _59=1.0)
    assert _own(r, 1070, "rising", cam=5, legal=_rising())[0] == [MACT_CAM_5]
    for frame, cues in ((400, {}), (3790, {}), (1000, dict(_60=0.2)), (1000, dict(_10=1.0))):  # the opening, too late, one of his parts, power out
        r = make()
        _own(r, frame, _59=1.0, **cues)
        assert len(_own(r, frame + 5, "rising", cam=5, legal=_rising(), **cues)[0]) == 3
    r = make()
    for k in range(25):
        _own(r, 1000 + k)  # a long look at the open desk: Bonnie's
    assert float(r.whose) == 0.0 and len(_own(r, 1030, "rising", cam=5, legal=_rising())[0]) == 3


def test_the_odds_of_the_figurine_survive_gaps_and_follow_the_lowerings() -> None:
    r = PlushtrapReflex(1, "cpu", late_eyes=True, foxy_flips=True)
    _own(r, 1000, _59=1.0)
    for k in range(40):
        _own(r, 1001 + k, _157=0.8)  # the eyes lose it: it can't have changed
    assert float(r.whose) == 1.0
    _own(r, 1050, "rising", _157=0.8), _own(r, 1063, "up", _157=0.8), _own(r, 1064, "falling"), _own(r, 1065, "falling")
    assert abs(float(r.whose) - 0.2) < 1e-6
    r.advance(torch.tensor([True]))
    assert float(r.whose) == 0.5 and not r.his.any() and not r.falling.any()


def test_the_routines_keep_no_view_of_the_observations() -> None:
    r = PlushtrapReflex(3, "cpu", True, True, True, 2, True, True)
    o = torch.cat([_look(4000), torch.zeros(1, 1)], 1).repeat(3, 1)
    r.restrict(o, _all_legal().repeat(3, 1))
    home = o.untyped_storage().data_ptr()
    assert [k for k in TracedReflex.STATE if getattr(r, k).untyped_storage().data_ptr() == home] == []


def test_a_zero_loop_raise_brings_bonnies_figurine_back() -> None:
    make = lambda: PlushtrapReflex(1, "cpu", late_eyes=True, foxy_flips=True)  # noqa: E731
    up_, behind = dict(_157=0.95), dict(_24=1.0, _25=1.0, _157=0.95)
    no_s = _all_legal()
    no_s[0, 33 + MACT_TOGGLE_MON] = False
    r = make()
    _own(r, 4000, _59=1.0)
    assert _own(r, 4010, legal=no_s, **behind) == ([MACT_NOOP], [True, False])  # the mask comes off
    assert _own(r, 4020, _86=0.1, **up_) == ([MACT_TOGGLE_MON], [True, False])  # the pointer brushed Nightmarionne: go on
    assert _own(r, 4022, "rising", legal=_rising())[0] == [MACT_ZERO_FLIP]
    assert _own(r, 4023, "rising", legal=_rising(True))[0] == [MACT_NOOP]
    assert _own(r, 4035, "falling")[0] == [MACT_NOOP] and _own(r, 4050) == (ANY, [True, True]) and not r.flipping.any()
    for frame, cues in ((3700, behind), (15800, behind), (4010, dict(behind, _157=0.8)), (4010, dict(behind, _86=0.1)), (4010, dict(behind, _63=1.0)),
                        (4010, dict(behind, _87=1.0)), (4010, dict(behind, _60=1.0)), (4010, dict(behind, _96=1.0))):
        r = make()
        r.whose[:] = 1.0
        got = _own(r, frame, **cues)  # too early, too late, hardly primed, Nightmarionne, Toy Chica, Nightmare BB, all parts there, an ad
        assert got[1] == [True, True] and len(got[0]) > 30, cues
    r = make()
    r.whose[:] = 0.3
    assert _own(r, 4010, **behind)[1] == [True, True]


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_foxys_routines_traced_and_recorded_match_the_plain_ones(dev) -> None:
    if dev == "cuda" and not torch.cuda.is_available():
        pytest.skip("records on the GPU")
    from ucnrl.sim.constants import ACTION_HEAD_DIMS

    n, g = 512, torch.Generator().manual_seed(4)
    make = lambda: PlushtrapReflex(n, dev, True, True, True, 2, True, True)  # noqa: E731
    plain, other, spoken = make(), make(), 0
    legal = torch.rand(n, TOTAL_ACTION_LOGITS, generator=g) < 0.7

    def crowd(frame):  # mostly quiet desks with a figurine that may be primed
        o = _crowd(frame, n, g)
        o[:, [10, 60, 61, 63, 65, 66, 83, 86, 87, 96, 97, 109]] *= (torch.rand(n, 12, generator=g) < 0.1).float()
        o[:, 59], o[:, 157], o[:, 45] = (torch.rand(n, generator=g) < 0.5).float(), torch.rand(n, generator=g), 1.0
        o[:, 48:56] = torch.nn.functional.one_hot(torch.randint(0, 8, (n,), generator=g), 8).float()
        return o.to(dev)

    s = 0
    for d in ACTION_HEAD_DIMS:  # doing nothing is always legal
        legal[:, s], s = True, s + d
    legal = legal.to(dev)
    if dev == "cpu":
        fast = TracedReflex(other, 167, TOTAL_ACTION_LOGITS)
    else:
        from ucnrl.train.step_graph import StepGraph

        def body(s):
            s["out"] = other.restrict(s["obs"], legal)
            other.advance(s["new"], 7.0)
            return s

        fast = StepGraph(body, {"obs": crowd(421), "out": legal.clone(), "new": torch.zeros(n, dtype=torch.bool, device=dev)}, [other])
    for k, frame in enumerate(range(421, 9400, 7)):
        o, new = crowd(frame), torch.arange(n, device=dev) % 997 == k
        out = plain.restrict(o, legal)
        plain.advance(new, 7.0)
        if dev == "cpu":
            got = fast.restrict(o, legal)
            fast.advance(new, 7.0)
        else:
            fast.load(obs=o, new=new)
            got = fast.run()["out"]
        assert torch.equal(got, out), frame
        s = 0
        for d in ACTION_HEAD_DIMS:
            assert out[:, s:s + d].any(1).all()
            s += d
        spoken += int(((plain.visit > 0) | plain.flipping).sum())
    assert spoken > 1000
