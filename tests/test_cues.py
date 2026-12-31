"""Tests for the cue reader: each of the game's variables lands in the simulator's slot, and only when it could be perceived."""

from __future__ import annotations

import numpy as np

from ucnrl.bridge.cues import AUDIO_CUES, VISUAL_CUES, has_death_coin, memory_cues, memory_mask, memory_targets, snapshot_labels
from ucnrl.bridge.ucn_memory import SPRITE_VISIBLE, ActiveObj, UCNSnapshot
from ucnrl.bridge.ucn_state import build_mask, build_obs, decode_state
from ucnrl.sim.constants import MACT_COLLECT_COINS, OFF_CLICK_HELPY, OFF_PAY_ROCKSTAR_FREDDY, WET_SIGN_RANGES


def _act(name, *vals, x=960, y=540, visible=False):
    return ActiveObj(name, x, y, 4, tuple(vals) + (0,) * (12 - len(vals)), w=100, h=100, hot_x=50, hot_y=50,
                     sprite=SPRITE_VISIBLE if visible else 1)


def _snap(objs=(), scroll=200, **counters) -> UCNSnapshot:
    c = {"viewing cam": 1, "viewing system": 1, "real power left": 9000, "tens": 1, "screen up?": 0, "time": 12}
    c.update({k.replace("_", " "): v for k, v in counters.items()})
    s = UCNSnapshot(0.0, 0, scroll, counters=c)
    for a in (_act("pass out", 400), _act("static", 220), _act("mask", 0), _act("Active 28"), *objs):
        s.actives.setdefault(a.name, []).append(a)
    return s


def _up(cam, objs=(), **counters):
    return _snap(objs, **{"screen up?": 1, "viewing cam": cam, **counters})


def test_office_cues_follow_the_events() -> None:
    v = snapshot_labels(_snap([_act("figurine", 2), _act("Active 22", visible=True), _act("Toy Bonnie", 1, 0, 260), _act("SBaby", 3),
                               _act("Phantom Freddy", 51), _act("RFreddy", 2), _act("BB in vent", 0, 120)], scroll=500))
    assert v[59] == 1 and v[89] == 1 and (v[61], v[62]) == (1, 1) and (v[99], v[100]) == (1, 1) and v[90] == 1
    assert abs(v[79] - 0.8) < 1e-6
    assert v[67] == 1  # the side vent is on screen at this pan
    assert snapshot_labels(_snap([_act("BB in vent", 0, 120)], scroll=0))[67] == 0  # and off screen here
    assert snapshot_labels(_snap([_act("figurine", 1)]))[59] == 0  # Bonnie's
    behind = _snap([_act("figurine", 2)])
    behind.actives["mask"] = [_act("mask", 2)]
    assert snapshot_labels(behind)[59] == 0 and snapshot_labels(behind, mask_blind=False)[59] == 1


def test_a_death_coin_is_owned_from_the_loop_that_took_the_coins() -> None:
    assert has_death_coin(_up(7, [_act("Dcoin", 0), _act("buy Dcoin", 0)])) == (False, False)
    assert has_death_coin(_up(7, [_act("Dcoin", 0), _act("buy Dcoin", 1)])) == (True, False)  # its icon comes with a later event (#1148, #1150)
    assert has_death_coin(_up(6, [_act("Dcoin", 1), _act("buy Dcoin", 1)])) == (True, False)
    assert has_death_coin(_up(6, [_act("Dcoin", 2), _act("buy Dcoin", 1)])) == (False, True)


def test_heard_cues_survive_the_monitor_and_the_mask() -> None:
    s = _up(4, [_act("cschar 32", 1, 0, 0, 20, 0, 40), _act("cschar 34", 0, 0, 6600, 20)], **{"Ballora location": 2, "Ballora volume": 85})
    v = snapshot_labels(s)
    assert (v[71], v[72]) == (0, 0.5) and v[73] == 1 and abs(v[95] - 0.67) < 1e-6
    assert not set(AUDIO_CUES) & set(VISUAL_CUES)


def test_camera_cues_need_their_camera_and_a_clear_picture() -> None:
    fig = _act("figurine", 2, 0, 0, 0, 0, 0, 6)
    assert abs(snapshot_labels(_up(5, [fig]))[117] - 0.4) < 1e-6  # every stage from 4 on looks the same
    assert snapshot_labels(_up(6, [fig]))[117] == 0
    assert snapshot_labels(_up(6, Plushtrap=1))[119] == 1 and snapshot_labels(_up(6, Plushtrap=2))[120] == 1
    noisy = _up(6, Plushtrap=1)
    noisy.actives["static"] = [_act("static", 60)]
    assert snapshot_labels(noisy)[119] == 0 and snapshot_labels(noisy, cam_static=False)[119] == 1
    v = snapshot_labels(_up(6, [_act("Rockstar Bonnie", 3, 50), _act("F coin 2", 1), _act("F coin 2", 7)]))
    assert v[122] == 1 and abs(v[121] - 1 / 11) < 1e-6  # guitar camera 3 is CAM 06; one coin shows


def test_map_icons_read_like_the_sim() -> None:
    from ucnrl.sim.constants import DUCT_LANE, DUCT_PROG, VENT_PATH_LENGTHS, VENT_SEG_ENDS

    pan = 300
    objs = [_act("create path objects", x=91 + pan, y=263), _act("end 2", x=674 + pan, y=804), _act("mangle path", 2),
            _act("cschar 8", 0, 0, 0, 20), _act("Mangle icon", x=156 + 243 + pan, y=323 - 177), _act("cschar 11", 0, 0, 0, 20),
            _act("Springtrap icon", x=674 + pan, y=804), _act("cschar 20", 0, 0, 0, 20), _act("Ennard icon", x=156 + pan, y=323)]
    v = snapshot_labels(_snap(objs, scroll=pan, **{"screen up?": 1, "viewing system": 2}))
    assert abs(v[132] - VENT_SEG_ENDS[1][1] / VENT_PATH_LENGTHS[1]) < 5e-3 and v[134] == 1.0
    assert v[135] == 0.0  # Ennard's icon isn't shown right now
    ducts = [_act("cschar 28", 0, 0, 0, 20), _act("green alert", 0, 30, x=415 + pan, y=465), _act("cschar 29", 0, 0, 0, 20),
             _act("green alert 2", x=930 + pan, y=465), _act("cschar 45", 0, 0, 0, 20), _act("brown alert 2", 0, 0, 1, x=795 + pan, y=745)]
    v = snapshot_labels(_snap(ducts, scroll=pan, **{"screen up?": 1, "viewing system": 3}))
    assert abs(v[137] - DUCT_PROG[19]) < 1e-6 and v[142] == DUCT_LANE[19] and v[138] == 0.0  # hidden until it moves again
    assert v[141] == 1.0 and v[146] == 1.0  # at the right exit


def test_an_ad_covers_sights_but_not_sounds() -> None:
    v = snapshot_labels(_snap([_act("Active 34", 200), _act("Active 22", visible=True), _act("cschar 32", 1, 0, 0, 20, 0, 40)]))
    assert v[96] == 1 and v[89] == 0 and v[73] == 1


def test_clicks_are_offered_where_the_object_is() -> None:
    s = _snap([_act("Active 22", visible=True, x=1017, y=449), _act("RFreddy", 2), _act("pay 5", x=1625, y=420)], scroll=300, **{"F coin": 3})
    st = decode_state(s)
    cue = memory_cues(s, st)
    m = build_mask(st, memory_mask(s, st, cue))[0]
    assert m[20 + OFF_CLICK_HELPY] and not m[20 + OFF_PAY_ROCKSTAR_FREDDY]  # five coins needed
    t = memory_targets(s, st)
    assert t["HELPY"] == (479, 298) and abs(t["PAY_RF"][0] - 931) <= 1
    c = _up(7, [_act("F coin 2", 1, x=900, y=600)])
    st = decode_state(c)
    m = build_mask(st, memory_mask(c, st, memory_cues(c, st)))[0]
    assert m[33 + MACT_COLLECT_COINS] and memory_targets(c, st)["CAM_COIN_CENTER"] == (467, 400)


def test_labels_stay_in_range() -> None:
    v = build_obs(decode_state(_snap()), memory_cues(_snap(), decode_state(_snap())))
    assert v.shape == (1, 148) and np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1


def test_the_wet_floor_sign_is_clicked_where_it_shows() -> None:
    lo, hi = WET_SIGN_RANGES[0]
    for pan in (0, 300, 500, 540, 580):
        s = _snap([_act("wet floor 2", x=538, y=900)], scroll=pan, wet_floor_side=0)
        got = memory_targets(s, decode_state(s)).get("WET_FLOOR_LIVE")
        assert (got is not None) == (hi - pan >= 20), pan
        if got:
            # the pointer turns the view to the left on its way and between its two clicks
            assert all(lo - 1 <= got[0] * 1.5 + max(0, pan - turned) <= hi + 1 for turned in (50, 90)) and got[0] >= 6


def test_closing_a_door_is_not_offered_while_jj_is_inside() -> None:
    s = _snap()
    st = decode_state(s)
    v = memory_cues(s, st)
    assert memory_mask(s, st, v)[0, 1:8:2].all()
    v[0, 32] = 1.0
    assert not memory_mask(s, st, v)[0, 1:8:2].any()
    v[0, 32], v[0, 78] = 0.0, 1.0
    assert memory_mask(s, st, v)[0, 1:8:2].tolist() == [True, True, False, True]
    st.front_vent = True  # nobody gets in through a shut vent: the eyes are wrong
    assert memory_mask(s, st, v)[0, 1:8:2].all()
