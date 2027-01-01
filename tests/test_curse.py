"""Bonnie's curse, and a scare that did not come, as a player without game memory knows them."""

import torch

from ucnrl.bridge.cues import Averted, Curse, Stays
from ucnrl.sim.constants import NUM_ACTION_HEADS, PF_SCARE_FRAMES
from ucnrl.sim.public_memory import PublicMemory


def test_cam05_under_bonnies_figurine_curses_the_cameras_for_a_time_that_the_level_says() -> None:
    c = Curse()
    assert c.update(700, True, 0.9, 20) == (False, False)  # Foxy's figurine: he is watched
    assert c.update(710, True, 0.1, 20) == (True, False)
    assert c.update(760, False, 0.1, 20) == (True, False) and c.update(761, False, 0.1, 20) == (True, True)
    assert c.update(1409, True, 0.1, 20) == (True, True)  # looking again doesn't make it longer
    assert c.update(1410, False, 0.1, 20) == (False, False)
    c.reset()
    assert c.update(100, True, 0.0, 45) == (False, False) and c.update(100, True, 0.0, 20)[0]  # too early to know whose it is


def test_above_40_a_curse_without_its_sound_is_taken_back() -> None:
    def cursed(ai: int, heard: range, ears: bool = True) -> int:
        c = Curse()
        return sum(c.update(l, l == 2000, 0.4, ai, l in heard if ears else None)[0] for l in range(1990, 4000))

    assert cursed(45, range(2040, 2090)) == 1200 and cursed(45, range(0)) == 56
    assert cursed(20, range(0)) == 700 and cursed(45, range(0), ears=False) == 1200  # up to 40 the desk says whose figurine it is, and a door often covers the sound


def test_golden_freddy_who_stayed_through_a_raise_is_put_back_into_the_memory() -> None:
    from types import SimpleNamespace

    def told(ai: int, seen: str) -> list:
        s, mem = Stays(), SimpleNamespace(gf=[False], ai=[ai])
        return [i for i, c in enumerate(seen) if s.update(mem, c == "x")] + [mem.gf[0]]

    assert told(50, "..xx.xxxx") == [7, True]  # three looks in a row, and said once
    assert told(40, "xxx") == [2, True] and told(20, "xxxxxx") == [False]  # below 39 he may not come at all: as in training


def test_a_scare_of_phantom_freddy_that_did_not_come_is_noticed() -> None:
    """His clock has run out as the memory counts it, and he is still to be seen: he goes on coming nearer, instead of being gone for 15 s. A count that is a tick early, which he
    outlives by 15 loops and the eyes by 4 more, is none of that: he does scare."""
    for sights, there in (([0.8] * 30, True), ([0.9, 0.9] + [0.0] * 28, False), ([0.9] * 19 + [0.0] * 11, False), ([0.9] * 24 + [0.0] + [0.9] * 5, False)):
        mem, a, said = PublicMemory(1, "cpu", version=12), Averted(), []
        mem.set_ai(70)
        obs = torch.zeros((1, 148))
        obs[0, 41] = 1.0
        mem.observe(obs)
        step = lambda: mem.observe(obs, torch.zeros((1, NUM_ACTION_HEADS), dtype=torch.long), 1, landed=torch.tensor([-1]), busy=torch.tensor([False]))  # noqa: E731
        while int(mem.pf_js[0]) == 0:
            step()
            assert not a.update(mem, 0.9)
        assert int(mem.pf_js[0]) == PF_SCARE_FRAMES and int(mem.ghost[0]) > 900
        for seen in sights:
            step()
            said += [a.update(mem, seen)]
        assert sum(map(bool, said)) == there
        assert int(mem.ghost[0]) < 60 if there else int(mem.ghost[0]) > 900
