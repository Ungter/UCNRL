"""Old Man Consequences without game memory from AI 30 to 49 (bridge/own.Hook): his clock, what the eyes say, and what an S says that was taken or refused."""

from __future__ import annotations

import pytest

from ucnrl.bridge.own import Body


def _night(ai: int, loops: int, hooks: range = range(0), seen: range = range(0)) -> Body:
    b = Body(ai)
    for _ in range(loops):
        b.loop += 1
        b._omc()
        if b.loop in hooks:
            b.hooks.append(b.loop)
        b.fishing(b.loop in seen, True)
    return b


def test_without_a_hook_the_monitor_is_locked_when_his_time_is_over() -> None:
    b = _night(41, 301 + b_nibble(41) + 1, seen=range(306, 350))
    assert b.lock == (301 + b_nibble(41), 301 + b_nibble(41) + 709) and b.locked(b.loop)


def b_nibble(ai: int) -> int:
    return Body(ai).nibble


def test_a_fish_that_is_gone_early_was_caught() -> None:
    b = _night(40, 360, hooks=range(293, 323), seen=range(306, 324))  # (he comes to the target from the right, 18 loops after the first tick)
    assert not b.locked(b.loop)
    assert not any(_night(40, n, hooks=range(293, 323), seen=range(306, 324)).locked(n) for n in (400, 600))


def test_c_beside_the_target_takes_nobody_and_over_it_he_is_gone_at_once() -> None:
    assert _night(44, 345, hooks=range(293, 315), seen=range(306, 334)).locked(345) and not _night(44, 345, hooks=range(293, 321), seen=range(306, 322)).locked(345)
    b = _night(44, 322, hooks=range(321, 322))
    assert b.hook.w[299:302].sum() > 0.9


@pytest.mark.parametrize("ai", [47, 49])
def test_an_s_says_what_the_eyes_cannot(ai: int) -> None:
    hooks = range(293, 315)
    refused, taken = _night(ai, 400, hooks), _night(ai, 400, hooks)
    refused.hook.tried(False, 17)
    refused._weigh()
    begins = 301 + b_nibble(ai)
    assert refused.lock == (begins, begins + 299 + 10 * ai)
    taken.hook.tried(True, 17)
    taken._weigh()
    assert not taken.locked(400) and taken.hook.l.sum() < 0.2


def test_the_level_may_be_known_some_loops_after_the_night_began() -> None:
    """In a session every night has its own level. The clock of the new one began when it was told, 26 loops late, and at AI 49 the player pressed S into the lock (session 98)."""
    b = Body(32)
    for _ in range(26):
        b.loop += 1
        b._omc()
    b.ai = 49
    for _ in range(300):
        b.loop += 1
        b._omc()
    assert b.lock == (305, 305 + 789)


def test_what_was_seen_before_a_lock_says_nothing_about_the_next_visit() -> None:
    b = Body(20)  # (below 30 by the rules of before)
    b.loop, b.fish_off, b.fish_was = 500, 9, True
    b._come(500, False)
    assert b.fish_off == 0 and not b.fish_was
