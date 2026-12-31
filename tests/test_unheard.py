"""Bonnet, whose voice is swallowed now and then."""

from ucnrl.bridge.cues import Unheard


def test_he_is_said_to_be_there_on_the_ticks_on_which_he_is_overdue() -> None:
    u = Unheard()
    said = [l for l in range(2000, 2643) if u.update(l, False)]
    said += [l for l in range(2643, 6543) if u.update(l, 2643 + 26 <= l <= 2690)]
    assert not said  # nothing before he was heard once, and nothing until he can come again
    said = [l for l in range(6543, 9000) if u.update(l, False)]
    assert {(l - 243) // 300 for l in said} == {21, 22, 23, 24} and all(32 <= (l - 243) % 300 <= 66 for l in said)
    assert not [l for l in range(9000, 11000) if u.update(l, False)]  # he has come and gone in the meantime
    u.reset()
    [u.update(l, l == 2670) for l in range(2643, 6543)]
    assert not [l for l in range(6543, 6800) if u.update(l, 6569 <= l <= 6600)] and u.came == 6543  # heard: nothing is made up
