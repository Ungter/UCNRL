"""C around Old Man Consequences' tick, from AI 30 to 49 (public memory v11, bridge/own.py): legal without seeing his fish, and a catch that nobody saw."""

from __future__ import annotations

import torch

from ucnrl.agents.policy import AsymmetricRecurrentActorCritic, adapt_input_dims
from ucnrl.bridge.own import Body
from ucnrl.bridge.ucn_state import M_OFF, MemoryGameState, build_mask
from ucnrl.sim.constants import NUM_ACTION_HEADS, OFF_OMC_CATCH, OFF_TYPE_LOL, TOTAL_ACTION_LOGITS
from ucnrl.sim.public_memory import MEM_DIMS, SIM_OBS_DIM, V7_FROM, PublicMemory
from ucnrl.sim.seeing import SeeingModel


def _run(m: PublicMemory, frames: int, fish=lambda f: False, lock=lambda f: False, hook: bool = True) -> list:
    """Frames of a lowered screen -> [(frame, C is legal unseen, frames that the monitor stays free)]. ``hook``: C goes out whenever it is legal."""
    out, cmd = [], torch.zeros(1, NUM_ACTION_HEADS, dtype=torch.long)
    for _ in range(frames):
        f = int(m.frame) + 1
        cmd[0, 8] = OFF_OMC_CATCH if hook and bool(m.fish_due) else 0
        o = torch.zeros(1, SIM_OBS_DIM)
        o[0, 41], o[0, 88], o[0, 33] = 1.0, float(fish(f)), float(lock(f))
        m.observe(o, cmd)
        out.append((int(m.frame), bool(m.fish_due), int(m.free_left)))
    return out


def _memory(ai: int, version: int = 11) -> PublicMemory:
    m = PublicMemory(1, "cpu", version=version)
    m.set_ai(ai)
    o = torch.zeros(1, SIM_OBS_DIM)
    o[0, 41] = 1.0
    m.observe(o)
    return m


def test_c_is_legal_around_his_tick_and_only_from_30_to_49() -> None:
    legal = [f for f, due, _ in _run(_memory(45), 340) if due]
    assert legal[0] == 300 - PublicMemory.FISH_AHEAD and legal[-1] == 318 + PublicMemory.FISH_AFTER - 1 and len(legal) == legal[-1] - legal[0] + 1
    assert not any(due for _, due, _ in _run(_memory(29), 330)) and not any(due for _, due, _ in _run(_memory(50), 330))


def test_a_catch_that_nobody_saw_starts_his_clock_anew() -> None:
    """The simulator's own times (tests/test_unlocked.py): at 45 he is there at 300, over the target and caught at 318, there again at 617, caught at 620, there at 919."""
    free = {f: left for f, _, left in _run(_memory(45), 960)}
    assert free[299] == 1 and free[300] == free[317] == 0 and free[318] == 299
    assert free[616] == 1 and free[617] == 0 and free[620] == 299 and free[919] == 0 and free[922] == 299
    free = {f: left for f, _, left in _run(_memory(45), 440, fish=lambda f: 305 <= f < 323 or 400 < f < 420)}  # what the eyes say, late or wrong, changes nothing
    assert free[318] == 299 and free[322] == 295 and free[430] == 187
    # at 49 he is gone after four frames; behind the lock (300 + 490 frames) he comes over the target
    free = {f: left for f, _, left in _run(_memory(49), 1800, lock=lambda f: 304 <= f < 1094)}
    assert free[1000] == 300 and free[1393] == 0 and free[1394] == 299 and free[1693] == 0
    # without a C he stays until the lock comes, and if none comes somebody has caught him unnoticed
    free = {f: left for f, _, left in _run(_memory(45), 340, hook=False)}
    assert free[325] == 0 and free[335] > 280


def test_from_50_on_a_sight_of_the_fish_is_false_and_his_clock_goes_on() -> None:
    free = {f: left for f, _, left in _run(_memory(70), 290, fish=lambda f: 250 <= f < 260)}
    assert free[249] == 51 and free[260] == 40


def test_older_revisions_count_as_before() -> None:
    a, b = _run(_memory(45, 10), 700, hook=False), _run(_memory(20, 11), 700, hook=False)
    assert [x[2] for x in a] == [x[2] for x in b] == [300 - f % 300 for f in range(1, 701)]
    m = _memory(45)
    _run(m, 296)
    assert m.features().shape[1] == MEM_DIMS[11] and m.features()[0, 88] == 1 and _memory(45, 10).features().shape[1] == MEM_DIMS[10]


def test_the_mask_says_the_same_whether_he_is_there_or_not() -> None:
    eyes = SeeingModel(2, "cpu")
    obs = torch.zeros(2, SIM_OBS_DIM)
    obs[0, 88] = 1.0  # he is there in the first row, and nobody has noticed him yet
    mask = torch.ones(2, TOTAL_ACTION_LOGITS, dtype=torch.bool)
    mask[1, 20 + OFF_OMC_CATCH] = mask[0, 20 + OFF_TYPE_LOL] = mask[1, 20 + OFF_TYPE_LOL] = False  # (with a legal L-O-L something would cover the screen)
    due = torch.tensor([True, True])
    assert eyes.clicks(obs, mask, fish=due)[:, 20 + OFF_OMC_CATCH].tolist() == [True, True]
    assert eyes.clicks(obs, mask, fish=~due)[:, 20 + OFF_OMC_CATCH].tolist() == [False, False]
    obs[:, 10] = 1.0  # without power C does nothing
    assert not eyes.clicks(obs, mask, fish=due)[:, 20 + OFF_OMC_CATCH].any()


def _night(ai: int, hooks: range, until: int, shown=lambda loop: False) -> Body:
    b = Body(ai)
    for loop in range(1, until + 1):
        b.step([("key", "C", True)] if loop in hooks else [])
        b.fishing(shown(loop), True)
    return b


def test_the_bridge_takes_an_unseen_visit_with_c_for_a_catch() -> None:
    b = _night(40, range(293, 321), 360)
    assert not any(b.locked(x) for x in range(300, 700)) and b.visit < 0
    b = _night(40, range(0), 360)  # nobody pressed C and nobody saw him: he was there to the end
    assert b.locked(355)


def test_the_bridges_mask_offers_c_unseen() -> None:
    st = MemoryGameState(in_night=True)
    assert build_mask(st, fish_due=True)[0, M_OFF + OFF_OMC_CATCH] and not build_mask(st)[0, M_OFF + OFF_OMC_CATCH]
    st.power_out = True
    assert not build_mask(st, fish_due=True)[0, M_OFF + OFF_OMC_CATCH]


def test_a_v10_policy_goes_on_unchanged_with_v11() -> None:
    torch.manual_seed(0)
    pol = {v: AsymmetricRecurrentActorCritic(obs_dim=SIM_OBS_DIM + MEM_DIMS[v], priv_dim=308 + MEM_DIMS[v] - V7_FROM, mem_dim=MEM_DIMS[v]) for v in (10, 11)}
    pol[11].load_state_dict(adapt_input_dims(pol[10].state_dict(), pol[11]))
    n, h = pol[10].actor.out.weight.shape[0], torch.zeros(3, 256)
    for net, known in (("actor", SIM_OBS_DIM + MEM_DIMS[10]), ("critic", 308 + MEM_DIMS[10] - V7_FROM)):
        x, acts = torch.randn(3, known), torch.zeros(3, n)
        old, new = (getattr(pol[v], net).step(torch.cat(y, 1), h)[0] for v, y in ((10, [x, acts]), (11, [x, torch.rand(3, 1), acts])))
        assert torch.allclose(old, new, atol=1e-6)
