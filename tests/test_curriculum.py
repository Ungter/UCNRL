"""CurriculumManager's late block (fixed shares of other stages while the target is 50/20) and bar overrides."""

from __future__ import annotations

import torch

from ucnrl.train.curriculum import CURRICULUM_STAGES, CurriculumManager


def _blocks(cm):
    return sorted((a, b, CURRICULUM_STAGES.index(st)) for a, b, st in cm.cohorts)


def test_late_block_composition() -> None:
    n = 4096
    cm = CurriculumManager(n, torch.device("cpu"), start_stage=16, max_stage=17, late_mix={15: 0.35, 14: 0.10},
                           late_from=16, late_replay=0.05)
    ai, _, _ = cm.build_roster()
    blocks = _blocks(cm)
    assert blocks[0][0] == 0 and blocks[-1][1] == n
    assert all(x[1] == y[0] for x, y in zip(blocks, blocks[1:]))  # contiguous
    size = {}
    for a, b, k in blocks:
        size[k] = size.get(k, 0) + b - a
    assert size[15] == int(n * 0.35) and size[14] == int(n * 0.10)
    assert size[16] == n - int(n * 0.35) - int(n * 0.10)  # target + 5 % random replay (same scenario), no peek / drill
    assert int(cm.is_target_env.sum()) == n - int(n * 0.35) - int(n * 0.10) - int(n * 0.05)
    assert int(cm.is_replay_env.sum()) == int(n * 0.05)
    assert not bool((cm.is_replay_env & cm.is_target_env).any())
    for a, b, k in blocks:
        if k in (14, 15):
            assert bool((ai[a:b] == 15).all())
            assert not bool(cm.is_replay_env[a:b].any())


def test_late_block_only_from_late_from() -> None:
    cm = CurriculumManager(1000, torch.device("cpu"), start_stage=12, max_stage=17, late_mix={15: 0.35}, late_from=16)
    cm.build_roster()
    assert all(k != 15 for _, _, k in _blocks(cm))


def test_stage_bar_override_promotes() -> None:
    cm = CurriculumManager(64, torch.device("cpu"), start_stage=15, max_stage=17, eval_window=8, stage_bars={15: 0.0})
    promoted, _ = cm.record_target_wins(torch.zeros(8))
    assert promoted and cm.stage_idx == 16


def test_negative_late_share_is_rejected() -> None:
    import pytest

    with pytest.raises(ValueError):
        CurriculumManager(1000, torch.device("cpu"), start_stage=16, late_mix={15: 0.5, 14: -0.3})


def test_late_xor_slice_in_the_late_block() -> None:
    from ucnrl.train.curriculum import LATE_XOR_STAGE

    cm = CurriculumManager(4096, torch.device("cpu"), start_stage=16, late_mix={15: 0.30, LATE_XOR_STAGE: 0.10, 14: 0.10})
    cm.build_roster()
    over = [o for a, b, o in cm.cohort_overrides()]
    assert sum(1 for o in over if o["xor_min_frame"] == 2400) == 1
    assert all(o["xor_min_frame"] in (0, 2400) for o in over)
    assert CURRICULUM_STAGES[LATE_XOR_STAGE].name == "S7d_50x15_LATEXOR"


def test_input_mix_splits_every_block_and_keeps_rows() -> None:
    from ucnrl.train.ppo import _with_input_mix

    cm = CurriculumManager(4096, torch.device("cpu"), start_stage=16, late_mix={15: 0.35, 14: 0.10}, late_replay=0.05)
    cm.build_roster()
    base = cm.cohort_overrides()
    mixed = _with_input_mix(base, "2:1-2:0.3,3:1-2:0.3,4:1-2:0.3,5:3-3:0.1")
    assert mixed[0][0] == 0 and mixed[-1][1] == 4096
    assert all(x[1] == y[0] for x, y in zip(mixed, mixed[1:]))
    for a, b, over in base:  # every curriculum block still covers the same rows, now at 4 timings
        sub = [m for m in mixed if a <= m[0] < b]
        assert sub[0][0] == a and sub[-1][1] == b and len(sub) == 4
        assert all(m[2]["plush_min_hour"] == over["plush_min_hour"] for m in sub)
    rows = {}
    for a, b, over in mixed:
        key = (over["mouse_travel_frames"], over["action_delay_frames"], over["action_delay_max"])
        rows[key] = rows.get(key, 0) + b - a
    assert set(rows) == {(2, 1, 2), (3, 1, 2), (4, 1, 2), (5, 3, 3)}
    assert abs(rows[(5, 3, 3)] / 4096 - 0.1) < 0.01
    assert _with_input_mix(base, "") == base
