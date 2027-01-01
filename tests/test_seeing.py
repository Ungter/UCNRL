"""The training model of the eyes: late, with gaps, sometimes wrong, and no click on what wasn't noticed."""

from __future__ import annotations

import torch

from ucnrl.sim.constants import NUM_ACTION_HEADS, OFF_CLICK_BONNET, OFF_CLICK_HELPY, OFF_MUTE_PHONE, OFF_PAY_ROCKSTAR_FREDDY, OFF_TYPE_LOL, TOTAL_ACTION_LOGITS
from ucnrl.sim.seeing import SeeingModel


def test_the_figurine_is_not_made_out_in_the_dark() -> None:
    m, o = SeeingModel(1, "cpu", {59: [0, 1, 0.0, 0.0, 1, 0.0, 1, 1.0, 0]}), torch.zeros(1, 148)
    o[0, 59] = o[0, 106] = 1.0
    assert not any(float(m.step(o)[0, 59]) for _ in range(50))
    o[0, 106] = 0.0
    assert [float(m.step(o)[0, 59]) for _ in range(12)][-1] == 1.0
    o[0, 106] = 1.0
    assert all(float(m.step(o)[0, 59]) for _ in range(50))  # seen before: it stays


def test_rockstar_freddy_is_not_told_of_under_the_raised_screen() -> None:
    m, o = SeeingModel(1, "cpu", {90: [2, 3, 0.0, 0.0, 1, 0.0, 1, 1.0, 5], 88: [0, 1, 0.0, 0.0, 1, 0.0, 1, 1.0, 0]}), torch.zeros(1, 148)
    legal = torch.ones(1, TOTAL_ACTION_LOGITS, dtype=torch.bool)
    legal[0, 20 + OFF_TYPE_LOL] = False
    o[0, 90] = o[0, 88] = 1.0
    up = [m.step(o) for _ in range(40)]
    assert not any(float(x[0, 90]) for x in up) and float(up[-1][0, 88]) == 1.0  # who can be seen on any screen is
    o[0, 41] = 1.0  # he has been there for long, but he is seen from now on
    assert [float(m.step(o)[0, 90]) for _ in range(6)] == [0.0, 0.0, 1.0, 1.0, 1.0, 1.0]
    assert m.clicks(o, legal)[0, 20 + OFF_PAY_ROCKSTAR_FREDDY]
    o[0, 41] = 0.0
    assert not float(m.step(o)[0, 90])  # gone at once behind the screen


def test_a_step_without_a_say_clicks_nothing_and_keeps_the_switches() -> None:
    torch.manual_seed(2)
    n = 3000
    m, o = SeeingModel(n, "cpu", {89: [0, 1, 0.0, 0.0, 1, 0.0, 1, 1.0, 0]}), torch.zeros(n, 148)
    m.step(o, torch.ones(n, dtype=torch.bool))  # the screen is up in the first seconds
    a = torch.ones((n, NUM_ACTION_HEADS), dtype=torch.int64)
    m.skip[:] = False
    assert torch.equal(m.hand(a), a)
    m.step(o)
    out = m.hand(a * 0 + 5)
    assert 0.2 < float(m.skip.float().mean()) < 0.26
    assert bool((out[m.skip][:, :8] == 1).all()) and not out[m.skip][:, 8:].any() and bool((out[~m.skip] == 5).all())
    o[:, 41] = 1.0
    m.step(o)
    assert float(m.skip.float().mean()) < 0.04


def test_the_coins_are_read_some_frames_late() -> None:
    m, o = SeeingModel(1, "cpu", {89: [0, 1, 0.0, 0.0, 1, 0.0, 1, 1.0, 0]}), torch.zeros(1, 148)
    o[0, 0], o[0, 41] = 0.5, 1.0
    m.step(o, torch.ones(1, dtype=torch.bool))
    o[0, 14] = 5 / 50
    seen = [round(float(m.step(o)[0, 14]) * 50) for _ in range(12)]
    assert seen[0] == 0 and seen[4] == 5 and seen == sorted(seen)


def test_the_coins_are_not_read_while_the_night_fades_in_or_phantom_bb_covers_them() -> None:
    m, o = SeeingModel(1, "cpu", {83: [0, 1, 0.0, 0.0, 1, 0.0, 1, 1.0, 0]}), torch.zeros(1, 148)
    m.step(o, torch.ones(1, dtype=torch.bool))
    o[0, 14] = 1 / 50
    assert not any(float(m.step(o)[0, 14]) for _ in range(40))  # the first two seconds are black
    o[0, 0] = 0.01
    assert [float(m.step(o)[0, 14]) for _ in range(12)][-1] > 0
    o[0, 83], o[0, 14] = 1.0, 2 / 50
    seen = [round(float(m.step(o)[0, 14]) * 50) for _ in range(60)]
    assert seen[45] == 1 and seen[-1] == 2


def test_bonnet_can_only_be_clicked_when_he_was_heard() -> None:
    m, o = SeeingModel(1, "cpu", {89: [0, 1, 0.0, 0.0, 1, 0.0, 1, 1.0, 0]}), torch.zeros(1, 148)
    legal = torch.ones(1, TOTAL_ACTION_LOGITS, dtype=torch.bool)
    legal[0, 20 + OFF_TYPE_LOL] = False
    assert not m.clicks(o, legal)[0, 20 + OFF_CLICK_BONNET]
    o[0, 108] = 1.0
    assert m.clicks(o, legal)[0, 20 + OFF_CLICK_BONNET] and legal[0, 20 + OFF_CLICK_BONNET]
    legal[0, 20 + OFF_TYPE_LOL], o[0, 108] = True, 0.0  # the screen is covered: every click is legal and says nothing
    assert m.clicks(o, legal)[0, 20 + OFF_CLICK_BONNET]


def test_who_is_missed_at_first_is_noticed_later() -> None:
    torch.manual_seed(1)
    m, o = SeeingModel(2000, "cpu", {89: [0, 1, 1.0, 0.0, 1, 0.0, 1, 1.0, 0]}), torch.zeros(2000, 148)
    o[:, 89], o[:, 0] = 1.0, 0.5
    share = [float((m.step(o)[:, 89] > 0).float().mean()) for _ in range(60)]
    assert share[4] < 0.35 and 0.55 < share[14] < 0.72 and share[59] > 0.96


def test_sights_come_late_with_gaps_and_unnoticed_things_cannot_be_clicked() -> None:
    torch.manual_seed(0)
    n = 4000
    m = SeeingModel(n, "cpu", {89: [3, 9, 0.2, 0.02, 5, 0.0, 1, 1.0, 2], 87: [0, 1, 0.0, 0.0, 1, 0.01, 4, 1.0, 0]})
    m.RETRY = 1e9  # what is missed stays missed here
    o, legal = torch.rand(n, 148) * 0.0, torch.zeros(n, TOTAL_ACTION_LOGITS, dtype=torch.bool)
    seen, clicks = [], []
    for t in range(120):
        x = o.clone()
        x[:, 60] = 0.6
        x[:, 89] = float(20 <= t < 100)
        k = legal.clone()
        k[:, 20 + OFF_CLICK_HELPY] = 20 <= t < 100
        y = m.step(x)
        assert torch.equal(y[:, 60], x[:, 60]) and torch.equal(m.now(x), y)
        seen.append(y[:, [89, 87]])
        clicks.append(m.clicks(x, k)[:, 20 + OFF_CLICK_HELPY])
    s, c = torch.stack(seen), torch.stack(clicks)
    assert torch.equal(c[:100], s[:100, :, 0] > 0) and not c[100:].any()
    got = (s[:, :, 0] > 0).any(0)
    first = (s[:, :, 0] > 0).float().argmax(0)[got]
    assert abs(float(got.float().mean()) - 0.8) < 0.02 and int(first.min()) == 23 and int(first.median()) in (25, 26)
    share = (s[60:100, got, 0] > 0).float().mean()
    assert 0.8 < float(share) < 0.95  # gaps of about five frames in fifty
    assert s[101, got, 0].float().mean() > 0.8 and not s[102:, :, 0].any()  # and for two frames he is still told when he has gone
    assert 0.02 < float((s[:, :, 1] > 0).float().mean()) < 0.08  # false alarms
    k = legal.clone()
    k[:, 20 + OFF_CLICK_HELPY] = k[:, 20 + OFF_TYPE_LOL] = True
    assert m.clicks(o, k)[:, 20 + OFF_CLICK_HELPY].all()  # a picture covers the screen: every click stays legal


def test_without_air_the_eyes_see_nothing_and_the_ears_go_on() -> None:
    n = 64
    eyes = SeeingModel(n, "cpu")
    obs = torch.zeros(n, 148)
    obs[:, 0], obs[:, 41] = 0.5, 1.0
    obs[:, [89, 101]] = 1.0  # Helpy sits there, a call rings
    for _ in range(300):
        told = eyes.step(obs)
    assert told[:, 89].mean() > 0.8 and told[:, 101].mean() > 0.5
    obs[:, 17] = 1.0
    for _ in range(60):
        told = eyes.step(obs)
    assert not told[:, 89].any() and told[:, 101].mean() > 0.5
    mask = torch.ones(n, 67, dtype=torch.bool)
    assert not eyes.clicks(obs, mask)[:, 20 + OFF_MUTE_PHONE].any()
    obs[:, 17], obs[:, 87] = 0.997, 1.0  # the last bit of air: who comes now isn't noticed
    for _ in range(300):
        told = eyes.step(obs)
    assert not told[:, 87].any()
    obs[:, 17] = 0.0
    for _ in range(300):
        told = eyes.step(obs)
    assert told[:, 87].mean() > 0.8


def test_an_ad_in_the_dark_is_noticed_as_fast_as_ever() -> None:
    n = 256
    eyes = SeeingModel(n, "cpu")
    obs = torch.zeros(n, 148)
    obs[:, 0], obs[:, 41], obs[:, 17] = 0.5, 1.0, 0.8  # 40 of air left
    eyes.step(obs)
    obs[:, 96] = 1.0
    told = torch.zeros(n)
    for _ in range(12):
        told = torch.maximum(told, eyes.step(obs)[:, 96])
    assert told.mean() > 0.8
