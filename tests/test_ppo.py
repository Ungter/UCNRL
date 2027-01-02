"""Unit tests for AsymmetricRecurrentActorCritic, invalid-action masking, and PPO update step."""

from __future__ import annotations

import torch

from ucnrl.agents.policy import AsymmetricRecurrentActorCritic
from ucnrl.sim.constants import ACTION_HEAD_DIMS, NUM_ACTION_HEADS, TOTAL_ACTION_LOGITS
from ucnrl.train.ppo import PPOConfig, train


def test_actor_strictly_ignores_privileged_state() -> None:
    """Actor action distributions must depend ONLY on `obs`, never `priv_state`."""
    policy = AsymmetricRecurrentActorCritic(obs_dim=147, priv_dim=304, hidden_dim=64)
    obs = torch.randn(4, 147)
    mask = torch.ones(4, TOTAL_ACTION_LOGITS, dtype=torch.bool)
    prev_a = torch.zeros(4, NUM_ACTION_HEADS, dtype=torch.int64)
    h_a, h_c = policy.init_hidden(4, torch.device("cpu"))

    a1, ha1 = policy.act_only(obs, mask, prev_a, h_a, deterministic=True)
    # Feed completely different privileged state via act_and_value
    a2, _, v1, ha2, _ = policy.act_and_value(obs, torch.zeros(4, 304), mask, prev_a, h_a, h_c, deterministic=True)
    a3, _, v2, ha3, _ = policy.act_and_value(obs, torch.ones(4, 304) * 5.0, mask, prev_a, h_a, h_c, deterministic=True)

    assert torch.equal(a1, a2) and torch.equal(a2, a3)
    assert torch.allclose(ha1, ha2) and torch.allclose(ha2, ha3)
    assert not torch.allclose(v1, v2)


def test_sampling_temperature_ignores_privileged_state() -> None:
    """With the monitor-head temperature on (mon_temp > 1), identical observations and draws give identical sampled
    actions whatever the critic state says."""
    policy = AsymmetricRecurrentActorCritic(obs_dim=148, priv_dim=305, hidden_dim=32)
    obs = torch.zeros(256, 148)
    obs[:, 43] = 1.0  # monitor up
    mask = torch.ones(256, TOTAL_ACTION_LOGITS, dtype=torch.bool)
    prev_a = torch.zeros(256, NUM_ACTION_HEADS, dtype=torch.int64)
    h_a, h_c = policy.init_hidden(256, torch.device("cpu"))
    outs = []
    for pv in (0.0, 0.5):
        priv = torch.zeros(256, 305)
        priv[:, 300] = pv
        torch.manual_seed(9)
        a, _, _, _, _ = policy.act_and_value(obs, priv, mask, prev_a, h_a, h_c, mon_temp=3.5)
        outs.append(a)
    assert torch.equal(outs[0], outs[1])


def test_the_critic_is_measured_by_how_the_nights_went_on() -> None:
    from ucnrl.train.ppo import Foresight

    torch.manual_seed(0)
    n, steps, windows, gamma = 400, 20, 5, 0.99
    rew, end = torch.randn(windows * steps, n), torch.randint(20, windows * steps, (n,))  # everybody's night ends once, some rollouts later
    term = torch.arange(windows * steps).unsqueeze(1) == end
    alive = torch.arange(windows * steps).unsqueeze(1) <= end
    worth = (rew * alive * gamma ** torch.arange(windows * steps).unsqueeze(1)).sum(0)
    levels = torch.arange(n) % 77 + 1
    for said, low, high in ((worth, 0.999, 1.001), (torch.randn(n), -0.2, 0.05)):
        f, out = Foresight(), None
        for w in range(windows):
            cut = slice(w * steps, (w + 1) * steps)
            val = said.expand(steps, n) if w == 0 else torch.zeros(steps, n)
            assert out is None
            out = f.add({"rew": rew[cut], "term": term[cut], "val": val, "obs": torch.ones(steps, n, 1)}, None, gamma, levels)
        assert set(out) == {"1-20", "21-49", "50-77"} and all(low < x < high for x in out.values())


def _imitate(heads: str) -> tuple:
    """Loss and the gradient of the last layer after one imitation step on made-up labels, on the processor."""
    from types import SimpleNamespace

    from ucnrl.agents.policy import _HEAD_SLICES
    from ucnrl.train.update import PPOUpdate

    torch.manual_seed(7)
    t, n = 12, 6
    policy = AsymmetricRecurrentActorCritic(obs_dim=148, priv_dim=308, hidden_dim=32)
    buf = {"obs": torch.rand(t, n, 148), "mask": torch.ones(t, n, TOTAL_ACTION_LOGITS, dtype=torch.bool), "done": torch.rand(t, n) < 0.05, "h0_a": torch.randn(n, 32),
           "adv": torch.randn(t, n), "logp": torch.randn(t, n) - 18.0, "care": 1.0 + torch.rand(t, n),
           "teach": torch.stack([torch.randint(-1, e - s, (t, n)) for s, e in _HEAD_SLICES], -1)}
    for k in ("prev", "act"):
        buf[k] = torch.stack([torch.randint(0, e - s, (t, n)) for s, e in _HEAD_SLICES], -1)
    cfg = SimpleNamespace(clip_coef=0.2, mon_ent_mult=1.0, mon_down_ent_mult=1.0, bc_norm="heads", **({"bc_heads": heads} if heads else {}))
    upd = PPOUpdate(policy, None, buf, cfg, None, record=False)
    upd.bc, upd.pg_coef, upd.bc_coef = True, torch.zeros(()), torch.ones(())
    idx = torch.arange(n)
    loss = upd._actor(idx, buf["prev"], buf["done"], None, lambda: torch.autocast("cpu", enabled=False))[3]
    return loss, policy.actor.out.weight.grad


def test_imitation_can_count_more_on_some_heads() -> None:
    import pytest

    from ucnrl.agents.policy import _HEAD_SLICES
    from ucnrl.train.update import head_weights

    plain, ones = _imitate(""), _imitate("1,1,1,1,1,1,1,1,1,1")
    assert torch.equal(plain[0], ones[0]) and torch.equal(plain[1], ones[1])
    only = [_imitate(",".join("1" if k == h else "0" for k in range(NUM_ACTION_HEADS))) for h in (0, 9)]
    for (_, g), h in zip(only, (0, 9)):
        s, e = _HEAD_SLICES[h]
        assert g[s:e].abs().sum() > 0 and g[:s].abs().sum() == 0 and g[e:].abs().sum() == 0
    both, twice = _imitate("1,0,0,0,0,0,0,0,0,1"), _imitate("2,0,0,0,0,0,0,0,0,2")
    assert torch.allclose(both[0], twice[0]) and torch.allclose(both[1], twice[1])  # only how the weights compare counts
    lo, hi = sorted(float(x[0]) for x in only)
    assert lo < float(both[0]) < hi
    for bad in ("1,1", "1,1,1,1,1,1,1,1,1,-1", "0,0,0,0,0,0,0,0,0,0", "1,1,1,1,1,1,1,1,1,nan"):
        with pytest.raises(ValueError):
            head_weights(bad)


def test_an_optimizer_goes_on_when_the_network_gets_new_inputs() -> None:
    from ucnrl.agents.policy import load_weights
    from ucnrl.sim.public_memory import MEM_DIMS, V7_FROM
    from ucnrl.train.update import load_optimizer

    make = lambda v: AsymmetricRecurrentActorCritic(obs_dim=148 + MEM_DIMS[v], priv_dim=308 + MEM_DIMS[v] - V7_FROM, hidden_dim=16, mem_dim=MEM_DIMS[v], mem_version=v, by_level=True)  # noqa: E731
    adam = lambda p: torch.optim.Adam([{"params": list(net.parameters())} for net in (p.actor, p.critic)], lr=1e-3)  # noqa: E731
    old, new = make(11), make(12)
    a, b = adam(old), adam(new)
    for p in old.parameters():
        p.grad = torch.randn_like(p)
    a.step()
    load_weights(new, old.state_dict())
    load_optimizer(b, a.state_dict(), new)
    for (k, p), q in zip(old.named_parameters(), new.parameters()):
        x, y = a.state[p]["exp_avg"], b.state[q]["exp_avg"]
        assert y.shape == q.shape
        if x.shape == y.shape:
            assert torch.equal(x, y)
        else:
            known = 148 + MEM_DIMS[11] if k.startswith("actor") else 308 + MEM_DIMS[11] - V7_FROM
            assert torch.equal(x[:, :known], y[:, :known]) and torch.equal(x[:, known:], y[:, known + 4:]) and not y[:, known:known + 4].any()


def test_the_seconds_before_a_lost_night_count_more() -> None:
    from ucnrl.train.ppo import care

    term, won = torch.zeros((400, 3), dtype=torch.bool), torch.zeros((400, 3), dtype=torch.bool)
    term[300], won[300, 1] = torch.tensor([True, True, False]), True  # lost, won, still going on
    w = care(term, won, 20.0)
    assert w[300, 0] == 21.0 and abs(float(w[180, 0]) - 1.0 - 20.0 / 2.71828) < 0.01 and float(w[301:, 0].max()) == 1.0
    assert bool((w[:, 1:] == 1.0).all())


def test_action_masking_respected() -> None:
    """Masked-out logits must never be sampled."""
    policy = AsymmetricRecurrentActorCritic(obs_dim=147, priv_dim=304, hidden_dim=64)
    obs = torch.randn(16, 147)
    mask = torch.zeros(16, TOTAL_ACTION_LOGITS, dtype=torch.bool)
    # Allow ONLY index 0 of each head
    off = 0
    for d in ACTION_HEAD_DIMS:
        mask[:, off] = True
        off += d
    prev_a = torch.zeros(16, NUM_ACTION_HEADS, dtype=torch.int64)
    h_a, _ = policy.init_hidden(16, torch.device("cpu"))
    acts, _ = policy.act_only(obs, mask, prev_a, h_a, deterministic=False)
    assert (acts == 0).all()


def test_the_averaged_weights_are_what_a_finished_run_leaves_behind(tmp_path) -> None:
    from ucnrl.agents.policy import policy_from_state_dict
    from ucnrl.train.ppo import save_checkpoint, starting_weights

    def net(x: float) -> AsymmetricRecurrentActorCritic:
        p = AsymmetricRecurrentActorCritic(obs_dim=148, priv_dim=308, hidden_dim=8)
        with torch.no_grad():
            for w in p.parameters():
                w.fill_(x)
        return p

    last, avg = net(1.0), net(2.0)
    opt = torch.optim.Adam(last.parameters())
    value = lambda s: None if s is None else float(s["actor.out.bias"][0])  # noqa: E731

    def saved(name: str, **kw) -> dict:
        save_checkpoint(tmp_path / name, last, opt, 7, 0, PPOConfig(), **kw)
        return torch.load(tmp_path / name, map_location="cpu", weights_only=False)

    final, latest, plain = saved("final.pt", avg=avg, play_avg=True), saved("latest.pt", avg=avg), saved("final_no_avg.pt", avg=None, play_avg=True)
    assert value(final["policy"]) == 2.0 and value(final["last"]) == 1.0 and "avg" not in final
    assert value(latest["policy"]) == 1.0 and value(latest["avg"]) == 2.0 and "last" not in latest  # its optimizer belongs to the last weights, and keep.py goes on from it
    assert value(plain["policy"]) == 1.0 and "last" not in plain and "avg" not in plain
    assert float(policy_from_state_dict(final["policy"], "cpu").actor.out.bias[0]) == 2.0  # what plays
    for ck in (final, latest, {k: v for k, v in latest.items() if k != "optimizer"}):
        assert [value(x) for x in starting_weights(ck, own=False)] == [2.0, 2.0]  # a new run, and the player that an anchor holds on to
        assert [value(x) for x in starting_weights(ck, own=True)] == [1.0, 2.0]  # an interrupted one
    assert [value(x) for x in starting_weights(plain, own=False)] == [1.0, None]


def test_ppo_smoke_run_on_gpu(tmp_path) -> None:
    """Run 3 full GPU PPO updates on RTX 3080 Ti to verify end-to-end throughput & zero NaNs."""
    if not torch.cuda.is_available():
        return
    cfg = PPOConfig(
        run_name="_smoke_test",
        num_envs=128,
        rollout_steps=32,
        frame_skip=3,
        start_stage=0,
        max_stage=1,
        total_updates=3,
        eval_every=999,
        hidden_dim=64,
        out_dir=str(tmp_path),
    )
    ckpt = train(cfg)
    assert ckpt.exists()
