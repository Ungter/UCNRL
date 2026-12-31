"""The larger network for all levels: grown from a smaller one, gains of its own for every AI level, and the script's notes (agents/policy.py)."""

from __future__ import annotations

import pytest
import torch

from ucnrl.agents.policy import AsymmetricRecurrentActorCritic, load_weights, policy_from_state_dict
from ucnrl.sim.constants import ACTION_HEAD_DIMS, NUM_ACTION_HEADS, TOTAL_ACTION_LOGITS
from ucnrl.sim.public_memory import MEM_DIMS, SIM_OBS_DIM, V7_FROM

OBS, PRIV = {v: SIM_OBS_DIM + MEM_DIMS[v] for v in (10, 11)}, {v: 308 + MEM_DIMS[v] - V7_FROM for v in (10, 11)}


def _net(version: int, hidden: int, **kw) -> AsymmetricRecurrentActorCritic:
    return AsymmetricRecurrentActorCritic(obs_dim=OBS[version], priv_dim=PRIV[version], hidden_dim=hidden, mem_dim=MEM_DIMS[version], mem_version=version, **kw)


def _night(n: int = 5, steps: int = 12):
    torch.manual_seed(3)
    obs, priv = torch.rand(steps, n, OBS[11]), torch.rand(steps, n, PRIV[11])
    level = torch.tensor([1, 20, 49, 76, 77]) / 77.0
    obs[:, :, SIM_OBS_DIM + V7_FROM], priv[:, :, 308] = level, level
    prev = torch.stack([torch.randint(0, d, (steps, n)) for d in ACTION_HEAD_DIMS], -1)
    return obs, priv, prev, torch.ones(n, TOTAL_ACTION_LOGITS, dtype=torch.bool)


def _run(net, obs, priv, prev, mask):
    h = net.init_hidden(obs.shape[1], torch.device("cpu"))
    out = []
    for o, p, a in zip(obs, priv, prev):
        x = torch.cat([o[:, :net.obs_dim], torch.nn.functional.one_hot(a[:, 0], TOTAL_ACTION_LOGITS).float()], 1)
        logits, ha = net.actor.step(x, h[0])
        v, hc = net.critic.step(torch.cat([p[:, :net.priv_dim], x[:, net.obs_dim:]], 1), h[1])
        h = (ha, hc)
        out.append(torch.cat([logits, v], 1))
    return torch.stack(out)


@pytest.mark.parametrize("hidden", [64, 96])
def test_a_grown_network_answers_as_the_small_one_and_its_copies_part(hidden: int) -> None:
    torch.manual_seed(1)
    small = _net(10, 32)
    big = _net(11, hidden, by_level=True, notes=45)
    load_weights(big, small.state_dict())
    night = _night()
    assert torch.allclose(_run(small, *night), _run(big, *night), atol=2e-5)
    w = big.actor.gru.weight_hh_l0
    assert torch.equal(w[:32], w[32:64]) and not torch.allclose(w[:, :32], w[:, 32:64], atol=1e-3)  # alike in what they read, unlike in how they are read
    again = policy_from_state_dict(big.state_dict(), "cpu")
    assert again.by_level and again.notes == 45 and again.hidden_dim == hidden
    assert torch.equal(_run(big, *night), _run(again, *night))


def test_a_level_changes_only_its_own_nights() -> None:
    net = _net(11, 32, by_level=True)
    night = _night()
    before = _run(net, *night)
    with torch.no_grad():
        net.actor.level.weight[76] += 0.5
    moved = (_run(net, *night) - before).abs().amax((0, 2))
    assert moved[3] > 1e-4 and float(moved[[0, 1, 2, 4]].max()) == 0.0


def test_window_and_single_steps_agree_and_the_notes_are_learned() -> None:
    net = _net(11, 32, by_level=True, notes=3)
    with torch.no_grad():
        net.actor.level.weight.normal_(0.0, 0.1)
        net.critic.level.weight.normal_(0.0, 0.1)
        net.actor.more[-1].weight.normal_(0.0, 0.1)
    obs, _, prev, mask = _night()
    T, B = obs.shape[:2]
    done = torch.zeros(T, B, dtype=torch.bool)
    done[4, 2] = True
    h = net.init_hidden(B, torch.device("cpu"))[0]
    x = torch.cat([obs, torch.zeros(T, B, TOTAL_ACTION_LOGITS)], -1)
    one, s = [], h
    for k in range(T):
        y, s = net.actor.step(x[k], s, done[k])
        one.append(y)
    assert torch.allclose(net.actor.forward_seq(x, h, done)[0], torch.stack(one), atol=1e-5)
    act = torch.zeros(T, B, NUM_ACTION_HEADS, dtype=torch.long)
    want = torch.rand(T, B, 3).round()
    out = net.evaluate_sequences(obs, None, mask.expand(T, B, -1), prev, act, done, h, None, teach_seq=act, bc_norm="heads", notes_seq=want)
    assert len(out) == 5 and 0.3 < float(out[4]) < 1.5
    out[4].backward()
    assert float(net.actor.gru.weight_hh_l0.grad.abs().sum()) > 0.0 and net.actor.out.weight.grad is None
