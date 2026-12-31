"""The recorded (CUDA graph) steps must do exactly what the plain steps do."""

from __future__ import annotations

import pytest
import torch

from ucnrl.agents.policy import _HEAD_SLICES, AsymmetricRecurrentActorCritic
from ucnrl.agents.teacher import PolicyTeacher
from ucnrl.sim.cohort_env import CohortEnv
from ucnrl.sim.constants import NUM_MAIN_CHARS, TOTAL_ACTION_LOGITS
from ucnrl.sim.env import SimConfig
from ucnrl.train.ppo import _first_state, _reset_rows, _rollout_steps, gae
from ucnrl.train.step_graph import StepGraph, step_owners

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="records on the GPU")


def _play(recorded: bool, steps: int = 6, times: int = 40, reflex: bool = False, teacher_file=None):
    torch.manual_seed(3)
    dev, n = torch.device("cuda"), 24
    ai = torch.full((n, NUM_MAIN_CHARS), 20, dtype=torch.int32, device=dev)
    cfg = SimConfig(num_envs=n, frame_skip=1, device="cuda", seed=5, mouse_travel_frames=3, action_delay_frames=0, action_delay_max=2,
                    public_memory=True, mem_version=5, early_clicks=True, mask_blind=True, cam_static=True, mask_pointer=True, pt_reflex=reflex)
    env = CohortEnv(cfg, [(0, 10, {}), (10, n, {"init_coins": 45})], ai)
    policy = AsymmetricRecurrentActorCritic(obs_dim=env.obs_dim, priv_dim=env.priv_dim, mem_dim=env.mem_dim, mem_version=5).to(dev).eval()
    total = steps * times
    shapes = {"obs": (env.obs_dim,), "priv": (env.priv_dim,), "mask": (env.mask_dim,), "prev": (10,), "act": (10,)}
    kinds = {"mask": torch.bool, "done": torch.bool, "term": torch.bool, "won": torch.bool, "prev": torch.uint8, "act": torch.uint8,
             "death": torch.int32}
    buf = {k: torch.zeros((total, n, *shapes.get(k, ())), dtype=kinds.get(k, torch.float32), device=dev)
           for k in ("obs", "priv", "mask", "prev", "done", "act", "logp", "val", "rew", "term", "won", "death", "surv", "pwr")}
    st = _first_state(env, policy, dev)
    st["t"] = torch.zeros(1, dtype=torch.long, device=dev)
    teacher = None
    if teacher_file is not None:
        torch.save({"policy": policy.state_dict()}, teacher_file)
        teacher = PolicyTeacher(str(teacher_file), n, dev, perfect=True)
        buf["teach"], st["true"] = torch.zeros((total, n, 10), dtype=torch.int8, device=dev), torch.zeros((n, 148), device=dev)
    body = _rollout_steps(policy, env, buf, steps, 0.05, torch.bfloat16, 1.5, teacher)
    torch.manual_seed(11)
    owners, gens = step_owners(env)
    graph = StepGraph(body, st, owners + (teacher.owners if teacher else []), gens) if recorded else None
    torch.manual_seed(11)
    for k in range(times):
        st = graph.run() if recorded else body(st)
        if k == times // 2:  # a reset from outside, as the replay rotation does
            st = _reset_rows(env, st, torch.arange(n, device=dev) % 3 == 0)
            if teacher is not None:
                teacher.reset(torch.arange(n, device=dev) % 3 == 0)
            if recorded:
                graph.load(**st)
                st = graph.state
    if teacher is not None and not reflex:  # without eyes and ears between them the teacher knows what the learner knows
        sees = torch.cat([st["true"], teacher.mem.features()], 1)
        assert int(teacher.valid.sum()) > n // 3 and torch.allclose(sees[teacher.valid], st["obs"][teacher.valid], atol=1e-6)
    return buf, {k: v.clone() for k, v in st.items()}


@needs_gpu
@pytest.mark.parametrize("reflex", [False, True])
def test_recorded_rollout_matches_the_plain_one(reflex) -> None:
    a, sa = _play(False, reflex=reflex)
    b, sb = _play(True, reflex=reflex)
    assert a["term"].any() and int(a["act"].float().std() > 0) == 1
    for k in a:
        same = torch.equal(a[k], b[k]) if not a[k].is_floating_point() else torch.allclose(a[k], b[k], atol=2e-5)
        assert same, k
    for k in ("obs", "mask", "prev", "done", "t"):
        assert torch.equal(sa[k], sb[k]), k


@needs_gpu
def test_a_policy_teacher_follows_the_learners_nights(tmp_path) -> None:
    a, sa = _play(False, times=200, teacher_file=tmp_path / "t.pt")
    b, sb = _play(True, times=200, teacher_file=tmp_path / "t.pt")
    said = a["teach"][..., 0] >= 0
    assert 0.1 < float(said.float().mean()) < 1.0 and torch.equal(a["teach"], b["teach"]) and torch.equal(a["act"], b["act"])
    ok = a["mask"].gather(2, a["teach"].long().clamp(min=0) + torch.tensor([s for s, _ in _HEAD_SLICES], device=a["teach"].device))
    assert ok[said].all()  # only what the learner may do


def test_grouped_heads_match_one_head_at_a_time() -> None:
    torch.manual_seed(0)
    logits, mask = torch.randn(50, TOTAL_ACTION_LOGITS), torch.rand(50, TOTAL_ACTION_LOGITS) > 0.3
    for s, _ in _HEAD_SLICES:
        mask[:, s] = True
    acts, logp = AsymmetricRecurrentActorCritic._sample_masked_factored(logits, mask, False)
    lp2, ent = AsymmetricRecurrentActorCritic._eval_masked_factored(logits, mask, acts)
    want, want_ent = torch.zeros(50), []
    for h, (s, e) in enumerate(_HEAD_SLICES):
        d = torch.distributions.Categorical(logits=logits[:, s:e].masked_fill(~mask[:, s:e], -1e9))
        assert mask[torch.arange(50), s + acts[:, h]].all()
        want += d.log_prob(acts[:, h])
        want_ent.append(d.entropy())
    assert torch.allclose(logp, want, atol=1e-4) and torch.allclose(lp2, want, atol=1e-4)
    assert torch.allclose(ent, torch.stack(want_ent, 1), atol=1e-4)
    # one head leaning hard one way is sampled that way
    logits[:, _HEAD_SLICES[9][0] + 5], mask[:] = 50.0, True
    assert (AsymmetricRecurrentActorCritic._sample_masked_factored(logits, mask, False)[0][:, 9] == 5).all()


def test_gae_matches_the_textbook_loop() -> None:
    torch.manual_seed(1)
    rew, val, nxt = torch.randn(40, 7), torch.randn(40, 7), torch.randn(7)
    term = torch.rand(40, 7) < 0.1
    got, last = gae(rew, val, term, nxt, 0.99, 0.9), torch.zeros(7)
    for t in reversed(range(40)):
        go = (~term[t]).float()
        v1 = nxt if t == 39 else val[t + 1]
        last = rew[t] + 0.99 * v1 * go - val[t] + 0.99 * 0.9 * go * last
        assert torch.allclose(got[t], last, atol=1e-5)
    # a step after which one of ten nights would have ended counts what follows as 0.9
    stay = torch.where(torch.rand(40, 7) < 0.2, 0.9, 1.0)
    got, last = gae(rew, val, term, nxt, 0.99, 0.9, stay), torch.zeros(7)
    for t in reversed(range(40)):
        go = (~term[t]).float() * stay[t]
        last = rew[t] + 0.99 * (nxt if t == 39 else val[t + 1]) * go - val[t] + 0.99 * 0.9 * go * last
        assert torch.allclose(got[t], last, atol=1e-5)


@needs_gpu
def test_short_windows_are_cut_from_the_rollout_in_order() -> None:
    from ucnrl.train.update import PPOUpdate

    t, n, w = 12, 5, 3
    x = torch.arange(t * n * 2, device="cuda").view(t, n, 2)
    upd = PPOUpdate(None, None, {"obs": x, "h0_a": torch.zeros(w * n, 4)}, None, None)
    got = upd._cut("obs", torch.tensor([0, 7, 14], device="cuda"))
    assert torch.equal(got, torch.stack([x[0:4, 0], x[4:8, 2], x[8:12, 4]], 1))


def _train_steps(record: bool, resets_per_batch=(0, 3, 40, 2), bc: float = 0.0, windows: int = 1, critic_from: int = 0, actor_from: int = 0):
    from types import SimpleNamespace

    from ucnrl.train.update import PPOUpdate, make_optimizer

    torch.manual_seed(4)
    dev, t, n = torch.device("cuda"), 48, 24
    policy = AsymmetricRecurrentActorCritic(obs_dim=148, priv_dim=308, hidden_dim=32).to(dev)
    buf = {"obs": torch.rand(t, n, 148, device=dev), "priv": torch.rand(t, n, 308, device=dev),
           "mask": torch.ones(t, n, TOTAL_ACTION_LOGITS, dtype=torch.bool, device=dev), "done": torch.zeros(t, n, dtype=torch.bool, device=dev),
           "h0_a": torch.randn(windows * n, 32, device=dev), "h0_c": torch.randn(windows * n, 32, device=dev)}
    for k in ("prev", "act"):
        buf[k] = torch.stack([torch.randint(0, e - s, (t, n), device=dev) for s, e in _HEAD_SLICES], -1).to(torch.uint8)
    for k in ("adv", "ret", "logp", "val"):
        buf[k] = torch.randn(t, n, device=dev) * 0.1 - (18.0 if k == "logp" else 0.0)
    cfg = SimpleNamespace(clip_coef=0.2, vf_coef=0.5, mon_ent_mult=3.0, mon_down_ent_mult=1.0, max_grad_norm=0.5, bc_norm="label")
    buf["teach"] = torch.randint(-1, 2, (t, n, 2), device=dev).to(torch.int8)
    upd = PPOUpdate(policy, make_optimizer(policy, 1e-3), buf, cfg, torch.bfloat16, record=record)
    out = []
    for i, k in enumerate(resets_per_batch * 2):
        buf["done"].zero_()
        buf["done"].view(-1)[torch.randperm(t * n, device=dev)[:2 * k]] = True
        upd.set(1e-3 / (i + 1), 0.01, 1.0 if i < 5 else 2.0, bc if i != 3 else 0.0, critic=i >= critic_from, actor=i >= actor_from)
        out.append(upd(torch.randperm(windows * n, device=dev)[:12]))
    return torch.tensor(out), torch.cat([p.detach().flatten() for p in policy.parameters()])


@needs_gpu
@pytest.mark.parametrize("bc, windows", [(0.0, 1), (0.1, 1), (0.0, 4)])
def test_recorded_updates_train_like_the_plain_ones(bc, windows) -> None:
    (a, pa), (b, pb) = _train_steps(False, bc=bc, windows=windows), _train_steps(True, bc=bc, windows=windows)
    assert bool(a[0, 4] > 0) == (bc > 0)
    assert torch.allclose(a, b, atol=2e-3, rtol=2e-3)
    assert torch.allclose(pa, pb, atol=2e-4)


@needs_gpu
def test_an_optimizer_from_before_the_two_rates_goes_on() -> None:
    from ucnrl.train.update import load_optimizer, make_optimizer

    torch.manual_seed(0)
    policy = AsymmetricRecurrentActorCritic(obs_dim=148, priv_dim=308, hidden_dim=32).to("cuda")
    old = torch.optim.Adam(policy.parameters(), lr=1e-3)
    for p in policy.parameters():
        p.grad = torch.randn_like(p)
    old.step()
    new = make_optimizer(policy, 1e-4)
    load_optimizer(new, old.state_dict())
    assert len(new.param_groups) == 2 and all(torch.equal(new.state[p]["exp_avg"], old.state[p]["exp_avg"]) for p in policy.parameters())


@needs_gpu
@pytest.mark.parametrize("critic_from, actor_from", [(3, 0), (0, 3)])
def test_a_net_that_joins_later_trains_like_in_plain_steps(critic_from: int, actor_from: int) -> None:
    """Its optimizer state must not be made inside a recorded step: each replay set it back to zero, which left the critic without momentum whenever the reward took over from
    the imitation in the middle of a run (until 2026-12-28)."""
    (a, pa), (b, pb) = (_train_steps(r, bc=0.1, windows=4, critic_from=critic_from, actor_from=actor_from) for r in (False, True))
    assert torch.allclose(a, b, atol=2e-3, rtol=2e-3)
    assert torch.allclose(pa, pb, atol=2e-4)
