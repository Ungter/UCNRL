"""forward_seq's fused reset path must match an exact step-by-step GRU unroll."""

from __future__ import annotations

import torch

from ucnrl.agents.policy import RecurrentHeadNet


def _reference(net: RecurrentHeadNet, x: torch.Tensor, h0: torch.Tensor, done: torch.Tensor):
    T, B, _ = x.shape
    h = h0
    outs = []
    for t in range(T):
        h = h * (~done[t]).float().unsqueeze(-1)
        e = net.enc(x[t])
        g, h_new = net.gru(e.unsqueeze(0), h.unsqueeze(0))
        h = h_new.squeeze(0)
        outs.append(net.out(net.post(torch.cat([e, g.squeeze(0)], dim=-1))))
    return torch.stack(outs), h


def test_fused_single_reset_path_matches_unroll() -> None:
    torch.manual_seed(0)
    net = RecurrentHeadNet(12, 16, 5, out_gain=1.0)
    T, B = 30, 9
    x = torch.randn(T, B, 12)
    h0 = torch.randn(B, 16)
    for case in ("none", "one", "multi"):
        done = torch.zeros(T, B, dtype=torch.bool)
        done[0, 2] = True
        if case in ("one", "multi"):
            done[7, 1] = True
            done[19, 4] = True
            done[29, 6] = True
        if case == "multi":
            done[11, 4] = True
        out, h_last = net.forward_seq(x, h0, done)
        ref_out, ref_h = _reference(net, x, h0, done)
        assert torch.allclose(out, ref_out, atol=1e-5), case
        assert torch.allclose(h_last, ref_h, atol=1e-5), case


def test_step_by_step_gives_the_same_with_resets_anywhere() -> None:
    if not torch.cuda.is_available():
        return
    torch.manual_seed(1)
    net = RecurrentHeadNet(12, 16, 5, out_gain=1.0).cuda()
    x, h0, done = torch.randn(30, 9, 12, device="cuda"), torch.randn(9, 16, device="cuda"), torch.rand(30, 9, device="cuda") < 0.2
    want, h_want = net.forward_seq(x, h0, done)
    grads = torch.autograd.grad(want.square().sum(), list(net.parameters()))
    out, h_last = net.forward_seq(x, h0, done, resets=False)
    assert torch.allclose(out, want, atol=1e-5) and torch.allclose(h_last, h_want, atol=1e-5)
    for a, b in zip(torch.autograd.grad(out.square().sum(), list(net.parameters())), grads):
        assert torch.allclose(a, b, atol=1e-3, rtol=1e-3)


def test_recurrence_stays_fp32_under_bf16_autocast() -> None:
    if not torch.cuda.is_available():
        return
    net = RecurrentHeadNet(12, 16, 5, out_gain=1.0).cuda()
    x = torch.randn(3, 12, device="cuda")
    h = torch.randn(3, 16, device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, h1 = net.step(x, h)
        out, h_last = net.forward_seq(x.unsqueeze(0).repeat(7, 1, 1), h, torch.zeros(7, 3, dtype=torch.bool, device="cuda"))
    assert h1.dtype == torch.float32 and h_last.dtype == torch.float32
    _, h_ref = net.step(x, h)  # full fp32 reference: the recurrence matches it closely
    assert torch.allclose(h1, h_ref, atol=3e-2)
