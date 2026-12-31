"""Tests for the one network that reads the whole picture."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ucnrl.perception import coins, fused, hud
from ucnrl.perception.nets import EyeNet


def test_pieces_are_cut_where_the_pixels_lie() -> None:
    f = torch.zeros(1, 1, 180, 320)
    f[0, 0, 50, 100] = 1.0
    got = fused.cut(f, torch.tensor([[360.0, 1200.0]]), torch.tensor([[180.0, 180.0]]), 18, 18, 4.0)
    assert got.shape == (1, 2, 1, 18, 18) and got[0, 0, 0].nonzero().tolist() == [[5, 10]] and float(got[0, 1].abs().max()) == 0.0


def test_pieces_are_as_exact_in_training() -> None:
    f = torch.arange(320.0).view(1, 1, 1, 320).expand(1, 1, 180, 320) / 64.0  # (exact in 8 bits only up to 256 / 64)
    at = (torch.tensor([[361.0]]), torch.tensor([[180.0]]), 18, 18, 4.0)
    row = fused.cut(f, *at)[0, 0, 0, 0]
    assert torch.allclose(row.diff(), torch.full((17,), 1 / 64), atol=1e-4)
    rough = fused.cut(f.bfloat16(), *at)
    assert rough.dtype == torch.float32 and torch.allclose(rough[0, 0, 0, 0], row, atol=0.01)


def test_a_network_of_the_clipped_colours_does_not_play(tmp_path) -> None:
    torch.save({"kind": "fused", "net": {}, "slots": list(fused.VISION_SLOTS), "true_colors": False}, tmp_path / "old.pt")
    with pytest.raises(AssertionError, match="clipped"):
        fused.load_fused(str(tmp_path / "old.pt"), torch.device("cpu"))


def test_it_begins_as_the_experts_it_comes_from(tmp_path) -> None:
    torch.manual_seed(0)
    eye, digits = EyeNet(pretrained=False).eval(), hud.HudNet().eval()
    torch.save({"net": eye.state_dict()}, tmp_path / "eyes.pt")
    torch.save({"net": digits.state_dict()}, tmp_path / "hud.pt")
    net = fused.FusedNet(pretrained=False).eval()
    fused.start_from(net, str(tmp_path / "eyes.pt"), "", str(tmp_path / "hud.pt"))
    small = torch.randint(0, 255, (1, 360, 640, 3), dtype=torch.uint8)
    img = small.repeat_interleave(2, 1).repeat_interleave(2, 2)
    with torch.no_grad():
        z, where = net(img, torch.tensor([200.0]))
        assert z.shape == (1, fused.STANDS.stop) and where.shape == (1, 90, 160)
        assert torch.allclose(z[:, fused.CUES], eye(small), atol=1e-3)
        assert torch.allclose(z[:, fused.HUD], digits(torch.from_numpy(hud.crops(img[0].numpy())).unsqueeze(0)), atol=1e-3)


def test_every_answer_has_its_place() -> None:
    parts = (fused.CUES, fused.BODY, fused.HUD, fused.COINS, fused.STANDS)
    assert [p.stop - p.start for p in parts] == [fused.N_CUES, fused.N_BODY, fused.N_HUD, len(coins.SPOTS), 1]
    assert all(a.stop == b.start for a, b in zip(parts, parts[1:])) and np.all([p.start >= 0 for p in parts])
