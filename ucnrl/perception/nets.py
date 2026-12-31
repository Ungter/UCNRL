"""The two networks: EyeNet reads one picture, EarNet reads a stream of sound."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ucnrl.perception.data import AUDIO_SLOTS, MEL_BANDS, VISION_SLOTS

_MEAN, _STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # ImageNet, RGB


class EyeNet(nn.Module):
    """640x360 picture -> one logit per visible cue. The last feature map stays spatial (12 x 20 cells), because where
    something is on the screen is half of what tells the cues apart."""

    def __init__(self, n_out: int = len(VISION_SLOTS), pretrained: bool = True, cells: int = 48, hidden: int = 512) -> None:
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18

        r = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3, r.layer4)
        self.squeeze = nn.Sequential(nn.Conv2d(512, cells, 1), nn.ReLU(inplace=True))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(cells * 12 * 20 + 512, hidden), nn.ReLU(inplace=True), nn.Dropout(0.2),
                                  nn.Linear(hidden, n_out))
        self.register_buffer("mean", torch.tensor(_MEAN).view(1, 3, 1, 1) * 255.0)
        self.register_buffer("std", torch.tensor(_STD).view(1, 3, 1, 1) * 255.0)

    def forward(self, bgr: torch.Tensor) -> torch.Tensor:
        """bgr: [B, 360, 640, 3] uint8."""
        x = bgr.permute(0, 3, 1, 2).flip(1).to(self.mean.dtype if not torch.is_autocast_enabled() else torch.float32)
        x = (x - self.mean) / self.std
        f = self.stem(x.contiguous(memory_format=torch.channels_last))
        g = torch.cat([self.squeeze(f).flatten(1), f.amax((2, 3))], dim=1)
        return self.head[1:](g)


class EarNet(nn.Module):
    """Log-mel stereo at 100 steps/s -> one logit per audible cue at 20 steps/s. Causal: step t never hears the future, and
    the GRU state carries over, so live play feeds it 50 ms at a time."""

    STRIDE = 5

    def __init__(self, n_out: int = len(AUDIO_SLOTS), width: int = 128, hidden: int = 192) -> None:
        super().__init__()
        self.inp = nn.Linear(3 * MEL_BANDS * self.STRIDE, width * 2)
        self.mid = nn.Sequential(nn.ReLU(), nn.LayerNorm(width * 2), nn.Dropout(0.1), nn.Linear(width * 2, width), nn.ReLU())
        self.gru = nn.GRU(width, hidden, batch_first=True)
        self.out = nn.Linear(hidden + width, n_out)
        self.register_buffer("mu", torch.zeros(3, MEL_BANDS))
        self.register_buffer("sd", torch.ones(3, MEL_BANDS))

    @staticmethod
    def channels(mel: torch.Tensor) -> torch.Tensor:
        """[..., 2, bands] -> left, right and their difference (which side a sound is on)."""
        left, right = mel[..., 0, :], mel[..., 1, :]
        return torch.stack([left, right, right - left], dim=-2)

    def forward(self, mel: torch.Tensor, h: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """mel: [B, T, 2, bands] with T a multiple of STRIDE -> ([B, T / STRIDE, n], state)."""
        x = (self.channels(mel.float()) - self.mu) / self.sd
        b, t = x.shape[:2]
        x = self.mid(self.inp(x.reshape(b, t // self.STRIDE, -1)))
        y, h = self.gru(x, h)
        return self.out(torch.cat([y, x], dim=-1)), h


def cue_loss(logits: torch.Tensor, target: torch.Tensor, pos_weight: torch.Tensor) -> torch.Tensor:
    """Cross-entropy on values in [0, 1] (flags and fractions alike), rare cues weighted up; nan = not known, left out."""
    known = ~target.isnan()
    return (F.binary_cross_entropy_with_logits(logits, target.nan_to_num(), pos_weight=pos_weight, reduction="none") * known).sum() / known.sum()
