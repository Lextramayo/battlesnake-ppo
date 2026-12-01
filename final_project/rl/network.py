"""CNN Q-network for the DQN agent (Lecture 6 ch. 3-4 and "Your final agents").

Input: ``frames`` stacked observations from ``core.features.encode`` (13
channels each), head-centred (``ego``) by default, so 13*frames x 21 x 21 on
an 11x11 board. The ego view keeps "my head" at the centre, so the same local
situation looks the same wherever it happens on the board, and the cells
outside the board are marked as wall.

Layout (``QNet``):
    conv 3x3, 32, stride 1  -> ReLU          21x21
    conv 3x3, 64, stride 2  -> ReLU          11x11
    conv 3x3, 64, stride 2  -> ReLU           6x6
    flatten (2304) -> linear 256 -> ReLU
    dueling heads: V(s) (1) and A(s, a) (4);  Q = V + A - mean(A)

Outputs are Q-values in ``MOVES`` order (up, down, left, right).
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

from ..core.features import CHANNELS, ENCODING_VERSION, input_shape


class QNet(nn.Module):
    def __init__(self, in_channels: int, height: int, width: int, hidden: int = 256, dueling: bool = True):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            n = self.conv(torch.zeros(1, in_channels, height, width)).shape[1]
        self.fc = nn.Sequential(nn.Linear(n, hidden), nn.ReLU())
        self.dueling = dueling
        self.advantage = nn.Linear(hidden, 4)
        self.value = nn.Linear(hidden, 1) if dueling else None

    def forward(self, x):
        h = self.fc(self.conv(x))
        a = self.advantage(h)
        if not self.dueling:
            return a
        return self.value(h) + a - a.mean(dim=1, keepdim=True)


def build(config: dict) -> QNet:
    c, h, w = input_shape(config.get("board", 11), config.get("board", 11), ego=config.get("ego", True))
    return QNet(c * config.get("frames", 1), h, w, config.get("hidden", 256), config.get("dueling", True))


def save(path, net: QNet, config: dict, extra: Optional[dict] = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cfg = {**config, "channels": list(CHANNELS), "encoding_version": ENCODING_VERSION}
    torch.save({"state_dict": net.state_dict(), "config": cfg, **(extra or {})}, path)


def load(path, device: str = "cpu"):
    """Return ``(net, config)``; refuses checkpoints made with another encoder version."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    if cfg.get("encoding_version") != ENCODING_VERSION:
        raise ValueError(f"{path} was trained on encoding '{cfg.get('encoding_version')}', "
                         f"this code produces '{ENCODING_VERSION}'. Retrain or check out the old encoder.")
    net = build(cfg).to(device)
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    return net, cfg


def init_from(net: QNet, path, frames: int) -> dict:
    """Fine-tuning start: copy weights from another checkpoint (e.g. the full-board model).

    If the source used fewer stacked frames, its first-layer weights go to the
    newest frame and the extra (older) frames start at zero, so the new network
    initially computes exactly what the source network did.
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    src = ckpt["state_dict"]
    src_frames = ckpt["config"].get("frames", 1)
    own = net.state_dict()
    key = "conv.0.weight"
    if src_frames != frames:
        per = len(CHANNELS)
        w = torch.zeros_like(own[key])
        k = min(src_frames, frames)
        w[:, -k * per:] = src[key][:, -k * per:]
        src = {**src, key: w}
    net.load_state_dict(src)
    return ckpt["config"]
