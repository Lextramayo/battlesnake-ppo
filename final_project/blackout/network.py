"""CNN feature extractor for the 14 x 29 x 29 Blackout input (SB3 / sb3-contrib).

    conv 3x3, 32, pad 1            -> 29 x 29
    conv 3x3, 64, stride 2, pad 1  -> 15 x 15
    conv 3x3, 64, stride 2, pad 1  ->  8 x  8
    flatten -> linear 256

The policy and value heads (one hidden layer each) sit on top; see ``POLICY_KWARGS``.
"""
from __future__ import annotations

import gymnasium as gym
import torch
from torch import nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class BlackoutCNN(BaseFeaturesExtractor):
    def __init__(self, observation_space: gym.spaces.Box, features_dim: int = 256):
        super().__init__(observation_space, features_dim)
        c = observation_space.shape[0]
        self.conv = nn.Sequential(
            nn.Conv2d(c, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            n = self.conv(torch.zeros(1, *observation_space.shape)).shape[1]
        self.head = nn.Sequential(nn.Linear(n, features_dim), nn.ReLU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.conv(x))


POLICY_KWARGS = dict(features_extractor_class=BlackoutCNN,
                     features_extractor_kwargs=dict(features_dim=256),
                     net_arch=dict(pi=[128], vf=[128]))
