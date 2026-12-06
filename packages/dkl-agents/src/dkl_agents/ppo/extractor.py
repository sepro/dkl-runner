"""Features extractor for the route observation (needs torch; imported by the trainer only).

The screen is already half size (space-to-depth), so the first layer is 4 x 4 with stride 2
instead of the Nature CNN's 8 x 8 with stride 4. The other layers follow the Nature CNN.
"""

from __future__ import annotations

import gymnasium as gym
import torch
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn


class RouteExtractor(BaseFeaturesExtractor):
    def __init__(
        self, observation_space: gym.spaces.Dict, cnn_features: int = 512, vector_features: int = 64
    ) -> None:
        super().__init__(observation_space, features_dim=cnn_features + vector_features)
        screen = observation_space["screen"]  # (C, H, W) after SB3's VecTransposeImage
        assert screen.shape is not None
        self.cnn = nn.Sequential(
            nn.Conv2d(screen.shape[0], 32, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            flat = self.cnn(torch.zeros(1, *screen.shape)).shape[1]
        self.cnn_head = nn.Sequential(nn.Linear(flat, cnn_features), nn.ReLU())
        vector = observation_space["vector"].shape
        assert vector is not None
        self.mlp = nn.Sequential(
            nn.Linear(vector[0], vector_features),
            nn.ReLU(),
            nn.Linear(vector_features, vector_features),
            nn.ReLU(),
        )

    def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.cat(
            [self.cnn_head(self.cnn(observations["screen"])), self.mlp(observations["vector"])],
            dim=1,
        )
