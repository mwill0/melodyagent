"""Neural network policies used by MelodyAgent."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import torch
from torch import nn

from .env import ACTION_SIZE, OBSERVATION_SIZE


class DQN(nn.Module):
    """A feed-forward network that predicts Q-values for melody actions."""

    def __init__(self, observation_size: int = OBSERVATION_SIZE, action_size: int = ACTION_SIZE):
        super().__init__()
        # The network is lightweight enough to run on CPU-hosted Spaces.
        self.net = nn.Sequential(
            nn.Linear(observation_size, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_size),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        """Run a batch of observations through the Q-network."""
        return self.net(observations)


class RecurrentDQN(nn.Module):
    """LSTM-based Q-network for sequence-aware note choice.

    The feed-forward DQN only sees the compact observation for the current step.
    This recurrent version also carries a hidden state through the melody, so it
    can remember phrase-level patterns that are not fully captured by one row of
    features.
    """

    def __init__(
        self,
        observation_size: int = OBSERVATION_SIZE,
        action_size: int = ACTION_SIZE,
        hidden_size: int = 96,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.input_layer = nn.Sequential(nn.Linear(observation_size, 128), nn.ReLU())
        self.lstm = nn.LSTM(input_size=128, hidden_size=hidden_size, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden_size, 128), nn.ReLU(), nn.Linear(128, action_size))

    def forward(
        self,
        observations: torch.Tensor,
        hidden: Tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Run a batch of observation sequences through the recurrent network."""
        features = self.input_layer(observations)
        output, next_hidden = self.lstm(features, hidden)
        q_values = self.head(output)
        return q_values, next_hidden

    def step(
        self,
        observation: torch.Tensor,
        hidden: Tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Score one observation and return the updated hidden state."""
        if observation.dim() == 1:
            observation = observation.unsqueeze(0)
        q_values, next_hidden = self.forward(observation.unsqueeze(1), hidden)
        return q_values[:, -1, :], next_hidden


def load_policy(path: str | Path, device: str = "cpu") -> DQN:
    """Load a saved feed-forward DQN policy from disk."""
    model = DQN().to(device)
    checkpoint = torch.load(Path(path), map_location=device)
    state_dict: Dict[str, torch.Tensor] = checkpoint.get("model_state", checkpoint)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def load_recurrent_policy(path: str | Path, device: str = "cpu") -> RecurrentDQN:
    """Load a saved recurrent DQN policy from disk."""
    model = RecurrentDQN().to(device)
    checkpoint = torch.load(Path(path), map_location=device)
    state_dict: Dict[str, torch.Tensor] = checkpoint.get("model_state", checkpoint)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def save_policy(model: nn.Module, path: str | Path, extra: Dict[str, object] | None = None) -> None:
    """Save a trained policy with its metadata dictionary."""
    payload = {"model_state": model.state_dict()}
    if extra:
        payload.update(extra)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, Path(path))
