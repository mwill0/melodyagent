"""Train the DQN policy for MelodyAgent.

This script is meant to be readable more than extremely optimized. The saved
model is lightweight enough to load quickly on CPU-hosted Spaces.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import deque
from pathlib import Path
from typing import Deque, List, Tuple

import numpy as np
import torch
from torch import nn

from melody_agent.env import MelodyEnv
from melody_agent.model import DQN, save_policy
from melody_agent.music_theory import KEY_ROOTS, MOODS
from melody_agent.visualization import plot_loss_curve, plot_reward_curve

Transition = Tuple[np.ndarray, int, float, np.ndarray, bool]


class ReplayBuffer:
    """Stores past transitions so DQN can train from mixed examples."""

    def __init__(self, capacity: int = 30_000):
        self.items: Deque[Transition] = deque(maxlen=capacity)

    def add(self, transition: Transition) -> None:
        """Add one transition from the current episode."""
        self.items.append(transition)

    def sample(self, batch_size: int) -> List[Transition]:
        """Randomly sample a training batch from memory."""
        return random.sample(self.items, batch_size)

    def __len__(self) -> int:
        """Return how many transitions are currently stored."""
        return len(self.items)


def choose_action(model: DQN, observation: np.ndarray, epsilon: float, action_count: int, device: str) -> int:
    """Use epsilon-greedy action selection for exploration during training."""
    if random.random() < epsilon:
        return random.randint(0, action_count - 1)
    with torch.no_grad():
        tensor = torch.tensor(observation, dtype=torch.float32, device=device).unsqueeze(0)
        q_values = model(tensor).squeeze(0)
    return int(torch.argmax(q_values).item())


def train_step(
    model: DQN,
    target_model: DQN,
    optimizer: torch.optim.Optimizer,
    buffer: ReplayBuffer,
    batch_size: int,
    gamma: float,
    device: str,
) -> float:
    """Run one DQN update from a replay buffer batch."""
    batch = buffer.sample(batch_size)
    obs, actions, rewards, next_obs, dones = zip(*batch)

    obs_t = torch.tensor(np.array(obs), dtype=torch.float32, device=device)
    actions_t = torch.tensor(actions, dtype=torch.long, device=device).unsqueeze(1)
    rewards_t = torch.tensor(rewards, dtype=torch.float32, device=device)
    next_obs_t = torch.tensor(np.array(next_obs), dtype=torch.float32, device=device)
    dones_t = torch.tensor(dones, dtype=torch.float32, device=device)

    q_values = model(obs_t).gather(1, actions_t).squeeze(1)
    with torch.no_grad():
        next_q_values = target_model(next_obs_t).max(dim=1).values
        expected = rewards_t + gamma * next_q_values * (1.0 - dones_t)

    loss = nn.functional.smooth_l1_loss(q_values, expected)
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
    optimizer.step()
    return float(loss.item())


def run_training(args: argparse.Namespace) -> None:
    """Train the DQN across random keys and moods, then save the checkpoint."""
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    model = DQN().to(device)
    target_model = DQN().to(device)
    target_model.load_state_dict(model.state_dict())
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    buffer = ReplayBuffer(capacity=args.buffer_size)

    keys = list(KEY_ROOTS.keys())
    moods = list(MOODS.keys())
    rewards: List[float] = []
    losses: List[float] = []

    for episode in range(args.episodes):
        key = random.choice(keys)
        mood = random.choice(moods)
        env = MelodyEnv(key=key, mood=mood, steps=args.steps, seed=args.seed + episode)
        obs = env.reset(key=key, mood=mood, seed=args.seed + episode)
        episode_reward = 0.0
        done = False

        epsilon = max(args.epsilon_end, args.epsilon_start - episode / max(1, args.episodes) * (args.epsilon_start - args.epsilon_end))

        while not done:
            action = choose_action(model, obs, epsilon, env.action_count, device)
            next_obs, reward, done, _ = env.step(action)
            buffer.add((obs, action, reward, next_obs, done))
            obs = next_obs
            episode_reward += reward

            if len(buffer) >= args.batch_size:
                loss = train_step(model, target_model, optimizer, buffer, args.batch_size, args.gamma, device)
                losses.append(loss)

        rewards.append(episode_reward)

        if episode % args.target_update == 0:
            target_model.load_state_dict(model.state_dict())

        if episode % args.log_every == 0:
            recent = np.mean(rewards[-max(1, min(args.log_every, len(rewards))):])
            print(f"episode={episode:04d} reward={episode_reward:7.2f} recent_avg={recent:7.2f} epsilon={epsilon:.3f}")

    save_path = Path(args.output)
    recent_window = min(50, len(rewards))
    training_summary = {
        "agent": "DQN",
        "episodes": args.episodes,
        "steps": args.steps,
        "seed": args.seed,
        "first_50_avg_reward": float(np.mean(rewards[:recent_window])),
        "last_50_avg_reward": float(np.mean(rewards[-recent_window:])),
        "best_episode_reward": float(np.max(rewards)),
        "loss_updates": len(losses),
    }

    save_policy(model, save_path, extra=training_summary)
    plot_reward_curve(rewards, args.reward_plot)
    np.save(Path(args.reward_plot).with_suffix(".npy"), np.array(rewards, dtype=np.float32))

    loss_plot = Path(args.reward_plot).with_name("loss_curve.png")
    plot_loss_curve(losses, loss_plot)
    np.save(loss_plot.with_suffix(".npy"), np.array(losses, dtype=np.float32))

    summary_path = Path(args.reward_plot).with_name("training_summary.json")
    summary_path.write_text(json.dumps(training_summary, indent=2))

    print(f"Saved model to {save_path}")
    print(f"Saved reward plot to {args.reward_plot}")
    print(f"Saved loss plot to {loss_plot}")
    print(f"Saved training summary to {summary_path}")


def parse_args() -> argparse.Namespace:
    """Read command line options for the training script."""
    parser = argparse.ArgumentParser(description="Train MelodyAgent with DQN.")
    parser.add_argument("--episodes", type=int, default=900)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--buffer-size", type=int, default=30_000)
    parser.add_argument("--gamma", type=float, default=0.96)
    parser.add_argument("--lr", type=float, default=0.0008)
    parser.add_argument("--epsilon-start", type=float, default=0.90)
    parser.add_argument("--epsilon-end", type=float, default=0.08)
    parser.add_argument("--target-update", type=int, default=25)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--output", type=str, default="models/dqn_melody_agent.pt")
    parser.add_argument("--reward-plot", type=str, default="assets/reward_curve.png")
    parser.add_argument("--cpu", action="store_true", help="Force CPU training even if CUDA is available.")
    parser.add_argument("--threads", type=int, default=1, help="CPU threads to use. One thread is often faster for this lightweight model.")
    return parser.parse_args()


if __name__ == "__main__":
    run_training(parse_args())
