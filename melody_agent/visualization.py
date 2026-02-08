"""Plotting helpers for MelodyAgent."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from .music_theory import midi_to_name


def plot_piano_roll(notes: Sequence[int | None], path: str | Path, title: str = "Generated melody") -> str:
    """Draw a piano-roll image for the generated notes."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 3.5))

    for step, note in enumerate(notes):
        if note is None:
            ax.text(step + 0.5, 48, "rest", ha="center", va="center", fontsize=8, alpha=0.7)
            continue
        ax.broken_barh([(step, 0.85)], (note - 0.4, 0.8))

    real_notes = [note for note in notes if note is not None]
    if real_notes:
        min_note = min(real_notes) - 2
        max_note = max(real_notes) + 2
    else:
        min_note, max_note = 48, 72

    tick_notes = list(range(max(36, min_note), min(84, max_note) + 1, 2))
    ax.set_yticks(tick_notes)
    ax.set_yticklabels([midi_to_name(note) for note in tick_notes], fontsize=8)
    ax.set_xlim(0, len(notes))
    ax.set_ylim(min_note, max_note)
    ax.set_xlabel("Step")
    ax.set_ylabel("Pitch")
    ax.set_title(title)
    ax.grid(True, axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return str(path)


def moving_average(values: Sequence[float], window: int = 25) -> np.ndarray:
    """Smooth a noisy training curve with a simple moving average."""
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return arr
    window = max(1, min(window, len(arr)))
    kernel = np.ones(window) / window
    return np.convolve(arr, kernel, mode="valid")


def plot_reward_curve(rewards: Sequence[float], path: str | Path, window: int = 25, title: str = "DQN training reward") -> str:
    """Plot raw and smoothed training rewards from a saved training run."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    raw = np.asarray(rewards, dtype=float)
    ax.plot(np.arange(len(raw)), raw, alpha=0.35, label="episode reward")
    smoothed = moving_average(raw, window=window)
    if len(smoothed):
        offset = window - 1
        ax.plot(np.arange(offset, offset + len(smoothed)), smoothed, label=f"{window}-episode average")
    ax.set_title(title)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Episode reward")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return str(path)


def plot_loss_curve(losses: Sequence[float], path: str | Path, window: int = 100) -> str:
    """Plot a smoothed loss curve from training."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    raw = np.asarray(losses, dtype=float)
    if len(raw):
        ax.plot(np.arange(len(raw)), raw, alpha=0.25, label="training loss")
        smoothed = moving_average(raw, window=window)
        if len(smoothed):
            offset = window - 1
            ax.plot(np.arange(offset, offset + len(smoothed)), smoothed, label=f"{window}-update average")
    ax.set_title("Training loss")
    ax.set_xlabel("Update")
    ax.set_ylabel("Smooth L1 loss")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return str(path)


def plot_reward_breakdown(summary: Dict[str, float], path: str | Path) -> str:
    """Plot the reward pieces for one generated melody."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    items = [(key, value) for key, value in summary.items() if key != "total"]
    labels = [key.replace("_", " ") for key, _ in items]
    values = [value for _, value in items]

    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.bar(labels, values)
    ax.axhline(0, linewidth=1)
    ax.set_title("Reward breakdown")
    ax.set_ylabel("Reward")
    ax.tick_params(axis="x", labelrotation=25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return str(path)


def plot_agent_comparison(rows: Sequence[Mapping[str, float | str]], path: str | Path) -> str:
    """Plot average reward by agent from evaluation rows."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    labels = [str(row["agent"]) for row in rows]
    values = [float(row["avg_total_reward"]) for row in rows]

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(labels, values)
    ax.set_title("Average reward by agent")
    ax.set_ylabel("Average total reward")
    ax.tick_params(axis="x", labelrotation=20)
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return str(path)


def plot_metric_comparison(rows: Sequence[Mapping[str, float | str]], metric: str, path: str | Path, title: str) -> str:
    """Plot one evaluation metric for each agent."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    labels = [str(row["agent"]) for row in rows]
    values = [float(row[metric]) for row in rows]

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(labels, values)
    ax.set_title(title)
    ax.set_ylabel(metric.replace("avg_", "").replace("_", " "))
    ax.tick_params(axis="x", labelrotation=20)
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return str(path)
