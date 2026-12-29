"""Evaluate MelodyAgent against trained policies and stronger baselines."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import stdev
from typing import TYPE_CHECKING

from melody_agent import GREEDY_TEMPERATURE
from melody_agent.metrics import average_metric_rows, melody_metrics
from melody_agent.music_theory import KEY_ROOTS, MOODS

if TYPE_CHECKING:
    from melody_agent.policy import MelodyPolicyRunner

DEFAULT_AGENTS = [
    "Trained DQN policy",
    "Scale-walk baseline",
    "Chord-tone baseline",
    "Motif baseline",
    "Random baseline",
]


RECURRENT_AGENT = "Experimental recurrent DQN policy"


def check_source(agent: str, source: str) -> None:
    if agent != source:
        raise ValueError(f"Requested {agent}, got {source}. Check the model checkpoint before evaluating.")


def evaluate_one_agent(
    runner: MelodyPolicyRunner,
    agent_type: str,
    keys: list[str],
    moods: list[str],
    episodes: int,
    steps: int,
    temperature: float,
) -> list[dict[str, float | str]]:
    """Run one agent across several key/mood settings and return raw metric rows."""
    rows: list[dict[str, float | str]] = []
    if episodes < 1:
        raise ValueError("episodes must be positive")
    # Greedy decoding ignores the seed. Repeating each setting would inflate the sample count.
    learned = agent_type in {"Trained DQN policy", RECURRENT_AGENT}
    if learned and temperature <= GREEDY_TEMPERATURE:
        episodes = 1
    for key in keys:
        for mood in moods:
            for episode in range(episodes):
                seed = 10_000 + episode + 97 * keys.index(key) + 211 * moods.index(mood)
                notes, trace, source = runner.generate(
                    key=key,
                    mood=mood,
                    steps=steps,
                    agent_type=agent_type,
                    temperature=temperature,
                    seed=seed,
                )
                check_source(agent_type, source)
                metrics = melody_metrics(notes, trace, key=key, mood=mood)
                rows.append({"agent": agent_type, "source": source, "key": key, "mood": mood, "episode": float(episode), **metrics})
    return rows


def summarize_rows(rows: list[dict[str, float | str]]) -> list[dict[str, float | str]]:
    """Average raw evaluation rows into one summary row per agent."""
    grouped: dict[str, list[dict[str, float]]] = defaultdict(list)
    rewards: dict[str, list[float]] = defaultdict(list)

    for row in rows:
        agent = str(row["agent"])
        check_source(agent, str(row["source"]))
        numeric = {key: float(value) for key, value in row.items() if isinstance(value, (int, float)) and key != "episode"}
        grouped[agent].append(numeric)
        rewards[agent].append(float(row["total_reward"]))

    summaries: list[dict[str, float | str]] = []
    for agent, values in grouped.items():
        averaged = average_metric_rows(values)
        agent_rewards = rewards[agent]
        summaries.append(
            {
                "agent": agent,
                "episodes": float(len(values)),
                "avg_total_reward": averaged["total_reward"],
                "std_total_reward": stdev(agent_rewards) if len(agent_rewards) > 1 else 0.0,
                "best_total_reward": max(agent_rewards),
                "avg_in_key_rate": averaged["in_key_rate"],
                "avg_large_jump_rate": averaged["large_jump_rate"],
                "avg_repeat_pair_rate": averaged["repeat_pair_rate"],
                "avg_longest_same_note_run": averaged["longest_same_note_run"],
                "avg_rest_rate": averaged["rest_rate"],
                "avg_unique_note_count": averaged["unique_note_count"],
                "avg_resolved_ending": averaged["resolved_ending"],
                "avg_scale_fit": averaged["scale_fit"],
                "avg_chord_fit": averaged["chord_fit"],
                "avg_melodic_motion": averaged["melodic_motion"],
                "avg_phrase_resolution": averaged["phrase_resolution"],
                "avg_motif_variety": averaged.get("motif_variety", 0.0),
            }
        )

    return sorted(summaries, key=lambda row: float(row["avg_total_reward"]), reverse=True)


def write_csv(path: Path, rows: list[dict[str, float | str]]) -> None:
    """Write dictionaries to a CSV file with stable column ordering."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Run the evaluation and save CSV, JSON, and chart outputs."""
    import torch
    from melody_agent.policy import MelodyPolicyRunner
    from melody_agent.visualization import plot_agent_comparison, plot_metric_comparison

    parser = argparse.ArgumentParser(description="Evaluate MelodyAgent policies and baselines.")
    parser.add_argument("--episodes", type=int, default=12, help="Episodes per key/mood pair. Greedy models run once.")
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=GREEDY_TEMPERATURE, help="Sampling temperature for learned policies.")
    parser.add_argument("--keys", nargs="+", default=["C", "D", "F", "G", "A"], choices=list(KEY_ROOTS.keys()))
    parser.add_argument("--moods", nargs="+", default=list(MOODS.keys()), choices=list(MOODS.keys()))
    parser.add_argument("--agents", nargs="+", choices=[*DEFAULT_AGENTS, RECURRENT_AGENT], default=DEFAULT_AGENTS)
    parser.add_argument("--output-dir", type=str, default="results")
    parser.add_argument("--asset-dir", type=str, default="assets")
    parser.add_argument("--threads", type=int, default=1, help="CPU threads to use for model inference.")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    runner = MelodyPolicyRunner()
    raw_rows: list[dict[str, float | str]] = []
    for agent in args.agents:
        raw_rows.extend(evaluate_one_agent(runner, agent, args.keys, args.moods, args.episodes, args.steps, args.temperature))

    summary_rows = summarize_rows(raw_rows)

    output_dir = Path(args.output_dir)
    asset_dir = Path(args.asset_dir)
    write_csv(output_dir / "evaluation_raw.csv", raw_rows)
    write_csv(output_dir / "evaluation_summary.csv", summary_rows)

    payload = {
        "settings": {
            "requested_episodes_per_key_mood": args.episodes,
            "episodes_per_key_mood_by_agent": {
                row["agent"]: int(row["episodes"]) // (len(args.keys) * len(args.moods))
                for row in summary_rows
            },
            "steps": args.steps,
            "keys": args.keys,
            "moods": args.moods,
            "agents": args.agents,
            "temperature": args.temperature,
            "model_status": runner.status,
        },
        "summary": summary_rows,
    }
    (asset_dir / "evaluation_summary.json").parent.mkdir(parents=True, exist_ok=True)
    (asset_dir / "evaluation_summary.json").write_text(json.dumps(payload, indent=2))

    plot_agent_comparison(summary_rows, asset_dir / "baseline_comparison.png")
    plot_metric_comparison(summary_rows, "avg_in_key_rate", asset_dir / "in_key_comparison.png", "Average in-key rate")
    plot_metric_comparison(summary_rows, "avg_large_jump_rate", asset_dir / "large_jump_comparison.png", "Average large-jump rate")

    print("\nEvaluation summary")
    print("-" * 96)
    for row in summary_rows:
        print(
            f"{row['agent']:<30} "
            f"avg_reward={float(row['avg_total_reward']):7.2f} "
            f"std={float(row['std_total_reward']):6.2f} "
            f"in_key={float(row['avg_in_key_rate']):.2f} "
            f"large_jumps={float(row['avg_large_jump_rate']):.2f} "
            f"repeat_run={float(row.get('avg_longest_same_note_run', 0.0)):.2f} "
            f"resolved={float(row['avg_resolved_ending']):.2f}"
        )
    print(f"\nSaved evaluation CSVs in {output_dir} and summary JSON and charts in {asset_dir}.")


if __name__ == "__main__":
    main()
