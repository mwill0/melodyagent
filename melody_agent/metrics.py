"""Evaluation metrics for generated melodies.

These helpers are separate from the reward code on purpose. The reward is what
teaches the agent during training. These metrics are used after training to
check whether the output actually behaved musically.
"""

from __future__ import annotations

from statistics import mean
from typing import Dict, Sequence

from .music_theory import MOODS, pitch_classes_for_key
from .rewards import summarize_reward_trace


def _longest_same_note_run(notes: Sequence[int | None]) -> int:
    """Find the longest direct run of one sounding note."""
    longest = 0
    current_note = None
    current_run = 0

    for note in notes:
        if note is None:
            current_note = None
            current_run = 0
            continue
        if note == current_note:
            current_run += 1
        else:
            current_note = note
            current_run = 1
        longest = max(longest, current_run)

    return longest


def melody_metrics(notes: Sequence[int | None], trace: Sequence[Dict[str, float]], key: str, mood: str) -> Dict[str, float]:
    """Measure one generated melody with reward and music-specific checks."""
    summary = summarize_reward_trace(trace)
    real_notes = [note for note in notes if note is not None]
    profile = MOODS[mood]
    scale = set(pitch_classes_for_key(key, profile.mode))

    if real_notes:
        in_key_count = sum(1 for note in real_notes if note % 12 in scale)
        in_key_rate = in_key_count / len(real_notes)
        unique_note_count = len(set(real_notes))
    else:
        in_key_rate = 0.0
        unique_note_count = 0

    intervals = [abs(b - a) for a, b in zip(real_notes, real_notes[1:])]
    large_jump_rate = sum(1 for item in intervals if item > 8) / max(1, len(intervals))
    avg_interval = mean(intervals) if intervals else 0.0

    repeated_pairs = sum(1 for a, b in zip(real_notes, real_notes[1:]) if a == b)
    repeat_pair_rate = repeated_pairs / max(1, len(real_notes) - 1)
    rest_rate = sum(1 for note in notes if note is None) / max(1, len(notes))
    longest_same_note_run = _longest_same_note_run(notes)

    root = pitch_classes_for_key(key, profile.mode)[0]
    dominant = (root + 7) % 12
    last_note = real_notes[-1] if real_notes else None
    resolved_ending = 1.0 if last_note is not None and last_note % 12 in {root, dominant} else 0.0

    return {
        "total_reward": float(summary.get("total", 0.0)),
        "scale_fit": float(summary.get("scale_fit", 0.0)),
        "chord_fit": float(summary.get("chord_fit", 0.0)),
        "melodic_motion": float(summary.get("melodic_motion", 0.0)),
        "rhythm_space": float(summary.get("rhythm_space", 0.0)),
        "anti_repetition": float(summary.get("anti_repetition", 0.0)),
        "motif_variety": float(summary.get("motif_variety", 0.0)),
        "phrase_resolution": float(summary.get("phrase_resolution", 0.0)),
        "in_key_rate": float(in_key_rate),
        "large_jump_rate": float(large_jump_rate),
        "avg_interval": float(avg_interval),
        "repeat_pair_rate": float(repeat_pair_rate),
        "longest_same_note_run": float(longest_same_note_run),
        "rest_rate": float(rest_rate),
        "unique_note_count": float(unique_note_count),
        "resolved_ending": float(resolved_ending),
    }


def average_metric_rows(rows: Sequence[Dict[str, float]]) -> Dict[str, float]:
    """Average a list of metric dictionaries into one summary row."""
    if not rows:
        return {}
    keys = rows[0].keys()
    return {key: float(mean(row[key] for row in rows)) for key in keys}
