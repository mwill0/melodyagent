"""Baseline melody generators used for model comparison.

The baselines are not meant to be amazing composers. They give the RL agent
something fair to beat, so the project is more than just "look, it makes notes."
"""

from __future__ import annotations

import random
from typing import Callable, Dict, List

from .music_theory import MOODS, candidate_notes, chord_tones_for_step, closest_scale_note, pitch_classes_for_key


def random_baseline(key: str, mood: str, steps: int, seed: int | None = None) -> List[int | None]:
    """Generate a melody by choosing random notes and occasional rests."""
    rng = random.Random(seed)
    notes = candidate_notes()
    output: List[int | None] = []
    for _ in range(steps):
        if rng.random() < 0.12:
            output.append(None)
        else:
            output.append(rng.choice(notes))
    return output


def scale_walk_baseline(key: str, mood: str, steps: int, seed: int | None = None) -> List[int | None]:
    """Generate a simple melody that mostly walks through the selected scale."""
    rng = random.Random(seed)
    profile = MOODS[mood]
    allowed = set(pitch_classes_for_key(key, profile.mode))
    scale_notes = [note for note in candidate_notes() if note % 12 in allowed]
    current = scale_notes[len(scale_notes) // 2] if scale_notes else 60
    output: List[int | None] = []

    for step in range(steps):
        if step % 8 == 7 and rng.random() < 0.45:
            output.append(None)
            continue
        movement = rng.choice([-2, -1, 0, 1, 2, 3])
        current = closest_scale_note(current + movement, key, mood)
        output.append(current)

    return output


def chord_tone_baseline(key: str, mood: str, steps: int, seed: int | None = None) -> List[int | None]:
    """Pick mostly chord tones from the current phrase section."""
    rng = random.Random(seed)
    output: List[int | None] = []
    last_note = 60

    for step in range(steps):
        if step % 8 == 7 and rng.random() < 0.25:
            output.append(None)
            continue

        chord_pitch_classes = set(chord_tones_for_step(key, mood, step, steps))
        choices = [note for note in candidate_notes() if note % 12 in chord_pitch_classes]
        nearby = sorted(choices, key=lambda note: abs(note - last_note))[:5]
        note = rng.choice(nearby if nearby else choices)
        note = closest_scale_note(note, key, mood)
        output.append(note)
        last_note = note

    return output


def motif_baseline(key: str, mood: str, steps: int, seed: int | None = None) -> List[int | None]:
    """Create a motif and repeat it with slight changes."""
    rng = random.Random(seed)
    profile = MOODS[mood]
    allowed = set(pitch_classes_for_key(key, profile.mode))
    scale_notes = [note for note in candidate_notes() if note % 12 in allowed]
    center = scale_notes[len(scale_notes) // 2] if scale_notes else 60

    motif = [
        closest_scale_note(center + rng.choice([-2, 0, 2]), key, mood),
        closest_scale_note(center + rng.choice([1, 2, 3, 4]), key, mood),
        closest_scale_note(center + rng.choice([-1, 0, 2]), key, mood),
        None if profile.rest_bonus > 0.10 else closest_scale_note(center + rng.choice([4, 5, 7]), key, mood),
    ]

    output: List[int | None] = []
    for step in range(steps):
        base = motif[step % len(motif)]
        if base is None:
            output.append(None)
            continue
        octave_shift = 12 if step >= steps // 2 and rng.random() < 0.20 else 0
        note = closest_scale_note(base + octave_shift + rng.choice([-1, 0, 0, 1]), key, mood)
        output.append(note)

    return output


# Keep this name so older code and older README examples still work.
rule_baseline = scale_walk_baseline

BASELINE_GENERATORS: Dict[str, Callable[[str, str, int, int | None], List[int | None]]] = {
    "Random baseline": random_baseline,
    "Scale-walk baseline": scale_walk_baseline,
    "Chord-tone baseline": chord_tone_baseline,
    "Motif baseline": motif_baseline,
    "Rule baseline": scale_walk_baseline,
}
