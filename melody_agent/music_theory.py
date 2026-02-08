"""Music theory helpers used by MelodyAgent.

This module only handles the theory features needed by the environment: keys,
scales, chord tones, and note names.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


NOTE_NAMES_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Pitch classes keep scale checks independent from octave.
MAJOR_SCALE = [0, 2, 4, 5, 7, 9, 11]
NATURAL_MINOR_SCALE = [0, 2, 3, 5, 7, 8, 10]
PENTATONIC_MAJOR = [0, 2, 4, 7, 9]
PENTATONIC_MINOR = [0, 3, 5, 7, 10]

KEY_ROOTS: Dict[str, int] = {
    "C": 0,
    "C#": 1,
    "D": 2,
    "D#": 3,
    "E": 4,
    "F": 5,
    "F#": 6,
    "G": 7,
    "G#": 8,
    "A": 9,
    "A#": 10,
    "B": 11,
}


@dataclass(frozen=True)
class MoodProfile:
    """Stores the musical settings that change with the selected mood."""

    name: str
    mode: str
    tempo: int
    preferred_intervals: Tuple[int, ...]
    rest_bonus: float
    chord_progression: Tuple[int, ...]


MOODS: Dict[str, MoodProfile] = {
    "Calm": MoodProfile(
        name="Calm",
        mode="major_pentatonic",
        tempo=82,
        preferred_intervals=(1, 2, 3, 4),
        rest_bonus=0.20,
        chord_progression=(0, 4, 5, 3),
    ),
    "Happy": MoodProfile(
        name="Happy",
        mode="major",
        tempo=116,
        preferred_intervals=(2, 4, 5, 7),
        rest_bonus=0.05,
        chord_progression=(0, 3, 4, 0),
    ),
    "Sad": MoodProfile(
        name="Sad",
        mode="minor",
        tempo=76,
        preferred_intervals=(2, 3, 5, 7),
        rest_bonus=0.15,
        chord_progression=(0, 5, 3, 4),
    ),
    "Tense": MoodProfile(
        name="Tense",
        mode="minor",
        tempo=128,
        preferred_intervals=(1, 2, 3, 6, 7),
        rest_bonus=0.02,
        chord_progression=(0, 1, 4, 6),
    ),
}


def midi_to_name(midi_note: int | None) -> str:
    """Turn a MIDI pitch number into a readable note name."""
    if midi_note is None:
        return "Rest"
    octave = midi_note // 12 - 1
    return f"{NOTE_NAMES_SHARP[midi_note % 12]}{octave}"


def scale_for_mode(mode: str) -> List[int]:
    """Return the pitch classes that belong to a mode name."""
    if mode == "major":
        return MAJOR_SCALE.copy()
    if mode == "minor":
        return NATURAL_MINOR_SCALE.copy()
    if mode == "major_pentatonic":
        return PENTATONIC_MAJOR.copy()
    if mode == "minor_pentatonic":
        return PENTATONIC_MINOR.copy()
    return MAJOR_SCALE.copy()


def pitch_classes_for_key(key: str, mode: str) -> List[int]:
    """Move a scale pattern so it starts on the selected key."""
    root = KEY_ROOTS.get(key, 0)
    return sorted({(root + step) % 12 for step in scale_for_mode(mode)})


def chord_tones_for_degree(key: str, mode: str, degree_index: int) -> List[int]:
    """Return a simple triad for a scale degree as pitch classes."""
    scale = scale_for_mode(mode)
    root = KEY_ROOTS.get(key, 0)
    degree_index = degree_index % len(scale)

    # A triad is made by stacking the 1st, 3rd, and 5th notes of the scale.
    triad_steps = [scale[degree_index], scale[(degree_index + 2) % len(scale)], scale[(degree_index + 4) % len(scale)]]
    return sorted({(root + step) % 12 for step in triad_steps})


def chord_tones_for_step(key: str, mood: str, step_index: int, total_steps: int) -> List[int]:
    """Pick chord tones based on where the melody is in the phrase."""
    profile = MOODS[mood]
    section_count = len(profile.chord_progression)
    section_size = max(1, total_steps // section_count)
    section = min(section_count - 1, step_index // section_size)
    degree = profile.chord_progression[section]
    return chord_tones_for_degree(key, profile.mode, degree)


def candidate_notes(low: int = 48, high: int = 72) -> List[int]:
    """Return the chromatic pitch range the agent can choose from."""
    return list(range(low, high + 1))


def closest_scale_note(target: int, key: str, mood: str, low: int = 48, high: int = 72) -> int:
    """Snap a note to the nearest note that belongs to the selected scale."""
    profile = MOODS[mood]
    allowed = set(pitch_classes_for_key(key, profile.mode))
    choices = [note for note in range(low, high + 1) if note % 12 in allowed]
    if not choices:
        return max(low, min(high, target))
    return min(choices, key=lambda n: abs(n - target))


def key_one_hot(key: str) -> List[float]:
    """Represent the selected key as a one-hot vector."""
    values = [0.0] * 12
    values[KEY_ROOTS.get(key, 0)] = 1.0
    return values


def mood_one_hot(mood: str) -> List[float]:
    """Represent the selected mood as a one-hot vector."""
    names = list(MOODS.keys())
    values = [0.0] * len(names)
    if mood in MOODS:
        values[names.index(mood)] = 1.0
    return values


def describe_notes(notes: Sequence[int | None]) -> str:
    """Create a compact text version of a generated melody."""
    return "  ".join(midi_to_name(note) for note in notes)
