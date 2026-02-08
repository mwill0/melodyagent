"""Reward functions for the MelodyAgent environment.

The reward is intentionally explainable. A recruiter or interviewer should be
able to read this file and understand what musical behavior the agent is trying
to learn.
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Sequence

from .music_theory import MOODS, chord_tones_for_step, pitch_classes_for_key


def _current_same_note_run(note: int | None, recent_notes: Sequence[int | None]) -> int:
    """Count how long the repeated-note run would be if this note is added."""
    if note is None:
        return 0

    run_length = 1
    for previous in reversed(recent_notes):
        if previous != note:
            break
        run_length += 1
    return run_length


def _real_notes_only(recent_notes: Sequence[int | None]) -> List[int]:
    """Return only sounding notes, because rests should not count as repeated notes."""
    return [note for note in recent_notes if note is not None]


def score_note_choice(
    note: int | None,
    previous_note: int | None,
    recent_notes: Sequence[int | None],
    key: str,
    mood: str,
    step_index: int,
    total_steps: int,
) -> Dict[str, float]:
    """Score one note choice and return the reward pieces separately."""
    profile = MOODS[mood]
    allowed_pitch_classes = set(pitch_classes_for_key(key, profile.mode))
    chord_tones = set(chord_tones_for_step(key, mood, step_index, total_steps))

    scores = {
        "scale_fit": 0.0,
        "chord_fit": 0.0,
        "melodic_motion": 0.0,
        "rhythm_space": 0.0,
        "anti_repetition": 0.0,
        "phrase_resolution": 0.0,
        "motif_variety": 0.0,
    }

    if note is None:
        # A few rests make the melody breathe, but too many rests become boring.
        rest_count = sum(1 for item in recent_notes if item is None)
        scores["rhythm_space"] = profile.rest_bonus if rest_count <= 3 else -0.55
        return scores

    pitch_class = note % 12
    real_notes = _real_notes_only(recent_notes)
    same_note_run = _current_same_note_run(note, recent_notes)

    scores["scale_fit"] = 1.05 if pitch_class in allowed_pitch_classes else -1.40
    scores["chord_fit"] = 0.42 if pitch_class in chord_tones else -0.08

    if previous_note is None:
        scores["melodic_motion"] = 0.25
    else:
        interval = abs(note - previous_note)

        # Repeating a note is allowed once in a while, but it should not be the
        # easiest way for the agent to get a high score.
        if interval == 0:
            scores["melodic_motion"] = -0.45
        elif interval in profile.preferred_intervals:
            scores["melodic_motion"] = 0.70
        elif interval <= 5:
            scores["melodic_motion"] = 0.32
        elif interval <= 8:
            scores["melodic_motion"] = -0.25
        else:
            scores["melodic_motion"] = -0.95

    # This is stronger than the first version of the project. The earlier model
    # learned to camp on safe chord tones, so repeated runs now get punished fast.
    if same_note_run >= 5:
        scores["anti_repetition"] = -3.20
    elif same_note_run == 4:
        scores["anti_repetition"] = -2.40
    elif same_note_run == 3:
        scores["anti_repetition"] = -1.35
    elif same_note_run == 2:
        scores["anti_repetition"] = -0.38
    else:
        scores["anti_repetition"] = 0.28

    recent_window = real_notes[-8:]
    if recent_window:
        same_count = sum(1 for item in recent_window if item == note)
        if same_count >= 4:
            scores["anti_repetition"] -= 1.10
        elif same_count == 3:
            scores["anti_repetition"] -= 0.45

    # Reward simple variation. This keeps the melody from being technically
    # correct but boring, which is a common issue in reward-designed music RL.
    last_four = real_notes[-4:]
    if note not in last_four:
        scores["motif_variety"] += 0.35
    elif len(set(last_four + [note])) >= 3:
        scores["motif_variety"] += 0.12
    else:
        scores["motif_variety"] -= 0.35

    # Short call-and-response phrases sound more musical than one flat stream of
    # safe notes. These tiny phrase nudges help without hard-coding a melody.
    phrase_position = step_index % 8
    if phrase_position in {3, 7} and pitch_class in chord_tones:
        scores["motif_variety"] += 0.18
    if phrase_position in {0, 4} and previous_note is not None and abs(note - previous_note) in {3, 4, 5, 7}:
        scores["motif_variety"] += 0.16

    # Give the last notes a little pressure to land on the tonic or fifth.
    if step_index >= total_steps - 2:
        key_root = pitch_classes_for_key(key, profile.mode)[0]
        dominant = (key_root + 7) % 12
        scores["phrase_resolution"] = 1.35 if pitch_class in {key_root, dominant} else -0.95

    return scores


def total_reward(parts: Dict[str, float]) -> float:
    """Add the reward pieces into a single scalar reward."""
    return float(sum(parts.values()))


def summarize_reward_trace(trace: Sequence[Dict[str, float]]) -> Dict[str, float]:
    """Sum all reward pieces across a full melody."""
    totals: Counter[str] = Counter()
    for parts in trace:
        totals.update(parts)
    totals["total"] = sum(value for key, value in totals.items() if key != "total")
    return dict(totals)


def friendly_reward_notes(summary: Dict[str, float]) -> List[str]:
    """Turn reward totals into plain-English notes for the result panel."""
    notes: List[str] = []
    if summary.get("scale_fit", 0.0) > 10:
        notes.append("Most notes stayed inside the selected key.")
    elif summary.get("scale_fit", 0.0) < 0:
        notes.append("The melody wandered outside the key more than expected.")

    if summary.get("melodic_motion", 0.0) > 4:
        notes.append("The line mostly used small, singable intervals.")
    elif summary.get("melodic_motion", 0.0) < 0:
        notes.append("The line used too many repeated notes or large jumps, so it may sound less natural.")

    if summary.get("anti_repetition", 0.0) > 0:
        notes.append("The melody avoided getting stuck on the same note for too long.")
    elif summary.get("anti_repetition", 0.0) < -3:
        notes.append("The reward function still noticed some repetition, so this sample may sound more looped.")

    if summary.get("motif_variety", 0.0) > 2:
        notes.append("The agent used enough note variety to keep the phrase from feeling static.")

    if summary.get("phrase_resolution", 0.0) > 0:
        notes.append("The ending resolved toward a stable note.")
    else:
        notes.append("The ending is less resolved, which can sound open or unfinished.")

    if summary.get("rhythm_space", 0.0) > 0:
        notes.append("The agent used a few rests to create space.")

    return notes or ["The reward pieces were fairly balanced for this melody."]
