"""Custom reinforcement learning environment for symbolic melody writing."""

from __future__ import annotations

import random
from typing import Dict, List, Tuple

import numpy as np

from .music_theory import MOODS, candidate_notes, key_one_hot, mood_one_hot
from .rewards import score_note_choice, total_reward


class MelodyEnv:
    """A simple environment where each action picks the next melody event."""

    def __init__(self, key: str = "C", mood: str = "Calm", steps: int = 32, seed: int | None = None):
        # Keep the state and action space light enough to train on a normal laptop.
        self.key = key
        self.mood = mood
        self.steps = steps
        self.notes = candidate_notes()
        self.action_count = len(self.notes) + 1  # Action 0 is a rest, and the rest are MIDI notes.
        self.rng = random.Random(seed)
        self.reset(seed=seed)

    def reset(self, key: str | None = None, mood: str | None = None, seed: int | None = None) -> np.ndarray:
        """Start a new melody episode and return the first observation."""
        if seed is not None:
            self.rng.seed(seed)
        if key is not None:
            self.key = key
        if mood is not None:
            self.mood = mood

        self.index = 0
        self.generated: List[int | None] = []
        self.reward_trace: List[Dict[str, float]] = []
        return self._observation()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict[str, object]]:
        """Apply an action, score it, and move the melody forward one step."""
        note = self._action_to_note(action)
        previous_note = self._last_real_note()
        parts = score_note_choice(
            note=note,
            previous_note=previous_note,
            recent_notes=self.generated,
            key=self.key,
            mood=self.mood,
            step_index=self.index,
            total_steps=self.steps,
        )
        reward = total_reward(parts)

        self.generated.append(note)
        self.reward_trace.append(parts)
        self.index += 1
        done = self.index >= self.steps
        return self._observation(), reward, done, {"note": note, "reward_parts": parts}

    def sample_action(self) -> int:
        """Pick a random action for baseline testing and exploration."""
        return self.rng.randint(0, self.action_count - 1)

    def _action_to_note(self, action: int) -> int | None:
        """Convert the action index into either a rest or a MIDI note."""
        if action <= 0:
            return None
        return self.notes[max(0, min(len(self.notes) - 1, action - 1))]

    def _last_real_note(self) -> int | None:
        """Find the most recent note, ignoring rests."""
        for note in reversed(self.generated):
            if note is not None:
                return note
        return None

    def _observation(self) -> np.ndarray:
        """Build a compact numeric state vector for the neural policy."""
        last_note = self._last_real_note()
        previous_note = None
        real_notes = [note for note in self.generated if note is not None]
        if len(real_notes) >= 2:
            previous_note = real_notes[-2]

        last_note_norm = 0.0 if last_note is None else (last_note - 48) / 24.0
        interval_norm = 0.0
        if last_note is not None and previous_note is not None:
            interval_norm = max(-1.0, min(1.0, (last_note - previous_note) / 12.0))

        rest_ratio = sum(1 for note in self.generated if note is None) / max(1, len(self.generated))
        progress = self.index / max(1, self.steps - 1)
        recent_repeat = 0.0
        if len(real_notes) >= 3 and len(set(real_notes[-3:])) == 1:
            recent_repeat = 1.0

        base_features = [progress, last_note_norm, interval_norm, rest_ratio, recent_repeat]
        vector = base_features + key_one_hot(self.key) + mood_one_hot(self.mood)
        return np.array(vector, dtype=np.float32)


OBSERVATION_SIZE = 5 + 12 + len(MOODS)
ACTION_SIZE = len(candidate_notes()) + 1
