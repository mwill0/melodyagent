"""Policy helpers used by the Gradio app and evaluation script."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch

from . import GREEDY_TEMPERATURE
from .baselines import BASELINE_GENERATORS, rule_baseline
from .env import MelodyEnv
from .metrics import melody_metrics
from .model import DQN, RecurrentDQN, load_policy, load_recurrent_policy
from .music_theory import MOODS, chord_tones_for_step, midi_to_name, pitch_classes_for_key


class MelodyPolicyRunner:
    """Loads trained policies and falls back cleanly when checkpoints are missing."""

    def __init__(
        self,
        checkpoint_path: str | Path = "models/dqn_melody_agent.pt",
        recurrent_checkpoint_path: str | Path = "models/recurrent_dqn_melody_agent.pt",
        device: str = "cpu",
    ):
        self.checkpoint_path = Path(checkpoint_path)
        self.recurrent_checkpoint_path = Path(recurrent_checkpoint_path)
        self.device = device
        self.model: DQN | None = None
        self.recurrent_model: RecurrentDQN | None = None
        self.status = "No checkpoint loaded. Using scale-walk fallback."
        self._load_if_available()

    def _load_if_available(self) -> None:
        """Load saved models and keep a fallback ready if a checkpoint is missing."""
        messages: List[str] = []

        if self.checkpoint_path.exists():
            try:
                self.model = load_policy(self.checkpoint_path, device=self.device)
                messages.append(f"DQN loaded from {self.checkpoint_path}")
            except Exception as exc:
                self.model = None
                messages.append(f"DQN failed to load: {exc}")
        else:
            messages.append("DQN checkpoint missing")

        if self.recurrent_checkpoint_path.exists():
            try:
                self.recurrent_model = load_recurrent_policy(self.recurrent_checkpoint_path, device=self.device)
                messages.append(f"Recurrent DQN loaded from {self.recurrent_checkpoint_path}")
            except Exception as exc:
                self.recurrent_model = None
                messages.append(f"Recurrent DQN failed to load: {exc}")
        else:
            messages.append("Recurrent DQN checkpoint missing")

        self.status = " | ".join(messages)

    def generate(
        self,
        key: str,
        mood: str,
        steps: int,
        agent_type: str = "Trained DQN policy",
        temperature: float = 0.15,
        seed: int | None = None,
    ) -> Tuple[List[int | None], List[dict], str]:
        """Generate a melody using the selected agent type."""
        if agent_type in BASELINE_GENERATORS:
            notes = BASELINE_GENERATORS[agent_type](key, mood, steps, seed=seed)
            return notes, self._score_given_notes(notes, key, mood), agent_type

        if agent_type in {"Trained recurrent DQN policy", "Experimental recurrent DQN policy"}:
            if self.recurrent_model is None:
                notes = rule_baseline(key, mood, steps, seed=seed)
                return notes, self._score_given_notes(notes, key, mood), "Scale-walk fallback"
            return self._pick_best_candidate(key, mood, steps, temperature, seed, recurrent=True)

        if self.model is None:
            notes = rule_baseline(key, mood, steps, seed=seed)
            return notes, self._score_given_notes(notes, key, mood), "Scale-walk fallback"

        return self._pick_best_candidate(key, mood, steps, temperature, seed, recurrent=False)

    def _pick_best_candidate(
        self,
        key: str,
        mood: str,
        steps: int,
        temperature: float,
        seed: int | None,
        recurrent: bool,
    ) -> Tuple[List[int | None], List[dict], str]:
        """Generate several candidates and keep the strongest one.

        DQN can sometimes find a shortcut, like repeating a safe chord tone.
        Ranking multiple candidates with separate music metrics helps catch that
        before the melody is shown to the user.
        """
        base_seed = 7 if seed is None else int(seed)
        candidate_count = 8 if steps <= 32 else 6
        if temperature <= GREEDY_TEMPERATURE:
            candidate_count = 1
        best_notes: List[int | None] | None = None
        best_trace: List[dict] | None = None
        best_score = -1_000_000.0

        for offset in range(candidate_count):
            candidate_seed = base_seed + offset * 9_973
            if recurrent:
                notes, trace, source = self._generate_recurrent_once(key, mood, steps, temperature, candidate_seed)
            else:
                notes, trace, source = self._generate_feedforward_once(key, mood, steps, temperature, candidate_seed)

            score = _quality_score(notes, trace, key, mood)
            if score > best_score:
                best_score = score
                best_notes = notes
                best_trace = trace

        assert best_notes is not None and best_trace is not None
        return best_notes, best_trace, "Experimental recurrent DQN policy" if recurrent else "Trained DQN policy"

    def _generate_feedforward_once(
        self,
        key: str,
        mood: str,
        steps: int,
        temperature: float,
        seed: int | None,
    ) -> Tuple[List[int | None], List[dict], str]:
        """Generate one feed-forward DQN candidate."""
        env = MelodyEnv(key=key, mood=mood, steps=steps, seed=seed)
        obs = env.reset(key=key, mood=mood, seed=seed)
        done = False
        rng = np.random.default_rng(seed)

        while not done:
            action = self._choose_dqn_action(obs, env, temperature=temperature, rng=rng)
            obs, _, done, _ = env.step(action)

        return env.generated, env.reward_trace, "Trained DQN policy"

    def _generate_recurrent_once(
        self,
        key: str,
        mood: str,
        steps: int,
        temperature: float,
        seed: int | None,
    ) -> Tuple[List[int | None], List[dict], str]:
        """Generate one recurrent DQN candidate."""
        assert self.recurrent_model is not None
        env = MelodyEnv(key=key, mood=mood, steps=steps, seed=seed)
        obs = env.reset(key=key, mood=mood, seed=seed)
        hidden = None
        done = False
        rng = np.random.default_rng(seed)

        while not done:
            action, hidden = self._choose_recurrent_action(obs, hidden, env, temperature=temperature, rng=rng)
            obs, _, done, _ = env.step(action)

        return env.generated, env.reward_trace, "Experimental recurrent DQN policy"

    def _choose_dqn_action(self, observation: np.ndarray, env: MelodyEnv, temperature: float, rng: np.random.Generator) -> int:
        """Choose a feed-forward DQN action with a light repetition guard."""
        assert self.model is not None
        with torch.no_grad():
            tensor = torch.tensor(observation, dtype=torch.float32, device=self.device).unsqueeze(0)
            q_values = self.model(tensor).squeeze(0).cpu().numpy()
        adjusted = _adjust_q_values_for_context(q_values, env)
        return _sample_from_q_values(adjusted, temperature, rng)

    def _choose_recurrent_action(
        self,
        observation: np.ndarray,
        hidden: tuple[torch.Tensor, torch.Tensor] | None,
        env: MelodyEnv,
        temperature: float,
        rng: np.random.Generator,
    ) -> Tuple[int, tuple[torch.Tensor, torch.Tensor]]:
        """Choose a recurrent DQN action with the same repetition guard."""
        assert self.recurrent_model is not None
        with torch.no_grad():
            tensor = torch.tensor(observation, dtype=torch.float32, device=self.device)
            q_values, next_hidden = self.recurrent_model.step(tensor, hidden)
            values = q_values.squeeze(0).cpu().numpy()
        adjusted = _adjust_q_values_for_context(values, env)
        return _sample_from_q_values(adjusted, temperature, rng), next_hidden

    def _score_given_notes(self, notes: List[int | None], key: str, mood: str) -> List[dict]:
        """Replay a fixed note list through the environment to get reward details."""
        env = MelodyEnv(key=key, mood=mood, steps=len(notes))
        env.reset(key=key, mood=mood)
        note_to_action = {note: index + 1 for index, note in enumerate(env.notes)}
        for note in notes:
            action = 0 if note is None else note_to_action.get(note, 0)
            env.step(action)
        return env.reward_trace


def _adjust_q_values_for_context(q_values: np.ndarray, env: MelodyEnv) -> np.ndarray:
    """Nudge Q-values away from robotic repetition while keeping the learned policy.

    The DQN still ranks the possible actions. The adjustment only reduces the
    main failure mode from the first version: long runs of the exact same note.
    """
    adjusted = np.array(q_values, dtype=np.float64, copy=True)
    profile = MOODS[env.mood]
    allowed = set(pitch_classes_for_key(env.key, profile.mode))
    chord_tones = set(chord_tones_for_step(env.key, env.mood, env.index, env.steps))
    real_notes = [note for note in env.generated if note is not None]
    previous = real_notes[-1] if real_notes else None
    recent_four = real_notes[-4:]
    recent_eight = real_notes[-8:]
    root = pitch_classes_for_key(env.key, profile.mode)[0]
    dominant = (root + 7) % 12

    # Too many rests make the clip feel broken, but a rest at a phrase boundary
    # can still sound natural.
    rest_rate = sum(1 for note in env.generated if note is None) / max(1, len(env.generated))
    if rest_rate > 0.18:
        adjusted[0] -= 2.0
    elif env.index % 8 in {3, 7}:
        adjusted[0] += 0.20

    for action, note in enumerate(env.notes, start=1):
        pitch_class = note % 12
        if pitch_class not in allowed:
            adjusted[action] -= 0.90
        if pitch_class in chord_tones:
            adjusted[action] += 0.25

        if previous is not None:
            interval = abs(note - previous)
            if interval == 0:
                adjusted[action] -= 1.50
            elif interval <= 5:
                adjusted[action] += 0.20
            elif interval > 9:
                adjusted[action] -= 0.80

        if note in recent_four:
            adjusted[action] -= 0.55
        else:
            adjusted[action] += 0.28

        if recent_eight.count(note) >= 3:
            adjusted[action] -= 1.50

        if _same_note_run_if_added(note, env.generated) >= 3:
            adjusted[action] -= 4.50

        if env.index >= env.steps - 2 and pitch_class in {root, dominant}:
            adjusted[action] += 1.25

    return adjusted


def _sample_from_q_values(q_values: np.ndarray, temperature: float, rng: np.random.Generator) -> int:
    """Sample from Q-values when temperature is high, otherwise choose the best action."""
    temperature = max(0.01, float(temperature))
    if temperature <= GREEDY_TEMPERATURE:
        return int(np.argmax(q_values))

    shifted = q_values - np.max(q_values)
    probabilities = np.exp(shifted / temperature)
    probabilities = probabilities / probabilities.sum()
    return int(rng.choice(np.arange(len(q_values)), p=probabilities))


def _same_note_run_if_added(note: int | None, notes: List[int | None]) -> int:
    """Return the same-note run length that would happen after adding a note."""
    if note is None:
        return 0
    run = 1
    for previous in reversed(notes):
        if previous != note:
            break
        run += 1
    return run


def _max_same_note_run(notes: List[int | None]) -> int:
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


def _quality_score(notes: List[int | None], trace: List[dict], key: str, mood: str) -> float:
    """Score a finished melody after it has been generated."""
    metrics = melody_metrics(notes, trace, key=key, mood=mood)
    max_run = _max_same_note_run(notes)
    score = float(metrics["total_reward"])
    score += 1.25 * float(metrics["unique_note_count"])
    score += 4.0 * float(metrics["resolved_ending"])
    score -= 18.0 * max(0, max_run - 2)
    score -= 14.0 * float(metrics["repeat_pair_rate"])
    score -= 10.0 * float(metrics["large_jump_rate"])
    return score


def step_table(notes: List[int | None], trace: List[dict]) -> str:
    """Build a readable table showing what the agent did at each step."""
    lines = ["| Step | Choice | Reward | Main reason |", "|---:|---|---:|---|"]
    for index, (note, parts) in enumerate(zip(notes, trace), start=1):
        reward = sum(parts.values())
        main_reason = max(parts.items(), key=lambda item: abs(item[1]))[0].replace("_", " ")
        lines.append(f"| {index} | {midi_to_name(note)} | {reward:.2f} | {main_reason} |")
    return "\n".join(lines)
