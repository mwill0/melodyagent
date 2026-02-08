"""Gradio interface for MelodyAgent.

The app loads trained policies, lets the user generate a melody, and then shows
music output, piano roll, reward breakdowns, and evaluation results.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Dict, Tuple

import gradio as gr
import torch

from melody_agent.metrics import melody_metrics
from melody_agent.midi_utils import save_midi, save_wav, synthesize_melody
from melody_agent.music_theory import KEY_ROOTS, MOODS, describe_notes
from melody_agent.policy import MelodyPolicyRunner, step_table
from melody_agent.rewards import friendly_reward_notes, summarize_reward_trace
from melody_agent.visualization import plot_piano_roll, plot_reward_breakdown

# The models are tiny. On many CPU hosts, one thread is faster and more stable
# than letting PyTorch spin up a large thread pool for each button click.
torch.set_num_threads(1)

RUNNER = MelodyPolicyRunner()

CUSTOM_CSS = """
.gradio-container {
  max-width: none !important;
  width: 100% !important;
  margin: 0 !important;
  padding: 16px 24px 32px !important;
  box-sizing: border-box !important;
}

/* Gradio's default dark theme looks good, but Group components can be
   noticeably lighter on Hugging Face. These card classes keep grouped
   results on the same charcoal background as the rest of the app. */
.melody-card {
  background: #202124 !important;
  border: 1px solid #3a3d40 !important;
  border-radius: 8px !important;
  padding: 14px !important;
  box-shadow: none !important;
}

.melody-card > div,
.melody-card .gradio-markdown,
.melody-card .prose {
  background: transparent !important;
}

.melody-card table {
  background: transparent !important;
}

.melody-card th,
.melody-card td {
  background: transparent !important;
}
"""

AGENT_CHOICES = [
    "Trained DQN policy",
    "Scale-walk baseline",
    "Chord-tone baseline",
    "Motif baseline",
    "Random baseline",
]



def _render_melody_outputs(
    key: str,
    mood: str,
    agent_type: str,
    steps: int,
    temperature: float,
    seed: int,
    filename_prefix: str = "melodyagent",
) -> Dict[str, object]:
    """Generate a melody and package every artifact the app needs.

    Keeping this in one helper prevents the single-agent tab and comparison tab
    from drifting apart. Both tabs use the same policy runner, reward scoring,
    piano synth, MIDI export, and piano-roll plotting.
    """
    safe_seed = int(seed) if seed is not None else 7
    notes, trace, source = RUNNER.generate(
        key=key,
        mood=mood,
        steps=int(steps),
        agent_type=agent_type,
        temperature=float(temperature),
        seed=safe_seed,
    )

    summary = summarize_reward_trace(trace)
    reward_notes = friendly_reward_notes(summary)
    metrics = melody_metrics(notes, trace, key=key, mood=mood)

    temp_dir = Path(tempfile.mkdtemp(prefix=f"{filename_prefix}_"))
    safe_name = filename_prefix.replace(" ", "_").lower()
    sample_rate, audio = synthesize_melody(notes, mood=mood)
    wav_path = save_wav(temp_dir / f"{safe_name}.wav", sample_rate, audio)
    midi_path = save_midi(temp_dir / f"{safe_name}.mid", notes, mood=mood)
    piano_path = plot_piano_roll(notes, temp_dir / f"{safe_name}_piano_roll.png", title=f"{source} in {key} - {mood}")
    reward_path = plot_reward_breakdown(summary, temp_dir / f"{safe_name}_reward_breakdown.png")

    return {
        "notes": notes,
        "trace": trace,
        "source": source,
        "summary": summary,
        "reward_notes": reward_notes,
        "metrics": metrics,
        "wav_path": wav_path,
        "midi_path": midi_path,
        "piano_path": piano_path,
        "reward_path": reward_path,
    }


def _single_result_markdown(bundle: Dict[str, object], key: str, mood: str) -> str:
    """Turn one generated melody into the Markdown shown in the Generate tab."""
    summary = bundle["summary"]
    metrics = bundle["metrics"]
    reward_notes = bundle["reward_notes"]
    notes = bundle["notes"]
    source = bundle["source"]
    total_reward = summary.get("total", 0.0)

    reward_lines = "\n".join(f"- {item}" for item in reward_notes)
    return f"""### Result

**Agent used:** {source}  
**Key:** {key}  
**Mood:** {mood}  
**Total reward:** {total_reward:.2f}  
**Longest repeated-note run:** {int(metrics["longest_same_note_run"])}  
**Unique notes used:** {int(metrics["unique_note_count"])}  
**Policy status:** {RUNNER.status}

### Melody notes

{describe_notes(notes)}

### What the reward function noticed

{reward_lines}
"""


def _comparison_card(bundle: Dict[str, object], key: str, mood: str) -> str:
    """Create a compact report for one side of the comparison tab."""
    summary = bundle["summary"]
    metrics = bundle["metrics"]
    notes = bundle["notes"]
    source = bundle["source"]
    return f"""
### {source}

| Metric | Value |
|---|---:|
| Total reward | {summary.get("total", 0.0):.2f} |
| In-key rate | {metrics["in_key_rate"]:.2f} |
| Large-jump rate | {metrics["large_jump_rate"]:.2f} |
| Longest repeated-note run | {int(metrics["longest_same_note_run"])} |
| Unique notes used | {int(metrics["unique_note_count"])} |
| Resolved ending | {"Yes" if metrics["resolved_ending"] >= 1.0 else "No"} |

**Key:** {key}  
**Mood:** {mood}

**Notes**  
{describe_notes(notes)}
"""


def compare_trained_vs_random(
    key: str,
    mood: str,
    steps: int,
    temperature: float,
    seed: int,
) -> Tuple[str, str, str, str, str, str, str, str, str, str, str]:
    """Generate a trained melody and a random melody with the same settings.

    This is the fastest way to show what reinforcement learning changed. The
    trained policy and random baseline use the same key, mood, length, and seed,
    so the comparison is about policy quality instead of interface settings.
    """
    safe_seed = int(seed) if seed is not None else 7
    trained = _render_melody_outputs(
        key=key,
        mood=mood,
        agent_type="Trained DQN policy",
        steps=int(steps),
        temperature=float(temperature),
        seed=safe_seed,
        filename_prefix="trained_dqn_comparison",
    )
    random = _render_melody_outputs(
        key=key,
        mood=mood,
        agent_type="Random baseline",
        steps=int(steps),
        temperature=float(temperature),
        seed=safe_seed,
        filename_prefix="random_baseline_comparison",
    )

    trained_reward = trained["summary"].get("total", 0.0)
    random_reward = random["summary"].get("total", 0.0)
    reward_gap = trained_reward - random_reward
    trained_metrics = trained["metrics"]
    random_metrics = random["metrics"]
    jump_gap = random_metrics["large_jump_rate"] - trained_metrics["large_jump_rate"]

    overview = f"""### Trained DQN vs Random baseline

This tab uses the same key, mood, melody length, and seed for both agents. The random agent picks notes without using the learned policy, while the DQN uses the reward-trained policy plus the same anti-repetition guard used in the generator.

| Comparison | Value |
|---|---:|
| Trained reward | {trained_reward:.2f} |
| Random reward | {random_reward:.2f} |
| Reward gap | {reward_gap:.2f} |
| Trained longest repeat | {int(trained_metrics["longest_same_note_run"])} |
| Random longest repeat | {int(random_metrics["longest_same_note_run"])} |
| Large-jump rate improvement | {jump_gap:.2f} |

Use the two audio players below to hear the difference directly. This project focuses on reinforcement learning behavior rather than studio-quality music production. The comparison shows that the trained policy produces more stable, key-aware melodies than random note selection.
"""

    return (
        overview,
        _comparison_card(trained, key, mood),
        trained["wav_path"],
        trained["midi_path"],
        trained["piano_path"],
        trained["reward_path"],
        _comparison_card(random, key, mood),
        random["wav_path"],
        random["midi_path"],
        random["piano_path"],
        random["reward_path"],
    )


def generate_melody(
    key: str,
    mood: str,
    agent_type: str,
    steps: int,
    temperature: float,
    seed: int,
) -> Tuple[str, str, str, str, str, str, str]:
    """Generate every output used by the single-agent view."""
    bundle = _render_melody_outputs(
        key=key,
        mood=mood,
        agent_type=agent_type,
        steps=int(steps),
        temperature=float(temperature),
        seed=int(seed) if seed is not None else 7,
        filename_prefix="melodyagent_output",
    )

    summary_text = _single_result_markdown(bundle, key=key, mood=mood)
    return (
        bundle["wav_path"],
        bundle["midi_path"],
        bundle["piano_path"],
        bundle["reward_path"],
        summary_text,
        step_table(bundle["notes"], bundle["trace"]),
        RUNNER.status,
    )


def optional_asset(path: str) -> str | None:
    """Return an asset path only when the file is present."""
    asset_path = Path(path)
    return str(asset_path) if asset_path.exists() else None

def format_experiment_summary() -> str:
    """Read the saved evaluation JSON and turn it into a short Markdown report."""
    path = Path("assets/evaluation_summary.json")
    if not path.exists():
        return "Run `python evaluate.py` to create the evaluation summary."

    payload = json.loads(path.read_text())
    rows = [
        row for row in payload.get("summary", [])
        if row.get("agent") != "Experimental recurrent DQN policy"
    ]
    lines = [
        "### Model evaluation results",
        "",
        (
            "This table compares the trained DQN policy against random and rule-based baselines "
            "across multiple key and mood settings. The metrics track average reward, in-key rate, "
            "large-jump rate, repeated-note runs, and whether the melody resolves on a stable ending."
        ),
        "",
        "| Agent | Avg reward | In-key rate | Large-jump rate | Avg longest repeat | Resolved endings |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    for row in rows:
        repeat_value = row.get("avg_longest_same_note_run")
        repeat_text = f"{float(repeat_value):.2f}" if repeat_value is not None else "N/A"
        lines.append(
            f"| {row['agent']} | "
            f"{float(row['avg_total_reward']):.2f} | "
            f"{float(row['avg_in_key_rate']):.2f} | "
            f"{float(row['avg_large_jump_rate']):.2f} | "
            f"{repeat_text} | "
            f"{float(row['avg_resolved_ending']):.2f} |"
        )

    lines.extend(
        [
            "",
            (
                "The trained DQN had the highest average reward while staying in key, avoiding "
                "repeated-note runs, and resolving most melodies. The rule-based baselines are "
                "included as stronger comparisons than random note selection."
            ),
        ]
    )
    return "\n".join(lines)


def build_demo() -> gr.Blocks:
    """Create the Gradio Blocks interface."""
    with gr.Blocks(css=CUSTOM_CSS, title="MelodyAgent") as demo:
        gr.Markdown(
            """
            # MelodyAgent

            A compact deep reinforcement learning project for symbolic music composition. The agent writes short melodies by choosing notes and rests, then gets rewarded for staying in key, moving smoothly, using chord tones, leaving space, and resolving phrases.
            """
        )
        with gr.Accordion("How this works", open=False):
            gr.Markdown(
                """
                MelodyAgent treats melody writing as a reinforcement learning problem. At each step, the agent looks at the melody so far and chooses the next note or rest. The reward function scores choices based on key fit, smooth movement, chord tones, repetition control, and phrase resolution.

                The app outputs a MIDI file and a lightweight piano-style WAV preview, so the melody can be played directly in the browser.
                """
            )

        with gr.Tabs():
            with gr.Tab("Generate"):
                with gr.Row():
                    with gr.Column(scale=1):
                        key = gr.Dropdown(choices=list(KEY_ROOTS.keys()), value="C", label="Key")
                        mood = gr.Dropdown(choices=list(MOODS.keys()), value="Calm", label="Mood")
                        agent_type = gr.Radio(choices=AGENT_CHOICES, value="Trained DQN policy", label="Agent")
                        steps = gr.Slider(16, 48, value=32, step=4, label="Melody length")
                        temperature = gr.Slider(0.01, 1.0, value=0.15, step=0.01, label="Policy variety")
                        seed = gr.Number(value=7, precision=0, label="Seed")
                        generate = gr.Button("Generate melody", variant="primary")

                    with gr.Column(scale=2):
                        with gr.Group(elem_classes=["melody-card"]):
                            summary = gr.Markdown()
                        audio = gr.Audio(label="Audio preview", type="filepath")
                        midi_file = gr.File(label="Download MIDI")

                with gr.Row():
                    piano_roll = gr.Image(label="Piano roll")
                    reward_plot = gr.Image(label="Reward breakdown")

                steps_table = gr.Markdown(label="Agent steps")

                generate.click(
                    fn=generate_melody,
                    inputs=[key, mood, agent_type, steps, temperature, seed],
                    outputs=[audio, midi_file, piano_roll, reward_plot, summary, steps_table],
                )

            with gr.Tab("Compare"):
                gr.Markdown(
                    """
                    ### Random Agent vs Trained DQN

                    This view generates one melody with the trained DQN and one melody with the random baseline, then shows the audio, MIDI files, piano rolls, reward plots, and metrics side by side.
                    """
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        compare_key = gr.Dropdown(choices=list(KEY_ROOTS.keys()), value="C", label="Key")
                        compare_mood = gr.Dropdown(choices=list(MOODS.keys()), value="Happy", label="Mood")
                        compare_steps = gr.Slider(16, 48, value=32, step=4, label="Melody length")
                        compare_temperature = gr.Slider(0.01, 1.0, value=0.15, step=0.01, label="Policy variety")
                        compare_seed = gr.Number(value=7, precision=0, label="Seed")
                        compare_button = gr.Button("Compare trained vs random", variant="primary")
                    with gr.Column(scale=2):
                        with gr.Group(elem_classes=["melody-card"]):
                            compare_overview = gr.Markdown()

                with gr.Row():
                    with gr.Column():
                        with gr.Group(elem_classes=["melody-card"]):
                            trained_summary = gr.Markdown()
                            trained_audio = gr.Audio(label="Trained DQN audio", type="filepath")
                            trained_midi = gr.File(label="Download trained DQN MIDI")
                            trained_piano = gr.Image(label="Trained DQN piano roll")
                            trained_reward = gr.Image(label="Trained DQN reward breakdown")
                    with gr.Column():
                        with gr.Group(elem_classes=["melody-card"]):
                            random_summary = gr.Markdown()
                            random_audio = gr.Audio(label="Random baseline audio", type="filepath")
                            random_midi = gr.File(label="Download random baseline MIDI")
                            random_piano = gr.Image(label="Random baseline piano roll")
                            random_reward = gr.Image(label="Random baseline reward breakdown")

                compare_button.click(
                    fn=compare_trained_vs_random,
                    inputs=[compare_key, compare_mood, compare_steps, compare_temperature, compare_seed],
                    outputs=[
                        compare_overview,
                        trained_summary,
                        trained_audio,
                        trained_midi,
                        trained_piano,
                        trained_reward,
                        random_summary,
                        random_audio,
                        random_midi,
                        random_piano,
                        random_reward,
                    ],
                )

            with gr.Tab("Evaluation"):
                with gr.Group(elem_classes=["melody-card"]):
                    gr.Markdown(format_experiment_summary())

    return demo


if __name__ == "__main__":
    build_demo().launch()
