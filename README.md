# MelodyAgent

**Live Demo:** https://huggingface.co/spaces/MWill727/MelodyAgent

MelodyAgent is an example of a reinforcement learning system that produces short symbolic melodies. The system generates a melody incrementally, making a decision about which next note or pause to play, and the environment evaluates the decision according to musical theory rules such as key suitability, melodic motion, repetition, and phrase completion.

To make the reinforcement learning process clearer and computationally lighter, I chose to use symbolic music rather than pure audio representations. The application outputs MIDI data and also renders a basic piano WAV preview, thus allowing for immediate playback of the generated melody within a web browser without the need for extensive soundfont or audio models.

## Screenshots

### Generated melody
![Generated melody result](screenshots/screenshot1.png)

### Trained DQN vs random baseline
![Trained DQN vs random baseline](screenshots/screenshot2.png)

### Model evaluation results
![Model evaluation results](screenshots/screenshot3.png)

## App Capabilites

- Generates short melodies in different keys and moods
- Loads a trained DQN policy for note selection
- Includes an experimental recurrent DQN policy for sequence-aware comparison
- Compares the learned policies against random, scale-walk, chord-tone, and motif baselines
- Exports MIDI files
- Creates a piano-style WAV preview for browser playback
- Shows a piano-roll visualization
- Shows a reward breakdown for the generated melody
- Includes a side-by-side comparison tab for Trained DQN vs Random baseline
- Saves evaluation results as CSV, JSON, and charts

## How the RL setup works

| RL idea | Music version |
|---|---|
| State | Melody progress, last note, recent interval, rest ratio, key, and mood |
| Action | Pick the next note or choose a rest |
| Reward | Music-theory score for the current choice |
| Episode | One complete melody |
| Policy | Neural network that estimates which action should lead to better total reward |

The reward function gives points for:

- staying inside the selected key
- landing on chord tones
- using mostly singable intervals
- changing notes enough to avoid robotic loops
- using a few rests
- resolving the phrase near the end
- using simple motif variety instead of camping on one safe note

It subtracts points for:

- notes outside the key
- awkward large jumps
- repeated-note runs like `D4 D4 D4 D4`
- overusing the same note inside a short window
- too many rests
- endings that feel unresolved

## Models and baselines

The app includes these options:

| Option | What it means |
|---|---|
| Trained DQN policy | Main learned agent. It uses a feed-forward neural network trained with Q-learning. |
| Experimental recurrent DQN policy | LSTM-based policy that carries hidden state through the melody. This is included as an experiment, not as the main result. |
| Scale-walk baseline | Handwritten baseline that walks through the selected scale. |
| Chord-tone baseline | Handwritten baseline that favors chord tones in the current phrase section. |
| Motif baseline | Handwritten baseline that repeats a short motif with small changes. |
| Random baseline | Chooses random notes and rests. |

The handcrafted baselines are intentionally strong because they directly use music rules. The learned DQN is not expected to beat every tuned baseline all the time. The useful part is that it learns from reward feedback instead of being told exactly which note to choose.

## Current evaluation

The project includes saved evaluation files and charts from the DQN and baseline runs. This version also adds stricter repeated-note metrics, including average longest repeated-note run, so the model is judged on whether it gets stuck on one note. For the most accurate numbers after retraining, run `python evaluate.py --episodes 8 --threads 1`.

The earlier evaluation across 5 keys, 5 moods, 8 episodes per key/mood pair, and 32 steps per melody showed the main DQN policy clearly beating random and staying close to the stronger rule-based baselines.

| Agent | Avg reward | In-key rate | Large-jump rate | Resolved endings |
|---|---:|---:|---:|---:|
| Scale-walk baseline | 55.72 | 1.00 | 0.00 | 0.38 |
| Chord-tone baseline | 55.50 | 1.00 | 0.25 | 0.38 |
| Trained DQN policy | 53.65 | 1.00 | 0.02 | 0.88 |
| Motif baseline | 48.59 | 1.00 | 0.13 | 0.42 |
| Experimental recurrent DQN policy | 28.10 | 0.90 | 0.00 | 0.68 |
| Random baseline | -0.99 | 0.52 | 0.43 | 0.20 |

The DQN is especially good at avoiding large jumps and resolving phrases. The recurrent version is still experimental and needs more tuning. I left it in the project because it is useful for comparing a normal DQN against a sequence-aware model.

### Side-by-side demo comparison

I added a **Compare** tab so the project is easier to understand in a quick recruiter review. It generates one melody from the trained DQN and one melody from the random baseline using the same key, mood, length, and seed. The tab shows both audio clips, MIDI downloads, piano rolls, reward plots, note lists, and metrics.

This makes the reinforcement learning result easier to hear and analyze. The trained policy should usually stay in key more often, avoid rough jumps, resolve phrases better, and score higher than random note picking.

The saved charts are in `assets/`:

```text
assets/baseline_comparison.png
assets/in_key_comparison.png
assets/large_jump_comparison.png
assets/reward_curve.png
assets/recurrent_reward_curve.png
assets/recurrent_loss_curve.png
```

The raw experiment files are in `results/`:

```text
results/evaluation_raw.csv
results/evaluation_summary.csv
```

## Project structure

```text
MelodyAgent/
  app.py                         # Gradio app
  train.py                       # Feed-forward DQN training
  train_recurrent.py             # Experimental recurrent DQN training
  evaluate.py                    # Runs policy and baseline comparisons
  requirements.txt
  README.md

  melody_agent/
    env.py                       # Custom RL environment
    model.py                     # DQN and recurrent DQN models
    policy.py                    # Loads policies, filters repetition, and generates melodies
    rewards.py                   # Explainable reward function with stronger anti-repetition scoring
    metrics.py                   # Evaluation metrics, including repeated-note checks
    music_theory.py              # Key, scale, chord, and note helpers
    midi_utils.py                # MIDI and WAV rendering
    visualization.py             # Piano roll and experiment charts
    baselines.py                 # Random, scale-walk, chord-tone, and motif baselines

  models/
    dqn_melody_agent.pt
    recurrent_dqn_melody_agent.pt

  assets/
    reward_curve.png
    recurrent_reward_curve.png
    baseline_comparison.png

  results/
    evaluation_raw.csv
    evaluation_summary.csv
```

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Then open the local Gradio link in your browser.

## Train the main DQN again

```bash
python train.py --episodes 900 --steps 32 --cpu --threads 1
```

For a quick test run:

```bash
python train.py --episodes 100 --steps 32 --cpu --threads 1
```

This saves:

```text
models/dqn_melody_agent.pt
assets/reward_curve.png
assets/training_summary.json
```

## Train the recurrent model

```bash
python train_recurrent.py --episodes 500 --steps 32 --cpu --threads 1
```

This saves:

```text
models/recurrent_dqn_melody_agent.pt
assets/recurrent_reward_curve.png
assets/recurrent_loss_curve.png
assets/recurrent_training_summary.json
```

## Run the evaluation

```bash
python evaluate.py --episodes 8 --threads 1
```

This saves:

```text
results/evaluation_raw.csv
results/evaluation_summary.csv
assets/evaluation_summary.json
assets/baseline_comparison.png
assets/in_key_comparison.png
assets/large_jump_comparison.png
```
