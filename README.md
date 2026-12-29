# MelodyAgent

MelodyAgent builds a melody one note or rest at a time. A PyTorch DQN scores the next action. The decoder then adjusts those scores using the key and recent notes, including a penalty for repeating the same pitch.

![Generated melody and playback controls in Gradio](screenshots/screenshot1.png)

## Listen to the tradeoff

In **Compare**, keep the key, mood, length and seed fixed. Listen to the DQN and random outputs, then inspect the piano rolls and reward breakdowns. A phrase can score well for staying in key and still sound repetitive. The longest repeated-note run helps catch that failure. The app exports MIDI and renders a WAV preview.

## What the saved run shows

The [raw evaluation](results/evaluation_raw.csv) covers five keys, four moods and 32 steps per melody. The feed-forward DQN with decoding rules averaged **77.465** on the project's reward scale. Its 160 rows repeat the same 20 key and mood settings eight times under greedy decoding. They provide 20 distinct metric profiles.

**Correction to the historical results.** All 160 rows requested as recurrent DQN used the scale-walk fallback. The recurrent checkpoint is absent. Disregard the recurrent series in the old CSV, JSON and plots. The [evaluator](evaluate.py) now checks which policy actually ran and evaluates greedy settings once each.

The four comparison policies are scale walk, chord tone, motif and random. Because [the decoder](melody_agent/policy.py) and [the reward](melody_agent/rewards.py) both use musical rules, this experiment measures the combined system. Isolating the network's contribution would require an additional run without the decoder adjustments. No listening study was conducted here.

## Run

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

The [feed-forward checkpoint](models/dqn_melody_agent.pt) is included. To test the evaluator and write a new comparison outside the historical result directories, run

```sh
python -m unittest discover -s tests
python evaluate.py --episodes 8 --steps 32 --threads 1 --output-dir runs/check/results --asset-dir runs/check/assets
```

The default comparison runs the feed-forward DQN once per key and mood and the four baselines eight times per setting with the command above. Omit the directory flags to refresh `results/` and `assets/` for the app. This overwrites the saved comparison files.

To retrain from scratch, run the following in a separate checkout. By default it replaces the bundled model and training artifacts.

```sh
python train.py --episodes 900 --steps 32 --cpu --threads 1
```
