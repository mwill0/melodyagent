"""MIDI and audio helpers for generated melodies."""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import numpy as np

from .music_theory import MOODS


def midi_frequency(midi_note: int) -> float:
    """Convert a MIDI note number into frequency in hertz."""
    return 440.0 * (2.0 ** ((midi_note - 69) / 12.0))


def _piano_envelope(time: np.ndarray, note_length: float) -> np.ndarray:
    """Create a piano-like volume shape for one note.

    A piano note hits quickly, drops right away, and then rings out. This keeps
    the generated audio from sounding like a plain computer beep.
    """
    attack_seconds = 0.006
    attack = np.clip(time / attack_seconds, 0.0, 1.0)

    # Real piano strings fade in a curved way, so an exponential decay feels
    # more natural than a straight fade-out.
    decay = np.exp(-3.8 * time / max(note_length, 0.001))
    body = 0.20 + 0.80 * decay
    envelope = attack * body

    # Soften the very end of the note so note boundaries do not click.
    release_samples = min(len(time), max(1, int(0.035 * len(time))))
    if release_samples > 0:
        release = np.linspace(1.0, 0.0, release_samples, dtype=np.float32)
        envelope[-release_samples:] *= release
    return envelope.astype(np.float32)


def _piano_note(midi_note: int, note_length: float, sample_rate: int) -> np.ndarray:
    """Synthesize one lightweight piano-style note.

    This is not a recorded piano sample. It is an additive synth that layers a
    fundamental tone, several quiet overtones, a tiny hammer transient, and a
    natural decay. This avoids bundling a large piano soundfont.
    """
    sample_count = max(1, int(sample_rate * note_length))
    time = np.arange(sample_count, dtype=np.float32) / float(sample_rate)
    frequency = midi_frequency(midi_note)

    # Piano strings are not perfectly harmonic. This slight stretch makes
    # the sound less like a pure organ tone and a little more like struck keys.
    partials = [1, 2, 3, 4, 5, 6]
    amplitudes = [1.00, 0.48, 0.26, 0.14, 0.08, 0.045]
    tone = np.zeros(sample_count, dtype=np.float32)
    for partial, amplitude in zip(partials, amplitudes):
        stretch = 1.0 + 0.0007 * (partial ** 2)
        tone += amplitude * np.sin(2.0 * math.pi * frequency * partial * stretch * time)

    # A short, deterministic hammer click gives the note a keyed attack without
    # adding random noise that would change every time the app runs.
    rng = np.random.default_rng(seed=midi_note * 7919)
    hammer = rng.normal(0.0, 1.0, sample_count).astype(np.float32)
    hammer *= np.exp(-time / 0.012).astype(np.float32)
    hammer *= 0.018

    envelope = _piano_envelope(time, note_length)
    note_audio = (tone * envelope) + hammer

    # Lower notes naturally need a bit less level so they do not dominate.
    gain = float(np.interp(midi_note, [48, 72, 84], [0.20, 0.17, 0.13]))
    return (note_audio * gain).astype(np.float32)


def _add_light_reverb(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Add a light room sound so the preview feels less dry and synthetic."""
    if len(audio) == 0:
        return audio

    wet = audio.astype(np.float32).copy()
    delays = [0.045, 0.082, 0.128]
    gains = [0.18, 0.10, 0.06]
    for delay_seconds, gain in zip(delays, gains):
        delay_samples = int(sample_rate * delay_seconds)
        if delay_samples <= 0 or delay_samples >= len(wet):
            continue
        wet[delay_samples:] += audio[:-delay_samples] * gain
    return wet.astype(np.float32)


def synthesize_melody(notes: Sequence[int | None], mood: str, sample_rate: int = 44100) -> Tuple[int, np.ndarray]:
    """Render the symbolic melody as a piano-like WAV preview.

    The app still exports a real MIDI file, but Gradio needs a WAV file for easy
    browser playback. This function creates a lightweight piano-style sound
    without requiring a large external soundfont.
    """
    tempo = MOODS[mood].tempo
    seconds_per_step = 60.0 / tempo / 2.0
    step_samples = max(1, int(sample_rate * seconds_per_step))
    tail_seconds = 0.42
    note_length = seconds_per_step + tail_seconds
    total_samples = (len(notes) * step_samples) + int(sample_rate * tail_seconds) + 1
    full_audio = np.zeros(total_samples, dtype=np.float32)

    for index, note in enumerate(notes):
        if note is None:
            continue

        note_audio = _piano_note(int(note), note_length, sample_rate)
        start = index * step_samples
        end = min(start + len(note_audio), len(full_audio))
        full_audio[start:end] += note_audio[: end - start]

    full_audio = _add_light_reverb(full_audio, sample_rate)

    # Normalize once at the end. This keeps loud melodies from clipping while
    # preserving the differences between quiet and busy passages.
    peak = float(np.max(np.abs(full_audio))) if len(full_audio) else 0.0
    if peak > 0:
        full_audio = (full_audio / peak * 0.86).astype(np.float32)
    return sample_rate, full_audio


def save_wav(path: str | Path, sample_rate: int, audio: np.ndarray) -> str:
    """Save a numpy audio array as a browser-friendly WAV file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(audio, -1.0, 1.0)
    pcm = (clipped * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())
    return str(path)


def _var_len(value: int) -> bytes:
    """Encode a MIDI variable-length integer."""
    buffer = value & 0x7F
    value >>= 7
    bytes_out = []
    while value:
        bytes_out.insert(0, (buffer | 0x80) & 0xFF)
        buffer = value & 0x7F
        value >>= 7
    bytes_out.insert(0, buffer & 0xFF)
    return bytes(bytes_out)


def _midi_event(delta: int, data: Iterable[int]) -> bytes:
    """Pack a MIDI event with a delta time."""
    return _var_len(delta) + bytes(data)


def save_midi(path: str | Path, notes: Sequence[int | None], mood: str) -> str:
    """Save the generated melody as a standard MIDI file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    ticks_per_quarter = 480
    ticks_per_step = ticks_per_quarter // 2
    tempo = MOODS[mood].tempo
    microseconds_per_quarter = int(60_000_000 / tempo)

    track = bytearray()
    track += _midi_event(0, [0xFF, 0x51, 0x03]) + microseconds_per_quarter.to_bytes(3, "big")
    track += _midi_event(0, [0xC0, 0])

    pending_delta = 0
    for note in notes:
        if note is None:
            pending_delta += ticks_per_step
            continue
        track += _midi_event(pending_delta, [0x90, int(note), 84])
        track += _midi_event(ticks_per_step, [0x80, int(note), 0])
        pending_delta = 0

    track += _midi_event(pending_delta, [0xFF, 0x2F, 0x00])
    header = b"MThd" + struct.pack(">IHHH", 6, 0, 1, ticks_per_quarter)
    body = b"MTrk" + struct.pack(">I", len(track)) + bytes(track)

    with open(path, "wb") as handle:
        handle.write(header + body)
    return str(path)
