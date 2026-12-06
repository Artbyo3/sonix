"""Tests for Sonix v0.5.0 universal features:
  - Reusable project.phrases & track.phrase_refs (with repeat, transpose, velocity_scale)
  - Tempo automation curves (project.tempo_map ritardando/accelerando)
  - Wavetable morphing oscillator & tempo-synced LFO modulation (neuro_wobble, wavetable_pad)
  - 3-band Multiband OTT compressor FX (type: ott)
  - Real acoustic-backed breakbeat drum kit
"""
from __future__ import annotations

import numpy as np
from sonix.schema import MusicProjectSpec
from sonix.daw.renderer import render_project
from sonix.theory import beat_to_sec


def test_tempo_map_ritardando_math_and_render():
    # 120 BPM for 4 beats = 2.0s; slowing 120 -> 60 BPM over 4 beats takes > 2.0s
    from sonix.schema import AutomationPoint
    tmap = [AutomationPoint(beat=0, value=120.0), AutomationPoint(beat=4, value=120.0), AutomationPoint(beat=8, value=60.0)]
    t4 = beat_to_sec(4.0, 120.0, tmap)
    t8 = beat_to_sec(8.0, 120.0, tmap)
    assert abs(t4 - 2.0) < 1e-4
    assert t8 > 4.5  # exact: 2.0 + 4*60*ln(2)/60 = 4.7726s

    spec = MusicProjectSpec.model_validate({
        "name": "rit_test",
        "bpm": 120.0,
        "tempo_map": [{"beat": 0, "value": 120}, {"beat": 4, "value": 120}, {"beat": 8, "value": 60}],
        "duration_beats": 8.0,
        "tail_seconds": 0.5,
        "tracks": [
            {
                "name": "piano",
                "instrument": {"engine": "synth", "preset": "pluck_synth"},
                "notes": [{"beat": float(i), "duration": 0.8, "pitch": "A4", "velocity": 0.8} for i in range(8)],
            }
        ],
    })
    master, _ = render_project(spec)
    assert master.shape[1] > int(5.0 * 48000)


def test_reusable_phrases_and_transpose():
    spec = MusicProjectSpec.model_validate({
        "name": "phrase_test",
        "bpm": 140.0,
        "duration_beats": 16.0,
        "tail_seconds": 0.5,
        "phrases": {
            "hook": [
                {"beat": 0.0, "duration": 1.0, "pitch": "D4", "velocity": 0.8},
                {"beat": 2.0, "duration": 1.5, "pitch": "F4", "velocity": 0.85},
            ]
        },
        "tracks": [
            {
                "name": "lead",
                "instrument": {"engine": "synth", "preset": "wavetable_pad"},
                "phrase_refs": [
                    {"phrase": "hook", "beat": 0.0, "repeat": 2, "length_beats": 4.0},
                    {"phrase": "hook", "beat": 8.0, "repeat": 2, "length_beats": 4.0, "transpose": 5, "velocity_scale": 1.1},
                ],
            }
        ],
    })
    master, stems = render_project(spec)
    assert master.shape[0] == 2
    assert float(np.max(np.abs(stems["lead"]))) > 0.05


def test_wavetable_lfo_ott_and_breakbeat_kit():
    spec = MusicProjectSpec.model_validate({
        "name": "modern_edm_test",
        "bpm": 150.0,
        "duration_beats": 8.0,
        "tail_seconds": 0.5,
        "tracks": [
            {
                "name": "wobble",
                "instrument": {"engine": "synth", "preset": "neuro_wobble"},
                "notes": [{"beat": 0.0, "duration": 7.5, "pitch": "D2", "velocity": 0.9}],
                "fx": [{"type": "ott", "params": {"depth": 0.65, "upward_db": 6.0}}],
            },
            {
                "name": "drums",
                "instrument": {"engine": "drums", "preset": "breakbeat"},
                "patterns": [
                    {"drum": "kick", "pattern": "X.......X.......", "steps_per_beat": 4.0, "start_beat": 0.0, "repeat": 2},
                    {"drum": "snare", "pattern": "....X.......X...", "steps_per_beat": 4.0, "start_beat": 0.0, "repeat": 2},
                ],
            },
        ],
    })
    master, stems = render_project(spec)
    assert master.shape[0] == 2
    assert float(np.max(np.abs(stems["wobble"]))) > 0.05
    assert float(np.max(np.abs(stems["drums"]))) > 0.05


def test_808_cowbell_and_analyzer_spectral_warnings():
    from sonix.analysis.diagnostics import analyze_audio

    spec = MusicProjectSpec.model_validate({
        "name": "cowbell_test",
        "bpm": 134.0,
        "duration_beats": 4.0,
        "tail_seconds": 0.3,
        "tracks": [
            {
                "name": "cb",
                "instrument": {"engine": "synth", "preset": "808_cowbell"},
                "notes": [
                    {"beat": 0.0, "duration": 0.5, "pitch": "F#5", "velocity": 0.9},
                    {"beat": 1.0, "duration": 0.5, "pitch": "A5", "velocity": 0.9},
                ],
            }
        ],
    })
    master, stems = render_project(spec)
    assert float(np.max(np.abs(stems["cb"]))) > 0.05

    # Pure 120 Hz sine wave -> should trigger both bass_heavy and dark_veiled_mix
    sr = 48000
    t = np.arange(sr, dtype=np.float32) / sr
    sine_120 = 0.3 * np.sin(2.0 * np.pi * 120.0 * t)
    report = analyze_audio(np.stack([sine_120, sine_120], axis=0), sr)
    joined = " ".join(report["warnings"])
    assert "bass_heavy" in joined
    assert "dark_veiled_mix" in joined
    assert report["status"] == "needs_attention"


def test_preflight_soundfont_fails_fast_when_missing():
    from unittest.mock import patch
    from sonix.engines.soundfont import preflight_soundfont
    from sonix.schema import TrackSpec

    tr = TrackSpec.model_validate({
        "name": "piano",
        "instrument": {"engine": "soundfont", "preset": "grand_piano"},
        "notes": [{"beat": 0.0, "duration": 1.0, "pitch": "C4"}],
    })
    with patch("sonix.engines.soundfont.find_fluidsynth", return_value=None):
        try:
            preflight_soundfont([tr])
            assert False, "Expected RuntimeError when FluidSynth is missing"
        except RuntimeError as exc:
            assert "FluidSynth" in str(exc)
