"""Tests for Sonix v0.6.0 universal authoring-speed & auto-balance features:
  - Compact string shorthand (chords:, melody:, string phrases:) with rests, @vel, ~glide_ms, and '|' bars
  - PhrasePlacement octave/strum_ms/spread/gate overrides on string phrases
  - Automatic mastering spectral-balance guard (master.auto_balance / --auto-balance)
"""
from __future__ import annotations

import numpy as np
from sonix.analysis.diagnostics import analyze_audio
from sonix.daw.renderer import render_project
from sonix.fx.mastering import master_audio
from sonix.schema import MusicProjectSpec
from sonix.theory import parse_sequence_string


def test_parse_sequence_string_syntax():
    evs, total = parse_sequence_string(".:0.5 A4:0.75@0.9 | C5:1.25 F#2:1.5~55")
    assert abs(total - 4.0) < 1e-6
    assert len(evs) == 3
    assert evs[0]["beat"] == 0.5 and evs[0]["pitch"] == "A4" and evs[0]["velocity"] == 0.9
    assert evs[1]["beat"] == 1.25 and evs[1]["duration"] == 1.25
    assert evs[2]["beat"] == 2.5 and evs[2]["params"]["glide_ms"] == 55.0


def test_compact_chords_melody_and_string_phrases_render():
    spec = MusicProjectSpec.model_validate({
        "name": "shorthand_test",
        "bpm": 120.0,
        "duration_beats": 8.0,
        "tail_seconds": 0.4,
        "phrases": {
            "prog": "Am9:4 | Fmaj7:4",
        },
        "tracks": [
            {
                "name": "keys",
                "instrument": {"engine": "synth", "preset": "rhodes_ep"},
                "phrase_refs": [{"phrase": "prog", "beat": 0.0, "octave": 3, "strum_ms": 20.0, "spread": True}],
            },
            {
                "name": "lead",
                "instrument": {"engine": "synth", "preset": "pluck_synth"},
                "melody": ".:0.5 A4:0.5 C5:1 E5:2 | .:0.5 F4:0.5 A4:1 C5:2",
            },
            {
                "name": "pad",
                "instrument": {"engine": "synth", "preset": "warm_pad"},
                "chords": "Am7:4 | Fmaj7:4",
            },
        ],
    })
    master, stems = render_project(spec)
    assert master.shape[0] == 2
    for name in ("keys", "lead", "pad"):
        assert float(np.max(np.abs(stems[name]))) > 0.02


def test_auto_balance_tames_bass_heavy_mix():
    sr = 48000
    t = np.arange(sr * 2, dtype=np.float32) / sr
    # Mix with way too much 120 Hz bass + modest 1.2 kHz / 3.5 kHz harmonic content
    sig = (
        0.55 * np.sin(2.0 * np.pi * 120.0 * t)
        + 0.14 * np.sin(2.0 * np.pi * 900.0 * t)
        + 0.05 * np.sin(2.0 * np.pi * 3200.0 * t)
    )
    stereo = np.stack([sig, sig], axis=0).astype(np.float32)
    before = analyze_audio(master_audio(stereo, sr, target_lufs=-12.0, auto_balance=False), sr)
    after = analyze_audio(master_audio(stereo, sr, target_lufs=-12.0, auto_balance=True), sr)
    assert after["spectral_balance_pct"]["bass_60_250hz"] < before["spectral_balance_pct"]["bass_60_250hz"]
    assert after["spectral_balance_pct"]["upper_mid_2_4khz"] > before["spectral_balance_pct"]["upper_mid_2_4khz"]
