"""Tests for Sonix v0.7.0 Infinite Timbre & Anti-Repetition features:
  - Native multi-engine instrument layering (instrument.layers)
  - Physical modal resonator presets (handpan, crystal_bowl, kalimba_modal)
  - Character & tone-sculpting FX (amp_sim, tape_wobble, formant_filter, shimmer_reverb)
  - Anti-repetition drums (variation, fill_every_bars), track dropouts, auto_expression
  - Musical variety diagnostics (section_contrast_db, repetition_score)
"""
from __future__ import annotations

import numpy as np
from sonix.analysis.diagnostics import analyze_audio
from sonix.daw.renderer import render_project
from sonix.schema import MusicProjectSpec


def test_instrument_layers_modal_and_tone_fx():
    spec = MusicProjectSpec.model_validate({
        "name": "v07_timbre_test",
        "bpm": 110.0,
        "duration_beats": 8.0,
        "tail_seconds": 0.5,
        "tracks": [
            {
                "name": "hybrid_keys",
                "instrument": {
                    "layers": [
                        {"engine": "synth", "preset": "handpan", "gain_db": 0.0, "pan": -0.2},
                        {"engine": "synth", "preset": "wavetable_pad", "gain_db": -6.0, "pan": 0.2, "detune_cents": 8.0},
                    ]
                },
                "chords": "Dm9:4 | Am9:4",
                "fx": [
                    {"type": "tape_wobble", "params": {"wow_depth": 0.3, "flutter_depth": 0.15}},
                    {"type": "shimmer_reverb", "params": {"decay_sec": 2.0, "shimmer": 0.5, "mix": 0.3}},
                ],
            },
            {
                "name": "amped_pluck",
                "instrument": {"engine": "synth", "preset": "electric_plucked"},
                "melody": "D4:1 F4:1 A4:1 C5:1 | A4:1 G4:1 F4:1 E4:1",
                "fx": [
                    {"type": "amp_sim", "params": {"drive": 0.65, "cabinet": "marshall"}},
                    {"type": "formant_filter", "params": {"vowel": "o", "mix": 0.4}},
                ],
            },
        ],
    })
    master, stems = render_project(spec)
    assert master.shape[0] == 2
    assert float(np.max(np.abs(stems["hybrid_keys"]))) > 0.03
    assert float(np.max(np.abs(stems["amped_pluck"]))) > 0.03


def test_drum_variation_fills_dropouts_and_variety_diagnostics():
    spec = MusicProjectSpec.model_validate({
        "name": "v07_groove_test",
        "bpm": 120.0,
        "duration_beats": 16.0,
        "tail_seconds": 0.4,
        "tracks": [
            {
                "name": "drums",
                "instrument": {"engine": "drums", "preset": "808"},
                "dropouts": [[6.0, 8.0]],
                "patterns": [
                    {"drum": "kick", "pattern": "X...X...X...X...", "start_beat": 0.0, "repeat": 4, "variation": 0.35},
                    {"drum": "snare", "pattern": "....X.......X...", "start_beat": 0.0, "repeat": 4, "variation": 0.4, "fill_every_bars": 2},
                ],
            }
        ],
    })
    master, stems = render_project(spec)
    # Verify dropout window [6.0, 8.0] beats (= 3.0s to 4.0s @ 120 BPM) is silent on drums
    sr = 48000
    drop_slice = stems["drums"][:, int(3.05 * sr) : int(3.95 * sr)]
    assert float(np.max(np.abs(drop_slice))) < 1e-4

    # Verify variety diagnostics fields exist on a 16-second signal
    t = np.arange(sr * 16, dtype=np.float32) / sr
    flat_sig = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
    report = analyze_audio(np.stack([flat_sig, flat_sig], axis=0), sr)
    assert "section_contrast_db" in report
    assert "repetition_score" in report
    assert "flat_dynamics" in " ".join(report["warnings"])
