"""Tests for Sonix v0.9.0 field-report fixes (validation, presets, diagnostics, realism, sampler)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
import numpy as np
import soundfile as sf

from sonix.analysis.diagnostics import analyze_audio
from sonix.daw.renderer import render_project
from sonix.engines.drums import render_drum_hit
from sonix.engines.sampler import inspect_audio_file
from sonix.engines.synth import SYNTH_PARAM_SCHEMA, render_synth_note
from sonix.presets_registry import list_user_presets, load_user_preset, save_user_preset
from sonix.schema import (
    AudioClipSpec,
    FxUnitSpec,
    InstrumentLayerSpec,
    InstrumentSpec,
    MasterSpec,
    MusicProjectSpec,
    NoteEvent,
    TrackSpec,
)
from sonix.validation import validate_fx_chain, validate_music_project


def _write_test_wav(path: Path, dur_sec: float = 2.0, sr: int = 48000, invert_r: bool = False) -> Path:
    n = int(dur_sec * sr)
    t = np.arange(n, dtype=np.float64) / sr
    sig = 0.4 * np.sin(2.0 * np.pi * 220.0 * t)
    if invert_r:
        stereo = np.stack([sig, -sig], axis=1).astype(np.float32)
    else:
        stereo = np.stack([sig, sig], axis=1).astype(np.float32)
    sf.write(str(path), stereo, sr)
    return path


def test_validate_catches_clip_bounds_and_missing_files(tmp_path: Path):
    wav = _write_test_wav(tmp_path / "short.wav", dur_sec=1.0)
    proj_bad = MusicProjectSpec(
        name="bad_clip",
        bpm=120.0,
        tracks=[
            TrackSpec(
                name="vocals",
                instrument=InstrumentSpec(engine="sampler"),
                clips=[AudioClipSpec(path=str(wav), beat=0.0, start_sec=1.5, pitch_semitones=2.0)],
            )
        ],
    )
    errs, _ = validate_music_project(proj_bad, base_dir=tmp_path)
    assert errs
    msg = errs[0]
    assert "vocals" in msg and "clips[0]" in msg and "1.000s" in msg

    proj_ok = MusicProjectSpec(
        name="ok_clip",
        bpm=120.0,
        tracks=[
            TrackSpec(
                name="vocals",
                instrument=InstrumentSpec(engine="sampler"),
                clips=[AudioClipSpec(path=str(wav), beat=0.0, start_sec=0.2, end_sec=0.8)],
            )
        ],
    )
    errs_ok, source_files = validate_music_project(proj_ok, base_dir=tmp_path)
    assert not errs_ok
    assert len(source_files) == 1 and source_files[0]["duration_sec"] == 1.0


def test_validate_catches_fx_param_ranges():
    errs = validate_fx_chain(
        [
            FxUnitSpec(type="reverb", params={"width": 1.1}),
            FxUnitSpec(type="highpass", params={"cutoff_hz": 30000.0}),
            FxUnitSpec(type="bitcrush", params={"bit_depth": 0.5}),
            FxUnitSpec(type="nonexistent_fx", params={}),
        ],
        sample_rate=48000,
        context="tracks[0:lead]",
    )
    assert len(errs) == 4
    assert "width" in errs[0] and "[0, 1]" in errs[0]
    assert "cutoff_hz" in errs[1]
    assert "bit_depth" in errs[2]
    assert "nonexistent_fx" in errs[3]


def test_user_preset_persistence_and_render(tmp_path: Path):
    old_env = os.environ.get("SONIX_PRESETS_DIR")
    os.environ["SONIX_PRESETS_DIR"] = str(tmp_path / "presets")
    try:
        custom = InstrumentSpec(
            layers=[
                InstrumentLayerSpec(engine="synth", preset="pluck_synth", gain_db=0.0),
                InstrumentLayerSpec(engine="synth", preset="fm_bell", gain_db=-6.0, octave_shift=1),
            ]
        )
        dest = save_user_preset("bell_pluck", custom)
        assert dest.is_file()
        assert "bell_pluck" in list_user_presets()
        loaded = load_user_preset("bell_pluck")
        assert loaded is not None and len(loaded.layers) == 2

        proj = MusicProjectSpec(
            name="preset_test",
            bpm=120.0,
            duration_beats=4.0,
            tracks=[
                TrackSpec(
                    name="lead",
                    instrument=InstrumentSpec(engine="synth", preset="bell_pluck"),
                    notes=[NoteEvent(beat=0.0, duration=1.0, pitch="C4")],
                )
            ],
        )
        errs, _ = validate_music_project(proj)
        assert not errs
        audio, _ = render_project(proj)
        assert float(np.max(np.abs(audio))) > 0.05
    finally:
        if old_env is None:
            os.environ.pop("SONIX_PRESETS_DIR", None)
        else:
            os.environ["SONIX_PRESETS_DIR"] = old_env


def test_synth_param_schema_covers_all_modes():
    for mode in ("common", "subtractive", "fm", "physical", "modal", "additive"):
        assert mode in SYNTH_PARAM_SCHEMA
        assert len(SYNTH_PARAM_SCHEMA[mode]) >= 4


def test_diagnostics_dead_track_sections_profiles_and_polarity(tmp_path: Path):
    sr = 48000
    n = sr * 12
    t = np.arange(n, dtype=np.float64) / sr
    warm = (
        0.35 * np.sin(2.0 * np.pi * 220.0 * t)
        + 0.12 * np.sin(2.0 * np.pi * 440.0 * t)
        + 0.04 * np.sin(2.0 * np.pi * 2500.0 * t)
    ).astype(np.float32)
    stereo_warm = np.stack([warm, warm], axis=0)
    silent = np.zeros((2, n), dtype=np.float32)

    rep_full = analyze_audio(
        stereo_warm,
        sr,
        profile="full_mix",
        stems={"cello": stereo_warm, "ghost_track": silent},
        expected_active_tracks=["cello", "ghost_track"],
    )
    assert any(w.startswith("dead_track:") and "ghost_track" in w for w in rep_full["warnings"])
    assert any(w.startswith("dark_veiled_mix:") for w in rep_full["warnings"])
    assert len(rep_full["sections"]) == 3
    assert rep_full["tracks"]["ghost_track"]["is_silent"] is True
    assert rep_full["tracks"]["cello"]["is_silent"] is False

    rep_acoustic = analyze_audio(stereo_warm, sr, profile="acoustic")
    assert not any(w.startswith("dark_veiled_mix:") for w in rep_acoustic["warnings"])

    rep_sfx = analyze_audio(stereo_warm, sr, profile="sfx")
    assert not any(w.startswith("dark_veiled_mix:") for w in rep_sfx["warnings"])
    assert not any(w.startswith("flat_dynamics:") for w in rep_sfx["warnings"])

    inv_wav = _write_test_wav(tmp_path / "inverted.wav", dur_sec=1.5, invert_r=True)
    proj = MusicProjectSpec(
        name="polarity_check",
        bpm=120.0,
        tracks=[TrackSpec(name="cellos", instrument=InstrumentSpec(engine="sampler"), clips=[AudioClipSpec(path=str(inv_wav), beat=0.0)])],
    )
    errs, src_files = validate_music_project(proj, base_dir=tmp_path)
    assert not errs
    assert src_files[0]["polarity_inverted"] is True
    rep_pol = analyze_audio(stereo_warm, sr, profile="acoustic", source_files=src_files)
    assert any(w.startswith("source_polarity_inverted:") for w in rep_pol["warnings"])


def test_synth_imperfection_opt_in_and_determinism():
    a1 = render_synth_note(60, 0.5, 0.85, 48000, preset="flute_breath", rng=np.random.default_rng(1))
    a2 = render_synth_note(60, 0.5, 0.85, 48000, preset="flute_breath", rng=np.random.default_rng(1))
    assert np.allclose(a1, a2)

    b1 = render_synth_note(
        60, 0.6, 0.85, 48000, preset="flute_breath",
        params={"imperfection": 0.6}, rng=np.random.default_rng(10),
    )
    b2 = render_synth_note(
        60, 0.6, 0.85, 48000, preset="flute_breath",
        params={"imperfection": 0.6}, rng=np.random.default_rng(11),
    )
    assert b1.shape == b2.shape
    assert float(np.max(np.abs(b1 - b2))) > 1e-3


def test_sampler_inspect_and_tempo_warp(tmp_path: Path):
    sr = 48000
    n = sr * 2
    t = np.arange(n, dtype=np.float64) / sr
    pulse = np.zeros(n, dtype=np.float32)
    for beat_i in range(4):
        idx = int(beat_i * 0.5 * sr)
        sub_t = np.arange(int(0.2 * sr), dtype=np.float64) / sr
        pulse[idx:idx + len(sub_t)] += (0.5 * np.sin(2.0 * np.pi * 440.0 * sub_t) * np.exp(-sub_t / 0.05)).astype(np.float32)
    wav = tmp_path / "loop.wav"
    sf.write(str(wav), np.stack([pulse, pulse], axis=1), sr)

    info = inspect_audio_file(wav)
    assert info["sample_rate"] == sr
    assert info["channels"] == 2
    assert len(info["onsets_sec"]) >= 2
    assert len(info["phrases"]) >= 1
    assert info["estimated_key"] is not None

    proj = MusicProjectSpec(
        name="warp_test",
        bpm=120.0,
        duration_beats=4.0,
        tail_seconds=0.2,
        tracks=[
            TrackSpec(
                name="loop",
                instrument=InstrumentSpec(engine="sampler"),
                clips=[AudioClipSpec(path=str(wav), beat=0.0, duration_beats=2.0, tempo_warp=True, source_bpm=60.0)],
                fx=[],
            )
        ],
        master=MasterSpec(glue_compression=False, warmth=0.0),
    )
    _, stems = render_project(proj)
    assert float(np.max(np.abs(stems["loop"]))) > 0.05


def test_drum_micro_variation():
    h1 = render_drum_hit("snare", 0.85, 48000, kit="modern", rng=np.random.default_rng(1))
    h2 = render_drum_hit("snare", 0.85, 48000, kit="modern", rng=np.random.default_rng(2))
    assert h1.shape != h2.shape or float(np.max(np.abs(h1 - h2))) > 1e-4

    d1 = render_drum_hit("kick", 0.85, 48000, kit="808", params={"micro_variation": 0.0}, rng=np.random.default_rng(1))
    d2 = render_drum_hit("kick", 0.85, 48000, kit="808", params={"micro_variation": 0.0}, rng=np.random.default_rng(1))
    assert np.allclose(d1, d2)


def test_cli_validate_fails_cleanly_without_traceback(tmp_path: Path):
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text(
        "name: bad\nbpm: 120\ntracks:\n- name: t\n  instrument: {engine: synth, preset: warm_pad}\n  fx:\n  - {type: reverb, params: {width: 1.5}}\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [sys.executable, "-m", "sonix.cli", "validate", str(bad_yaml)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    payload = json.loads(proc.stdout)
    assert payload["ok"] is False
    assert any("width" in err for err in payload["errors"])
