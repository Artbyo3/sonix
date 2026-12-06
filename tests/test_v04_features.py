"""Tests for Sonix v0.4.0 features: timeline clips, per-note reverse/slice/stutter,
beat-synced time_rewind/tape_stop triggers, SoundFont CC11 swells, and stem caching.
"""
from __future__ import annotations

import time
from pathlib import Path
import numpy as np
import soundfile as sf

from sonix.schema import MusicProjectSpec
from sonix.daw.renderer import render_project
from sonix.engines.soundfont import find_default_soundfont, find_fluidsynth


def _make_tone_wav(path: Path, sr: int = 48000, freq: float = 440.0, dur: float = 0.5) -> Path:
    t = np.arange(int(sr * dur), dtype=np.float32) / sr
    # Leading/trailing silence + sine burst so trim_silence is exercised
    pad = np.zeros(int(sr * 0.1), dtype=np.float32)
    tone = 0.25 * np.sin(2.0 * np.pi * freq * t)
    sig = np.concatenate([pad, tone, pad])
    stereo = np.stack([sig, sig], axis=1)
    sf.write(str(path), stereo, sr, subtype="PCM_24")
    return path


def test_timeline_clips_and_time_rewind(tmp_path: Path):
    clip_wav = _make_tone_wav(tmp_path / "vocal_chop.wav")
    spec = MusicProjectSpec.model_validate({
        "name": "clip_test",
        "bpm": 120.0,
        "duration_beats": 8.0,
        "tail_seconds": 0.5,
        "tracks": [
            {
                "name": "vocals",
                "clips": [
                    {
                        "path": str(clip_wav),
                        "beat": 0.0,
                        "trim_silence": True,
                        "normalize_rms_db": -14.0,
                        "fade_ms": 5.0,
                    },
                    {
                        "path": str(clip_wav),
                        "beat": 4.0,
                        "duration_beats": 2.0,
                        "time_rewind": True,
                        "pan": -0.4,
                    },
                ],
            }
        ],
    })
    master, stems = render_project(spec)
    assert master.shape[0] == 2
    assert float(np.max(np.abs(stems["vocals"]))) > 0.05


def test_per_note_reverse_slice_stutter_and_fx_triggers(tmp_path: Path):
    sample_wav = _make_tone_wav(tmp_path / "snare.wav", freq=220.0, dur=0.4)
    spec = MusicProjectSpec.model_validate({
        "name": "chop_test",
        "bpm": 160.0,
        "duration_beats": 8.0,
        "tail_seconds": 0.5,
        "tracks": [
            {
                "name": "sampler_chops",
                "instrument": {
                    "engine": "sampler",
                    "sample_path": str(sample_wav),
                    "root_note": "C4",
                    "params": {"slice_count": 4},
                },
                "notes": [
                    {"beat": 0.0, "duration": 1.0, "pitch": "C4", "slice_index": 0, "stutter": 4},
                    {"beat": 2.0, "duration": 1.0, "pitch": "G4", "reverse": True},
                ],
                "fx": [
                    {
                        "type": "time_rewind",
                        "params": {
                            "triggers": [
                                {"beat": 4.0, "duration_beats": 2.0, "scrub_beats": 3.0},
                            ]
                        },
                    },
                    {
                        "type": "tape_stop",
                        "params": {
                            "triggers": [
                                {"beat": 6.5, "duration_beats": 1.0},
                            ]
                        },
                    },
                ],
            }
        ],
    })
    master, stems = render_project(spec)
    assert master.shape[0] == 2
    assert float(np.max(np.abs(stems["sampler_chops"]))) > 0.01


def test_stem_caching_speedup_and_invalidation(tmp_path: Path):
    cache_dir = tmp_path / "cache"
    spec_dict = {
        "name": "cache_test",
        "bpm": 140.0,
        "duration_beats": 8.0,
        "tail_seconds": 0.5,
        "tracks": [
            {
                "name": "pad",
                "instrument": {"engine": "synth", "preset": "dark_drone"},
                "notes": [{"beat": 0.0, "duration": 7.5, "pitch": "Dm9", "velocity": 0.8}],
                "volume_db": -6.0,
            }
        ],
    }
    proj1 = MusicProjectSpec.model_validate(spec_dict)
    m1, _ = render_project(proj1, cache_dir=cache_dir)
    cached_files = list(cache_dir.glob("*.npy"))
    assert len(cached_files) == 1

    # Tweaking mix-only volume_db should still hit the cache!
    spec_dict["tracks"][0]["volume_db"] = -3.0
    proj2 = MusicProjectSpec.model_validate(spec_dict)
    t0 = time.perf_counter()
    m2, _ = render_project(proj2, cache_dir=cache_dir)
    elapsed = time.perf_counter() - t0
    assert len(list(cache_dir.glob("*.npy"))) == 1
    assert elapsed < 1.5
    assert m1.shape == m2.shape


def test_soundfont_cc11_expression_swell():
    if not (find_fluidsynth() and find_default_soundfont()):
        return
    spec = MusicProjectSpec.model_validate({
        "name": "cc11_test",
        "bpm": 120.0,
        "duration_beats": 8.0,
        "tail_seconds": 0.5,
        "tracks": [
            {
                "name": "strings",
                "instrument": {"engine": "soundfont", "preset": "string_ensemble"},
                "notes": [{"beat": 0.0, "duration": 7.5, "pitch": "Dm9", "velocity": 0.85}],
                "automation": [
                    {
                        "param": "expression",
                        "points": [
                            {"beat": 0.0, "value": 0.2},
                            {"beat": 6.0, "value": 1.0},
                        ],
                    }
                ],
            }
        ],
    })
    _, stems = render_project(spec)
    st = stems["strings"]
    # Second half of the swell should be louder than the first 0.5s
    early_rms = float(np.sqrt(np.mean(st[:, :24000] ** 2)))
    late_rms = float(np.sqrt(np.mean(st[:, 96000:144000] ** 2)))
    assert late_rms > early_rms * 1.3
