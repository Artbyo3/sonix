"""Tests for Sonix v0.10.0 DSP & audio quality upgrades."""
from __future__ import annotations

import numpy as np
from sonix.daw.renderer import render_project
from sonix.engines.drums import render_drum_hit
from sonix.engines.soundfont import find_default_soundfont, find_fluidsynth
from sonix.engines.synth import _dynamic_lowpass, render_synth_note
from sonix.fx.mastering import master_audio
from sonix.fx.rack import _apply_amp_sim, _apply_shimmer_reverb
from sonix.schema import MusicProjectSpec


def test_shimmer_reverb_time_alignment():
    sr = 48000
    n = int(4.0 * sr)
    audio = np.zeros((2, n), dtype=np.float32)
    imp_idx = int(2.0 * sr)
    t_tone = np.arange(int(0.15 * sr), dtype=np.float64) / sr
    tone = (0.7 * np.sin(2.0 * np.pi * 440.0 * t_tone) * np.exp(-t_tone / 0.04)).astype(np.float32)
    audio[0, imp_idx : imp_idx + len(tone)] = tone
    audio[1, imp_idx : imp_idx + len(tone)] = tone

    out = _apply_shimmer_reverb(audio, sr, decay_sec=2.0, shimmer=0.6, mix=1.0)
    assert out.shape == audio.shape
    pre_energy = float(np.max(np.abs(out[:, : int(1.95 * sr)])))
    post_energy = float(np.max(np.abs(out[:, int(2.05 * sr) : int(3.5 * sr)])))
    assert pre_energy < 1e-5, f"Shimmer leaked before impulse: {pre_energy}"
    assert post_energy > 1e-3, f"Shimmer tail missing after impulse: {post_energy}"


def test_portamento_glide_synth_and_soundfont():
    spec_glided = MusicProjectSpec.model_validate({
        "name": "glide_on",
        "bpm": 120.0,
        "duration_beats": 2.0,
        "tail_seconds": 0.2,
        "tracks": [{
            "name": "lead",
            "instrument": {"engine": "synth", "preset": "analog_lead"},
            "melody": "C4:1 C5:1~180",
        }],
    })
    spec_flat = MusicProjectSpec.model_validate({
        "name": "glide_off",
        "bpm": 120.0,
        "duration_beats": 2.0,
        "tail_seconds": 0.2,
        "tracks": [{
            "name": "lead",
            "instrument": {"engine": "synth", "preset": "analog_lead"},
            "melody": "C4:1 C5:1",
        }],
    })
    _, stems_on = render_project(spec_glided)
    _, stems_off = render_project(spec_flat)
    sr = 48000
    seg_on = stems_on["lead"][:, int(0.51 * sr) : int(0.68 * sr)]
    seg_off = stems_off["lead"][:, int(0.51 * sr) : int(0.68 * sr)]
    diff = float(np.sqrt(np.mean((seg_on - seg_off) ** 2)))
    assert diff > 0.01

    if find_fluidsynth() and find_default_soundfont():
        sf_spec = MusicProjectSpec.model_validate({
            "name": "sf_glide",
            "bpm": 120.0,
            "duration_beats": 2.0,
            "tail_seconds": 0.2,
            "tracks": [{
                "name": "sax",
                "instrument": {"engine": "soundfont", "preset": "alto_sax"},
                "auto_expression": True,
                "melody": "C4:1 D4:1~120",
            }],
        })
        m_sf, _ = render_project(sf_spec)
        assert float(np.max(np.abs(m_sf))) > 0.01


def test_highpass_hz_automation():
    spec = MusicProjectSpec.model_validate({
        "name": "hp_auto_test",
        "bpm": 120.0,
        "duration_beats": 4.0,
        "tail_seconds": 0.1,
        "tracks": [{
            "name": "sub",
            "instrument": {
                "engine": "synth",
                "params": {
                    "mode": "subtractive",
                    "wave": "sine",
                    "unison": 1,
                    "sub_mix": 0.0,
                    "cutoff_hz": 12000.0,
                    "filter_env_hz": 0.0,
                    "attack": 0.01,
                    "sustain": 1.0,
                },
            },
            "melody": "E2:4@0.9",
            "automation": [{
                "param": "highpass_hz",
                "points": [
                    {"beat": 0.0, "value": 40.0},
                    {"beat": 1.5, "value": 40.0},
                    {"beat": 3.5, "value": 1200.0},
                ],
            }],
        }],
    })
    _, stems = render_project(spec)
    sr = 48000
    buf = stems["sub"]
    early_rms = float(np.sqrt(np.mean(buf[:, int(0.15 * sr) : int(0.45 * sr)] ** 2)))
    late_rms = float(np.sqrt(np.mean(buf[:, int(1.65 * sr) : int(1.95 * sr)] ** 2)))
    assert early_rms > 0.05
    assert late_rms < early_rms * 0.2


def test_dynamic_lowpass_24db_smooth_sweep():
    sr = 48000
    n = sr
    t = np.arange(n, dtype=np.float64) / sr
    hi = (0.3 * np.sin(2.0 * np.pi * 6000.0 * t)).astype(np.float32)
    stereo = np.stack([hi, hi], axis=0)

    c12 = np.full(n, 1500.0, dtype=np.float32)
    c24 = np.full(n, 1500.0, dtype=np.float32)
    out12 = _dynamic_lowpass(stereo, sr, c12, resonance=0.1, drive=1.0, slope=12)
    out24 = _dynamic_lowpass(stereo, sr, c24, resonance=0.1, drive=1.0, slope=24)
    rms12 = float(np.sqrt(np.mean(out12[:, int(0.1 * sr) :] ** 2)))
    rms24 = float(np.sqrt(np.mean(out24[:, int(0.1 * sr) :] ** 2)))
    assert rms24 < rms12 * 0.5

    sweep = np.linspace(400.0, 9000.0, n, dtype=np.float32)
    swept = _dynamic_lowpass(stereo, sr, sweep, resonance=0.25, drive=1.2, slope=24)
    max_diff = float(np.max(np.abs(np.diff(swept, axis=1))))
    assert np.isfinite(swept).all()
    assert max_diff < 0.45


def test_physical_pluck_c6_tuning_accuracy():
    sr = 48000
    rng = np.random.default_rng(7)
    audio = render_synth_note(84, 0.8, 0.9, sr, preset="acoustic_guitar", rng=rng)
    mono = 0.5 * (audio[0] + audio[1])
    tail = mono[int(0.05 * sr) :]
    spec = np.abs(np.fft.rfft(tail))
    freqs = np.fft.rfftfreq(len(tail), d=1.0 / sr)
    band = (freqs > 800.0) & (freqs < 1300.0)
    fund_hz = float(freqs[band][int(np.argmax(spec[band]))])
    err_pct = abs(fund_hz - 1046.502) / 1046.502 * 100.0
    assert err_pct < 1.5, f"C6 pluck fundamental off: {fund_hz:.2f} Hz ({err_pct:.2f}%)"


def test_drums_multivelocity_and_bandlimited_hats_and_amp_cab():
    sr = 48000
    rng = np.random.default_rng(11)
    hat = render_drum_hit("hihat_closed", 0.9, sr, kit="modern", rng=rng)
    assert hat.shape[0] == 2 and np.isfinite(hat).all()
    assert float(np.max(np.abs(hat))) > 0.05

    if find_fluidsynth() and find_default_soundfont():
        soft = render_drum_hit("snare", 0.28, sr, kit="acoustic", rng=np.random.default_rng(1))
        loud = render_drum_hit("snare", 0.98, sr, kit="acoustic", rng=np.random.default_rng(1))
        assert float(np.max(np.abs(loud))) > float(np.max(np.abs(soft))) * 2.0

    t = np.arange(sr // 2, dtype=np.float64) / sr
    gtr = (0.4 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    amped = _apply_amp_sim(np.stack([gtr, gtr], axis=0), sr, drive=0.65, cabinet="marshall", mix=1.0)
    assert amped.shape == (2, sr // 2) and np.isfinite(amped).all()


def test_master_lookahead_limiter_ceiling():
    import pyloudnorm as pyln

    sr = 48000
    n = sr
    t = np.arange(n, dtype=np.float64) / sr
    loud = (1.8 * np.sin(2.0 * np.pi * 110.0 * t)).astype(np.float32)
    mastered = master_audio(np.stack([loud, loud], axis=0), sr, target_lufs=-6.0, true_peak_db=-1.0)
    peak_db = 20.0 * np.log10(float(np.max(np.abs(mastered))) + 1e-12)
    assert peak_db <= -0.85, f"Master peak exceeded ceiling: {peak_db:.2f} dBFS"

    env = np.where((t % 0.5) < 0.04, 1.0, 0.25)
    dynamic = (0.6 * env * np.sin(2.0 * np.pi * 110.0 * t)).astype(np.float32)
    dyn_mastered = master_audio(
        np.stack([dynamic, dynamic], axis=0), sr, target_lufs=-11.0, true_peak_db=-1.0
    )
    dyn_peak_db = 20.0 * np.log10(float(np.max(np.abs(dyn_mastered))) + 1e-12)
    dyn_lufs = float(pyln.Meter(sr).integrated_loudness(dyn_mastered.T.astype(np.float64)))
    assert dyn_peak_db <= -0.85, f"Dynamic master peak exceeded ceiling: {dyn_peak_db:.2f} dBFS"
    assert abs(dyn_lufs - (-11.0)) <= 1.0, f"Master LUFS drifted from -11.0: {dyn_lufs:.2f}"
