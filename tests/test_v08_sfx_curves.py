"""Tests for Sonix v0.8.0 shared SFX physical curves, pulse_train, and engine_start."""
from __future__ import annotations

import numpy as np
from sonix.analysis.diagnostics import analyze_audio
from sonix.engines.sfx import _eval_curves, render_sfx_asset
from sonix.schema import (
    CurveBindingSpec,
    CurvePointSpec,
    CurveSpec,
    SfxAssetSpec,
    SfxLayerSpec,
)


def test_eval_curves_with_jitter_and_smoothing():
    rng = np.random.default_rng(7)
    curves = _eval_curves(
        {
            "rpm": CurveSpec(
                points=[CurvePointSpec(t=0.0, value=200.0), CurvePointSpec(t=1.0, value=1200.0)],
                jitter=0.05,
                jitter_hz=6.0,
                smooth_ms=10.0,
            )
        },
        total_samples=48000,
        sr=48000,
        rng=rng,
    )
    arr = curves["rpm"]
    assert len(arr) == 48000
    assert float(np.mean(arr[:2400])) < 350.0
    assert float(np.mean(arr[-4800:])) > 1000.0


def test_pulse_train_and_bound_sweeps():
    spec = SfxAssetSpec(
        name="turbine_spool",
        curves={
            "speed": CurveSpec(
                points=[
                    CurvePointSpec(t=0.0, value=10.0),
                    CurvePointSpec(t=0.8, value=55.0),
                    CurvePointSpec(t=1.5, value=30.0),
                ],
                jitter=0.02,
            ),
            "gate": [CurvePointSpec(t=0.0, value=0.2), CurvePointSpec(t=0.3, value=1.0), CurvePointSpec(t=1.5, value=0.8)],
        },
        layers=[
            SfxLayerSpec(
                name="pulses",
                kind="pulse_train",
                duration_sec=1.5,
                bind={
                    "rate_hz": CurveBindingSpec(curve="speed", scale=1.0),
                    "cutoff_hz": CurveBindingSpec(curve="speed", scale=20.0, offset=200.0),
                    "amp": CurveBindingSpec(curve="gate", scale=1.0),
                },
            ),
            SfxLayerSpec(
                name="whine",
                kind="tonal_sweep",
                duration_sec=1.5,
                gain_db=-10.0,
                bind={"freq_hz": CurveBindingSpec(curve="speed", scale=18.0, offset=120.0)},
            ),
        ],
    )
    audio = render_sfx_asset(spec)
    assert audio.shape[0] == 2
    assert float(np.max(np.abs(audio))) > 0.05


def test_engine_start_archetype_crank_flare_idle():
    spec = SfxAssetSpec(name="car_start", archetype="engine_start")
    audio = render_sfx_asset(spec)
    sr = spec.sample_rate
    assert audio.shape[0] == 2
    assert audio.shape[1] >= int(4.4 * sr)

    report = analyze_audio(audio, sr)
    assert report["clipped_samples"] == 0
    assert report["integrated_lufs"] is not None and report["integrated_lufs"] > -24.0
    assert report["stereo_correlation"] > 0.75

    crank_rms = float(np.sqrt(np.mean(audio[:, int(0.2 * sr):int(1.1 * sr)] ** 2)))
    flare_rms = float(np.sqrt(np.mean(audio[:, int(1.30 * sr):int(1.9 * sr)] ** 2)))
    idle_rms = float(np.sqrt(np.mean(audio[:, int(2.8 * sr):int(4.0 * sr)] ** 2)))
    assert crank_rms > 0.01
    assert flare_rms > idle_rms
    assert idle_rms > 0.01


def test_pulse_train_pipe_comb_and_v8_rev_blips():
    spec = SfxAssetSpec(
        name="v8_rev",
        archetype="engine_start",
        params={"cylinders": 8, "rev_blips": 2, "pipe_ms": 5.8},
    )
    audio = render_sfx_asset(spec)
    sr = spec.sample_rate
    assert audio.shape[1] >= int(7.0 * sr)
    report = analyze_audio(audio, sr)
    assert report["stereo_correlation"] > 0.75
    assert report["clipped_samples"] == 0


def test_cli_sfx_param_and_player(tmp_path):
    from types import SimpleNamespace
    from sonix.cli import _parse_cli_params, cmd_sfx

    parsed = _parse_cli_params(["cylinders=8", "rev_blips=1", "flare_rpm=2400.5", "flag=true", "tag=sport"])
    assert parsed == {"cylinders": 8, "rev_blips": 1, "flare_rpm": 2400.5, "flag": True, "tag": "sport"}

    out_wav = tmp_path / "car.wav"
    out_html = tmp_path / "car.html"
    args = SimpleNamespace(
        source="engine_start",
        output=str(out_wav),
        duration=2.5,
        variations=1,
        seed=42,
        param=["cylinders=4", "rev_blips=0"],
        player=str(out_html),
        analyze=True,
    )
    cmd_sfx(args)
    assert out_wav.exists() and out_wav.stat().st_size > 10000
    assert out_html.exists() and "Blob" in out_html.read_text(encoding="utf-8")
