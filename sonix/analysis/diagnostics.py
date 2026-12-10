"""Agent 'Ears': structured LUFS, True Peak, 7-band spectral balance, per-track energy, profiles, and mix warnings."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional
import numpy as np
import pyloudnorm as pyln

from ..engines.sampler import load_audio_stereo

SPECTRAL_BANDS = [
    ("sub_20_60hz", 20.0, 60.0),
    ("bass_60_250hz", 60.0, 250.0),
    ("low_mid_250_500hz", 250.0, 500.0),
    ("mid_500_2khz", 500.0, 2000.0),
    ("upper_mid_2_4khz", 2000.0, 4000.0),
    ("presence_4_6khz", 4000.0, 6000.0),
    ("brilliance_6_20khz", 6000.0, 20000.0),
]

DIAGNOSTIC_PROFILES: Dict[str, Dict[str, Any]] = {
    "full_mix": {
        "bass_max": 48.0,
        "low_mid_max": 38.0,
        "upper_mid_max": 28.0,
        "brilliance_max": 35.0,
        "presence_min": 2.0,
        "crest_min": 4.5,
        "lufs_min": -28.0,
        "check_contrast": True,
    },
    "acoustic": {
        "bass_max": 58.0,
        "low_mid_max": 46.0,
        "upper_mid_max": 32.0,
        "brilliance_max": 35.0,
        "presence_min": 0.4,
        "crest_min": 5.5,
        "lufs_min": -32.0,
        "check_contrast": True,
    },
    "sfx": {
        "bass_max": 99.0,
        "low_mid_max": 99.0,
        "upper_mid_max": 99.0,
        "brilliance_max": 99.0,
        "presence_min": 0.0,
        "crest_min": 2.0,
        "lufs_min": -45.0,
        "check_contrast": False,
    },
}


def _measure_lufs(audio: np.ndarray, sr: int) -> Optional[float]:
    if audio.shape[1] < int(0.45 * sr):
        return None
    meter = pyln.Meter(sr)
    val = float(meter.integrated_loudness(audio.T.astype(np.float64)))
    return round(val, 2) if np.isfinite(val) else None


def _analyze_stems(
    stems: Dict[str, np.ndarray],
    sr: int,
    expected_active: Optional[Iterable[str]],
    warnings: List[str],
) -> Dict[str, Dict[str, Any]]:
    expected_set = set(expected_active) if expected_active is not None else None
    track_stats: Dict[str, Dict[str, Any]] = {}
    for name, buf in stems.items():
        if name.startswith("bus_"):
            continue
        arr = np.stack([buf, buf], axis=0) if buf.ndim == 1 else buf
        pk = float(np.max(np.abs(arr)))
        rms = float(np.sqrt(np.mean(arr ** 2)))
        pk_db = round(20.0 * np.log10(pk + 1e-12), 2)
        rms_db = round(20.0 * np.log10(rms + 1e-12), 2)
        is_silent = bool(pk < 1e-4 or rms_db < -70.0)
        track_stats[name] = {
            "peak_dbfs": pk_db,
            "rms_dbfs": rms_db,
            "integrated_lufs": _measure_lufs(arr, sr),
            "is_silent": is_silent,
        }
        if is_silent and (expected_set is None or name in expected_set):
            warnings.append(f"dead_track: Track '{name}' rendered silence ({rms_db} dBFS RMS).")
    return track_stats


def analyze_audio(
    audio: np.ndarray,
    sr: int,
    profile: str = "full_mix",
    stems: Optional[Dict[str, np.ndarray]] = None,
    expected_active_tracks: Optional[Iterable[str]] = None,
    source_files: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Return structured technical & perceptual audio diagnostics for agent self-correction."""
    prof_key = profile if profile in DIAGNOSTIC_PROFILES else "full_mix"
    cfg = DIAGNOSTIC_PROFILES[prof_key]

    if audio.ndim == 1:
        audio = np.stack([audio, audio], axis=0)
    n = audio.shape[1]
    dur_sec = round(n / float(sr), 3)

    peak = float(np.max(np.abs(audio)))
    peak_db = round(20.0 * np.log10(peak + 1e-12), 2)
    rms = float(np.sqrt(np.mean(audio ** 2)))
    rms_db = round(20.0 * np.log10(rms + 1e-12), 2)
    crest_db = round(peak_db - rms_db, 2)
    clipped_samples = int(np.sum(np.abs(audio) >= 0.999))
    lufs = _measure_lufs(audio, sr)

    l, r = audio[0].astype(np.float64), audio[1].astype(np.float64)
    denom = (np.sqrt(np.sum(l * l)) * np.sqrt(np.sum(r * r))) + 1e-12
    phase_corr = round(float(np.sum(l * r) / denom), 3)
    mid_rms = float(np.sqrt(np.mean((0.5 * (l + r)) ** 2))) + 1e-12
    side_rms = float(np.sqrt(np.mean((0.5 * (l - r)) ** 2)))
    stereo_width_ratio = round(side_rms / mid_rms, 3)

    mono = 0.5 * (l + r)
    spec = np.abs(np.fft.rfft(mono)) ** 2
    freqs = np.fft.rfftfreq(len(mono), d=1.0 / sr)
    total_energy = float(np.sum(spec)) + 1e-12

    bands_pct: Dict[str, float] = {}
    for name, lo, hi in SPECTRAL_BANDS:
        mask = (freqs >= lo) & (freqs < hi)
        e = float(np.sum(spec[mask]))
        bands_pct[name] = round(100.0 * e / total_energy, 2)

    warnings: List[str] = []
    if peak < 1e-4:
        warnings.append("silent_output: Audio is essentially silent.")
    if clipped_samples > 10:
        warnings.append(f"clipping_detected: {clipped_samples} samples at/above 0 dBFS.")
    if phase_corr < 0.15:
        warnings.append(f"phase_cancellation_risk: Stereo correlation is low ({phase_corr}); check wide stereo FX.")
    if lufs is not None and lufs < float(cfg["lufs_min"]):
        warnings.append(f"too_quiet: Integrated loudness is {lufs} LUFS.")
    if crest_db < float(cfg["crest_min"]) and peak > 0.1:
        warnings.append(f"over_compressed: Crest factor is very low ({crest_db} dB); dynamics may feel squashed.")
    if bands_pct["bass_60_250hz"] > float(cfg["bass_max"]):
        warnings.append(
            f"bass_heavy: Heavy energy in 60-250 Hz ({bands_pct['bass_60_250hz']}%); "
            "highpass pads/chords at 140-220 Hz or lower bass/kick."
        )
    if bands_pct["low_mid_250_500hz"] > float(cfg["low_mid_max"]):
        warnings.append("muddy_low_mids: Heavy energy in 250-500 Hz; consider a -2 to -4 dB peak_eq cut.")
    if bands_pct["upper_mid_2_4khz"] > float(cfg["upper_mid_max"]):
        warnings.append("harsh_upper_mids: Strong 2-4 kHz energy; consider taming harshness with EQ or lowpass.")
    if bands_pct["brilliance_6_20khz"] > float(cfg["brilliance_max"]):
        warnings.append(
            f"harsh_high_end: Heavy energy above 6 kHz ({bands_pct['brilliance_6_20khz']}%); "
            "tame hi-hat/cymbal brightness or apply a gentle high-shelf/lowpass."
        )
    presence_total = round(bands_pct["upper_mid_2_4khz"] + bands_pct["presence_4_6khz"], 2)
    if presence_total < float(cfg["presence_min"]) and peak > 0.1:
        warnings.append(
            f"dark_veiled_mix: Very low 2-6 kHz presence ({presence_total}%); "
            "open lowpass filters, lift hats/leads, or boost 3 kHz."
        )

    sections: List[Dict[str, Any]] = []
    win_n = int(4.0 * sr)
    if n >= win_n:
        n_wins = n // win_n
        for wi in range(n_wins):
            seg = mono[wi * win_n : (wi + 1) * win_n]
            w_rms = float(np.sqrt(np.mean(seg ** 2))) + 1e-12
            w_rms_db = round(20.0 * float(np.log10(w_rms)), 2)
            sections.append({
                "start_sec": round(float(wi * win_n) / sr, 2),
                "end_sec": round(float((wi + 1) * win_n) / sr, 2),
                "rms_dbfs": w_rms_db,
                "is_silent": bool(w_rms_db < -70.0),
            })

    section_contrast_db = 0.0
    repetition_score = 0.0
    if cfg["check_contrast"] and n >= win_n * 3 and peak > 0.05:
        n_wins = n // win_n
        win_rms_db: List[float] = []
        win_specs: List[np.ndarray] = []
        for wi in range(n_wins):
            seg = mono[wi * win_n : (wi + 1) * win_n]
            w_rms = float(np.sqrt(np.mean(seg ** 2))) + 1e-9
            if w_rms > 1e-4:
                win_rms_db.append(20.0 * float(np.log10(w_rms)))
                w_mag = np.abs(np.fft.rfft(seg))
                bins = np.array_split(w_mag[: min(len(w_mag), 4096)], 32)
                fp = np.array([float(np.mean(b)) for b in bins], dtype=np.float64)
                fp /= float(np.linalg.norm(fp)) + 1e-12
                win_specs.append(fp)
        if len(win_rms_db) >= 3:
            section_contrast_db = round(float(max(win_rms_db) - min(win_rms_db)), 2)
            if section_contrast_db < 2.2:
                warnings.append(
                    f"flat_dynamics: Section energy barely changes ({section_contrast_db} dB contrast); "
                    "add intro/breakdown contrast or track dropouts."
                )
        if len(win_specs) >= 4:
            sims = [float(np.dot(win_specs[i], win_specs[i + 1])) for i in range(len(win_specs) - 1)]
            repetition_score = round(float(np.mean(sims)), 3)
            if repetition_score > 0.985 and section_contrast_db < 4.0:
                warnings.append(
                    f"repetitive_structure: Very high bar-to-bar similarity ({repetition_score}); "
                    "add drum variation/fill_every_bars, counter-melody, or section changes."
                )

    if source_files:
        for sf_info in source_files:
            if sf_info.get("polarity_inverted"):
                warnings.append(
                    f"source_polarity_inverted: '{sf_info.get('file')}' has inverted L/R polarity "
                    f"(corr {sf_info.get('channel_correlation')}); mix phase issue originates in source file."
                )

    report: Dict[str, Any] = {
        "profile": prof_key,
        "duration_sec": dur_sec,
        "sample_rate": sr,
        "integrated_lufs": lufs,
        "peak_dbfs": peak_db,
        "rms_dbfs": rms_db,
        "crest_factor_db": crest_db,
        "clipped_samples": clipped_samples,
        "stereo_correlation": phase_corr,
        "stereo_width_ratio": stereo_width_ratio,
        "section_contrast_db": section_contrast_db,
        "repetition_score": repetition_score,
        "spectral_balance_pct": bands_pct,
        "sections": sections,
        "warnings": warnings,
        "status": "ok" if not warnings else "needs_attention",
    }

    if stems is not None:
        report["tracks"] = _analyze_stems(stems, sr, expected_active_tracks, warnings)
        report["status"] = "ok" if not warnings else "needs_attention"

    if source_files is not None:
        report["source_files"] = source_files

    return report


def analyze_file(path: str | Path, target_sr: int = 48000, profile: str = "full_mix") -> Dict[str, Any]:
    """Load an audio file and return its structured diagnostics."""
    audio = load_audio_stereo(path, target_sr)
    report = analyze_audio(audio, target_sr, profile=profile)
    report["file"] = str(Path(path).resolve())
    return report
