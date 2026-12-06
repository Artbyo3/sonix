"""Broadcast-grade mastering chain: subsonic cleanup, bus glue, warmth, M/S width, LUFS & True-Peak limiting."""

from __future__ import annotations

from typing import List, Optional
import numpy as np
import pedalboard as pb
import pyloudnorm as pyln

from ..schema import FxUnitSpec
from .rack import apply_fx_chain, apply_stereo_width, _apply_tape_saturation


def _apply_auto_balance(audio: np.ndarray, sr: int) -> np.ndarray:
    """Gentle, universal mastering spectral-balance guard (prevents bass-heavy, boxy, or veiled mixes in 1 render)."""
    cur = audio
    for _ in range(2):
        mono = 0.5 * (cur[0].astype(np.float64) + cur[1].astype(np.float64))
        spec = np.abs(np.fft.rfft(mono)) ** 2
        freqs = np.fft.rfftfreq(len(mono), d=1.0 / sr)
        total = float(np.sum(spec)) + 1e-12

        def _pct(lo: float, hi: float) -> float:
            return 100.0 * float(np.sum(spec[(freqs >= lo) & (freqs < hi)])) / total

        bass_pct = _pct(60.0, 250.0)
        low_mid_pct = _pct(250.0, 500.0)
        upper_mid_pct = _pct(2000.0, 4000.0)
        pres_pct = upper_mid_pct + _pct(4000.0, 6000.0)

        filters = []
        if bass_pct > 44.0:
            cut_db = -min(5.5, (bass_pct - 40.0) * 0.30)
            filters.append(pb.PeakFilter(cutoff_frequency_hz=130.0, gain_db=cut_db, q=0.82))
        if low_mid_pct > 34.0:
            cut_db = -min(4.5, (low_mid_pct - 30.0) * 0.25)
            filters.append(pb.PeakFilter(cutoff_frequency_hz=340.0, gain_db=cut_db, q=1.0))
        if pres_pct < 2.8:
            boost_db = min(4.5, (3.4 - pres_pct) * 1.15)
            filters.append(pb.HighShelfFilter(cutoff_frequency_hz=2600.0, gain_db=boost_db))
        elif upper_mid_pct > 25.0:
            cut_db = -min(4.0, (upper_mid_pct - 23.0) * 0.25)
            filters.append(pb.PeakFilter(cutoff_frequency_hz=3000.0, gain_db=cut_db, q=1.1))

        if not filters:
            break
        cur = pb.Pedalboard(filters)(cur, sr)
    return cur.astype(np.float32)


def master_audio(
    audio: np.ndarray,
    sr: int,
    target_lufs: float = -14.0,
    true_peak_db: float = -1.0,
    glue_compression: bool = True,
    warmth: float = 0.15,
    stereo_width: float = 1.05,
    extra_fx: Optional[List[FxUnitSpec]] = None,
    bpm: float = 120.0,
    auto_balance: bool = False,
) -> np.ndarray:
    """Apply studio mastering chain and ITU-R BS.1770-4 LUFS loudness normalization."""
    cur = np.ascontiguousarray(audio, dtype=np.float32)
    if np.max(np.abs(cur)) < 1e-7:
        return cur

    # 1. User-defined master FX (if any)
    if extra_fx:
        cur = apply_fx_chain(cur, sr, extra_fx, bpm=bpm)

    # 2. Subsonic rumble cleanup (28 Hz highpass) + optional auto-balance + gentle bus glue compression
    pre_chain = [pb.HighpassFilter(cutoff_frequency_hz=28.0)]
    if glue_compression:
        pre_chain.append(pb.Compressor(threshold_db=-16.0, ratio=2.0, attack_ms=25.0, release_ms=160.0))
    cur = pb.Pedalboard(pre_chain)(cur, sr)
    if auto_balance:
        cur = _apply_auto_balance(cur, sr)

    # 3. Analog harmonic warmth & Mid-Side stereo enhancement
    if warmth > 0.01:
        cur = _apply_tape_saturation(cur, drive=warmth * 0.45, mix=0.7)
    if abs(stereo_width - 1.0) > 1e-3:
        cur = apply_stereo_width(cur, width=stereo_width)

    # 4. ITU-R BS.1770-4 LUFS loudness measurement & normalization
    meter = pyln.Meter(sr)
    # pyloudnorm expects (N, C)
    if cur.shape[1] >= int(0.45 * sr):
        loudness = meter.integrated_loudness(cur.T.astype(np.float64))
    else:
        loudness = float("-inf")

    if np.isfinite(loudness) and loudness > -70.0:
        gain_db = float(np.clip(target_lufs - loudness, -48.0, 36.0))
        cur *= float(10.0 ** (gain_db / 20.0))
    else:
        # Short SFX (<400ms): RMS-based target fallback
        rms = float(np.sqrt(np.mean(cur ** 2))) + 1e-9
        target_rms = float(10.0 ** (target_lufs / 20.0))
        gain = float(np.clip(target_rms / rms, 0.05, 16.0))
        cur *= gain

    # 5. Transparent true-peak ceiling protection (without unintended auto-makeup gain)
    ceiling = float(10.0 ** (true_peak_db / 20.0))
    peak = float(np.max(np.abs(cur)))
    if peak > ceiling:
        # Soft-knee limiting above 85% of ceiling so transients stay musical, never clipped
        knee = ceiling * 0.85
        over = np.maximum(0.0, np.abs(cur) - knee)
        headroom = max(1e-6, ceiling - knee)
        limited_mag = np.where(
            np.abs(cur) > knee,
            knee + headroom * np.tanh(over / headroom),
            np.abs(cur),
        )
        cur = (np.sign(cur) * limited_mag).astype(np.float32)

    return cur.astype(np.float32)
