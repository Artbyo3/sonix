"""Studio FX rack powered by Spotify Pedalboard (C++) + custom studio DSP (Sidechain, M/S, Convolution, Ping-Pong, Tape)."""

from __future__ import annotations

from functools import lru_cache
from typing import List, Optional
import numpy as np
from scipy import signal
import pedalboard as pb

from ..schema import FxUnitSpec, SidechainSpec


def apply_stereo_width(audio: np.ndarray, width: float = 1.0) -> np.ndarray:
    """Mid-Side stereo width processing (0.0=mono, 1.0=unchanged, 1.5=wide)."""
    if abs(width - 1.0) < 1e-4:
        return audio
    mid = 0.5 * (audio[0] + audio[1])
    side = 0.5 * (audio[0] - audio[1]) * float(np.clip(width, 0.0, 2.5))
    return np.stack([mid + side, mid - side], axis=0).astype(np.float32)


def _apply_tape_saturation(audio: np.ndarray, drive: float = 0.3, mix: float = 1.0) -> np.ndarray:
    """Warm asymmetric tape/tube saturation with subtle even harmonics."""
    d = 1.0 + float(np.clip(drive, 0.0, 1.0)) * 4.5
    biased = audio * d + 0.08 * (d - 1.0)
    sat = np.tanh(biased) / np.tanh(d)
    sat -= np.mean(sat, axis=1, keepdims=True)
    m = float(np.clip(mix, 0.0, 1.0))
    return ((1.0 - m) * audio + m * sat).astype(np.float32)


def _apply_ping_pong_delay(
    audio: np.ndarray,
    sr: int,
    delay_ms: float = 375.0,
    feedback: float = 0.42,
    mix: float = 0.3,
    damping_hz: float = 4200.0,
) -> np.ndarray:
    """Stereo ping-pong delay with warm feedback lowpass damping."""
    delay_n = max(1, int(delay_ms * 0.001 * sr))
    fb = float(np.clip(feedback, 0.0, 0.88))
    m = float(np.clip(mix, 0.0, 1.0))
    n = audio.shape[1]

    b, a = signal.butter(1, np.clip(damping_hz / (sr * 0.5), 0.01, 0.95), btype="low")
    mono_in = 0.5 * (audio[0] + audio[1])

    wet_l = np.zeros(n, dtype=np.float32)
    wet_r = np.zeros(n, dtype=np.float32)
    cur = signal.lfilter(b, a, mono_in).astype(np.float32)

    tap = 1
    gain = 1.0
    while gain > 0.015 and tap * delay_n < n:
        shift = tap * delay_n
        chunk = cur[:n - shift] * gain
        if tap % 2 == 1:
            wet_l[shift:] += chunk
        else:
            wet_r[shift:] += chunk
        cur = signal.lfilter(b, a, cur).astype(np.float32)
        gain *= fb
        tap += 1

    out = np.stack([audio[0] + m * wet_l, audio[1] + m * wet_r], axis=0)
    return out.astype(np.float32)


@lru_cache(maxsize=16)
def _generate_procedural_ir(sr: int, style: str = "hall", decay_sec: float = 2.0, damping: float = 0.5) -> np.ndarray:
    """Synthesize a 3-band frequency-dependent stereo studio impulse response."""
    rng = np.random.default_rng(1337)
    st = style.lower().strip()
    n = max(int(0.2 * sr), int(decay_sec * sr))
    ir = np.zeros((2, n), dtype=np.float64)

    pre_delay_s = {"room": 0.004, "plate": 0.006, "hall": 0.016, "cathedral": 0.028}.get(st, 0.014)
    if st == "room":
        er_times = [0.004, 0.008, 0.012, 0.017, 0.023, 0.029, 0.036, 0.044]
    elif st == "plate":
        er_times = [0.002, 0.005, 0.009, 0.014, 0.020, 0.027, 0.036, 0.046, 0.058]
    elif st == "cathedral":
        er_times = [0.018, 0.027, 0.039, 0.052, 0.068, 0.086, 0.106, 0.128, 0.152, 0.178]
    else:
        er_times = [0.011, 0.018, 0.026, 0.035, 0.046, 0.058, 0.071, 0.086, 0.103, 0.121]

    pd_n = min(n - 1, max(0, int(pre_delay_s * sr)))
    for idx, et in enumerate(er_times):
        pos = min(n - 1, pd_n + int(et * sr))
        amp = 0.58 * (0.80 ** idx)
        ir[idx % 2, pos] += amp
        ir[(idx + 1) % 2, min(n - 1, pos + int(0.0018 * sr))] += amp * 0.62

    n_tail = max(1, n - pd_n)
    t_tail = np.arange(n_tail, dtype=np.float64) / sr
    tau = max(0.05, decay_sec / 6.0)
    damp = float(np.clip(damping, 0.0, 1.0))
    onset = 1.0 - np.exp(-t_tail / 0.018)
    env_lo = onset * np.exp(-t_tail / (tau * 1.15))
    env_mid = onset * np.exp(-t_tail / tau)
    env_hi = onset * np.exp(-t_tail / max(0.03, tau * max(0.25, 0.75 - 0.5 * damp)))

    nyq = sr * 0.5
    lo_cut = min(nyq * 0.85, 500.0)
    hi_cut = min(nyq * 0.92, 3500.0)
    sos_lo = signal.butter(2, lo_cut / nyq, btype="low", output="sos")
    sos_mid = signal.butter(2, [lo_cut / nyq, hi_cut / nyq], btype="band", output="sos")
    sos_hi = signal.butter(2, hi_cut / nyq, btype="high", output="sos")

    for ch in range(2):
        noise = rng.normal(0.0, 1.0, n_tail)
        tail = (
            signal.sosfilt(sos_lo, noise) * env_lo * 0.34
            + signal.sosfilt(sos_mid, noise) * env_mid * 0.42
            + signal.sosfilt(sos_hi, noise) * env_hi * 0.28
        )
        ir[ch, pd_n:] += tail

    g = 0.55
    for delay_ms in (5.1, 11.7):
        m = max(4, int(round(delay_ms * 0.001 * sr)))
        b_ap = np.zeros(m + 1, dtype=np.float64)
        b_ap[0] = -g
        b_ap[-1] = 1.0
        a_ap = np.zeros(m + 1, dtype=np.float64)
        a_ap[0] = 1.0
        a_ap[-1] = -g
        ir[0] = signal.lfilter(b_ap, a_ap, ir[0])
        ir[1] = signal.lfilter(b_ap, a_ap, ir[1])

    energy = np.sqrt(0.5 * (np.sum(ir[0] ** 2) + np.sum(ir[1] ** 2))) + 1e-9
    return (ir / energy * 0.75).astype(np.float32)


def _apply_convolution_reverb(
    audio: np.ndarray,
    sr: int,
    ir_path: Optional[str] = None,
    style: str = "hall",
    decay_sec: float = 2.0,
    damping: float = 0.5,
    mix: float = 0.25,
) -> np.ndarray:
    """Convolution reverb using custom WAV IR or procedural studio IR."""
    if ir_path:
        from ..engines.sampler import load_audio_stereo
        ir = load_audio_stereo(ir_path, sr)
    else:
        ir = _generate_procedural_ir(sr, style=style, decay_sec=decay_sec, damping=damping)

    wet_l = signal.fftconvolve(audio[0], ir[0], mode="full")[:audio.shape[1]]
    wet_r = signal.fftconvolve(audio[1], ir[1], mode="full")[:audio.shape[1]]
    m = float(np.clip(mix, 0.0, 1.0))
    return np.stack(
        [(1.0 - m) * audio[0] + m * wet_l, (1.0 - m) * audio[1] + m * wet_r],
        axis=0,
    ).astype(np.float32)


def apply_sidechain(
    target: np.ndarray,
    trigger: np.ndarray,
    sr: int,
    spec: SidechainSpec,
) -> np.ndarray:
    """Envelope-following sidechain ducking (e.g., kick pumping bass/pads)."""
    n = min(target.shape[1], trigger.shape[1])
    trig_mono = np.max(np.abs(trigger[:, :n]), axis=0).astype(np.float64)

    att_coeff = np.exp(-1.0 / max(1.0, spec.attack_ms * 0.001 * sr))
    rel_coeff = np.exp(-1.0 / max(1.0, spec.release_ms * 0.001 * sr))
    hop = 64
    n_blocks = (n + hop - 1) // hop
    env_blk = np.zeros(n_blocks, dtype=np.float64)
    att_b = att_coeff ** hop
    rel_b = rel_coeff ** hop
    cur = 0.0
    for i in range(n_blocks):
        peak = float(np.max(trig_mono[i * hop:min(n, (i + 1) * hop)]))
        if peak > cur:
            cur = att_b * cur + (1.0 - att_b) * peak
        else:
            cur = rel_b * cur + (1.0 - rel_b) * peak
        env_blk[i] = cur

    env = np.interp(np.arange(n), np.arange(n_blocks) * hop, env_blk)
    env_db = 20.0 * np.log10(env + 1e-9)
    over_db = np.maximum(0.0, env_db - spec.threshold_db)
    gr_db = -over_db * (1.0 - 1.0 / max(1.0, spec.ratio))
    gr_db = np.maximum(gr_db, spec.depth_db)
    gain = (10.0 ** (gr_db / 20.0)).astype(np.float32)

    out = target.copy()
    out[:, :n] *= gain[None, :]
    return out


def _varispeed_scrub(seg: np.ndarray, speed_curve: np.ndarray) -> np.ndarray:
    """Resample stereo audio along an arbitrary varispeed curve."""
    n_src = seg.shape[1]
    pos = np.clip(np.cumsum(speed_curve), 0.0, max(0.0, n_src - 1.001))
    idx = np.arange(n_src, dtype=np.float64)
    l = np.interp(pos, idx, seg[0]).astype(np.float32)
    r = np.interp(pos, idx, seg[1]).astype(np.float32)
    return np.stack([l, r], axis=0)


def _apply_ott_multiband(
    audio: np.ndarray,
    sr: int,
    depth: float = 0.5,
    low_hz: float = 250.0,
    high_hz: float = 2500.0,
    upward_db: float = 6.0,
    out_gain_db: float = 0.0,
) -> np.ndarray:
    """3-band OTT-style upward + downward multiband compressor for modern electronic polish."""
    d = float(np.clip(depth, 0.0, 1.0))
    if d < 1e-4:
        return audio
    nyq = sr * 0.5
    sos_lo = signal.butter(4, np.clip(low_hz / nyq, 0.005, 0.45), btype="low", output="sos")
    sos_hi = signal.butter(4, np.clip(high_hz / nyq, 0.05, 0.95), btype="high", output="sos")

    lo = signal.sosfiltfilt(sos_lo, audio, axis=1).astype(np.float32)
    hi = signal.sosfiltfilt(sos_hi, audio, axis=1).astype(np.float32)
    mid = (audio - lo - hi).astype(np.float32)

    def _ott_band(band: np.ndarray, thresh_down: float, thresh_up: float) -> np.ndarray:
        win = max(64, int(0.015 * sr))
        ker = np.ones(win, dtype=np.float32) / float(win)
        mono_sq = 0.5 * (band[0] ** 2 + band[1] ** 2)
        rms = np.sqrt(np.maximum(1e-10, np.convolve(mono_sq, ker, mode="same")))
        db = 20.0 * np.log10(rms + 1e-7)
        gain_db = np.zeros_like(db)
        over = db > thresh_down
        gain_db[over] = -(db[over] - thresh_down) * 0.75
        under = (db < thresh_up) & (db > -60.0)
        gain_db[under] = np.minimum(float(upward_db), (thresh_up - db[under]) * 0.45)
        gain = (10.0 ** (gain_db / 20.0)).astype(np.float32)
        return (band * gain[None, :]).astype(np.float32)

    wet = (
        _ott_band(lo, -16.0, -34.0)
        + _ott_band(mid, -18.0, -36.0)
        + _ott_band(hi, -20.0, -38.0)
    )
    if abs(out_gain_db) > 1e-4:
        wet *= float(10.0 ** (out_gain_db / 20.0))
    return ((1.0 - d) * audio + d * wet).astype(np.float32)


def _apply_tape_stop(audio: np.ndarray, sr: int, bpm: float, at_beat: float = 0.0, duration_sec: float = 0.4) -> np.ndarray:
    """Real varispeed tape-stop pitch slowdown inserted at `at_beat`."""
    out = audio.copy()
    start = int(max(0.0, at_beat * (60.0 / bpm)) * sr)
    n = int(max(0.05, duration_sec) * sr)
    if start >= out.shape[1] - 64:
        return out
    n = min(n, out.shape[1] - start)
    t = np.linspace(0.0, 1.0, n, dtype=np.float64)
    speeds = (1.0 - t) ** 1.8
    seg = out[:, start:min(out.shape[1], start + n)]
    stopped = _varispeed_scrub(seg, speeds) * (np.linspace(1.0, 0.0, n, dtype=np.float32) ** 0.7)[None, :]
    out[:, start:start + n] = stopped
    return out


def _apply_time_rewind(
    audio: np.ndarray,
    sr: int,
    bpm: float,
    at_beat: float = 8.0,
    scrub_sec: float = 4.0,
    duration_sec: float = 1.8,
    max_speed: float = 4.2,
    clock_ticks: bool = True,
) -> np.ndarray:
    """Real varispeed backward tape-rewind scrub with optional accelerating clockwork ticks."""
    out = audio.copy()
    at_idx = int(max(0.0, at_beat * (60.0 / bpm)) * sr)
    n_out = int(max(0.15, duration_sec) * sr)
    if at_idx <= 64 or at_idx >= out.shape[1]:
        return out
    src_start = max(0, at_idx - int(scrub_sec * sr))
    rev = out[:, src_start:at_idx][:, ::-1].copy()
    if rev.shape[1] < 64:
        return out

    t = np.linspace(0.0, 1.0, n_out, dtype=np.float64)
    speeds = 0.7 + (max_speed - 0.7) * (np.sin(np.pi * t) ** 0.75)
    total_dist = float(np.sum(speeds))
    if total_dist >= rev.shape[1] - 2:
        speeds *= (rev.shape[1] - 4) / max(1.0, total_dist)

    scrub = _varispeed_scrub(rev, speeds)
    scrub = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=260.0),
        pb.LowpassFilter(cutoff_frequency_hz=6800.0),
        pb.Phaser(rate_hz=3.5, depth=0.4, mix=0.32),
    ])(scrub, sr)

    if clock_ticks:
        ticks = np.zeros((2, n_out), dtype=np.float32)
        cur_s = 0.04
        idx = 0
        while cur_s < duration_sec - 0.05:
            frac = cur_s / duration_sec
            interval = 0.13 - 0.095 * (np.sin(np.pi * frac) ** 0.8)
            pos = int(cur_s * sr)
            tlen = min(int(0.022 * sr), n_out - pos)
            if tlen > 16:
                tt = np.arange(tlen, dtype=np.float64) / sr
                f_tick = 2400.0 + (idx % 2) * 700.0 + frac * 800.0
                click = (np.sin(2.0 * np.pi * f_tick * tt) * np.exp(-tt / 0.0025)).astype(np.float32) * 0.45
                ticks[0, pos:pos + tlen] += click * (0.85 if idx % 2 == 0 else 0.5)
                ticks[1, pos:pos + tlen] += click * (0.5 if idx % 2 == 0 else 0.85)
            cur_s += max(0.028, interval)
            idx += 1
        scrub = scrub + ticks

    n_place = min(n_out, out.shape[1] - at_idx)
    out[:, at_idx:at_idx + n_place] = scrub[:, :n_place]
    return out


@lru_cache(maxsize=16)
def _generate_cabinet_ir(sr: int, cabinet: str) -> np.ndarray:
    """Synthesize a stereo speaker-cabinet impulse response with cone resonance and rolloff."""
    cab = cabinet.lower().strip()
    n = max(128, int(0.018 * sr))
    imp = np.zeros((2, n), dtype=np.float32)
    imp[:, 0] = 1.0

    refl_ms = {
        "twin": 11.2,
        "marshall": 9.4,
        "fuzz": 10.5,
        "bass_8x10": 13.5,
        "radio": 7.5,
        "lo_fi": 8.5,
    }.get(cab, 10.5)
    r_idx = min(n - 1, max(4, int(refl_ms * 0.001 * sr)))
    imp[0, r_idx] -= 0.18
    imp[1, min(n - 1, r_idx + 2)] -= 0.16

    if cab == "marshall":
        board = pb.Pedalboard([
            pb.HighpassFilter(cutoff_frequency_hz=95.0),
            pb.PeakFilter(cutoff_frequency_hz=125.0, gain_db=3.0, q=1.2),
            pb.PeakFilter(cutoff_frequency_hz=1100.0, gain_db=4.0, q=1.1),
            pb.PeakFilter(cutoff_frequency_hz=1850.0, gain_db=3.0, q=1.3),
            pb.PeakFilter(cutoff_frequency_hz=2800.0, gain_db=-3.0, q=2.0),
            pb.LowpassFilter(cutoff_frequency_hz=4800.0),
            pb.LowpassFilter(cutoff_frequency_hz=4800.0),
        ])
    elif cab == "fuzz":
        board = pb.Pedalboard([
            pb.HighpassFilter(cutoff_frequency_hz=110.0),
            pb.PeakFilter(cutoff_frequency_hz=160.0, gain_db=3.5, q=1.1),
            pb.PeakFilter(cutoff_frequency_hz=850.0, gain_db=4.8, q=0.95),
            pb.PeakFilter(cutoff_frequency_hz=2400.0, gain_db=-4.0, q=1.8),
            pb.LowpassFilter(cutoff_frequency_hz=3900.0),
            pb.LowpassFilter(cutoff_frequency_hz=3900.0),
        ])
    elif cab == "bass_8x10":
        board = pb.Pedalboard([
            pb.HighpassFilter(cutoff_frequency_hz=42.0),
            pb.PeakFilter(cutoff_frequency_hz=140.0, gain_db=3.5, q=0.9),
            pb.PeakFilter(cutoff_frequency_hz=750.0, gain_db=2.5, q=1.2),
            pb.PeakFilter(cutoff_frequency_hz=2200.0, gain_db=-4.5, q=1.6),
            pb.LowpassFilter(cutoff_frequency_hz=2500.0),
            pb.LowpassFilter(cutoff_frequency_hz=2500.0),
        ])
    elif cab in ("radio", "lo_fi"):
        board = pb.Pedalboard([
            pb.HighpassFilter(cutoff_frequency_hz=420.0),
            pb.PeakFilter(cutoff_frequency_hz=1550.0, gain_db=4.5, q=1.2),
            pb.PeakFilter(cutoff_frequency_hz=2900.0, gain_db=-3.5, q=1.5),
            pb.LowpassFilter(cutoff_frequency_hz=2600.0),
            pb.LowpassFilter(cutoff_frequency_hz=2600.0),
        ])
    else:
        board = pb.Pedalboard([
            pb.HighpassFilter(cutoff_frequency_hz=85.0),
            pb.PeakFilter(cutoff_frequency_hz=135.0, gain_db=2.5, q=1.1),
            pb.PeakFilter(cutoff_frequency_hz=420.0, gain_db=-2.5, q=1.0),
            pb.PeakFilter(cutoff_frequency_hz=2350.0, gain_db=-3.5, q=1.8),
            pb.PeakFilter(cutoff_frequency_hz=3600.0, gain_db=2.5, q=1.2),
            pb.LowpassFilter(cutoff_frequency_hz=5600.0),
            pb.LowpassFilter(cutoff_frequency_hz=5600.0),
        ])

    ir = board(imp, sr).astype(np.float32)
    fade_len = max(8, n // 5)
    win = np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
    ir[:, -fade_len:] *= win[None, :]
    energy = float(np.sqrt(0.5 * (np.sum(ir[0] ** 2) + np.sum(ir[1] ** 2)))) + 1e-9
    return (ir / energy).astype(np.float32)


def _apply_amp_sim(
    audio: np.ndarray,
    sr: int,
    drive: float = 0.55,
    cabinet: str = "twin",
    mix: float = 1.0,
) -> np.ndarray:
    """2x-oversampled tube amp overdrive + convolved speaker cabinet IR."""
    n = audio.shape[1]
    if n < 8:
        return audio
    up = signal.resample_poly(audio.astype(np.float32), 2, 1, axis=1)
    g = 1.0 + max(0.0, float(drive)) * 12.0
    x = up * g
    wet_up = np.where(x >= 0.0, np.tanh(x), np.tanh(x * 0.85) / 0.85).astype(np.float32)
    wet_up /= max(1.0, float(np.tanh(g)) * 1.1)

    cab = cabinet.lower().strip()
    if cab == "fuzz":
        wet_up = np.clip(wet_up * 2.2, -0.85, 0.85).astype(np.float32)

    wet = signal.resample_poly(wet_up, 1, 2, axis=1)[:, :n].astype(np.float32)
    cab_ir = _generate_cabinet_ir(sr, cab)
    wet_l = signal.fftconvolve(wet[0], cab_ir[0], mode="full")[:n]
    wet_r = signal.fftconvolve(wet[1], cab_ir[1], mode="full")[:n]
    cab_wet = np.stack([wet_l, wet_r], axis=0).astype(np.float32)
    m = float(np.clip(mix, 0.0, 1.0))
    return ((1.0 - m) * audio + m * cab_wet).astype(np.float32)


def _apply_tape_wobble(
    audio: np.ndarray,
    sr: int,
    wow_depth: float = 0.28,
    flutter_depth: float = 0.14,
    wow_hz: float = 0.55,
    flutter_hz: float = 5.6,
    hiss: float = 0.004,
) -> np.ndarray:
    """Analog cassette / reel-to-reel wow & flutter pitch drift + warm hiss."""
    n = audio.shape[1]
    if n < 32:
        return audio
    t = np.arange(n, dtype=np.float64) / sr
    max_wow_samp = float(np.clip(wow_depth, 0.0, 1.0)) * 0.0045 * sr
    max_flut_samp = float(np.clip(flutter_depth, 0.0, 1.0)) * 0.0008 * sr
    delay = (
        max_wow_samp * (0.5 + 0.5 * np.sin(2.0 * np.pi * wow_hz * t))
        + max_flut_samp * (0.5 + 0.5 * np.sin(2.0 * np.pi * flutter_hz * t + 1.1))
    )
    read_pos = np.clip(np.arange(n, dtype=np.float64) - delay, 0.0, n - 1.001)
    idx0 = read_pos.astype(np.int64)
    frac = (read_pos - idx0).astype(np.float32)
    out = np.empty_like(audio)
    for ch in range(audio.shape[0]):
        s = audio[ch]
        out[ch] = s[idx0] * (1.0 - frac) + s[np.minimum(idx0 + 1, n - 1)] * frac
    if hiss > 1e-5:
        rng = np.random.default_rng(1979)
        noise = rng.normal(0.0, float(hiss), audio.shape).astype(np.float32)
        noise = pb.Pedalboard([pb.HighpassFilter(cutoff_frequency_hz=1800.0), pb.LowpassFilter(cutoff_frequency_hz=9500.0)])(noise, sr)
        out = out + noise
    return out.astype(np.float32)


_VOWEL_FORMANTS = {
    "a": [(730.0, 6.0), (1090.0, 7.0), (2440.0, 8.0)],
    "e": [(530.0, 6.0), (1840.0, 7.0), (2480.0, 8.0)],
    "i": [(270.0, 6.0), (2290.0, 8.0), (3010.0, 8.0)],
    "o": [(570.0, 6.0), (840.0, 7.0), (2410.0, 8.0)],
    "u": [(300.0, 6.0), (870.0, 7.0), (2240.0, 8.0)],
}


def _apply_formant_filter(
    audio: np.ndarray,
    sr: int,
    vowel: str = "a",
    shift: float = 1.0,
    mix: float = 0.75,
) -> np.ndarray:
    """Vocal-tract 3-band formant filter (a, e, i, o, u) for talking/organic synths & pads."""
    formants = _VOWEL_FORMANTS.get(vowel.lower().strip(), _VOWEL_FORMANTS["a"])
    wet = np.zeros_like(audio)
    nyq = sr * 0.46
    for f_hz, q in formants:
        fc = float(np.clip(f_hz * shift, 120.0, nyq))
        b, a = signal.iirpeak(fc, q, fs=sr)
        wet[0] += signal.lfilter(b, a, audio[0]).astype(np.float32)
        wet[1] += signal.lfilter(b, a, audio[1]).astype(np.float32)
    wet *= 0.6
    m = float(np.clip(mix, 0.0, 1.0))
    return ((1.0 - m) * audio + m * wet).astype(np.float32)


def _apply_shimmer_reverb(
    audio: np.ndarray,
    sr: int,
    decay_sec: float = 3.2,
    shimmer: float = 0.45,
    mix: float = 0.35,
) -> np.ndarray:
    """Duration-preserving octave-up (+12 semitones) shimmer reverb via C++ PitchShift."""
    n = audio.shape[1]
    if n < 16:
        return audio
    base_rev = _apply_convolution_reverb(audio, sr, style="hall", decay_sec=decay_sec, damping=0.42, mix=1.0)
    shifted = pb.Pedalboard([
        pb.PitchShift(semitones=12.0),
        pb.HighpassFilter(cutoff_frequency_hz=550.0),
        pb.LowpassFilter(cutoff_frequency_hz=9500.0),
    ])(np.ascontiguousarray(base_rev, dtype=np.float32), sr)
    up_wet = _apply_convolution_reverb(
        shifted[:, :n], sr, style="plate", decay_sec=max(0.2, decay_sec * 0.75), damping=0.38, mix=1.0
    )
    sh = float(np.clip(shimmer, 0.0, 1.0))
    wet = (1.0 - sh * 0.4) * base_rev + sh * 0.7 * up_wet
    m = float(np.clip(mix, 0.0, 1.0))
    return ((1.0 - m) * audio + m * wet).astype(np.float32)


def apply_fx_chain(audio: np.ndarray, sr: int, fx_list: List[FxUnitSpec], bpm: float = 120.0) -> np.ndarray:
    """Process stereo (2, N) float32 audio through an ordered rack of C++ Pedalboard & custom FX."""
    if not fx_list:
        return audio

    cur = np.ascontiguousarray(audio, dtype=np.float32)
    board_plugins = []

    def _flush_board():
        nonlocal cur, board_plugins
        if board_plugins:
            board = pb.Pedalboard(board_plugins)
            cur = board(cur, sr)
            board_plugins = []

    for unit in fx_list:
        if unit.bypass:
            continue
        t = unit.type.lower().strip()
        p = unit.params

        if t == "highpass":
            board_plugins.append(pb.HighpassFilter(cutoff_frequency_hz=float(p.get("cutoff_hz", 80.0))))
        elif t == "lowpass":
            board_plugins.append(pb.LowpassFilter(cutoff_frequency_hz=float(p.get("cutoff_hz", 8000.0))))
        elif t == "peak_eq":
            board_plugins.append(pb.PeakFilter(
                cutoff_frequency_hz=float(p.get("freq_hz", 1000.0)),
                gain_db=float(p.get("gain_db", 0.0)),
                q=float(p.get("q", 1.0)),
            ))
        elif t == "low_shelf":
            board_plugins.append(pb.LowShelfFilter(
                cutoff_frequency_hz=float(p.get("freq_hz", 120.0)),
                gain_db=float(p.get("gain_db", 0.0)),
                q=float(p.get("q", 0.707)),
            ))
        elif t == "high_shelf":
            board_plugins.append(pb.HighShelfFilter(
                cutoff_frequency_hz=float(p.get("freq_hz", 8000.0)),
                gain_db=float(p.get("gain_db", 0.0)),
                q=float(p.get("q", 0.707)),
            ))
        elif t == "compressor":
            board_plugins.append(pb.Compressor(
                threshold_db=float(p.get("threshold_db", -18.0)),
                ratio=float(p.get("ratio", 3.5)),
                attack_ms=float(p.get("attack_ms", 10.0)),
                release_ms=float(p.get("release_ms", 120.0)),
            ))
        elif t == "limiter":
            board_plugins.append(pb.Limiter(
                threshold_db=float(p.get("threshold_db", -1.0)),
                release_ms=float(p.get("release_ms", 80.0)),
            ))
        elif t == "reverb":
            board_plugins.append(pb.Reverb(
                room_size=float(p.get("room_size", 0.55)),
                damping=float(p.get("damping", 0.5)),
                wet_level=float(p.get("wet", 0.28)),
                dry_level=float(p.get("dry", 0.82)),
                width=float(p.get("width", 1.0)),
            ))
        elif t == "delay":
            delay_sec = float(p.get("delay_sec", (60.0 / bpm) * float(p.get("beats", 0.5))))
            board_plugins.append(pb.Delay(
                delay_seconds=delay_sec,
                feedback=float(p.get("feedback", 0.35)),
                mix=float(p.get("mix", 0.25)),
            ))
        elif t == "chorus":
            board_plugins.append(pb.Chorus(
                rate_hz=float(p.get("rate_hz", 1.0)),
                depth=float(p.get("depth", 0.25)),
                mix=float(p.get("mix", 0.35)),
            ))
        elif t == "phaser":
            board_plugins.append(pb.Phaser(
                rate_hz=float(p.get("rate_hz", 0.6)),
                depth=float(p.get("depth", 0.5)),
                mix=float(p.get("mix", 0.4)),
            ))
        elif t == "distortion":
            board_plugins.append(pb.Distortion(drive_db=float(p.get("drive_db", 12.0))))
        elif t == "bitcrush":
            board_plugins.append(pb.Bitcrush(bit_depth=float(p.get("bit_depth", 8.0))))
        elif t == "pitch_shift":
            board_plugins.append(pb.PitchShift(semitones=float(p.get("semitones", 0.0))))
        elif t == "gain":
            board_plugins.append(pb.Gain(gain_db=float(p.get("gain_db", 0.0))))
        elif t == "gate":
            board_plugins.append(pb.NoiseGate(
                threshold_db=float(p.get("threshold_db", -40.0)),
                ratio=float(p.get("ratio", 4.0)),
                attack_ms=float(p.get("attack_ms", 2.0)),
                release_ms=float(p.get("release_ms", 80.0)),
            ))
        elif t == "vst3":
            plugin_path = p.get("path")
            if not plugin_path:
                raise ValueError("VST3 FX requires params.path")
            vst = pb.load_plugin(plugin_path)
            for k, v in p.get("plugin_params", {}).items():
                if hasattr(vst, k):
                    setattr(vst, k, v)
            board_plugins.append(vst)
        elif t == "saturation":
            _flush_board()
            cur = _apply_tape_saturation(cur, drive=float(p.get("drive", 0.3)), mix=float(p.get("mix", 1.0)))
        elif t == "stereo_width":
            _flush_board()
            cur = apply_stereo_width(cur, width=float(p.get("width", 1.0)))
        elif t == "ping_pong_delay":
            _flush_board()
            delay_ms = float(p.get("delay_ms", (60000.0 / bpm) * float(p.get("beats", 0.75))))
            cur = _apply_ping_pong_delay(
                cur, sr,
                delay_ms=delay_ms,
                feedback=float(p.get("feedback", 0.4)),
                mix=float(p.get("mix", 0.28)),
                damping_hz=float(p.get("damping_hz", 4200.0)),
            )
        elif t == "convolution_reverb":
            _flush_board()
            cur = _apply_convolution_reverb(
                cur, sr,
                ir_path=p.get("ir_path"),
                style=p.get("style", "hall"),
                decay_sec=float(p.get("decay_sec", 2.0)),
                damping=float(p.get("damping", 0.5)),
                mix=float(p.get("mix", 0.25)),
            )
        elif t == "ott":
            _flush_board()
            cur = _apply_ott_multiband(
                cur, sr,
                depth=float(p.get("depth", 0.5)),
                low_hz=float(p.get("low_hz", 250.0)),
                high_hz=float(p.get("high_hz", 2500.0)),
                upward_db=float(p.get("upward_db", 6.0)),
                out_gain_db=float(p.get("out_gain_db", 0.0)),
            )
        elif t == "amp_sim":
            _flush_board()
            cur = _apply_amp_sim(
                cur, sr,
                drive=float(p.get("drive", 0.55)),
                cabinet=str(p.get("cabinet", "twin")),
                mix=float(p.get("mix", 1.0)),
            )
        elif t == "tape_wobble":
            _flush_board()
            cur = _apply_tape_wobble(
                cur, sr,
                wow_depth=float(p.get("wow_depth", 0.28)),
                flutter_depth=float(p.get("flutter_depth", 0.14)),
                wow_hz=float(p.get("wow_hz", 0.55)),
                flutter_hz=float(p.get("flutter_hz", 5.6)),
                hiss=float(p.get("hiss", 0.004)),
            )
        elif t == "formant_filter":
            _flush_board()
            cur = _apply_formant_filter(
                cur, sr,
                vowel=str(p.get("vowel", "a")),
                shift=float(p.get("shift", 1.0)),
                mix=float(p.get("mix", 0.75)),
            )
        elif t == "shimmer_reverb":
            _flush_board()
            cur = _apply_shimmer_reverb(
                cur, sr,
                decay_sec=float(p.get("decay_sec", 3.2)),
                shimmer=float(p.get("shimmer", 0.45)),
                mix=float(p.get("mix", 0.35)),
            )
        elif t == "tape_stop":
            _flush_board()
            triggers = p.get("triggers")
            if isinstance(triggers, list) and triggers:
                for trig in triggers:
                    tb = float(trig.get("beat", trig.get("at_beat", 0.0)))
                    td = float(trig.get("duration_sec", float(trig.get("duration_beats", 1.0)) * (60.0 / bpm)))
                    cur = _apply_tape_stop(cur, sr, bpm, at_beat=tb, duration_sec=td)
            else:
                td = float(p.get("duration_sec", float(p.get("duration_beats", 0.0)) * (60.0 / bpm) if "duration_beats" in p else 0.4))
                cur = _apply_tape_stop(
                    cur, sr, bpm,
                    at_beat=float(p.get("at_beat", p.get("beat", 0.0))),
                    duration_sec=td,
                )
        elif t == "time_rewind":
            _flush_board()
            triggers = p.get("triggers")
            if isinstance(triggers, list) and triggers:
                for trig in triggers:
                    tb = float(trig.get("beat", trig.get("at_beat", 8.0)))
                    dur_s = float(trig.get("duration_sec", float(trig.get("duration_beats", 4.0)) * (60.0 / bpm)))
                    scrub_s = float(trig.get("scrub_sec", float(trig.get("scrub_beats", 8.0)) * (60.0 / bpm)))
                    cur = _apply_time_rewind(
                        cur, sr, bpm,
                        at_beat=tb,
                        scrub_sec=scrub_s,
                        duration_sec=dur_s,
                        max_speed=float(trig.get("max_speed", p.get("max_speed", 4.2))),
                        clock_ticks=bool(trig.get("clock_ticks", p.get("clock_ticks", True))),
                    )
            else:
                dur_s = float(p.get("duration_sec", float(p.get("duration_beats", 0.0)) * (60.0 / bpm) if "duration_beats" in p else 1.8))
                scrub_s = float(p.get("scrub_sec", float(p.get("scrub_beats", 0.0)) * (60.0 / bpm) if "scrub_beats" in p else 4.0))
                cur = _apply_time_rewind(
                    cur, sr, bpm,
                    at_beat=float(p.get("at_beat", p.get("beat", 8.0))),
                    scrub_sec=scrub_s,
                    duration_sec=dur_s,
                    max_speed=float(p.get("max_speed", 4.2)),
                    clock_ticks=bool(p.get("clock_ticks", True)),
                )

    _flush_board()
    return cur.astype(np.float32)
