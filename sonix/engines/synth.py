"""Studio-grade multi-engine stereo synthesizer (PolyBLEP Unison, 4-Op FM, Physical Modeling, Additive)."""

from __future__ import annotations

from typing import Any, Dict, Tuple
import numpy as np
import pedalboard as pb
from scipy import signal

from ..theory import midi_to_freq


def _adsr_envelope(
    n_samples: int,
    sr: int,
    attack: float = 0.01,
    decay: float = 0.2,
    sustain: float = 0.7,
    release: float = 0.3,
    hold_samples: int | None = None,
) -> np.ndarray:
    """Smooth exponential-curved ADSR envelope."""
    if hold_samples is None:
        hold_samples = max(1, n_samples - int(release * sr))
    a_n = max(1, int(attack * sr))
    d_n = max(1, int(decay * sr))
    r_n = max(1, int(release * sr))

    total = max(n_samples, hold_samples + r_n)
    env = np.zeros(total, dtype=np.float32)

    a_end = min(a_n, hold_samples)
    if a_end > 0:
        t = np.linspace(0.0, 1.0, a_end, endpoint=False, dtype=np.float32)
        env[:a_end] = 1.0 - (1.0 - t) ** 2

    d_start = a_end
    d_end = min(d_start + d_n, hold_samples)
    if d_end > d_start:
        t = np.linspace(0.0, 1.0, d_end - d_start, endpoint=False, dtype=np.float32)
        env[d_start:d_end] = sustain + (1.0 - sustain) * np.exp(-4.5 * t)

    if hold_samples > d_end:
        env[d_end:hold_samples] = sustain

    rel_level = env[hold_samples - 1] if hold_samples > 0 else sustain
    r_end = min(total, hold_samples + r_n)
    if r_end > hold_samples:
        t = np.linspace(0.0, 1.0, r_end - hold_samples, endpoint=False, dtype=np.float32)
        env[hold_samples:r_end] = rel_level * np.exp(-5.5 * t)

    return env[:total]


def _polyblep(phase: np.ndarray, dt: float | np.ndarray) -> np.ndarray:
    """Fast sparse PolyBLEP residual for anti-aliased oscillators."""
    blep = np.zeros(phase.shape, dtype=np.float32)
    is_scalar = np.isscalar(dt)
    idx1 = np.flatnonzero(phase < dt)
    if idx1.size:
        d1 = max(float(dt), 1e-12) if is_scalar else np.maximum(dt[idx1], 1e-12)
        t = phase[idx1] / d1
        blep[idx1] = t + t - t * t - 1.0
    idx2 = np.flatnonzero(phase > (1.0 - dt))
    if idx2.size:
        d2 = max(float(dt), 1e-12) if is_scalar else np.maximum(dt[idx2], 1e-12)
        t = (phase[idx2] - 1.0) / d2
        blep[idx2] = t * t + t + t + 1.0
    return blep


_WAVETABLE_FRAMES: Dict[str, Tuple[Tuple[Tuple[int, float], ...], ...]] = {
    "vocal": (
        ((1, 1.0), (2, 0.35), (3, 0.18)),
        ((1, 1.0), (2, 0.42), (3, 0.45), (5, 0.28), (7, 0.14)),
        ((1, 1.0), (3, 0.38), (4, 0.50), (6, 0.32), (7, 0.45), (9, 0.28), (11, 0.12)),
    ),
    "metallic": (
        ((1, 1.0), (2, 0.45), (3, 0.20)),
        ((1, 1.0), (2, 0.50), (4, 0.36), (6, 0.38), (9, 0.22)),
        ((1, 1.0), (3, 0.55), (5, 0.32), (6, 0.42), (8, 0.28), (11, 0.35), (13, 0.18)),
    ),
    "glass": (
        ((1, 1.0), (2, 0.22)),
        ((1, 1.0), (2, 0.32), (3, 0.26), (5, 0.34)),
        ((1, 1.0), (2, 0.28), (5, 0.42), (7, 0.24), (8, 0.36), (11, 0.16)),
    ),
    "neuro": (
        ((1, 1.0), (2, 0.55), (3, 0.36), (4, 0.25), (5, 0.18), (6, 0.12)),
        ((1, 1.0), (2, 0.62), (3, 0.48), (5, 0.45), (7, 0.32), (9, 0.22), (11, 0.14)),
        ((1, 1.0), (2, 0.72), (4, 0.58), (5, 0.52), (7, 0.42), (8, 0.35), (10, 0.26), (12, 0.18)),
    ),
}


def _eval_wavetable_frame(
    two_pi_p: np.ndarray,
    partials: Tuple[Tuple[int, float], ...],
    freq: float,
    sr: int,
) -> np.ndarray:
    """Evaluate a bandlimited harmonic frame below Nyquist."""
    nyq_limit = sr * 0.42
    acc = np.zeros_like(two_pi_p, dtype=np.float32)
    weight_sum = 0.0
    for h_num, amp in partials:
        h_freq = freq * float(h_num)
        if h_freq >= nyq_limit:
            continue
        taper = 1.0
        if h_freq > nyq_limit * 0.8:
            taper = max(0.0, (nyq_limit - h_freq) / (nyq_limit * 0.2))
        w = float(amp) * taper
        if w > 1e-4:
            acc += np.float32(w) * np.sin(np.float32(float(h_num)) * two_pi_p)
            weight_sum += w
    if weight_sum > 1e-6:
        acc /= np.float32(max(1.0, weight_sum * 0.65))
    return acc


def _wavetable_osc(
    phase: np.ndarray,
    morph: np.ndarray,
    style: str = "neuro",
    freq: float = 440.0,
    sr: int = 48000,
) -> np.ndarray:
    """Fast vectorized bandlimited 3-frame morphing wavetable oscillator."""
    two_pi_p = np.float32(2.0 * np.pi) * phase
    m = np.clip(morph, np.float32(0.0), np.float32(1.0))
    frames = _WAVETABLE_FRAMES.get(style.lower(), _WAVETABLE_FRAMES["neuro"])
    f0 = _eval_wavetable_frame(two_pi_p, frames[0], freq, sr)
    f1 = _eval_wavetable_frame(two_pi_p, frames[1], freq, sr)
    f2 = _eval_wavetable_frame(two_pi_p, frames[2], freq, sr)
    if style.lower() == "neuro":
        f2 = np.tanh(np.float32(1.9) * f2).astype(np.float32)
    u0 = np.clip(m * np.float32(2.0), np.float32(0.0), np.float32(1.0))
    u1 = np.clip((m - np.float32(0.5)) * np.float32(2.0), np.float32(0.0), np.float32(1.0))
    out = np.where(
        m < np.float32(0.5),
        (np.float32(1.0) - u0) * f0 + u0 * f1,
        (np.float32(1.0) - u1) * f1 + u1 * f2,
    )
    return (out * np.float32(0.55)).astype(np.float32)


def _lfo_wave(t32: np.ndarray, rate_hz: float, shape: str = "sine") -> np.ndarray:
    """Generate bipolar [-1, 1] LFO wave."""
    ph = (t32 * np.float32(rate_hz)) % np.float32(1.0)
    sh = shape.lower()
    if sh == "tri":
        return np.float32(4.0) * np.abs(ph - np.float32(0.5)) - np.float32(1.0)
    if sh == "saw":
        return np.float32(2.0) * ph - np.float32(1.0)
    if sh == "square":
        return np.where(ph < np.float32(0.5), np.float32(1.0), np.float32(-1.0))
    return np.sin(np.float32(2.0 * np.pi) * ph)


def _oscillator(wave: str, phase: np.ndarray, dt: float | np.ndarray, pulse_width: float = 0.5) -> np.ndarray:
    """Anti-aliased oscillator (phase in [0, 1))."""
    if wave == "sine":
        return np.sin(np.float32(2.0 * np.pi) * phase)
    if wave == "triangle":
        return np.float32(4.0) * np.abs(phase - np.float32(0.5)) - np.float32(1.0)
    if wave == "saw":
        blep = _polyblep(phase, dt)
        out = np.float32(2.0) * phase - np.float32(1.0)
        out -= blep
        return out
    if wave in ("square", "pulse"):
        pw = np.float32(np.clip(pulse_width, 0.05, 0.95))
        raw = np.where(phase < pw, np.float32(1.0), np.float32(-1.0))
        p2 = (phase + (np.float32(1.0) - pw)) % np.float32(1.0)
        return raw + _polyblep(phase, dt) - _polyblep(p2, dt)
    blep = _polyblep(phase, dt)
    saw = np.float32(2.0) * phase - np.float32(1.0) - blep
    return np.float32(0.7) * saw + np.float32(0.3) * np.sin(np.float32(2.0 * np.pi) * phase)


def _apply_dynamic_ladder_filter(
    stereo: np.ndarray,
    sr: int,
    cutoff_env: np.ndarray,
    mode: pb.LadderFilter.Mode,
    resonance: float = 0.2,
    drive: float = 1.0,
) -> np.ndarray:
    """Apply stateful C++ Pedalboard LadderFilter with smooth 128-sample cutoff automation."""
    n = stereo.shape[1]
    if n == 0:
        return stereo
    cur = np.ascontiguousarray(stereo, dtype=np.float32)
    nyq_cap = min(float(sr) * 0.45, 20000.0)
    clipped = np.clip(np.asarray(cutoff_env, dtype=np.float32), 35.0, nyq_cap)
    res = float(np.clip(resonance, 0.0, 0.92))
    drv = float(np.clip(drive, 1.0, 5.0))
    c_min = float(np.min(clipped))
    c_max = float(np.max(clipped))
    if abs(c_max - c_min) < 2.0:
        flt = pb.LadderFilter(mode=mode, cutoff_hz=0.5 * (c_min + c_max), resonance=res, drive=drv)
        return flt.process(cur, sr).astype(np.float32)

    flt = pb.LadderFilter(mode=mode, cutoff_hz=float(clipped[0]), resonance=res, drive=drv)
    out = np.empty_like(cur)
    block = 128
    for i in range(0, n, block):
        end = min(i + block, n)
        flt.cutoff_hz = float(np.mean(clipped[i:end]))
        out[:, i:end] = flt.process(cur[:, i:end], sr, reset=False)
    return out.astype(np.float32)


def _dynamic_lowpass(
    stereo: np.ndarray,
    sr: int,
    cutoff_env: np.ndarray,
    resonance: float = 0.2,
    drive: float = 1.0,
    slope: int = 24,
) -> np.ndarray:
    """Zero-delay feedback 12/24 dB/oct resonant ladder lowpass filter."""
    mode = pb.LadderFilter.Mode.LPF12 if slope == 12 else pb.LadderFilter.Mode.LPF24
    return _apply_dynamic_ladder_filter(stereo, sr, cutoff_env, mode, resonance=resonance, drive=drive)


def _dynamic_highpass(
    stereo: np.ndarray,
    sr: int,
    cutoff_env: np.ndarray,
    resonance: float = 0.08,
    drive: float = 1.0,
) -> np.ndarray:
    """Zero-delay feedback 24 dB/oct resonant ladder highpass filter."""
    return _apply_dynamic_ladder_filter(
        stereo, sr, cutoff_env, pb.LadderFilter.Mode.HPF24, resonance=resonance, drive=drive
    )


def _synth_subtractive(
    freq: float,
    dur_sec: float,
    vel: float,
    sr: int,
    p: Dict[str, Any],
    rng: np.random.Generator,
) -> np.ndarray:
    """PolyBLEP Unison Subtractive Synth with analog drift, sub-osc, and dynamic filter."""
    attack = p.get("attack", 0.015)
    decay = p.get("decay", 0.3)
    sustain = p.get("sustain", 0.7)
    release = p.get("release", 0.35)
    hold_n = max(1, int(dur_sec * sr))
    env = _adsr_envelope(hold_n + int(release * sr), sr, attack, decay, sustain, release, hold_n)
    n = len(env)
    t = np.arange(n, dtype=np.float64) / sr

    unison = int(p.get("unison", 3))
    detune_cents = float(p.get("detune_cents", 12.0))
    stereo_spread = float(p.get("stereo_spread", 0.7))
    wave = p.get("wave", "saw")
    wave2 = p.get("wave2", None)
    wave2_semis = float(p.get("wave2_semitones", 0.0))
    wave2_mix = float(p.get("wave2_mix", 0.35))
    sub_mix = float(p.get("sub_mix", 0.2))
    noise_mix = float(p.get("noise_mix", 0.0))
    pw = float(p.get("pulse_width", 0.5))
    drift_hz = float(p.get("analog_drift", 0.35))
    vibrato_hz = float(p.get("vibrato_hz", 0.0))
    vibrato_cents = float(p.get("vibrato_cents", 0.0))

    t32 = np.arange(n, dtype=np.float32) / np.float32(sr)
    bpm_val = float(p.get("_bpm", 120.0))
    lfo_rate_hz = float(p.get("lfo_rate_hz", 0.0))
    if "lfo_beats" in p and float(p["lfo_beats"]) > 0:
        lfo_rate_hz = (bpm_val / 60.0) / float(p["lfo_beats"])
    lfo_shape = str(p.get("lfo_shape", "sine"))
    lfo_cutoff_hz = float(p.get("lfo_cutoff_hz", 0.0))
    lfo_amp = float(p.get("lfo_amp", 0.0))
    lfo_pitch_cents = float(p.get("lfo_pitch_cents", 0.0))
    lfo_sig = _lfo_wave(t32, lfo_rate_hz, lfo_shape) if lfo_rate_hz > 1e-4 else None
    wt_style = str(p.get("wt_style", "neuro"))
    wt_morph_base = float(p.get("wt_morph", 0.5))
    if wave == "wavetable":
        wt_morph_curve = np.clip(
            np.float32(wt_morph_base) + (np.float32(0.45) * lfo_sig if lfo_sig is not None else np.float32(0.35) * env),
            np.float32(0.0), np.float32(1.0),
        )
    else:
        wt_morph_curve = None

    bend = float(p.get("pitch_bend_semitones", 0.0))
    glide_ms = float(p.get("glide_ms", 0.0))
    glide_from = p.get("glide_from_midi", None)
    start_semi_offset = 0.0
    glide_n = 0
    if glide_from is not None and glide_ms > 0.5:
        target_midi = 69.0 + 12.0 * float(np.log2(max(1e-6, freq) / 440.0))
        start_semi_offset = float(glide_from) - target_midi
        if abs(start_semi_offset) > 1e-4:
            glide_n = max(1, min(n, int((glide_ms / 1000.0) * sr)))
    has_glide = glide_n > 0
    has_mod = has_glide or (abs(bend) > 1e-4) or (vibrato_hz > 0 and vibrato_cents > 0) or (lfo_sig is not None and abs(lfo_pitch_cents) > 1e-3)

    if has_mod:
        semi_curve = np.zeros(n, dtype=np.float32)
        if has_glide:
            u = np.linspace(0.0, 1.0, glide_n, dtype=np.float32)
            semi_curve[:glide_n] += np.float32(start_semi_offset * 0.5) * (np.float32(1.0) + np.cos(np.float32(np.pi) * u))
        if abs(bend) > 1e-4:
            semi_curve += np.linspace(0.0, bend, n, dtype=np.float32)
        if vibrato_hz > 0 and vibrato_cents > 0:
            vib_fade = np.minimum(np.float32(1.0), t32 / np.float32(0.35))
            semi_curve += np.float32(vibrato_cents / 100.0) * vib_fade * np.sin(np.float32(2.0 * np.pi * vibrato_hz) * t32)
        if lfo_sig is not None and abs(lfo_pitch_cents) > 1e-3:
            semi_curve += np.float32(lfo_pitch_cents / 100.0) * lfo_sig
        base_dt = (np.float32(freq / sr) * np.exp2(semi_curve * np.float32(1.0 / 12.0))).astype(np.float32)
        base_phase = np.cumsum(base_dt, dtype=np.float64)
    else:
        base_dt = float(freq / sr)
        base_phase = (t32 * np.float32(freq))

    stereo = np.zeros((2, n), dtype=np.float32)
    if unison <= 1:
        detunes = [0.0]
        pans = [0.0]
    else:
        detunes = np.linspace(-detune_cents, detune_cents, unison)
        pans = np.linspace(-stereo_spread, stereo_spread, unison)

    w2_ratio = np.float32(2.0 ** (wave2_semis / 12.0)) if wave2 else np.float32(1.0)
    for det, pan in zip(detunes, pans):
        det_ratio = np.float32(2.0 ** (det / 1200.0))
        if drift_hz > 1e-4:
            d_rate = 0.4 + rng.random() * 0.6
            d_amp = (freq * float(det_ratio) * (drift_hz / 1200.0) * 0.577) / (2.0 * np.pi * d_rate)
            drift_ph = np.float32(d_amp) * np.sin(np.float32(2.0 * np.pi * d_rate) * t32 + np.float32(rng.random() * 6.28))
        else:
            drift_ph = np.float32(0.0)

        phase = (base_phase * det_ratio + drift_ph + np.float32(rng.random())) % np.float32(1.0)
        dt_v = (base_dt * det_ratio) if has_mod else float(freq * float(det_ratio) / sr)
        if wave == "wavetable":
            sig = _wavetable_osc(phase, wt_morph_curve, style=wt_style, freq=freq * float(det_ratio), sr=sr)
        else:
            sig = _oscillator(wave, phase, dt_v, pw)

        if wave2:
            ph2 = (base_phase * (det_ratio * w2_ratio) + drift_ph * w2_ratio + np.float32(rng.random())) % np.float32(1.0)
            dt2 = (dt_v * w2_ratio) if has_mod else float(dt_v * float(w2_ratio))
            sig = np.float32(1.0 - wave2_mix) * sig + np.float32(wave2_mix) * _oscillator(wave2, ph2, dt2, pw)

        angle = (pan + 1.0) * 0.25 * np.pi
        stereo[0] += sig * np.float32(np.cos(angle))
        stereo[1] += sig * np.float32(np.sin(angle))

    stereo /= np.float32(np.sqrt(max(1, unison)))

    if sub_mix > 0.0:
        ph_sub = ((base_phase * 0.5) % 1.0).astype(np.float32)
        sub = np.sin(np.float32(2.0 * np.pi) * ph_sub) * np.float32(sub_mix * 0.707)
        stereo[0] += sub
        stereo[1] += sub

    if noise_mix > 0.0:
        stereo += rng.normal(0.0, noise_mix, size=(2, n)).astype(np.float32)

    base_cut = float(p.get("cutoff_hz", 2400.0))
    env_amt = float(p.get("filter_env_hz", 3200.0)) * (0.4 + 0.6 * vel)
    f_att = float(p.get("filter_attack", 0.01))
    f_dec = float(p.get("filter_decay", 0.35))
    f_sus = float(p.get("filter_sustain", 0.25))
    f_rel = float(p.get("filter_release", release))
    f_env = _adsr_envelope(n, sr, f_att, f_dec, f_sus, f_rel, hold_n)[:n]
    keytrack = float(p.get("keytrack", 0.35))
    cutoff_curve = base_cut * ((freq / 261.63) ** keytrack) + env_amt * f_env
    if lfo_sig is not None and abs(lfo_cutoff_hz) > 1.0:
        cutoff_curve = np.clip(cutoff_curve + lfo_cutoff_hz * lfo_sig, 45.0, sr * 0.45)

    stereo = _dynamic_lowpass(
        stereo,
        sr,
        cutoff_curve,
        resonance=float(p.get("resonance", 0.22)),
        drive=float(p.get("drive", 1.15)),
        slope=int(p.get("filter_slope", 24)),
    )

    amp_env = env * (0.25 + 0.75 * vel)
    if lfo_sig is not None and lfo_amp > 1e-3:
        mod_amp = 1.0 - float(np.clip(lfo_amp, 0.0, 1.0)) * (0.5 * (1.0 - lfo_sig))
        amp_env = amp_env * mod_amp
    stereo *= amp_env[None, :]
    return stereo


def _synth_fm(
    freq: float,
    dur_sec: float,
    vel: float,
    sr: int,
    p: Dict[str, Any],
    rng: np.random.Generator,
) -> np.ndarray:
    """4-Operator FM / Phase-Modulation Synth (Rhodes, Bells, Plucks, FM Bass)."""
    attack = p.get("attack", 0.004)
    decay = p.get("decay", 0.8)
    sustain = p.get("sustain", 0.25)
    release = p.get("release", 0.5)
    hold_n = max(1, int(dur_sec * sr))
    amp_env = _adsr_envelope(hold_n + int(release * sr), sr, attack, decay, sustain, release, hold_n)
    n = len(amp_env)
    t = np.arange(n, dtype=np.float64) / sr

    mod1_ratio = float(p.get("mod1_ratio", 1.0))
    mod1_index = float(p.get("mod1_index", 2.2)) * (0.35 + 0.65 * vel)
    mod1_decay = float(p.get("mod1_decay", 0.45))
    mod1_feedback = float(np.clip(p.get("mod1_feedback", 0.12), 0.0, 1.0))

    mod2_ratio = float(p.get("mod2_ratio", 14.0))
    mod2_index = float(p.get("mod2_index", 0.6)) * vel
    mod2_decay = float(p.get("mod2_decay", 0.06))

    car2_ratio = float(p.get("car2_ratio", 2.0))
    car2_mix = float(p.get("car2_mix", 0.2))
    detune_hz = float(p.get("stereo_detune_hz", 0.6))

    m1_env = np.exp(-t / max(0.005, mod1_decay))
    m2_env = np.exp(-t / max(0.003, mod2_decay))

    glide_ms = float(p.get("glide_ms", 0.0))
    glide_from = p.get("glide_from_midi", None)
    f_curve = None
    if glide_from is not None and glide_ms > 0.5:
        target_midi = 69.0 + 12.0 * float(np.log2(max(1e-6, freq) / 440.0))
        start_semi_offset = float(glide_from) - target_midi
        glide_n = max(1, min(n, int((glide_ms / 1000.0) * sr)))
        if abs(start_semi_offset) > 1e-4:
            semi_curve = np.zeros(n, dtype=np.float64)
            u = np.linspace(0.0, 1.0, glide_n, dtype=np.float64)
            semi_curve[:glide_n] = start_semi_offset * 0.5 * (1.0 + np.cos(np.pi * u))
            f_curve = freq * (2.0 ** (semi_curve / 12.0))

    stereo = np.zeros((2, n), dtype=np.float32)
    for ch, df in enumerate((-detune_hz * 0.5, detune_hz * 0.5)):
        if f_curve is not None:
            ph_fc = 2.0 * np.pi * np.cumsum(f_curve + df) / sr
        else:
            ph_fc = 2.0 * np.pi * (freq + df) * t
        ph_m1 = ph_fc * mod1_ratio
        ph_m2 = ph_fc * mod2_ratio
        m2 = mod2_index * m2_env * np.sin(ph_m2)
        fb_term = mod1_feedback * np.sin(ph_m1) if mod1_feedback > 1e-4 else 0.0
        m1 = mod1_index * m1_env * np.sin(ph_m1 + m2 + fb_term)
        c1 = np.sin(ph_fc + m1)
        c2 = np.sin(ph_fc * car2_ratio + 0.5 * m1)
        stereo[ch] = ((1.0 - car2_mix) * c1 + car2_mix * c2).astype(np.float32)

    trem_hz = float(p.get("tremolo_hz", 0.0))
    trem_depth = float(p.get("tremolo_depth", 0.0))
    if trem_hz > 0 and trem_depth > 0:
        lfo_l = 1.0 - trem_depth * 0.5 * (1.0 + np.sin(2.0 * np.pi * trem_hz * t))
        lfo_r = 1.0 - trem_depth * 0.5 * (1.0 - np.sin(2.0 * np.pi * trem_hz * t))
        stereo[0] *= lfo_l.astype(np.float32)
        stereo[1] *= lfo_r.astype(np.float32)

    if p.get("cutoff_hz", 18000.0) < 16000.0:
        cut = np.full(n, float(p["cutoff_hz"]), dtype=np.float32)
        stereo = _dynamic_lowpass(stereo, sr, cut, resonance=0.1, drive=float(p.get("drive", 1.1)), slope=24)

    stereo *= (amp_env * (0.25 + 0.75 * vel))[None, :]
    return stereo


def _synth_physical_pluck(
    freq: float,
    dur_sec: float,
    vel: float,
    sr: int,
    p: Dict[str, Any],
    rng: np.random.Generator,
) -> np.ndarray:
    """Fractional-delay Karplus-Strong physical modeling with acoustic body resonance."""
    release = float(p.get("release", 0.8))
    n = max(1, int((dur_sec + release) * sr))
    damping = float(np.clip(p.get("damping", 0.996), 0.90, 0.9995))
    brightness = float(np.clip(p.get("brightness", 0.55), 0.05, 0.95))
    pick_pos = float(np.clip(p.get("pick_pos", 0.22), 0.05, 0.5))

    a_lp = 0.5 + 0.45 * (1.0 - brightness)
    w0 = 2.0 * np.pi * max(20.0, freq) / float(sr)
    lp_delay = -float(np.angle((1.0 - a_lp) / (1.0 - a_lp * np.exp(-1j * w0)))) / max(1e-9, w0)
    exact_period = float(sr) / max(20.0, freq)
    target_delay = max(2.0, exact_period - lp_delay)
    delay_int = max(2, int(np.floor(target_delay)))
    frac = float(target_delay - delay_int)
    buf_len = delay_int + 2

    exc = rng.normal(0.0, 1.0, size=buf_len).astype(np.float64)
    b_exc, a_exc = signal.butter(2, np.clip(0.15 + 0.75 * brightness * vel, 0.05, 0.95))
    exc = signal.lfilter(b_exc, a_exc, exc)
    pick_delay = max(1, int(delay_int * pick_pos))
    exc_comb = exc.copy()
    if pick_delay < buf_len:
        exc_comb[pick_delay:] -= 0.7 * exc[:-pick_delay]
    exc_comb -= np.mean(exc_comb)

    buf = exc_comb.copy()
    out = np.zeros(n, dtype=np.float64)
    write_idx = 0
    prev = 0.0
    one_m_a = 1.0 - a_lp
    one_m_frac = 1.0 - frac
    for i in range(n):
        r0 = (write_idx - delay_int) % buf_len
        r1 = (r0 - 1) % buf_len
        delayed = one_m_frac * buf[r0] + frac * buf[r1]
        out[i] = delayed
        filtered = one_m_a * delayed + a_lp * prev
        prev = filtered
        buf[write_idx] = filtered * damping
        write_idx = (write_idx + 1) % buf_len

    b1, a1 = signal.iirpeak(min(sr * 0.45, 190.0), 3.5, fs=sr)
    b2, a2 = signal.iirpeak(min(sr * 0.45, 440.0), 4.0, fs=sr)
    body = 0.65 * signal.lfilter(b1, a1, out) + 0.35 * signal.lfilter(b2, a2, out)
    out = 0.82 * out + 0.18 * body
    b_dc, a_dc = signal.butter(1, np.clip(20.0 / (sr * 0.5), 0.0002, 0.4), btype="high")
    out = signal.lfilter(b_dc, a_dc, out)

    hold_n = int(dur_sec * sr)
    if hold_n < n:
        rel_env = np.ones(n, dtype=np.float64)
        rel_len = n - hold_n
        rel_env[hold_n:] = np.exp(-np.linspace(0.0, 5.0, rel_len))
        out *= rel_env

    peak = np.max(np.abs(out)) + 1e-9
    out = (out / peak) * (0.3 + 0.7 * vel)
    haas = max(1, int(0.0007 * sr))
    left = out.astype(np.float32)
    right = np.roll(out, haas).astype(np.float32)
    right[:haas] = 0.0
    return np.stack([left, right], axis=0) * 0.75


def _synth_additive(
    freq: float,
    dur_sec: float,
    vel: float,
    sr: int,
    p: Dict[str, Any],
    rng: np.random.Generator,
) -> np.ndarray:
    """Additive / Harmonic / Formant Choir & Organ Synthesizer."""
    attack = p.get("attack", 0.25)
    decay = p.get("decay", 0.4)
    sustain = p.get("sustain", 0.8)
    release = p.get("release", 0.9)
    hold_n = max(1, int(dur_sec * sr))
    env = _adsr_envelope(hold_n + int(release * sr), sr, attack, decay, sustain, release, hold_n)
    n = len(env)
    t = np.arange(n, dtype=np.float64) / sr

    harmonics = p.get("harmonics", [1.0, 0.5, 0.35, 0.2, 0.15, 0.1, 0.06, 0.04])
    stereo = np.zeros((2, n), dtype=np.float32)

    for k, amp in enumerate(harmonics, start=1):
        if amp <= 0.0 or freq * k > sr * 0.45:
            continue
        det = rng.uniform(-0.8, 0.8)
        ph_l = rng.random() * 2.0 * np.pi
        ph_r = ph_l + rng.uniform(0.3, 1.2)
        shimmer = 1.0 + 0.08 * np.sin(2.0 * np.pi * (0.25 + 0.13 * k) * t + ph_l)
        stereo[0] += (amp * shimmer * np.sin(2.0 * np.pi * (freq * k + det) * t + ph_l)).astype(np.float32)
        stereo[1] += (amp * shimmer * np.sin(2.0 * np.pi * (freq * k - det) * t + ph_r)).astype(np.float32)

    norm = sum(harmonics) + 1e-6
    stereo /= norm

    formants = p.get("formants_hz", None)
    if formants:
        shaped = np.zeros_like(stereo)
        for f_hz, bw in formants:
            if f_hz < sr * 0.45:
                q = f_hz / max(40.0, bw)
                b, a = signal.iirpeak(f_hz, q, fs=sr)
                shaped[0] += signal.lfilter(b, a, stereo[0]).astype(np.float32)
                shaped[1] += signal.lfilter(b, a, stereo[1]).astype(np.float32)
        stereo = 0.25 * stereo + 0.75 * shaped

    stereo *= (env * (0.25 + 0.75 * vel))[None, :]
    return stereo


def _synth_modal(
    freq: float,
    dur_sec: float,
    vel: float,
    sr: int,
    p: Dict[str, Any],
    rng: np.random.Generator,
) -> np.ndarray:
    """Physical Modal Resonator (handpan, crystal bowls, kalimba, glass marimba, bells)."""
    release = float(p.get("release", 1.8))
    n = max(64, int((dur_sec + release) * sr))
    t = np.arange(n, dtype=np.float64) / sr
    ratios = p.get("mode_ratios", [1.0, 2.0, 3.0, 4.18, 5.42])
    amps = p.get("mode_amps", [1.0, 0.55, 0.28, 0.14, 0.08])
    decays = p.get("mode_decays", [1.6, 0.95, 0.55, 0.30, 0.18])
    brightness = float(p.get("brightness", 0.7))
    mallet_ms = float(p.get("mallet_ms", 6.0))

    stereo = np.zeros((2, n), dtype=np.float32)
    attack_env = 1.0 - np.exp(-t / max(0.0005, mallet_ms / 1000.0))

    for idx, (r, a, d) in enumerate(zip(ratios, amps, decays)):
        f_mode = freq * float(r)
        if f_mode > sr * 0.45:
            continue
        det = rng.uniform(-0.45, 0.45) * (1.0 + 0.2 * idx)
        ph = rng.random() * 2.0 * np.pi
        decay_t = max(0.04, float(d) * (0.65 + 0.5 * vel))
        env_m = attack_env * np.exp(-t / decay_t)
        gain_m = float(a) * (brightness ** idx)
        stereo[0] += (gain_m * env_m * np.sin(2.0 * np.pi * (f_mode + det) * t + ph)).astype(np.float32)
        stereo[1] += (gain_m * env_m * np.sin(2.0 * np.pi * (f_mode - det) * t + ph + 0.35)).astype(np.float32)

    click_len = min(n, int(0.018 * sr))
    if click_len > 8:
        tc = np.arange(click_len, dtype=np.float64) / sr
        noise = rng.normal(0.0, 1.0, click_len) * np.exp(-tc / 0.003) * 0.18 * brightness
        stereo[0, :click_len] += noise.astype(np.float32)
        stereo[1, :click_len] += (noise * 0.9).astype(np.float32)

    peak = float(np.max(np.abs(stereo))) + 1e-6
    stereo = (stereo / max(1.0, peak * 1.15)) * float(0.25 + 0.75 * vel)
    return stereo.astype(np.float32)


SYNTH_PRESETS: Dict[str, Dict[str, Any]] = {
    "rhodes_ep": {
        "mode": "fm", "attack": 0.004, "decay": 1.1, "sustain": 0.18, "release": 0.45,
        "mod1_ratio": 1.0, "mod1_index": 1.5, "mod1_decay": 0.55,
        "mod2_ratio": 14.0, "mod2_index": 0.45, "mod2_decay": 0.045,
        "car2_ratio": 2.0, "car2_mix": 0.12, "stereo_detune_hz": 0.5,
        "tremolo_hz": 4.2, "tremolo_depth": 0.25, "cutoff_hz": 4800.0, "drive": 1.2,
    },
    "wurlitzer": {
        "mode": "fm", "attack": 0.003, "decay": 0.85, "sustain": 0.15, "release": 0.35,
        "mod1_ratio": 2.0, "mod1_index": 1.9, "mod1_decay": 0.35,
        "mod2_ratio": 7.0, "mod2_index": 0.55, "mod2_decay": 0.05,
        "car2_ratio": 1.0, "car2_mix": 0.1, "tremolo_hz": 5.5, "tremolo_depth": 0.3,
        "cutoff_hz": 3800.0, "drive": 1.45,
    },
    "lo_fi_keys": {
        "mode": "fm", "attack": 0.008, "decay": 0.9, "sustain": 0.2, "release": 0.5,
        "mod1_ratio": 1.0, "mod1_index": 1.1, "mod1_decay": 0.4,
        "mod2_ratio": 9.0, "mod2_index": 0.25, "mod2_decay": 0.03,
        "car2_ratio": 0.5, "car2_mix": 0.18, "stereo_detune_hz": 1.2,
        "cutoff_hz": 2400.0, "drive": 1.35,
    },
    "grand_piano_hybrid": {
        "mode": "fm", "attack": 0.003, "decay": 1.4, "sustain": 0.12, "release": 0.65,
        "mod1_ratio": 1.0, "mod1_index": 2.3, "mod1_decay": 0.55,
        "mod2_ratio": 3.0, "mod2_index": 0.8, "mod2_decay": 0.12,
        "car2_ratio": 2.0, "car2_mix": 0.22, "stereo_detune_hz": 0.4,
        "cutoff_hz": 6800.0, "drive": 1.1,
    },
    "fm_bell": {
        "mode": "fm", "attack": 0.002, "decay": 1.8, "sustain": 0.05, "release": 1.2,
        "mod1_ratio": 3.5, "mod1_index": 3.4, "mod1_decay": 0.9,
        "mod2_ratio": 7.07, "mod2_index": 1.2, "mod2_decay": 0.2,
        "car2_ratio": 2.0, "car2_mix": 0.3, "stereo_detune_hz": 1.1,
    },
    "808_cowbell": {
        "mode": "fm", "attack": 0.001, "decay": 0.24, "sustain": 0.0, "release": 0.08,
        "mod1_ratio": 1.4815, "mod1_index": 2.35, "mod1_decay": 0.14,
        "mod2_ratio": 3.0, "mod2_index": 1.5, "mod2_decay": 0.06,
        "car2_ratio": 1.4815, "car2_mix": 0.76, "stereo_detune_hz": 0.6,
        "cutoff_hz": 3600.0, "drive": 1.4,
    },
    "marimba": {
        "mode": "fm", "attack": 0.002, "decay": 0.35, "sustain": 0.02, "release": 0.25,
        "mod1_ratio": 4.0, "mod1_index": 1.6, "mod1_decay": 0.08,
        "mod2_ratio": 10.0, "mod2_index": 0.5, "mod2_decay": 0.015,
        "car2_ratio": 1.0, "car2_mix": 0.0, "cutoff_hz": 5500.0,
    },
    "organ_b3": {
        "mode": "additive", "attack": 0.015, "decay": 0.1, "sustain": 0.95, "release": 0.12,
        "harmonics": [1.0, 0.85, 0.7, 0.5, 0.0, 0.35, 0.0, 0.25],
    },
    "sub_808_bass": {
        "mode": "subtractive", "wave": "sine", "wave2": "triangle", "wave2_mix": 0.25,
        "unison": 1, "sub_mix": 0.0, "attack": 0.006, "decay": 0.4, "sustain": 0.75, "release": 0.25,
        "cutoff_hz": 260.0, "filter_env_hz": 220.0, "filter_decay": 0.15, "resonance": 0.1, "drive": 1.5,
    },
    "moog_bass": {
        "mode": "subtractive", "wave": "saw", "wave2": "square", "wave2_semitones": -12.0, "wave2_mix": 0.35,
        "unison": 2, "detune_cents": 6.0, "stereo_spread": 0.15, "sub_mix": 0.35,
        "attack": 0.006, "decay": 0.22, "sustain": 0.55, "release": 0.18,
        "cutoff_hz": 320.0, "filter_env_hz": 1800.0, "filter_decay": 0.18, "filter_sustain": 0.15,
        "resonance": 0.35, "drive": 1.5,
    },
    "reese_bass": {
        "mode": "subtractive", "wave": "saw", "unison": 5, "detune_cents": 22.0, "stereo_spread": 0.65,
        "sub_mix": 0.45, "attack": 0.03, "decay": 0.4, "sustain": 0.85, "release": 0.3,
        "cutoff_hz": 550.0, "filter_env_hz": 700.0, "filter_decay": 0.4, "resonance": 0.28, "drive": 1.6,
    },
    "acid_303": {
        "mode": "subtractive", "wave": "saw", "unison": 1, "sub_mix": 0.0,
        "attack": 0.004, "decay": 0.18, "sustain": 0.25, "release": 0.12,
        "cutoff_hz": 240.0, "filter_env_hz": 3400.0, "filter_decay": 0.14, "filter_sustain": 0.05,
        "resonance": 0.72, "drive": 1.9,
    },
    "upright_bass": {
        "mode": "physical", "damping": 0.992, "brightness": 0.28, "pick_pos": 0.32, "release": 0.45,
    },
    "warm_pad": {
        "mode": "subtractive", "wave": "saw", "wave2": "triangle", "wave2_semitones": 12.0, "wave2_mix": 0.25,
        "unison": 5, "detune_cents": 16.0, "stereo_spread": 0.85, "sub_mix": 0.15,
        "attack": 0.35, "decay": 0.6, "sustain": 0.8, "release": 1.1,
        "cutoff_hz": 1200.0, "filter_env_hz": 1100.0, "filter_attack": 0.4, "filter_decay": 0.8,
        "filter_sustain": 0.5, "resonance": 0.18, "drive": 1.15,
    },
    "cinematic_strings": {
        "mode": "subtractive", "wave": "saw", "unison": 7, "detune_cents": 14.0, "stereo_spread": 0.9,
        "sub_mix": 0.1, "vibrato_hz": 5.2, "vibrato_cents": 12.0,
        "attack": 0.28, "decay": 0.4, "sustain": 0.88, "release": 0.9,
        "cutoff_hz": 2200.0, "filter_env_hz": 1600.0, "filter_attack": 0.3, "filter_decay": 0.5,
        "filter_sustain": 0.65, "resonance": 0.12, "drive": 1.1,
    },
    "lush_choir": {
        "mode": "additive", "attack": 0.4, "decay": 0.5, "sustain": 0.85, "release": 1.2,
        "harmonics": [1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.1],
        "formants_hz": [(700.0, 120.0), (1200.0, 160.0), (2600.0, 220.0)],
    },
    "dark_drone": {
        "mode": "subtractive", "wave": "saw", "wave2": "pulse", "wave2_semitones": -12.0, "wave2_mix": 0.45,
        "unison": 7, "detune_cents": 24.0, "stereo_spread": 0.95, "sub_mix": 0.4,
        "attack": 0.8, "decay": 0.8, "sustain": 0.9, "release": 1.8,
        "cutoff_hz": 420.0, "filter_env_hz": 650.0, "filter_attack": 1.0, "filter_sustain": 0.5,
        "resonance": 0.32, "drive": 1.4,
    },
    "supersaw_lead": {
        "mode": "subtractive", "wave": "saw", "unison": 7, "detune_cents": 18.0, "stereo_spread": 0.85,
        "sub_mix": 0.2, "attack": 0.008, "decay": 0.25, "sustain": 0.78, "release": 0.35,
        "cutoff_hz": 3600.0, "filter_env_hz": 3800.0, "filter_decay": 0.25, "filter_sustain": 0.6,
        "resonance": 0.2, "drive": 1.25,
    },
    "analog_lead": {
        "mode": "subtractive", "wave": "saw", "wave2": "pulse", "pulse_width": 0.35, "wave2_mix": 0.4,
        "unison": 3, "detune_cents": 9.0, "stereo_spread": 0.45, "vibrato_hz": 5.6, "vibrato_cents": 10.0,
        "attack": 0.012, "decay": 0.2, "sustain": 0.75, "release": 0.25,
        "cutoff_hz": 2200.0, "filter_env_hz": 2800.0, "filter_decay": 0.2, "resonance": 0.32, "drive": 1.35,
    },
    "pluck_synth": {
        "mode": "subtractive", "wave": "saw", "wave2": "triangle", "wave2_mix": 0.3,
        "unison": 3, "detune_cents": 10.0, "stereo_spread": 0.6,
        "attack": 0.003, "decay": 0.22, "sustain": 0.08, "release": 0.25,
        "cutoff_hz": 480.0, "filter_env_hz": 4600.0, "filter_decay": 0.16, "filter_sustain": 0.05,
        "resonance": 0.25, "drive": 1.15,
    },
    "acoustic_guitar": {
        "mode": "physical", "damping": 0.9965, "brightness": 0.62, "pick_pos": 0.2, "release": 0.9,
    },
    "harp": {
        "mode": "physical", "damping": 0.9978, "brightness": 0.55, "pick_pos": 0.42, "release": 1.4,
    },
    "brass_stab": {
        "mode": "subtractive", "wave": "saw", "unison": 5, "detune_cents": 12.0, "stereo_spread": 0.7,
        "sub_mix": 0.2, "attack": 0.035, "decay": 0.25, "sustain": 0.7, "release": 0.3,
        "cutoff_hz": 600.0, "filter_env_hz": 3800.0, "filter_attack": 0.045, "filter_decay": 0.3,
        "filter_sustain": 0.45, "resonance": 0.25, "drive": 1.35,
    },
    "flute_breath": {
        "mode": "subtractive", "wave": "triangle", "wave2": "sine", "wave2_mix": 0.5,
        "unison": 2, "detune_cents": 4.0, "noise_mix": 0.07, "vibrato_hz": 5.4, "vibrato_cents": 14.0,
        "attack": 0.06, "decay": 0.2, "sustain": 0.85, "release": 0.3,
        "cutoff_hz": 2800.0, "filter_env_hz": 800.0, "resonance": 0.15, "drive": 1.05,
    },
    "neuro_wobble": {
        "mode": "subtractive", "wave": "wavetable", "wt_style": "neuro", "wt_morph": 0.5,
        "unison": 5, "detune_cents": 22.0, "stereo_spread": 0.75, "sub_mix": 0.45,
        "lfo_beats": 0.5, "lfo_shape": "sine", "lfo_cutoff_hz": 1800.0,
        "attack": 0.01, "decay": 0.2, "sustain": 0.9, "release": 0.2,
        "cutoff_hz": 650.0, "filter_env_hz": 1200.0, "resonance": 0.42, "drive": 1.65,
    },
    "wavetable_pad": {
        "mode": "subtractive", "wave": "wavetable", "wt_style": "vocal", "wt_morph": 0.45,
        "unison": 5, "detune_cents": 14.0, "stereo_spread": 0.9, "sub_mix": 0.12,
        "lfo_beats": 4.0, "lfo_shape": "sine", "lfo_cutoff_hz": 600.0,
        "attack": 0.35, "decay": 0.5, "sustain": 0.85, "release": 1.1,
        "cutoff_hz": 1400.0, "filter_env_hz": 900.0, "resonance": 0.22, "drive": 1.15,
    },
    "koto_plucked": {
        "mode": "physical", "damping": 0.9945, "brightness": 0.78, "pick_pos": 0.14, "release": 0.8,
    },
    "electric_plucked": {
        "mode": "physical", "damping": 0.9972, "brightness": 0.72, "pick_pos": 0.18, "release": 1.1,
    },
    "plucked_upright": {
        "mode": "physical", "damping": 0.9935, "brightness": 0.36, "pick_pos": 0.35, "release": 0.7,
    },
    "handpan": {
        "mode": "modal", "mode_ratios": [1.0, 2.0, 3.0, 4.02, 5.1],
        "mode_amps": [1.0, 0.62, 0.32, 0.12, 0.06],
        "mode_decays": [1.9, 1.2, 0.65, 0.35, 0.18],
        "brightness": 0.78, "mallet_ms": 9.0, "release": 2.2,
    },
    "crystal_bowl": {
        "mode": "modal", "mode_ratios": [1.0, 2.756, 5.404, 8.93],
        "mode_amps": [1.0, 0.45, 0.20, 0.08],
        "mode_decays": [3.2, 2.1, 1.1, 0.5],
        "brightness": 0.82, "mallet_ms": 28.0, "release": 3.0,
    },
    "kalimba_modal": {
        "mode": "modal", "mode_ratios": [1.0, 2.92, 5.85, 6.4],
        "mode_amps": [1.0, 0.38, 0.16, 0.08],
        "mode_decays": [0.9, 0.25, 0.09, 0.06],
        "brightness": 0.85, "mallet_ms": 3.0, "release": 1.0,
    },
    "glass_lead": {
        "mode": "subtractive", "wave": "wavetable", "wt_style": "glass", "wt_morph": 0.6,
        "unison": 4, "detune_cents": 10.0, "stereo_spread": 0.75, "sub_mix": 0.15,
        "attack": 0.015, "decay": 0.35, "sustain": 0.65, "release": 0.55,
        "cutoff_hz": 2400.0, "filter_env_hz": 2800.0, "resonance": 0.22, "drive": 1.2,
    },
    "cyber_brass": {
        "mode": "subtractive", "wave": "wavetable", "wt_style": "metallic", "wt_morph": 0.55,
        "unison": 5, "detune_cents": 16.0, "stereo_spread": 0.85, "sub_mix": 0.3,
        "attack": 0.04, "decay": 0.3, "sustain": 0.8, "release": 0.45,
        "cutoff_hz": 900.0, "filter_env_hz": 3600.0, "resonance": 0.32, "drive": 1.55,
    },
}


SYNTH_PARAM_SCHEMA: Dict[str, Dict[str, Dict[str, Any]]] = {
    "common": {
        "mode": {"type": "str", "choices": ["subtractive", "fm", "physical", "modal", "additive"], "default": "subtractive", "description": "Synthesis engine mode"},
        "imperfection": {"type": "float", "range": [0.0, 1.0], "default": 0.0, "description": "Macro organic voice imperfection scaling pitch/amp jitter, drift, and breath noise"},
        "pitch_jitter_cents": {"type": "float", "range": [0.0, 100.0], "default": 0.0, "description": "Per-note random pitch offset in cents"},
        "amp_jitter": {"type": "float", "range": [0.0, 0.5], "default": 0.0, "description": "Per-note random gain variation ratio"},
        "drift_cents": {"type": "float", "range": [0.0, 50.0], "default": 0.0, "description": "Slow intra-note pitch wander in cents"},
        "breath_noise": {"type": "float", "range": [0.0, 0.25], "default": 0.0, "description": "Envelope-following bandpass breath/friction partial noise"},
        "glide_ms": {"type": "float", "range": [0.0, 2000.0], "default": 0.0, "description": "Portamento pitch glide duration in ms"},
    },
    "subtractive": {
        "wave": {"type": "str", "choices": ["saw", "square", "pulse", "triangle", "sine", "wavetable"], "default": "saw", "description": "Primary oscillator waveform"},
        "wave2": {"type": "str|null", "choices": ["saw", "square", "pulse", "triangle", "sine"], "default": None, "description": "Optional secondary oscillator"},
        "wave2_semitones": {"type": "float", "range": [-36.0, 36.0], "default": 0.0, "description": "Secondary oscillator pitch offset"},
        "wave2_mix": {"type": "float", "range": [0.0, 1.0], "default": 0.35, "description": "Secondary oscillator blend"},
        "pulse_width": {"type": "float", "range": [0.05, 0.95], "default": 0.5, "description": "Duty cycle for pulse/square wave"},
        "wt_style": {"type": "str", "choices": ["neuro", "vocal", "metallic", "glass"], "default": "neuro", "description": "Wavetable harmonic bank when wave=wavetable"},
        "wt_morph": {"type": "float", "range": [0.0, 1.0], "default": 0.5, "description": "Base wavetable morph position"},
        "unison": {"type": "int", "range": [1, 16], "default": 3, "description": "Unison voice count"},
        "detune_cents": {"type": "float", "range": [0.0, 100.0], "default": 12.0, "description": "Unison spread detune in cents"},
        "stereo_spread": {"type": "float", "range": [0.0, 1.0], "default": 0.7, "description": "Stereo pan spread across unison voices"},
        "sub_mix": {"type": "float", "range": [0.0, 1.0], "default": 0.2, "description": "Sub-octave sine blend"},
        "noise_mix": {"type": "float", "range": [0.0, 1.0], "default": 0.0, "description": "White noise floor blend"},
        "analog_drift": {"type": "float", "range": [0.0, 5.0], "default": 0.35, "description": "Per-voice oscillator phase drift"},
        "attack": {"type": "float", "range": [0.001, 10.0], "default": 0.015, "description": "Amp attack (s)"},
        "decay": {"type": "float", "range": [0.005, 10.0], "default": 0.3, "description": "Amp decay (s)"},
        "sustain": {"type": "float", "range": [0.0, 1.0], "default": 0.7, "description": "Amp sustain level"},
        "release": {"type": "float", "range": [0.005, 10.0], "default": 0.35, "description": "Amp release (s)"},
        "cutoff_hz": {"type": "float", "range": [35.0, 20000.0], "default": 2400.0, "description": "Lowpass base cutoff (Hz)"},
        "filter_env_hz": {"type": "float", "range": [0.0, 18000.0], "default": 3200.0, "description": "Filter envelope sweep depth (Hz)"},
        "filter_attack": {"type": "float", "range": [0.001, 10.0], "default": 0.01, "description": "Filter attack (s)"},
        "filter_decay": {"type": "float", "range": [0.005, 10.0], "default": 0.35, "description": "Filter decay (s)"},
        "filter_sustain": {"type": "float", "range": [0.0, 1.0], "default": 0.25, "description": "Filter sustain level"},
        "filter_release": {"type": "float", "range": [0.005, 10.0], "default": 0.35, "description": "Filter release (s)"},
        "resonance": {"type": "float", "range": [0.0, 0.95], "default": 0.22, "description": "Filter resonance"},
        "drive": {"type": "float", "range": [1.0, 5.0], "default": 1.15, "description": "Pre-filter tanh drive"},
        "filter_slope": {"type": "int", "choices": [12, 24], "default": 24, "description": "Ladder lowpass slope in dB/oct"},
        "keytrack": {"type": "float", "range": [0.0, 1.0], "default": 0.35, "description": "Filter cutoff keyboard tracking"},
        "vibrato_hz": {"type": "float", "range": [0.0, 20.0], "default": 0.0, "description": "Delayed vibrato rate (Hz)"},
        "vibrato_cents": {"type": "float", "range": [0.0, 100.0], "default": 0.0, "description": "Vibrato depth in cents"},
        "lfo_rate_hz": {"type": "float", "range": [0.0, 40.0], "default": 0.0, "description": "Free-running LFO rate (Hz)"},
        "lfo_beats": {"type": "float", "range": [0.0625, 32.0], "default": 0.0, "description": "Tempo-synced LFO period in beats"},
        "lfo_shape": {"type": "str", "choices": ["sine", "tri", "saw", "square"], "default": "sine", "description": "LFO waveform"},
        "lfo_cutoff_hz": {"type": "float", "range": [-10000.0, 10000.0], "default": 0.0, "description": "LFO filter cutoff depth (Hz)"},
        "lfo_amp": {"type": "float", "range": [0.0, 1.0], "default": 0.0, "description": "LFO tremolo depth"},
        "lfo_pitch_cents": {"type": "float", "range": [-200.0, 200.0], "default": 0.0, "description": "LFO pitch depth in cents"},
    },
    "fm": {
        "attack": {"type": "float", "range": [0.001, 10.0], "default": 0.004, "description": "Amp attack (s)"},
        "decay": {"type": "float", "range": [0.005, 10.0], "default": 0.8, "description": "Amp decay (s)"},
        "sustain": {"type": "float", "range": [0.0, 1.0], "default": 0.25, "description": "Amp sustain level"},
        "release": {"type": "float", "range": [0.005, 10.0], "default": 0.5, "description": "Amp release (s)"},
        "mod1_ratio": {"type": "float", "range": [0.1, 32.0], "default": 1.0, "description": "Primary modulator frequency ratio"},
        "mod1_index": {"type": "float", "range": [0.0, 15.0], "default": 2.2, "description": "Primary FM modulation index"},
        "mod1_decay": {"type": "float", "range": [0.005, 10.0], "default": 0.45, "description": "Primary modulator envelope decay (s)"},
        "mod1_feedback": {"type": "float", "range": [0.0, 1.0], "default": 0.12, "description": "Primary modulator self-feedback amount"},
        "mod2_ratio": {"type": "float", "range": [0.1, 32.0], "default": 14.0, "description": "Transient modulator frequency ratio"},
        "mod2_index": {"type": "float", "range": [0.0, 15.0], "default": 0.6, "description": "Transient FM modulation index"},
        "mod2_decay": {"type": "float", "range": [0.003, 10.0], "default": 0.06, "description": "Transient modulator decay (s)"},
        "car2_ratio": {"type": "float", "range": [0.1, 16.0], "default": 2.0, "description": "Secondary carrier frequency ratio"},
        "car2_mix": {"type": "float", "range": [0.0, 1.0], "default": 0.2, "description": "Secondary carrier blend"},
        "stereo_detune_hz": {"type": "float", "range": [0.0, 20.0], "default": 0.6, "description": "Left/right carrier frequency offset (Hz)"},
        "tremolo_hz": {"type": "float", "range": [0.0, 20.0], "default": 0.0, "description": "Stereo panning tremolo rate (Hz)"},
        "tremolo_depth": {"type": "float", "range": [0.0, 1.0], "default": 0.0, "description": "Stereo tremolo depth"},
        "cutoff_hz": {"type": "float", "range": [50.0, 20000.0], "default": 18000.0, "description": "Post-FM lowpass cutoff (Hz)"},
        "drive": {"type": "float", "range": [1.0, 5.0], "default": 1.1, "description": "Output tanh drive"},
    },
    "physical": {
        "damping": {"type": "float", "range": [0.90, 0.9995], "default": 0.996, "description": "String loop feedback damping"},
        "brightness": {"type": "float", "range": [0.05, 0.95], "default": 0.55, "description": "Pluck excitation and loop brightness"},
        "pick_pos": {"type": "float", "range": [0.05, 0.5], "default": 0.22, "description": "Comb pluck position along string"},
        "release": {"type": "float", "range": [0.05, 10.0], "default": 0.8, "description": "Tail decay time after note off (s)"},
    },
    "modal": {
        "mode_ratios": {"type": "list[float]", "default": [1.0, 2.0, 3.0, 4.18, 5.42], "description": "Resonant partial frequency ratios"},
        "mode_amps": {"type": "list[float]", "default": [1.0, 0.55, 0.28, 0.14, 0.08], "description": "Per-mode initial amplitudes"},
        "mode_decays": {"type": "list[float]", "default": [1.6, 0.95, 0.55, 0.30, 0.18], "description": "Per-mode decay time constants (s)"},
        "brightness": {"type": "float", "range": [0.1, 1.0], "default": 0.7, "description": "High-mode rolloff and mallet click brightness"},
        "mallet_ms": {"type": "float", "range": [0.5, 100.0], "default": 6.0, "description": "Mallet strike rise time (ms)"},
        "release": {"type": "float", "range": [0.05, 10.0], "default": 1.8, "description": "Resonator tail window (s)"},
    },
    "additive": {
        "attack": {"type": "float", "range": [0.001, 10.0], "default": 0.25, "description": "Amp attack (s)"},
        "decay": {"type": "float", "range": [0.005, 10.0], "default": 0.4, "description": "Amp decay (s)"},
        "sustain": {"type": "float", "range": [0.0, 1.0], "default": 0.8, "description": "Amp sustain level"},
        "release": {"type": "float", "range": [0.005, 10.0], "default": 0.9, "description": "Amp release (s)"},
        "harmonics": {"type": "list[float]", "default": [1.0, 0.5, 0.35, 0.2, 0.15, 0.1, 0.06, 0.04], "description": "Harmonic partial amplitudes"},
        "formants_hz": {"type": "list[[float, float]]|null", "default": None, "description": "Optional list of [center_hz, bandwidth_hz] vocal formants"},
    },
}


def _apply_pitch_drift(stereo: np.ndarray, sr: int, drift_cents: float, rng: np.random.Generator) -> np.ndarray:
    n = stereo.shape[1]
    if n < 32 or drift_cents <= 1e-4:
        return stereo
    t = np.arange(n, dtype=np.float64) / sr
    r1 = 0.6 + rng.random() * 0.9
    r2 = 2.1 + rng.random() * 1.4
    p1 = rng.random() * 2.0 * np.pi
    p2 = rng.random() * 2.0 * np.pi
    cents_curve = drift_cents * (0.65 * np.sin(2.0 * np.pi * r1 * t + p1) + 0.35 * np.sin(2.0 * np.pi * r2 * t + p2))
    speeds = 2.0 ** (cents_curve / 1200.0)
    pos = np.clip(np.cumsum(speeds) - 1.0, 0.0, max(0.0, n - 1.001))
    idx = np.arange(n, dtype=np.float64)
    l = np.interp(pos, idx, stereo[0]).astype(np.float32)
    r = np.interp(pos, idx, stereo[1]).astype(np.float32)
    return np.stack([l, r], axis=0)


def _apply_breath_noise(stereo: np.ndarray, sr: int, amount: float, rng: np.random.Generator) -> np.ndarray:
    n = stereo.shape[1]
    if n < 32 or amount <= 1e-5:
        return stereo
    mono_abs = 0.5 * (np.abs(stereo[0]) + np.abs(stereo[1]))
    win = max(16, int(0.015 * sr))
    ker = np.ones(win, dtype=np.float32) / float(win)
    env = np.convolve(mono_abs, ker, mode="same")
    peak_env = float(np.max(env)) + 1e-6
    env_norm = env / peak_env
    nyq = sr * 0.5
    b, a = signal.butter(2, [np.clip(700.0 / nyq, 0.01, 0.4), np.clip(4800.0 / nyq, 0.1, 0.95)], btype="band")
    nl = signal.lfilter(b, a, rng.normal(0.0, 1.0, n)).astype(np.float32)
    nr = signal.lfilter(b, a, rng.normal(0.0, 1.0, n)).astype(np.float32)
    breath = np.stack([nl, nr], axis=0) * (env_norm * peak_env * float(amount))[None, :]
    return (stereo + breath).astype(np.float32)


def render_synth_note(
    midi_note: float,
    dur_sec: float,
    velocity: float,
    sr: int,
    preset: str = "warm_pad",
    params: Dict[str, Any] | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Render a stereo (2, N) float32 studio synth note."""
    if rng is None:
        rng = np.random.default_rng()
    cfg = dict(SYNTH_PRESETS.get(preset, SYNTH_PRESETS["warm_pad"]))
    if params:
        cfg.update(params)

    imp = float(np.clip(cfg.get("imperfection", 0.0), 0.0, 1.0))
    pitch_jitter_cents = float(cfg.get("pitch_jitter_cents", 5.0 * imp if imp > 0.0 else 0.0))
    amp_jitter = float(cfg.get("amp_jitter", 0.08 * imp if imp > 0.0 else 0.0))
    drift_cents = float(cfg.get("drift_cents", 4.0 * imp if imp > 0.0 else 0.0))
    breath_noise = float(cfg.get("breath_noise", 0.015 * imp if imp > 0.0 else 0.0))

    effective_midi = float(midi_note)
    if pitch_jitter_cents > 1e-4:
        effective_midi += float(rng.uniform(-pitch_jitter_cents, pitch_jitter_cents)) / 100.0

    freq = midi_to_freq(effective_midi)
    mode = cfg.get("mode", "subtractive")

    if mode == "fm":
        audio = _synth_fm(freq, dur_sec, velocity, sr, cfg, rng)
    elif mode == "physical":
        audio = _synth_physical_pluck(freq, dur_sec, velocity, sr, cfg, rng)
    elif mode == "modal":
        audio = _synth_modal(freq, dur_sec, velocity, sr, cfg, rng)
    elif mode == "additive":
        audio = _synth_additive(freq, dur_sec, velocity, sr, cfg, rng)
    else:
        audio = _synth_subtractive(freq, dur_sec, velocity, sr, cfg, rng)

    if drift_cents > 1e-4:
        audio = _apply_pitch_drift(audio, sr, drift_cents, rng)
    if breath_noise > 1e-5:
        audio = _apply_breath_noise(audio, sr, breath_noise, rng)
    if amp_jitter > 1e-4:
        gain = float(1.0 + rng.uniform(-amp_jitter, amp_jitter))
        audio = (audio * gain).astype(np.float32)

    return audio
