"""Universal multi-layer SFX pipeline with 22 studio archetypes and batch variation generator."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy import signal

from ..schema import CurveBindingSpec, CurvePointSpec, CurveSpec, FxUnitSpec, SfxAssetSpec, SfxLayerSpec
from .sampler import load_audio_stereo
from .synth import _dynamic_lowpass

SFX_ARCHETYPES = [
    "cinematic_impact", "explosion", "whoosh", "laser", "plasma_blast",
    "ui_click", "ui_confirm", "ui_error", "sword_clash", "magic_cast",
    "footstep_gravel", "footstep_wood", "thunder", "rain_loop", "wind_loop",
    "fire_loop", "sci_fi_door", "riser", "downlifter", "glitch_burst",
    "engine_hum", "engine_start", "bass_boom",
]


def _colored_noise(n: int, color: str, rng: np.random.Generator) -> np.ndarray:
    """Generate white, pink, or brown noise."""
    white = rng.normal(0.0, 1.0, n).astype(np.float64)
    if color == "white":
        return white.astype(np.float32)
    freqs = np.fft.rfftfreq(n)
    freqs[0] = 1.0
    spec = np.fft.rfft(white)
    if color == "pink":
        spec /= np.sqrt(freqs)
    elif color == "brown":
        spec /= freqs
    spec[0] = 0.0
    out = np.fft.irfft(spec, n=n)
    out /= np.max(np.abs(out)) + 1e-9
    return out.astype(np.float32)


def _butter_filter(x: np.ndarray, sr: int, btype: str, cutoff: float | Tuple[float, float], order: int = 2) -> np.ndarray:
    nyq = sr * 0.5
    if isinstance(cutoff, (list, tuple)):
        wn = [np.clip(cutoff[0] / nyq, 0.0008, 0.98), np.clip(cutoff[1] / nyq, 0.0016, 0.99)]
    else:
        wn = np.clip(cutoff / nyq, 0.0008, 0.99)
    b, a = signal.butter(order, wn, btype=btype)
    return signal.lfilter(b, a, x).astype(np.float32)


def _pan_stereo(mono_or_stereo: np.ndarray, pan: float) -> np.ndarray:
    ang = (np.clip(pan, -1.0, 1.0) + 1.0) * 0.25 * np.pi
    if mono_or_stereo.ndim == 1:
        return np.stack([mono_or_stereo * np.cos(ang), mono_or_stereo * np.sin(ang)], axis=0).astype(np.float32)
    return np.stack([mono_or_stereo[0] * np.cos(ang) * 1.414, mono_or_stereo[1] * np.sin(ang) * 1.414], axis=0).astype(np.float32)


def _eval_curves(
    curves: Dict[str, CurveSpec | List[CurvePointSpec]],
    total_samples: int,
    sr: int,
    rng: np.random.Generator,
) -> Dict[str, np.ndarray]:
    if not curves or total_samples <= 0:
        return {}
    t_arr = np.arange(total_samples, dtype=np.float64) / sr
    evaluated: Dict[str, np.ndarray] = {}
    for name, raw_spec in curves.items():
        spec = CurveSpec(points=raw_spec) if isinstance(raw_spec, list) else raw_spec
        if not spec.points:
            evaluated[name] = np.zeros(total_samples, dtype=np.float64)
            continue
        pts = sorted(spec.points, key=lambda pt: pt.t)
        xs = np.array([pt.t for pt in pts], dtype=np.float64)
        ys = np.array([pt.value for pt in pts], dtype=np.float64)
        arr = np.interp(t_arr, xs, ys)
        if spec.smooth_ms > 0.5:
            win = min(total_samples, max(3, int((spec.smooth_ms / 1000.0) * sr)))
            tau_n = max(1.0, win / 3.0)
            alpha = 1.0 - np.exp(-1.0 / tau_n)
            arr = signal.lfilter([alpha], [1.0, -(1.0 - alpha)], arr, axis=0)
            arr[:min(len(arr), 4)] = ys[0]
        if spec.jitter > 0.0:
            raw_noise = rng.normal(0.0, 1.0, total_samples).astype(np.float32)
            wander = _butter_filter(raw_noise, sr, "low", min(sr * 0.45, spec.jitter_hz), order=2).astype(np.float64)
            wander /= float(np.std(wander)) + 1e-6
            arr = arr * (1.0 + spec.jitter * np.clip(wander, -2.5, 2.5))
        evaluated[name] = arr
    return evaluated


def _resolve_binding(
    layer: SfxLayerSpec,
    param_name: str,
    curve_arrays: Optional[Dict[str, np.ndarray]],
    offset_n: int,
    n: int,
) -> Optional[np.ndarray]:
    if not curve_arrays or param_name not in layer.bind:
        return None
    b = layer.bind[param_name]
    if b.curve not in curve_arrays:
        return None
    src = curve_arrays[b.curve]
    end = offset_n + n
    if offset_n >= len(src):
        raw = np.full(n, src[-1] if len(src) else 0.0, dtype=np.float64)
    elif end <= len(src):
        raw = src[offset_n:end].astype(np.float64)
    else:
        seg = src[offset_n:]
        raw = np.pad(seg, (0, end - len(src)), mode="edge").astype(np.float64)

    if abs(b.power - 1.0) > 1e-6:
        val = b.offset + b.scale * (np.maximum(0.0, raw) ** b.power)
    else:
        val = b.offset + b.scale * raw
    if b.min_val is not None:
        val = np.maximum(val, float(b.min_val))
    if b.max_val is not None:
        val = np.minimum(val, float(b.max_val))
    return val


def _apply_peak_body(mono: np.ndarray, sr: int, freq_hz: float, q: float, gain: float) -> np.ndarray:
    if freq_hz >= sr * 0.45 or freq_hz <= 20.0:
        return np.zeros_like(mono)
    b, a = signal.iirpeak(freq_hz, max(0.5, q), fs=sr)
    return (signal.lfilter(b, a, mono) * gain).astype(np.float64)


def _apply_pipe_comb(mono: np.ndarray, sr: int, pipe_ms: float, feedback: float) -> np.ndarray:
    if pipe_ms <= 0.3 or feedback <= 1e-4:
        return mono
    delay_samples = max(4, int(round(pipe_ms * sr / 1000.0)))
    fb = float(np.clip(feedback, 0.0, 0.78))
    a = np.zeros(delay_samples + 1, dtype=np.float64)
    a[0] = 1.0
    a[-1] = -fb * 0.65
    a[-2] = -fb * 0.35
    return signal.lfilter([1.0], a, mono).astype(np.float64)


def _render_layer(
    layer: SfxLayerSpec,
    sr: int,
    rng: np.random.Generator,
    var_scale: float = 0.0,
    curve_arrays: Optional[Dict[str, np.ndarray]] = None,
    offset_n: int = 0,
) -> np.ndarray:
    """Render one procedural or sampled SFX layer into stereo (2, N)."""
    p = dict(layer.params)
    pitch_mul = float(2.0 ** (rng.normal(0.0, var_scale * 1.5) / 12.0)) if var_scale > 0 else 1.0
    dur = max(0.015, layer.duration_sec * (1.0 + rng.normal(0.0, var_scale * 0.12) if var_scale > 0 else 1.0))
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr
    kind = layer.kind

    if kind == "sub_drop":
        f_start = float(p.get("start_hz", 140.0)) * pitch_mul
        f_end = float(p.get("end_hz", 32.0)) * pitch_mul
        tau = float(p.get("pitch_tau", dur * 0.28))
        f_inst = f_end + (f_start - f_end) * np.exp(-t / max(0.005, tau))
        sig = np.sin(2.0 * np.pi * np.cumsum(f_inst) / sr)
        env = np.minimum(1.0, t / max(0.002, float(p.get("attack", 0.004)))) * np.exp(-t / (dur * 0.42))
        drive = float(p.get("drive", 1.8))
        sig = np.tanh(sig * env * drive) / np.tanh(drive)
        stereo = _pan_stereo(sig.astype(np.float32), layer.pan)

    elif kind == "noise_burst":
        color = p.get("color", "pink")
        nl = _colored_noise(n, color, rng)
        nr = _colored_noise(n, color, rng)
        cutoff_arr = _resolve_binding(layer, "cutoff_hz", curve_arrays, offset_n, n)
        if cutoff_arr is not None:
            lo = float(p.get("low_hz", 45.0)) * pitch_mul
            if lo > 25.0:
                nl = _butter_filter(nl, sr, "high", lo)
                nr = _butter_filter(nr, sr, "high", lo)
            att = float(p.get("attack", 0.004))
            dec = float(p.get("decay", dur * 0.35))
            env = np.minimum(1.0, t / max(0.001, att)) * np.exp(-t / max(0.005, dec))
            stereo = np.stack([nl * env, nr * env], axis=0).astype(np.float32)
            stereo = _dynamic_lowpass(stereo, sr, cutoff_arr.astype(np.float32), resonance=0.18, drive=1.0)
        else:
            lo = float(p.get("low_hz", 120.0)) * pitch_mul
            hi = float(p.get("high_hz", 6500.0)) * pitch_mul
            if hi < sr * 0.48 and lo > 25.0:
                nl = _butter_filter(nl, sr, "band", (lo, hi))
                nr = _butter_filter(nr, sr, "band", (lo, hi))
            elif hi < sr * 0.48:
                nl = _butter_filter(nl, sr, "low", hi)
                nr = _butter_filter(nr, sr, "low", hi)
            att = float(p.get("attack", 0.004))
            dec = float(p.get("decay", dur * 0.35))
            env = np.minimum(1.0, t / max(0.001, att)) * np.exp(-t / max(0.005, dec))
            stereo = np.stack([nl * env, nr * env], axis=0).astype(np.float32)

    elif kind == "tonal_sweep":
        freq_arr = _resolve_binding(layer, "freq_hz", curve_arrays, offset_n, n)
        if freq_arr is not None:
            f_inst = np.maximum(15.0, freq_arr * pitch_mul)
        else:
            f0 = float(p.get("start_hz", 900.0)) * pitch_mul
            f1 = float(p.get("end_hz", 180.0)) * pitch_mul
            curve = p.get("curve", "exp")
            if curve == "exp":
                f_inst = f0 * ((f1 / max(1.0, f0)) ** (t / max(1e-6, dur)))
            else:
                f_inst = np.linspace(f0, f1, n)
        ph = 2.0 * np.pi * np.cumsum(f_inst) / sr
        wave = p.get("wave", "sine")
        if wave == "saw":
            sig = signal.sawtooth(ph)
        elif wave == "square":
            sig = np.sign(np.sin(ph))
        else:
            sig = np.sin(ph)
        att = float(p.get("attack", 0.005))
        rel = float(p.get("release", dur * 0.4))
        env = np.minimum(1.0, t / max(0.001, att)) * np.exp(-np.maximum(0.0, t - (dur - rel)) / max(0.005, rel * 0.4))
        stereo = _pan_stereo((sig * env).astype(np.float32), layer.pan)

    elif kind == "metallic_ring":
        base = float(p.get("base_hz", 620.0)) * pitch_mul
        ratios = p.get("ratios", [1.0, 1.47, 2.09, 2.86, 3.74, 4.91, 6.13])
        sl = np.zeros(n, dtype=np.float64)
        sr_ch = np.zeros(n, dtype=np.float64)
        for idx, r in enumerate(ratios):
            f = base * r
            if f > sr * 0.46:
                continue
            tau = dur * (0.45 / (1.0 + 0.35 * idx))
            amp = 1.0 / (1.0 + 0.4 * idx)
            det = rng.uniform(-0.35, 0.35)
            sl += amp * np.sin(2.0 * np.pi * (f + det) * t) * np.exp(-t / max(0.01, tau))
            sr_ch += amp * np.sin(2.0 * np.pi * (f - det) * t) * np.exp(-t / max(0.01, tau))
        peak = max(np.max(np.abs(sl)), np.max(np.abs(sr_ch))) + 1e-9
        stereo = np.stack([(sl / peak).astype(np.float32), (sr_ch / peak).astype(np.float32)], axis=0)

    elif kind == "modal_hit":
        base = float(p.get("base_hz", 240.0)) * pitch_mul
        modes = p.get("modes", [1.0, 2.32, 3.85, 5.12])
        sig = np.zeros(n, dtype=np.float64)
        for i, m in enumerate(modes):
            sig += (0.8 ** i) * np.sin(2.0 * np.pi * base * m * t) * np.exp(-t / (dur * (0.28 / (i + 1))))
        click = _butter_filter(rng.normal(0, 1, n), sr, "band", (800, 5000)) * np.exp(-t / 0.008) * 0.5
        sig = np.tanh((sig + click) * 1.35)
        stereo = _pan_stereo(sig.astype(np.float32), layer.pan)

    elif kind == "whoosh":
        nl = _colored_noise(n, "pink", rng)
        nr = _colored_noise(n, "pink", rng)
        f_min = float(p.get("min_hz", 180.0)) * pitch_mul
        f_max = float(p.get("max_hz", 3600.0)) * pitch_mul
        peak_pos = float(p.get("peak_pos", 0.5))
        bell = np.sin(np.pi * np.clip(t / dur, 0.0, 1.0)) ** 1.6
        out = np.zeros((2, n), dtype=np.float32)
        block = 512
        for i in range(0, n, block):
            e = min(i + block, n)
            frac = ((i + e) * 0.5) / n
            env_f = np.exp(-((frac - peak_pos) ** 2) / 0.09)
            fc = f_min + (f_max - f_min) * env_f
            lo = max(40.0, fc * 0.55)
            hi = min(sr * 0.47, fc * 1.6)
            out[0, i:e] = _butter_filter(nl[i:e], sr, "band", (lo, hi))
            out[1, i:e] = _butter_filter(nr[i:e], sr, "band", (lo, hi))
        pan_sweep = np.linspace(-0.7, 0.7, n) if p.get("pan_sweep", True) else np.full(n, layer.pan)
        ang = (pan_sweep + 1.0) * 0.25 * np.pi
        out[0] *= (bell * np.cos(ang)).astype(np.float32)
        out[1] *= (bell * np.sin(ang)).astype(np.float32)
        stereo = out

    elif kind == "fm_zap":
        f0 = float(p.get("start_hz", 1800.0)) * pitch_mul
        f1 = float(p.get("end_hz", 140.0)) * pitch_mul
        mod_hz = float(p.get("mod_hz", 240.0)) * pitch_mul
        mod_idx = float(p.get("mod_index", 6.0))
        f_inst = f0 * ((f1 / max(1.0, f0)) ** (t / max(1e-6, dur)))
        mod = mod_idx * np.exp(-t / (dur * 0.5)) * np.sin(2.0 * np.pi * mod_hz * t)
        sig = np.sin(2.0 * np.pi * np.cumsum(f_inst) / sr + mod)
        env = np.minimum(1.0, t / 0.002) * np.exp(-t / (dur * 0.4))
        stereo = _pan_stereo(np.tanh(sig * env * 1.6).astype(np.float32), layer.pan)

    elif kind == "crackles":
        density = float(p.get("density", 45.0))
        n_pops = max(3, int(dur * density))
        sl = np.zeros(n, dtype=np.float32)
        sr_ch = np.zeros(n, dtype=np.float32)
        for _ in range(n_pops):
            pos = int(rng.integers(0, max(1, n - 64)))
            amp = rng.uniform(0.15, 1.0) ** 2
            plen = int(rng.integers(12, 90))
            pop = rng.normal(0, 1, plen) * np.exp(-np.arange(plen) / (plen * 0.25))
            pan = rng.uniform(-0.85, 0.85)
            ang = (pan + 1.0) * 0.25 * np.pi
            end = min(n, pos + plen)
            sl[pos:end] += (pop[:end - pos] * amp * np.cos(ang)).astype(np.float32)
            sr_ch[pos:end] += (pop[:end - pos] * amp * np.sin(ang)).astype(np.float32)
        stereo = np.stack([_butter_filter(sl, sr, "high", 1200.0), _butter_filter(sr_ch, sr, "high", 1200.0)], axis=0)

    elif kind == "granular_texture":
        nl = _colored_noise(n, p.get("color", "pink"), rng)
        nr = _colored_noise(n, p.get("color", "pink"), rng)
        mod_hz = float(p.get("mod_hz", 6.0))
        lfo_l = 0.65 + 0.35 * np.sin(2.0 * np.pi * mod_hz * t + rng.random() * 6.28)
        lfo_r = 0.65 + 0.35 * np.sin(2.0 * np.pi * (mod_hz * 1.13) * t + rng.random() * 6.28)
        lo = float(p.get("low_hz", 200.0))
        hi = float(p.get("high_hz", 4200.0))
        sl = _butter_filter(nl, sr, "band", (lo, hi)) * lfo_l
        sr_ch = _butter_filter(nr, sr, "band", (lo, hi)) * lfo_r
        fade = np.minimum(1.0, t / 0.08) * np.minimum(1.0, (dur - t) / 0.12)
        stereo = np.stack([(sl * fade).astype(np.float32), (sr_ch * fade).astype(np.float32)], axis=0)
        cutoff_arr = _resolve_binding(layer, "cutoff_hz", curve_arrays, offset_n, n)
        if cutoff_arr is not None:
            stereo = _dynamic_lowpass(stereo, sr, cutoff_arr.astype(np.float32), resonance=0.2, drive=1.0)

    elif kind == "pulse_train":
        rate_arr = _resolve_binding(layer, "rate_hz", curve_arrays, offset_n, n)
        if rate_arr is None:
            rate_arr = np.full(n, float(p.get("rate_hz", 25.0)) * pitch_mul, dtype=np.float64)
        else:
            rate_arr = np.maximum(0.5, rate_arr * pitch_mul)
        phase = np.cumsum(rate_arr / sr)
        triggers = np.flatnonzero(np.floor(phase[1:]) > np.floor(phase[:-1])) + 1
        pulse_ms = float(p.get("pulse_ms", 14.0))
        att_ms = float(p.get("attack_ms", 1.2))
        roughness = float(p.get("roughness", 0.22))
        noise_mix = float(p.get("noise_mix", 0.24))
        stereo_spread = float(np.clip(p.get("stereo_spread", 0.06), 0.0, 1.0))
        pulse_n = max(16, int((pulse_ms * 3.2 / 1000.0) * sr))
        tp = np.arange(pulse_n, dtype=np.float64) / sr
        tau_p = max(0.002, pulse_ms / 1000.0)
        tau_a = max(0.0005, att_ms / 1000.0)
        body_hz = float(p.get("body_hz", 92.0)) * pitch_mul
        growl_hz = float(p.get("growl_hz", 240.0)) * pitch_mul
        bark_hz = float(p.get("bark_hz", 950.0)) * pitch_mul
        snap = float(p.get("snap", 0.28))
        thump = (
            np.sin(2.0 * np.pi * (body_hz * 0.9) * tp) * 0.75
            + 0.48 * np.sin(2.0 * np.pi * (body_hz * 1.95) * tp)
            + 0.22 * np.sin(2.0 * np.pi * (body_hz * 3.05) * tp)
            + snap * np.exp(-tp / 0.0014)
        ) * np.exp(-tp / tau_p) * (1.0 - np.exp(-tp / tau_a))
        excite_core = np.zeros(n, dtype=np.float64)
        turb_color = str(p.get("noise_color", "pink"))
        turb_core = _colored_noise(n, turb_color, rng).astype(np.float64)
        burst_env = np.exp(-tp / max(0.002, tau_p * 0.72)) * (1.0 - np.exp(-tp / tau_a))
        for trig_i, pos in enumerate(triggers):
            end = min(n, pos + pulse_n)
            seg_n = end - pos
            if seg_n <= 4:
                continue
            amp_j = max(0.25, 1.0 + float(rng.normal(0.0, roughness)))
            stagger = 0.84 if (trig_i % 2 == 0) else 1.12
            th = thump[:seg_n] * amp_j * stagger
            be = burst_env[:seg_n] * amp_j * stagger
            excite_core[pos:end] += (1.0 - noise_mix) * th + noise_mix * be * (0.08 + 1.2 * turb_core[pos:end])
        if stereo_spread > 1e-4:
            turb_diff = _colored_noise(n, turb_color, rng).astype(np.float64) * 0.08 * stereo_spread
            excite_l = excite_core + turb_diff
            excite_r = excite_core - turb_diff
        else:
            excite_l = excite_core
            excite_r = excite_core

        pipe_ms = float(p.get("pipe_ms", 0.0))
        pipe_fb = float(p.get("pipe_feedback", 0.48))
        pipe_l = _apply_pipe_comb(excite_l, sr, pipe_ms, pipe_fb) if pipe_ms > 0.3 else excite_l
        pipe_r = _apply_pipe_comb(excite_r, sr, pipe_ms, pipe_fb) if pipe_ms > 0.3 else excite_r

        l_shaped = (
            pipe_l * 0.58
            + _apply_peak_body(pipe_l, sr, body_hz, float(p.get("body_q", 1.8)), 0.72)
            + _apply_peak_body(pipe_l, sr, growl_hz, float(p.get("growl_q", 1.7)), 0.88)
            + _apply_peak_body(pipe_l, sr, bark_hz, 1.3, float(p.get("bark_gain", 0.72)))
        )
        r_shaped = (
            pipe_r * 0.58
            + _apply_peak_body(pipe_r, sr, body_hz, float(p.get("body_q", 1.8)), 0.72)
            + _apply_peak_body(pipe_r, sr, growl_hz, float(p.get("growl_q", 1.7)), 0.88)
            + _apply_peak_body(pipe_r, sr, bark_hz, 1.3, float(p.get("bark_gain", 0.72)))
        )
        drive = float(p.get("drive", 2.4))
        stereo = np.stack([l_shaped, r_shaped], axis=0).astype(np.float32)
        stereo = (np.where(stereo >= 0.0, np.tanh(stereo * drive), np.tanh(stereo * drive * 0.78) / 0.78) / max(1.0, float(np.tanh(drive)))).astype(np.float32)
        cutoff_arr = _resolve_binding(layer, "cutoff_hz", curve_arrays, offset_n, n)
        if cutoff_arr is not None:
            stereo = _dynamic_lowpass(stereo, sr, cutoff_arr.astype(np.float32), resonance=0.22, drive=1.0)
        else:
            cutoff_hz = float(p.get("cutoff_hz", 2400.0))
            if cutoff_hz < sr * 0.46:
                stereo = np.stack([
                    _butter_filter(stereo[0], sr, "low", cutoff_hz),
                    _butter_filter(stereo[1], sr, "low", cutoff_hz),
                ], axis=0)
        stereo = _pan_stereo(stereo, layer.pan)

    elif kind == "drone":
        f0 = float(p.get("base_hz", 55.0)) * pitch_mul
        sl = np.zeros(n, dtype=np.float64)
        sr_ch = np.zeros(n, dtype=np.float64)
        for k in range(1, 7):
            det = rng.uniform(-0.6, 0.6)
            lfo = 1.0 + 0.12 * np.sin(2.0 * np.pi * (0.2 + 0.15 * k) * t)
            sl += (1.0 / k) * lfo * np.sin(2.0 * np.pi * (f0 * k + det) * t)
            sr_ch += (1.0 / k) * lfo * np.sin(2.0 * np.pi * (f0 * k - det) * t)
        fade = np.minimum(1.0, t / 0.15) * np.minimum(1.0, (dur - t) / 0.2)
        stereo = np.stack([np.tanh(sl * fade * 0.7).astype(np.float32), np.tanh(sr_ch * fade * 0.7).astype(np.float32)], axis=0)

    elif kind == "sample":
        path = p.get("path")
        if not path:
            raise ValueError("SFX layer kind='sample' requires params.path")
        audio = load_audio_stereo(path, sr)
        stereo = audio[:, :n] if audio.shape[1] >= n else np.pad(audio, ((0, 0), (0, n - audio.shape[1])))

    else:
        stereo = np.zeros((2, n), dtype=np.float32)

    amp_arr = _resolve_binding(layer, "amp", curve_arrays, offset_n, n)
    if amp_arr is not None:
        stereo = (stereo * np.clip(amp_arr, 0.0, 4.0).astype(np.float32)[None, :]).astype(np.float32)

    gain = float(10.0 ** (layer.gain_db / 20.0))
    return (stereo * gain).astype(np.float32)


def _archetype_layers(name: str, dur: float | None, p: Dict[str, Any]) -> List[SfxLayerSpec]:
    """Expand a built-in SFX archetype into multi-layer studio sound design recipes."""
    a = name.lower().strip()

    if a == "cinematic_impact":
        d = dur or 2.8
        return [
            SfxLayerSpec(name="sub_boom", kind="sub_drop", duration_sec=d, gain_db=0.0, params={"start_hz": 135, "end_hz": 30, "drive": 2.2}),
            SfxLayerSpec(name="crack_transient", kind="noise_burst", duration_sec=0.18, gain_db=-1.0, params={"color": "white", "low_hz": 1200, "high_hz": 11000, "attack": 0.001, "decay": 0.04}),
            SfxLayerSpec(name="metal_body", kind="metallic_ring", duration_sec=d * 0.8, gain_db=-8.0, params={"base_hz": 195}),
            SfxLayerSpec(name="rumble_tail", kind="noise_burst", duration_sec=d, offset_sec=0.02, gain_db=-4.0, params={"color": "brown", "low_hz": 30, "high_hz": 320, "attack": 0.02, "decay": d * 0.45}),
        ]

    if a == "explosion":
        d = dur or 3.2
        return [
            SfxLayerSpec(name="blast_sub", kind="sub_drop", duration_sec=d * 0.9, gain_db=1.0, params={"start_hz": 160, "end_hz": 26, "drive": 2.8}),
            SfxLayerSpec(name="fireball_roar", kind="noise_burst", duration_sec=d, gain_db=0.0, params={"color": "brown", "low_hz": 35, "high_hz": 900, "attack": 0.004, "decay": d * 0.42}),
            SfxLayerSpec(name="shockwave_crack", kind="noise_burst", duration_sec=0.22, gain_db=-1.5, params={"color": "white", "low_hz": 900, "high_hz": 9000, "attack": 0.001, "decay": 0.05}),
            SfxLayerSpec(name="debris", kind="crackles", duration_sec=d * 0.85, offset_sec=0.08, gain_db=-7.0, params={"density": 55.0}),
        ]

    if a == "whoosh":
        d = dur or 1.1
        return [
            SfxLayerSpec(name="air_sweep", kind="whoosh", duration_sec=d, gain_db=0.0, params={"min_hz": 160, "max_hz": 4200, "peak_pos": 0.48}),
            SfxLayerSpec(name="sub_air", kind="whoosh", duration_sec=d, gain_db=-5.0, params={"min_hz": 55, "max_hz": 420, "peak_pos": 0.52}),
        ]

    if a == "laser":
        d = dur or 0.42
        return [
            SfxLayerSpec(name="beam_zap", kind="fm_zap", duration_sec=d, gain_db=0.0, params={"start_hz": 2600, "end_hz": 190, "mod_hz": 310, "mod_index": 7.5}),
            SfxLayerSpec(name="spark", kind="noise_burst", duration_sec=0.08, gain_db=-7.0, params={"color": "white", "low_hz": 2500, "high_hz": 12000, "decay": 0.025}),
        ]

    if a == "plasma_blast":
        d = dur or 1.1
        return [
            SfxLayerSpec(name="charge_zap", kind="fm_zap", duration_sec=d * 0.7, gain_db=0.0, params={"start_hz": 1400, "end_hz": 65, "mod_hz": 140, "mod_index": 11.0}),
            SfxLayerSpec(name="plasma_sub", kind="sub_drop", duration_sec=d, gain_db=-1.0, params={"start_hz": 120, "end_hz": 34, "drive": 2.4}),
            SfxLayerSpec(name="sizzle", kind="crackles", duration_sec=d * 0.8, offset_sec=0.04, gain_db=-9.0, params={"density": 80.0}),
        ]

    if a == "ui_click":
        d = dur or 0.06
        return [
            SfxLayerSpec(name="click_body", kind="modal_hit", duration_sec=d, gain_db=0.0, params={"base_hz": 1100, "modes": [1.0, 2.4]}),
        ]

    if a == "ui_confirm":
        d = dur or 0.45
        return [
            SfxLayerSpec(name="note1", kind="tonal_sweep", duration_sec=0.22, offset_sec=0.0, gain_db=-2.0, params={"start_hz": 587.33, "end_hz": 587.33, "attack": 0.004, "release": 0.18}),
            SfxLayerSpec(name="note2", kind="tonal_sweep", duration_sec=0.34, offset_sec=0.09, gain_db=0.0, params={"start_hz": 880.0, "end_hz": 880.0, "attack": 0.004, "release": 0.28}),
            SfxLayerSpec(name="shimmer", kind="metallic_ring", duration_sec=0.32, offset_sec=0.09, gain_db=-12.0, params={"base_hz": 880.0, "ratios": [1.0, 2.0, 3.0]}),
        ]

    if a == "ui_error":
        d = dur or 0.35
        return [
            SfxLayerSpec(name="buzz1", kind="tonal_sweep", duration_sec=0.14, offset_sec=0.0, gain_db=-2.0, params={"start_hz": 240, "end_hz": 210, "wave": "saw", "release": 0.08}),
            SfxLayerSpec(name="buzz2", kind="tonal_sweep", duration_sec=0.22, offset_sec=0.11, gain_db=-1.0, params={"start_hz": 185, "end_hz": 155, "wave": "saw", "release": 0.14}),
        ]

    if a == "sword_clash":
        d = dur or 1.4
        return [
            SfxLayerSpec(name="steel_ring", kind="metallic_ring", duration_sec=d, gain_db=0.0, params={"base_hz": 820, "ratios": [1.0, 1.38, 2.11, 2.94, 4.12, 5.73]}),
            SfxLayerSpec(name="impact_spark", kind="noise_burst", duration_sec=0.09, gain_db=-3.0, params={"color": "white", "low_hz": 2400, "high_hz": 14000, "attack": 0.001, "decay": 0.025}),
            SfxLayerSpec(name="hilt_thud", kind="modal_hit", duration_sec=0.16, gain_db=-7.0, params={"base_hz": 210}),
        ]

    if a == "magic_cast":
        d = dur or 1.8
        return [
            SfxLayerSpec(name="shimmer_ring", kind="metallic_ring", duration_sec=d, gain_db=-3.0, params={"base_hz": 523.25, "ratios": [1.0, 1.5, 2.0, 2.5, 3.0, 4.0]}),
            SfxLayerSpec(name="ethereal_whoosh", kind="whoosh", duration_sec=d * 0.75, gain_db=-2.0, params={"min_hz": 400, "max_hz": 6800, "peak_pos": 0.35}),
            SfxLayerSpec(name="sparkles", kind="crackles", duration_sec=d, gain_db=-8.0, params={"density": 35.0}),
        ]

    if a == "footstep_gravel":
        d = dur or 0.26
        return [
            SfxLayerSpec(name="heel_thud", kind="sub_drop", duration_sec=0.09, gain_db=-5.0, params={"start_hz": 130, "end_hz": 55, "drive": 1.2}),
            SfxLayerSpec(name="gravel_crunch", kind="noise_burst", duration_sec=d, gain_db=-1.0, params={"color": "pink", "low_hz": 800, "high_hz": 7500, "attack": 0.015, "decay": 0.09}),
            SfxLayerSpec(name="pebbles", kind="crackles", duration_sec=d, gain_db=-4.0, params={"density": 90.0}),
        ]

    if a == "footstep_wood":
        d = dur or 0.18
        return [
            SfxLayerSpec(name="wood_knock", kind="modal_hit", duration_sec=d, gain_db=0.0, params={"base_hz": 165, "modes": [1.0, 2.1, 3.6]}),
            SfxLayerSpec(name="sole_scuff", kind="noise_burst", duration_sec=0.08, gain_db=-9.0, params={"color": "pink", "low_hz": 600, "high_hz": 3500, "decay": 0.03}),
        ]

    if a == "thunder":
        d = dur or 4.5
        return [
            SfxLayerSpec(name="crack", kind="noise_burst", duration_sec=0.4, gain_db=-1.0, params={"color": "white", "low_hz": 300, "high_hz": 6000, "attack": 0.005, "decay": 0.12}),
            SfxLayerSpec(name="rolling_rumble", kind="noise_burst", duration_sec=d, offset_sec=0.05, gain_db=0.0, params={"color": "brown", "low_hz": 25, "high_hz": 260, "attack": 0.08, "decay": d * 0.45}),
            SfxLayerSpec(name="after_roll", kind="granular_texture", duration_sec=d * 0.85, offset_sec=0.4, gain_db=-5.0, params={"color": "brown", "low_hz": 30, "high_hz": 220, "mod_hz": 1.8}),
        ]

    if a == "rain_loop":
        d = dur or 4.0
        return [
            SfxLayerSpec(name="rain_sheet", kind="granular_texture", duration_sec=d, gain_db=-3.0, params={"color": "pink", "low_hz": 500, "high_hz": 9500, "mod_hz": 0.4}),
            SfxLayerSpec(name="drops", kind="crackles", duration_sec=d, gain_db=-7.0, params={"density": 75.0}),
        ]

    if a == "wind_loop":
        d = dur or 4.0
        return [
            SfxLayerSpec(name="wind_gust", kind="whoosh", duration_sec=d, gain_db=-2.0, params={"min_hz": 110, "max_hz": 1100, "peak_pos": 0.5}),
            SfxLayerSpec(name="wind_bed", kind="granular_texture", duration_sec=d, gain_db=-5.0, params={"color": "brown", "low_hz": 60, "high_hz": 650, "mod_hz": 0.35}),
        ]

    if a == "fire_loop":
        d = dur or 4.0
        return [
            SfxLayerSpec(name="flame_rumble", kind="granular_texture", duration_sec=d, gain_db=-3.0, params={"color": "brown", "low_hz": 45, "high_hz": 420, "mod_hz": 4.2}),
            SfxLayerSpec(name="ember_crackle", kind="crackles", duration_sec=d, gain_db=-2.0, params={"density": 32.0}),
        ]

    if a == "sci_fi_door":
        d = dur or 1.3
        return [
            SfxLayerSpec(name="pneumatic_hiss", kind="whoosh", duration_sec=d * 0.8, gain_db=-2.0, params={"min_hz": 600, "max_hz": 5500, "peak_pos": 0.25}),
            SfxLayerSpec(name="servo_slide", kind="tonal_sweep", duration_sec=d * 0.85, gain_db=-6.0, params={"start_hz": 140, "end_hz": 310, "wave": "saw", "attack": 0.08}),
            SfxLayerSpec(name="lock_clunk", kind="modal_hit", duration_sec=0.22, offset_sec=d * 0.72, gain_db=0.0, params={"base_hz": 150}),
        ]

    if a == "riser":
        d = dur or 3.5
        return [
            SfxLayerSpec(name="pitch_rise", kind="tonal_sweep", duration_sec=d, gain_db=-3.0, params={"start_hz": 85, "end_hz": 1200, "wave": "saw", "attack": d * 0.85, "release": 0.1}),
            SfxLayerSpec(name="air_rise", kind="whoosh", duration_sec=d, gain_db=0.0, params={"min_hz": 200, "max_hz": 9000, "peak_pos": 0.92}),
        ]

    if a == "downlifter":
        d = dur or 2.8
        return [
            SfxLayerSpec(name="pitch_fall", kind="tonal_sweep", duration_sec=d, gain_db=-2.0, params={"start_hz": 1100, "end_hz": 42, "wave": "saw", "attack": 0.01, "release": d * 0.8}),
            SfxLayerSpec(name="air_fall", kind="whoosh", duration_sec=d, gain_db=-1.0, params={"min_hz": 150, "max_hz": 7500, "peak_pos": 0.08}),
        ]

    if a == "glitch_burst":
        d = dur or 0.45
        return [
            SfxLayerSpec(name="fm_glitch", kind="fm_zap", duration_sec=d, gain_db=0.0, params={"start_hz": 3200, "end_hz": 220, "mod_hz": 780, "mod_index": 18.0}),
            SfxLayerSpec(name="digital_pops", kind="crackles", duration_sec=d, gain_db=-3.0, params={"density": 140.0}),
        ]

    if a == "engine_hum":
        d = dur or 3.0
        return [
            SfxLayerSpec(name="motor_core", kind="drone", duration_sec=d, gain_db=0.0, params={"base_hz": float(p.get("base_hz", 58.0))}),
            SfxLayerSpec(name="turbine_air", kind="granular_texture", duration_sec=d, gain_db=-10.0, params={"color": "pink", "low_hz": 250, "high_hz": 2200, "mod_hz": 8.0}),
        ]

    if a == "engine_start":
        layers, _ = _engine_start_recipe(dur, p)
        return layers

    if a == "bass_boom":
        d = dur or 2.2
        return [
            SfxLayerSpec(name="sub_drop", kind="sub_drop", duration_sec=d, gain_db=0.0, params={"start_hz": 95, "end_hz": 28, "drive": 2.4}),
        ]

    raise ValueError(f"Unknown SFX archetype: {name!r}. Available: {', '.join(SFX_ARCHETYPES)}")


def _engine_start_recipe(dur: float | None, p: Dict[str, Any]) -> Tuple[List[SfxLayerSpec], Dict[str, CurveSpec]]:
    cylinders = float(p.get("cylinders", 4.0))
    idle_rpm = float(p.get("idle_rpm", 780.0))
    flare_rpm = float(p.get("flare_rpm", 1950.0))
    crank_sec = float(p.get("crank_sec", 1.28))
    rev_blips = max(0, int(p.get("rev_blips", 0)))
    default_d = 4.6 + rev_blips * 1.35
    d = float(dur or default_d)
    crank_sec = min(d * 0.45, crank_sec)
    firing_scale = cylinders / 120.0

    starter_pts: List[CurvePointSpec] = [
        CurvePointSpec(t=0.0, value=0.0),
        CurvePointSpec(t=0.05, value=240.0),
    ]
    n_lugs = max(3, int(round((crank_sec - 0.12) / 0.28)))
    for i in range(n_lugs):
        t_dip = 0.16 + i * ((crank_sec - 0.22) / n_lugs)
        t_peak = min(crank_sec - 0.04, t_dip + ((crank_sec - 0.22) / (2.0 * n_lugs)))
        starter_pts.append(CurvePointSpec(t=round(t_dip, 3), value=140.0))
        starter_pts.append(CurvePointSpec(t=round(t_peak, 3), value=245.0))
    starter_pts.append(CurvePointSpec(t=round(crank_sec, 3), value=250.0))

    rpm_points = list(starter_pts) + [
        CurvePointSpec(t=round(min(d, crank_sec + 0.34), 3), value=flare_rpm),
        CurvePointSpec(t=round(min(d, crank_sec + 0.88), 3), value=idle_rpm * 1.12),
        CurvePointSpec(t=round(min(d, crank_sec + 1.35), 3), value=idle_rpm * 0.94),
        CurvePointSpec(t=round(min(d - 0.2, crank_sec + 1.75), 3), value=idle_rpm),
    ]

    if rev_blips > 0 and d > crank_sec + 2.2:
        avail = (d - 0.5) - (crank_sec + 1.8)
        slot = avail / rev_blips
        for bi in range(rev_blips):
            b_start = crank_sec + 1.8 + bi * slot
            peak_rpm = 3400.0 if bi % 2 == 0 else 4300.0
            rpm_points.extend([
                CurvePointSpec(t=round(b_start, 3), value=idle_rpm),
                CurvePointSpec(t=round(b_start + slot * 0.32, 3), value=peak_rpm),
                CurvePointSpec(t=round(b_start + slot * 0.78, 3), value=idle_rpm * 1.03),
                CurvePointSpec(t=round(b_start + slot * 0.95, 3), value=idle_rpm),
            ])
    rpm_points.append(CurvePointSpec(t=d, value=idle_rpm))

    starter_flat_tail = list(starter_pts) + [CurvePointSpec(t=d, value=200.0)]

    curves: Dict[str, CurveSpec] = {
        "starter_rpm": CurveSpec(points=starter_flat_tail, jitter=0.03, jitter_hz=5.0, smooth_ms=8.0),
        "rpm": CurveSpec(points=rpm_points, jitter=0.045, jitter_hz=6.0, smooth_ms=10.0),
        "starter_gate": CurveSpec(
            points=[
                CurvePointSpec(t=0.03, value=0.0),
                CurvePointSpec(t=0.06, value=1.0),
                CurvePointSpec(t=max(0.1, crank_sec - 0.04), value=1.0),
                CurvePointSpec(t=min(d, crank_sec + 0.02), value=0.0),
                CurvePointSpec(t=d, value=0.0),
            ],
            smooth_ms=4.0,
        ),
        "combustion_gate": CurveSpec(
            points=[
                CurvePointSpec(t=0.0, value=0.0),
                CurvePointSpec(t=max(0.1, crank_sec - 0.16), value=0.0),
                CurvePointSpec(t=max(0.15, crank_sec - 0.06), value=0.38),
                CurvePointSpec(t=min(d, crank_sec + 0.04), value=1.0),
                CurvePointSpec(t=max(crank_sec + 0.1, d - 0.30), value=1.0),
                CurvePointSpec(t=d, value=0.0),
            ],
            smooth_ms=8.0,
        ),
    }

    exhaust_pipe_ms = 5.8 if cylinders >= 6 else 4.6
    exhaust_body_hz = 72.0 if cylinders >= 6 else 86.0

    layers = [
        SfxLayerSpec(
            name="ignition_click",
            kind="modal_hit",
            offset_sec=0.015,
            duration_sec=0.045,
            gain_db=-7.0,
            params={"base_hz": 1550.0, "modes": [1.0, 2.4, 4.2]},
        ),
        SfxLayerSpec(
            name="starter_pinion_whine",
            kind="tonal_sweep",
            duration_sec=crank_sec + 0.04,
            gain_db=-10.0,
            params={"wave": "saw", "attack": 0.012, "release": 0.03},
            bind={
                "freq_hz": CurveBindingSpec(curve="starter_rpm", scale=1.55, offset=120.0, min_val=230.0, max_val=520.0),
                "amp": CurveBindingSpec(curve="starter_gate", scale=1.0),
            },
            fx=[
                FxUnitSpec(type="highpass", params={"cutoff_hz": 420.0}),
                FxUnitSpec(type="peak_eq", params={"freq_hz": 920.0, "gain_db": 3.0, "q": 1.6}),
                FxUnitSpec(type="lowpass", params={"cutoff_hz": 2200.0}),
                FxUnitSpec(type="saturation", params={"drive": 0.55, "mix": 0.75}),
            ],
        ),
        SfxLayerSpec(
            name="starter_gear_brush",
            kind="noise_burst",
            duration_sec=crank_sec + 0.04,
            gain_db=-6.0,
            params={"color": "pink", "low_hz": 380.0, "attack": 0.012, "decay": crank_sec * 2.0},
            bind={
                "cutoff_hz": CurveBindingSpec(curve="starter_rpm", scale=6.5, offset=450.0, min_val=1200.0, max_val=3400.0),
                "amp": CurveBindingSpec(curve="starter_gate", scale=1.0),
            },
        ),
        SfxLayerSpec(
            name="crank_compression",
            kind="pulse_train",
            duration_sec=crank_sec + 0.04,
            gain_db=1.0,
            params={
                "pipe_ms": 4.2,
                "pipe_feedback": 0.30,
                "body_hz": 96.0,
                "body_q": 1.3,
                "growl_hz": 290.0,
                "growl_q": 1.4,
                "bark_hz": 1150.0,
                "bark_gain": 0.95,
                "pulse_ms": 28.0,
                "attack_ms": 9.0,
                "snap": 0.14,
                "noise_mix": 0.36,
                "noise_color": "pink",
                "roughness": 0.18,
                "drive": 2.3,
                "cutoff_hz": 2800.0,
                "stereo_spread": 0.04,
            },
            bind={
                "rate_hz": CurveBindingSpec(curve="starter_rpm", scale=firing_scale * 0.65, min_val=2.0),
                "amp": CurveBindingSpec(curve="starter_gate", scale=1.0),
            },
        ),
        SfxLayerSpec(
            name="combustion_exhaust",
            kind="pulse_train",
            duration_sec=d,
            gain_db=2.5,
            params={
                "pipe_ms": exhaust_pipe_ms,
                "pipe_feedback": 0.34,
                "body_hz": exhaust_body_hz,
                "body_q": 1.4,
                "growl_hz": 310.0,
                "growl_q": 1.5,
                "bark_hz": 1350.0,
                "bark_gain": 1.55,
                "pulse_ms": 13.0,
                "attack_ms": 1.2,
                "snap": 0.32,
                "noise_mix": 0.32,
                "noise_color": "pink",
                "roughness": 0.30,
                "drive": 3.2,
                "stereo_spread": 0.05,
            },
            bind={
                "rate_hz": CurveBindingSpec(curve="rpm", scale=firing_scale, min_val=5.0),
                "cutoff_hz": CurveBindingSpec(curve="rpm", scale=1.25, offset=1150.0, min_val=1500.0, max_val=5200.0),
                "amp": CurveBindingSpec(curve="combustion_gate", scale=1.0),
            },
            fx=[
                FxUnitSpec(type="highpass", params={"cutoff_hz": 52.0}),
                FxUnitSpec(type="peak_eq", params={"freq_hz": 155.0, "gain_db": -5.5, "q": 0.85}),
                FxUnitSpec(type="high_shelf", params={"freq_hz": 1800.0, "gain_db": 4.5}),
            ],
        ),
        SfxLayerSpec(
            name="valvetrain_tick",
            kind="pulse_train",
            duration_sec=d,
            gain_db=-4.5,
            params={
                "body_hz": 2100.0,
                "body_q": 1.3,
                "growl_hz": 3400.0,
                "growl_q": 1.3,
                "bark_hz": 1550.0,
                "bark_gain": 0.75,
                "pulse_ms": 2.8,
                "noise_mix": 0.52,
                "noise_color": "white",
                "roughness": 0.24,
                "drive": 1.6,
                "cutoff_hz": 5400.0,
                "stereo_spread": 0.05,
            },
            bind={
                "rate_hz": CurveBindingSpec(curve="rpm", scale=firing_scale, min_val=4.0),
                "amp": CurveBindingSpec(curve="combustion_gate", scale=1.0),
            },
            fx=[FxUnitSpec(type="highpass", params={"cutoff_hz": 1100.0})],
        ),
    ]
    return layers, curves


def _archetype_recipe(
    name: str, dur: float | None, p: Dict[str, Any]
) -> Tuple[List[SfxLayerSpec], Dict[str, CurveSpec]]:
    if name.lower().strip() == "engine_start":
        return _engine_start_recipe(dur, p)
    return _archetype_layers(name, dur, p), {}


def render_sfx_asset(spec: SfxAssetSpec, variation_index: int = 0) -> np.ndarray:
    """Render a multi-layer SFX asset (and optional variation) into stereo (2, N) float32."""
    sr = spec.sample_rate
    rng = np.random.default_rng(spec.seed + variation_index * 7919)
    var_scale = spec.variation_amount if variation_index > 0 else 0.0

    layers: List[SfxLayerSpec] = []
    merged_curves: Dict[str, CurveSpec | List[CurvePointSpec]] = {}
    if spec.archetype:
        arch_layers, arch_curves = _archetype_recipe(spec.archetype, spec.duration_sec, spec.params)
        merged_curves.update(arch_curves)
        layers.extend(arch_layers)
    merged_curves.update(spec.curves)
    layers.extend(spec.layers)

    if not layers:
        raise ValueError(f"SFX asset {spec.name!r} has neither an archetype nor custom layers.")

    total_samples = 0
    for layer in layers:
        offset_n = int(max(0.0, layer.offset_sec) * sr)
        dur_n = int(max(0.015, layer.duration_sec * 1.25) * sr)
        total_samples = max(total_samples, offset_n + dur_n)

    curve_arrays = _eval_curves(merged_curves, total_samples, sr, rng)

    rendered: List[Tuple[int, np.ndarray]] = []
    final_samples = 0
    for layer in layers:
        offset_n = int(max(0.0, layer.offset_sec) * sr)
        audio = _render_layer(layer, sr, rng, var_scale=var_scale, curve_arrays=curve_arrays, offset_n=offset_n)
        if layer.fx:
            from ..fx.rack import apply_fx_chain
            audio = apply_fx_chain(audio, sr, layer.fx)
        rendered.append((offset_n, audio))
        final_samples = max(final_samples, offset_n + audio.shape[1])

    mix = np.zeros((2, final_samples), dtype=np.float32)
    for offset_n, audio in rendered:
        mix[:, offset_n:offset_n + audio.shape[1]] += audio

    if spec.fx:
        from ..fx.rack import apply_fx_chain
        mix = apply_fx_chain(mix, sr, spec.fx)

    from ..fx.mastering import master_audio
    mix = master_audio(
        mix,
        sr,
        target_lufs=spec.target_lufs,
        true_peak_db=spec.true_peak_db,
        glue_compression=False,
        warmth=0.05,
        stereo_width=1.0,
    )
    return mix
