"""Studio analog/hybrid drum & percussion synthesizer (808, 909, lo-fi, acoustic, cinematic)."""

from __future__ import annotations

from typing import Any, Dict, Tuple
import numpy as np
from scipy import signal

from ..theory import midi_to_freq
from .synth import _polyblep

DRUM_VOICES = [
    "kick", "808", "snare", "clap", "hihat_closed", "hihat_open",
    "tom_low", "tom_mid", "tom_high", "rim", "shaker", "crash", "ride",
    "taiko", "cinematic_boom",
]


def _bp(x: np.ndarray, sr: int, lo: float, hi: float, order: int = 2) -> np.ndarray:
    nyq = sr * 0.5
    b, a = signal.butter(order, [np.clip(lo / nyq, 0.001, 0.98), np.clip(hi / nyq, 0.002, 0.99)], btype="band")
    return signal.lfilter(b, a, x).astype(np.float32)


def _hp(x: np.ndarray, sr: int, cutoff: float, order: int = 2) -> np.ndarray:
    b, a = signal.butter(order, np.clip(cutoff / (sr * 0.5), 0.001, 0.99), btype="high")
    return signal.lfilter(b, a, x).astype(np.float32)


def _lp(x: np.ndarray, sr: int, cutoff: float, order: int = 2) -> np.ndarray:
    b, a = signal.butter(order, np.clip(cutoff / (sr * 0.5), 0.001, 0.99), btype="low")
    return signal.lfilter(b, a, x).astype(np.float32)


def _metallic_cluster(t: np.ndarray, base_hz: float = 320.0, sr: int = 48000) -> np.ndarray:
    """Bandlimited 6-oscillator inharmonic FM + PolyBLEP metallic cymbal cluster."""
    ratios = [1.0, 1.4471, 1.6170, 1.9265, 2.5028, 2.6637]
    sig = np.zeros_like(t, dtype=np.float32)
    nyq_cap = sr * 0.44
    phase_base = (t * base_hz) % 1.0
    for idx, r in enumerate(ratios):
        f = base_hz * r
        if f >= nyq_cap:
            continue
        mod_r = ratios[(idx + 1) % len(ratios)]
        mod = 0.65 * np.sin(2.0 * np.pi * base_hz * mod_r * t)
        fm_tone = np.sin(2.0 * np.pi * f * t + mod).astype(np.float32)
        ph = (phase_base * r) % 1.0
        dt = float(f / sr)
        raw_sq = np.where(ph < 0.5, 1.0, -1.0).astype(np.float32)
        p2 = (ph + 0.5) % 1.0
        blep_sq = raw_sq + _polyblep(ph.astype(np.float32), dt) - _polyblep(p2.astype(np.float32), dt)
        sig += (0.65 * fm_tone + 0.35 * blep_sq).astype(np.float32)
    return sig / float(len(ratios))


_ACOUSTIC_HIT_CACHE: Dict[tuple, np.ndarray] = {}
_ACOUSTIC_REF_PEAK: Dict[tuple, float] = {}
_VELOCITY_ZONES: Tuple[float, ...] = (0.30, 0.55, 0.80, 1.00)


def _quantize_velocity_zone(velocity: float) -> float:
    return min(_VELOCITY_ZONES, key=lambda z: abs(z - velocity))


def _render_raw_soundfont_hit(voice: str, sr: int, kit: str, zone_vel: float) -> np.ndarray | None:
    try:
        from .soundfont import find_fluidsynth, find_default_soundfont, render_soundfont_track
        from ..schema import InstrumentSpec, NoteEvent, TrackSpec
    except Exception:
        return None
    if not (find_fluidsynth() and find_default_soundfont()):
        return None
    sf_preset = "drum_jazz" if kit == "breakbeat" else "drum_room"
    tr = TrackSpec(
        name="_oneshot",
        instrument=InstrumentSpec(engine="soundfont", preset=sf_preset),
        notes=[NoteEvent(beat=0.0, duration=1.5, pitch=voice, velocity=zone_vel)],
    )
    dur_s = 1.6 if voice in ("crash", "ride") else 0.75
    audio = render_soundfont_track(tr, int(dur_s * sr), sr, 120.0, np.random.default_rng(0))
    if float(np.max(np.abs(audio))) < 1e-6:
        return None
    return audio


def _render_soundfont_drum_oneshot(
    voice: str,
    sr: int,
    kit: str,
    velocity: float = 1.0,
) -> Tuple[np.ndarray, float] | None:
    """Render and cache multi-velocity FluidSynth acoustic drum hits scaled to full-velocity reference."""
    zone_vel = _quantize_velocity_zone(float(np.clip(velocity, 0.05, 1.0)))
    key = (voice, sr, kit, zone_vel)
    if key in _ACOUSTIC_HIT_CACHE:
        return _ACOUSTIC_HIT_CACHE[key].copy(), zone_vel

    ref_key = (voice, sr, kit)
    if ref_key not in _ACOUSTIC_REF_PEAK:
        full_audio = _render_raw_soundfont_hit(voice, sr, kit, 1.00)
        if full_audio is None:
            return None
        ref_peak = float(np.max(np.abs(full_audio)))
        if ref_peak < 1e-5:
            return None
        _ACOUSTIC_REF_PEAK[ref_key] = ref_peak
        full_norm = (full_audio / ref_peak * 0.92).astype(np.float32)
        if kit == "breakbeat":
            full_norm = (np.tanh(full_norm * 1.8) / np.tanh(1.8)).astype(np.float32)
        _ACOUSTIC_HIT_CACHE[(voice, sr, kit, 1.00)] = full_norm
        if zone_vel == 1.00:
            return full_norm.copy(), 1.00

    ref_peak = _ACOUSTIC_REF_PEAK[ref_key]
    raw_zone = _render_raw_soundfont_hit(voice, sr, kit, zone_vel)
    if raw_zone is None:
        return None
    audio = (raw_zone / ref_peak * 0.92).astype(np.float32)
    if kit == "breakbeat":
        audio = (np.tanh(audio * 1.8) / np.tanh(1.8)).astype(np.float32)
    _ACOUSTIC_HIT_CACHE[key] = audio
    return audio.copy(), zone_vel


def render_drum_hit(
    voice: str,
    velocity: float,
    sr: int,
    kit: str = "modern",
    midi_note: float | None = None,
    params: Dict[str, Any] | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Render a punchy stereo (2, N) studio drum hit."""
    if rng is None:
        rng = np.random.default_rng()
    p = dict(params or {})
    v = voice.lower().strip()
    vel = float(np.clip(velocity, 0.05, 1.0))

    if kit in ("breakbeat", "acoustic") and v not in ("808", "cinematic_boom"):
        oneshot = _render_soundfont_drum_oneshot(v, sr, kit, velocity=vel)
        if oneshot is not None:
            real_hit, zone_vel = oneshot
            rr_rate = float(rng.uniform(0.985, 1.015))
            n_src = real_hit.shape[1]
            n_rr = max(16, int(round(n_src / rr_rate)))
            idx = np.linspace(0, n_src - 1, n_rr)
            real_hit = np.stack([
                np.interp(idx, np.arange(n_src), real_hit[0]),
                np.interp(idx, np.arange(n_src), real_hit[1]),
            ], axis=0).astype(np.float32)
            gain_ratio = float(np.clip(vel / max(0.05, zone_vel), 0.1, 1.5))
            return (real_hit * gain_ratio).astype(np.float32)

    mv = float(np.clip(p.get("micro_variation", 0.15), 0.0, 1.0))
    eff_vel = float(np.clip(vel * (1.0 + rng.uniform(-0.03, 0.03) * mv), 0.05, 1.0)) if mv > 0.0 else vel
    hit = _synthesize_drum_hit(v, eff_vel, sr, kit, midi_note, p, rng)
    if mv > 0.0 and hit.shape[1] > 16:
        rate = float(1.0 + rng.uniform(-0.012, 0.012) * mv)
        n_src = hit.shape[1]
        n_out = max(16, int(round(n_src / rate)))
        idx = np.linspace(0.0, float(n_src - 1), n_out)
        xs = np.arange(n_src, dtype=np.float64)
        hit = np.stack([
            np.interp(idx, xs, hit[0]),
            np.interp(idx, xs, hit[1]),
        ], axis=0).astype(np.float32)
    return hit


def _synthesize_drum_hit(
    v: str,
    vel: float,
    sr: int,
    kit: str,
    midi_note: float | None,
    p: Dict[str, Any],
    rng: np.random.Generator,
) -> np.ndarray:

    if v in ("kick", "bd"):
        dur = float(p.get("decay", 0.42 if kit != "lofi" else 0.32))
        n = int(dur * sr)
        t = np.arange(n, dtype=np.float64) / sr
        f_end = float(p.get("pitch_hz", 48.0 if kit != "909" else 54.0))
        f_start = float(p.get("punch_hz", 195.0 if kit != "lofi" else 140.0))
        pitch_tau = float(p.get("pitch_decay", 0.028))
        f_inst = f_end + (f_start - f_end) * np.exp(-t / pitch_tau)
        phase = 2.0 * np.pi * np.cumsum(f_inst) / sr
        body = np.sin(phase) * np.exp(-t / (dur * 0.34))
        click_n = min(n, int(0.012 * sr))
        click = np.zeros(n, dtype=np.float64)
        click[:click_n] = _bp(rng.normal(0, 1, click_n), sr, 1400, 4800) * np.exp(-np.arange(click_n) / (0.0025 * sr))
        sig = body + (0.35 if kit != "lofi" else 0.18) * click
        drive = float(p.get("drive", 1.75 if kit in ("modern", "808", "909") else 1.25))
        sig = np.tanh(sig * drive) / np.tanh(drive)
        if kit == "lofi":
            sig = _lp(sig, sr, 2600.0)
        mono = (sig * vel).astype(np.float32)
        return np.stack([mono, mono], axis=0)

    if v == "808":
        dur = float(p.get("decay", 0.85))
        n = int(dur * sr)
        t = np.arange(n, dtype=np.float64) / sr
        f_end = midi_to_freq(midi_note) if midi_note is not None else float(p.get("pitch_hz", 41.2))
        f_inst = f_end + (f_end * 2.8) * np.exp(-t / 0.022)
        phase = 2.0 * np.pi * np.cumsum(f_inst) / sr
        env = np.minimum(1.0, t / 0.003) * np.exp(-t / (dur * 0.45))
        sig = np.sin(phase) * env
        drive = float(p.get("drive", 2.1))
        sig = np.tanh(sig * drive) / np.tanh(drive)
        sig = _lp(sig, sr, 900.0)
        mono = (sig * vel).astype(np.float32)
        return np.stack([mono, mono], axis=0)

    if v in ("snare", "sd"):
        dur = float(p.get("decay", 0.32 if kit != "lofi" else 0.25))
        n = int(dur * sr)
        t = np.arange(n, dtype=np.float64) / sr
        f1 = float(p.get("tone_hz", 185.0 if kit != "lofi" else 165.0))
        f_sweep = f1 + 95.0 * np.exp(-t / 0.012)
        body = (
            0.7 * np.sin(2.0 * np.pi * np.cumsum(f_sweep) / sr) * np.exp(-t / 0.055)
            + 0.35 * np.sin(2.0 * np.pi * (f1 * 1.78) * t) * np.exp(-t / 0.035)
        )
        noise_l = _bp(rng.normal(0, 1, n), sr, 1200, 9500 if kit != "lofi" else 4200)
        noise_r = _bp(rng.normal(0, 1, n), sr, 1200, 9500 if kit != "lofi" else 4200)
        wire_env = np.exp(-t / (dur * 0.32))
        snap = _hp(rng.normal(0, 1, n), sr, 2500) * np.exp(-t / 0.008) * 0.5
        left = np.tanh((body + 0.72 * noise_l * wire_env + snap) * 1.4) * vel
        right = np.tanh((body + 0.72 * noise_r * wire_env + snap) * 1.4) * vel
        return np.stack([left.astype(np.float32), right.astype(np.float32)], axis=0)

    if v == "clap":
        dur = float(p.get("decay", 0.30))
        n = int(dur * sr)
        t = np.arange(n, dtype=np.float64) / sr
        env = np.zeros(n, dtype=np.float64)
        for ms in (0.0, 10.5, 21.0, 32.0):
            idx = int(ms * 0.001 * sr)
            if idx < n:
                sub_t = np.arange(n - idx) / sr
                env[idx:] += np.exp(-sub_t / (0.009 if ms < 30.0 else 0.075))
        env /= np.max(env) + 1e-9
        nl = _bp(rng.normal(0, 1, n), sr, 850, 4600)
        nr = _bp(rng.normal(0, 1, n), sr, 850, 4600)
        return np.stack([(nl * env * vel).astype(np.float32), (nr * env * vel).astype(np.float32)], axis=0)

    if v in ("hihat_closed", "hh", "ch"):
        dur = float(p.get("decay", 0.068))
        n = int(dur * sr)
        t = np.arange(n, dtype=np.float64) / sr
        metal = _bp(_metallic_cluster(t, 330.0, sr=sr), sr, 6200.0, 14500.0)
        air_l = _bp(rng.normal(0, 1, n), sr, 7200.0, 16000.0)
        air_r = _bp(rng.normal(0, 1, n), sr, 7200.0, 16000.0)
        env = np.minimum(1.0, t / 0.0012) * np.exp(-t / (dur * 0.28))
        left = (0.58 * metal + 0.42 * air_l) * env * vel * 0.65
        right = (0.58 * metal + 0.42 * air_r) * env * vel * 0.65
        return np.stack([left.astype(np.float32), right.astype(np.float32)], axis=0)

    if v in ("hihat_open", "oh"):
        dur = float(p.get("decay", 0.40))
        n = int(dur * sr)
        t = np.arange(n, dtype=np.float64) / sr
        metal = _bp(_metallic_cluster(t, 330.0, sr=sr), sr, 5600.0, 14500.0)
        air_l = _bp(rng.normal(0, 1, n), sr, 6400.0, 15500.0)
        air_r = _bp(rng.normal(0, 1, n), sr, 6400.0, 15500.0)
        env = np.minimum(1.0, t / 0.002) * np.exp(-t / (dur * 0.36))
        left = (0.58 * metal + 0.42 * air_l) * env * vel * 0.62
        right = (0.58 * metal + 0.42 * air_r) * env * vel * 0.62
        return np.stack([left.astype(np.float32), right.astype(np.float32)], axis=0)

    if v in ("tom_low", "tom_mid", "tom_high"):
        base_map = {"tom_low": 82.0, "tom_mid": 115.0, "tom_high": 155.0}
        f0 = float(p.get("pitch_hz", base_map[v]))
        dur = float(p.get("decay", 0.36))
        n = int(dur * sr)
        t = np.arange(n, dtype=np.float64) / sr
        f_inst = f0 + (f0 * 0.85) * np.exp(-t / 0.035)
        sig = np.sin(2.0 * np.pi * np.cumsum(f_inst) / sr) * np.exp(-t / (dur * 0.38))
        click = _bp(rng.normal(0, 1, n), sr, 900, 3500) * np.exp(-t / 0.006) * 0.25
        mono = (np.tanh((sig + click) * 1.3) * vel).astype(np.float32)
        return np.stack([mono, mono], axis=0)

    if v == "rim":
        dur = 0.08
        n = int(dur * sr)
        t = np.arange(n, dtype=np.float64) / sr
        sig = (
            np.sin(2.0 * np.pi * 480.0 * t) * np.exp(-t / 0.008)
            + 0.7 * np.sin(2.0 * np.pi * 1650.0 * t) * np.exp(-t / 0.004)
            + 0.4 * _bp(rng.normal(0, 1, n), sr, 1800, 5000) * np.exp(-t / 0.003)
        )
        mono = (np.tanh(sig * 1.5) * vel * 0.8).astype(np.float32)
        return np.stack([mono, mono], axis=0)

    if v == "shaker":
        dur = 0.11
        n = int(dur * sr)
        t = np.arange(n, dtype=np.float64) / sr
        env = np.sin(np.pi * np.minimum(1.0, t / 0.055)) * np.exp(-t / 0.04)
        nl = _bp(rng.normal(0, 1, n), sr, 5000, 13000) * env * vel * 0.45
        nr = _bp(rng.normal(0, 1, n), sr, 5000, 13000) * env * vel * 0.45
        return np.stack([nl.astype(np.float32), nr.astype(np.float32)], axis=0)

    if v in ("crash", "ride"):
        dur = float(p.get("decay", 1.8 if v == "crash" else 0.9))
        n = int(dur * sr)
        t = np.arange(n, dtype=np.float64) / sr
        metal = _bp(_metallic_cluster(t, 385.0 if v == "crash" else 510.0, sr=sr), sr, 3600.0, 14500.0)
        nl = _bp(rng.normal(0, 1, n), sr, 4200.0, 15000.0)
        nr = _bp(rng.normal(0, 1, n), sr, 4200.0, 15000.0)
        env = np.minimum(1.0, t / 0.005) * np.exp(-t / (dur * 0.35))
        left = (0.52 * metal + 0.48 * nl) * env * vel * 0.55
        right = (0.52 * metal + 0.48 * nr) * env * vel * 0.55
        return np.stack([left.astype(np.float32), right.astype(np.float32)], axis=0)

    if v in ("taiko", "cinematic_boom"):
        dur = float(p.get("decay", 1.6 if v == "cinematic_boom" else 0.85))
        n = int(dur * sr)
        t = np.arange(n, dtype=np.float64) / sr
        f0 = 36.0 if v == "cinematic_boom" else 68.0
        f_inst = f0 + (f0 * 2.2) * np.exp(-t / 0.05)
        body = np.sin(2.0 * np.pi * np.cumsum(f_inst) / sr) * np.exp(-t / (dur * 0.4))
        rumble_l = _lp(rng.normal(0, 1, n), sr, 240.0) * np.exp(-t / (dur * 0.32)) * 0.45
        rumble_r = _lp(rng.normal(0, 1, n), sr, 240.0) * np.exp(-t / (dur * 0.32)) * 0.45
        hit = _bp(rng.normal(0, 1, n), sr, 400, 2200) * np.exp(-t / 0.015) * 0.4
        left = np.tanh((body + rumble_l + hit) * 1.6) * vel
        right = np.tanh((body + rumble_r + hit) * 1.6) * vel
        return np.stack([left.astype(np.float32), right.astype(np.float32)], axis=0)

    return _synthesize_drum_hit("kick", vel, sr, kit, None, p, rng)
