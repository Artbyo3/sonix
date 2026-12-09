"""Universal audio sampler (WAV/FLAC/MP3/OGG), pitch-shifting, slicing, granular cloud, and VST3 host."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import numpy as np
import soundfile as sf
from scipy import signal

from ..theory import note_to_midi
from .synth import _adsr_envelope

_SAMPLE_CACHE: Dict[Tuple[str, int], np.ndarray] = {}


def load_audio_stereo(path: str | Path, target_sr: int) -> np.ndarray:
    """Load any audio file (WAV/FLAC/OGG/MP3) into stereo float32 (2, N) at target_sr."""
    p = str(Path(path).resolve())
    key = (p, target_sr)
    if key in _SAMPLE_CACHE:
        return _SAMPLE_CACHE[key].copy()

    try:
        data, sr = sf.read(p, dtype="float32", always_2d=True)
        audio = data.T
    except Exception:
        import librosa
        audio, sr = librosa.load(p, sr=None, mono=False)
        if audio.ndim == 1:
            audio = np.stack([audio, audio], axis=0)
        audio = audio.astype(np.float32)

    if audio.shape[0] == 1:
        audio = np.concatenate([audio, audio], axis=0)
    elif audio.shape[0] > 2:
        audio = audio[:2]

    if sr != target_sr:
        gcd = np.gcd(sr, target_sr)
        up = target_sr // gcd
        down = sr // gcd
        left = signal.resample_poly(audio[0], up, down)
        right = signal.resample_poly(audio[1], up, down)
        audio = np.stack([left, right], axis=0).astype(np.float32)

    _SAMPLE_CACHE[key] = audio
    return audio.copy()


def _pitch_shift_resample(audio: np.ndarray, semitones: float) -> np.ndarray:
    """Fast, clean pitch shifting via resampling (natural tape/sampler behavior)."""
    if audio.shape[1] == 0:
        raise ValueError("Cannot pitch-shift empty audio buffer (check clip start_sec/end_sec bounds).")
    if abs(semitones) < 1e-4:
        return audio
    ratio = 2.0 ** (semitones / 12.0)
    n_in = audio.shape[1]
    n_out = max(1, int(round(n_in / ratio)))
    x_old = np.linspace(0.0, 1.0, n_in, dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, n_out, dtype=np.float64)
    l = np.interp(x_new, x_old, audio[0]).astype(np.float32)
    r = np.interp(x_new, x_old, audio[1]).astype(np.float32)
    return np.stack([l, r], axis=0)


def _granular_cloud(
    audio: np.ndarray,
    dur_sec: float,
    sr: int,
    grain_ms: float = 85.0,
    density: float = 18.0,
    pitch_jitter_cents: float = 15.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Turn any audio sample into a lush stereo granular pad / texture cloud."""
    if rng is None:
        rng = np.random.default_rng()
    n_out = max(1, int(dur_sec * sr))
    out = np.zeros((2, n_out), dtype=np.float32)
    grain_n = max(64, int(grain_ms * 0.001 * sr))
    src_n = audio.shape[1]
    if src_n < grain_n + 4:
        grain_n = max(16, src_n - 2)
    win = np.hanning(grain_n).astype(np.float32)

    n_grains = max(4, int(dur_sec * density))
    for _ in range(n_grains):
        src_pos = int(rng.integers(0, max(1, src_n - grain_n)))
        grain = audio[:, src_pos:src_pos + grain_n].copy()
        if pitch_jitter_cents > 0:
            semi = rng.normal(0.0, pitch_jitter_cents / 100.0)
            grain = _pitch_shift_resample(grain, semi)
            if grain.shape[1] >= grain_n:
                grain = grain[:, :grain_n]
            else:
                pad = np.zeros((2, grain_n - grain.shape[1]), dtype=np.float32)
                grain = np.concatenate([grain, pad], axis=1)
        grain *= win[None, :]
        pan = rng.uniform(-0.8, 0.8)
        ang = (pan + 1.0) * 0.25 * np.pi
        grain[0] *= np.cos(ang)
        grain[1] *= np.sin(ang)

        dst_pos = int(rng.integers(0, max(1, n_out - grain_n)))
        out[:, dst_pos:dst_pos + grain_n] += grain

    peak = float(np.max(np.abs(out))) + 1e-9
    return (out / peak) * 0.8


def render_sampler_note(
    sample_path: str,
    midi_note: float,
    root_note: str | int,
    dur_sec: float,
    velocity: float,
    sr: int,
    params: Dict[str, Any] | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Render a stereo note from a real audio sample with slicing, pitching, looping, or granular mode."""
    p = dict(params or {})
    audio = load_audio_stereo(sample_path, sr)

    if "slice_index" in p:
        idx = int(p["slice_index"])
        if p.get("auto_slice", False):
            import librosa
            mono = 0.5 * (audio[0] + audio[1])
            onsets = librosa.onset.onset_detect(y=mono, sr=sr, units="samples", backtrack=True)
            bounds = [0] + [int(o) for o in onsets if o > 0] + [audio.shape[1]]
            s_i = idx % max(1, len(bounds) - 1)
            audio = audio[:, bounds[s_i]:max(bounds[s_i] + 64, bounds[s_i + 1])]
        else:
            n_slices = max(1, int(p.get("slice_count", 16)))
            step = max(64, audio.shape[1] // n_slices)
            s_i = idx % n_slices
            audio = audio[:, s_i * step:min(audio.shape[1], (s_i + 1) * step)]
    else:
        start_s = float(p.get("start_sec", 0.0))
        end_s = p.get("end_sec", None)
        s_idx = max(0, int(start_s * sr))
        e_idx = int(end_s * sr) if end_s is not None else audio.shape[1]
        audio = audio[:, s_idx:max(s_idx + 16, min(e_idx, audio.shape[1]))]

    if p.get("reverse", False):
        audio = audio[:, ::-1].copy()

    if not p.get("unpitched", False):
        root_midi = note_to_midi(root_note)
        semis = float(midi_note) - float(root_midi) + float(p.get("transpose", 0.0))
        if p.get("preserve_tempo", False) and abs(semis) > 1e-3:
            import librosa
            l = librosa.effects.pitch_shift(audio[0], sr=sr, n_steps=semis)
            r = librosa.effects.pitch_shift(audio[1], sr=sr, n_steps=semis)
            audio = np.stack([l, r], axis=0).astype(np.float32)
        else:
            audio = _pitch_shift_resample(audio, semis)

    if p.get("granular", False):
        audio = _granular_cloud(
            audio,
            dur_sec=dur_sec + float(p.get("release", 0.5)),
            sr=sr,
            grain_ms=float(p.get("grain_ms", 90.0)),
            density=float(p.get("density", 20.0)),
            pitch_jitter_cents=float(p.get("pitch_jitter_cents", 12.0)),
            rng=rng,
        )

    one_shot = bool(p.get("one_shot", False))
    attack = float(p.get("attack", 0.003))
    decay = float(p.get("decay", 0.1))
    sustain = float(p.get("sustain", 1.0))
    release = float(p.get("release", 0.15))

    if one_shot:
        n = audio.shape[1]
        env = np.ones(n, dtype=np.float32)
        a_n = min(n, max(1, int(attack * sr)))
        env[:a_n] = np.linspace(0.0, 1.0, a_n, dtype=np.float32)
        return audio * (env * velocity)[None, :]

    hold_n = max(1, int(dur_sec * sr))
    total_n = hold_n + int(release * sr)
    if p.get("loop", False) and audio.shape[1] < total_n:
        reps = int(np.ceil(total_n / max(1, audio.shape[1])))
        audio = np.tile(audio, (1, reps))[:, :total_n]
    elif audio.shape[1] > total_n:
        audio = audio[:, :total_n]
    else:
        total_n = audio.shape[1]
        hold_n = min(hold_n, total_n)

    env = _adsr_envelope(total_n, sr, attack, decay, sustain, release, hold_n)[:total_n]
    return audio[:, :total_n] * (env * velocity)[None, :]


_NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float64)
_MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float64)


def _estimate_key_from_chroma(chroma_mean: np.ndarray) -> Tuple[Optional[str], float]:
    if float(np.sum(chroma_mean)) <= 1e-8:
        return None, 0.0
    c_norm = (chroma_mean - np.mean(chroma_mean)) / (np.std(chroma_mean) + 1e-12)
    best_key = None
    best_corr = -1.0
    for root in range(12):
        for mode_name, prof in (("major", _MAJOR_PROFILE), ("minor", _MINOR_PROFILE)):
            rolled = np.roll(prof, root)
            p_norm = (rolled - np.mean(rolled)) / (np.std(rolled) + 1e-12)
            corr = float(np.mean(c_norm * p_norm))
            if corr > best_corr:
                best_corr = corr
                best_key = f"{_NOTE_NAMES[root]} {mode_name}"
    return best_key, round(max(0.0, best_corr), 3)


def inspect_audio_file(path: str | Path, target_sr: int = 48000) -> Dict[str, Any]:
    """Inspect a source audio file for metadata, polarity, onsets, phrases, BPM, and key."""
    import librosa

    p = Path(path).resolve()
    sf_info = sf.info(str(p))
    native_sr = int(sf_info.samplerate)
    native_channels = int(sf_info.channels)
    audio = load_audio_stereo(p, target_sr)
    n = audio.shape[1]
    dur_sec = round(n / float(target_sr), 3)

    peak = float(np.max(np.abs(audio)))
    rms = float(np.sqrt(np.mean(audio ** 2)))
    peak_db = round(20.0 * np.log10(peak + 1e-12), 2)
    rms_db = round(20.0 * np.log10(rms + 1e-12), 2)

    if native_channels >= 2:
        l = audio[0].astype(np.float64)
        r = audio[1].astype(np.float64)
        denom = float(np.sqrt(np.sum(l * l)) * np.sqrt(np.sum(r * r))) + 1e-12
        corr = round(float(np.sum(l * r) / denom), 3)
    else:
        corr = 1.0

    mono = 0.5 * (audio[0] + audio[1])
    onsets_sec: list[float] = []
    phrases: list[Dict[str, Any]] = []
    est_bpm: Optional[float] = None
    est_key: Optional[str] = None
    key_conf = 0.0

    if peak > 1e-4 and n >= int(0.1 * target_sr):
        onset_times = librosa.onset.onset_detect(y=mono, sr=target_sr, units="time", backtrack=True)
        onsets_sec = [round(float(t), 3) for t in onset_times[:64]]

        intervals = librosa.effects.split(mono, top_db=32)
        for s_i, e_i in intervals[:32]:
            seg = mono[s_i:e_i]
            seg_rms = float(np.sqrt(np.mean(seg ** 2))) + 1e-12
            phrases.append({
                "start_sec": round(float(s_i) / target_sr, 3),
                "end_sec": round(float(e_i) / target_sr, 3),
                "duration_sec": round(float(e_i - s_i) / target_sr, 3),
                "rms_dbfs": round(20.0 * np.log10(seg_rms), 2),
            })

        if dur_sec >= 1.5:
            try:
                tempo, _ = librosa.beat.beat_track(y=mono, sr=target_sr)
                t_val = float(np.asarray(tempo).reshape(-1)[0])
                if np.isfinite(t_val) and t_val > 10.0:
                    est_bpm = round(t_val, 1)
            except Exception:
                est_bpm = None

        if dur_sec >= 0.4:
            try:
                chroma = librosa.feature.chroma_stft(y=mono, sr=target_sr)
                est_key, key_conf = _estimate_key_from_chroma(np.mean(chroma, axis=1))
            except Exception:
                est_key = None

    return {
        "file": str(p),
        "sample_rate": native_sr,
        "channels": native_channels,
        "duration_sec": dur_sec,
        "rms_dbfs": rms_db,
        "peak_dbfs": peak_db,
        "channel_correlation": corr,
        "polarity_inverted": bool(native_channels >= 2 and corr < -0.5),
        "estimated_bpm": est_bpm,
        "estimated_key": est_key,
        "key_confidence": key_conf,
        "onsets_sec": onsets_sec,
        "phrases": phrases,
    }
