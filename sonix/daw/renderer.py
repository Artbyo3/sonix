"""Multi-track DAW timeline renderer with automation, send/return buses, sidechain, stems, and multi-format export."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import soundfile as sf

from ..schema import AudioClipSpec, InstrumentSpec, MusicProjectSpec, NoteEvent, PatternStepSpec, SequenceBlockSpec, TrackSpec, SfxAssetSpec
from ..theory import beat_to_sec, bpm_at_beat, humanize_timing_and_velocity, note_to_midi, parse_pitch_spec, parse_sequence_string
from ..engines.synth import render_synth_note, _dynamic_lowpass, _dynamic_highpass
from ..engines.drums import render_drum_hit
from ..engines.sampler import load_audio_stereo, render_sampler_note, _pitch_shift_resample
from ..engines.sfx import render_sfx_asset
from ..engines.soundfont import preflight_soundfont, render_soundfont_track
from ..fx.rack import apply_fx_chain, apply_sidechain
from ..fx.mastering import master_audio
from ..presets_registry import load_user_preset
from ..engines.synth import SYNTH_PRESETS
from ..engines.soundfont import SOUNDFONT_INSTRUMENTS
from ..engines.sfx import SFX_ARCHETYPES

_STEP_VEL = {"X": 1.0, "x": 0.85, "o": 0.55, "g": 0.28}


def _apply_pan(stereo: np.ndarray, pan: float) -> np.ndarray:
    """Constant-power stereo balance/pan (-1=L, 0=C, +1=R)."""
    if abs(pan) < 1e-4:
        return stereo
    p = float(np.clip(pan, -1.0, 1.0))
    l_gain = np.cos((p + 1.0) * 0.25 * np.pi) * 1.41421356
    r_gain = np.sin((p + 1.0) * 0.25 * np.pi) * 1.41421356
    return np.stack([stereo[0] * l_gain, stereo[1] * r_gain], axis=0).astype(np.float32)


def _apply_automation(audio: np.ndarray, sr: int, bpm: float, track: TrackSpec) -> np.ndarray:
    """Apply smooth breakpoint automation lanes (volume_db, pan, lowpass_hz, highpass_hz)."""
    if not track.automation:
        return audio
    n = audio.shape[1]
    t_beats = (np.arange(n, dtype=np.float64) / sr) * (bpm / 60.0)
    cur = audio.copy()

    for lane in track.automation:
        if not lane.points:
            continue
        pts = sorted(lane.points, key=lambda pt: pt.beat)
        xs = np.array([pt.beat for pt in pts], dtype=np.float64)
        ys = np.array([pt.value for pt in pts], dtype=np.float64)
        curve = np.interp(t_beats, xs, ys)

        if lane.param == "volume_db":
            gain = (10.0 ** (curve / 20.0)).astype(np.float32)
            cur *= gain[None, :]
        elif lane.param == "pan":
            p = np.clip(curve, -1.0, 1.0)
            l_g = (np.cos((p + 1.0) * 0.25 * np.pi) * 1.41421356).astype(np.float32)
            r_g = (np.sin((p + 1.0) * 0.25 * np.pi) * 1.41421356).astype(np.float32)
            cur[0] *= l_g
            cur[1] *= r_g
        elif lane.param == "lowpass_hz":
            cur = _dynamic_lowpass(cur, sr, curve.astype(np.float32), resonance=0.18, drive=1.0)
        elif lane.param == "highpass_hz":
            cur = _dynamic_highpass(cur, sr, curve.astype(np.float32), resonance=0.08, drive=1.0)

    return cur


def _expand_seq_blocks(
    field_val,
    default_octave: int,
    default_velocity: float,
    default_strum_ms: float,
    default_spread: bool,
    default_gate: float,
) -> List[NoteEvent]:
    if not field_val:
        return []
    if isinstance(field_val, str):
        blocks = [
            SequenceBlockSpec(
                seq=field_val,
                octave=default_octave,
                velocity=default_velocity,
                strum_ms=default_strum_ms,
                spread=default_spread,
                gate=default_gate,
            )
        ]
    elif isinstance(field_val, SequenceBlockSpec):
        blocks = [field_val]
    else:
        blocks = list(field_val)

    out: List[NoteEvent] = []
    for blk in blocks:
        ev_dicts, seq_len = parse_sequence_string(
            blk.seq,
            start_beat=0.0,
            default_velocity=blk.velocity,
            octave=blk.octave,
            strum_ms=blk.strum_ms,
            spread=blk.spread,
            gate=blk.gate,
        )
        step = blk.length_beats if blk.length_beats is not None else max(seq_len, 0.25)
        for rep in range(max(1, blk.repeat)):
            offset = blk.beat + rep * step
            for d in ev_dicts:
                ev = NoteEvent.model_validate({**d, "beat": d["beat"] + offset})
                out.append(ev)
    return out


def _expand_track_phrases(track: TrackSpec, phrases: Dict[str, object]) -> TrackSpec:
    """Expand track.chords, track.melody, and track.phrase_refs into concrete NoteEvents."""
    if not track.phrase_refs and not track.chords and not track.melody:
        return track
    extra: List[NoteEvent] = []
    extra.extend(_expand_seq_blocks(track.chords, default_octave=3, default_velocity=0.76, default_strum_ms=18.0, default_spread=True, default_gate=0.95))
    extra.extend(_expand_seq_blocks(track.melody, default_octave=4, default_velocity=0.85, default_strum_ms=0.0, default_spread=False, default_gate=1.0))

    for ref in track.phrase_refs:
        raw_phrase = phrases.get(ref.phrase)
        if raw_phrase is None:
            raise ValueError(f"Track {track.name!r} references unknown phrase {ref.phrase!r}")

        if isinstance(raw_phrase, str):
            ev_dicts, seq_len = parse_sequence_string(
                raw_phrase,
                start_beat=0.0,
                default_velocity=0.82,
                octave=ref.octave if ref.octave is not None else 4,
                strum_ms=ref.strum_ms if ref.strum_ms is not None else 0.0,
                spread=ref.spread if ref.spread is not None else False,
                gate=ref.gate if ref.gate is not None else 1.0,
            )
            src_notes = [NoteEvent.model_validate(d) for d in ev_dicts]
            default_len = seq_len
        elif isinstance(raw_phrase, SequenceBlockSpec):
            ev_dicts, seq_len = parse_sequence_string(
                raw_phrase.seq,
                start_beat=0.0,
                default_velocity=raw_phrase.velocity,
                octave=ref.octave if ref.octave is not None else raw_phrase.octave,
                strum_ms=ref.strum_ms if ref.strum_ms is not None else raw_phrase.strum_ms,
                spread=ref.spread if ref.spread is not None else raw_phrase.spread,
                gate=ref.gate if ref.gate is not None else raw_phrase.gate,
            )
            src_notes = [NoteEvent.model_validate(d) for d in ev_dicts]
            default_len = raw_phrase.length_beats or seq_len
        else:
            src_notes = list(raw_phrase)
            default_len = max((n.beat + n.duration for n in src_notes), default=4.0)

        p_len = ref.length_beats if ref.length_beats is not None else max(default_len, 0.25)
        for rep in range(max(1, ref.repeat)):
            offset = ref.beat + rep * p_len
            for n in src_notes:
                pitch = n.pitch
                if ref.transpose != 0:
                    if isinstance(pitch, str) and not pitch.isdigit():
                        from ..theory import parse_chord
                        mids = parse_chord(pitch, default_octave=n.octave, inversion=n.inversion, spread=n.spread)
                        pitch = [m + ref.transpose for m in mids]
                    else:
                        mids = parse_pitch_spec(pitch, default_octave=n.octave)
                        pitch = [m + ref.transpose for m in mids] if len(mids) > 1 else (mids[0] + ref.transpose)
                updates = {
                    "beat": n.beat + offset,
                    "pitch": pitch,
                    "velocity": float(np.clip(n.velocity * ref.velocity_scale, 0.01, 1.0)),
                }
                if ref.strum_ms is not None:
                    updates["strum_ms"] = ref.strum_ms
                if ref.spread is not None:
                    updates["spread"] = ref.spread
                if ref.octave is not None and not isinstance(raw_phrase, (str, SequenceBlockSpec)):
                    updates["octave"] = ref.octave
                if ref.gate is not None and not isinstance(raw_phrase, (str, SequenceBlockSpec)):
                    updates["duration"] = max(0.05, n.duration * ref.gate)
                extra.append(n.model_copy(update=updates))
    return track.model_copy(update={"notes": list(track.notes) + extra, "phrase_refs": [], "chords": None, "melody": None})


def _estimate_duration_beats(project: MusicProjectSpec) -> float:
    if project.duration_beats is not None and project.duration_beats > 0:
        return float(project.duration_beats)
    max_beat = 4.0
    for raw_tr in project.tracks:
        tr = _expand_track_phrases(raw_tr, project.phrases)
        for ev in tr.notes:
            max_beat = max(max_beat, ev.beat + ev.duration)
        for pat in tr.patterns:
            step_len = 1.0 / max(0.25, pat.steps_per_beat)
            end_b = pat.start_beat + len(pat.pattern) * step_len * max(1, pat.repeat)
            max_beat = max(max_beat, end_b)
        for cl in tr.clips:
            max_beat = max(max_beat, cl.beat + (cl.duration_beats or 8.0))
    return max_beat


def _trim_silence_stereo(audio: np.ndarray, top_db: float = 34.0) -> np.ndarray:
    """Fast numpy silence trimmer for stereo (2, N) float32 clips."""
    mono_abs = np.max(np.abs(audio), axis=0)
    peak = float(np.max(mono_abs))
    if peak < 1e-7:
        return audio
    thresh = peak * (10.0 ** (-float(top_db) / 20.0))
    active = np.nonzero(mono_abs >= thresh)[0]
    if active.size == 0:
        return audio
    s = int(active[0])
    e = int(active[-1]) + 1
    return audio[:, s:max(s + 16, e)].copy()


def _render_clip_audio(clip: AudioClipSpec, sr: int, bpm: float) -> np.ndarray:
    """Load and process one AudioClipSpec (trim, normalize, pitch, reverse, varispeed rewind, fade, pan)."""
    audio = load_audio_stereo(clip.path, sr)
    sec_per_beat = 60.0 / bpm

    if clip.start_sec > 0.0 or clip.end_sec is not None:
        s_i = max(0, int(clip.start_sec * sr))
        e_i = int(clip.end_sec * sr) if clip.end_sec is not None else audio.shape[1]
        dur_s = audio.shape[1] / float(sr)
        if s_i >= audio.shape[1]:
            raise ValueError(
                f"Clip start_sec={clip.start_sec:g}s exceeds file '{clip.path}' duration ({dur_s:.3f}s)."
            )
        if e_i <= s_i:
            raise ValueError(
                f"Clip end_sec={clip.end_sec:g}s must exceed start_sec={clip.start_sec:g}s for '{clip.path}'."
            )
        audio = audio[:, s_i:min(e_i, audio.shape[1])].copy()

    if clip.trim_silence:
        audio = _trim_silence_stereo(audio, top_db=clip.trim_db)

    if clip.tempo_warp:
        rate: Optional[float] = None
        if clip.source_bpm is not None:
            rate = float(bpm) / float(clip.source_bpm)
        elif clip.duration_beats is not None and audio.shape[1] > 16:
            target_s = float(clip.duration_beats) * sec_per_beat
            cur_s = float(audio.shape[1]) / float(sr)
            if target_s > 0.02:
                rate = cur_s / target_s
        if rate is not None and abs(rate - 1.0) > 1e-3:
            import librosa
            clamped_rate = float(np.clip(rate, 0.25, 4.0))
            l = librosa.effects.time_stretch(audio[0], rate=clamped_rate)
            r = librosa.effects.time_stretch(audio[1], rate=clamped_rate)
            n_min = min(len(l), len(r))
            audio = np.stack([l[:n_min], r[:n_min]], axis=0).astype(np.float32)

    if abs(clip.pitch_semitones) > 1e-4:
        audio = _pitch_shift_resample(audio, clip.pitch_semitones)

    if clip.time_rewind:
        rev = audio[:, ::-1].copy()
        target_sec = (clip.duration_beats * sec_per_beat) if clip.duration_beats else (rev.shape[1] / sr)
        n_out = max(64, int(round(target_sec * sr)))
        u = np.linspace(0.0, 1.0, n_out, dtype=np.float64)
        idx = (u ** float(clip.rewind_speed_curve)) * max(1, rev.shape[1] - 1)
        xs = np.arange(rev.shape[1], dtype=np.float64)
        l = np.interp(idx, xs, rev[0]).astype(np.float32)
        r = np.interp(idx, xs, rev[1]).astype(np.float32)
        env = (np.sin(np.pi * u) ** 0.7).astype(np.float32)
        audio = np.stack([l * env, r * env], axis=0)
    else:
        if clip.reverse:
            audio = audio[:, ::-1].copy()
        if clip.duration_beats is not None:
            n_max = max(16, int(round(clip.duration_beats * sec_per_beat * sr)))
            audio = audio[:, :min(n_max, audio.shape[1])].copy()

    if clip.normalize_rms_db is not None:
        rms = float(np.sqrt(np.mean(audio ** 2))) + 1e-9
        target_lin = 10.0 ** (float(clip.normalize_rms_db) / 20.0)
        audio = np.clip(audio * (target_lin / rms), -0.98, 0.98).astype(np.float32)

    fade_n = min(int(clip.fade_ms * 0.001 * sr), audio.shape[1] // 4)
    if fade_n > 1:
        fi = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
        fo = np.linspace(1.0, 0.0, fade_n, dtype=np.float32)
        audio[:, :fade_n] *= fi[None, :]
        audio[:, -fade_n:] *= fo[None, :]

    if abs(clip.gain_db) > 1e-4:
        audio = audio * float(10.0 ** (clip.gain_db / 20.0))
    audio = _apply_pan(audio, clip.pan)
    return audio.astype(np.float32)


def _expand_drum_variations(patterns: List[PatternStepSpec], seed: int) -> List[PatternStepSpec]:
    """Expand pattern variation & fill_every_bars into concrete non-repetitive per-repeat patterns."""
    if not any(p.variation > 0.0 or p.fill_every_bars > 0 for p in patterns):
        return patterns
    rng = np.random.default_rng(seed + 7919)
    out: List[PatternStepSpec] = []
    for pat in patterns:
        if pat.variation <= 0.0 and pat.fill_every_bars <= 0:
            out.append(pat)
            continue
        step_beats = 1.0 / max(0.25, pat.steps_per_beat)
        pat_beats = len(pat.pattern) * step_beats
        for rep in range(max(1, pat.repeat)):
            chars = list(pat.pattern)
            rep_start = pat.start_beat + rep * pat_beats
            if pat.variation > 0.0 and rep > 0:
                for i, ch in enumerate(chars):
                    if ch == "." and rng.random() < pat.variation * 0.14:
                        chars[i] = "g"
                    elif ch == "g" and rng.random() < pat.variation * 0.35:
                        chars[i] = "." if rng.random() < 0.5 else "o"
                    elif ch == "x" and rng.random() < pat.variation * 0.18:
                        chars[i] = "X" if rng.random() < 0.5 else "o"
            if pat.fill_every_bars > 0:
                end_bar = int(round((rep_start + pat_beats) / 4.0))
                if end_bar > 0 and (end_bar % pat.fill_every_bars == 0):
                    tail_steps = min(len(chars), max(2, int(round(pat.steps_per_beat))))
                    d = pat.drum.lower()
                    if d in ("snare", "sd", "tom_low", "tom_mid", "tom_high", "rim"):
                        fill_seq = ["g", "x", "o", "X"] if tail_steps >= 4 else ["x", "X"]
                        for k in range(tail_steps):
                            chars[-tail_steps + k] = fill_seq[k % len(fill_seq)]
                    elif d in ("hihat_closed", "hh", "ch"):
                        for k in range(tail_steps):
                            chars[-tail_steps + k] = "x" if k % 2 == 0 else "o"
            out.append(pat.model_copy(update={
                "pattern": "".join(chars),
                "start_beat": rep_start,
                "repeat": 1,
                "variation": 0.0,
                "fill_every_bars": 0,
            }))
    return out


def _apply_dropouts(audio: np.ndarray, sr: int, bpm: float, dropouts: List[List[float]], tempo_map: Optional[List] = None) -> np.ndarray:
    """Apply clean pocket-silence dropout windows [[start_beat, end_beat], ...] with 10ms anti-click fades."""
    if not dropouts:
        return audio
    out = audio.copy()
    n = out.shape[1]
    fade = min(int(0.010 * sr), 512)
    for win in dropouts:
        if len(win) < 2:
            continue
        s_idx = max(0, int(round(beat_to_sec(float(win[0]), bpm, tempo_map) * sr)))
        e_idx = min(n, int(round(beat_to_sec(float(win[1]), bpm, tempo_map) * sr)))
        if e_idx <= s_idx:
            continue
        f = min(fade, (e_idx - s_idx) // 2)
        if f > 2:
            out[:, s_idx:s_idx + f] *= np.linspace(1.0, 0.0, f, dtype=np.float32)[None, :]
            out[:, e_idx - f:e_idx] *= np.linspace(0.0, 1.0, f, dtype=np.float32)[None, :]
            if e_idx - f > s_idx + f:
                out[:, s_idx + f:e_idx - f] = 0.0
        else:
            out[:, s_idx:e_idx] = 0.0
    return out


def _render_track_dry(
    track: TrackSpec,
    total_samples: int,
    sr: int,
    bpm: float,
    rng: np.random.Generator,
    tempo_map: Optional[List] = None,
) -> np.ndarray:
    """Render all notes, patterns, layers, and audio clips for a single track into a stereo (2, total_samples) buffer."""
    if track.patterns and any(p.variation > 0.0 or p.fill_every_bars > 0 for p in track.patterns):
        track = track.model_copy(update={"patterns": _expand_drum_variations(track.patterns, int(rng.integers(0, 1_000_000)))})

    if track.instrument.layers:
        buf = np.zeros((2, total_samples), dtype=np.float32)
        for li, layer in enumerate(track.instrument.layers):
            layer_notes = track.notes
            if layer.octave_shift != 0 and layer_notes:
                layer_notes = [n.model_copy(update={"octave": n.octave + layer.octave_shift}) for n in layer_notes]
            l_params = dict(layer.params)
            if abs(layer.detune_cents) > 1e-3:
                l_params["detune_cents"] = float(l_params.get("detune_cents", 0.0)) + layer.detune_cents
            sub_inst = InstrumentSpec(
                engine=layer.engine,
                preset=layer.preset,
                params=l_params,
                soundfont_path=layer.soundfont_path or track.instrument.soundfont_path,
                sample_path=layer.sample_path or track.instrument.sample_path,
                root_note=layer.root_note,
            )
            sub_track = track.model_copy(update={
                "instrument": sub_inst,
                "notes": layer_notes,
                "clips": track.clips if li == 0 else [],
            })
            l_rng = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
            l_buf = _render_track_dry(sub_track, total_samples, sr, bpm, l_rng, tempo_map=tempo_map)
            l_gain = float(10.0 ** (layer.gain_db / 20.0))
            buf += _apply_pan(l_buf * l_gain, layer.pan)
        return buf

    inst = track.instrument
    if not inst.layers:
        is_builtin = (
            (inst.engine == "synth" and inst.preset in SYNTH_PRESETS)
            or (inst.engine == "soundfont" and inst.preset in SOUNDFONT_INSTRUMENTS)
            or (inst.engine == "drums" and inst.preset in ("modern", "808", "909", "lofi", "acoustic", "cinematic", "breakbeat"))
            or (inst.engine == "sfx" and inst.preset in SFX_ARCHETYPES)
        )
        if not is_builtin:
            user_inst = load_user_preset(inst.preset)
            if user_inst is not None:
                merged_params = dict(user_inst.params)
                merged_params.update(inst.params)
                resolved_inst = user_inst.model_copy(update={"params": merged_params})
                return _render_track_dry(
                    track.model_copy(update={"instrument": resolved_inst}),
                    total_samples,
                    sr,
                    bpm,
                    rng,
                    tempo_map=tempo_map,
                )

    if inst.engine == "soundfont":
        buf = render_soundfont_track(track, total_samples, sr, bpm, rng, tempo_map=tempo_map)
    else:
        buf = np.zeros((2, total_samples), dtype=np.float32)

    for cl in track.clips:
        clip_bpm = bpm_at_beat(cl.beat, bpm, tempo_map)
        clip_audio = _render_clip_audio(cl, sr, clip_bpm)
        pos = int(round(beat_to_sec(cl.beat, bpm, tempo_map) * sr))
        if 0 <= pos < total_samples:
            end = min(total_samples, pos + clip_audio.shape[1])
            buf[:, pos:end] += clip_audio[:, :end - pos]

    if inst.engine == "soundfont":
        return buf

    for pat in track.patterns:
        step_beats = 1.0 / max(0.25, pat.steps_per_beat)
        for rep in range(max(1, pat.repeat)):
            rep_offset = pat.start_beat + rep * len(pat.pattern) * step_beats
            for idx, ch in enumerate(pat.pattern):
                if ch not in _STEP_VEL:
                    continue
                beat_pos = rep_offset + idx * step_beats
                base_vel = _STEP_VEL[ch]
                cur_bpm = bpm_at_beat(beat_pos, bpm, tempo_map)
                start_s, vel = humanize_timing_and_velocity(
                    beat_to_sec(beat_pos, bpm, tempo_map),
                    base_vel,
                    timing_jitter_ms=track.humanize_ms,
                    velocity_jitter=track.humanize_velocity,
                    swing=track.swing,
                    beat_pos=beat_pos,
                    bpm=cur_bpm,
                    rng=rng,
                )
                hit_params = dict(inst.params)
                hit_params.update(pat.params)

                if inst.engine == "sampler" and pat.drum in inst.sample_map:
                    midi = note_to_midi(pat.pitch) if pat.pitch is not None else note_to_midi(inst.root_note)
                    hit_params.setdefault("one_shot", True)
                    hit_params.setdefault("unpitched", pat.pitch is None)
                    clip = render_sampler_note(inst.sample_map[pat.drum], midi, inst.root_note, step_beats * (60.0 / cur_bpm), vel, sr, hit_params, rng)
                else:
                    midi = note_to_midi(pat.pitch) if pat.pitch is not None else None
                    clip = render_drum_hit(pat.drum, vel, sr, kit=inst.preset, midi_note=midi, params=hit_params, rng=rng)

                pos = int(start_s * sr)
                if pos < total_samples:
                    end = min(total_samples, pos + clip.shape[1])
                    buf[:, pos:end] += clip[:, :end - pos]

    prev_synth_midi: Optional[int] = None
    for ev in sorted(track.notes, key=lambda e: e.beat):
        cur_bpm = bpm_at_beat(ev.beat, bpm, tempo_map)
        start_s_raw = beat_to_sec(ev.beat, bpm, tempo_map)
        end_s_raw = beat_to_sec(ev.beat + ev.duration, bpm, tempo_map)
        start_s, vel = humanize_timing_and_velocity(
            start_s_raw,
            ev.velocity,
            timing_jitter_ms=track.humanize_ms,
            velocity_jitter=track.humanize_velocity,
            swing=track.swing,
            beat_pos=ev.beat,
            bpm=cur_bpm,
            rng=rng,
        )
        dur_s = max(0.02, end_s_raw - start_s_raw)

        if inst.engine == "drums":
            drum_name = str(ev.pitch) if not isinstance(ev.pitch, list) else str(ev.pitch[0])
            hit_p = dict(inst.params)
            if ev.params:
                hit_p.update(ev.params)
            stutter_n = max(1, int(ev.stutter))
            sub_dur = dur_s / stutter_n
            for st_i in range(stutter_n):
                clip = render_drum_hit(drum_name, vel, sr, kit=inst.preset, params=hit_p, rng=rng)
                if ev.reverse:
                    clip = clip[:, ::-1].copy()
                pos = int((start_s + st_i * sub_dur) * sr)
                if pos < total_samples:
                    end = min(total_samples, pos + clip.shape[1])
                    buf[:, pos:end] += clip[:, :end - pos]
            continue

        if inst.engine == "sfx":
            archetype = str(ev.pitch) if isinstance(ev.pitch, str) else inst.preset
            sfx_p = dict(inst.params)
            if ev.params:
                sfx_p.update(ev.params)
            sfx_spec = SfxAssetSpec(
                name=f"{track.name}_{ev.beat}",
                archetype=archetype,
                duration_sec=dur_s,
                params=sfx_p,
                sample_rate=sr,
                seed=int(rng.integers(0, 1000000)),
            )
            clip = render_sfx_asset(sfx_spec) * vel
            if ev.reverse:
                clip = clip[:, ::-1].copy()
            pos = int(start_s * sr)
            if pos < total_samples:
                end = min(total_samples, pos + clip.shape[1])
                buf[:, pos:end] += clip[:, :end - pos]
            continue

        if isinstance(ev.pitch, str) and not ev.pitch.isdigit():
            from ..theory import parse_chord
            pitches = parse_chord(ev.pitch, default_octave=ev.octave, inversion=ev.inversion, spread=ev.spread)
        else:
            pitches = parse_pitch_spec(ev.pitch, default_octave=ev.octave)

        chord_gain = 1.0 / np.sqrt(max(1, len(pitches)))
        stutter_n = max(1, int(ev.stutter))
        sub_dur = dur_s / stutter_n
        for st_i in range(stutter_n):
            for note_i, midi_note in enumerate(pitches):
                strum_offset_s = (note_i * ev.strum_ms) / 1000.0
                note_params = dict(inst.params)
                if ev.params:
                    note_params.update(ev.params)
                if ev.reverse:
                    note_params["reverse"] = True
                if ev.slice_index is not None:
                    note_params["slice_index"] = ev.slice_index
                if abs(ev.pitch_bend_semitones) > 1e-4:
                    note_params["pitch_bend_semitones"] = ev.pitch_bend_semitones

                if inst.engine == "sampler":
                    sample_path = inst.sample_path or inst.sample_map.get(str(midi_note))
                    if not sample_path:
                        raise ValueError(f"Sampler track {track.name!r} missing sample_path or sample_map entry.")
                    clip = render_sampler_note(sample_path, midi_note, inst.root_note, sub_dur, vel, sr, note_params, rng)
                else:
                    note_params["_bpm"] = cur_bpm
                    if (
                        len(pitches) == 1
                        and prev_synth_midi is not None
                        and float(note_params.get("glide_ms", 0.0)) > 0.5
                    ):
                        note_params["glide_from_midi"] = prev_synth_midi
                    clip = render_synth_note(midi_note, sub_dur, vel, sr, preset=inst.preset, params=note_params, rng=rng)
                    if len(pitches) == 1:
                        prev_synth_midi = int(midi_note)

                pos = int((start_s + st_i * sub_dur + strum_offset_s) * sr)
                if pos < total_samples:
                    end = min(total_samples, pos + clip.shape[1])
                    buf[:, pos:end] += clip[:, :end - pos] * chord_gain

    return buf


def _track_cache_key(tr: TrackSpec, total_samples: int, sr: int, bpm: float, seed: int) -> str:
    """Compute a deterministic content hash for a single track (including referenced audio files)."""
    payload = {
        "v": "0.10.0",
        "track": tr.model_dump(mode="json", exclude={"volume_db", "pan", "mute", "solo", "sends", "sidechain"}),
        "total_samples": total_samples,
        "sr": sr,
        "bpm": bpm,
        "seed": seed,
        "files": [],
    }
    paths = []
    if tr.instrument.sample_path:
        paths.append(tr.instrument.sample_path)
    paths.extend(tr.instrument.sample_map.values())
    if tr.instrument.soundfont_path:
        paths.append(tr.instrument.soundfont_path)
    for cl in tr.clips:
        paths.append(cl.path)
    for p_str in sorted(set(paths)):
        p = Path(p_str)
        if p.exists():
            st = p.stat()
            payload["files"].append([str(p.resolve()), st.st_size, int(st.st_mtime_ns)])
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


def render_project(
    project: MusicProjectSpec,
    cache_dir: Optional[str | Path] = None,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Render a full MusicProjectSpec into (master_stereo, {track_name: stem_stereo})."""
    sr = project.sample_rate
    bpm = project.bpm
    tempo_map = project.tempo_map or None
    dur_beats = _estimate_duration_beats(project)
    total_sec = beat_to_sec(dur_beats, bpm, tempo_map) + project.tail_seconds
    total_samples = int(np.ceil(total_sec * sr))
    rng = np.random.default_rng(project.seed)

    any_solo = any(t.solo for t in project.tracks)
    active_tracks = [
        _expand_track_phrases(t, project.phrases)
        for t in project.tracks
        if (t.solo if any_solo else not t.mute)
    ]

    preflight_soundfont(active_tracks)

    cache_path = Path(cache_dir) if cache_dir else None
    if cache_path:
        cache_path.mkdir(parents=True, exist_ok=True)

    def _render_one_track(idx_tr: Tuple[int, TrackSpec]) -> Tuple[str, np.ndarray]:
        idx, tr = idx_tr
        tr_seed = project.seed + idx * 1009
        cache_file = None
        if cache_path:
            key = _track_cache_key(tr, total_samples, sr, bpm, tr_seed)
            cache_file = cache_path / f"{tr.name}_{key}.npy"
            if cache_file.exists():
                cached = np.load(str(cache_file))
                if cached.shape == (2, total_samples) and cached.dtype == np.float32:
                    return tr.name, cached

        tr_rng = np.random.default_rng(tr_seed)
        dry = _render_track_dry(tr, total_samples, sr, bpm, tr_rng, tempo_map=tempo_map)
        wet = apply_fx_chain(dry, sr, tr.fx, bpm=bpm)
        wet = _apply_automation(wet, sr, bpm, tr)
        if tr.dropouts:
            wet = _apply_dropouts(wet, sr, bpm, tr.dropouts, tempo_map=tempo_map)
        if cache_file is not None:
            tmp = cache_file.with_suffix(".tmp.npy")
            np.save(str(tmp), wet)
            tmp.replace(cache_file)
        return tr.name, wet

    track_buffers: Dict[str, np.ndarray] = {}
    if len(active_tracks) > 1:
        with ThreadPoolExecutor(max_workers=min(8, len(active_tracks))) as pool:
            for name, buf in pool.map(_render_one_track, enumerate(active_tracks)):
                track_buffers[name] = buf
    else:
        for idx, tr in enumerate(active_tracks):
            name, buf = _render_one_track((idx, tr))
            track_buffers[name] = buf

    for tr in active_tracks:
        if tr.sidechain and tr.sidechain.source_track in track_buffers:
            track_buffers[tr.name] = apply_sidechain(
                track_buffers[tr.name],
                track_buffers[tr.sidechain.source_track],
                sr,
                tr.sidechain,
            )

    bus_inputs: Dict[str, np.ndarray] = {
        b.name: np.zeros((2, total_samples), dtype=np.float32) for b in project.buses
    }
    stems: Dict[str, np.ndarray] = {}
    master_mix = np.zeros((2, total_samples), dtype=np.float32)

    for tr in active_tracks:
        gain = float(10.0 ** (tr.volume_db / 20.0))
        staged = _apply_pan(track_buffers[tr.name] * gain, tr.pan)
        stems[tr.name] = staged
        master_mix += staged

        for bus_name, send_db in tr.sends.items():
            if bus_name in bus_inputs:
                send_gain = float(10.0 ** (send_db / 20.0))
                bus_inputs[bus_name] += staged * send_gain

    for bus in project.buses:
        bus_wet = apply_fx_chain(bus_inputs[bus.name], sr, bus.fx, bpm=bpm)
        bus_gain = float(10.0 ** (bus.volume_db / 20.0))
        bus_out = bus_wet * bus_gain
        stems[f"bus_{bus.name}"] = bus_out
        master_mix += bus_out

    m = project.master
    mastered = master_audio(
        master_mix,
        sr,
        target_lufs=m.target_lufs,
        true_peak_db=m.true_peak_db,
        glue_compression=m.glue_compression,
        warmth=m.warmth,
        stereo_width=m.stereo_width,
        extra_fx=m.fx,
        bpm=bpm,
        auto_balance=m.auto_balance,
    )
    return mastered, stems


def export_audio(audio: np.ndarray, sr: int, output_path: str | Path, subtype: str = "PCM_24") -> Path:
    """Export stereo (2, N) float32 audio to WAV, FLAC, OGG, or MP3 (via ffmpeg)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ext = out.suffix.lower()

    if ext in (".wav", ".flac", ".ogg"):
        sf_subtype = subtype if ext == ".wav" else None
        sf.write(str(out), audio.T, sr, subtype=sf_subtype)
        return out

    if ext in (".mp3", ".m4a", ".aac"):
        tmp_wav = out.with_suffix(".tmp_sonix.wav")
        sf.write(str(tmp_wav), audio.T, sr, subtype="PCM_24")
        try:
            cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp_wav), "-b:a", "320k", str(out)]
            subprocess.run(cmd, check=True)
        finally:
            if tmp_wav.exists():
                tmp_wav.unlink()
        return out

    sf.write(str(out), audio.T, sr, subtype=subtype)
    return out
