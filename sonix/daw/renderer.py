"""Multi-track DAW timeline renderer with automation, send/return buses, sidechain, stems, and multi-format export."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import soundfile as sf

from ..schema import MusicProjectSpec, TrackSpec, SfxAssetSpec
from ..theory import humanize_timing_and_velocity, note_to_midi, parse_pitch_spec
from ..engines.synth import render_synth_note, _dynamic_lowpass
from ..engines.drums import render_drum_hit
from ..engines.sampler import render_sampler_note
from ..engines.sfx import render_sfx_asset
from ..engines.soundfont import render_soundfont_track
from ..fx.rack import apply_fx_chain, apply_sidechain
from ..fx.mastering import master_audio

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

    return cur


def _estimate_duration_beats(project: MusicProjectSpec) -> float:
    if project.duration_beats is not None and project.duration_beats > 0:
        return float(project.duration_beats)
    max_beat = 4.0
    for tr in project.tracks:
        for ev in tr.notes:
            max_beat = max(max_beat, ev.beat + ev.duration)
        for pat in tr.patterns:
            step_len = 1.0 / max(0.25, pat.steps_per_beat)
            end_b = pat.start_beat + len(pat.pattern) * step_len * max(1, pat.repeat)
            max_beat = max(max_beat, end_b)
    return max_beat


def _render_track_dry(
    track: TrackSpec,
    total_samples: int,
    sr: int,
    bpm: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Render all notes and patterns for a single track into a stereo (2, total_samples) buffer."""
    inst = track.instrument
    if inst.engine == "soundfont":
        return render_soundfont_track(track, total_samples, sr, bpm, rng)

    buf = np.zeros((2, total_samples), dtype=np.float32)
    sec_per_beat = 60.0 / bpm

    # 1. Render compact step-sequencer patterns (drums or sampler)
    for pat in track.patterns:
        step_beats = 1.0 / max(0.25, pat.steps_per_beat)
        for rep in range(max(1, pat.repeat)):
            rep_offset = pat.start_beat + rep * len(pat.pattern) * step_beats
            for idx, ch in enumerate(pat.pattern):
                if ch not in _STEP_VEL:
                    continue
                beat_pos = rep_offset + idx * step_beats
                base_vel = _STEP_VEL[ch]
                start_s, vel = humanize_timing_and_velocity(
                    beat_pos * sec_per_beat,
                    base_vel,
                    timing_jitter_ms=track.humanize_ms,
                    velocity_jitter=track.humanize_velocity,
                    swing=track.swing,
                    beat_pos=beat_pos,
                    bpm=bpm,
                    rng=rng,
                )
                hit_params = dict(inst.params)
                hit_params.update(pat.params)

                if inst.engine == "sampler" and pat.drum in inst.sample_map:
                    midi = note_to_midi(pat.pitch) if pat.pitch is not None else note_to_midi(inst.root_note)
                    hit_params.setdefault("one_shot", True)
                    hit_params.setdefault("unpitched", pat.pitch is None)
                    clip = render_sampler_note(inst.sample_map[pat.drum], midi, inst.root_note, step_beats * sec_per_beat, vel, sr, hit_params, rng)
                else:
                    midi = note_to_midi(pat.pitch) if pat.pitch is not None else None
                    clip = render_drum_hit(pat.drum, vel, sr, kit=inst.preset, midi_note=midi, params=hit_params, rng=rng)

                pos = int(start_s * sr)
                if pos < total_samples:
                    end = min(total_samples, pos + clip.shape[1])
                    buf[:, pos:end] += clip[:, :end - pos]

    # 2. Render note/chord/SFX events
    for ev in track.notes:
        start_s, vel = humanize_timing_and_velocity(
            ev.beat * sec_per_beat,
            ev.velocity,
            timing_jitter_ms=track.humanize_ms,
            velocity_jitter=track.humanize_velocity,
            swing=track.swing,
            beat_pos=ev.beat,
            bpm=bpm,
            rng=rng,
        )
        dur_s = max(0.02, ev.duration * sec_per_beat)

        if inst.engine == "drums":
            drum_name = str(ev.pitch) if not isinstance(ev.pitch, list) else str(ev.pitch[0])
            clip = render_drum_hit(drum_name, vel, sr, kit=inst.preset, params=inst.params, rng=rng)
            pos = int(start_s * sr)
            if pos < total_samples:
                end = min(total_samples, pos + clip.shape[1])
                buf[:, pos:end] += clip[:, :end - pos]
            continue

        if inst.engine == "sfx":
            archetype = str(ev.pitch) if isinstance(ev.pitch, str) else inst.preset
            sfx_spec = SfxAssetSpec(
                name=f"{track.name}_{ev.beat}",
                archetype=archetype,
                duration_sec=dur_s,
                params=inst.params,
                sample_rate=sr,
                seed=int(rng.integers(0, 1000000)),
            )
            clip = render_sfx_asset(sfx_spec) * vel
            pos = int(start_s * sr)
            if pos < total_samples:
                end = min(total_samples, pos + clip.shape[1])
                buf[:, pos:end] += clip[:, :end - pos]
            continue

        # Pitch-based engines: synth or sampler
        if isinstance(ev.pitch, str) and not ev.pitch.isdigit():
            from ..theory import parse_chord
            pitches = parse_chord(ev.pitch, default_octave=ev.octave, inversion=ev.inversion, spread=ev.spread)
        else:
            pitches = parse_pitch_spec(ev.pitch, default_octave=ev.octave)

        chord_gain = 1.0 / np.sqrt(max(1, len(pitches)))
        for note_i, midi_note in enumerate(pitches):
            strum_offset_s = (note_i * ev.strum_ms) / 1000.0
            note_params = dict(inst.params)
            if abs(ev.pitch_bend_semitones) > 1e-4:
                note_params["pitch_bend_semitones"] = ev.pitch_bend_semitones

            if inst.engine == "sampler":
                sample_path = inst.sample_path or inst.sample_map.get(str(midi_note))
                if not sample_path:
                    raise ValueError(f"Sampler track {track.name!r} missing sample_path or sample_map entry.")
                clip = render_sampler_note(sample_path, midi_note, inst.root_note, dur_s, vel, sr, note_params, rng)
            else:
                clip = render_synth_note(midi_note, dur_s, vel, sr, preset=inst.preset, params=note_params, rng=rng)

            pos = int((start_s + strum_offset_s) * sr)
            if pos < total_samples:
                end = min(total_samples, pos + clip.shape[1])
                buf[:, pos:end] += clip[:, :end - pos] * chord_gain

    return buf


def render_project(project: MusicProjectSpec) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Render a full MusicProjectSpec into (master_stereo, {track_name: stem_stereo})."""
    sr = project.sample_rate
    bpm = project.bpm
    dur_beats = _estimate_duration_beats(project)
    total_sec = dur_beats * (60.0 / bpm) + project.tail_seconds
    total_samples = int(np.ceil(total_sec * sr))
    rng = np.random.default_rng(project.seed)

    any_solo = any(t.solo for t in project.tracks)
    active_tracks = [t for t in project.tracks if (t.solo if any_solo else not t.mute)]

    # Pass 1: Render dry + per-track FX + automation in parallel across CPU cores
    def _render_one_track(idx_tr: Tuple[int, TrackSpec]) -> Tuple[str, np.ndarray]:
        idx, tr = idx_tr
        tr_rng = np.random.default_rng(project.seed + idx * 1009)
        dry = _render_track_dry(tr, total_samples, sr, bpm, tr_rng)
        wet = apply_fx_chain(dry, sr, tr.fx, bpm=bpm)
        wet = _apply_automation(wet, sr, bpm, tr)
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

    # Pass 2: Apply sidechain ducking between tracks
    for tr in active_tracks:
        if tr.sidechain and tr.sidechain.source_track in track_buffers:
            track_buffers[tr.name] = apply_sidechain(
                track_buffers[tr.name],
                track_buffers[tr.sidechain.source_track],
                sr,
                tr.sidechain,
            )

    # Pass 3: Volume, Pan, and Send Buses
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

    # Pass 4: Process Send/Return Buses and sum into Master
    for bus in project.buses:
        bus_wet = apply_fx_chain(bus_inputs[bus.name], sr, bus.fx, bpm=bpm)
        bus_gain = float(10.0 ** (bus.volume_db / 20.0))
        bus_out = bus_wet * bus_gain
        stems[f"bus_{bus.name}"] = bus_out
        master_mix += bus_out

    # Pass 5: Studio Mastering Chain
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

    # Default WAV
    sf.write(str(out), audio.T, sr, subtype=subtype)
    return out
