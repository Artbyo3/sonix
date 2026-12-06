"""Full MIDI (.mid) import and export for Sonix DAW projects."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple
import mido

from ..schema import InstrumentSpec, MusicProjectSpec, NoteEvent, TrackSpec
from ..theory import parse_pitch_spec


def import_midi_to_spec(midi_path: str | Path, name: str | None = None) -> MusicProjectSpec:
    """Import a standard .mid file into an editable Sonix MusicProjectSpec."""
    mid = mido.MidiFile(str(midi_path))
    tpb = mid.ticks_per_beat or 480
    bpm = 120.0

    # Extract initial tempo
    for tr in mid.tracks:
        for msg in tr:
            if msg.type == "set_tempo":
                bpm = float(mido.tempo2bpm(msg.tempo))
                break

    tracks: List[TrackSpec] = []
    for idx, tr in enumerate(mid.tracks):
        abs_ticks = 0
        active: Dict[Tuple[int, int], Tuple[int, int]] = {}
        events: List[NoteEvent] = []
        track_name = f"track_{idx}"
        is_drums = False

        for msg in tr:
            abs_ticks += msg.time
            if msg.type == "track_name" and msg.name.strip():
                track_name = msg.name.strip().replace(" ", "_").lower()
            elif msg.type == "note_on" and msg.velocity > 0:
                if msg.channel == 9:
                    is_drums = True
                active[(msg.channel, msg.note)] = (abs_ticks, msg.velocity)
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                key = (msg.channel, msg.note)
                if key in active:
                    start_t, vel = active.pop(key)
                    dur_beats = max(0.0625, (abs_ticks - start_t) / tpb)
                    events.append(NoteEvent(
                        beat=round(start_t / tpb, 4),
                        duration=round(dur_beats, 4),
                        pitch=int(msg.note) if not is_drums else _gm_drum_name(msg.note),
                        velocity=round(max(0.05, vel / 127.0), 3),
                    ))

        if events:
            inst = InstrumentSpec(engine="drums", preset="modern") if is_drums else InstrumentSpec(engine="synth", preset="rhodes_ep")
            tracks.append(TrackSpec(name=track_name, instrument=inst, notes=sorted(events, key=lambda e: e.beat)))

    return MusicProjectSpec(
        name=name or Path(midi_path).stem,
        bpm=round(bpm, 2),
        tracks=tracks,
    )


def _gm_drum_name(note: int) -> str:
    gm = {
        35: "kick", 36: "kick", 37: "rim", 38: "snare", 39: "clap", 40: "snare",
        41: "tom_low", 42: "hihat_closed", 43: "tom_low", 44: "hihat_closed",
        45: "tom_mid", 46: "hihat_open", 47: "tom_mid", 48: "tom_high",
        49: "crash", 50: "tom_high", 51: "ride", 70: "shaker",
    }
    return gm.get(note, "kick")


def export_spec_to_midi(project: MusicProjectSpec, out_path: str | Path) -> Path:
    """Export a MusicProjectSpec's note tracks to a multi-track .mid file."""
    tpb = 480
    mid = mido.MidiFile(ticks_per_beat=tpb)
    tempo_track = mido.MidiTrack()
    tempo_track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(project.bpm), time=0))
    mid.tracks.append(tempo_track)

    for ch_idx, tr in enumerate(project.tracks):
        if tr.instrument.engine == "sfx":
            continue
        midi_tr = mido.MidiTrack()
        midi_tr.append(mido.MetaMessage("track_name", name=tr.name, time=0))
        channel = 9 if tr.instrument.engine == "drums" else (ch_idx % 9)

        msgs: List[Tuple[int, mido.Message]] = []
        for ev in tr.notes:
            start_t = int(round(ev.beat * tpb))
            end_t = int(round((ev.beat + ev.duration) * tpb))
            vel = int(max(1, min(127, round(ev.velocity * 127))))
            if tr.instrument.engine == "drums":
                pitches = [36]
            else:
                pitches = parse_pitch_spec(ev.pitch, default_octave=ev.octave)
            for p in pitches:
                p_clamped = max(0, min(127, int(p)))
                msgs.append((start_t, mido.Message("note_on", note=p_clamped, velocity=vel, channel=channel, time=0)))
                msgs.append((end_t, mido.Message("note_off", note=p_clamped, velocity=0, channel=channel, time=0)))

        msgs.sort(key=lambda item: item[0])
        last_t = 0
        for tick, msg in msgs:
            msg.time = max(0, tick - last_t)
            last_t = tick
            midi_tr.append(msg)
        mid.tracks.append(midi_tr)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    mid.save(str(out))
    return out
