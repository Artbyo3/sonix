"""Music theory, note/chord/scale parsing, voicings, arpeggiation, and humanization."""

from __future__ import annotations

import re
from typing import List, Optional, Tuple
import numpy as np

NOTE_TO_SEMITONE = {
    "C": 0, "B#": 0,
    "C#": 1, "Db": 1,
    "D": 2,
    "D#": 3, "Eb": 3,
    "E": 4, "Fb": 4,
    "F": 5, "E#": 5,
    "F#": 6, "Gb": 6,
    "G": 7,
    "G#": 8, "Ab": 8,
    "A": 9,
    "A#": 10, "Bb": 10,
    "B": 11, "Cb": 11,
}

CHORD_INTERVALS = {
    "": [0, 4, 7],
    "maj": [0, 4, 7],
    "M": [0, 4, 7],
    "m": [0, 3, 7],
    "min": [0, 3, 7],
    "dim": [0, 3, 6],
    "aug": [0, 4, 8],
    "+": [0, 4, 8],
    "sus2": [0, 2, 7],
    "sus4": [0, 5, 7],
    "5": [0, 7],
    "6": [0, 4, 7, 9],
    "m6": [0, 3, 7, 9],
    "7": [0, 4, 7, 10],
    "maj7": [0, 4, 7, 11],
    "M7": [0, 4, 7, 11],
    "m7": [0, 3, 7, 10],
    "min7": [0, 3, 7, 10],
    "mMaj7": [0, 3, 7, 11],
    "dim7": [0, 3, 6, 9],
    "m7b5": [0, 3, 6, 10],
    "add9": [0, 4, 7, 14],
    "madd9": [0, 3, 7, 14],
    "9": [0, 4, 7, 10, 14],
    "maj9": [0, 4, 7, 11, 14],
    "m9": [0, 3, 7, 10, 14],
    "11": [0, 4, 7, 10, 14, 17],
    "m11": [0, 3, 7, 10, 14, 17],
    "13": [0, 4, 7, 10, 14, 21],
    "maj13": [0, 4, 7, 11, 14, 21],
    "7sus4": [0, 5, 7, 10],
    "7b9": [0, 4, 7, 10, 13],
    "7#9": [0, 4, 7, 10, 15],
}

SCALES = {
    "major": [0, 2, 4, 5, 7, 9, 11],
    "minor": [0, 2, 3, 5, 7, 8, 10],
    "dorian": [0, 2, 3, 5, 7, 9, 10],
    "phrygian": [0, 1, 3, 5, 7, 8, 10],
    "lydian": [0, 2, 4, 6, 7, 9, 11],
    "mixolydian": [0, 2, 4, 5, 7, 9, 10],
    "harmonic_minor": [0, 2, 3, 5, 7, 8, 11],
    "melodic_minor": [0, 2, 3, 5, 7, 9, 11],
    "pentatonic_major": [0, 2, 4, 7, 9],
    "pentatonic_minor": [0, 3, 5, 7, 10],
    "blues": [0, 3, 5, 6, 7, 10],
    "whole_tone": [0, 2, 4, 6, 8, 10],
    "japanese_hirajoshi": [0, 2, 3, 7, 8],
}

_NOTE_RE = re.compile(r"^([A-Ga-g])([#b]?)(-?\d)$")
_CHORD_RE = re.compile(r"^([A-Ga-g])([#b]?)([a-zA-Z0-9+#]*)(?:/([A-Ga-g][#b]?))?$")


def note_to_midi(note: str | int) -> int:
    """Convert a note name like 'C4', 'F#3', 'Bb2' or MIDI int to MIDI note number."""
    if isinstance(note, (int, np.integer)):
        return int(note)
    s = str(note).strip()
    if s.isdigit():
        return int(s)
    m = _NOTE_RE.match(s)
    if not m:
        raise ValueError(f"Invalid note name: {note!r}")
    letter = m.group(1).upper()
    acc = m.group(2)
    octave = int(m.group(3))
    semi = NOTE_TO_SEMITONE[letter + acc]
    return (octave + 1) * 12 + semi


def midi_to_freq(midi_note: float) -> float:
    """Convert MIDI note (can be fractional for microtonal/pitch bend) to Hz."""
    return 440.0 * (2.0 ** ((midi_note - 69.0) / 12.0))


def parse_chord(symbol: str, default_octave: int = 4, inversion: int = 0, spread: bool = False) -> List[int]:
    """Parse a chord symbol like 'Cmaj9', 'F#m7/A', 'Dm7b5' into a list of MIDI notes.

    If a trailing octave digit is attached to a simple note (e.g. 'C4'), returns [note_to_midi].
    """
    s = symbol.strip()
    # Check if it's a single note with octave first (e.g. C4, Eb3)
    if _NOTE_RE.match(s):
        return [note_to_midi(s)]

    # Optional explicit octave suffix like "Cmaj7@3"
    if "@" in s:
        s, oct_str = s.rsplit("@", 1)
        default_octave = int(oct_str)

    m = _CHORD_RE.match(s)
    if not m:
        raise ValueError(f"Invalid chord symbol: {symbol!r}")
    root_name = m.group(1).upper() + m.group(2)
    quality = m.group(3)
    bass_name = m.group(4)

    if quality not in CHORD_INTERVALS:
        raise ValueError(f"Unknown chord quality {quality!r} in {symbol!r}")

    root_midi = (default_octave + 1) * 12 + NOTE_TO_SEMITONE[root_name]
    notes = [root_midi + iv for iv in CHORD_INTERVALS[quality]]

    # Apply inversion
    for _ in range(max(0, inversion)):
        notes[0] += 12
        notes.sort()

    # Optional open/drop-2 spread voicing for richer pads/keys
    if spread and len(notes) >= 3:
        notes[-2] -= 12
        notes.sort()

    # Slash chord bass note
    if bass_name:
        bass_semi = NOTE_TO_SEMITONE[bass_name[0].upper() + bass_name[1:]]
        bass_midi = (default_octave) * 12 + bass_semi
        while bass_midi >= notes[0]:
            bass_midi -= 12
        notes.insert(0, bass_midi)

    return notes


def parse_pitch_spec(spec: str | int | List[str | int], default_octave: int = 4) -> List[int]:
    """Accept a single note, chord symbol, MIDI int, or list of notes/chords."""
    if isinstance(spec, list):
        out: List[int] = []
        for item in spec:
            out.extend(parse_pitch_spec(item, default_octave))
        return sorted(set(out))
    if isinstance(spec, (int, np.integer)):
        return [int(spec)]
    return parse_chord(str(spec), default_octave=default_octave)


def humanize_timing_and_velocity(
    start_sec: float,
    velocity: float,
    timing_jitter_ms: float = 0.0,
    velocity_jitter: float = 0.0,
    swing: float = 0.0,
    beat_pos: float = 0.0,
    bpm: float = 120.0,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[float, float]:
    """Apply realistic groove swing and subtle human micro-timing/velocity variation."""
    if rng is None:
        rng = np.random.default_rng()

    # 16th-note swing: delay odd 16th notes (0.25, 0.75 of a beat)
    swing_sec = 0.0
    if swing > 0.0:
        sub = (beat_pos * 4.0) % 2.0
        if abs(sub - 1.0) < 0.15:
            sixteenth_sec = (60.0 / bpm) / 4.0
            swing_sec = swing * sixteenth_sec * 0.5

    jitter_sec = 0.0
    if timing_jitter_ms > 0.0:
        jitter_sec = float(rng.normal(0.0, timing_jitter_ms / 1000.0))

    new_start = max(0.0, start_sec + swing_sec + jitter_sec)
    new_vel = velocity
    if velocity_jitter > 0.0:
        new_vel = float(np.clip(velocity + rng.normal(0.0, velocity_jitter), 0.05, 1.0))

    return new_start, new_vel


def bpm_at_beat(beat: float, default_bpm: float, tempo_map: Optional[List] = None) -> float:
    """Evaluate instantaneous BPM at a beat position given an optional tempo_map."""
    if not tempo_map:
        return float(default_bpm)
    pts = sorted(tempo_map, key=lambda pt: pt.beat)
    xs = [float(pt.beat) for pt in pts]
    ys = [max(20.0, min(300.0, float(pt.value))) for pt in pts]
    return float(np.interp(float(beat), xs, ys))


def beat_to_sec(beat: float, default_bpm: float, tempo_map: Optional[List] = None) -> float:
    """Convert a beat position to wall-clock seconds using exact piecewise-linear tempo_map integration."""
    b = float(beat)
    if not tempo_map or b <= 0.0:
        return max(0.0, b * (60.0 / float(default_bpm)))

    pts = sorted(tempo_map, key=lambda pt: pt.beat)
    xs = [float(pt.beat) for pt in pts]
    ys = [max(20.0, min(300.0, float(pt.value))) for pt in pts]

    # Integrate 60 / bpm(u) from u=0 to u=b over piecewise-linear segments
    knots = [0.0] + [x for x in xs if 0.0 < x < b] + [b]
    total_sec = 0.0
    for b0, b1 in zip(knots[:-1], knots[1:]):
        db = b1 - b0
        if db <= 1e-12:
            continue
        v0 = float(np.interp(b0, xs, ys))
        v1 = float(np.interp(b1, xs, ys))
        if abs(v1 - v0) < 1e-4:
            total_sec += db * (60.0 / v0)
        else:
            # Exact integral of 60 / (v0 + (v1-v0)*u) du over [0, db]
            total_sec += 60.0 * db * float(np.log(v1 / v0)) / (v1 - v0)
    return total_sec


_SEQ_TOKEN_RE = re.compile(
    r"^(?P<pitch>[^:@~]+)"
    r"(?::(?P<dur>[0-9]*\.?[0-9]+))?"
    r"(?:@(?P<vel>[0-9]*\.?[0-9]+))?"
    r"(?:~(?P<glide>[0-9]*\.?[0-9]+))?$"
)


def parse_sequence_string(
    seq: str,
    start_beat: float = 0.0,
    default_velocity: float = 0.82,
    octave: int = 4,
    strum_ms: float = 0.0,
    spread: bool = False,
    gate: float = 1.0,
) -> Tuple[List[dict], float]:
    """Parse compact musical shorthand into NoteEvent dicts + total duration in beats.

    Syntax: whitespace-separated tokens (optional '|' bar dividers ignored):
      PITCH[:DURATION][@VELOCITY][~GLIDE_MS]
      Rest: .:DURATION (or r:DURATION / _:DURATION)
    Examples:
      "Fmaj7:4 | G6:4 | Em7:4 | Am9:4"
      ".:0.5 A4:0.75 C5:0.75 E5:1.5@0.95 D5:0.75 B4:1.25"
      "F#1:1.5 F#2:1~55 D1:1.5"
    """
    cursor = float(start_beat)
    events: List[dict] = []
    for raw in seq.replace(",", " ").split():
        tok = raw.strip()
        if not tok or tok == "|":
            continue
        m = _SEQ_TOKEN_RE.match(tok)
        if not m:
            raise ValueError(f"Invalid sequence token: {tok!r}")
        pitch = m.group("pitch")
        dur = float(m.group("dur")) if m.group("dur") else 1.0
        if dur <= 0.0:
            raise ValueError(f"Sequence token duration must be > 0: {tok!r}")
        if pitch in (".", "r", "R", "_"):
            cursor += dur
            continue
        vel = float(m.group("vel")) if m.group("vel") else float(default_velocity)
        vel = max(0.01, min(1.0, vel))
        note_dur = max(0.05, dur * float(gate))
        ev: dict = {
            "beat": round(cursor, 6),
            "duration": round(note_dur, 6),
            "pitch": pitch,
            "velocity": vel,
            "octave": int(octave),
            "strum_ms": float(strum_ms),
            "spread": bool(spread),
        }
        if m.group("glide"):
            ev["params"] = {"glide_ms": float(m.group("glide"))}
        events.append(ev)
        cursor += dur
    return events, round(cursor - float(start_beat), 6)
