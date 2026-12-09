"""Pydantic schemas for Sonix agent-first declarative music and SFX specs."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Union
from pydantic import BaseModel, Field


class FxUnitSpec(BaseModel):
    """A single audio effect unit in a track, bus, or master rack."""
    type: str = Field(
        ...,
        description=(
            "Effect type: highpass, lowpass, peak_eq, low_shelf, high_shelf, "
            "compressor, limiter, reverb, convolution_reverb, delay, ping_pong_delay, "
            "chorus, phaser, saturation, distortion, bitcrush, stereo_width, "
            "pitch_shift, gain, gate, vst3"
        ),
    )
    params: Dict[str, Any] = Field(default_factory=dict)
    bypass: bool = False


class SidechainSpec(BaseModel):
    """Sidechain ducking triggered by another track (e.g., kick ducking bass/pads)."""
    source_track: str
    threshold_db: float = -24.0
    ratio: float = 6.0
    attack_ms: float = 4.0
    release_ms: float = 140.0
    depth_db: float = -9.0


class AutomationPoint(BaseModel):
    beat: float
    value: float


class AutomationLane(BaseModel):
    param: Literal["volume_db", "pan", "lowpass_hz", "highpass_hz", "expression", "modulation"]
    points: List[AutomationPoint] = Field(default_factory=list)


class AudioClipSpec(BaseModel):
    """A timeline audio clip (vocal chop, foley, loop, riser) placed directly on a DAW track."""
    path: str = Field(..., description="Path to audio file (WAV/MP3/FLAC/OGG)")
    beat: float = Field(0.0, ge=0.0, description="Start position in beats")
    duration_beats: Optional[float] = Field(None, gt=0.0, description="Optional target duration in beats (truncates or sets rewind length)")
    start_sec: float = Field(0.0, ge=0.0, description="Trim start inside source audio in seconds")
    end_sec: Optional[float] = Field(None, description="Optional trim end inside source audio in seconds")
    gain_db: float = 0.0
    pan: float = Field(0.0, ge=-1.0, le=1.0)
    pitch_semitones: float = 0.0
    trim_silence: bool = Field(False, description="Auto-trim leading/trailing silence before placement")
    trim_db: float = Field(34.0, description="Silence threshold in dB below peak when trim_silence=True")
    normalize_rms_db: Optional[float] = Field(None, description="Normalize clip RMS to target dBFS (e.g. -14.0 for vocals)")
    fade_ms: float = Field(6.0, ge=0.0, description="Edge fade-in/out in ms to prevent clicks")
    reverse: bool = False
    time_rewind: bool = Field(False, description="Accelerating varispeed reverse tape-rewind effect")
    rewind_speed_curve: float = Field(1.45, ge=0.5, le=4.0, description="Speed acceleration exponent when time_rewind=True")
    tempo_warp: bool = Field(False, description="Time-stretch clip to duration_beats or project BPM without pitch shift")
    source_bpm: Optional[float] = Field(None, gt=10.0, lt=400.0, description="Optional source BPM for tempo_warp")


class NoteEvent(BaseModel):
    """A single note, chord, or drum hit on a track timeline."""
    beat: float = Field(..., ge=0.0, description="Start position in beats (0-indexed)")
    duration: float = Field(0.5, gt=0.0, description="Duration in beats")
    pitch: Union[str, int, List[Union[str, int]]] = Field(
        "C4",
        description="Note ('C4'), chord ('Cmaj9'), MIDI int (60), drum name ('kick'), or list",
    )
    velocity: float = Field(0.8, ge=0.01, le=1.0)
    octave: int = 4
    strum_ms: float = Field(0.0, ge=0.0, description="Arpeggiated chord strum spread in ms")
    spread: bool = Field(False, description="Open drop-2 voicing for chords")
    inversion: int = 0
    pitch_bend_semitones: float = 0.0
    reverse: bool = Field(False, description="Reverse this note/slice (sampler engine)")
    slice_index: Optional[int] = Field(None, description="Breakbeat slice index (sampler engine)")
    stutter: int = Field(1, ge=1, le=32, description="Subdivide & retrigger this note N times across its duration")
    params: Dict[str, Any] = Field(default_factory=dict, description="Per-note override parameters")


class PatternStepSpec(BaseModel):
    """Compact drum/step-sequencer pattern (e.g. 'x...x...x...x...' or list of velocities)."""
    drum: str = Field(..., description="Drum voice name: kick, snare, clap, hihat_closed, hihat_open, tom_low, tom_mid, tom_high, rim, shaker, crash, ride, 808")
    pattern: str = Field(..., description="Step string: 'x'=0.85, 'X'=1.0, 'o'=0.5, 'g'=0.28 (ghost), '.'=rest")
    steps_per_beat: float = 4.0
    start_beat: float = 0.0
    repeat: int = 1
    pitch: Optional[Union[str, int]] = None
    variation: float = Field(0.0, ge=0.0, le=1.0, description="Organic ghost-note & accent variation across repeats (0=exact, 0.35=lively)")
    fill_every_bars: int = Field(0, ge=0, le=32, description="Auto-insert an organic rhythmic pickup fill on the last beat of every Nth bar")
    params: Dict[str, Any] = Field(default_factory=dict)


class InstrumentLayerSpec(BaseModel):
    """One sub-instrument layer inside a layered custom hybrid instrument."""
    engine: Literal["synth", "drums", "sampler", "sfx", "soundfont"] = "synth"
    preset: str = "warm_pad"
    gain_db: float = 0.0
    pan: float = Field(0.0, ge=-1.0, le=1.0)
    octave_shift: int = 0
    detune_cents: float = 0.0
    params: Dict[str, Any] = Field(default_factory=dict)
    soundfont_path: Optional[str] = None
    sample_path: Optional[str] = None
    root_note: Union[str, int] = "C4"


class InstrumentSpec(BaseModel):
    """Sound source definition for a track (single engine or custom multi-engine layers)."""
    engine: Literal["synth", "drums", "sampler", "sfx", "soundfont", "vst3"] = "synth"
    preset: str = "warm_pad"
    params: Dict[str, Any] = Field(default_factory=dict)
    layers: List[InstrumentLayerSpec] = Field(default_factory=list, description="Optional multi-engine layers blended into one custom hybrid instrument")
    sample_path: Optional[str] = None
    sample_map: Dict[str, str] = Field(default_factory=dict)
    root_note: Union[str, int] = "C4"
    soundfont_path: Optional[str] = None
    plugin_path: Optional[str] = None


class SequenceBlockSpec(BaseModel):
    """Compact string shorthand for chords, basslines, or melodies (e.g. 'Fmaj7:4 G6:4 | Em7:4 Am9:4')."""
    seq: str = Field(..., description="Whitespace-separated tokens: PITCH[:DUR][@VEL][~GLIDE_MS], rests as .:DUR")
    beat: float = Field(0.0, ge=0.0, description="Start beat")
    repeat: int = Field(1, ge=1)
    length_beats: Optional[float] = Field(None, gt=0.0, description="Step between repeats (defaults to sequence length)")
    octave: int = 4
    velocity: float = Field(0.82, ge=0.01, le=1.0)
    strum_ms: float = Field(0.0, ge=0.0)
    spread: bool = False
    gate: float = Field(1.0, gt=0.05, le=1.0)


class PhrasePlacement(BaseModel):
    """Place a reusable melodic/chord phrase from project.phrases on a track timeline."""
    phrase: str = Field(..., description="Key in project.phrases")
    beat: float = Field(0.0, ge=0.0, description="Start beat")
    repeat: int = Field(1, ge=1, description="Number of consecutive repetitions")
    length_beats: Optional[float] = Field(None, gt=0.0, description="Step between repeats (defaults to phrase length)")
    transpose: int = Field(0, description="Semitone transposition applied to phrase notes")
    velocity_scale: float = Field(1.0, gt=0.0, le=2.0)
    octave: Optional[int] = Field(None, description="Optional octave override for string phrases")
    strum_ms: Optional[float] = Field(None, ge=0.0, description="Optional strum_ms override")
    spread: Optional[bool] = Field(None, description="Optional drop-2 chord spread override")
    gate: Optional[float] = Field(None, gt=0.05, le=1.0, description="Optional note duration gate ratio")


class TrackSpec(BaseModel):
    """A single DAW track with instrument, notes/chords/melody/patterns/phrases/clips, FX rack, sends, and automation."""
    name: str
    instrument: InstrumentSpec = Field(default_factory=InstrumentSpec)
    notes: List[NoteEvent] = Field(default_factory=list)
    chords: Optional[Union[str, SequenceBlockSpec, List[SequenceBlockSpec]]] = Field(
        None,
        description="Compact chord shorthand string or SequenceBlockSpec list (defaults to octave=3, strum_ms=18, spread=True, gate=0.95)",
    )
    melody: Optional[Union[str, SequenceBlockSpec, List[SequenceBlockSpec]]] = Field(
        None,
        description="Compact melody/bass shorthand string or SequenceBlockSpec list (defaults to octave=4, velocity=0.85)",
    )
    patterns: List[PatternStepSpec] = Field(default_factory=list)
    phrase_refs: List[PhrasePlacement] = Field(default_factory=list, description="Reusable phrase placements from project.phrases")
    clips: List[AudioClipSpec] = Field(default_factory=list, description="Timeline audio clips (vocals, loops, foley)")
    volume_db: float = 0.0
    pan: float = Field(0.0, ge=-1.0, le=1.0)
    mute: bool = False
    solo: bool = False
    humanize_ms: float = Field(0.0, ge=0.0, description="Micro-timing humanization std-dev in ms")
    humanize_velocity: float = Field(0.0, ge=0.0, le=0.5)
    swing: float = Field(0.0, ge=0.0, le=1.0)
    auto_expression: bool = Field(False, description="Auto-generate natural MIDI CC11 breath swells & delayed CC1 vibrato on held notes")
    dropouts: List[List[float]] = Field(default_factory=list, description="List of [start_beat, end_beat] pocket-silence windows (e.g. [[30, 32]])")
    fx: List[FxUnitSpec] = Field(default_factory=list)
    sends: Dict[str, float] = Field(default_factory=dict, description="Bus name -> send level in dB")
    sidechain: Optional[SidechainSpec] = None
    automation: List[AutomationLane] = Field(default_factory=list)


class SendBusSpec(BaseModel):
    """Shared send/return effect bus (e.g., room_reverb, hall_reverb, tape_delay)."""
    name: str
    fx: List[FxUnitSpec] = Field(default_factory=list)
    volume_db: float = 0.0


class MasterSpec(BaseModel):
    """Mastering chain configuration."""
    target_lufs: float = -14.0
    true_peak_db: float = -1.0
    glue_compression: bool = True
    warmth: float = Field(0.15, ge=0.0, le=1.0, description="Subtle analog harmonic saturation")
    stereo_width: float = Field(1.05, ge=0.0, le=2.0)
    auto_balance: bool = Field(False, description="Automatic mastering spectral balance EQ guard (prevents bass-heavy or veiled mixes)")
    diagnostic_profile: Literal["full_mix", "acoustic", "sfx"] = Field("full_mix", description="Diagnostic threshold profile for analyze")
    fx: List[FxUnitSpec] = Field(default_factory=list)


class MusicProjectSpec(BaseModel):
    """Complete agent-first multi-track DAW project specification."""
    name: str = "untitled_track"
    bpm: float = Field(120.0, gt=20.0, lt=300.0)
    tempo_map: List[AutomationPoint] = Field(default_factory=list, description="Optional BPM automation curve [{beat, value}] for ritardando/accelerando/BPM switches")
    sample_rate: int = 48000
    duration_beats: Optional[float] = None
    tail_seconds: float = 3.0
    seed: int = 42
    phrases: Dict[str, Union[List[NoteEvent], str, SequenceBlockSpec]] = Field(
        default_factory=dict,
        description="Reusable note/chord phrases (List[NoteEvent], shorthand string, or SequenceBlockSpec) referenced by tracks via phrase_refs",
    )
    tracks: List[TrackSpec] = Field(default_factory=list)
    buses: List[SendBusSpec] = Field(default_factory=list)
    master: MasterSpec = Field(default_factory=MasterSpec)


class CurvePointSpec(BaseModel):
    """Single time-value breakpoint for a shared SFX physical parameter curve."""
    t: float = Field(..., ge=0.0)
    value: float


class CurveSpec(BaseModel):
    """Shared time-varying physical parameter curve with optional mechanical jitter & smoothing."""
    points: List[CurvePointSpec] = Field(default_factory=list)
    jitter: float = Field(0.0, ge=0.0, le=0.5)
    jitter_hz: float = Field(6.0, gt=0.1)
    smooth_ms: float = Field(15.0, ge=0.0)


class CurveBindingSpec(BaseModel):
    """Maps a named shared asset curve to a target layer parameter."""
    curve: str
    scale: float = 1.0
    offset: float = 0.0
    power: float = 1.0
    min_val: Optional[float] = None
    max_val: Optional[float] = None


class SfxLayerSpec(BaseModel):
    """One sound design layer in a multi-layer SFX asset."""
    name: str = "layer"
    kind: Literal[
        "sub_drop", "noise_burst", "tonal_sweep", "metallic_ring",
        "granular_texture", "crackles", "modal_hit", "whoosh",
        "fm_zap", "sample", "drone", "pulse_train"
    ] = "noise_burst"
    offset_sec: float = Field(0.0, ge=0.0)
    duration_sec: float = Field(1.0, gt=0.01)
    gain_db: float = 0.0
    pan: float = Field(0.0, ge=-1.0, le=1.0)
    params: Dict[str, Any] = Field(default_factory=dict)
    bind: Dict[str, CurveBindingSpec] = Field(default_factory=dict)
    fx: List[FxUnitSpec] = Field(default_factory=list)


class SfxAssetSpec(BaseModel):
    """A single sound effect asset (archetype-based, custom multi-layer, or both)."""
    name: str
    archetype: Optional[str] = Field(
        None,
        description=(
            "Built-in SFX archetype: cinematic_impact, explosion, whoosh, laser, "
            "plasma_blast, ui_click, ui_confirm, ui_error, sword_clash, magic_cast, "
            "footstep_gravel, footstep_wood, thunder, rain_loop, wind_loop, fire_loop, "
            "sci_fi_door, riser, downlifter, glitch_burst, engine_hum, engine_start, bass_boom"
        ),
    )
    duration_sec: Optional[float] = None
    params: Dict[str, Any] = Field(default_factory=dict)
    curves: Dict[str, Union[List[CurvePointSpec], CurveSpec]] = Field(default_factory=dict)
    layers: List[SfxLayerSpec] = Field(default_factory=list)
    fx: List[FxUnitSpec] = Field(default_factory=list)
    target_lufs: float = -16.0
    true_peak_db: float = -1.0
    variations: int = Field(1, ge=1, le=20)
    variation_amount: float = Field(0.2, ge=0.0, le=1.0)
    seed: int = 42
    sample_rate: int = 48000


class SfxPackSpec(BaseModel):
    """Batch SFX pack specification for rendering multiple assets and variations."""
    name: str = "sfx_pack"
    sample_rate: int = 48000
    assets: List[SfxAssetSpec] = Field(default_factory=list)
