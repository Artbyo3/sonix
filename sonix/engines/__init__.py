"""Sound generation engines for Sonix: Synth, Drums, Sampler, SFX."""

from .synth import render_synth_note, SYNTH_PRESETS
from .drums import render_drum_hit, DRUM_VOICES
from .sampler import render_sampler_note
from .sfx import render_sfx_asset, SFX_ARCHETYPES
from .soundfont import render_soundfont_track, SOUNDFONT_INSTRUMENTS, setup_soundfont_and_fluidsynth

__all__ = [
    "render_synth_note",
    "SYNTH_PRESETS",
    "render_drum_hit",
    "DRUM_VOICES",
    "render_sampler_note",
    "render_sfx_asset",
    "SFX_ARCHETYPES",
    "render_soundfont_track",
    "SOUNDFONT_INSTRUMENTS",
    "setup_soundfont_and_fluidsynth",
]
