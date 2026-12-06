# Sonix — Agent-First Universal Studio Audio Engine

**Sonix** is an agent-first, zero-GUI universal studio audio engine designed to replace both a DAW (multi-track composition, sampling, mixing, mastering) and a layered SFX pipeline for AI agents—eliminating the thin, synthetic Web Audio API sound.

## One-Line Install

```bash
pip install git+https://github.com/Artbyo3/sonix.git
sonix setup-soundfont
```

`sonix setup-soundfont` downloads the native C++ **FluidSynth** engine and the **GeneralUser GS** studio SoundFont (128 real multi-sampled acoustic/orchestral instruments + 8 real drum kits) so acoustic tracks sound real—never plastic.

*(Optional: install `ffmpeg` on your PATH if you want `.mp3`/`.aac` export in addition to native 24-bit `.wav`, `.flac`, and `.ogg`.)*

### Install as an AI Agent Skill (Antigravity / Claude / Codex / Cursor)

Copy [`skill/SKILL.md`](skill/SKILL.md) into your global or workspace skills folder:

- **Antigravity (global)**: `~/.gemini/config/skills/sonix-audio-engine/SKILL.md`
- **Workspace**: `.agents/skills/sonix-audio-engine/SKILL.md`

## Quick Start

```bash
# List all 23 synth presets, 15 drum voices, 22 SFX archetypes, and 21 studio FX
sonix presets

# Render a full multi-track DAW project + stems + MIDI + JSON mix diagnostics
sonix render examples/lofi_chill_track.yaml -o out.wav --stems ./stems --midi out.mid --analyze

# Render a multi-layer SFX pack with organic variations
sonix sfx examples/sfx_pack.yaml -o ./sfx_out --analyze

# Generate quick layered SFX variations from any built-in archetype
sonix sfx cinematic_impact -o ./impacts --variations 4 --analyze

# Analyze any audio file (LUFS, True Peak, Crest Factor, 7-band spectrum, stereo correlation, mix warnings)
sonix analyze out.wav

# Import any MIDI file into an editable Sonix YAML project
sonix midi-import song.mid -o song.yaml
```

## Architecture

- **Multi-Engine Studio Synthesizer (`sonix/engines/synth.py`)**: PolyBLEP anti-aliased unison subtractive, 4-operator FM/PM, Karplus-Strong physical modeling, and additive/formant engines with 23 studio-tuned presets.
- **Drum & Percussion Synthesizer (`sonix/engines/drums.py`)**: 15 drum voices across `modern`, `808`, `909`, `lofi`, `acoustic`, and `cinematic` kits with step-sequencer patterns, swing, and micro-timing humanization.
- **Universal Audio Sampler & VST3 Host (`sonix/engines/sampler.py`)**: Load WAV/FLAC/MP3/OGG samples, pitch-shift, slice, reverse, loop, synthesize granular texture clouds, or host `.vst3` plugins via Spotify `pedalboard`.
- **Layered SFX Pipeline (`sonix/engines/sfx.py`)**: 22 built-in archetypes (`cinematic_impact`, `explosion`, `plasma_blast`, `sword_clash`, `magic_cast`, `ui_confirm`, `footstep_gravel`, `thunder`, `rain_loop`, etc.), 11 composable layer primitives, and batch organic variation generation.
- **DAW Mixer, C++ FX Rack & Mastering (`sonix/fx/`, `sonix/daw/`)**: C++ `pedalboard` FX, Mid-Side stereo width, asymmetric tape saturation, tempo-synced ping-pong delay, procedural & custom-IR convolution reverb, sidechain ducking, send/return buses, automation lanes, stem export, MIDI I/O, and ITU-R BS.1770-4 LUFS + True-Peak mastering.
- **Agent "Ears" Diagnostics (`sonix/analysis/diagnostics.py`)**: Structured JSON telemetry (LUFS, True Peak, Crest Factor, 7-band spectral balance, stereo phase correlation, and actionable mix warnings) enabling autonomous `render -> analyze -> fix -> re-render` loops.

## License

MIT
