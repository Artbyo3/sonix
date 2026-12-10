# Sonix — Agent-First Universal Studio Audio Engine

**Sonix** is an agent-first, zero-GUI universal studio audio engine designed to replace both a DAW (multi-track composition, real multi-sampled instruments, audio sampling, mixing, mastering) and a layered SFX pipeline for AI agents—eliminating the thin, synthetic Web Audio API sound across **any** musical style or sound-design task.

## One-Line Install

```bash
pip install git+https://github.com/Artbyo3/sonix.git
sonix setup-soundfont
```

`sonix setup-soundfont` downloads the native C++ **FluidSynth** engine and the **MuseScore General HQ** studio SoundFont (or pass `--lite` for GeneralUser GS) so acoustic and orchestral tracks sound realistic—never plastic.

*(Optional: install `ffmpeg` on your PATH if you want `.mp3`/`.aac` export in addition to native 24-bit `.wav`, `.flac`, and `.ogg`.)*

## Listen to Demos in Browser (Zero Download / No Install)

**[▶ Open Live In-Browser Audio Player (artbyo3.github.io/sonix)](https://artbyo3.github.io/sonix/)**

Every demo below was authored declaratively by an AI agent and rendered offline at 48 kHz / 24-bit by Sonix (0% Web Audio API):

| Demo | Genre / Showcase | Stream in Browser | Spec |
| :--- | :--- | :--- | :--- |
| **Ashes of Yesterday (Time-Loop)** | Sad orchestral epic (Steinway piano, cello, violin, horns, choir, timpani + varispeed tape-stop & backward audio rewind) | [▶ Listen](https://artbyo3.github.io/sonix/#ashes) | [`ashes_of_yesterday_sad_epic.yaml`](examples/ashes_of_yesterday_sad_epic.yaml) |
| **Crown of Embers (Real Orchestra)** | Cinematic heroic trailer anthem (real multi-sampled strings, French horns, choir, taiko, timpani, harp) | [▶ Listen](https://artbyo3.github.io/sonix/#embers) | [`epic_real_orchestra.yaml`](examples/epic_real_orchestra.yaml) |
| **Shattered Halo (Breakcore v0.2)** | 178 BPM breakcore (real acoustic power/jazz kits + 32nd snare drills, piano, strings, Reese bass, chopped vocal) | [▶ Listen](https://artbyo3.github.io/sonix/#breakcore) | [`breakcore_v2_real_kit.yaml`](examples/breakcore_v2_real_kit.yaml) |
| **Midnight Velvet (Lo-Fi)** | 84 BPM Lo-Fi Neo-Soul (Rhodes EP, Moog bass, acoustic guitar, lo-fi kit, convolution hall & tape delay) | [▶ Listen](https://artbyo3.github.io/sonix/#lofi) | [`lofi_chill_track.yaml`](examples/lofi_chill_track.yaml) |
| **Cinematic Trailer Hit** | 4-layer procedural SFX (sub drop, transient crack, metallic body, rumble tail + Hall IR) | [▶ Listen](https://artbyo3.github.io/sonix/#impact) | [`sfx_pack.yaml`](examples/sfx_pack.yaml) |
| **Plasma Cannon Blast** | Multi-layer Sci-Fi SFX (FM zap + sub boom + crackle + delay) | [▶ Listen](https://artbyo3.github.io/sonix/#plasma) | [`sfx_pack.yaml`](examples/sfx_pack.yaml) |

### Install as an AI Agent Skill (Antigravity / Claude / Codex / OpenCode / Cursor)

Copy [`skill/SKILL.md`](skill/SKILL.md) into your global or workspace skills folder:

- **Antigravity (global)**: `~/.gemini/config/skills/sonix-audio-engine/SKILL.md`
- **OpenCode (global)**: `~/.config/opencode/skill/sonix/SKILL.md`
- **Workspace**: `.agents/skills/sonix-audio-engine/SKILL.md`

## Quick Start

```bash
# List all SoundFont instruments, synth presets, saved user presets, drums, SFX archetypes, and FX
sonix presets
sonix presets --synth-params

# Save a custom authored instrument to ~/.sonix/presets/<name>.yaml
sonix save-preset my_custom_guitar project.yaml --track lead

# Inspect a source WAV/MP3/FLAC before sampling (SR, polarity, onsets, phrases, BPM, key)
sonix inspect recording.wav

# Fail-fast validate (schema, clip bounds, FX parameter ranges, file probes)
sonix validate examples/lofi_chill_track.yaml

# Render a full multi-track DAW project + stems + MIDI + profile-aware diagnostics + HTML player
sonix render examples/lofi_chill_track.yaml -o out.wav --stems ./stems --midi out.mid --analyze --profile full_mix --player player.html

# Render a multi-layer SFX pack or archetype with organic variations
sonix sfx examples/sfx_pack.yaml -o ./sfx_out --analyze
sonix sfx cinematic_impact -o ./impacts --variations 4 --analyze

# Analyze any audio file (LUFS, True Peak, Crest Factor, 7-band spectrum, sections, warnings)
sonix analyze out.wav --profile full_mix

# Import any MIDI file into an editable Sonix YAML project
sonix midi-import song.mid -o song.yaml
```

## Architecture (v0.10.0)

- **Multi-Sampled SoundFont Engine (`sonix/engines/soundfont.py`)**: Native FluidSynth SF2/SF3 playback across acoustic, orchestral, rock, jazz, keyboard, and drum kits with smooth interpolated MIDI CC11 phrasing swells, delayed vibrato, and RPN pitch-bend glide.
- **Multi-Engine Studio Synthesizer (`sonix/engines/synth.py`)**: PolyBLEP unison subtractive & 3-frame bandlimited wavetable with 24 dB/oct C++ zero-delay feedback LadderFilter, 4-operator FM/PM with feedback, fractional-delay Karplus-Strong physical modeling with body resonance, modal resonators, additive/formant synthesis, portamento glide, and opt-in per-voice organic imperfection.
- **Persistent User Preset Registry (`sonix/presets_registry.py`)**: Save, list, and reuse custom layered or deeply parameterized `InstrumentSpec` presets from `~/.sonix/presets/`.
- **Drum & Percussion Engine (`sonix/engines/drums.py`)**: 15 drum voices across `modern`, `808`, `909`, `lofi`, `acoustic`, `cinematic`, and `breakbeat` kits with 4-zone multi-velocity acoustic drum sampling, bandlimited FM+PolyBLEP cymbals, step-sequencer patterns, swing, micro-timing humanization, and per-hit variation.
- **Universal Audio Sampler & VST3 Host (`sonix/engines/sampler.py`)**: Load WAV/FLAC/MP3/OGG samples, probe onsets/phrases/BPM/key/polarity, pitch-shift, tempo-warp, slice, reverse, varispeed tape-rewind, synthesize granular clouds, or host `.vst3` plugins via Spotify `pedalboard`.
- **Layered SFX Pipeline (`sonix/engines/sfx.py`)**: 23 built-in archetypes, 12 composable layer primitives (`pulse_train`, `sub_drop`, `modal_hit`, etc.), shared physical parameter curves, and batch organic variation generation.
- **Fail-Fast Validation, DAW Mixer, C++ FX Rack & Mastering (`sonix/validation.py`, `sonix/fx/`, `sonix/daw/`)**: Pre-render validation for clip bounds and FX parameter ranges, 28 C++ `pedalboard` & custom FX units (2x-oversampled `amp_sim` with speaker cabinet IRs, 3-band RT60 `convolution_reverb` IRs, duration-preserving `shimmer_reverb`, `tape_wobble`, `ott`, `tape_stop`, `time_rewind`, etc.), sidechain ducking, send/return buses, `lowpass_hz`/`highpass_hz` automation, stem export, and ITU-R BS.1770-4 LUFS + C++ lookahead True-Peak limiting.
- **Agent "Ears" Diagnostics (`sonix/analysis/diagnostics.py`)**: Profile-aware (`full_mix`, `acoustic`, `sfx`) JSON telemetry with per-track RMS/LUFS & dead-track detection, per-section energy, source-file polarity preflight, 7-band spectral balance (including `harsh_high_end` checks), stereo phase correlation, and actionable warnings.

## License

MIT
