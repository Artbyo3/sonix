---
name: sonix-audio-engine
description: >-
  Agent-first universal studio audio engine (Sonix) for composing multi-genre
  music (DAW replacement), sampling real audio, mixing/mastering with C++
  studio FX and LUFS normalization, and generating layered sound effects
  (SFX pipeline replacement). Use this skill whenever the user asks to generate,
  compose, sample, mix, master, or design music or sound effects instead of
  falling back to basic Web Audio API oscillators.
---

# Sonix — Agent-First Universal Studio Audio Engine (v0.5.0)

Never fall back to thin, synthetic Web Audio API oscillators when asked to create music, sound effects, or audio assets. Use **Sonix** (`sonix` CLI) to author declarative YAML/JSON specs and render studio-grade 48 kHz 24-bit WAV/FLAC/MP3 audio with real mixing, mastering, and diagnostic feedback loops.

## Quick Command Reference

```powershell
# One-time setup: download FluidSynth C++ binary + GeneralUser GS (add --hq for MuseScore General HQ library)
sonix setup-soundfont

# Inspect all available SoundFont instruments, synth presets, drum voices, SFX archetypes, and FX units
sonix presets

# Render a full multi-track DAW music project + diagnostics + instant HTML player (--cache for instant tweaks!)
sonix render project.yaml -o out.wav --analyze --cache --player player.html

# Render a multi-asset SFX pack or custom layered SFX spec
sonix sfx sfx_pack.yaml -o ./sfx_out --analyze

# Quick single SFX archetype with organic variations
sonix sfx cinematic_impact -o ./impacts --variations 4 --analyze

# Analyze any audio file (LUFS, True Peak, 7-band spectrum, stereo correlation, mix warnings)
sonix analyze out.wav

# Import an existing MIDI file into an editable Sonix project
sonix midi-import song.mid -o song.yaml
```

## Choosing the Right Engine (No Plastic Sound!)

- **`engine: soundfont` (DEFAULT for real acoustic/orchestral/band instruments & real drums)**: Renders in native C++ via FluidSynth using real multi-sampled recordings (`grand_piano`, `string_ensemble`, `slow_strings`, `tremolo_strings`, `french_horn`, `brass_section`, `choir_aahs`, `concert_harp`, `timpani`, `nylon_guitar`, `overdrive_guitar`, `finger_bass`, `slap_bass`, `alto_sax`, `flute`, `drum_standard`, `drum_power`, `drum_jazz`, `drum_orchestra`, etc.). Supports MIDI CC11 (`param: expression`) and CC1 (`param: modulation`) automation lanes for organic orchestral crescendos!
- **`engine: sampler` & `track.clips`**:
  - Use **`clips:`** on any track to arrange multiple audio files (vocal chops, dialogue, risers, Foley) directly on the timeline with `beat`, `gain_db`, `pan`, `trim_silence: true`, `normalize_rms_db: -14.0`, `pitch_semitones`, `reverse: true`, or `time_rewind: true` (accelerating varispeed rewind).
  - Use **`engine: sampler`** with per-note `reverse: true`, `slice_index: N`, `stutter: N`, and `params: {}` for single-track pitched Amen breakcore rolls, reverse snare suction, and granular clouds.
- **`engine: synth` / `engine: drums`**: Electronic/analog synthesis (Reese bass, Acid 303, supersaw leads, 808/909/lofi drums).
- **`engine: sfx`**: Layered risers, impacts, explosions, glitches, and Foley.

## Key Capabilities (v0.5.0)

1. **Reusable Phrases (`project.phrases` + `track.phrase_refs`)**: Define melodic/chord motifs once and place them across tracks with `repeat`, `length_beats`, `transpose`, and `velocity_scale`—cutting YAML size and authoring time in half.
2. **Tempo Automation (`project.tempo_map`)**: Smooth *ritardando*, *accelerando*, or mid-song BPM switches (`[{beat: 0, value: 96}, {beat: 60, value: 96}, {beat: 72, value: 68}]`) across synth, sampler, drums, and FluidSynth MIDI.
3. **Modern Electronic Sound Design**: Tempo-synced LFO modulation (`lfo_beats`, `lfo_cutoff_hz`, `lfo_amp`, `lfo_pitch_cents`), morphing wavetable oscillator (`wave: wavetable`, presets `neuro_wobble`, `wavetable_pad`), 3-band multiband **`ott`** compressor FX, and acoustic-backed `drums` (`preset: breakbeat` / `acoustic`).
4. **Native Audio-Clip Timeline (`track.clips`)**: Place vocal chops or loops directly in YAML with `trim_silence`, `normalize_rms_db`, `fade_ms`, `reverse`, and `time_rewind`.
5. **Per-Note `reverse`, `slice_index`, `stutter`, `params` & Beat-Synced `time_rewind`/`tape_stop` Triggers**: Full breakbeat chopping and varispeed transitions on any track, bus, or master.
6. **Orchestral CC11 Expression Swells, `--cache` Stem Caching, & One-Shot `--player out.html`**: Fast ~4–6s prompt-to-finish workflow across all genres.

## Agent Workflow (Render -> Listen -> Analyze -> Iterate)

1. **Discover capabilities**: Run `sonix presets` if you need exact preset, drum, archetype, or FX names.
2. **Author a declarative spec** (`.yaml` or `.json`) using `MusicProjectSpec` or `SfxPackSpec`.
3. **Render with `--analyze --cache`**: Inspect JSON diagnostics (`integrated_lufs`, `peak_dbfs`, `crest_factor_db`, `stereo_correlation`, `spectral_balance_pct`, `warnings`).
4. **Audition & self-correct**: Listen to the rendered WAV/MP3 via `read_file` to judge actual musical cohesion, vocal intelligibility, and transitions—not just LUFS numbers—and iterate with `--cache`.

## Production & Musical Cohesion Best Practices

- **Preserve harmonic & timbral cohesion across drops**: Never build a dark, atmospheric, emotional intro and then break it with a bright/cheesy high-register synth lead or choppy MIDI bass. Keep the same chord world and dark spectral weight, escalating through density, pitched break chops, and orchestral/choir swells.
- **Atmospheric breakcore low end**: Prefer long, sustained, gliding `reese_bass` and `sub_808_bass` slabs with pitch-bent turnarounds sidechained to `kick_sub` over choppy staccato bass riffs.
- **Vocal clarity in dense mixes**: Normalize vocal clips (`normalize_rms_db: -13` to `-15`), highpass at `95 Hz`, boost `3.2 kHz` (+2.5–3 dB), and lightly sidechain orchestra/pads from the vocal track (`depth_db: -2.0` to `-3.0`).
- **Always highpass non-bass tracks** (`highpass` at 90–200 Hz on keys/pads/leads/FX) and use shared Send/Return Reverb & Delay buses (`convolution_reverb`, `ping_pong_delay`) to glue the mix.
- **Use humanization & groove**: Add `humanize_ms: 2.5–8`, `humanize_velocity: 0.05–0.08`, `swing: 0.05–0.25`, and `strum_ms: 12–28` on chords.
