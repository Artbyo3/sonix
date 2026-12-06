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

# Sonix — Agent-First Universal Studio Audio Engine

Never fall back to thin, synthetic Web Audio API oscillators when asked to create music, sound effects, or audio assets. Use **Sonix** (`sonix` CLI) to author declarative YAML/JSON specs and render studio-grade 48 kHz 24-bit WAV/FLAC/MP3 audio with real mixing, mastering, and diagnostic feedback loops.

## Quick Command Reference

```powershell
# One-time setup: download FluidSynth C++ binary + GeneralUser GS studio SoundFont (128 real acoustic instruments + 8 real drum kits)
sonix setup-soundfont

# Inspect all available SoundFont instruments, synth presets, drum voices, SFX archetypes, and FX units
sonix presets

# Render a full multi-track DAW music project + stems + MIDI + diagnostics
sonix render project.yaml -o out.wav --stems ./stems --midi out.mid --analyze
```

## Choosing the Right Engine (No Plastic Sound!)

- **`engine: soundfont` (DEFAULT for real acoustic/orchestral/band instruments & real drums)**: Renders in native C++ via FluidSynth using real multi-sampled recordings (`grand_piano`, `string_ensemble`, `slow_strings`, `tremolo_strings`, `french_horn`, `brass_section`, `choir_aahs`, `concert_harp`, `timpani`, `taiko_drum`, `nylon_guitar`, `overdrive_guitar`, `finger_bass`, `slap_bass`, `alto_sax`, `flute`, `drum_standard`, `drum_power`, `drum_jazz`, `drum_orchestra`, etc.). 10x faster and sounds real—never plastic.
- **`engine: sampler`**: Load real WAV/MP3/FLAC recordings (vocals, Foley, drum breaks) with pitch-shifting, beat/transient slicing (`auto_slice: true` or `slice_count: 16` + `slice_index`), reverse, looping, or `granular: true` texture clouds.
- **`engine: synth` / `engine: drums`**: Use specifically for electronic/analog synthesis (Reese bass, Acid 303, supersaw leads, 808/909 electronic drums).
- **`engine: sfx`**: Layered risers, impacts, explosions, glitches, and Foley.

# Render a multi-asset SFX pack or custom layered SFX spec
sonix sfx sfx_pack.yaml -o ./sfx_out --analyze

# Quick single SFX archetype with organic variations
sonix sfx cinematic_impact -o ./impacts --variations 4 --analyze

# Analyze any audio file (LUFS, True Peak, 7-band spectrum, stereo correlation, mix warnings)
sonix analyze out.wav

# Import an existing MIDI file into an editable Sonix project
sonix midi-import song.mid -o song.yaml
```

## Agent Workflow (Render -> Analyze -> Iterate)

1. **Discover capabilities**: Run `sonix presets` if you need exact preset, drum, archetype, or FX names.
2. **Author a declarative spec** (`.yaml` or `.json`):
   - **Music / DAW**: Use `MusicProjectSpec` with `bpm`, `tracks` (engines: `synth`, `drums`, `sampler`, `sfx`, `vst3`), chord symbols (`Cmaj9`, `F#m7b5/A`) or MIDI notes, `strum_ms`, `spread`, `humanize_ms`, `swing`, per-track `fx`, `sidechain`, `sends`, `automation`, shared `buses` (e.g. `convolution_reverb`, `ping_pong_delay`), and `master` (`target_lufs`, `true_peak_db`, `warmth`, `stereo_width`).
   - **Sampling**: Set `engine: sampler` with `sample_path` or `sample_map`, `root_note`, and optional `granular: true`, `reverse: true`, `loop: true`, `preserve_tempo: true`, or `start_sec`/`end_sec` slicing.
   - **SFX Pipeline**: Use `SfxPackSpec` or `SfxAssetSpec` combining built-in archetypes (`cinematic_impact`, `explosion`, `whoosh`, `plasma_blast`, `sword_clash`, `magic_cast`, `ui_confirm`, `footstep_gravel`, `thunder`, `rain_loop`, etc.) with custom `layers` (`sub_drop`, `noise_burst`, `tonal_sweep`, `metallic_ring`, `modal_hit`, `whoosh`, `fm_zap`, `crackles`, `granular_texture`, `drone`, `sample`) and `variations: N`.
3. **Render with `--analyze`**: Inspect the returned JSON diagnostics (`integrated_lufs`, `peak_dbfs`, `crest_factor_db`, `stereo_correlation`, `spectral_balance_pct`, `warnings`).
4. **Self-correct**: If `warnings` reports `muddy_low_mids`, `harsh_upper_mids`, `phase_cancellation_risk`, or `over_compressed`, adjust track EQs, volume balance, stereo width, or master settings and re-render until `status: "ok"`.

## Production Best Practices for Studio Quality

- **Always highpass non-bass tracks** (`highpass` at 90–150 Hz on keys/pads/leads/FX) so the kick and bass stay clean and punchy.
- **Use humanization & groove**: Add `humanize_ms: 4-10`, `humanize_velocity: 0.08`, `swing: 0.15-0.35`, and `strum_ms: 12-25` on chords so tracks feel played by real musicians.
- **Use Send/Return Reverb & Delay buses** instead of drowning every track in separate reverbs—this glues the mix into a shared acoustic space.
- **Use Sidechain ducking** (`sidechain: {source_track: drums, depth_db: -6}`) on bass and pads for tight modern clarity.
- **Layer SFX**: Combine a transient layer (`noise_burst` or `modal_hit`), body (`tonal_sweep`/`metallic_ring`), sub (`sub_drop`), and tail (`convolution_reverb`) for cinematic impact.
