---
name: sonix-audio-engine
description: >-
  General-purpose, style-agnostic studio DAW and SFX engine (Sonix) for
  creating any kind of music, sound design, foley, or audio asset via
  declarative YAML/JSON specs, 48 kHz rendering, mixing/mastering, and
  automated audio diagnostics. Use whenever the user asks to create, compose,
  sample, mix, master, or design music or sound effects instead of falling back
  to bare Web Audio API oscillators.
---

# Sonix — Universal Agent DAW & SFX Engine (v0.10.0)

Sonix (`sonix` CLI) is a style-neutral DAW and procedural SFX engine rendering 48 kHz WAV/FLAC/MP3 audio. Treat it like a blank studio DAW: **never force a house sound, genre template, synth layers, `ott`, or `shimmer_reverb` unless the user's goal calls for them.** Dry single-instrument tracks, raw live-band mixes, classical/acoustic ensembles, ambient/drone pieces, sample-driven beats, experimental noise, and procedural foley are all equally valid.

## 1. CLI & Discovery (Inspect `sonix presets` First)

```powershell
sonix --version                                    # Verify installed version
sonix setup-soundfont                              # One-time FluidSynth + HQ SoundFont (--lite for lighter SF2)
sonix presets                                      # Built-in + user presets, drums, SFX archetypes & FX
sonix presets --synth-params                       # Full key/type/range/default schema for all 5 synth modes
sonix save-preset <name> <spec.yaml> [--track t]   # Persist authored InstrumentSpec to ~/.sonix/presets/
sonix inspect <audio_file>                         # Probe SR, channels, polarity, onsets, phrases, BPM, key
sonix validate project.yaml                        # Fail-fast check: schema, clip bounds, FX ranges, files
sonix render project.yaml -o out.wav --analyze --profile full_mix|acoustic|sfx --auto-balance --cache --player player.html
sonix sfx <archetype> -o sfx.wav --param k=v --variations 4 --analyze --player sfx.html
sonix analyze out.wav --profile full_mix|acoustic|sfx
```
*Linux without root:* extract `fluidsynth` + `libfluidsynth3` `.deb`s into `~/.sonix/rootfs` and place an executable wrapper setting `LD_LIBRARY_PATH` at `~/.sonix/bin/fluidsynth/fluidsynth` (auto-discovered by `sonix`).

## 2. Engines, Sound Sources & Timbre Honesty

Run `sonix presets` to browse all available sources rather than relying on a fixed subset:
- **`soundfont`**: Multi-sampled acoustic, electric, orchestral, keyboard, and drum kits via FluidSynth (`preset` or custom `soundfont_path`). Pianos, upright/finger basses, vibes/marimba, strings, and acoustic drums carry strong real-sample detail; solo GM brass, sax, and distorted guitars sound much more convincing when paired with `auto_expression: true`, velocity phrasing, `amp_sim`/EQ sculpting, and shared room sends rather than left bone-dry.
- **`synth`**: 24 dB/oct ladder-filtered subtractive & bandlimited wavetable, 4-op FM (with self-feedback), fractional-delay Karplus-Strong physical + body resonance, modal, and additive synthesis (`preset` + optional `params`). Supports `~GLIDE_MS` portamento, `filter_slope: 12|24`, and organic `imperfection` (`0.15–0.35` recommended on expressive/organic parts to avoid static oscillator stiffness).
- **`drums`**: Drum kits (`modern|808|909|lofi|acoustic|cinematic|breakbeat`). `acoustic` and `breakbeat` use 4-zone multi-velocity FluidSynth drum samples; the other kits use synthesized one-shots with bandlimited metallic cymbals. Supports `stutter` (`1–32`), `reverse: true`, and `params.micro_variation` (`0.0–1.0`, default `0.15`).
- **`sampler`**: Real audio files via `clips` (WAV/MP3/FLAC/OGG) with `start_sec`, `end_sec`, `duration_beats`, `pitch_semitones`, `trim_silence`, `trim_db`, `normalize_rms_db`, `fade_ms`, `reverse`, `time_rewind`, `rewind_speed_curve`, `tempo_warp`, `source_bpm`; or pitched/sliced `notes` via `sample_path`/`sample_map`/`slice_index`. Always prefer real audio recordings/stems via `sampler` when photorealistic vocals, foley, or live loops are available; run `sonix inspect <file>` first.
- **`sfx`**: Built-in procedural archetypes (`pitch: <archetype>` on music tracks, or standalone `SfxAssetSpec` with custom multi-layer `layers:` + shared `curves:`/`bind:`). Check `sonix presets` archetypes + `--param` first.
- **`vst3`**: External VST3 instruments (`plugin_path`) or effects (`fx: {type: vst3, params: {path, plugin_params}}`). Prefer VST3s or SF2/sampler over naked synth presets when a track needs rich acoustic or boutique synth realism and the host has them installed.
- **User Presets & Acoustic Cohesion**: Reference saved `~/.sonix/presets/<name>.yaml` by `preset: <name>`, layer sources (`layers: [...]`) only when it genuinely improves timbre, and route live/ensemble tracks to a shared room/hall/plate `send` bus (unless an intentionally bone-dry close sound is desired) so instruments sit in one space.

## 3. Compact YAML Spec Reference

Default to compact shorthand (`phrases`, `chords`, `melody`, `patterns`) over verbose per-note dicts.
- **Note/Chord tokens:** `PITCH[:DURATION][@VELOCITY][~GLIDE_MS]` · Rest: `.:DURATION` · `|` bar dividers ignored.
- **Drum step grid (`steps_per_beat: 4.0` = 16th notes):** `X`=1.0, `x`=0.85, `o`=0.50, `g`=0.28, `.`=rest. Optional: `variation` (`0–1`), `fill_every_bars`.
- **Expressive track options:** `humanize_ms`, `humanize_velocity`, `swing`, `auto_expression` (smooth MIDI CC11 swells + vibrato on held notes), `dropouts: [[start_beat, end_beat]]`, `sends: {bus: dB}`, `automation` (`volume_db`, `pan`, `lowpass_hz`, `highpass_hz`, `expression`, `modulation`).

```yaml
name: <project_name>
bpm: <tempo_bpm>
sample_rate: 48000
duration_beats: <total_beats> # Optional; auto-inferred if omitted
tail_seconds: 3.0
seed: 42
tempo_map: [{beat: 0, value: <bpm_start>}, {beat: 32, value: <bpm_end>}] # Optional BPM curve

phrases:
  section_a: "<CHORD_OR_NOTE_1>:4 | <CHORD_OR_NOTE_2>:4"

buses:
- name: <bus_name>
  volume_db: -8.0
  fx: [{type: highpass, params: {cutoff_hz: 220}}, {type: convolution_reverb, params: {style: room, decay_sec: 1.4, mix: 1.0}}]

tracks:
- name: <rhythm_track>
  instrument: {engine: <soundfont|drums>, preset: <kit_or_preset>}
  humanize_ms: 4.0
  patterns:
  - {drum: kick, pattern: "<16_STEP_PATTERN>", steps_per_beat: 4.0, start_beat: 0.0, repeat: 4, variation: 0.2}

- name: <harmony_or_melody_track>
  instrument: {engine: <soundfont|synth>, preset: <preset>}
  auto_expression: true
  phrase_refs: [{phrase: section_a, beat: 0.0, repeat: 2, octave: 3, strum_ms: 20, spread: true, gate: 0.95}]
  melody: [{beat: 8.0, seq: "<NOTE_1>:1.5 <NOTE_2>:0.5~60 <NOTE_3>:2@0.9"}]
  sidechain: {source_track: <rhythm_track>, threshold_db: -22.0, ratio: 4.0, attack_ms: 4.0, release_ms: 110.0, depth_db: -5.0}
  sends: {<bus_name>: -10.0}

- name: <sample_track>
  instrument: {engine: sampler}
  clips: [{path: ./<audio>.wav, beat: 0.0, start_sec: 0.0, trim_silence: true, tempo_warp: false, normalize_rms_db: -15.0, fade_ms: 12.0}]

master:
  target_lufs: -12.0         # Match genre/medium (e.g. -18..-14 acoustic/classical, -12..-9 rock/electronic)
  true_peak_db: -1.0
  glue_compression: true
  warmth: 0.15
  stereo_width: 1.05
  auto_balance: true         # Optional spectral-balance EQ guard (or pass --auto-balance)
  diagnostic_profile: full_mix # full_mix | acoustic | sfx
```

### Custom Mechanical / Procedural SFX (`SfxAssetSpec`)
```yaml
name: <custom_sfx>
curves:
  rpm: {points: [{t: 0.0, value: 180}, {t: 1.2, value: 2200}], jitter: 0.05, smooth_ms: 12.0}
layers:
- name: body
  kind: pulse_train          # sub_drop|noise_burst|tonal_sweep|metallic_ring|granular_texture|crackles|modal_hit|whoosh|fm_zap|sample|drone|pulse_train
  duration_sec: 2.0
  params: {pipe_ms: 4.8, pipe_feedback: 0.50, body_hz: 84, growl_hz: 210, bark_hz: 860, pulse_ms: 14, drive: 3.2}
  bind: {rate_hz: {curve: rpm, scale: 0.0333, min_val: 4.0}, cutoff_hz: {curve: rpm, scale: 0.95, offset: 520}}
```

## 4. FX Parameter Reference

Use only FX that serve the target style (`sonix validate` verifies all types & ranges):
- **EQ/Filter:** `highpass`/`lowpass` (`cutoff_hz`), `peak_eq`/`low_shelf`/`high_shelf` (`freq_hz`, `gain_db`, `q`)
- **Dynamics:** `compressor` (`threshold_db`, `ratio`, `attack_ms`, `release_ms`), `limiter` (`threshold_db`, `release_ms`), `gate` (`threshold_db`, `ratio`, `attack_ms`, `release_ms`), `ott` (`depth`, `low_hz`, `high_hz`, `upward_db`, `out_gain_db`)
- **Space/Time:** `reverb` (`room_size`, `damping`, `wet`, `dry`, `width` in `0..1`), `convolution_reverb` (`style: room|hall|plate|cathedral`, `ir_path`, `decay_sec`, `damping`, `mix`), `shimmer_reverb` (`decay_sec`, `shimmer`, `mix`), `delay` (`beats`|`delay_sec`, `feedback`, `mix`), `ping_pong_delay` (`beats`|`delay_ms`, `feedback`, `mix`, `damping_hz`)
- **Color/Mod/FX:** `amp_sim` (`drive`, `cabinet: twin|marshall|fuzz|bass_8x10|radio|lo_fi`, `mix`), `saturation` (`drive`, `mix`), `distortion` (`drive_db`), `bitcrush` (`bit_depth`), `chorus`/`phaser` (`rate_hz`, `depth`, `mix`), `tape_wobble` (`wow_depth`, `flutter_depth`, `wow_hz`, `flutter_hz`, `hiss`), `formant_filter` (`vowel: a|e|i|o|u`, `shift`, `mix`), `pitch_shift` (`semitones`), `stereo_width` (`width`), `gain` (`gain_db`), `tape_stop` (`triggers: [{beat, duration_beats}]`), `time_rewind` (`triggers: [{beat, duration_beats, scrub_beats, max_speed, clock_ticks}]`)
- *Note:* `tape_stop` and `time_rewind` compute timing from base `bpm`; if using `tempo_map`, keep base `bpm` flat before those trigger beats.

## 5. Craft, Diagnostics & Timbre-First Audition Loop

Pick the right `--profile` (`full_mix`, `acoustic`, or `sfx`) so diagnostics match the material. Run `sonix render ... --analyze --cache` and **always audition the output WAV via `read_file`**.

Never treat `warnings: []` as proof a track sounds musical:
- **Composition & Arrangement Craft (style-agnostic):** Give the piece a real melodic/rhythmic motif that evolves, distinct energy/texture contrast between sections, harmonic motion or re-voicing across sections, and space/fills so patterns don't stall in static loops.
- **Timbre-First Listening:** While auditioning the WAV directly, ask critically: *Does any synth sound like a thin raw Web Audio oscillator? Does any SoundFont lead sound stiff or plasticky MIDI? Are hats/cymbals fizzy or stepped? Do tracks feel glued in one space or pasted together dry?* Fix timbre, voicing, dynamics, and mix balance before delivering.

| Metric (`full_mix`) | Threshold | Typical Fix |
|---|---|---|
| `bass_60_250hz` | **> 48%** (muddy) | Highpass non-bass tracks (`150–220 Hz`), trim bass/pads `-2 to -4 dB` |
| `low_mid_250_500hz` | **> 38%** (boxy) | `peak_eq` cut (`-2.5 to -4 dB` at `320–400 Hz`) on keys/guitars/pads |
| `upper_mid_2_4khz + presence_4_6khz` | **< 2.0%** (muffled) | Open lowpasses, lift lead/hats/air `+1.5 to +3 dB`, carve competing mids (use `--profile acoustic` for warm solo/acoustic pieces) |
| `brilliance_6_20khz` | **> 35%** (harsh top end) | Tame hi-hat/cymbal brightness or gently lowpass/shelf down above `6–8 kHz` |
| `crest_factor_db` | **< 4.5 dB** (squashed) | Lower `target_lufs` by `1.5–2 dB` or reduce compression/saturation |
| `stereo_correlation` | **< 0.15** (phase risk) | Narrow `stereo_width` (`< 1.4`) or chorus depth; keep sub-bass mono; check `source_files` polarity |
| `warnings` | Non-empty | Resolve dead tracks, source polarity issues, or mix warnings before delivering |
