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

# Sonix — Universal Agent DAW & SFX Engine (v0.8.1)

Sonix (`sonix` CLI) is a style-neutral DAW and procedural SFX engine rendering 48 kHz WAV/FLAC/MP3 audio. Treat it like a blank studio DAW: **never force a house sound, genre template, synth layers, `ott`, or `shimmer_reverb` unless the user's goal calls for them.** Dry single-instrument tracks, raw live-band mixes, classical/acoustic ensembles, ambient/drone pieces, sample-driven beats, experimental noise, and procedural foley are all equally valid.

## 1. CLI & Discovery (Inspect `sonix presets` First)

```powershell
sonix --version                                    # Verify installed version
sonix setup-soundfont                              # One-time FluidSynth + HQ SoundFont (--lite for lighter SF2)
sonix presets                                      # Full catalog: soundfont, synth, drums, sfx archetypes & FX
sonix validate project.yaml                        # Schema-check spec without rendering
sonix render project.yaml -o out.wav --analyze --auto-balance --cache --player player.html
sonix sfx <archetype> -o sfx.wav --param k=v --variations 4 --analyze --player sfx.html
sonix analyze out.wav                              # LUFS, True Peak, 7-band spectrum, stereo corr, warnings
```
*Linux without root:* extract `fluidsynth` + `libfluidsynth3` `.deb`s into `~/.sonix/rootfs` and place an executable wrapper setting `LD_LIBRARY_PATH` at `~/.sonix/bin/fluidsynth/fluidsynth` (auto-discovered by `sonix`).

## 2. Engines & Sound Sources

Pick whichever engine(s) fit the requested audio — run `sonix presets` to browse all available instruments/presets rather than relying on a fixed subset:
- **`soundfont`**: Sampled acoustic, electric, orchestral, keyboard, and drum kits via FluidSynth (`preset` or custom `soundfont_path`).
- **`synth`**: Analog, FM, wavetable, physical Karplus-Strong, and modal instruments (`preset` + optional `params`).
- **`drums`**: Acoustic/electronic/breakbeat one-shot kits (`preset: modern|808|909|lofi|acoustic|cinematic|breakbeat`). Supports per-note `stutter` (`1–32`) and `reverse: true`.
- **`sampler`**: Real audio files via `clips` (WAV/MP3/FLAC/OGG) with `start_sec`, `end_sec`, `duration_beats`, `pitch_semitones`, `trim_silence`, `trim_db`, `normalize_rms_db`, `fade_ms`, `reverse`, `time_rewind`, `rewind_speed_curve`; or pitched/sliced `notes` via `sample_path`/`sample_map`/`slice_index`.
- **`sfx`**: Built-in procedural archetypes (`pitch: <archetype>` on music tracks, or standalone `SfxAssetSpec` with custom multi-layer `layers:` + shared `curves:`/`bind:`). Check `sonix presets` archetypes + `--param` before hand-authoring multi-layer SFX.
- **`vst3`**: External VST3 instruments (`plugin_path`) or effects (`fx: {type: vst3, params: {path, plugin_params}}`).
- **Optional Layering**: Any track `instrument` may define `layers: [{engine, preset, gain_db, pan, octave_shift, detune_cents, params}]` *only when* blending sources serves the intended timbre.

## 3. Compact YAML Spec Reference

Default to compact shorthand (`phrases`, `chords`, `melody`, `patterns`) over verbose per-note dicts.
- **Note/Chord tokens:** `PITCH[:DURATION][@VELOCITY][~GLIDE_MS]` · Rest: `.:DURATION` · `|` bar dividers ignored.
- **Drum step grid (`steps_per_beat: 4.0` = 16th notes):** `X`=1.0, `x`=0.85, `o`=0.50, `g`=0.28, `.`=rest. Optional: `variation` (`0–1`), `fill_every_bars`.
- **Expressive track options:** `humanize_ms`, `humanize_velocity`, `swing`, `auto_expression` (MIDI CC11 swells + vibrato on held notes), `dropouts: [[start_beat, end_beat]]`, `sends: {bus: dB}`, `automation` (`volume_db`, `pan`, `lowpass_hz`, `highpass_hz`, `expression`, `modulation`).

```yaml
name: project_name
bpm: 120.0
sample_rate: 48000
duration_beats: 64           # Optional; auto-inferred if omitted
tail_seconds: 3.0
seed: 42
tempo_map: [{beat: 0, value: 120}, {beat: 56, value: 120}, {beat: 64, value: 96}] # Optional BPM curve

phrases:
  prog_a: "Am7:4 | Fmaj7:4 | Dm7:4 | E7:4"

buses:
- name: room
  volume_db: -8.0
  fx: [{type: highpass, params: {cutoff_hz: 220}}, {type: convolution_reverb, params: {style: room, decay_sec: 1.4, mix: 1.0}}]

tracks:
- name: drums
  instrument: {engine: soundfont, preset: drum_standard}
  humanize_ms: 4.0
  patterns:
  - {drum: kick, pattern: "X.......X.......", steps_per_beat: 4.0, start_beat: 0.0, repeat: 8, variation: 0.2}
  - {drum: snare, pattern: "....X.......X...", steps_per_beat: 4.0, start_beat: 0.0, repeat: 8, fill_every_bars: 4}

- name: harmony
  instrument: {engine: soundfont, preset: grand_piano}
  phrase_refs: [{phrase: prog_a, beat: 0.0, repeat: 2, octave: 3, strum_ms: 20, spread: true, gate: 0.95}]
  sends: {room: -10.0}

- name: lead
  instrument: {engine: soundfont, preset: violin}
  auto_expression: true
  melody: [{beat: 16.0, seq: "A4:1.5 C5:0.5 E5:2@0.92 | D5:1 C5:1 B4:2"}]
  sidechain: {source_track: drums, threshold_db: -22.0, ratio: 4.0, attack_ms: 4.0, release_ms: 110.0, depth_db: -5.0}

- name: audio_clips
  instrument: {engine: sampler}
  clips: [{path: ./sample.wav, beat: 0.0, trim_silence: true, normalize_rms_db: -15.0, fade_ms: 12.0}]

master:
  target_lufs: -12.0         # Match genre (e.g. -16 to -14 acoustic/classical, -12 to -9 rock/electronic)
  true_peak_db: -1.0
  glue_compression: true
  warmth: 0.15
  stereo_width: 1.05
  auto_balance: true         # Optional spectral-balance EQ guard (or pass --auto-balance)
```

### Custom Mechanical / Procedural SFX (`SfxAssetSpec`)
```yaml
name: custom_sfx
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

Use only the FX that serve the target style (all `params` optional with sensible defaults):
- **EQ/Filter:** `highpass`/`lowpass` (`cutoff_hz`), `peak_eq`/`low_shelf`/`high_shelf` (`freq_hz`, `gain_db`, `q`)
- **Dynamics:** `compressor` (`threshold_db`, `ratio`, `attack_ms`, `release_ms`), `limiter` (`threshold_db`, `release_ms`), `gate` (`threshold_db`, `ratio`, `attack_ms`, `release_ms`), `ott` (`depth`, `low_hz`, `high_hz`, `upward_db`, `out_gain_db`)
- **Space/Time:** `reverb` (`room_size`, `damping`, `wet`, `dry`, `width`), `convolution_reverb` (`style: room|hall|plate|cathedral`, `ir_path`, `decay_sec`, `damping`, `mix`), `shimmer_reverb` (`decay_sec`, `shimmer`, `mix`), `delay` (`beats`|`delay_sec`, `feedback`, `mix`), `ping_pong_delay` (`beats`|`delay_ms`, `feedback`, `mix`, `damping_hz`)
- **Color/Mod/FX:** `amp_sim` (`drive`, `cabinet: twin|marshall|fuzz|bass_8x10|radio|lo_fi`, `mix`), `saturation` (`drive`, `mix`), `distortion` (`drive_db`), `bitcrush` (`bit_depth`), `chorus`/`phaser` (`rate_hz`, `depth`, `mix`), `tape_wobble` (`wow_depth`, `flutter_depth`, `wow_hz`, `flutter_hz`, `hiss`), `formant_filter` (`vowel: a|e|i|o|u`, `shift`, `mix`), `pitch_shift` (`semitones`), `stereo_width` (`width`), `gain` (`gain_db`), `tape_stop` (`triggers: [{beat, duration_beats}]`), `time_rewind` (`triggers: [{beat, duration_beats, scrub_beats, max_speed, clock_ticks}]`)
- *Note:* `tape_stop` and `time_rewind` compute timing from base `bpm`; if using `tempo_map`, keep base `bpm` flat before those trigger beats.

## 5. Craft, Diagnostics & Mandatory Audition Loop

Before rendering, confirm the arrangement fits the user's intent (authentic timbres for the genre, purposeful phrasing/variation rather than accidental stagnant loops, natural clip spacing when using vocals/samples, and dynamics suited to the piece).

After `sonix render ... --analyze --cache`, **always audition the output WAV via `read_file`** and inspect `--analyze` metrics. Fix and re-render if audio listening or diagnostics reveal problems (unless an intentionally extreme aesthetic like harsh noise/lo-fi explicitly wants it):

| Metric | Warning Threshold | Typical Fix |
|---|---|---|
| `bass_60_250hz` | **> 48%** (muddy) | Highpass non-bass tracks (`150–220 Hz`), trim bass/pads `-2 to -4 dB` |
| `low_mid_250_500hz` | **> 38%** (boxy) | `peak_eq` cut (`-2.5 to -4 dB` at `320–400 Hz`) on keys/guitars/pads |
| `upper_mid_2_4khz + presence_4_6khz` | **< 2.0%** (muffled) | Open lowpasses, lift lead/hats/air `+1.5 to +3 dB`, carve competing mids |
| `crest_factor_db` | **< 4.5 dB** (squashed) | Lower `target_lufs` by `1.5–2 dB` or reduce compression/saturation |
| `stereo_correlation` | **< 0.15** (phase risk) | Narrow `stereo_width` (`< 1.4`) or chorus depth; keep sub-bass mono |
| `warnings` | Non-empty | Resolve each warning before delivering |
