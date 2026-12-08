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

# Sonix — Agent-First Universal Studio Audio Engine (v0.8.1)

Never fall back to thin Web Audio API oscillators when asked to create music, sound effects, or audio assets. Use **Sonix** (`sonix` CLI) to author declarative YAML/JSON specs and render studio-grade 48 kHz 24-bit WAV/FLAC/MP3 audio with real mixing, mastering, and diagnostic feedback loops.

## 1. Quick Command Reference & Setup

```powershell
# Always verify installed version at the start of a session
sonix --version

# One-time setup: FluidSynth + MuseScore General HQ SoundFont (default; add --lite for GeneralUser GS)
# Exits non-zero with OS install hints if FluidSynth binary is missing.
sonix setup-soundfont

# Inspect all available SoundFont instruments, synth presets, drum voices, SFX archetypes, and FX
sonix presets

# Validate a YAML/JSON spec without rendering
sonix validate project.yaml

# Fast 1-pass render: compact YAML + auto-balance + diagnostics + instant HTML player!
sonix render project.yaml -o out.wav --analyze --auto-balance --cache --player player.html

# Render SFX from a spec YAML or quick 1-shot archetype (+ --param overrides & --player)
sonix sfx engine_start -o car.wav --param cylinders=8 --param rev_blips=2 --analyze --player car.html
sonix sfx cinematic_impact -o ./impacts --variations 4 --analyze

# Analyze any audio file (LUFS, True Peak, 7-band spectrum, stereo correlation, mix warnings)
sonix analyze out.wav
```

### Linux / Ephemeral VM FluidSynth Fallback (persists in `$HOME`)
If `apt install` does not survive VM restarts or you lack root, extract FluidSynth into `~/.sonix/rootfs` with a wrapper at `~/.sonix/bin/fluidsynth/fluidsynth` (which `sonix` auto-discovers):
```bash
mkdir -p ~/.sonix/rootfs ~/.sonix/bin/fluidsynth && cd /tmp
apt-get download fluidsynth libfluidsynth3 && for f in *.deb; do dpkg -x "$f" ~/.sonix/rootfs; done
cat << 'EOF' > ~/.sonix/bin/fluidsynth/fluidsynth
#!/bin/sh
export LD_LIBRARY_PATH="$HOME/.sonix/rootfs/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH"
exec "$HOME/.sonix/rootfs/usr/bin/fluidsynth" "$@"
EOF
chmod +x ~/.sonix/bin/fluidsynth/fluidsynth
```

## 2. Infinite Custom Sound Design (NEVER Sound Like the Same Stock GM Keyboard!)

**STOP using the same naked GM presets on every track.** Sonix `v0.7.0` replaces external VSTs natively in its core:
- **Multi-Engine Instrument Layering (`instrument.layers: [...]`)**: Stack any combination of `soundfont`, `synth` (wavetable, FM, physical Karplus-Strong, modal resonators), and `sampler` into brand-new custom instruments with per-layer `gain_db`, `pan`, `octave_shift`, and `detune_cents`!
- **Physical & Modal Synthesis** (100% organic, zero GM fingerprint): `handpan`, `crystal_bowl`, `kalimba_modal`, `koto_plucked`, `electric_plucked`, `plucked_upright`, `acoustic_guitar`, `harp`, `glass_lead`, `cyber_brass`, `neuro_wobble`, `wavetable_pad`.
- **Character & Tone-Sculpting FX**: Transform any source completely with:
  - **`amp_sim`**: Tube overdrive + cabinet (`twin`, `marshall`, `fuzz`, `bass_8x10`, `radio`, `lo_fi`)
  - **`tape_wobble`**: Analog cassette wow & flutter pitch drift + warm hiss
  - **`formant_filter`**: Vocal-tract vowel resonator (`a`, `e`, `i`, `o`, `u`)
  - **`shimmer_reverb`**: Ethereal octave-up (+12st) ambient/shoegaze reverb tail
- **Shared Physical SFX Curves (`curves:` + `pulse_train` + `engine_start`)**: Always check `sonix presets` archetypes + `--param` FIRST before hand-writing multi-layer SFX YAML! On custom `SfxAssetSpec`, define `curves:` (`rpm`, `throttle`, `spool`) and bind `pulse_train` (`pipe_ms`), `tonal_sweep`, or `noise_burst` layers (`rate_hz`, `freq_hz`, `cutoff_hz`, `amp`) to move as one physical machine. Quick 1-shot: `sonix sfx engine_start -o car.wav --param cylinders=8 --param rev_blips=2 --player car.html`.
- **Anti-Repetition & Expressive Performance**:
  - Set **`variation: 0.35`** and **`fill_every_bars: 4`** on drum patterns so grooves evolve organically instead of looping identically.
  - Set **`dropouts: [[30, 32], [62, 64]]`** on tracks for instant 2-beat pocket silence before drops.
  - Set **`auto_expression: true`** on solo/melodic `soundfont` tracks for automatic MIDI CC11 phrasing swells + delayed vibrato on held notes!

### Quick Sound → Engine/Preset Starting Points (Always Layer & Sculpt!)

| Sound You Want | Engine | Preset | Notes / Tip |
|---|---|---|---|
| **808 Drift Phonk Cowbell** | `synth` | `808_cowbell` | Exact TR-808 `540/800 Hz` ratio; add `distortion` + `ott` |
| **808 Sub-Bass / Glide** | `synth` | `sub_808_bass` | Add `glide_ms: 45–60` on slide notes + `saturation` + sidechain to kick |
| **Dark Reese / DnB Bass** | `synth` | `reese_bass` | Sustain long slabs; sidechain to kick |
| **Modern Neuro / Dubstep Wobble** | `synth` | `neuro_wobble` | Tempo-synced wavetable LFO; pair with `ott` |
| **Amen / Breakcore Kit** | `soundfont` or `drums` | `drum_power` / `breakbeat` | `soundfont` `drum_power` or `drums` `breakbeat` (real acoustic one-shots) |
| **808 Trap / Phonk Kit** | `soundfont` + `drums` | `drum_808` + `808` | Layer `drums` `808` kick (sidechain source) + `soundfont` `drum_808` snare/clap/hats |
| **Neo-Soul / Jazz / Lo-Fi Kit** | `soundfont` | `drum_jazz` or `drum_brush` | Set `swing: 0.25–0.35`, `humanize_ms: 7–9` |
| **Grand Piano / Rhodes / Organ** | `soundfont` | `grand_piano`, `rhodes_ep`, `church_organ` | Use `strum_ms: 20–35`, `spread: true`, `highpass: 150–200 Hz` |
| **Strings / Brass / Choir** | `soundfont` | `string_ensemble`, `slow_strings`, `french_horn`, `choir_aahs` | Automate `param: expression` (MIDI CC11) for real swells |
| **Lead Horn / Sax / Flute / Violin** | `soundfont` | `alto_sax`, `violin`, `cello`, `trumpet`, `flute` | Add `humanize_ms: 6–9` + CC11 `expression` dynamics |
| **Electric / Acoustic Bass** | `soundfont` | `finger_bass`, `slap_bass`, `acoustic_bass` | `lowpass: 1600 Hz`, `saturation`, `compressor` |
| **Vocal Chops / Spoken Audio** | `sampler` | *(use `clips:`)* | Use `trim_silence`, `normalize_rms_db`, `fade_ms`, `time_rewind` |
| **Sub Drop / Impact / Riser** | `sfx` | `bass_boom`, `cinematic_impact`, `riser` | On `sfx` tracks, `note.pitch` is the archetype name (`pitch: bass_boom`) |

## 3. Fast Compact YAML Shorthand (v0.6.0 — 75% Smaller Files, 2–3 Turn Workflow!)

**DEFAULT TO COMPACT SHORTHAND** instead of writing 200+ lines of raw `{beat, duration, pitch}` note dicts! A full 6-track song takes only **~50–70 lines** and renders cleanly on render #1 with `--auto-balance`:

Token syntax: `PITCH[:DURATION][@VELOCITY][~GLIDE_MS]` · Rest: `.:DURATION` · Optional `|` bar dividers ignored.

```yaml
# 1-line reusable phrases (supports strings, SequenceBlockSpec, or NoteEvent lists)
phrases:
  keys_a: "Fmaj7:4 | G6:4 | Em7:4 | Am9:4"
  bass_a: "F2:1 F3:0.5 F2:0.5 C3:1 F3:1 | G2:1 G3:0.5 G2:0.5 D3:1 G3:1"
  sub_808: "F#1:1.5 F#1:1.25 F#2:1~55 F#1:0.25 | D1:1.5 D1:1 C#1:1.5"

# Smooth tempo automation (ritardando / accelerando / BPM changes)
tempo_map:
- {beat: 0, value: 94}
- {beat: 58, value: 94}
- {beat: 64, value: 76}

tracks:
- name: keys
  instrument: {engine: soundfont, preset: dx7_ep}
  # Place string phrases with octave / strum_ms / spread / gate overrides
  phrase_refs:
  - {phrase: keys_a, beat: 0.0, repeat: 2, octave: 3, strum_ms: 18, spread: true, gate: 0.95}

- name: lead
  instrument: {engine: soundfont, preset: alto_sax}
  # Direct compact melody: or chords: string (or list of {beat, seq, repeat, octave, strum_ms, spread})
  melody:
  - {beat: 16.0, seq: ".:0.5 A4:0.75 C5:0.75 E5:1.5@0.95 D5:0.75 B4:1.25 G4:1.25"}
  sidechain: {source_track: kick, amount: 0.75, attack_ms: 3.0, release_ms: 110.0}
  automation:
  - param: expression   # valid: volume_db, pan, lowpass_hz, highpass_hz, expression, modulation
    points: [{beat: 16, value: 0.65}, {beat: 32, value: 0.95}]
  fx:
  - {type: ott, params: {depth: 0.4, upward_db: 5.0}}

- name: vocals
  instrument: {engine: sampler}
  clips:
  - {path: ./vocals/line_01.wav, beat: 0.5, trim_silence: true, normalize_rms_db: -15.5, fade_ms: 15.0}
  - {path: ./vocals/line_01.wav, beat: 15.0, duration_sec: 0.5, time_rewind: true, fade_ms: 10.0}

master:
  target_lufs: -11.0
  true_peak_db: -0.9
  glue_compression: true
  auto_balance: true    # automatic spectral-balance EQ guard (or pass --auto-balance)
  fx:
  - {type: tape_stop, params: {triggers: [{beat: 15.0, duration_beats: 1.0}, {beat: 93.0, duration_beats: 2.5}]}}
```

### SFX Quick-Start & Custom `curves:` / `pulse_train` Block
Check built-in archetypes + `--param` **first** (`engine_start`, `engine_hum`, `cinematic_impact`, `sci_fi_door`, etc.) — saves 90% tokens and avoids sci-fi/synth sounds. For custom mechanical SFX:
```yaml
name: custom_engine
curves:
  rpm: {points: [{t: 0.0, value: 180}, {t: 1.2, value: 2200}, {t: 2.5, value: 800}], jitter: 0.05, smooth_ms: 12.0}
  gate: {points: [{t: 0.0, value: 0.0}, {t: 0.1, value: 1.0}, {t: 2.3, value: 1.0}, {t: 2.5, value: 0.0}], smooth_ms: 8.0}
layers:
- name: exhaust
  kind: pulse_train
  duration_sec: 2.5
  params: {pipe_ms: 4.8, pipe_feedback: 0.50, body_hz: 84, growl_hz: 210, bark_hz: 860, pulse_ms: 14, drive: 3.2}
  bind:
    rate_hz: {curve: rpm, scale: 0.0333, min_val: 4.0}
    cutoff_hz: {curve: rpm, scale: 0.95, offset: 520, min_val: 700, max_val: 3600}
    amp: {curve: gate}
```

## 4. Drum Pattern Notation & Canonical Patterns

Step characters (`steps_per_beat: 4.0` = 16th-note grid, 16 chars = 1 bar):
`X` = accent (`1.0`) · `x` = normal (`0.85`) · `o` = medium/open (`0.58`) · `g` = ghost (`0.30`) · `.` = rest.

- **Drift Phonk / Trap (130–145 BPM, half-time snare on beat 3):**
  - `kick`: `"X.....X...X....."` · `snare`/`clap`: `"........X......."` · `hihat_closed`: `"x.xxx.x.x.xxx.xx"`
- **Amen Break / Breakcore (165–180 BPM):**
  - `kick`: `"X.X.......XX...."` · `snare`: `"....X..g.g..X..g"` · `hihat_closed`: `"x.x.x.x.x.x.x.x."` (vary every 2–4 bars with fills/stutters!)
- **Neo-Soul / Dilla Pocket (84–98 BPM, `swing: 0.30–0.36`):**
  - `kick`: `"X......o..X...g."` · `snare`: `"....X..g....X..g"` · `hihat_closed`: `"x.g.x.g.x.g.x.o."`
- **Four-on-the-Floor House / Techno (122–132 BPM):**
  - `kick`: `"X...X...X...X..."` · `clap`: `"....X.......X..."` · `hihat_open`: `"..o...o...o...o."`

## 5. Genre Recipes & Shipped Reference Examples

- **Drift / Memphis Phonk** (`examples/midnight_touge.yaml`): `130–142 BPM`, F♯/D minor or Phrygian. Core: `808_cowbell` hook + distorted gliding `sub_808_bass` + `drum_808` rolls + lo-fi `grand_piano`/`choir_aahs` + `tape_stop` drops. Structure: 4-bar eerie intro → 8-bar Drop 1 → 4-bar breakdown + snare roll → 8-bar hyper Drop 2.
- **Neo-Soul / Jazz-Funk / Lo-Fi** (`examples/velvet_subway.yaml`): `84–98 BPM`, extended 9th/13th chords (`Gm9`, `C13`, `D7#9`). Core: swung `drum_jazz` + `finger_bass` + `rhodes_ep` + `nylon_guitar`/`vibraphone` + expressive CC11 `alto_sax` melody + `tempo_map` ritardando ending.
- **Breakcore / Atmospheric DnB**: `168–180 BPM`, minor/Phrygian. Core: `drum_power` or `breakbeat` kit (constantly varied fills, never a static 64-beat loop) + long gliding `reese_bass`/`sub_808_bass` + real `string_ensemble`/`grand_piano`/`choir_aahs` melody + `time_rewind` transitions.
- **Cinematic / Orchestral**: `70–110 BPM`. Core: `church_organ` or `grand_piano` motif + `string_ensemble`/`cello` counter-melody + `french_horn`/`brass_section` with CC11 `expression` swells + `timpani`/`taiko_drum` + `tempo_map` rubato.
- **Vocal Chop / Spoken-Word Arrangement** (`examples/vocal_chop_template.yaml`): Place `track.clips` by measured clip duration (`sec * bpm / 60` + breath gap), carve `3.2 kHz` (`-3 dB`) on pads, boost `3.2 kHz` (`+2.5 dB`) on vocals.

## 6. Pre-Render Musical Checklist (MANDATORY)

A technically clean `-12 LUFS` render with zero warnings can still be bad music. Before rendering, verify ALL 5:
1. **Real melody / hook**: The track has an actual lead melody or counter-line that develops across sections — never just chord slabs + mechanical arps.
2. **No stale loops**: No drum or lead pattern repeats unchanged for more than `16 beats` (add fills, ghost notes, octave jumps, drop-outs, or secondary percussion).
3. **Harmonic movement**: Progressions move or re-voice between sections (A-section vs B-section/Bridge), not one identical loop from start to finish.
4. **Section density contrast**: Clearly distinct energy tiers (intro → build → drop → breakdown → final climax).
5. **Natural vocal timing**: Spoken/vocal `clips` are spaced by their real measured duration + breath room, NEVER blindly stamped on a fixed 8-beat grid.

## 7. Analyze Thresholds & Mandatory Fix Loop

Run `sonix render ... --analyze --cache` and **audition the audio via `read_file`**. If ANY threshold below is tripped, **fix the YAML and re-render — never ship the first pass**:

| Diagnostic Metric | Threshold | Fix |
|---|---|---|
| `bass_60_250hz` | **> 48%** (muddy / bass-swamped) | Highpass all non-bass tracks (`150–220 Hz`), lower bass/pads `-2 to -4 dB` |
| `low_mid_250_500hz` | **> 38%** (boxy) | Add `peak_eq` cut (`-2.5 to -4 dB` at `320–400 Hz`) on keys/pads/guitars |
| `upper_mid_2_4khz + presence_4_6khz` | **< 2.0%** (dark / muffled, or < 3% with vocals) | Open lowpass filters, lift hats/lead `+1.5 to +3 dB`, boost `3.2 kHz` on vocals/lead, duck pads |
| `crest_factor_db` | **< 4.5 dB** (squashed) | Lower `target_lufs` by `1.5–2 dB` or reduce `ott` depth / saturation |
| `stereo_correlation` | **< 0.15** (phase risk) | Reduce `stereo_width` (< `1.4`) or chorus depth; keep sub-bass mono |
| `warnings` | Non-empty (`status: needs_attention`) | Address every warning before presenting the track to the user |
