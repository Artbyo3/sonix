"""Native C++ FluidSynth SoundFont (.sf2/.sf3) engine for real multi-sampled studio instruments & drums."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import mido
import numpy as np
import soundfile as sf

from ..schema import TrackSpec
from ..theory import humanize_timing_and_velocity, note_to_midi, parse_chord, parse_pitch_spec

SONIX_HOME = Path.home() / ".sonix"
DEFAULT_SOUNDFONT_URL = (
    "https://github.com/JustEnoughLinuxOS/generaluser-gs/raw/main/GeneralUser%20GS%20v1.471.sf2"
)
HQ_SOUNDFONT_URL = (
    "https://ftp.osuosl.org/pub/musescore/soundfont/MuseScore_General/MuseScore_General.sf3"
)

SOUNDFONT_INSTRUMENTS: Dict[str, Tuple[int, int, bool]] = {
    "grand_piano": (0, 0, False),
    "bright_piano": (0, 1, False),
    "electric_grand": (0, 2, False),
    "rhodes_ep": (0, 4, False),
    "dx7_ep": (0, 5, False),
    "harpsichord": (0, 6, False),
    "clavinet": (0, 7, False),
    "celesta": (0, 8, False),
    "glockenspiel": (0, 9, False),
    "vibraphone": (0, 11, False),
    "marimba": (0, 12, False),
    "tubular_bells": (0, 14, False),
    "hammond_organ": (0, 16, False),
    "rock_organ": (0, 18, False),
    "church_organ": (0, 19, False),
    "accordion": (0, 21, False),
    "nylon_guitar": (0, 24, False),
    "steel_guitar": (0, 25, False),
    "jazz_guitar": (0, 26, False),
    "clean_guitar": (0, 27, False),
    "muted_guitar": (0, 28, False),
    "overdrive_guitar": (0, 29, False),
    "distortion_guitar": (0, 30, False),
    "acoustic_bass": (0, 32, False),
    "finger_bass": (0, 33, False),
    "pick_bass": (0, 34, False),
    "fretless_bass": (0, 35, False),
    "slap_bass": (0, 36, False),
    "synth_bass": (0, 38, False),
    "violin": (0, 40, False),
    "viola": (0, 41, False),
    "cello": (0, 42, False),
    "contrabass": (0, 43, False),
    "tremolo_strings": (0, 44, False),
    "pizzicato_strings": (0, 45, False),
    "concert_harp": (0, 46, False),
    "timpani": (0, 47, False),
    "string_ensemble": (0, 48, False),
    "slow_strings": (0, 49, False),
    "synth_strings": (0, 50, False),
    "choir_aahs": (0, 52, False),
    "voice_oohs": (0, 53, False),
    "orchestra_hit": (0, 55, False),
    "trumpet": (0, 56, False),
    "trombone": (0, 57, False),
    "tuba": (0, 58, False),
    "muted_trumpet": (0, 59, False),
    "french_horn": (0, 60, False),
    "brass_section": (0, 61, False),
    "synth_brass": (0, 62, False),
    "soprano_sax": (0, 64, False),
    "alto_sax": (0, 65, False),
    "tenor_sax": (0, 66, False),
    "baritone_sax": (0, 67, False),
    "oboe": (0, 68, False),
    "bassoon": (0, 70, False),
    "clarinet": (0, 71, False),
    "piccolo": (0, 72, False),
    "flute": (0, 73, False),
    "pan_flute": (0, 75, False),
    "shakuhachi": (0, 77, False),
    "sitar": (0, 104, False),
    "banjo": (0, 105, False),
    "shamisen": (0, 106, False),
    "koto": (0, 107, False),
    "kalimba": (0, 108, False),
    "taiko_drum": (0, 116, False),
    "melodic_tom": (0, 117, False),
    "drum_standard": (128, 0, True),
    "drum_room": (128, 8, True),
    "drum_power": (128, 16, True),
    "drum_electronic": (128, 24, True),
    "drum_808": (128, 25, True),
    "drum_jazz": (128, 32, True),
    "drum_brush": (128, 40, True),
    "drum_orchestra": (128, 48, True),
}

_DRUM_NAME_TO_GM = {
    "kick": 36, "bd": 36, "808": 36,
    "rim": 37, "snare": 38, "sd": 38, "clap": 39,
    "tom_low": 41, "hihat_closed": 42, "hh": 42, "ch": 42,
    "tom_mid": 45, "hihat_open": 46, "oh": 46,
    "tom_high": 48, "crash": 49, "ride": 51,
    "shaker": 70, "tambourine": 54, "cowbell": 56,
    "timpani": 41, "taiko": 41, "cinematic_boom": 35,
}

_STEP_VEL = {"X": 1.0, "x": 0.85, "o": 0.58, "g": 0.30}


def find_fluidsynth() -> Optional[Path]:
    """Locate fluidsynth binary on PATH or inside ~/.sonix/bin/fluidsynth."""
    on_path = shutil.which("fluidsynth")
    if on_path:
        return Path(on_path)
    local_dir = SONIX_HOME / "bin" / "fluidsynth"
    if local_dir.exists():
        for name in ("fluidsynth.exe", "fluidsynth"):
            matches = list(local_dir.rglob(name))
            if matches:
                return matches[0]
    return None


def find_default_soundfont() -> Optional[Path]:
    """Locate an installed .sf2/.sf3 SoundFont in ~/.sonix/soundfonts (prefers HQ MuseScore_General if present)."""
    sf_dir = SONIX_HOME / "soundfonts"
    if not sf_dir.exists():
        return None
    hq = sf_dir / "MuseScore_General.sf3"
    if hq.exists():
        return hq
    for ext in ("*.sf2", "*.sf3"):
        found = sorted(sf_dir.glob(ext))
        if found:
            return found[0]
    return None


def _fluidsynth_install_hint() -> str:
    import sys

    if sys.platform == "darwin":
        return "brew install fluid-synth"
    if sys.platform.startswith("linux"):
        return (
            "sudo apt-get update && sudo apt-get install -y fluidsynth "
            "(or on ephemeral VMs without root persistence: extract via `apt-get download fluidsynth libfluidsynth3` "
            "+ `dpkg -x` into ~/.sonix/rootfs with a wrapper at ~/.sonix/bin/fluidsynth/fluidsynth setting LD_LIBRARY_PATH)"
        )
    return "Re-run `sonix setup-soundfont` or install FluidSynth from https://github.com/FluidSynth/fluidsynth/releases"


def _resolve_soundfont_path(sf_spec: Optional[str]) -> Optional[Path]:
    """Resolve explicit path or friendly SoundFont alias ('musescore', 'generaluser', filename in ~/.sonix/soundfonts)."""
    if not sf_spec:
        return find_default_soundfont()
    low = sf_spec.lower().strip()
    sf_dir = SONIX_HOME / "soundfonts"
    if low in ("musescore", "hq", "musescore_general"):
        cand = sf_dir / "MuseScore_General.sf3"
        return cand if cand.exists() else find_default_soundfont()
    if low in ("generaluser", "lite", "gm"):
        cand = sf_dir / "GeneralUser_GS.sf2"
        return cand if cand.exists() else find_default_soundfont()
    p = Path(sf_spec)
    if p.exists():
        return p
    cand = sf_dir / sf_spec
    if cand.exists():
        return cand
    return p


def preflight_soundfont(tracks: List[TrackSpec]) -> None:
    """Fail fast before rendering if any soundfont track (or layer) lacks FluidSynth or a SoundFont file."""
    sf_specs: List[Tuple[str, Optional[str]]] = []
    for t in tracks:
        if t.instrument.layers:
            for lyr in t.instrument.layers:
                if lyr.engine == "soundfont":
                    sf_specs.append((t.name, lyr.soundfont_path or t.instrument.soundfont_path))
        elif t.instrument.engine == "soundfont":
            sf_specs.append((t.name, t.instrument.soundfont_path))
    if not sf_specs:
        return
    if find_fluidsynth() is None:
        raise RuntimeError(
            "FluidSynth binary not found (required by soundfont tracks: "
            + ", ".join(sorted(set(n for n, _ in sf_specs)))
            + f"). Install FluidSynth first: {_fluidsynth_install_hint()}"
        )
    for t_name, sf_spec in sf_specs:
        sf_path = _resolve_soundfont_path(sf_spec)
        if sf_path is None or not sf_path.exists():
            raise RuntimeError(
                f"SoundFont file not found for track {t_name!r}. "
                "Run `sonix setup-soundfont` first."
            )


def setup_soundfont_and_fluidsynth(hq: bool = True) -> Dict[str, object]:
    """Download FluidSynth (Windows x64 if missing) and MuseScore General HQ (or --lite GeneralUser GS) SoundFont."""
    import sys

    SONIX_HOME.mkdir(parents=True, exist_ok=True)
    sf_dir = SONIX_HOME / "soundfonts"
    sf_dir.mkdir(parents=True, exist_ok=True)

    exe = find_fluidsynth()
    if exe is None and sys.platform == "win32":
        bin_dir = SONIX_HOME / "bin" / "fluidsynth"
        bin_dir.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(
            "https://api.github.com/repos/FluidSynth/fluidsynth/releases/latest",
            headers={"User-Agent": "sonix"},
        )
        rel = json.loads(urllib.request.urlopen(req).read().decode())
        asset = next(a for a in rel["assets"] if "win10-x64" in a["name"].lower() and a["name"].endswith(".zip"))
        zip_path = SONIX_HOME / asset["name"]
        urllib.request.urlretrieve(asset["browser_download_url"], zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(bin_dir)
        zip_path.unlink()
        exe = find_fluidsynth()

    if hq:
        sf_path = sf_dir / "MuseScore_General.sf3"
        if not sf_path.exists():
            urllib.request.urlretrieve(HQ_SOUNDFONT_URL, sf_path)
    else:
        sf_path = sf_dir / "GeneralUser_GS.sf2"
        if not sf_path.exists():
            urllib.request.urlretrieve(DEFAULT_SOUNDFONT_URL, sf_path)

    sf_ok = sf_path.exists()
    ok = (exe is not None) and sf_ok
    result: Dict[str, object] = {
        "ok": ok,
        "fluidsynth": str(exe) if exe else "MISSING",
        "soundfont": str(sf_path) if sf_ok else "MISSING",
    }
    if exe is None:
        result["install_hint"] = _fluidsynth_install_hint()
    return result


def render_soundfont_track(
    track: TrackSpec,
    total_samples: int,
    sr: int,
    bpm: float,
    rng: np.random.Generator,
    tempo_map: Optional[List] = None,
) -> np.ndarray:
    """Render an entire track through native C++ FluidSynth using real multi-sampled SoundFont instruments."""
    exe = find_fluidsynth()
    if exe is None:
        raise RuntimeError("FluidSynth not found. Run `sonix setup-soundfont` first.")

    inst = track.instrument
    sf_path = _resolve_soundfont_path(inst.soundfont_path)
    if sf_path is None or not sf_path.exists():
        raise RuntimeError("No SoundFont (.sf2/.sf3) found. Run `sonix setup-soundfont` first.")

    preset_name = inst.preset.lower().strip()
    if preset_name in SOUNDFONT_INSTRUMENTS:
        bank, program, is_drum = SOUNDFONT_INSTRUMENTS[preset_name]
    else:
        bank = int(inst.params.get("bank", 0))
        program = int(inst.params.get("program", 0))
        is_drum = bool(inst.params.get("is_drum", False))

    if "bank" in inst.params:
        bank = int(inst.params["bank"])
    if "program" in inst.params:
        program = int(inst.params["program"])

    channel = 9 if is_drum else 0
    tpb = 480
    sec_per_beat = 60.0 / bpm

    mid = mido.MidiFile(ticks_per_beat=tpb)
    tr = mido.MidiTrack()
    mid.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0))

    if not is_drum:
        tr.append(mido.Message("control_change", channel=channel, control=0, value=bank, time=0))
    tr.append(mido.Message("program_change", channel=channel, program=program, time=0))
    if "expression" in inst.params:
        tr.append(mido.Message("control_change", channel=channel, control=11, value=int(inst.params["expression"]), time=0))

    events: List[Tuple[int, int, mido.Message]] = []

    def _add_note(start_sec: float, dur_sec: float, midi_note: int, vel: float) -> None:
        s_tick = max(0, int(round((start_sec / sec_per_beat) * tpb)))
        e_tick = max(s_tick + 12, int(round(((start_sec + dur_sec) / sec_per_beat) * tpb)))
        v = int(max(1, min(127, round(vel * 127))))
        n_clamped = max(0, min(127, int(midi_note)))
        events.append((s_tick, 1, mido.Message("note_on", channel=channel, note=n_clamped, velocity=v, time=0)))
        events.append((e_tick, 0, mido.Message("note_off", channel=channel, note=n_clamped, velocity=0, time=0)))

    for pat in track.patterns:
        step_beats = 1.0 / max(0.25, pat.steps_per_beat)
        gm_note = _DRUM_NAME_TO_GM.get(pat.drum.lower(), 36)
        if pat.pitch is not None:
            gm_note = note_to_midi(pat.pitch)
        for rep in range(max(1, pat.repeat)):
            rep_offset = pat.start_beat + rep * len(pat.pattern) * step_beats
            for idx, ch in enumerate(pat.pattern):
                if ch not in _STEP_VEL:
                    continue
                beat_pos = rep_offset + idx * step_beats
                start_s, vel = humanize_timing_and_velocity(
                    beat_pos * sec_per_beat,
                    _STEP_VEL[ch],
                    timing_jitter_ms=track.humanize_ms,
                    velocity_jitter=track.humanize_velocity,
                    swing=track.swing,
                    beat_pos=beat_pos,
                    bpm=bpm,
                    rng=rng,
                )
                _add_note(start_s, step_beats * sec_per_beat * 0.9, gm_note, vel)

    sorted_notes = sorted(track.notes, key=lambda e: e.beat)
    has_glide = (not is_drum) and any(
        float((ev.params or {}).get("glide_ms", 0.0)) > 0.5 for ev in sorted_notes
    )
    if has_glide:
        for cc_num, cc_val in ((101, 0), (100, 0), (6, 12), (38, 0), (101, 127), (100, 127)):
            events.append((0, 0, mido.Message("control_change", channel=channel, control=cc_num, value=cc_val, time=0)))

    prev_melodic_midi: Optional[int] = None
    for ev in sorted_notes:
        start_s, vel = humanize_timing_and_velocity(
            ev.beat * sec_per_beat,
            ev.velocity,
            timing_jitter_ms=track.humanize_ms,
            velocity_jitter=track.humanize_velocity,
            swing=track.swing,
            beat_pos=ev.beat,
            bpm=bpm,
            rng=rng,
        )
        dur_s = max(0.03, ev.duration * sec_per_beat)

        if is_drum and isinstance(ev.pitch, str) and ev.pitch.lower() in _DRUM_NAME_TO_GM:
            pitches = [_DRUM_NAME_TO_GM[ev.pitch.lower()]]
        elif isinstance(ev.pitch, str) and not ev.pitch.isdigit():
            pitches = parse_chord(ev.pitch, default_octave=ev.octave, inversion=ev.inversion, spread=ev.spread)
        else:
            pitches = parse_pitch_spec(ev.pitch, default_octave=ev.octave)

        stutter_n = max(1, int(getattr(ev, "stutter", 1)))
        sub_dur = dur_s / stutter_n
        glide_ms = float((ev.params or {}).get("glide_ms", 0.0))
        if (not is_drum) and len(pitches) == 1:
            cur_midi = int(pitches[0])
            if glide_ms > 0.5 and prev_melodic_midi is not None and prev_melodic_midi != cur_midi:
                s_tick = max(0, int(round((start_s / sec_per_beat) * tpb)))
                dur_ticks = max(12, int(round((dur_s / sec_per_beat) * tpb)))
                glide_ticks = min(dur_ticks, max(12, int(round(((glide_ms / 1000.0) / sec_per_beat) * tpb))))
                semi_diff = float(np.clip(prev_melodic_midi - cur_midi, -12.0, 12.0))
                n_steps = 10
                last_pw = None
                for k in range(n_steps + 1):
                    u = k / float(n_steps)
                    semi_now = semi_diff * 0.5 * (1.0 + float(np.cos(np.pi * u)))
                    pw = int(np.clip(round((semi_now / 12.0) * 8192.0), -8192, 8191))
                    if pw != last_pw:
                        tick_k = s_tick + int(round(u * glide_ticks))
                        events.append((tick_k, 0, mido.Message("pitchwheel", channel=channel, pitch=pw, time=0)))
                        last_pw = pw
            prev_melodic_midi = cur_midi

        for st_i in range(stutter_n):
            for ni, midi_note in enumerate(pitches):
                strum_s = (ni * ev.strum_ms) / 1000.0
                _add_note(start_s + st_i * sub_dur + strum_s, sub_dur * 0.95 if stutter_n > 1 else dur_s, midi_note, vel)

    if not is_drum and track.automation:
        cc_map = {"expression": 11, "modulation": 1}
        for lane in track.automation:
            if lane.param not in cc_map or not lane.points:
                continue
            cc_num = cc_map[lane.param]
            pts = sorted(lane.points, key=lambda pt: pt.beat)
            beats_arr = np.array([pt.beat for pt in pts], dtype=np.float64)
            vals_arr = np.array([pt.value for pt in pts], dtype=np.float64)
            if float(np.max(vals_arr)) <= 1.05:
                vals_arr = vals_arr * 127.0
            start_b = float(beats_arr[0])
            end_b = float(beats_arr[-1])
            step_b = 0.25
            n_steps = max(1, int(np.ceil((end_b - start_b) / step_b)) + 1)
            last_cc = -1
            for k in range(n_steps):
                b = min(end_b, start_b + k * step_b)
                val = int(np.clip(round(float(np.interp(b, beats_arr, vals_arr))), 0, 127))
                if val != last_cc:
                    tick = max(0, int(round(b * tpb)))
                    events.append((tick, 0, mido.Message("control_change", channel=channel, control=cc_num, value=val, time=0)))
                    last_cc = val

    if not is_drum and getattr(track, "auto_expression", False):
        has_expr = any(l.param == "expression" for l in track.automation)
        has_mod = any(l.param == "modulation" for l in track.automation)
        seen_expr_ticks = set()
        seen_mod_ticks = set()
        for ev in sorted_notes:
            s_tick = max(0, int(round(ev.beat * tpb)))
            dur_ticks = max(24, int(round(ev.duration * tpb)))
            if not has_expr and ev.duration >= 0.75 and s_tick not in seen_expr_ticks:
                seen_expr_ticks.add(s_tick)
                n_expr = 14
                last_c11 = -1
                for k in range(n_expr + 1):
                    u = k / float(n_expr)
                    if u <= 0.45:
                        v11 = 80.0 + 38.0 * 0.5 * (1.0 - float(np.cos(np.pi * (u / 0.45))))
                    else:
                        v11 = 118.0 - 34.0 * 0.5 * (1.0 - float(np.cos(np.pi * ((u - 0.45) / 0.55))))
                    val = int(np.clip(round(v11), 0, 127))
                    if val != last_c11:
                        events.append((s_tick + int(round(u * dur_ticks)), 0, mido.Message("control_change", channel=channel, control=11, value=val, time=0)))
                        last_c11 = val
            if not has_mod and ev.duration >= 1.0 and s_tick not in seen_mod_ticks:
                seen_mod_ticks.add(s_tick)
                n_mod = 12
                mod_start = int(round(dur_ticks * 0.32))
                mod_len = max(12, dur_ticks - mod_start)
                last_c1 = -1
                for k in range(n_mod + 1):
                    u = k / float(n_mod)
                    v1 = 52.0 * 0.5 * (1.0 - float(np.cos(np.pi * u)))
                    val = int(np.clip(round(v1), 0, 127))
                    if val != last_c1:
                        events.append((s_tick + mod_start + int(round(u * mod_len)), 0, mido.Message("control_change", channel=channel, control=1, value=val, time=0)))
                        last_c1 = val
                events.append((s_tick + dur_ticks, 0, mido.Message("control_change", channel=channel, control=1, value=0, time=0)))

    if tempo_map:
        pts = sorted(tempo_map, key=lambda pt: pt.beat)
        xs = np.array([float(pt.beat) for pt in pts], dtype=np.float64)
        ys = np.array([max(20.0, min(300.0, float(pt.value))) for pt in pts], dtype=np.float64)
        start_b, end_b = float(xs[0]), float(xs[-1])
        step_b = 0.5
        n_steps = max(1, int(np.ceil((end_b - start_b) / step_b)) + 1)
        last_tempo = -1
        for k in range(n_steps):
            b = min(end_b, start_b + k * step_b)
            cur_bpm = float(np.interp(b, xs, ys))
            midi_tempo = mido.bpm2tempo(cur_bpm)
            if abs(midi_tempo - last_tempo) > 500:
                tick = max(0, int(round(b * tpb)))
                events.append((tick, -1, mido.MetaMessage("set_tempo", tempo=midi_tempo, time=0)))
                last_tempo = midi_tempo

    if not events:
        return np.zeros((2, total_samples), dtype=np.float32)

    events.sort(key=lambda item: (item[0], item[1]))
    last_tick = 0
    for tick, _, msg in events:
        msg.time = max(0, tick - last_tick)
        last_tick = tick
        tr.append(msg)

    with tempfile.TemporaryDirectory(prefix="sonix_sf_") as td:
        mid_path = Path(td) / "track.mid"
        wav_path = Path(td) / "track.wav"
        mid.save(str(mid_path))

        cmd = [
            str(exe),
            "-ni",
            "-g", "1.0",
            "-R", "0",
            "-C", "0",
            "-r", str(sr),
            "-F", str(wav_path),
            str(sf_path),
            str(mid_path),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        data, _ = sf.read(str(wav_path), dtype="float32", always_2d=True)
        audio = data.T

    out = np.zeros((2, total_samples), dtype=np.float32)
    n_copy = min(total_samples, audio.shape[1])
    out[:, :n_copy] = audio[:2, :n_copy]
    return out
