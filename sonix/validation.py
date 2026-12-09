"""Fail-fast validation for specs, clip bounds, FX parameter ranges, and source-file preflight."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import soundfile as sf

from .engines.sampler import load_audio_stereo
from .engines.sfx import SFX_ARCHETYPES
from .engines.soundfont import SOUNDFONT_INSTRUMENTS
from .engines.synth import SYNTH_PRESETS
from .presets_registry import load_user_preset
from .schema import FxUnitSpec, InstrumentSpec, MusicProjectSpec, SfxAssetSpec, SfxPackSpec

KNOWN_DRUM_KITS = ("modern", "808", "909", "lofi", "acoustic", "cinematic", "breakbeat")

KNOWN_FX_UNITS = (
    "highpass", "lowpass", "peak_eq", "low_shelf", "high_shelf",
    "compressor", "ott", "limiter", "reverb", "convolution_reverb",
    "delay", "ping_pong_delay", "chorus", "phaser",
    "saturation", "distortion", "bitcrush", "stereo_width",
    "pitch_shift", "gain", "gate", "tape_stop", "time_rewind",
    "amp_sim", "tape_wobble", "formant_filter", "shimmer_reverb", "vst3",
)

_CONV_STYLES = {"room", "hall", "plate", "cathedral"}
_AMP_CABINETS = {"twin", "marshall", "fuzz", "bass_8x10", "radio", "lo_fi"}
_VOWELS = {"a", "e", "i", "o", "u"}


def _resolve_path(raw_path: str, base_dir: Optional[Path]) -> Path:
    p = Path(raw_path)
    if p.is_absolute() or base_dir is None:
        return p
    cand = base_dir / p
    if cand.exists():
        return cand
    return p


def probe_audio_file(path: str | Path, base_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Inspect source audio metadata and stereo channel correlation/polarity."""
    resolved = _resolve_path(str(path), base_dir)
    info: Dict[str, Any] = {
        "file": str(resolved),
        "exists": resolved.exists() and resolved.is_file(),
        "sample_rate": None,
        "channels": None,
        "duration_sec": None,
        "channel_correlation": None,
        "polarity_inverted": False,
        "error": None,
    }
    if not info["exists"]:
        info["error"] = f"Audio file not found: {resolved}"
        return info

    try:
        sf_info = sf.info(str(resolved))
        sr = int(sf_info.samplerate)
        channels = int(sf_info.channels)
        dur = float(sf_info.frames) / float(max(1, sr))
    except Exception:
        try:
            audio = load_audio_stereo(resolved, 48000)
            sr = 48000
            channels = 2
            dur = float(audio.shape[1]) / float(sr)
        except Exception as exc:
            info["error"] = f"Unreadable audio file {resolved}: {exc}"
            return info

    info["sample_rate"] = sr
    info["channels"] = channels
    info["duration_sec"] = round(dur, 4)

    if dur <= 0.0:
        info["error"] = f"Audio file has zero duration: {resolved}"
        return info

    if channels >= 2:
        try:
            stereo = load_audio_stereo(resolved, sr)
            l = stereo[0].astype(np.float64)
            r = stereo[1].astype(np.float64)
            denom = float(np.sqrt(np.sum(l * l)) * np.sqrt(np.sum(r * r))) + 1e-12
            corr = round(float(np.sum(l * r) / denom), 3)
            info["channel_correlation"] = corr
            info["polarity_inverted"] = bool(corr < -0.5)
        except Exception as exc:
            info["error"] = f"Failed reading stereo channels of {resolved}: {exc}"
    else:
        info["channel_correlation"] = 1.0

    return info


def _check_num(
    errors: List[str],
    ctx: str,
    fx_type: str,
    params: Dict[str, Any],
    key: str,
    lo: Optional[float] = None,
    hi: Optional[float] = None,
    exclusive_lo: bool = False,
    exclusive_hi: bool = False,
) -> Optional[float]:
    if key not in params or params[key] is None:
        return None
    raw = params[key]
    try:
        val = float(raw)
    except (TypeError, ValueError):
        errors.append(f"{ctx} ({fx_type}): param '{key}' must be numeric, got {raw!r}.")
        return None
    if not np.isfinite(val):
        errors.append(f"{ctx} ({fx_type}): param '{key}' must be finite, got {raw!r}.")
        return None
    bad_lo = (val <= lo) if (lo is not None and exclusive_lo) else (val < lo if lo is not None else False)
    bad_hi = (val >= hi) if (hi is not None and exclusive_hi) else (val > hi if hi is not None else False)
    if bad_lo or bad_hi:
        lo_br = "(" if exclusive_lo else "["
        hi_br = ")" if exclusive_hi else "]"
        lo_s = f"{lo:g}" if lo is not None else "-inf"
        hi_s = f"{hi:g}" if hi is not None else "+inf"
        errors.append(
            f"{ctx} ({fx_type}): param '{key}'={val:g} is out of legal range {lo_br}{lo_s}, {hi_s}{hi_br}."
        )
    return val


def validate_fx_chain(
    fx_list: List[FxUnitSpec],
    sample_rate: int = 48000,
    context: str = "track",
    base_dir: Optional[Path] = None,
) -> List[str]:
    """Validate FX unit names and parameter ranges before rendering."""
    errors: List[str] = []
    nyq = float(sample_rate) * 0.5

    for idx, unit in enumerate(fx_list):
        if unit.bypass:
            continue
        t = unit.type.lower().strip()
        p = unit.params
        ctx = f"{context}.fx[{idx}]"

        if t not in KNOWN_FX_UNITS:
            errors.append(f"{ctx}: unknown FX type {unit.type!r}. Valid types: {', '.join(KNOWN_FX_UNITS)}.")
            continue

        if t in ("highpass", "lowpass"):
            _check_num(errors, ctx, t, p, "cutoff_hz", 1.0, nyq, exclusive_hi=True)
        elif t in ("peak_eq", "low_shelf", "high_shelf"):
            _check_num(errors, ctx, t, p, "freq_hz", 1.0, nyq, exclusive_hi=True)
            _check_num(errors, ctx, t, p, "gain_db", -36.0, 36.0)
            _check_num(errors, ctx, t, p, "q", 0.05, 20.0)
        elif t == "compressor":
            _check_num(errors, ctx, t, p, "threshold_db", -80.0, 0.0)
            _check_num(errors, ctx, t, p, "ratio", 1.0, 100.0)
            _check_num(errors, ctx, t, p, "attack_ms", 0.0, 2000.0, exclusive_lo=True)
            _check_num(errors, ctx, t, p, "release_ms", 0.0, 5000.0, exclusive_lo=True)
        elif t == "limiter":
            _check_num(errors, ctx, t, p, "threshold_db", -60.0, 0.0)
            _check_num(errors, ctx, t, p, "release_ms", 0.0, 5000.0, exclusive_lo=True)
        elif t == "gate":
            _check_num(errors, ctx, t, p, "threshold_db", -100.0, 0.0)
            _check_num(errors, ctx, t, p, "ratio", 1.0, 100.0)
            _check_num(errors, ctx, t, p, "attack_ms", 0.0, 2000.0, exclusive_lo=True)
            _check_num(errors, ctx, t, p, "release_ms", 0.0, 5000.0, exclusive_lo=True)
        elif t == "reverb":
            _check_num(errors, ctx, t, p, "room_size", 0.0, 1.0)
            _check_num(errors, ctx, t, p, "damping", 0.0, 1.0)
            _check_num(errors, ctx, t, p, "wet", 0.0, 1.0)
            _check_num(errors, ctx, t, p, "dry", 0.0, 1.0)
            _check_num(errors, ctx, t, p, "width", 0.0, 1.0)
        elif t == "convolution_reverb":
            style = str(p.get("style", "hall")).lower().strip()
            if style not in _CONV_STYLES:
                errors.append(f"{ctx} ({t}): param 'style'={style!r} must be one of {sorted(_CONV_STYLES)}.")
            _check_num(errors, ctx, t, p, "decay_sec", 0.05, 30.0)
            _check_num(errors, ctx, t, p, "damping", 0.0, 1.0)
            _check_num(errors, ctx, t, p, "mix", 0.0, 1.0)
            if p.get("ir_path"):
                ir = _resolve_path(str(p["ir_path"]), base_dir)
                if not ir.is_file():
                    errors.append(f"{ctx} ({t}): ir_path file not found: {ir}.")
        elif t == "shimmer_reverb":
            _check_num(errors, ctx, t, p, "decay_sec", 0.05, 30.0)
            _check_num(errors, ctx, t, p, "shimmer", 0.0, 1.0)
            _check_num(errors, ctx, t, p, "mix", 0.0, 1.0)
        elif t == "delay":
            _check_num(errors, ctx, t, p, "delay_sec", 0.0, 10.0)
            _check_num(errors, ctx, t, p, "beats", 0.0, 32.0)
            _check_num(errors, ctx, t, p, "feedback", 0.0, 1.0)
            _check_num(errors, ctx, t, p, "mix", 0.0, 1.0)
        elif t == "ping_pong_delay":
            _check_num(errors, ctx, t, p, "delay_ms", 0.0, 10000.0, exclusive_lo=True)
            _check_num(errors, ctx, t, p, "beats", 0.0, 32.0, exclusive_lo=True)
            _check_num(errors, ctx, t, p, "feedback", 0.0, 0.95)
            _check_num(errors, ctx, t, p, "mix", 0.0, 1.0)
            _check_num(errors, ctx, t, p, "damping_hz", 20.0, nyq, exclusive_hi=True)
        elif t in ("chorus", "phaser"):
            _check_num(errors, ctx, t, p, "rate_hz", 0.0, 30.0)
            _check_num(errors, ctx, t, p, "depth", 0.0, 1.0)
            _check_num(errors, ctx, t, p, "mix", 0.0, 1.0)
        elif t == "saturation":
            _check_num(errors, ctx, t, p, "drive", 0.0, 1.0)
            _check_num(errors, ctx, t, p, "mix", 0.0, 1.0)
        elif t == "distortion":
            _check_num(errors, ctx, t, p, "drive_db", -24.0, 80.0)
        elif t == "bitcrush":
            _check_num(errors, ctx, t, p, "bit_depth", 1.0, 32.0)
        elif t == "pitch_shift":
            _check_num(errors, ctx, t, p, "semitones", -24.0, 24.0)
        elif t == "stereo_width":
            _check_num(errors, ctx, t, p, "width", 0.0, 2.5)
        elif t == "gain":
            _check_num(errors, ctx, t, p, "gain_db", -96.0, 48.0)
        elif t == "ott":
            _check_num(errors, ctx, t, p, "depth", 0.0, 1.0)
            lo_hz = _check_num(errors, ctx, t, p, "low_hz", 20.0, nyq * 0.9)
            hi_hz = _check_num(errors, ctx, t, p, "high_hz", 40.0, nyq * 0.98)
            eff_lo = lo_hz if lo_hz is not None else 250.0
            eff_hi = hi_hz if hi_hz is not None else 2500.0
            if eff_lo >= eff_hi:
                errors.append(f"{ctx} ({t}): low_hz ({eff_lo:g}) must be < high_hz ({eff_hi:g}).")
            _check_num(errors, ctx, t, p, "upward_db", 0.0, 24.0)
            _check_num(errors, ctx, t, p, "out_gain_db", -24.0, 24.0)
        elif t == "amp_sim":
            _check_num(errors, ctx, t, p, "drive", 0.0, 5.0)
            cab = str(p.get("cabinet", "twin")).lower().strip()
            if cab not in _AMP_CABINETS:
                errors.append(f"{ctx} ({t}): param 'cabinet'={cab!r} must be one of {sorted(_AMP_CABINETS)}.")
            _check_num(errors, ctx, t, p, "mix", 0.0, 1.0)
        elif t == "tape_wobble":
            _check_num(errors, ctx, t, p, "wow_depth", 0.0, 1.0)
            _check_num(errors, ctx, t, p, "flutter_depth", 0.0, 1.0)
            _check_num(errors, ctx, t, p, "wow_hz", 0.0, 20.0, exclusive_lo=True)
            _check_num(errors, ctx, t, p, "flutter_hz", 0.0, 40.0, exclusive_lo=True)
            _check_num(errors, ctx, t, p, "hiss", 0.0, 0.5)
        elif t == "formant_filter":
            vowel = str(p.get("vowel", "a")).lower().strip()
            if vowel not in _VOWELS:
                errors.append(f"{ctx} ({t}): param 'vowel'={vowel!r} must be one of {sorted(_VOWELS)}.")
            _check_num(errors, ctx, t, p, "shift", 0.25, 4.0)
            _check_num(errors, ctx, t, p, "mix", 0.0, 1.0)
        elif t == "vst3":
            plugin_path = p.get("path")
            if not plugin_path:
                errors.append(f"{ctx} (vst3): requires params.path.")
            elif not _resolve_path(str(plugin_path), base_dir).exists():
                errors.append(f"{ctx} (vst3): plugin path not found: {plugin_path}.")
        elif t in ("tape_stop", "time_rewind"):
            triggers = p.get("triggers")
            if isinstance(triggers, list):
                for ti, trig in enumerate(triggers):
                    if not isinstance(trig, dict):
                        errors.append(f"{ctx} ({t}): triggers[{ti}] must be a mapping.")
                        continue
                    _check_num(errors, f"{ctx}.triggers[{ti}]", t, trig, "beat", 0.0, None)
                    _check_num(errors, f"{ctx}.triggers[{ti}]", t, trig, "duration_beats", 0.0, None, exclusive_lo=True)
                    _check_num(errors, f"{ctx}.triggers[{ti}]", t, trig, "duration_sec", 0.0, None, exclusive_lo=True)

    return errors


def _validate_instrument_ref(
    errors: List[str],
    ctx: str,
    engine: str,
    preset: str,
    soundfont_path: Optional[str],
    sample_path: Optional[str],
    sample_map: Dict[str, str],
    plugin_path: Optional[str],
    base_dir: Optional[Path],
) -> None:
    if soundfont_path:
        sf_p = _resolve_path(soundfont_path, base_dir)
        if not sf_p.is_file():
            errors.append(f"{ctx}: soundfont_path not found: {sf_p}.")
    if sample_path:
        sp = _resolve_path(sample_path, base_dir)
        if not sp.is_file():
            errors.append(f"{ctx}: sample_path not found: {sp}.")
    for k, v in (sample_map or {}).items():
        mp = _resolve_path(v, base_dir)
        if not mp.is_file():
            errors.append(f"{ctx}.sample_map[{k!r}]: file not found: {mp}.")
    if plugin_path:
        pp = _resolve_path(plugin_path, base_dir)
        if not pp.exists():
            errors.append(f"{ctx}: plugin_path not found: {pp}.")

    if engine == "synth":
        if preset not in SYNTH_PRESETS and load_user_preset(preset) is None:
            errors.append(f"{ctx}: unknown synth preset {preset!r}.")
    elif engine == "drums":
        if preset not in KNOWN_DRUM_KITS and load_user_preset(preset) is None:
            errors.append(f"{ctx}: unknown drum kit {preset!r}. Valid kits: {', '.join(KNOWN_DRUM_KITS)}.")
    elif engine == "soundfont" and not soundfont_path:
        if preset not in SOUNDFONT_INSTRUMENTS and load_user_preset(preset) is None:
            errors.append(f"{ctx}: unknown soundfont preset {preset!r}.")
    elif engine == "sfx":
        if preset not in SFX_ARCHETYPES and load_user_preset(preset) is None:
            errors.append(f"{ctx}: unknown sfx archetype {preset!r}.")


def _validate_instrument(
    errors: List[str],
    ctx: str,
    inst: InstrumentSpec,
    base_dir: Optional[Path],
) -> None:
    if inst.layers:
        for li, layer in enumerate(inst.layers):
            _validate_instrument_ref(
                errors,
                f"{ctx}.layers[{li}]",
                layer.engine,
                layer.preset,
                layer.soundfont_path or inst.soundfont_path,
                layer.sample_path or inst.sample_path,
                {},
                None,
                base_dir,
            )
    else:
        _validate_instrument_ref(
            errors,
            ctx,
            inst.engine,
            inst.preset,
            inst.soundfont_path,
            inst.sample_path,
            inst.sample_map,
            inst.plugin_path,
            base_dir,
        )


def validate_music_project(
    project: MusicProjectSpec,
    base_dir: Optional[Path] = None,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """Validate project files, clip bounds, FX parameter ranges, and references."""
    errors: List[str] = []
    source_files: List[Dict[str, Any]] = []
    seen_files: Dict[str, Dict[str, Any]] = {}

    if project.sample_rate <= 0:
        errors.append(f"sample_rate must be > 0, got {project.sample_rate}.")

    track_names = {tr.name for tr in project.tracks}
    bus_names = {b.name for b in project.buses}

    for bi, bus in enumerate(project.buses):
        errors.extend(validate_fx_chain(bus.fx, project.sample_rate, f"buses[{bi}:{bus.name}]", base_dir=base_dir))

    errors.extend(validate_fx_chain(project.master.fx, project.sample_rate, "master", base_dir=base_dir))

    def _get_probe(raw_path: str) -> Dict[str, Any]:
        resolved = str(_resolve_path(raw_path, base_dir))
        if resolved not in seen_files:
            info = probe_audio_file(raw_path, base_dir=base_dir)
            seen_files[resolved] = info
            source_files.append(info)
        return seen_files[resolved]

    for ti, tr in enumerate(project.tracks):
        tctx = f"tracks[{ti}:{tr.name}]"
        _validate_instrument(errors, f"{tctx}.instrument", tr.instrument, base_dir)
        errors.extend(validate_fx_chain(tr.fx, project.sample_rate, tctx, base_dir=base_dir))

        if tr.sidechain is not None and tr.sidechain.source_track not in track_names:
            errors.append(
                f"{tctx}.sidechain: source_track {tr.sidechain.source_track!r} does not exist in project tracks."
            )

        for bus_name in tr.sends:
            if bus_name not in bus_names:
                errors.append(f"{tctx}.sends: bus {bus_name!r} is not defined in project.buses.")

        for ri, pref in enumerate(tr.phrase_refs):
            if pref.phrase not in project.phrases:
                errors.append(f"{tctx}.phrase_refs[{ri}]: phrase {pref.phrase!r} is not defined in project.phrases.")

        if tr.instrument.sample_path:
            probe = _get_probe(tr.instrument.sample_path)
            if probe.get("error"):
                errors.append(f"{tctx}.instrument.sample_path: {probe['error']}")

        for ci, cl in enumerate(tr.clips):
            cctx = f"{tctx}.clips[{ci}]"
            probe = _get_probe(cl.path)
            if probe.get("error"):
                errors.append(f"{cctx}: {probe['error']}")
                continue
            dur = float(probe["duration_sec"] or 0.0)
            if cl.start_sec >= dur:
                errors.append(
                    f"{cctx}: start_sec={cl.start_sec:g}s exceeds file '{cl.path}' duration ({dur:.3f}s)."
                )
            elif cl.end_sec is not None:
                if cl.end_sec <= cl.start_sec:
                    errors.append(
                        f"{cctx}: end_sec={cl.end_sec:g}s must be greater than start_sec={cl.start_sec:g}s for '{cl.path}'."
                    )
                elif cl.end_sec > dur + 1e-3:
                    errors.append(
                        f"{cctx}: end_sec={cl.end_sec:g}s exceeds file '{cl.path}' duration ({dur:.3f}s)."
                    )

    return errors, source_files


def validate_sfx_spec(
    spec: SfxAssetSpec | SfxPackSpec,
    base_dir: Optional[Path] = None,
) -> List[str]:
    """Validate SfxAssetSpec or SfxPackSpec archetypes, sample layers, and FX ranges."""
    errors: List[str] = []
    assets = spec.assets if isinstance(spec, SfxPackSpec) else [spec]
    for ai, asset in enumerate(assets):
        actx = f"assets[{ai}:{asset.name}]"
        if asset.archetype and asset.archetype not in SFX_ARCHETYPES:
            errors.append(f"{actx}: unknown SFX archetype {asset.archetype!r}.")
        errors.extend(validate_fx_chain(asset.fx, asset.sample_rate, actx, base_dir=base_dir))
        for li, layer in enumerate(asset.layers):
            lctx = f"{actx}.layers[{li}:{layer.name}]"
            if layer.kind == "sample":
                sp = layer.params.get("path")
                if not sp:
                    errors.append(f"{lctx}: sample layer requires params.path.")
                elif not _resolve_path(str(sp), base_dir).is_file():
                    errors.append(f"{lctx}: sample file not found: {sp}.")
            errors.extend(validate_fx_chain(layer.fx, asset.sample_rate, lctx, base_dir=base_dir))
    return errors
