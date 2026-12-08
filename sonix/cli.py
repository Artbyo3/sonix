"""Agent-first CLI for Sonix universal studio audio engine."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict
import yaml

from . import __version__
from .schema import MusicProjectSpec, SfxAssetSpec, SfxPackSpec
from .engines.synth import SYNTH_PRESETS
from .engines.drums import DRUM_VOICES
from .engines.sfx import SFX_ARCHETYPES, render_sfx_asset
from .engines.soundfont import SOUNDFONT_INSTRUMENTS, setup_soundfont_and_fluidsynth
from .daw.renderer import render_project, export_audio
from .daw.player import write_html_player
from .daw.midi_io import import_midi_to_spec, export_spec_to_midi
from .analysis.diagnostics import analyze_audio, analyze_file


def _load_spec_file(path: str | Path) -> Dict[str, Any]:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        return json.loads(text)
    return yaml.safe_load(text)


def cmd_render(args: argparse.Namespace) -> None:
    data = _load_spec_file(args.spec)
    project = MusicProjectSpec.model_validate(data)
    if getattr(args, "auto_balance", False):
        project.master.auto_balance = True
    cache_dir = None
    if getattr(args, "cache_dir", None):
        cache_dir = Path(args.cache_dir)
    elif getattr(args, "cache", False):
        cache_dir = Path(args.spec).resolve().parent / ".sonix_cache"
    master, stems = render_project(project, cache_dir=cache_dir)

    out_path = export_audio(master, project.sample_rate, args.output)
    result: Dict[str, Any] = {
        "ok": True,
        "project": project.name,
        "output": str(out_path.resolve()),
        "bpm": project.bpm,
        "sample_rate": project.sample_rate,
        "tracks_rendered": list(stems.keys()),
    }

    if args.stems:
        stems_dir = Path(args.stems)
        stems_dir.mkdir(parents=True, exist_ok=True)
        stem_files = {}
        for name, buf in stems.items():
            sp = export_audio(buf, project.sample_rate, stems_dir / f"{name}.wav")
            stem_files[name] = str(sp.resolve())
        result["stems"] = stem_files

    if args.midi:
        mp = export_spec_to_midi(project, args.midi)
        result["midi"] = str(mp.resolve())

    if args.analyze:
        result["analysis"] = analyze_audio(master, project.sample_rate)

    if getattr(args, "player", None):
        sub_parts = [f"{project.bpm:g} BPM", f"{len(project.tracks)} Tracks"]
        if "analysis" in result:
            sub_parts.append(f"{result['analysis']['integrated_lufs']} LUFS")
        p_html = write_html_player(
            master,
            project.sample_rate,
            args.player,
            title=project.name.replace("_", " ").title(),
            subtitle=" • ".join(sub_parts),
        )
        result["player"] = str(p_html.resolve())

    print(json.dumps(result, indent=2))


def _parse_cli_params(raw_params: list[str] | None) -> Dict[str, Any]:
    parsed: Dict[str, Any] = {}
    for item in raw_params or []:
        if "=" not in item:
            raise ValueError(f"Invalid --param {item!r}; expected KEY=VALUE")
        k, v = item.split("=", 1)
        k = k.strip()
        val_s = v.strip()
        low = val_s.lower()
        if low == "true":
            parsed[k] = True
        elif low == "false":
            parsed[k] = False
        else:
            try:
                parsed[k] = int(val_s) if val_s.lstrip("+-").isdigit() else float(val_s)
            except ValueError:
                parsed[k] = val_s
    return parsed


def cmd_sfx(args: argparse.Namespace) -> None:
    src = Path(args.source)
    outputs = []
    cli_params = _parse_cli_params(getattr(args, "param", None))

    if src.exists() and src.is_file():
        data = _load_spec_file(src)
        if "assets" in data:
            pack = SfxPackSpec.model_validate(data)
            assets = pack.assets
            default_sr = pack.sample_rate
        else:
            asset = SfxAssetSpec.model_validate(data)
            assets = [asset]
            default_sr = asset.sample_rate
    else:
        asset = SfxAssetSpec(
            name=args.source,
            archetype=args.source,
            duration_sec=args.duration,
            variations=args.variations,
            seed=args.seed,
            params=cli_params,
        )
        assets = [asset]
        default_sr = asset.sample_rate

    out_target = Path(args.output)
    multi = len(assets) > 1 or any(a.variations > 1 for a in assets) or out_target.suffix == ""
    if multi:
        out_target.mkdir(parents=True, exist_ok=True)

    last_audio = None
    last_sr = default_sr
    last_title = "Sonix SFX"

    for asset in assets:
        if cli_params and src.exists() and src.is_file():
            asset.params.update(cli_params)
        if not asset.sample_rate:
            asset.sample_rate = default_sr
        for v in range(asset.variations):
            audio = render_sfx_asset(asset, variation_index=v)
            if multi:
                fname = f"{asset.name}_v{v+1}.wav" if asset.variations > 1 else f"{asset.name}.wav"
                dest = out_target / fname
            else:
                dest = out_target
            saved = export_audio(audio, asset.sample_rate, dest)
            last_audio = audio
            last_sr = asset.sample_rate
            last_title = asset.name.replace("_", " ").title()
            entry: Dict[str, Any] = {"name": asset.name, "variation": v + 1, "file": str(saved.resolve())}
            if args.analyze:
                entry["analysis"] = analyze_audio(audio, asset.sample_rate)
            outputs.append(entry)

    payload: Dict[str, Any] = {"ok": True, "rendered": outputs}
    if getattr(args, "player", None) and last_audio is not None:
        dur_s = round(last_audio.shape[1] / float(last_sr), 2)
        p_html = write_html_player(
            last_audio,
            last_sr,
            args.player,
            title=last_title,
            subtitle=f"{dur_s}s • {last_sr // 1000} kHz SFX",
        )
        payload["player"] = str(p_html.resolve())

    print(json.dumps(payload, indent=2))


def cmd_analyze(args: argparse.Namespace) -> None:
    report = analyze_file(args.file)
    print(json.dumps(report, indent=2))


def cmd_presets(_args: argparse.Namespace) -> None:
    catalog = {
        "soundfont_instruments": sorted(SOUNDFONT_INSTRUMENTS.keys()),
        "synth_presets": sorted(SYNTH_PRESETS.keys()),
        "drum_voices": DRUM_VOICES,
        "drum_kits": ["modern", "808", "909", "lofi", "acoustic", "cinematic", "breakbeat"],
        "sfx_archetypes": SFX_ARCHETYPES,
        "sfx_archetype_params": {
            "engine_start": ["cylinders", "idle_rpm", "flare_rpm", "crank_sec", "rev_blips"],
            "engine_hum": ["base_hz"],
        },
        "sfx_layer_kinds": [
            "sub_drop", "noise_burst", "tonal_sweep", "metallic_ring",
            "granular_texture", "crackles", "modal_hit", "whoosh",
            "fm_zap", "sample", "drone", "pulse_train",
        ],
        "fx_units": [
            "highpass", "lowpass", "peak_eq", "low_shelf", "high_shelf",
            "compressor", "ott", "limiter", "reverb", "convolution_reverb",
            "delay", "ping_pong_delay", "chorus", "phaser",
            "saturation", "distortion", "bitcrush", "stereo_width",
            "pitch_shift", "gain", "gate", "tape_stop", "time_rewind",
            "amp_sim", "tape_wobble", "formant_filter", "shimmer_reverb", "vst3",
        ],
    }
    print(json.dumps(catalog, indent=2))


def cmd_setup_soundfont(args: argparse.Namespace) -> None:
    use_hq = not bool(getattr(args, "lite", False))
    info = setup_soundfont_and_fluidsynth(hq=use_hq)
    ok = bool(info.get("ok", False))
    print(json.dumps(info, indent=2))
    if not ok:
        sys.exit(1)


def cmd_midi_import(args: argparse.Namespace) -> None:
    spec = import_midi_to_spec(args.midi)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(spec.model_dump(exclude_none=True), sort_keys=False), encoding="utf-8")
    print(json.dumps({"ok": True, "output": str(out.resolve()), "tracks": len(spec.tracks), "bpm": spec.bpm}, indent=2))


def cmd_validate(args: argparse.Namespace) -> None:
    data = _load_spec_file(args.spec)
    if "tracks" in data:
        proj = MusicProjectSpec.model_validate(data)
        print(json.dumps({"ok": True, "type": "music_project", "name": proj.name, "tracks": len(proj.tracks)}, indent=2))
    elif "assets" in data:
        pack = SfxPackSpec.model_validate(data)
        print(json.dumps({"ok": True, "type": "sfx_pack", "name": pack.name, "assets": len(pack.assets)}, indent=2))
    else:
        asset = SfxAssetSpec.model_validate(data)
        print(json.dumps({"ok": True, "type": "sfx_asset", "name": asset.name}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(prog="sonix", description="Sonix: Agent-first universal studio audio engine")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ren = sub.add_parser("render", help="Render a multi-track music project YAML/JSON to audio")
    p_ren.add_argument("spec", help="Path to MusicProjectSpec YAML/JSON")
    p_ren.add_argument("-o", "--output", required=True, help="Output file (.wav, .flac, .mp3, .ogg)")
    p_ren.add_argument("--stems", help="Optional directory to export individual track & bus stems")
    p_ren.add_argument("--midi", help="Optional path to export project MIDI (.mid)")
    p_ren.add_argument("--analyze", action="store_true", help="Include JSON audio diagnostics in output")
    p_ren.add_argument("--cache", action="store_true", help="Cache per-track rendered stems in .sonix_cache for instant iterative tweaks")
    p_ren.add_argument("--cache-dir", help="Custom directory for per-track stem cache")
    p_ren.add_argument("--player", help="Optional path to generate a self-contained Blob-URL HTML audio player in one shot")
    p_ren.add_argument("--auto-balance", action="store_true", help="Enable universal mastering spectral-balance EQ guard (prevents bass-heavy or veiled mixes)")
    p_ren.set_defaults(func=cmd_render)

    p_sfx = sub.add_parser("sfx", help="Render SFX from a spec YAML/JSON or quick archetype name")
    p_sfx.add_argument("source", help="Path to SfxPackSpec/SfxAssetSpec YAML/JSON, or archetype name")
    p_sfx.add_argument("-o", "--output", required=True, help="Output .wav file or directory (for packs/variations)")
    p_sfx.add_argument("--duration", type=float, default=None, help="Optional duration override in seconds")
    p_sfx.add_argument("--variations", type=int, default=1, help="Number of organic variations to render")
    p_sfx.add_argument("--seed", type=int, default=42)
    p_sfx.add_argument("--param", action="append", default=[], help="Repeatable archetype param override KEY=VALUE (e.g. --param cylinders=8 --param rev_blips=2)")
    p_sfx.add_argument("--player", help="Optional path to generate a self-contained Blob-URL HTML audio player in one shot")
    p_sfx.add_argument("--analyze", action="store_true")
    p_sfx.set_defaults(func=cmd_sfx)

    p_ana = sub.add_parser("analyze", help="Analyze any audio file (LUFS, peak, 7-band spectrum, stereo, warnings)")
    p_ana.add_argument("file", help="Path to audio file")
    p_ana.set_defaults(func=cmd_analyze)

    p_pre = sub.add_parser("presets", help="List all available synth presets, drums, SFX archetypes, and FX")
    p_pre.set_defaults(func=cmd_presets)

    p_mid = sub.add_parser("midi-import", help="Convert a .mid file into a Sonix project YAML")
    p_mid.add_argument("midi", help="Input .mid file")
    p_mid.add_argument("-o", "--output", required=True, help="Output .yaml spec file")
    p_mid.set_defaults(func=cmd_midi_import)

    p_val = sub.add_parser("validate", help="Validate a Sonix YAML/JSON spec without rendering")
    p_val.add_argument("spec", help="Path to spec file")
    p_val.set_defaults(func=cmd_validate)

    p_sf = sub.add_parser("setup-soundfont", help="Download FluidSynth C++ binary and MuseScore General HQ SoundFont (default) or --lite GeneralUser GS")
    p_sf.add_argument("--hq", action="store_true", help="Install MuseScore_General.sf3 HQ library (default)")
    p_sf.add_argument("--lite", action="store_true", help="Install smaller GeneralUser_GS.sf2 library instead")
    p_sf.set_defaults(func=cmd_setup_soundfont)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
