"""Universal self-contained Blob-URL HTML audio player generator for Sonix."""

from __future__ import annotations

import base64
import html as html_mod
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Optional
import numpy as np
import soundfile as sf


_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>__TITLE__</title>
<style>
  :root { --bg:#0b0b10; --border:rgba(255,255,255,.09); --accent:#6366f1; --accent2:#22d3ee; --text:#f3f4f6; --muted:#9ca3af; }
  * { box-sizing:border-box; margin:0; padding:0; }
  body { background:var(--bg); color:var(--text); font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; padding:12px; }
  .card { background:linear-gradient(145deg,#161624,#0e0e16); border:1px solid var(--border); border-radius:14px; padding:16px 18px; max-width:680px; margin:0 auto; box-shadow:0 10px 28px rgba(0,0,0,.45); }
  .top { display:flex; justify-content:space-between; align-items:center; gap:10px; margin-bottom:12px; }
  .title { font-size:16px; font-weight:700; letter-spacing:.3px; }
  .sub { font-size:12px; color:var(--muted); margin-top:2px; }
  .badge { font-size:11px; font-weight:700; color:var(--accent2); background:rgba(34,211,238,.12); border:1px solid rgba(34,211,238,.32); padding:3px 9px; border-radius:999px; white-space:nowrap; }
  .row { display:flex; align-items:center; gap:14px; }
  .btn { width:44px; height:44px; border-radius:50%; border:none; background:linear-gradient(135deg,var(--accent),#ec4899); color:#fff; cursor:pointer; display:flex; align-items:center; justify-content:center; flex-shrink:0; box-shadow:0 4px 16px rgba(99,102,241,.4); }
  .btn:hover { transform:scale(1.05); }
  .wave { flex:1; cursor:pointer; user-select:none; }
  canvas { width:100%; height:52px; display:block; }
  .meta { display:flex; justify-content:space-between; margin-top:6px; font-size:11px; color:var(--muted); font-variant-numeric:tabular-nums; }
</style>
</head>
<body>
<div class="card">
  <div class="top">
    <div><div class="title">__TITLE__</div><div class="sub">__SUBTITLE__</div></div>
    <div class="badge">SONIX</div>
  </div>
  <div class="row">
    <button class="btn" id="btn" aria-label="Play/Pause">
      <svg id="ico" width="18" height="18" viewBox="0 0 24 24" fill="currentColor"><path d="M8 5v14l11-7z"/></svg>
    </button>
    <div class="wave" id="wrap">
      <canvas id="c" width="600" height="52"></canvas>
      <div class="meta"><span id="cur">0:00</span><span id="st">Ready</span><span id="dur">__DUR__</span></div>
    </div>
  </div>
</div>
<script>
const B64 = "__B64__";
const PEAKS = __PEAKS__;
const bin = atob(B64);
const bytes = new Uint8Array(bin.length);
for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
const audio = new Audio(URL.createObjectURL(new Blob([bytes], { type: "audio/mpeg" })));
audio.preload = "auto";
const btn = document.getElementById("btn"), ico = document.getElementById("ico"),
      c = document.getElementById("c"), ctx = c.getContext("2d"),
      wrap = document.getElementById("wrap"), cur = document.getElementById("cur"),
      dur = document.getElementById("dur"), st = document.getElementById("st");
const fmt = s => isFinite(s) ? Math.floor(s/60)+":"+(Math.floor(s%60)<10?"0":"")+Math.floor(s%60) : "0:00";
function draw(p) {
  ctx.clearRect(0, 0, c.width, c.height);
  const bw = c.width / PEAKS.length;
  for (let i = 0; i < PEAKS.length; i++) {
    const bh = Math.max(4, PEAKS[i] * (c.height - 6));
    ctx.fillStyle = (i / PEAKS.length) <= p ? "#818cf8" : "rgba(255,255,255,0.22)";
    ctx.fillRect(i * bw + 1, (c.height - bh) / 2, Math.max(1, bw - 2), bh);
  }
}
const sync = () => {
  ico.innerHTML = audio.paused ? '<path d="M8 5v14l11-7z"/>' : '<path d="M6 5h4v14H6zm8 0h4v14h-4z"/>';
  st.textContent = audio.paused ? "Paused" : "Playing";
};
btn.onclick = () => audio.paused ? audio.play().catch(e => st.textContent = e.message) : audio.pause();
audio.onplay = audio.onpause = sync;
audio.onended = () => { sync(); st.textContent = "Finished"; };
audio.onloadedmetadata = () => dur.textContent = fmt(audio.duration);
wrap.onclick = e => {
  const r = c.getBoundingClientRect();
  const f = Math.min(1, Math.max(0, (e.clientX - r.left) / r.width));
  if (audio.duration) { audio.currentTime = f * audio.duration; if (audio.paused) audio.play().catch(()=>{}); }
};
(function tick() {
  cur.textContent = fmt(audio.currentTime);
  draw(audio.duration ? audio.currentTime / audio.duration : 0);
  requestAnimationFrame(tick);
})();
</script>
</body>
</html>
"""


def write_html_player(
    audio: np.ndarray,
    sr: int,
    output_html: str | Path,
    title: str = "Sonix Render",
    subtitle: str = "",
    bitrate: str = "160k",
) -> Path:
    """Encode stereo float32 audio into a self-contained Blob-URL HTML waveform player."""
    out = Path(output_html)
    out.parent.mkdir(parents=True, exist_ok=True)

    mono = np.mean(np.abs(audio), axis=0)
    chunks = np.array_split(mono, 96)
    peaks = [float(np.max(ch)) if ch.size else 0.0 for ch in chunks]
    mx = max(peaks) or 1.0
    peaks = [round(p / mx, 3) for p in peaks]
    dur_s = audio.shape[1] / float(sr)
    dur_str = f"{int(dur_s // 60)}:{int(dur_s % 60):02d}"

    with tempfile.TemporaryDirectory(prefix="sonix_player_") as td:
        tmp_wav = Path(td) / "in.wav"
        tmp_mp3 = Path(td) / "out.mp3"
        sf.write(str(tmp_wav), audio.T, sr, subtype="PCM_16")
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp_wav), "-codec:a", "libmp3lame", "-b:a", bitrate, str(tmp_mp3)],
            check=True,
        )
        b64 = base64.b64encode(tmp_mp3.read_bytes()).decode("ascii")

    page = (
        _TEMPLATE
        .replace("__TITLE__", html_mod.escape(title))
        .replace("__SUBTITLE__", html_mod.escape(subtitle))
        .replace("__DUR__", dur_str)
        .replace("__B64__", b64)
        .replace("__PEAKS__", json.dumps(peaks))
    )
    out.write_text(page, encoding="utf-8")
    return out
