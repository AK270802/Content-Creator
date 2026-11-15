"""
Free-plan watermark: the REELZOY logo in the bottom-right corner of the export.

Sized to ~20% of the frame width (so it reads on phones without covering the
picture), semi-transparent, with a small margin. Applied to the whole video —
including the thumbnail intro — as the last encode before cover art.
"""

from __future__ import annotations

import os
import subprocess

from app.config import settings

WATERMARK_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "assets", "watermark.png")
PAID_PLANS = {"pro", "business", "enterprise"}


def needs_watermark(plan: str | None) -> bool:
    return (plan or "free").lower() not in PAID_PLANS


def add_watermark(video: str, out: str, *, width_frac: float = 0.2, opacity: float = 0.85) -> str:
    if not os.path.exists(WATERMARK_PATH):
        raise FileNotFoundError(WATERMARK_PATH)
    from app.services.creative.thumbnail_intro import _probe_stream
    info = _probe_stream(video)
    W, H = info["w"], info["h"]
    wm_w = max(80, int(W * width_frac)) // 2 * 2       # explicit size (scale2ref differs across ffmpeg versions)
    margin = int(min(W, H) * 0.03)
    graph = (
        f"[1:v]scale={wm_w}:-1:flags=lanczos,format=rgba,colorchannelmixer=aa={opacity}[wm];"
        f"[0:v][wm]overlay=x={W}-overlay_w-{margin}:y={H}-overlay_h-{margin}:format=auto,format=yuv420p[v]"
    )
    res = subprocess.run(
        [settings.ffmpeg_bin, "-y", "-v", "error", "-i", video, "-i", WATERMARK_PATH,
         "-filter_complex", graph, "-map", "[v]", "-map", "0:a?",
         "-c:v", "libx264", "-preset", settings.render_preset or "medium", "-crf", "19", "-pix_fmt", "yuv420p",
         "-c:a", "copy", "-movflags", "+faststart", out],
        capture_output=True, text=True, timeout=3600,
    )
    if res.returncode != 0:
        raise RuntimeError(f"watermark failed: {res.stderr[-400:]}")
    return out
