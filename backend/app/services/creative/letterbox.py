"""
Baked-in black bars (letterbox / pillarbox).

Re-uploads often carry black bars inside the file — e.g. a 16:9 clip placed in
a 9:16 TikTok. Rendered as-is, the bars stay in the export and the picture is a
small strip. We detect them once with ffmpeg's `cropdetect` over frames sampled
across the whole video and, when they are clearly there, render from a
pre-cropped copy — the normal framing (cover / blurred-background fill) then
applies to the real picture.
"""

from __future__ import annotations

import re
import subprocess

from loguru import logger

from app.config import settings

_CROP_RE = re.compile(r"crop=(\d+):(\d+):(\d+):(\d+)")


def detect_letterbox(path: str, width: int, height: int, duration: float) -> tuple[int, int, int, int] | None:
    """
    (w, h, x, y) of the picture inside the bars, or None when there are no
    clear bars. Conservative: reset=0 keeps the largest area seen over the whole
    clip, so a bright frame anywhere prevents over-cropping.
    """
    if not (width and height):
        return None
    # ~40 frames spread over the clip
    every = max(1, int((duration or 10) * 30 / 40))
    try:
        res = subprocess.run(
            [settings.ffmpeg_bin, "-hide_banner", "-nostats", "-i", path, "-an",
             "-vf", f"select='not(mod(n\\,{every}))',cropdetect=limit=24:round=2:reset=0",
             "-vsync", "vfr", "-f", "null", "-"],
            capture_output=True, text=True, timeout=300,
        )
    except Exception as exc:
        logger.warning(f"Letterbox detection failed: {exc}")
        return None
    found = _CROP_RE.findall(res.stderr)
    if not found:
        return None
    w, h, x, y = (int(v) for v in found[-1])
    # Only crop clear bars: ≥4% removed on an axis, and the picture keeps ≥25% of the frame.
    trims_h = (height - h) / height >= 0.04
    trims_w = (width - w) / width >= 0.04
    if not (trims_h or trims_w) or w * h < 0.25 * width * height or w < 64 or h < 64:
        return None
    return w, h, x, y


def crop_source(src: str, dst: str, rect: tuple[int, int, int, int]) -> str:
    """High-quality cropped intermediate for rendering (audio copied)."""
    w, h, x, y = rect
    cmd = [settings.ffmpeg_bin, "-y", "-v", "error", "-i", src,
           "-vf", f"crop={w}:{h}:{x}:{y}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "16",
           "-pix_fmt", "yuv420p", "-c:a", "copy", dst]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    if res.returncode != 0:
        raise RuntimeError(f"crop failed: {res.stderr[-300:]}")
    return dst
