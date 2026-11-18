"""
Output framing — one rule for every render path and the editor preview.

    Fill + centre crop: scale the picture proportionally until it covers the
    whole output frame, then crop the overflow equally from both sides.

Never stretches, blurs or adds a background. The editor preview
(PreviewCanvas.drawFootage) implements the same maths, so what is edited is
what is exported.

Exception — exporting to a preset whose SHAPE differs from the project (e.g. a
9:16 project with the YouTube 16:9 preset): then the whole picture is kept
("fit"): scaled to the largest size that fits, centred, black bars around it.
Nothing is cut and nothing is stretched (contain_size / contain_filter).

Aspect ratios are generic: "16:9", "9:16", "21:9", "9:6", "1:1"… or an exact
pixel size "1280x720". Nothing here is special-cased per ratio.
"""

from __future__ import annotations

import math
import re

LONG_SIDE = 1920  # output long side for ratio-only frames (1080p class)
_RATIO = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*[:/]\s*(\d+(?:\.\d+)?)\s*$")
_PIXELS = re.compile(r"^\s*(\d{2,5})\s*[xX×]\s*(\d{2,5})\s*$")


def _even(v: float) -> int:
    return max(2, int(math.floor(v / 2.0 + 0.5)) * 2)  # round half-up to an even number


def parse_aspect(aspect: str | None) -> tuple[float, float] | None:
    """'16:9' → (16, 9); '1280x720' → (1280, 720); None if not a valid frame."""
    if not aspect:
        return None
    m = _RATIO.match(aspect) or _PIXELS.match(aspect)
    if not m:
        return None
    a, b = float(m.group(1)), float(m.group(2))
    if a <= 0 or b <= 0 or not (0.2 <= a / b <= 5.0):  # 1:5 … 5:1
        return None
    return a, b


def aspect_size(aspect: str | None, long_side: int = LONG_SIDE) -> tuple[int, int] | None:
    """Output pixel size (even numbers, H.264-safe) for an aspect string."""
    if not aspect:
        return None
    px = _PIXELS.match(aspect)
    if px:
        return _even(float(px.group(1))), _even(float(px.group(2)))
    p = parse_aspect(aspect)
    if not p:
        return None
    r = p[0] / p[1]
    return (long_side, _even(long_side / r)) if r >= 1 else (_even(long_side * r), long_side)


def is_valid_aspect(aspect: str | None) -> bool:
    return aspect_size(aspect) is not None


def cover_filter(W: int, H: int) -> str:
    """
    ffmpeg filter: fill a W×H frame from any input (centre crop, no padding).

    Uses the display aspect ratio (dar) so non-square-pixel sources are not
    distorted, rounds the scaled size UP to even numbers so it always covers the
    frame (avoids a 1px short side making crop fail), and lets crop centre by
    default. ffmpeg auto-rotates rotated phone videos before this filter runs.
    """
    W, H = _even(W), _even(H)
    return (
        f"scale=w='if(gte(dar,{W}/{H}),ceil({H}*dar/2)*2,{W})':"
        f"h='if(gte(dar,{W}/{H}),{H},ceil({W}/dar/2)*2)':flags=lanczos,"
        f"setsar=1,crop={W}:{H}"
    )


def cover_geometry(src_w: float, src_h: float, W: int, H: int) -> dict:
    """Pure-maths description of the cover crop (used by tests and the preview spec)."""
    s = max(W / src_w, H / src_h)
    sw, sh = src_w * s, src_h * s
    return {"scale": s, "scaled_w": sw, "scaled_h": sh, "crop_x": (sw - W) / 2, "crop_y": (sh - H) / 2}


def size_ok(w: int, h: int) -> bool:
    return w % 2 == 0 and h % 2 == 0 and w > 0 and h > 0 and math.isfinite(w / h)


def contain_size(src_w: float, src_h: float, W: int, H: int) -> tuple[int, int]:
    """Largest even size with the source's shape that fits inside W×H (whole picture visible)."""
    s = min(W / src_w, H / src_h)
    return min(_even(src_w * s), _even(W)), min(_even(src_h * s), _even(H))


def contain_filter(W: int, H: int) -> str:
    """ffmpeg filter: whole picture, centred in W×H, black bars around it (no crop, no stretch)."""
    W, H = _even(W), _even(H)
    return (f"scale={W}:{H}:force_original_aspect_ratio=decrease:force_divisible_by=2:flags=lanczos,setsar=1,"
            f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color=black")
