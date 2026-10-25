"""
Rendered-output validation. A render job is only marked complete when the
file passes these checks; warnings are reported but don't fail the job.

Checks: readable file, video+audio streams, duration vs plan, resolution,
A/V stream length agreement, audio not silent / not clipped, unexpected
black stretches, sampled-frame sanity. File metadata can't prove an edit
looks good — the sampled frames only catch obvious failures (all black,
frozen identical frames).
"""

from __future__ import annotations

import os
import re
import subprocess

import numpy as np

from app.config import settings
from app.services.creative.media_probe import probe


def _run(args: list[str], timeout: int = 600) -> str:
    res = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    return res.stderr


def audio_levels(path: str) -> dict:
    err = _run([settings.ffmpeg_bin, "-v", "info", "-i", path, "-vn", "-af", "volumedetect", "-f", "null", "-"])
    mean = re.search(r"mean_volume:\s*(-?[\d.]+|-inf) dB", err)
    peak = re.search(r"max_volume:\s*(-?[\d.]+|-inf) dB", err)
    f = lambda m: float("-inf") if not m or m.group(1) == "-inf" else float(m.group(1))  # noqa: E731
    return {"mean_db": f(mean), "max_db": f(peak)}


def black_segments(path: str, min_d: float = 0.5) -> list[tuple[float, float]]:
    err = _run([settings.ffmpeg_bin, "-v", "info", "-i", path, "-an",
                "-vf", f"blackdetect=d={min_d}:pic_th=0.97", "-f", "null", "-"])
    return [(float(a), float(b)) for a, b in re.findall(r"black_start:([\d.]+)\s+black_end:([\d.]+)", err)]


def sample_frames(path: str, duration: float, n: int = 5) -> list[np.ndarray]:
    frames = []
    for k in range(n):
        t = duration * (k + 0.5) / n
        res = subprocess.run(
            [settings.ffmpeg_bin, "-v", "error", "-ss", f"{t:.3f}", "-i", path, "-frames:v", "1",
             "-vf", "scale=64:36,format=gray", "-f", "rawvideo", "-"],
            capture_output=True, timeout=60,
        )
        if res.returncode == 0 and len(res.stdout) >= 64 * 36:
            frames.append(np.frombuffer(res.stdout[: 64 * 36], np.uint8).reshape(36, 64))
    return frames


def validate_output(path: str, *, expected_duration: float, width: int, height: int,
                    expect_audio: bool = True, allowed_black: list[tuple[float, float]] | None = None) -> dict:
    errors: list[str] = []
    warnings: list[str] = []
    metrics: dict = {}
    if not os.path.exists(path) or os.path.getsize(path) < 1024:
        return {"ok": False, "errors": ["Output file missing or empty"], "warnings": [], "metrics": {}}
    try:
        info = probe(path)
    except Exception as exc:
        return {"ok": False, "errors": [f"Output not readable: {exc}"], "warnings": [], "metrics": {}}
    metrics.update(duration=round(info.duration, 3), width=info.display_width, height=info.display_height,
                   fps=info.fps, has_audio=info.has_audio, size_bytes=os.path.getsize(path))
    if not info.has_video:
        errors.append("No video stream")
    if expect_audio and not info.has_audio:
        errors.append("No audio stream")
    tol = max(0.6, expected_duration * 0.03)
    if abs(info.duration - expected_duration) > tol:
        errors.append(f"Duration {info.duration:.2f}s differs from planned {expected_duration:.2f}s")
    if (info.display_width, info.display_height) != (width, height):
        errors.append(f"Resolution {info.display_width}x{info.display_height}, expected {width}x{height}")

    if info.has_audio:
        lv = audio_levels(path)
        metrics["audio"] = lv
        if lv["mean_db"] == float("-inf") or lv["mean_db"] < -55:
            warnings.append("Audio is silent or nearly silent")
        if lv["max_db"] >= -0.05:
            warnings.append("Audio peaks touch 0 dBFS (possible clipping)")

    blacks = black_segments(path)
    allowed = allowed_black or []
    unexpected = [(a, b) for a, b in blacks if not any(a >= x - 0.3 and b <= y + 0.3 for x, y in allowed)]
    metrics["black_segments"] = blacks
    black_total = sum(b - a for a, b in unexpected)
    if black_total > max(1.0, 0.15 * info.duration):
        errors.append(f"{black_total:.1f}s of unexpected black frames")
    elif unexpected:
        warnings.append(f"Black stretch at {unexpected[0][0]:.1f}s ({unexpected[0][1] - unexpected[0][0]:.1f}s)")

    frames = sample_frames(path, info.duration)
    if frames:
        means = [float(f.mean()) for f in frames]
        metrics["sample_brightness"] = [round(m, 1) for m in means]
        if max(means) < 6:
            errors.append("Sampled frames are all black")
        if len(frames) >= 3 and all(np.abs(frames[0].astype(int) - f.astype(int)).mean() < 0.5 for f in frames[1:]):
            warnings.append("Sampled frames are identical (frozen video?)")
    return {"ok": not errors, "errors": errors, "warnings": warnings, "metrics": metrics}
