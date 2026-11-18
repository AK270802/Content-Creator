"""
Combine several source clips into one normalised source video, so the normal
pipeline (analysis → plan → render) treats them as a single project.

Every part is conformed to one canvas (orientation chosen by majority, picture
fitted on black so nothing is cropped), 30 fps, yuv420p, 48 kHz stereo (silent
track added when a clip has none), then joined with the concat demuxer.
"""

from __future__ import annotations

import os
import subprocess

from app.config import settings
from app.services.creative.framing import cover_filter
from app.services.creative.media_probe import probe


def canvas_for(infos: list) -> tuple[int, int]:
    portrait = sum(1 for i in infos if i.portrait)
    return (1080, 1920) if portrait > len(infos) / 2 else (1920, 1080)


def conform_args(src: str, out: str, W: int, H: int, has_audio: bool, fps: int = 30) -> list[str]:
    # fill the canvas (centre crop) — no black pad
    vf = f"{cover_filter(W, H)},fps={fps},format=yuv420p,setsar=1"
    args = [settings.ffmpeg_bin, "-y", "-v", "error", "-i", src]
    if not has_audio:
        args += ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
    args += ["-map", "0:v:0", "-map", "0:a:0" if has_audio else "1:a", "-vf", vf,
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
             "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", "-shortest", out]
    return args


def combine_files(paths: list[str], out: str, tmpdir: str) -> dict:
    """Returns {"width","height","parts":[{"index","name","start","end"}],"duration"}."""
    if len(paths) < 2:
        raise ValueError("Need at least two clips to combine")
    infos = [probe(p) for p in paths]
    for p, i in zip(paths, infos):
        if not i.has_video:
            raise ValueError(f"{os.path.basename(p)} has no video track")
    W, H = canvas_for(infos)
    parts, conformed, t = [], [], 0.0
    for k, (p, info) in enumerate(zip(paths, infos)):
        c = os.path.join(tmpdir, f"part_{k:02d}.mp4")
        res = subprocess.run(conform_args(p, c, W, H, info.has_audio), capture_output=True, text=True,
                             timeout=settings.render_timeout_s)
        if res.returncode != 0:
            raise RuntimeError(f"Could not prepare clip {k + 1}: {res.stderr[-600:]}")
        d = probe(c).duration or info.duration
        parts.append({"index": k, "name": os.path.basename(p), "start": round(t, 3), "end": round(t + d, 3)})
        conformed.append(c)
        t += d
    lst = os.path.join(tmpdir, "parts.txt")
    with open(lst, "w", encoding="utf-8") as fh:
        for c in conformed:
            fh.write("file '" + os.path.abspath(c).replace("\\", "/").replace("'", "'\\''") + "'\n")
    res = subprocess.run([settings.ffmpeg_bin, "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", lst,
                          "-c", "copy", "-movflags", "+faststart", out], capture_output=True, text=True, timeout=1800)
    if res.returncode != 0:
        raise RuntimeError(f"Joining clips failed: {res.stderr[-600:]}")
    return {"width": W, "height": H, "parts": parts, "duration": round(t, 3)}
