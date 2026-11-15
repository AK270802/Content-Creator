"""
Use the thumbnail the user selected in the finished video.

  * intro  — the thumbnail as the first `seconds` of the video (with silence),
             so Shorts/Reels/TikTok pick it as the opening and cover frame.
  * cover  — embedded as MP4 cover art (attached picture) for players, phones
             and file managers.

The thumbnail is framed like the footage: whole image, as large as fits the
output frame, over a blurred copy when the shapes differ.
"""

from __future__ import annotations

import os
import subprocess

from loguru import logger

from app.config import settings


def _run(cmd: list[str], what: str) -> None:
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    if res.returncode != 0:
        raise RuntimeError(f"{what} failed: {res.stderr[-400:]}")


def _probe_stream(path: str) -> dict:
    import json
    out = subprocess.run(
        [settings.ffprobe_bin, "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,r_frame_rate", "-of", "json", path],
        capture_output=True, text=True, timeout=60,
    ).stdout
    s = (json.loads(out or "{}").get("streams") or [{}])[0]
    num, _, den = str(s.get("r_frame_rate", "30/1")).partition("/")
    fps = round(float(num) / float(den or 1)) if float(den or 1) else 30
    return {"w": int(s.get("width") or 1080), "h": int(s.get("height") or 1920), "fps": max(1, min(60, fps))}


def add_thumbnail_intro(video: str, thumb: str, out: str, seconds: float = 0.7) -> str:
    """Prepend `thumb` as a still intro of `seconds` (re-encodes once)."""
    info = _probe_stream(video)
    W, H, fps = info["w"], info["h"], info["fps"]
    graph = (
        # the still: whole thumbnail, as large as fits, over a blurred copy of itself
        f"[1:v]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},boxblur=24:3,"
        f"eq=brightness=-0.07[bg];"
        f"[1:v]scale={W}:{H}:force_original_aspect_ratio=decrease:flags=lanczos[fg];"
        f"[bg][fg]overlay=(W-w)/2:(H-h)/2,fps={fps},format=yuv420p,setsar=1,"
        f"trim=duration={seconds:.3f},setpts=PTS-STARTPTS[iv];"
        f"anullsrc=r=48000:cl=stereo,atrim=duration={seconds:.3f},asetpts=PTS-STARTPTS[ia];"
        f"[0:v]fps={fps},format=yuv420p,setsar=1,setpts=PTS-STARTPTS[mv];"
        f"[0:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,asetpts=PTS-STARTPTS[ma];"
        f"[iv][ia][mv][ma]concat=n=2:v=1:a=1[v][a]"
    )
    _run([settings.ffmpeg_bin, "-y", "-v", "error", "-i", video, "-loop", "1", "-t", f"{seconds + 0.5:.3f}", "-i", thumb,
          "-filter_complex", graph, "-map", "[v]", "-map", "[a]",
          "-c:v", "libx264", "-preset", settings.render_preset or "medium", "-crf", "19", "-pix_fmt", "yuv420p",
          "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", out], "thumbnail intro")
    return out


def embed_cover(video: str, thumb: str, out: str) -> str:
    """Attach `thumb` as MP4 cover art (no re-encode of the video)."""
    _run([settings.ffmpeg_bin, "-y", "-v", "error", "-i", video, "-i", thumb,
          "-map", "0", "-map", "1", "-c", "copy", "-c:v:1", "mjpeg",
          "-disposition:v:1", "attached_pic", "-movflags", "+faststart", out], "cover art")
    return out


def apply_selected_thumbnail(video_path: str, thumb_key: str, tmpdir: str, *, intro: bool,
                             seconds: float = 0.7) -> tuple[str, dict]:
    """Returns (final path, report entry)."""
    from app.services.storage import storage_service

    thumb = os.path.join(tmpdir, "selected_thumb" + (os.path.splitext(thumb_key)[1] or ".jpg"))
    storage_service.download_to_file(thumb_key, thumb)
    path, done = video_path, {}
    if intro:
        try:
            path = add_thumbnail_intro(path, thumb, os.path.join(tmpdir, "with_intro.mp4"), seconds)
            done["intro_seconds"] = seconds
        except Exception as exc:
            logger.warning(f"Thumbnail intro skipped: {exc}")
            done["intro_error"] = str(exc)[:200]
    try:
        path = embed_cover(path, thumb, os.path.join(tmpdir, "with_cover.mp4"))
        done["cover_art"] = True
    except Exception as exc:
        logger.warning(f"Cover art skipped: {exc}")
    return path, done
