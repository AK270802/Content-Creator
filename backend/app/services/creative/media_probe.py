"""
Media metadata for any input: duration, frame rate (and whether it is
variable), resolution after rotation, audio presence and properties.

Uses ffprobe when present; falls back to parsing `ffmpeg -i` so analysis
still works on hosts that only ship the ffmpeg binary.
"""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass, asdict

from loguru import logger

from app.config import settings


@dataclass
class MediaInfo:
    duration: float = 0.0
    width: int = 0
    height: int = 0
    fps: float = 30.0
    variable_fps: bool = False
    rotation: int = 0
    has_video: bool = True
    has_audio: bool = False
    audio_sample_rate: int | None = None
    audio_channels: int | None = None
    video_codec: str | None = None
    audio_codec: str | None = None
    pix_fmt: str | None = None

    @property
    def display_width(self) -> int:
        return self.height if self.rotation in (90, 270) else self.width

    @property
    def display_height(self) -> int:
        return self.width if self.rotation in (90, 270) else self.height

    @property
    def aspect(self) -> float:
        return (self.display_width / self.display_height) if self.display_height else 16 / 9

    @property
    def portrait(self) -> bool:
        return self.display_height > self.display_width

    def to_dict(self) -> dict:
        d = asdict(self)
        d.update(display_width=self.display_width, display_height=self.display_height,
                 aspect=round(self.aspect, 4), portrait=self.portrait)
        return d


def _ratio(v: str | None) -> float:
    if not v or v in ("0/0", "N/A"):
        return 0.0
    if "/" in v:
        a, b = v.split("/", 1)
        try:
            return float(a) / float(b) if float(b) else 0.0
        except ValueError:
            return 0.0
    try:
        return float(v)
    except ValueError:
        return 0.0


def parse_ffprobe_json(data: dict) -> MediaInfo:
    info = MediaInfo(has_video=False)
    fmt = data.get("format") or {}
    info.duration = float(fmt.get("duration") or 0.0)
    for st in data.get("streams") or []:
        kind = st.get("codec_type")
        if kind == "video" and not info.has_video:
            disposition = st.get("disposition") or {}
            if disposition.get("attached_pic"):
                continue  # cover art, not a video track
            info.has_video = True
            info.width = int(st.get("width") or 0)
            info.height = int(st.get("height") or 0)
            info.video_codec = st.get("codec_name")
            info.pix_fmt = st.get("pix_fmt")
            r = _ratio(st.get("r_frame_rate"))
            avg = _ratio(st.get("avg_frame_rate"))
            info.fps = round(avg or r or 30.0, 3)
            info.variable_fps = bool(r and avg and abs(r - avg) / max(r, avg) > 0.02)
            rot = 0
            tags = st.get("tags") or {}
            if "rotate" in tags:
                rot = int(float(tags["rotate"]))
            for sd in st.get("side_data_list") or []:
                if "rotation" in sd:
                    rot = int(float(sd["rotation"]))
            info.rotation = rot % 360
            if not info.duration and st.get("duration"):
                info.duration = float(st["duration"])
        elif kind == "audio" and not info.has_audio:
            info.has_audio = True
            info.audio_codec = st.get("codec_name")
            info.audio_sample_rate = int(st.get("sample_rate") or 0) or None
            info.audio_channels = int(st.get("channels") or 0) or None
    return info


_DUR = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_VID = re.compile(r"Stream #\S+.*?Video:\s*(\w+)[^\n]*?(\d{2,5})x(\d{2,5})[^\n]*?(?:(\d+(?:\.\d+)?)\s*fps)?")
_AUD = re.compile(r"Stream #\S+.*?Audio:\s*(\w+)[^\n]*?(\d+)\s*Hz,\s*([\w.]+)")
_ROT = re.compile(r"rotate\s*:\s*(-?\d+)|rotation of (-?\d+(?:\.\d+)?) degrees")


def parse_ffmpeg_banner(stderr: str) -> MediaInfo:
    info = MediaInfo(has_video=False)
    m = _DUR.search(stderr)
    if m:
        info.duration = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    v = _VID.search(stderr)
    if v:
        info.has_video = True
        info.video_codec = v.group(1)
        info.width, info.height = int(v.group(2)), int(v.group(3))
        if v.group(4):
            info.fps = float(v.group(4))
    a = _AUD.search(stderr)
    if a:
        info.has_audio = True
        info.audio_codec = a.group(1)
        info.audio_sample_rate = int(a.group(2))
        info.audio_channels = 1 if a.group(3) == "mono" else 2
    r = _ROT.search(stderr)
    if r:
        info.rotation = int(float(r.group(1) or r.group(2))) % 360
    return info


def probe(path: str) -> MediaInfo:
    try:
        out = subprocess.run(
            [settings.ffprobe_bin, "-v", "error", "-print_format", "json",
             "-show_format", "-show_streams", path],
            capture_output=True, text=True, timeout=60,
        )
        if out.returncode == 0 and out.stdout.strip():
            return parse_ffprobe_json(json.loads(out.stdout))
    except (FileNotFoundError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
        logger.debug(f"ffprobe unavailable/failed ({exc}); parsing ffmpeg banner")
    res = subprocess.run([settings.ffmpeg_bin, "-hide_banner", "-i", path],
                         capture_output=True, text=True, timeout=60)
    info = parse_ffmpeg_banner(res.stderr)
    if not info.has_video and not info.has_audio:
        raise RuntimeError(f"Could not read media file: {res.stderr[-400:]}")
    return info
