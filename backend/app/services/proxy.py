"""Proxy media generation for lightweight editor preview."""

from __future__ import annotations

import os
import subprocess
import tempfile

from loguru import logger

from app.services.storage import storage_service


def generate_proxy(
    source_path: str,
    video_id: str,
    *,
    height: int = 720,
    crf: int = 23,
) -> str:
    """
    Create a 720p H.264 proxy and upload to MinIO.
    Returns storage key.
    """
    key = f"proxies/{video_id}/preview_720p.mp4"
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "proxy.mp4")
        # Short side = `height` (720): a vertical 720x1280 clip stays 720x1280 instead
        # of shrinking to 406x720. Never upscale; even dimensions for libx264.
        h = height - (height % 2)
        vf = (f"scale='if(gte(iw,ih),-2,min({h},iw))':'if(gte(iw,ih),min({h},ih),-2)'"
              ":flags=lanczos,scale=trunc(iw/2)*2:trunc(ih/2)*2")
        cmd = [
            "ffmpeg", "-y", "-i", source_path,
            "-vf", vf,
            "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-ac", "2",
            "-movflags", "+faststart",
            out,
        ]
        logger.info(f"Generating proxy for {video_id}")
        subprocess.run(cmd, check=True, capture_output=True)
        storage_service.upload_file(key, out, content_type="video/mp4")
    return key
