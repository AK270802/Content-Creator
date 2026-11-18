"""
Regression tests: every export fills its frame with a centred crop.

No padding, letterboxing, blurred or coloured background, no distortion, exact
even output size — for any source / target aspect combination.

The render tests go through the real clip renderer (render_graph.clip_args).
Sources are a coordinate gradient: red = x / width, green = y / height,
blue = 128 everywhere. An output pixel therefore tells us which source pixel
it came from, so we can check the crop position and scale exactly, and any
padding / fill shows up as blue ≠ 128.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess

import pytest

from app.services.creative.framing import aspect_size, cover_filter, cover_geometry, parse_aspect

FFMPEG = shutil.which("ffmpeg")
needs_ffmpeg = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg not installed")

# (source W×H, target aspect) — the 8 combinations from the spec + custom sizes
CASES = [
    ((1280, 720), "9:16"),    # 1. 16:9 → 9:16
    ((720, 1280), "16:9"),    # 2. 9:16 → 16:9
    ((1280, 720), "3:2"),     # 3. 16:9 → 3:2
    ((1280, 720), "9:6"),     # 4. 16:9 → 9:6
    ((960, 720), "16:9"),     # 5. 4:3 → 16:9
    ((720, 720), "9:16"),     # 6. 1:1 → 9:16
    ((720, 1280), "4:5"),     # 7. 9:16 → 4:5
    ((1280, 720), "16:9"),    # 8. same aspect
    ((1280, 720), "21:9"),    # ultrawide
    ((1280, 720), "1280x720"),  # exact pixel size
    ((1080, 1920), "600x600"),  # user-defined square
]


# ── pure maths ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("aspect,expected", [
    ("16:9", (1920, 1080)), ("9:16", (1080, 1920)), ("1:1", (1920, 1920)), ("3:2", (1920, 1280)),
    ("9:6", (1920, 1280)), ("4:3", (1920, 1440)), ("21:9", (1920, 822)), ("4:5", (1536, 1920)),
    ("1280x720", (1280, 720)), ("1279x721", (1280, 722)),
])
def test_aspect_size_even_and_proportional(aspect, expected):
    w, h = aspect_size(aspect)
    assert (w, h) == expected
    assert w % 2 == 0 and h % 2 == 0


@pytest.mark.parametrize("bad", ["", "abc", "16-9", "0:9", "1:100", None])
def test_invalid_aspects_rejected(bad):
    assert aspect_size(bad) is None


def test_cover_filter_has_no_fill():
    f = cover_filter(1080, 1920)
    for forbidden in ("pad", "boxblur", "gblur", "color=", "overlay", "black"):
        assert forbidden not in f
    assert f.endswith("crop=1080:1920")


def test_cover_geometry_is_centred_and_uniform():
    g = cover_geometry(1280, 720, 1080, 1920)
    assert g["scaled_h"] == pytest.approx(1920)            # covers the frame
    assert g["scaled_w"] >= 1080
    assert g["crop_x"] == pytest.approx((g["scaled_w"] - 1080) / 2)  # centred
    assert g["crop_y"] == pytest.approx(0)


def test_render_graph_uses_cover_only():
    from app.services.creative.render_graph import clip_args
    for (sw, sh), aspect in CASES:
        W, H = aspect_size(aspect)
        args = clip_args("in.mp4", "out.mp4", start=0, end=1, speed=1, W=W, H=H, fps=30, src_w=sw, src_h=sh,
                         has_audio=True, keep_audio=True, motion="none", motion_scale=1, grade="none",
                         grade_strength=0, focus_x=0.15)  # off-centre face must NOT move the crop
        graph = args[args.index("-filter_complex") + 1]
        assert cover_filter(W, H) in graph
        for forbidden in ("pad=", "boxblur", "overlay=(W-w)", ":black"):
            assert forbidden not in graph, (aspect, forbidden)


def test_other_render_paths_have_no_fill():
    from app.services.creative import amv_render, combine
    assert amv_render.content_box(1080, 1920, 1920, 1080, "letterbox_portrait") == (1080, 1920)
    args = combine.conform_args("a.mp4", "b.mp4", 1080, 1920, has_audio=True)
    vf = args[args.index("-vf") + 1]
    assert "pad=" not in vf and "black" not in vf and "crop=1080:1920" in vf


# ── real renders ─────────────────────────────────────────────────────────────

def _make_source(path: str, w: int, h: int) -> None:
    subprocess.run([
        FFMPEG, "-v", "error", "-y", "-f", "lavfi",
        "-i", f"color=c=black:s={w}x{h}:r=30:d=1,format=rgb24,geq=r='X*255/W':g='Y*255/H':b=128",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
        "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv444p", "-c:a", "aac", "-shortest", path,
    ], check=True)


def _probe(path: str) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height",
                          "-of", "json", path], capture_output=True, text=True, check=True).stdout
    return {s["codec_type"]: s for s in json.loads(out)["streams"]}


def _pixel(path: str, x: int, y: int) -> tuple[int, int, int]:
    raw = subprocess.run([FFMPEG, "-v", "error", "-ss", "0.5", "-i", path, "-frames:v", "1",
                          "-vf", f"format=rgb24,crop=1:1:{x}:{y}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    return raw[0], raw[1], raw[2]


@needs_ffmpeg
@pytest.mark.parametrize("src,aspect", CASES, ids=[f"{s[0]}x{s[1]}->{a}" for s, a in CASES])
def test_render_fills_frame_with_centred_crop(tmp_path, src, aspect):
    from app.services.creative.render_graph import clip_args

    sw, sh = src
    W, H = aspect_size(aspect)
    source, out = str(tmp_path / "src.mp4"), str(tmp_path / "out.mp4")
    _make_source(source, sw, sh)
    args = clip_args(source, out, start=0, end=1, speed=1, W=W, H=H, fps=30, src_w=sw, src_h=sh,
                     has_audio=True, keep_audio=True, motion="none", motion_scale=1, grade="none",
                     grade_strength=0, focus_x=0.2)
    subprocess.run(args, check=True, capture_output=True)

    info = _probe(out)
    assert (info["video"]["width"], info["video"]["height"]) == (W, H)   # exact output size
    assert "audio" in info                                              # audio kept

    g = cover_geometry(sw, sh, W, H)
    tol = 10  # 8-bit + YUV/compression rounding
    for (ox, oy) in [(1, 1), (W - 2, 1), (1, H - 2), (W - 2, H - 2), (W // 2, H // 2)]:
        r, gg, b = _pixel(out, ox, oy)
        # which source pixel should land here under fill + centre crop
        sx = (ox + 0.5 + g["crop_x"]) / g["scale"]
        sy = (oy + 0.5 + g["crop_y"]) / g["scale"]
        assert abs(b - 128) <= tol, f"padding/fill at ({ox},{oy}) blue={b}"          # no pad / fill / blur
        assert abs(r - sx * 255 / sw) <= tol, f"x mapping off at ({ox},{oy}): {r} vs {sx * 255 / sw:.0f}"
        assert abs(gg - sy * 255 / sh) <= tol, f"y mapping off at ({ox},{oy}): {gg} vs {sy * 255 / sh:.0f}"


def test_parse_aspect_basics():
    assert parse_aspect("16:9") == (16, 9)
    assert parse_aspect("9/6") == (9, 6)
    assert parse_aspect("1280x720") == (1280, 720)


# ── export preset shape ≠ project shape: whole picture, black bars, never cut ──

FIT_CASES = [
    ((720, 1280), "16:9"),   # 9:16 project exported with YouTube 1080p (the reported case)
    ((1280, 720), "9:16"),   # 16:9 project exported as a Short
    ((720, 720), "16:9"),    # square into landscape
    ((720, 1280), "1:1"),    # vertical into square
]


def test_contain_size_keeps_shape():
    from app.services.creative.framing import contain_size
    w, h = contain_size(720, 1280, 1920, 1080)
    assert (w, h) == (608, 1080)        # full height, shape kept (720/1280 ≈ 608/1080)
    assert w % 2 == 0 and h % 2 == 0


@needs_ffmpeg
@pytest.mark.parametrize("src,aspect", FIT_CASES, ids=[f"fit-{s[0]}x{s[1]}->{a}" for s, a in FIT_CASES])
def test_fit_keeps_whole_picture_with_black_bars(tmp_path, src, aspect):
    from app.services.creative.framing import contain_size
    from app.services.creative.render_graph import clip_args

    sw, sh = src
    W, H = aspect_size(aspect)
    source, out = str(tmp_path / "src.mp4"), str(tmp_path / "out.mp4")
    _make_source(source, sw, sh)
    args = clip_args(source, out, start=0, end=1, speed=1, W=W, H=H, fps=30, src_w=sw, src_h=sh,
                     has_audio=True, keep_audio=True, motion="none", motion_scale=1, grade="none",
                     grade_strength=0, focus_x=0.2, fit_whole=True)
    subprocess.run(args, check=True, capture_output=True)
    info = _probe(out)
    assert (info["video"]["width"], info["video"]["height"]) == (W, H)

    cw, ch = contain_size(sw, sh, W, H)
    x0, y0 = (W - cw) // 2, (H - ch) // 2
    tol = 12
    # the picture's four corners show the SOURCE's four corners → nothing was cut
    for ox, oy, ex_r, ex_g in [(x0 + 2, y0 + 2, 0, 0), (x0 + cw - 3, y0 + 2, 255, 0),
                               (x0 + 2, y0 + ch - 3, 0, 255), (x0 + cw - 3, y0 + ch - 3, 255, 255)]:
        r, g, b = _pixel(out, ox, oy)
        assert abs(r - ex_r) <= tol and abs(g - ex_g) <= tol, f"corner ({ox},{oy}) = {(r, g, b)}, expected r{ex_r} g{ex_g}"
        assert abs(b - 128) <= tol
    # centre → source centre, same scale on both axes → no stretch
    r, g, b = _pixel(out, W // 2, H // 2)
    assert abs(r - 128) <= tol and abs(g - 128) <= tol
    # bars: black, and equal on both sides
    if cw < W:
        for ox in (1, W - 2):
            assert sum(_pixel(out, ox, H // 2)) <= 3 * 20, "side bar not black"
        assert x0 == W - cw - x0
    if ch < H:
        for oy in (1, H - 2):
            assert sum(_pixel(out, W // 2, oy)) <= 3 * 20, "top/bottom bar not black"
        assert y0 == H - ch - y0


@needs_ffmpeg
def test_same_shape_still_fills(tmp_path):
    """fit_whole only matters when shapes differ: 16:9 into 16:9 has no bars."""
    from app.services.creative.render_graph import clip_args
    source, out = str(tmp_path / "s.mp4"), str(tmp_path / "o.mp4")
    _make_source(source, 1280, 720)
    subprocess.run(clip_args(source, out, start=0, end=1, speed=1, W=1920, H=1080, fps=30, src_w=1280, src_h=720,
                             has_audio=True, keep_audio=True, motion="none", motion_scale=1, grade="none",
                             grade_strength=0, focus_x=None, fit_whole=True), check=True, capture_output=True)
    r, g, b = _pixel(out, 1, 1)
    assert abs(b - 128) <= 12  # picture, not a bar


def test_orchestrator_shape_rule():
    from app.services.creative.orchestrator import _shape
    assert _shape("9:16") != _shape("16:9")       # → fit (bars)
    assert _shape("9:16") == _shape("1080x1920")  # same shape → fill
    assert _shape("3:2") == _shape("9:6")
