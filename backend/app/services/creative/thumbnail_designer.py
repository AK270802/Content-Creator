"""
Designed thumbnails.

The source video supplies the picture; the design comes from here. Every
thumbnail is composed from the real frame plus colour, blur, crop, shapes and
typography rendered into the pixels (Pillow + numpy, OpenCV when available).
Nothing is fabricated: the subject and the scene are the real footage.

Pipeline per frame (shared by all concepts that use the same moment):
  1. best frame around the planned time (sharp, well exposed)
  2. face detection (Haar, OpenCV) and a saliency map
  3. subject cutout: GrabCut seeded from the face box or the saliency blob,
     fallback a feathered saliency mask; area/coverage sanity checks
  4. palette by k-means; complementary accent when the caller gives none

Six treatments, picked by concept index (styles rotate b/e/c, so each style
gets two looks):
  bold_creator     bold_cutout          cutout + glow/stroke/shadow over a
                                        graded, blurred, duotone background
                   bold_split           diagonal colour block + photo, cutout
                                        over the split, ring + arrow at subject
  clean_editorial  editorial_panel      magazine panel, tracked kicker, serif
                   editorial_card       framed photo card on a washed
                                        background, tag chip, heavy sans
  cinematic        cinematic_letterbox  2.39 bars, teal-orange, tracked title
                   cinematic_gradient   full-bleed dark gradient, centred
                                        title between thin rules

Layout rules: subject and text on opposite thirds; text inside the safe
margins, outside YouTube's timestamp corner (bottom-right ~18% x 14%) and never
over the face/subject box; a scrim/plate is added when the measured glyph
contrast is below 4.5:1. Skin tones are protected from colour grades. Output is
sharpened and saved as JPEG <= 2 MB.
"""

from __future__ import annotations

import colorsys
import functools
import io
import itertools
import math
import os
import re
import subprocess
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from app.config import settings

FORMATS = {"youtube": (1280, 720), "vertical": (1080, 1920), "square": (1080, 1080)}
MAX_BYTES = 2 * 1024 * 1024  # YouTube custom-thumbnail limit
CONCEPT_STYLES = ("bold_creator", "clean_editorial", "cinematic")
TREATMENTS = {
    "bold_creator": ("bold_cutout", "bold_split"),
    "clean_editorial": ("editorial_panel", "editorial_card"),
    "cinematic": ("cinematic_letterbox", "cinematic_gradient"),
}
MIN_CONTRAST = 4.5
TIMESTAMP_ZONE = (0.18, 0.14)  # fraction of W, H in the bottom-right corner

RGB = tuple[int, int, int]
Box = tuple[int, int, int, int]  # x0, y0, x1, y1

# ── fonts ───────────────────────────────────────────────────────────────────

_FONT_FILES = {
    # heavy condensed display face for punch words
    "display": ["Anton-Regular.ttf", "BebasNeue-Regular.ttf", "BebasNeue-Bold.ttf", "Oswald-Bold.ttf",
                "impact.ttf", "LeagueGothic-Regular.ttf", "LiberationSansNarrow-Bold.ttf", "ARIALNB.TTF",
                "DejaVuSansCondensed-Bold.ttf"],
    "heavy": ["Montserrat-Black.ttf", "Montserrat-ExtraBold.ttf", "Inter-Black.ttf", "seguibl.ttf",
              "Inter-Bold.ttf", "arialbd.ttf", "LiberationSans-Bold.ttf", "DejaVuSans-Bold.ttf"],
    "sans": ["Inter-SemiBold.ttf", "Montserrat-SemiBold.ttf", "segoeuib.ttf", "arialbd.ttf",
             "LiberationSans-Bold.ttf", "DejaVuSans-Bold.ttf"],
    "light": ["Inter-Regular.ttf", "Montserrat-Regular.ttf", "segoeui.ttf", "arial.ttf",
              "LiberationSans-Regular.ttf", "DejaVuSans.ttf"],
    "serif": ["PlayfairDisplay-Bold.ttf", "PlayfairDisplay-Black.ttf", "georgiab.ttf", "LiberationSerif-Bold.ttf",
              "DejaVuSerif-Bold.ttf", "timesbd.ttf"],
    "serif_italic": ["PlayfairDisplay-BoldItalic.ttf", "georgiaz.ttf", "LiberationSerif-BoldItalic.ttf",
                     "DejaVuSerif-BoldItalic.ttf", "timesbi.ttf"],
}
_FONT_FILES["condensed"] = _FONT_FILES["display"]
_FALLBACK = {"display": "heavy", "condensed": "heavy", "serif_italic": "serif", "serif": "heavy", "sans": "heavy",
             "light": "sans"}
_font_cache: dict[str, str | None] = {}
_font_index: dict[str, str] | None = None


def _fonts() -> dict[str, str]:
    global _font_index
    if _font_index is None:
        idx: dict[str, str] = {}
        roots = [getattr(settings, "thumbnail_fonts_dir", None), os.path.join(os.path.dirname(__file__), "fonts"),
                 "/usr/share/fonts", "/usr/local/share/fonts", "C:/Windows/Fonts", "/Library/Fonts",
                 "/System/Library/Fonts"]
        for root in roots:
            if not root or not os.path.isdir(root):
                continue
            for dirpath, _, files in os.walk(root):
                for f in files:
                    if f.lower().endswith((".ttf", ".otf")):
                        idx.setdefault(f.lower(), os.path.join(dirpath, f))
        _font_index = idx
    return _font_index


def find_font(kind: str) -> str | None:
    if kind in _font_cache:
        return _font_cache[kind]
    idx = _fonts()
    found = next((idx[n.lower()] for n in _FONT_FILES.get(kind, []) if n.lower() in idx), None)
    if found is None and kind in _FALLBACK:
        found = find_font(_FALLBACK[kind])
    _font_cache[kind] = found
    return found


@functools.lru_cache(maxsize=512)
def load_font(kind: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    path = find_font(kind) or find_font("heavy")
    if path:
        return ImageFont.truetype(path, max(4, int(size)))
    return ImageFont.load_default(size=max(4, int(size)))


# ── frames & analysis ───────────────────────────────────────────────────────

@dataclass
class Frame:
    image: Image.Image
    time: float
    face: tuple[int, int, int, int] | None   # x, y, w, h in image pixels
    sharpness: float
    brightness: float
    mask: np.ndarray | None = None          # float32 0..1, image resolution
    subject_box: Box | None = None          # x0, y0, x1, y1 in image pixels
    mask_method: str = "none"
    palette: list[tuple[RGB, float]] = field(default_factory=list)
    analysed: bool = False


def extract_frame(src: str, t: float, max_w: int = 1920) -> Image.Image:
    res = subprocess.run(
        [settings.ffmpeg_bin, "-v", "error", "-ss", f"{max(0.0, t):.3f}", "-i", src, "-frames:v", "1",
         "-vf", f"scale='min({max_w},iw)':-2", "-f", "image2pipe", "-vcodec", "png", "-"],
        capture_output=True, timeout=60,
    )
    if res.returncode != 0 or not res.stdout:
        raise RuntimeError(f"frame extract at {t:.2f}s failed: {res.stderr[-200:]!r}")
    return crop_borders(Image.open(io.BytesIO(res.stdout)).convert("RGB"))


def crop_borders(img: Image.Image, dark: float = 22.0, flat: float = 9.0) -> Image.Image:
    """
    Trim baked-in letterbox / pillarbox bars (e.g. a 16:9 clip inside a 9:16
    TikTok). Without this the bars are treated as picture: they end up as
    black slabs in the layout and fool subject detection into "cutting out"
    the whole inner video as a rectangle.
    """
    g = np.asarray(img.convert("L"), dtype=np.float32)
    H, W = g.shape
    row_bar = (g.mean(1) < dark) & (g.std(1) < flat)
    col_bar = (g.mean(0) < dark) & (g.std(0) < flat)

    def run(mask: np.ndarray) -> int:
        n = 0
        for v in mask:
            if not v:
                break
            n += 1
        return n

    top, bottom = run(row_bar), run(row_bar[::-1])
    left, right = run(col_bar), run(col_bar[::-1])
    # ignore 1-2px edge noise; never crop to a sliver
    top, bottom = (top if top > H * 0.02 else 0), (bottom if bottom > H * 0.02 else 0)
    left, right = (left if left > W * 0.02 else 0), (right if right > W * 0.02 else 0)
    x0, y0, x1, y1 = left, top, W - right, H - bottom
    if (x1 - x0) < W * 0.3 or (y1 - y0) < H * 0.2 or (x0, y0, x1, y1) == (0, 0, W, H):
        return img
    return img.crop((x0 + 2 if x0 else 0, y0 + 2 if y0 else 0, x1 - 2 if right else x1, y1 - 2 if bottom else y1))


def frame_metrics(img: Image.Image) -> tuple[float, float]:
    g = np.asarray(img.convert("L").resize((160, 90)), dtype=np.float32)
    lap = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(lap.var()), float(g.mean() / 255.0)


def _cv2():
    try:
        import cv2  # type: ignore
        return cv2
    except Exception:
        return None


def detect_face(img: Image.Image) -> tuple[int, int, int, int] | None:
    cv2 = _cv2()
    if cv2 is None:
        return None
    try:
        gray = np.asarray(img.convert("L"))
        scale = 480 / max(gray.shape)
        small = cv2.resize(gray, (int(gray.shape[1] * scale), int(gray.shape[0] * scale)))
        small = cv2.equalizeHist(small)
        cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        faces = cascade.detectMultiScale(small, scaleFactor=1.1, minNeighbors=5, minSize=(24, 24))
    except Exception:
        return None
    if not len(faces):
        return None
    x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
    return int(x / scale), int(y / scale), int(w / scale), int(h / scale)


def best_frame(src: str, t: float, duration: float) -> Frame:
    """Sample around the planned moment and keep the sharpest, well-exposed frame."""
    best = None
    for dt in (0.0, -0.4, 0.4, -0.9, 0.9):
        tt = min(max(0.0, t + dt), max(0.0, duration - 0.1))
        try:
            img = extract_frame(src, tt)
        except Exception:
            continue
        sharp, bright = frame_metrics(img)
        score = sharp * (1.0 - abs(bright - 0.5))
        if best is None or score > best[0]:
            best = (score, Frame(img, tt, None, sharp, bright))
    if best is None:
        raise RuntimeError("No frame could be extracted for the thumbnail")
    fr = best[1]
    fr.face = detect_face(fr.image)
    return fr


def _opponent(a: np.ndarray) -> np.ndarray:
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return np.stack([(r + g + b) / 3.0, (r - g) * 1.2, ((r + g) / 2.0 - b) * 1.2], axis=-1)


def _norm(x: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(x, 2), np.percentile(x, 99.5)
    return np.clip((x - lo) / (hi - lo + 1e-6), 0, 1)


def saliency_map(small: Image.Image, face: Box | None = None) -> np.ndarray:
    """Colour distinctness from the border (background) + local detail, with a centre prior."""
    a = np.asarray(small.filter(ImageFilter.GaussianBlur(1.5)), dtype=np.float32) / 255.0
    h, w = a.shape[:2]
    op = _opponent(a)
    bw = max(2, int(min(h, w) * 0.06))
    # top + sides only: subjects (torsos, cars on a road) are routinely cut by the bottom edge
    border = np.concatenate([op[:bw].reshape(-1, 3), op[:int(h * 0.75), :bw].reshape(-1, 3),
                             op[:int(h * 0.75), -bw:].reshape(-1, 3)])
    # distance to the nearest of a few border colours (backgrounds are rarely one colour)
    cents = border[np.linspace(0, len(border) - 1, 16).astype(int)].copy()
    for _ in range(4):
        lab = ((border[:, None] - cents[None]) ** 2).sum(-1).argmin(1)
        for j in range(len(cents)):
            if (lab == j).any():
                cents[j] = border[lab == j].mean(0)
    dist = np.sqrt(((op[:, :, None, :] - cents[None, None]) ** 2).sum(-1)).min(-1)
    g = op[..., 0]
    lap = np.zeros_like(g)
    lap[1:-1, 1:-1] = np.abs(-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:])
    lap = np.asarray(Image.fromarray((_norm(lap) * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.GaussianBlur(5)),
                     dtype=np.float32) / 255.0
    ys, xs = np.mgrid[0:h, 0:w]
    centre = np.exp(-(((xs / w - 0.5) / 0.38) ** 2 + ((ys / h - 0.55) / 0.45) ** 2))
    # in-focus detail separates the subject from defocused backgrounds; skin pulls people forward
    skin = skin_mask(a)[..., 0]
    sal = (0.45 * _norm(dist) + 0.4 * _norm(lap) + 0.3 * skin) * (0.35 + 0.65 * centre)
    if face:
        fx0, fy0, fx1, fy1 = face
        fcx, fcy, fs = (fx0 + fx1) / 2, (fy0 + fy1) / 2, max(fx1 - fx0, 4)
        prior = np.exp(-(((xs - fcx) / (fs * 1.6)) ** 2 + (np.clip(fcy - ys, 0, None) / (fs * 1.2)) ** 2
                         + (np.clip(ys - fcy, 0, None) / (fs * 5.0)) ** 2))
        sal = 0.5 * sal + 0.5 * prior * sal.max()
    return _norm(sal)


def _label(fg: np.ndarray) -> tuple[np.ndarray, int]:
    """8-connected component labels without OpenCV (small masks only)."""
    h, w = fg.shape
    lab = np.zeros((h, w), np.int32)
    n = 1
    pts = np.argwhere(fg)
    for y0, x0 in pts:
        if lab[y0, x0]:
            continue
        stack = [(y0, x0)]
        lab[y0, x0] = n
        while stack:
            y, x = stack.pop()
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < h and 0 <= xx < w and fg[yy, xx] and not lab[yy, xx]:
                        lab[yy, xx] = n
                        stack.append((yy, xx))
        n += 1
    return lab, n


def _largest_component(fg: np.ndarray, keep_box: Box | None = None, secondary: bool = True) -> np.ndarray:
    if not fg.any():
        return fg
    cv2 = _cv2()
    if cv2 is not None:
        n, lab, stats, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), connectivity=8)
        area_of = stats[:, cv2.CC_STAT_AREA]
    else:
        lab, n = _label(fg)
        area_of = np.bincount(lab.ravel(), minlength=n)
    if n <= 2:
        return fg
    stats = area_of
    areas = area_of[1:]
    keep = {1 + int(areas.argmax())}
    if keep_box:
        x0, y0, x1, y1 = keep_box
        for j in np.unique(lab[y0:y1, x0:x1]):
            if j and stats[j] > areas.max() * 0.05:
                keep.add(int(j))
    for j in range(1, n if secondary else 1):  # big secondary blobs belong to the subject too (arms, wheels)
        if stats[j] > areas.max() * 0.35:
            keep.add(j)
    return np.isin(lab, list(keep))


def _mask_ok(fg: np.ndarray, face: Box | None) -> bool:
    if not fg.any():
        return False
    area = fg.mean()
    ys, xs = np.nonzero(fg)
    bw, bh = (xs.max() - xs.min() + 1) / fg.shape[1], (ys.max() - ys.min() + 1) / fg.shape[0]
    if not (0.03 <= area <= 0.62) or bw * bh > 0.93 or bw < 0.06 or bh < 0.12:
        return False
    # reject slivers / fragments (e.g. a spoiler edge instead of the car): the
    # subject must be reasonably compact and fill a fair share of its box
    aspect = (bw * fg.shape[1]) / max(1.0, bh * fg.shape[0])
    if not (0.25 <= aspect <= 3.2) or area / (bw * bh) < 0.3 or bh < 0.2:
        return False
    # a "subject" that fills ~all of its bounding box is a rectangle (an inset
    # video, a screen, a panel), not a person/object — a cut-out of it looks
    # like a pasted sticker, so fall back to full-bleed layouts instead
    if area / (bw * bh) > 0.82:
        return False
    if face:
        x0, y0, x1, y1 = face
        if fg[y0:y1, x0:x1].mean() < 0.45:
            return False
    return True


def subject_mask(img: Image.Image, face: tuple[int, int, int, int] | None) -> tuple[np.ndarray | None, Box | None, str]:
    """Foreground mask (float 0..1 at image res), its box and the method used."""
    W0, H0 = img.size
    sw = 360
    sc = sw / W0
    small = img.resize((sw, max(8, int(H0 * sc))), Image.BILINEAR)
    h, w = small.height, small.width
    fbox = None
    if face:
        x, y, fw, fh = face
        fbox = (int(x * sc), int(y * sc), int((x + fw) * sc), int((y + fh) * sc))
    sal = saliency_map(small, fbox)
    cv2 = _cv2()
    fg, method = None, "none"
    if cv2 is not None:
        try:
            gc = np.full((h, w), cv2.GC_BGD, np.uint8)
            if fbox:
                x0, y0, x1, y1 = fbox
                fw, fh = x1 - x0, y1 - y0
                rx0, rx1 = max(1, int(x0 - 1.4 * fw)), min(w - 1, int(x1 + 1.4 * fw))
                ry0, ry1 = max(1, int(y0 - 0.55 * fh)), h
                gc[ry0:ry1, rx0:rx1] = cv2.GC_PR_BGD
                sub = gc[ry0:ry1, rx0:rx1]
                sub[sal[ry0:ry1, rx0:rx1] > 0.45] = cv2.GC_PR_FGD
                gc[min(h - 1, y1):min(h, int(y1 + 2.5 * fh)), max(0, int(x0 - 0.1 * fw)):int(x1 + 0.1 * fw)] = cv2.GC_PR_FGD
                ix, iy = int(fw * 0.22), int(fh * 0.2)
                gc[y0 + iy:y1 - iy, x0 + ix:x1 - ix] = cv2.GC_FGD
            else:
                blob = _largest_component(sal > 0.5, secondary=False)
                if not blob.any():
                    raise ValueError("no salient blob")
                ys, xs = np.nonzero(blob)
                bx0, bx1, by0, by1 = xs.min(), xs.max(), ys.min(), ys.max()
                px, py = int((bx1 - bx0) * 0.45) + 3, int((by1 - by0) * 0.15) + 3
                rx0, rx1, ry0 = max(1, bx0 - px), min(w - 1, bx1 + px), max(1, by0 - py)
                # people and objects usually continue below the most salient part (torso, wheels)
                ry1 = h if by1 > h * 0.45 else min(h, by1 + int((by1 - by0) * 0.8))
                gc[ry0:ry1, rx0:rx1] = cv2.GC_PR_BGD
                region = gc[ry0:ry1, rx0:rx1]
                region[sal[ry0:ry1, rx0:rx1] > 0.42] = cv2.GC_PR_FGD
                region[sal[ry0:ry1, rx0:rx1] > 0.82] = cv2.GC_FGD
            gc[:2, :] = cv2.GC_BGD
            bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
            bgr = np.ascontiguousarray(np.asarray(small)[..., ::-1])
            cv2.grabCut(bgr, gc, None, bgd, fgd, 6, cv2.GC_INIT_WITH_MASK)
            cand = (gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN, k).astype(bool)
            cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_CLOSE, k, iterations=2).astype(bool)
            cand = _largest_component(cand, fbox)
            if _mask_ok(cand, fbox):
                fg, method = cand.astype(np.float32), "grabcut_face" if fbox else "grabcut_saliency"
        except Exception:
            fg = None
    if fg is None:
        cand = _largest_component(sal > max(0.45, float(sal.mean() + 0.6 * sal.std())), fbox)
        if _mask_ok(cand, fbox):
            # feathered saliency mask
            grow = np.asarray(Image.fromarray((cand * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(9))
                              .filter(ImageFilter.GaussianBlur(4)), dtype=np.float32) / 255.0
            soft = np.clip((sal - 0.3) / 0.35, 0, 1) * grow
            fg, method = np.clip(soft * 1.4, 0, 1).astype(np.float32), "saliency"
    if fg is None:
        return None, None, "none"
    m = Image.fromarray((fg * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.8))
    full = np.asarray(m.resize((W0, H0), Image.BILINEAR), dtype=np.float32) / 255.0
    full = np.clip((full - 0.5) * 2.2 + 0.5, 0, 1)
    ys, xs = np.nonzero(full > 0.5)
    if not len(xs):
        return None, None, "none"
    return full, (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1), method


def kmeans_palette(img: Image.Image, k: int = 5) -> list[tuple[RGB, float]]:
    a = np.asarray(img.resize((96, 54), Image.BILINEAR), dtype=np.float32).reshape(-1, 3)
    lum = a @ np.array([0.299, 0.587, 0.114], np.float32)
    order = np.argsort(lum)
    cents = a[order[((np.arange(k) + 0.5) / k * len(a)).astype(int)]].copy()
    lab = np.zeros(len(a), int)
    for _ in range(12):
        lab = ((a[:, None] - cents[None]) ** 2).sum(-1).argmin(1)
        for j in range(k):
            if (lab == j).any():
                cents[j] = a[lab == j].mean(0)
    counts = np.bincount(lab, minlength=k) / len(a)
    return [(tuple(int(v) for v in cents[j]), float(counts[j])) for j in np.argsort(-counts) if counts[j] > 0]  # type: ignore


def analyse(fr: Frame) -> Frame:
    if fr.analysed:
        return fr
    fr.palette = kmeans_palette(fr.image)
    try:
        fr.mask, fr.subject_box, fr.mask_method = subject_mask(fr.image, fr.face)
    except Exception:
        fr.mask, fr.subject_box, fr.mask_method = None, None, "none"
    if fr.subject_box is None:
        cx, cy = subject_center(fr)
        iw, ih = fr.image.size
        if fr.face:
            x, y, w, h = fr.face
            fr.subject_box = (max(0, int(x - w)), max(0, int(y - 0.4 * h)), min(iw, int(x + 2 * w)), ih)
        else:
            fr.subject_box = (int(iw * max(0, cx - 0.2)), int(ih * max(0, cy - 0.3)),
                              int(iw * min(1, cx + 0.2)), int(ih * min(1, cy + 0.3)))
    fr.analysed = True
    return fr


def subject_center(fr: Frame) -> tuple[float, float]:
    if fr.face:
        x, y, w, h = fr.face
        return (x + w / 2) / fr.image.width, (y + h / 2) / fr.image.height
    if fr.subject_box:
        x0, y0, x1, y1 = fr.subject_box
        return (x0 + x1) / 2 / fr.image.width, (y0 + 0.4 * (y1 - y0)) / fr.image.height
    g = np.asarray(fr.image.convert("L").resize((64, 36)), dtype=np.float32)
    lap = np.abs(-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:])
    ys, xs = np.indices(lap.shape)
    tot = lap.sum() or 1.0
    return float((xs * lap).sum() / tot / lap.shape[1]), float((ys * lap).sum() / tot / lap.shape[0])


def _anchor(fr: Frame) -> tuple[float, float]:
    """Point (image px) that should land on a thirds line: the eyes, or the subject's upper body."""
    if fr.face:
        x, y, w, h = fr.face
        return x + w / 2, y + h * 0.45
    x0, y0, x1, y1 = fr.subject_box or (0, 0, fr.image.width, fr.image.height)
    return (x0 + x1) / 2, y0 + (y1 - y0) * 0.42


# ── colour helpers ──────────────────────────────────────────────────────────

def _rgb(hex_color: str | None, default: str = "#FFD400") -> RGB:
    c = (hex_color or default).lstrip("#")
    if len(c) == 3:
        c = "".join(ch * 2 for ch in c)
    try:
        return int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)
    except ValueError:
        return 255, 212, 0


def _luma(rgb) -> float:
    def ch(v: float) -> float:
        v /= 255
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
    r, g, b = rgb[:3]
    return 0.2126 * ch(r) + 0.7152 * ch(g) + 0.0722 * ch(b)


def contrast_ratio(a, b) -> float:
    la, lb = sorted((_luma(a), _luma(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def _hsv(rgb) -> tuple[float, float, float]:
    return colorsys.rgb_to_hsv(*(v / 255 for v in rgb[:3]))


def _from_hsv(h: float, s: float, v: float) -> RGB:
    return tuple(int(round(c * 255)) for c in colorsys.hsv_to_rgb(h % 1.0, min(1, max(0, s)), min(1, max(0, v))))  # type: ignore


def _mix(a, b, t: float) -> RGB:
    return tuple(int(round(a[i] * (1 - t) + b[i] * t)) for i in range(3))  # type: ignore


def ensure_contrast(fg: RGB, bg: RGB, target: float = MIN_CONTRAST) -> RGB:
    if contrast_ratio(fg, bg) >= target:
        return fg
    toward = (255, 255, 255) if _luma(bg) < 0.25 else (10, 10, 10)
    for t in np.linspace(0.1, 1.0, 10):
        c = _mix(fg, toward, float(t))
        if contrast_ratio(c, bg) >= target:
            return c
    return toward


def complementary_accent(palette: list[tuple[RGB, float]]) -> RGB:
    best, score = None, 0.0
    for rgb, frac in palette:
        h, s, v = _hsv(rgb)
        sc = s * v * frac ** 0.35
        if s > 0.18 and v > 0.18 and sc > score:
            best, score = (h, s, v), sc
    if best is None:
        return 255, 212, 0
    h = (best[0] + 0.5) % 1.0
    if 0.58 < h < 0.80:   # deep blues/violets read poorly on dark grades: lift toward cyan/magenta
        h = 0.53 if h < 0.69 else 0.88
    acc = _from_hsv(h, 0.88, 1.0)
    while _luma(acc) < 0.3:
        acc = _mix(acc, (255, 255, 255), 0.15)
    return acc


# ── image ops ───────────────────────────────────────────────────────────────

_LUMA = np.array([0.299, 0.587, 0.114], np.float32)


def _arr(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0


def _img(a: np.ndarray) -> Image.Image:
    return Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8))


def skin_mask(a: np.ndarray) -> np.ndarray:
    r, g, b = a[..., 0] * 255, a[..., 1] * 255, a[..., 2] * 255
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cr = (r - y) * 0.713 + 128
    cb = (b - y) * 0.564 + 128
    m = ((cr > 135) & (cr < 175) & (cb > 80) & (cb < 128) & (y > 50)).astype(np.uint8) * 255
    return np.asarray(Image.fromarray(m).filter(ImageFilter.GaussianBlur(3)), dtype=np.float32)[..., None] / 255.0


def grade_natural(img: Image.Image, sat: float = 1.12, con: float = 1.08) -> Image.Image:
    a = _arr(img)
    skin = skin_mask(a)
    g = _arr(ImageEnhance.Color(ImageEnhance.Contrast(img).enhance(con)).enhance(sat))
    g = g + (g - g ** 2) * 0.12  # gentle lift in the mids
    natural = a * 0.45 + g * 0.55
    return _img(g * (1 - 0.6 * skin) + natural * 0.6 * skin)


def teal_orange(img: Image.Image, amount: float = 0.7) -> Image.Image:
    a = _arr(img)
    skin = skin_mask(a)
    lum = (a @ _LUMA)[..., None]
    shadows = np.clip(1 - lum * 1.8, 0, 1)
    highs = np.clip(lum * 1.8 - 0.8, 0, 1)
    g = a.copy()
    g[..., 0:1] += amount * (0.10 * highs - 0.07 * shadows)
    g[..., 1:2] += amount * (0.03 * highs + 0.03 * shadows)
    g[..., 2:3] += amount * (-0.08 * highs + 0.09 * shadows)
    g = (g - 0.5) * (1 + 0.18 * amount) + 0.5
    gl = (g @ _LUMA)[..., None]
    g = gl + (g - gl) * 0.9
    warm = a * np.array([1.03, 1.0, 0.96], np.float32)
    return _img(g * (1 - 0.75 * skin) + warm * 0.75 * skin)


def duotone(img: Image.Image, dark: RGB, light: RGB) -> Image.Image:
    a = _arr(img)
    lum = np.clip((a @ _LUMA)[..., None], 0, 1)
    d, l_ = np.array(dark, np.float32) / 255, np.array(light, np.float32) / 255
    return _img(d + (l_ - d) * lum)


def vignette(img: Image.Image, strength: float, roundness: float = 0.5) -> Image.Image:
    W, H = img.size
    ys, xs = np.ogrid[:H, :W]
    d = np.sqrt(((xs - W / 2) / (W / 2)) ** 2 + ((ys - H / 2) / (H / 2)) ** 2)
    mask = np.clip(1 - strength * np.clip(d - roundness, 0, None) / (1.42 - roundness), 0, 1) ** 1.4
    return _img(_arr(img) * mask[..., None].astype(np.float32))


def grain(img: Image.Image, amount: float = 0.025, seed: int = 7) -> Image.Image:
    a = _arr(img)
    n = np.random.default_rng(seed).normal(0, amount, a.shape[:2]).astype(np.float32)[..., None]
    lum = (a @ _LUMA)[..., None]
    return _img(a + n * (0.6 + 0.4 * (1 - np.abs(lum - 0.5) * 2)))


def radial_light(img: Image.Image, cx: float, cy: float, radius: float, color: RGB, strength: float) -> Image.Image:
    W, H = img.size
    ys, xs = np.ogrid[:H, :W]
    d = np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2) / max(1.0, radius)
    m = (np.clip(1 - d, 0, 1) ** 2 * strength)[..., None].astype(np.float32)
    a = _arr(img)
    c = np.array(color, np.float32) / 255
    return _img(1 - (1 - a) * (1 - c * m))  # screen


def linear_gradient(W: int, H: int, stops: list[tuple[float, float]], axis: str = "y") -> Image.Image:
    """Alpha ramp (L image) through (position 0..1, alpha 0..1) stops."""
    n = H if axis == "y" else W
    pos = np.linspace(0, 1, n)
    xs, vs = zip(*stops)
    ramp = (np.interp(pos, xs, vs) * 255).astype(np.uint8)
    arr = np.repeat(ramp[:, None], W, 1) if axis == "y" else np.repeat(ramp[None, :], H, 0)
    return Image.fromarray(np.ascontiguousarray(arr))


def overlay_color(img: Image.Image, color: RGB, alpha: Image.Image) -> Image.Image:
    return Image.composite(Image.new("RGB", img.size, tuple(color)), img.convert("RGB"), alpha)


def cover(img: Image.Image, W: int, H: int, cx: float = 0.5, cy: float = 0.45) -> Image.Image:
    s = max(W / img.width, H / img.height)
    rw, rh = int(img.width * s + 0.5), int(img.height * s + 0.5)
    im = img.resize((rw, rh), Image.LANCZOS)
    x = int(min(max(cx * rw - W / 2, 0), rw - W))
    y = int(min(max(cy * rh - H / 2, 0), rh - H))
    return im.crop((x, y, x + W, y + H))


@dataclass
class Xf:
    s: float
    ox: float
    oy: float

    def pt(self, x: float, y: float) -> tuple[float, float]:
        return x * self.s + self.ox, y * self.s + self.oy

    def box(self, b: Box) -> Box:
        x0, y0 = self.pt(b[0], b[1])
        x1, y1 = self.pt(b[2], b[3])
        return int(x0), int(y0), int(x1), int(y1)


def transform_for(fr: Frame, rect: Box, target: tuple[float, float], *, subj_h: float | None = None,
                  subj_w: float | None = None, cover_rect: bool = True, zoom: float = 1.0, max_zoom: float = 1.7) -> Xf:
    """Scale/offset that puts the subject anchor on `target` (canvas px); optionally keep `rect` covered."""
    iw, ih = fr.image.size
    x0, y0, x1, y1 = rect
    s_cov = max((x1 - x0) / iw, (y1 - y0) / ih)
    bx0, by0, bx1, by1 = fr.subject_box or (0, 0, iw, ih)
    s = s_cov * zoom
    if subj_h:
        s = subj_h / max(1, by1 - by0)
    if subj_w:
        s = min(s, subj_w / max(1, bx1 - bx0))
    if cover_rect:
        s = min(max(s, s_cov), s_cov * max_zoom)
    s = min(s, 4.0 * max(1.0, s_cov))
    ax, ay = _anchor(fr)
    ox, oy = target[0] - ax * s, target[1] - ay * s
    if cover_rect:
        ox = min(max(ox, x1 - iw * s), x0)
        oy = min(max(oy, y1 - ih * s), y0)
    else:
        if by1 >= ih * 0.97:             # subject cut by the frame bottom: keep that edge off-canvas
            oy = max(oy, y1 - ih * s)
        if bx0 <= iw * 0.03:
            ox = min(ox, x0)
        if bx1 >= iw * 0.97:
            ox = max(ox, x1 - iw * s)
    return Xf(s, ox, oy)


def warp(img: Image.Image, xf: Xf, W: int, H: int, mode: str = "RGBA") -> Image.Image:
    """Scale + paste onto a W×H transparent canvas (alpha = coverage)."""
    iw, ih = img.size
    sx0, sy0 = max(0.0, -xf.ox / xf.s), max(0.0, -xf.oy / xf.s)
    sx1, sy1 = min(iw, (W - xf.ox) / xf.s), min(ih, (H - xf.oy) / xf.s)
    out = Image.new(mode, (W, H), (0, 0, 0, 0) if mode == "RGBA" else 0)
    if sx1 <= sx0 or sy1 <= sy0:
        return out
    ix0, iy0 = int(math.floor(sx0)), int(math.floor(sy0))
    ix1, iy1 = int(math.ceil(sx1)), int(math.ceil(sy1))
    crop = img.crop((ix0, iy0, ix1, iy1))
    tw, th = max(1, int(round((ix1 - ix0) * xf.s))), max(1, int(round((iy1 - iy0) * xf.s)))
    crop = crop.resize((tw, th), Image.LANCZOS if mode != "L" else Image.BILINEAR)
    if mode == "RGBA" and crop.mode != "RGBA":
        crop = crop.convert("RGBA")
    out.paste(crop, (int(round(ix0 * xf.s + xf.ox)), int(round(iy0 * xf.s + xf.oy))))
    return out


def _mask_img(fr: Frame) -> Image.Image:
    if fr.mask is None:
        return Image.new("L", fr.image.size, 0)
    return Image.fromarray((fr.mask * 255).astype(np.uint8))


def composite_cutout(base: Image.Image, subject: Image.Image, alpha: Image.Image, *, glow: RGB | None,
                     stroke: RGB | None, shadow: bool, unit: float) -> Image.Image:
    """Subject over base with drop shadow, outer glow and an outline that follow the mask."""
    alpha = alpha.filter(ImageFilter.GaussianBlur(max(0.8, unit * 0.12)))  # soft edge
    out = base.convert("RGB")
    if shadow:
        sh = alpha.filter(ImageFilter.GaussianBlur(unit * 1.6))
        sh = ImageChops.offset(sh, int(unit * 0.9), int(unit * 1.2)).point(lambda v: int(v * 0.65))
        out = overlay_color(out, (0, 0, 0), sh)
    if glow:
        g = alpha.filter(ImageFilter.GaussianBlur(unit * 2.6)).point(lambda v: min(255, int(v * 1.5)))
        out = overlay_color(out, glow, g.point(lambda v: int(v * 0.85)))
    if stroke:
        dil = alpha.filter(ImageFilter.GaussianBlur(unit * 0.45)).point(lambda v: 255 if v > 18 else int(v * 14))
        out = overlay_color(out, stroke, dil)
    return Image.composite(subject.convert("RGB"), out, alpha)


# ── typography ──────────────────────────────────────────────────────────────

@dataclass
class TStyle:
    kind: str = "display"
    fill: RGB = (255, 255, 255)
    fill2: RGB | None = None        # two-tone: lower half of each line
    stroke: float = 0.0             # em
    stroke_fill: RGB = (0, 0, 0)
    long_shadow: float = 0.0        # em
    soft_shadow: float = 0.0        # em (blur radius)
    shadow_fill: RGB = (0, 0, 0)
    shadow_alpha: float = 0.6
    highlight: str | None = None    # pill | color
    accent: RGB = (255, 212, 0)
    accent_ink: RGB = (17, 17, 17)
    key_kind: str | None = None
    tracking: float = 0.0           # em between letters
    leading: float = 0.1            # em gap between lines
    caps: bool = True               # cap-height metrics (all-caps settings)
    align: str = "left"


@dataclass
class Block:
    img: Image.Image                 # RGBA
    fill: list                       # L masks: glyph fills per colour group (contrast measurement)
    size: int
    lines: list[str]


def _word_w(font, word: str, size: int, tracking: float) -> float:
    if tracking <= 0 or len(word) < 2:
        return font.getlength(word)
    return sum(font.getlength(ch) for ch in word) + tracking * size * (len(word) - 1)


def _metrics(font, caps: bool) -> tuple[int, int]:
    """(top offset of ink relative to draw origin, line height)."""
    b = font.getbbox("H" if caps else "Hgjy")
    return b[1], b[3] - b[1]


def _draw_word(d: ImageDraw.ImageDraw, x: float, y: float, word: str, font, size: int, tracking: float,
               stroke: int = 0, fill: int = 255) -> None:
    if tracking <= 0 or len(word) < 2:
        d.text((x, y), word, font=font, fill=fill, stroke_width=stroke, stroke_fill=fill)
        return
    for ch in word:
        d.text((x, y), ch, font=font, fill=fill, stroke_width=stroke, stroke_fill=fill)
        x += font.getlength(ch) + tracking * size


def _over(dst: np.ndarray, rgb, a: np.ndarray) -> None:
    a = a[..., None]
    col = rgb if isinstance(rgb, np.ndarray) else np.asarray(rgb, np.float32) / 255
    dst[..., :3] = col * a + dst[..., :3] * (1 - a)
    dst[..., 3:] = a + dst[..., 3:] * (1 - a)


def render_lines(lines: list[str], size: int, st: TStyle, key: tuple[int, int] | None = None) -> Block:
    font = load_font(st.kind, size)
    kfont = load_font(st.key_kind, size) if st.key_kind else font
    sw = int(round(st.stroke * size))
    space = font.getlength(" ") * (0.8 if st.tracking <= 0 else 1.0) + st.tracking * size
    _, lh = _metrics(font, st.caps)
    gap = st.leading * size
    words = [ln.split(" ") for ln in lines]
    fonts = [[kfont if key == (li, wi) else font for wi in range(len(ws))] for li, ws in enumerate(words)]
    pill_px, pill_py = (0.16 * size, 0.09 * size) if st.highlight == "pill" else (0, 0)
    kpad = pill_px * 1.15  # the pill gets its own breathing room inside the line
    widths = [[_word_w(fonts[li][wi], w, size, st.tracking) + (2 * kpad if key == (li, wi) else 0)
               for wi, w in enumerate(ws)] for li, ws in enumerate(words)]
    lws = [sum(ws) + space * (len(ws) - 1) for ws in widths]
    pad = int(sw + (st.long_shadow + st.soft_shadow * 2.5) * size + pill_px + 0.15 * size) + 4
    max_w = max(lws) + 2 * pill_px
    Wb = int(max_w + 2 * pad)
    Hb = int(len(lines) * lh + (len(lines) - 1) * gap + 2 * pad + (0 if st.caps else 0.1 * size))
    fillm, keym, strokem, pillm = (Image.new("L", (Wb, Hb), 0) for _ in range(4))
    df, dk, ds, dp = (ImageDraw.Draw(m) for m in (fillm, keym, strokem, pillm))
    line_tops = []
    for li, ws in enumerate(words):
        lw = lws[li]
        inner = max_w - 2 * pill_px
        x = pad + pill_px + ((inner - lw) / 2 if st.align == "center" else (inner - lw if st.align == "right" else 0))
        yt = pad + li * (lh + gap)
        line_tops.append(yt)
        for wi, w in enumerate(ws):
            f = fonts[li][wi]
            y = yt - _metrics(f, st.caps)[0]
            ww = widths[li][wi]
            if key == (li, wi) and st.highlight == "pill":
                dp.rounded_rectangle((x + kpad - pill_px, yt - pill_py, x + ww - kpad + pill_px, yt + lh + pill_py),
                                     radius=int(size * 0.1), fill=255)
                _draw_word(dk, x + kpad, y, w, f, size, st.tracking)
            elif key == (li, wi) and st.highlight == "color":
                _draw_word(dk, x, y, w, f, size, st.tracking)
                if sw:
                    _draw_word(ds, x, y, w, f, size, st.tracking, stroke=sw)
            else:
                _draw_word(df, x, y, w, f, size, st.tracking)
                if sw:
                    _draw_word(ds, x, y, w, f, size, st.tracking, stroke=sw)
            x += ww + space
    F, K, S, P = (np.asarray(m, np.float32) / 255 for m in (fillm, keym, strokem, pillm))
    shape = np.maximum.reduce([F, K, S, P])
    out = np.zeros((Hb, Wb, 4), np.float32)
    if st.long_shadow > 0:
        L = max(2, int(st.long_shadow * size))
        acc = shape.copy()
        for k in range(1, L + 1):
            fade = 1 - 0.55 * k / L
            acc[k:, k:] = np.maximum(acc[k:, k:], shape[:-k, :-k] * fade)
        acc = np.asarray(Image.fromarray((acc * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2)),
                         np.float32) / 255
        _over(out, st.shadow_fill, acc * st.shadow_alpha)
    if st.soft_shadow > 0:
        r = st.soft_shadow * size
        soft = Image.fromarray((shape * 255).astype(np.uint8))
        soft = ImageChops.offset(soft, int(r * 0.3), int(r * 0.6)).filter(ImageFilter.GaussianBlur(r))
        _over(out, st.shadow_fill, np.asarray(soft, np.float32) / 255 * min(1.0, st.shadow_alpha + 0.1))
    if P.any():
        _over(out, st.accent, P)
    if sw:
        _over(out, st.stroke_fill, S)
    rows = np.arange(Hb, dtype=np.float32)
    t = np.zeros(Hb, np.float32)
    for yt in line_tops:
        sel = (rows >= yt - sw) & (rows <= yt + lh + sw)
        t[sel] = np.clip((rows[sel] - yt) / max(1, lh), 0, 1)

    def grad(c1, c2) -> np.ndarray:
        a1 = np.asarray(c1, np.float32) / 255
        a2 = np.asarray(c2 if c2 else c1, np.float32) / 255
        tt = np.clip((t - 0.5) / 0.12, 0, 1)[:, None, None]  # crisp two-tone split at the mid-line
        return np.broadcast_to(a1 + (a2 - a1) * tt, (Hb, Wb, 3))
    if F.any():
        _over(out, grad(st.fill, st.fill2), F)
    if K.any():
        if st.highlight == "pill":
            _over(out, st.accent_ink, K)
        else:
            _over(out, grad(st.accent, _mix(st.accent, (0, 0, 0), 0.12)), K)
    img = Image.fromarray((np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8), "RGBA")
    fills = [Image.fromarray((m * 255).astype(np.uint8)) for m in (F, K) if m.any()]
    return _crop_block(Block(img, fills, size, lines))


def _crop_block(b: Block) -> Block:
    bb = b.img.getchannel("A").getbbox()
    if not bb:
        return b
    return Block(b.img.crop(bb), [f.crop(bb) for f in b.fill], b.size, b.lines)


def _best_breaks(widths: list[float], space: float, n: int) -> tuple[list[tuple[int, int]], float]:
    m = len(widths)
    best, best_cost = [(0, m)], float("inf")
    for cuts in itertools.combinations(range(1, m), n - 1):
        idx = (0, *cuts, m)
        segs = [(idx[i], idx[i + 1]) for i in range(n)]
        lw = [sum(widths[a:b]) + space * (b - a - 1) for a, b in segs]
        cost = max(lw) + 0.15 * (max(lw) - min(lw))  # balanced rag, no orphans
        if cost < best_cost:
            best, best_cost = segs, cost
    lw = [sum(widths[a:b]) + space * (b - a - 1) for a, b in best]
    return best, max(lw)


def fit_lines(text: str, st: TStyle, box_w: float, box_h: float, max_size: int, min_size: int = 14,
              max_lines: int = 3, key_word: int | None = None) -> tuple[int, list[str], tuple[int, int] | None]:
    words = [w for w in text.split(" ") if w]
    if not words:
        return min_size, [" "], None
    size = max(min_size, int(max_size))
    while True:
        font = load_font(st.kind, size)
        kfont = load_font(st.key_kind, size) if st.key_kind else font
        kp = 2 * 0.184 * size if st.highlight == "pill" else 0
        ws = [_word_w(kfont if i == key_word else font, w, size, st.tracking) + (kp if i == key_word else 0)
              for i, w in enumerate(words)]
        space = font.getlength(" ") * (0.8 if st.tracking <= 0 else 1.0) + st.tracking * size
        _, lh = _metrics(font, st.caps)
        extra = 2 * (st.stroke * size + (0.16 * size if st.highlight == "pill" else 0)) + st.long_shadow * size
        for n in range(1, min(max_lines, len(words)) + 1):
            segs, mw = _best_breaks(ws, space, n)
            h = n * lh + (n - 1) * st.leading * size + st.long_shadow * size
            if mw + extra <= box_w and h <= box_h:
                return size, _lines(words, segs), _key_pos(segs, key_word)
        if size <= min_size:
            segs, _ = _best_breaks(ws, space, min(max_lines, len(words)))
            return size, _lines(words, segs), _key_pos(segs, key_word)
        size = max(min_size, int(size * 0.94))


def _lines(words, segs) -> list[str]:
    return [" ".join(words[a:b]) for a, b in segs]


def _key_pos(segs, key_word):
    if key_word is None:
        return None
    for li, (a, b) in enumerate(segs):
        if a <= key_word < b:
            return li, key_word - a
    return None


_STOP = {"THE", "A", "AN", "AND", "OR", "OF", "TO", "IN", "ON", "FOR", "WITH", "IS", "IT", "MY", "YOUR", "THIS",
         "THAT", "I", "YOU", "WE", "AT", "BY", "HOW", "WHY", "WHAT", "ARE", "BE"}


def _key_index(words: list[str]) -> int | None:
    if not words:
        return None
    scored = [(len(re.sub(r"\W", "", w)) + (6 if re.search(r"\d", w) else 0) + (3 if w.endswith("!") else 0)
               - (8 if w.upper().strip("!?.,") in _STOP else 0) + i * 0.3, i) for i, w in enumerate(words)]
    return max(scored)[1]


def split_headline(text: str, allow_two: bool = True) -> tuple[str | None, str, bool]:
    """(kicker, punch, kicker_below): the 2-3 strongest contiguous words become the punch line."""
    words = [w for w in text.split() if w]
    n = len(words)
    if n <= 1 or (n == 2 and not allow_two):
        return None, " ".join(words), False
    if n == 2:
        return words[0], words[1], False
    if n == 3:
        k = _key_index(words)
        if k == 0:
            return words[2], " ".join(words[:2]), True
        return words[0], " ".join(words[1:]), False
    take = 2 if len("".join(words[-2:])) >= 8 else 3
    start = n - take
    k = _key_index(words)
    if k is not None and k < start:
        start = k
    end = min(n, start + take)
    before, after = words[:start], words[end:]
    punch = words[start:end]
    if before and after:   # keep reading order: fold the tail into the punch
        punch, after = words[start:], []
    kicker = " ".join(before or after) or None
    return kicker, " ".join(punch), bool(after) and not before


@dataclass
class Group:
    img: Image.Image      # RGBA
    fill: list            # L masks
    size: int


def build_group(punch: str, kicker: str | None, region_w: int, region_h: int, pst: TStyle, kst: TStyle | None, *,
                max_size: int, min_size: int, max_lines: int = 3, kicker_ratio: float = 0.34, kicker_min: int = 16,
                kicker_chip: RGB | None = None, kicker_rule: str | None = None, rule_color: RGB | None = None,
                kicker_below: bool = False, gap_em: float = 0.22, rotate: float = 0.0) -> Group:
    words = punch.split()
    key = _key_index(words) if (pst.highlight or pst.key_kind) and len(words) > 1 else None
    size = max_size
    g = None
    for _ in range(14):
        kh_est = (max(kicker_min, size * kicker_ratio) * 1.9 + size * gap_em) if kicker else 0
        sz, lines, kpos = fit_lines(punch, pst, region_w * 0.97, max(10, region_h - kh_est), size, min_size, max_lines, key)
        parts = [render_lines(lines, sz, pst, kpos)]
        if kicker and kst:
            ksz = int(max(kicker_min, sz * kicker_ratio))
            kw = region_w * 0.9 - (ksz * 4.5 if kicker_rule else ksz * 1.2)
            kmin = max(10, int(ksz * 0.72))
            ksz2, klines, _ = fit_lines(kicker, kst, kw, ksz * 1.3, ksz, kmin, 1)   # one line if it can
            if _word_w(load_font(kst.kind, ksz2), kicker, ksz2, kst.tracking) > kw:
                ksz2, klines, _ = fit_lines(kicker, kst, kw, ksz * 2.6, ksz, kmin, 2)
            kb = _decorate_kicker(render_lines(klines, ksz2, kst), kicker_chip, kicker_rule, rule_color or kst.fill, ksz2)
            parts = parts + [kb] if kicker_below else [kb] + parts
        g = _stack(parts, pst.align, int(sz * gap_em))
        if rotate:
            g = Group(g.img.rotate(rotate, Image.BICUBIC, expand=True),
                      [f.rotate(rotate, Image.BICUBIC, expand=True) for f in g.fill], g.size)
        if (g.img.width <= region_w and g.img.height <= region_h) or size <= min_size:
            return g
        size = max(min_size, int(size * min(0.95, (region_w / g.img.width) ** 0.6, (region_h / g.img.height) ** 0.6)))
    return g  # type: ignore[return-value]


def _decorate_kicker(kb: Block, chip: RGB | None, rule: str | None, rule_color: RGB, size: int) -> Block:
    img, fill = kb.img, kb.fill
    if chip:
        px, py = int(size * 0.55), int(size * 0.4)
        W, H = img.width + 2 * px, img.height + 2 * py
        base = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ImageDraw.Draw(base).rounded_rectangle((0, 0, W - 1, H - 1), radius=min(H // 2, int(size * 0.5)), fill=(*chip, 255))
        base.alpha_composite(img, (px, py))
        fill = [_shift(f, W, H, px, py) for f in fill]
        img = base
    if rule in ("left", "sides"):
        rl, th, gp = int(size * 1.8), max(2, size // 10), int(size * 0.55)
        n = 2 if rule == "sides" else 1
        W = img.width + n * (rl + gp)
        base = Image.new("RGBA", (W, img.height), (0, 0, 0, 0))
        d = ImageDraw.Draw(base)
        cy = img.height // 2
        d.rectangle((0, cy - th // 2, rl, cy - th // 2 + th), fill=(*rule_color, 255))
        if n == 2:
            d.rectangle((W - rl, cy - th // 2, W, cy - th // 2 + th), fill=(*rule_color, 255))
        base.alpha_composite(img, (rl + gp, 0))
        fill = [_shift(f, W, img.height, rl + gp, 0) for f in fill]
        img = base
    return Block(img, fill, kb.size, kb.lines)


def _stack(parts: list[Block], align: str, gap: int) -> Group:
    W = max(p.img.width for p in parts)
    H = sum(p.img.height for p in parts) + gap * (len(parts) - 1)
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    fill: list[Image.Image] = []
    y = 0
    for p in parts:
        x = (W - p.img.width) // 2 if align == "center" else (W - p.img.width if align == "right" else 0)
        img.alpha_composite(p.img, (x, y))
        fill += [_shift(f, W, H, x, y) for f in p.fill]
        y += p.img.height + gap
    return Group(img, fill, parts[0].size)


def _shift(m: Image.Image, W: int, H: int, x: int, y: int) -> Image.Image:
    out = Image.new("L", (W, H), 0)
    out.paste(m, (x, y))
    return out


def place_group(g: Group, region: Box, halign: str = "left", valign: str = "center") -> tuple[int, int]:
    x0, y0, x1, y1 = region
    x = x0 if halign == "left" else (x1 - g.img.width if halign == "right" else (x0 + x1 - g.img.width) // 2)
    y = y0 if valign == "top" else (y1 - g.img.height if valign == "bottom" else (y0 + y1 - g.img.height) // 2)
    return int(x), int(y)


def glyph_contrast(img: Image.Image, fills, pos: tuple[int, int]) -> float:
    """WCAG contrast between rendered glyph fills and the pixels immediately around them (worst quartile).
    Each fill mask (plain words, highlighted word, kicker) is judged separately; the worst one counts."""
    if not isinstance(fills, (list, tuple)):
        fills = [fills]
    vals = [_glyph_contrast1(img, f, pos) for f in fills]
    return min(vals) if vals else 21.0


def _glyph_contrast1(img: Image.Image, fill: Image.Image, pos: tuple[int, int]) -> float:
    x, y = pos
    pad = 6
    box = (max(0, x - pad), max(0, y - pad), min(img.width, x + fill.width + pad), min(img.height, y + fill.height + pad))
    if box[2] <= box[0] or box[3] <= box[1]:
        return 21.0
    m = Image.new("L", (box[2] - box[0], box[3] - box[1]), 0)
    m.paste(fill, (x - box[0], y - box[1]))
    ring = m.filter(ImageFilter.MaxFilter(7))
    a = np.asarray(img.convert("RGB").crop(box), np.float32)
    lum = a @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    mm = np.asarray(m)
    fm = mm > 160
    rm = (np.asarray(ring) > 40) & (mm < 20)
    if fm.sum() < 20 or rm.sum() < 20:
        return 21.0
    fl = float(np.median(lum[fm]))
    ring_vals = lum[rm]
    rl = float(np.percentile(ring_vals, 75 if fl > np.median(ring_vals) else 25))
    return round(contrast_ratio((fl,) * 3, (rl,) * 3), 2)


# ── design ──────────────────────────────────────────────────────────────────

@dataclass
class ThumbSpec:
    style: str
    headline: str
    accent: str | None = None
    panel: str = "#111111"
    position: str = "auto"      # auto | left | right | top | bottom | center  (where the text goes)
    uppercase: bool = True
    fmt: str = "youtube"
    treatment: str | None = None
    index: int = 0


@dataclass
class Ctx:
    W: int
    H: int
    fr: Frame
    spec: ThumbSpec
    accent: RGB
    text: str
    raw: str
    portrait: bool
    square: bool
    safe: Box
    text_left: bool
    unit: float
    dark: RGB
    mid: RGB


def _safe_box(W: int, H: int, fmt: str) -> Box:
    if fmt == "vertical":
        return int(W * 0.07), int(H * 0.08), int(W * 0.93), int(H * 0.80)  # Shorts UI covers the bottom
    if fmt == "square":
        return int(W * 0.065), int(H * 0.065), int(W * 0.935), int(H * 0.935)
    return int(W * 0.055), int(H * 0.075), int(W * 0.945), int(H * 0.925)


def _ts_zone(W: int, H: int) -> Box:
    return int(W * (1 - TIMESTAMP_ZONE[0])), int(H * (1 - TIMESTAMP_ZONE[1])), W, H


def _overlap(a: Box, b: Box) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(0, w) * max(0, h)


def _inside(b: Box, safe: Box) -> bool:
    return b[0] >= safe[0] - 1 and b[1] >= safe[1] - 1 and b[2] <= safe[2] + 1 and b[3] <= safe[3] + 1


def _forbid(c: Ctx, xf: Xf) -> Box | None:
    """Box text must not cover: the face (padded); else the subject's box, or for a subject cut by the
    frame bottom (a person's torso), its upper part where the head is."""
    fr = c.fr
    if fr.face:
        x, y, w, h = fr.face
        return xf.box((int(x - 0.25 * w), int(y - 0.3 * h), int(x + 1.25 * w), int(y + 1.25 * h)))
    if fr.subject_box:
        x0, y0, x1, y1 = fr.subject_box
        if y1 >= fr.image.height * 0.97 and fr.mask is not None:
            top = y0 + int((y1 - y0) * 0.6)
            cols = np.nonzero(fr.mask[y0:top].max(axis=0) > 0.5)[0]
            if len(cols):
                x0, x1 = int(cols.min()), int(cols.max()) + 1
            return xf.box((x0, y0, x1, top))
        return xf.box(fr.subject_box)
    return None


class Canvas:
    """Holds the composition and places text groups under the layout checks."""

    def __init__(self, c: Ctx, img: Image.Image, forbid: list[Box | None]):
        self.c, self.img = c, img.convert("RGB")
        self.forbid = [f for f in forbid if f]
        self.boxes: list[Box] = []
        self.ratios: list[float] = []
        self.plates = 0

    def legal(self, b: Box) -> bool:
        if not _inside(b, self.c.safe) or _overlap(b, _ts_zone(self.c.W, self.c.H)) > 0:
            return False
        area = max(1, (b[2] - b[0]) * (b[3] - b[1]))
        return all(_overlap(b, f) < 0.02 * area for f in self.forbid)

    def region(self, r: Box) -> Box:
        """Clip a text region to the safe area and out of the timestamp corner."""
        sx0, sy0, sx1, sy1 = self.c.safe
        x0, y0, x1, y1 = max(r[0], sx0), max(r[1], sy0), min(r[2], sx1), min(r[3], sy1)
        tz = _ts_zone(self.c.W, self.c.H)
        if x1 > tz[0] and y1 > tz[1]:
            if (y1 - tz[1]) * (x1 - x0) < (x1 - tz[0]) * (y1 - y0):
                y1 = tz[1] - 2
            else:
                x1 = tz[0] - 2
        return int(x0), int(y0), int(x1), int(y1)

    def add(self, make, region: Box, halign: str = "left", valign: str = "center", *, plate: RGB | None = None,
            plate_style: str = "box") -> Box:
        """make(w, h) -> Group. Shrinks until the group lands legally; plates it if contrast is short."""
        r = self.region(region)
        w, h = r[2] - r[0], r[3] - r[1]
        g, pos, box = None, (r[0], r[1]), r
        for _ in range(8):
            g = make(max(40, w), max(30, h))
            pos = place_group(g, r, halign, valign)
            box = (pos[0], pos[1], pos[0] + g.img.width, pos[1] + g.img.height)
            if self.legal(box):
                break
            # slide away from what it hits before shrinking
            moved = self._nudge(box, r)
            if moved and self.legal(moved):
                pos, box = (moved[0], moved[1]), moved
                break
            w, h = int(w * 0.9), int(h * 0.9)
        trial = self.img.convert("RGBA")
        trial.alpha_composite(g.img, pos)
        ratio = glyph_contrast(trial, g.fill, pos)
        if ratio < MIN_CONTRAST:
            self._plate(box, g, pos, plate or self.c.dark, plate_style)
            trial = self.img.convert("RGBA")
            trial.alpha_composite(g.img, pos)
            ratio = glyph_contrast(trial, g.fill, pos)
        self.img = trial.convert("RGB")
        self.boxes.append(box)
        self.ratios.append(ratio)
        return box

    def _nudge(self, box: Box, r: Box) -> Box | None:
        bw, bh = box[2] - box[0], box[3] - box[1]
        for f in self.forbid:
            if _overlap(box, f) <= 0:
                continue
            cands = [(box[0], f[1] - bh - 4), (box[0], f[3] + 4), (f[0] - bw - 4, box[1]), (f[2] + 4, box[1])]
            for x, y in cands:
                b = (int(x), int(y), int(x + bw), int(y + bh))
                if self.legal(b):
                    return b
        return None

    def _plate(self, box: Box, g: Group, pos: tuple[int, int], color: RGB, style: str) -> None:
        self.plates += 1
        W, H, u = self.c.W, self.c.H, self.c.unit
        x0, y0, x1, y1 = box
        m = Image.new("L", (W, H), 0)
        if style == "scrim":
            ImageDraw.Draw(m).rounded_rectangle((x0 - 5 * u, y0 - 4 * u, x1 + 5 * u, y1 + 4 * u), radius=int(5 * u), fill=190)
            m = m.filter(ImageFilter.GaussianBlur(4 * u))
        else:
            ImageDraw.Draw(m).rounded_rectangle((x0 - 1.8 * u, y0 - 1.4 * u, x1 + 1.8 * u, y1 + 1.4 * u),
                                                radius=int(1.2 * u), fill=215)
            m = m.filter(ImageFilter.GaussianBlur(0.4 * u))
        for _ in range(4):
            test = overlay_color(self.img, color, m).convert("RGBA")
            test.alpha_composite(g.img, pos)
            if glyph_contrast(test, g.fill, pos) >= MIN_CONTRAST:
                break
            m = m.point(lambda v: min(255, int(v * 1.12) + 12))
        self.img = overlay_color(self.img, color, m)


def _bg_wash(c: Ctx, xf: Xf, blur: float, darken: float, wash: float) -> Image.Image:
    """Stylised background from the frame: aligned with the subject, blurred, darkened, duotone-washed."""
    W, H = c.W, c.H
    q = 0.25
    sw, sh = max(8, int(W * q)), max(8, int(H * q))
    layer = warp(c.fr.image, Xf(xf.s * q, xf.ox * q, xf.oy * q), sw, sh)
    cov = layer.getchannel("A")
    fill = Image.new("RGB", (sw, sh))
    gd = ImageDraw.Draw(fill)
    top, bot = _mix(c.mid, c.dark, 0.55), _mix(c.dark, (0, 0, 0), 0.5)
    for yy in range(sh):
        gd.line((0, yy, sw, yy), fill=_mix(top, bot, yy / sh))
    cov_soft = cov.filter(ImageFilter.MinFilter(5)).filter(ImageFilter.GaussianBlur(6))
    bg = Image.composite(layer.convert("RGB"), fill, cov_soft)
    bg = bg.filter(ImageFilter.GaussianBlur(max(1.0, blur * q))).resize((W, H), Image.BICUBIC)
    bg = ImageEnhance.Brightness(bg).enhance(darken)
    tone = duotone(bg, _mix(c.dark, (0, 0, 0), 0.35), _mix(c.accent, (255, 255, 255), 0.2))
    return Image.blend(bg, tone, wash)


def _finish(img: Image.Image, c: Ctx, grain_amt: float = 0.018) -> Image.Image:
    return grain(img, grain_amt, seed=c.spec.index + 3)


def _display_style(c: Ctx, **kw) -> TStyle:
    base = dict(kind="display", fill=(255, 255, 255), fill2=(255, 232, 190), stroke=0.07, stroke_fill=(12, 12, 14),
                long_shadow=0.08, shadow_fill=(0, 0, 0), shadow_alpha=0.55, highlight="pill", accent=c.accent,
                accent_ink=ensure_contrast((16, 16, 18), c.accent, 7.0), leading=0.1, caps=True, align="left")
    base.update(kw)
    return TStyle(**base)


def t_bold_cutout(c: Ctx) -> tuple[Image.Image, Canvas, str]:
    W, H, u = c.W, c.H, c.unit
    fr = c.fr
    if c.portrait:
        tgt, subj_h, subj_w = (W * 0.5, H * 0.62), H * 0.55, W * 0.95
    else:
        tgt = (W * (0.69 if c.text_left else 0.31), H * 0.40)
        subj_h, subj_w = H * 0.95, W * (0.48 if not c.square else 0.54)
    xf = transform_for(fr, (0, 0, W, H), tgt, subj_h=subj_h, subj_w=subj_w, cover_rect=False)
    bg = _bg_wash(c, xf, blur=W * 0.03, darken=0.55, wash=0.55)
    ax, ay = xf.pt(*_anchor(fr))
    bg = radial_light(bg, ax, ay, H * (0.75 if not c.portrait else 0.42), _mix(c.accent, (255, 255, 255), 0.35), 0.75)
    bg = vignette(bg, 0.85, 0.45)
    bg = _finish(bg, c, 0.022)
    subj = grade_natural(warp(fr.image, xf, W, H).convert("RGB"), 1.18, 1.1)
    if fr.mask is not None:
        alpha = warp(_mask_img(fr), xf, W, H, "L")
        img = composite_cutout(bg, subj, alpha, glow=c.accent, stroke=(255, 255, 255), shadow=True, unit=u)
    else:
        spot = Image.new("L", (W, H), 0)
        ImageDraw.Draw(spot).ellipse(xf.box(fr.subject_box) if fr.subject_box else (0, 0, W, H), fill=255)
        img = Image.composite(subj, bg, spot.filter(ImageFilter.GaussianBlur(6 * u)))
    sbox = xf.box(fr.subject_box) if fr.subject_box else None
    cv = Canvas(c, img, [_forbid(c, xf), sbox])
    kicker, punch, below = split_headline(c.text, allow_two=False)
    pst = _display_style(c)
    kst = TStyle(kind="heavy", fill=ensure_contrast((16, 16, 18), c.accent), caps=True, tracking=0.04)
    if c.portrait:
        bottom = min(sbox[1] - int(2 * u), int(H * 0.42)) if sbox else int(H * 0.38)
        region = (c.safe[0], c.safe[1], c.safe[2], max(c.safe[1] + int(H * 0.16), bottom))
        ha, rot = "center", -2.5
        pst.align = "center"
    elif c.text_left:
        edge = (sbox[0] - int(1.5 * u)) if sbox else int(W * 0.56)
        region = (c.safe[0], c.safe[1], max(int(W * 0.40), min(edge, int(W * 0.58))), c.safe[3])
        ha, rot = "left", -3.0
    else:
        edge = (sbox[2] + int(1.5 * u)) if sbox else int(W * 0.44)
        region = (min(int(W * 0.60), max(edge, int(W * 0.42))), c.safe[1], c.safe[2], c.safe[3])
        ha, rot = "right", -3.0
        pst.align = "right"
    cv.add(lambda w, h: build_group(punch, kicker, w, h, pst, kst, max_size=int(H * (0.25 if not c.portrait else 0.13)),
                                    min_size=int(H * (0.05 if not c.portrait else 0.03)), max_lines=3,
                                    kicker_ratio=0.3, kicker_min=int(H * (0.04 if not c.portrait else 0.024)),
                                    kicker_chip=c.accent, kicker_below=below, rotate=rot, gap_em=0.16),
           region, ha, "center", plate=(10, 10, 12))
    return cv.img, cv, "cutout_glow"


def t_bold_split(c: Ctx) -> tuple[Image.Image, Canvas, str]:
    W, H, u = c.W, c.H, c.unit
    fr = c.fr
    block = c.accent
    if c.portrait:
        photo_rect = (0, int(H * 0.34), W, H)
        xf = transform_for(fr, photo_rect, (W * 0.5, H * 0.60), subj_h=H * 0.62, subj_w=W * 0.9, max_zoom=1.6)
    else:
        photo_rect = (int(W * 0.40), 0, W, H) if c.text_left else (0, 0, int(W * 0.60), H)
        tgt = (W * (0.71 if c.text_left else 0.29), H * 0.42)
        xf = transform_for(fr, photo_rect, tgt, subj_h=H * 0.92, subj_w=W * 0.5, max_zoom=1.8)
    scene = warp(fr.image, xf, W, H)
    base = Image.new("RGB", (W, H), _mix(c.dark, (0, 0, 0), 0.3))
    base.paste(scene.convert("RGB"), (0, 0), scene.getchannel("A"))
    photo = vignette(grade_natural(base, 1.2, 1.12), 0.5, 0.6)
    m = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(m)
    if c.portrait:
        d.polygon([(0, 0), (W, 0), (W, int(H * 0.34)), (0, int(H * 0.40))], fill=255)
    elif c.text_left:
        d.polygon([(0, 0), (int(W * 0.50), 0), (int(W * 0.42), H), (0, H)], fill=255)
    else:
        d.polygon([(int(W * 0.50), 0), (W, 0), (W, H), (int(W * 0.58), H)], fill=255)
    blk = Image.new("RGB", (W, H), block)
    blk = overlay_color(blk, _mix(block, (0, 0, 0), 0.4), linear_gradient(W, H, [(0, 0), (1, 0.5)], "y"))
    img = Image.composite(blk, photo, m.filter(ImageFilter.GaussianBlur(0.8)))
    edge = m.filter(ImageFilter.FIND_EDGES).filter(ImageFilter.MaxFilter(5))
    img = overlay_color(img, (15, 15, 15), edge)
    ax, ay = xf.pt(*_anchor(fr))
    if fr.face:
        x, y, w, h = fr.face
        rx0, ry0, rx1, ry1 = xf.box((int(x - 0.45 * w), int(y - 0.5 * h), int(x + 1.45 * w), int(y + 1.4 * h)))
    else:
        sb = xf.box(fr.subject_box) if fr.subject_box else (int(ax - H * 0.2), int(ay - H * 0.2), int(ax + H * 0.2), int(ay + H * 0.2))
        bw_, bh_ = sb[2] - sb[0], sb[3] - sb[1]
        rx0, ry0, rx1, ry1 = sb[0] - 0.08 * bw_, sb[1] - 0.1 * bh_, sb[2] + 0.08 * bw_, sb[3] + 0.06 * bh_
    ring = Image.new("L", (W, H), 0)
    ImageDraw.Draw(ring).ellipse((rx0, ry0, rx1, ry1), outline=255, width=max(4, int(u * 0.75)))
    img = overlay_color(img, (0, 0, 0), ring.filter(ImageFilter.GaussianBlur(u * 0.6)).point(lambda v: int(v * 0.6)))
    img = overlay_color(img, c.accent, ring)
    if fr.mask is not None:
        alpha = warp(_mask_img(fr), xf, W, H, "L")
        subj = grade_natural(scene.convert("RGB"), 1.2, 1.12)
        img = composite_cutout(img, subj, alpha, glow=None, stroke=(255, 255, 255), shadow=True, unit=u * 0.8)
        # the ring passes behind the body; its upper arc wraps in front of the subject for depth
        arc = Image.new("L", (W, H), 0)
        ImageDraw.Draw(arc).rectangle((0, 0, W, int(ry0 + (ry1 - ry0) * 0.22)), fill=255)
        img = overlay_color(img, c.accent, ImageChops.multiply(ring, arc.filter(ImageFilter.GaussianBlur(u * 0.8))))
    sbox = xf.box(fr.subject_box) if fr.subject_box else None
    cv = Canvas(c, img, [_forbid(c, xf), sbox if c.portrait else None])
    kicker, punch, below = split_headline(c.text, allow_two=False)
    ink = ensure_contrast((14, 14, 16), block, 7.0)
    pst = TStyle(kind="display", fill=ink, highlight="pill", accent=ink,
                 accent_ink=ensure_contrast(block, ink, 7.0), leading=0.08, align="left", caps=True)
    kst = TStyle(kind="heavy", fill=ensure_contrast((255, 255, 255), ink), caps=True, tracking=0.05)
    if c.portrait:
        region, ha = (c.safe[0], c.safe[1], c.safe[2], int(H * 0.31)), "center"
        pst.align = "center"
    elif c.text_left:
        region, ha = (c.safe[0], c.safe[1], int(W * 0.39), c.safe[3]), "left"
    else:
        region, ha = (int(W * 0.61), c.safe[1], c.safe[2], c.safe[3]), "right"
        pst.align = "right"
    tb = cv.add(lambda w, h: build_group(punch, kicker, w, h, pst, kst, max_size=int(H * (0.23 if not c.portrait else 0.12)),
                                         min_size=int(H * (0.05 if not c.portrait else 0.03)), kicker_ratio=0.3,
                                         kicker_min=int(H * (0.04 if not c.portrait else 0.024)), kicker_chip=ink,
                                         kicker_below=below, gap_em=0.18, rotate=-2.0),
                region, ha, "center", plate=block)
    _arrow(cv, tb, ((rx0 + rx1) / 2, (ry0 + ry1) / 2), ((rx1 - rx0) / 2, (ry1 - ry0) / 2), u)
    return cv.img, cv, "split_block_ring"


def _arrow(cv: Canvas, tb: Box, centre: tuple[float, float], radii: tuple[float, float], u: float) -> None:
    """Thick arrow from the text block toward the ring; stops at the ring so it never lands on the face."""
    W, H = cv.c.W, cv.c.H
    if centre[0] > tb[2]:
        sx, sy = tb[2] + 1.0 * u, tb[1] + (tb[3] - tb[1]) * 0.72
    elif centre[0] < tb[0]:
        sx, sy = tb[0] - 1.0 * u, tb[1] + (tb[3] - tb[1]) * 0.72
    else:
        sx, sy = (tb[0] + tb[2]) / 2 + (tb[2] - tb[0]) * 0.25, tb[3] + 1.2 * u
    vx, vy = centre[0] - sx, centre[1] - sy
    dist = math.hypot(vx, vy)
    if dist < 8 * u:
        return
    ux, uy = vx / dist, vy / dist
    rx, ry = radii
    tr = 1 / math.sqrt((ux / max(1, rx)) ** 2 + (uy / max(1, ry)) ** 2)
    end = (centre[0] - ux * (tr + 1.2 * u), centre[1] - uy * (tr + 1.2 * u))
    length = math.hypot(end[0] - sx, end[1] - sy)
    if length < 5 * u:
        return
    th, head = max(5, int(u * 1.0)), u * 2.8
    bx, by = end[0] - ux * head, end[1] - uy * head
    px, py = -uy, ux
    # slightly curved shaft (quadratic bezier) reads hand-placed rather than mechanical
    ctrl = ((sx + bx) / 2 + px * length * 0.12, (sy + by) / 2 + py * length * 0.12)
    pts = []
    for i in range(25):
        t = i / 24
        pts.append(((1 - t) ** 2 * sx + 2 * (1 - t) * t * ctrl[0] + t * t * bx,
                    (1 - t) ** 2 * sy + 2 * (1 - t) * t * ctrl[1] + t * t * by))
    m = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(m)
    d.line(pts, fill=255, width=th, joint="curve")
    ex, ey = pts[-1][0] - pts[-2][0], pts[-1][1] - pts[-2][1]
    el = math.hypot(ex, ey) or 1
    ex, ey = ex / el, ey / el
    tip = (bx + ex * head, by + ey * head)
    d.polygon([tip, (bx - ey * head * 0.6, by + ex * head * 0.6), (bx + ey * head * 0.6, by - ex * head * 0.6)], fill=255)
    box = m.getbbox() or (0, 0, 0, 0)
    if (cv.forbid and _overlap(box, cv.forbid[0]) > 0) or _overlap(box, _ts_zone(W, H)) > 0:
        return
    outline = m.filter(ImageFilter.MaxFilter(5))
    img = overlay_color(cv.img, (0, 0, 0), outline.filter(ImageFilter.GaussianBlur(u * 0.6)).point(lambda v: int(v * 0.5)))
    img = overlay_color(img, (12, 12, 12), outline)
    cv.img = overlay_color(img, (255, 255, 255), m)


def _editorial_panel_color(c: Ctx) -> RGB:
    if c.spec.panel and c.spec.panel.lower() not in ("#111111", "#111"):
        return _rgb(c.spec.panel)
    h, s, _ = _hsv(c.mid)
    if c.fr.brightness < 0.5:
        return _from_hsv(h, min(0.09, s), 0.95)        # warm paper
    return _from_hsv(h, min(0.45, s + 0.15), 0.14)      # deep ink


def t_editorial_panel(c: Ctx) -> tuple[Image.Image, Canvas, str]:
    W, H, u = c.W, c.H, c.unit
    fr = c.fr
    panel = _editorial_panel_color(c)
    if c.portrait:
        photo_rect = (0, 0, W, int(H * 0.56))
        tgt = (W * 0.5, H * 0.25)
        text_region = (c.safe[0], int(H * 0.56) + int(4 * u), c.safe[2], c.safe[3])
    else:
        pw = 0.56 if not c.square else 0.54
        photo_rect = (int(W * (1 - pw)), 0, W, H) if c.text_left else (0, 0, int(W * pw), H)
        tgt = ((photo_rect[0] + photo_rect[2]) / 2, H * 0.38)
        text_region = (c.safe[0], c.safe[1], photo_rect[0] - int(3.5 * u), c.safe[3]) if c.text_left \
            else (photo_rect[2] + int(3.5 * u), c.safe[1], c.safe[2], c.safe[3])
    scene, xf = _scene(c, photo_rect, tgt, 1.12)
    photo = grade_natural(scene, 1.05, 1.06)
    clip = Image.new("L", (W, H), 0)
    ImageDraw.Draw(clip).rectangle(photo_rect, fill=255)
    img = Image.composite(photo, Image.new("RGB", (W, H), panel), clip)
    ink = ensure_contrast((20, 20, 22) if _luma(panel) > 0.4 else (245, 242, 236), panel, 7)
    acc = ensure_contrast(c.accent if _luma(panel) < 0.4 else _mix(c.accent, (0, 0, 0), 0.35), panel)
    d = ImageDraw.Draw(img)
    hw = max(2, int(u * 0.25))
    if c.portrait:
        d.rectangle((0, photo_rect[3] - hw, W, photo_rect[3] + hw), fill=acc)
    else:
        ex = photo_rect[0] if c.text_left else photo_rect[2]
        d.rectangle((ex - hw, 0, ex + hw, H), fill=acc)
    img = _finish(img, c, 0.008)
    cv = Canvas(c, img, [])
    kicker, punch, below = split_headline(c.raw)
    pst = TStyle(kind="serif", fill=ink, highlight="color", accent=acc, key_kind="serif_italic",
                 leading=0.04, caps=False, align="left")
    kst = TStyle(kind="sans", fill=acc, caps=True, tracking=0.24)
    cv.add(lambda w, h: build_group(punch, kicker.upper() if kicker else None, w, h, pst, kst,
                                    max_size=int(H * (0.2 if not c.portrait else 0.11)),
                                    min_size=int(H * (0.035 if not c.portrait else 0.022)), max_lines=3,
                                    kicker_ratio=0.22, kicker_min=int(H * (0.03 if not c.portrait else 0.017)),
                                    kicker_rule="left", rule_color=acc, kicker_below=below, gap_em=0.3),
           text_region, "left", "center", plate=panel)
    b = cv.boxes[-1]
    tz = _ts_zone(W, H)
    ry = b[3] + int(2.4 * u)
    rule = (b[0], ry, b[0] + int(min(b[2] - b[0], W * 0.1)), ry + max(2, int(u * 0.2)))
    if ry < c.safe[3] - u and _overlap(rule, tz) == 0:
        ImageDraw.Draw(cv.img).rectangle(rule, fill=ink)
    return cv.img, cv, "magazine_panel"


def t_editorial_card(c: Ctx) -> tuple[Image.Image, Canvas, str]:
    W, H, u = c.W, c.H, c.unit
    fr = c.fr
    if c.portrait:
        cw, ch = int(W * 0.78), int(H * 0.44)
        cx0, cy0 = (W - cw) // 2, int(H * 0.11)
        text_region = (c.safe[0], cy0 + ch + int(5 * u), c.safe[2], c.safe[3])
    else:
        sb = fr.subject_box or (0, 0, 1, 1)
        wide = (sb[2] - sb[0]) > 1.3 * (sb[3] - sb[1])   # cars, landscapes: landscape card
        ch = int(H * (0.76 if not c.square else 0.6) * (0.82 if wide else 1.0))
        cw = int(ch * ((1.3 if wide else 0.84) if not c.square else (1.15 if wide else 0.92)))
        ccx = W * (0.68 if c.text_left else 0.32)
        cx0, cy0 = int(ccx - cw / 2), int((H - ch) / 2)
        text_region = (c.safe[0], c.safe[1], cx0 - int(4 * u), c.safe[3]) if c.text_left \
            else (cx0 + cw + int(4 * u), c.safe[1], c.safe[2], c.safe[3])
    card = (cx0, cy0, cx0 + cw, cy0 + ch)
    xf_card = transform_for(fr, card, ((card[0] + card[2]) / 2, cy0 + ch * 0.4), subj_h=ch * 0.95, subj_w=cw * 0.92,
                            max_zoom=2.2)
    xf_bg = transform_for(fr, (0, 0, W, H), (W / 2, H / 2), zoom=1.1)
    bg = _bg_wash(c, xf_bg, blur=W * 0.05, darken=0.62, wash=0.7)
    bg = vignette(ImageEnhance.Color(bg).enhance(0.75), 0.6, 0.55)
    bg = _finish(bg, c, 0.02)
    border = max(6, int(u * 0.9))
    frame = (cx0 - border, cy0 - border, cx0 + cw + border, cy0 + ch + border)
    shadow = Image.new("L", (W, H), 0)
    ImageDraw.Draw(shadow).rounded_rectangle((frame[0] + int(0.6 * u), frame[1] + int(1.4 * u),
                                              frame[2] + int(0.6 * u), frame[3] + int(1.4 * u)), radius=int(u * 0.6), fill=210)
    img = overlay_color(bg, (0, 0, 0), shadow.filter(ImageFilter.GaussianBlur(u * 1.8)))
    ImageDraw.Draw(img).rounded_rectangle(frame, radius=int(u * 0.5), fill=(250, 248, 244))
    scene = warp(fr.image, xf_card, W, H)
    photo = grade_natural(scene.convert("RGB"), 1.08, 1.06)
    clip = Image.new("L", (W, H), 0)
    ImageDraw.Draw(clip).rectangle(card, fill=255)
    img = Image.composite(photo, img, clip)
    cv = Canvas(c, img, [_forbid(c, xf_card), frame])
    kicker, punch, below = split_headline(c.text)
    acc = c.accent
    if kicker:  # tag chip overlapping the card's top corner
        kst = TStyle(kind="heavy", fill=ensure_contrast((16, 16, 18), acc), caps=True, tracking=0.06)
        ks = int(H * (0.036 if not c.portrait else 0.021))
        ks2, kl, _ = fit_lines(kicker, kst, cw * 0.78 - ks, ks * 2.6, ks, 10, 2)
        kb = _decorate_kicker(render_lines(kl, ks2, kst), acc, None, acc, ks2)
        left_corner = c.text_left or c.portrait
        chx = frame[0] - int(u * 1.2) if left_corner else frame[2] + int(u * 1.2) - kb.img.width
        chy = frame[1] - kb.img.height // 2
        chx = min(max(chx, c.safe[0]), c.safe[2] - kb.img.width)
        chy = max(chy, c.safe[1])
        sh = Image.new("L", (W, H), 0)
        sh.paste(kb.img.getchannel("A"), (chx + int(u * 0.3), chy + int(u * 0.5)))
        im2 = overlay_color(cv.img, (0, 0, 0), sh.filter(ImageFilter.GaussianBlur(u * 0.7)).point(lambda v: int(v * 0.5))).convert("RGBA")
        im2.alpha_composite(kb.img, (chx, chy))
        cv.ratios.append(glyph_contrast(im2, kb.fill, (chx, chy)))
        cv.img = im2.convert("RGB")
        cv.boxes.append((chx, chy, chx + kb.img.width, chy + kb.img.height))
    white = (255, 255, 255)
    pst = TStyle(kind="heavy", fill=white, fill2=_mix(white, acc, 0.18), soft_shadow=0.06, shadow_alpha=0.55,
                 highlight="color", accent=acc, leading=0.06, caps=True,
                 align="center" if c.portrait else ("left" if c.text_left else "right"))
    ha = "center" if c.portrait else ("left" if c.text_left else "right")
    cv.add(lambda w, h: build_group(punch, None, w, h, pst, None, max_size=int(H * (0.16 if not c.portrait else 0.09)),
                                    min_size=int(H * (0.04 if not c.portrait else 0.022)), max_lines=3),
           text_region, ha, "center", plate=_mix(c.dark, (0, 0, 0), 0.4), plate_style="scrim")
    return cv.img, cv, "framed_card"


def _scene(c: Ctx, rect: Box, tgt: tuple[float, float], zoom: float) -> tuple[Image.Image, Xf]:
    """Full-bleed scene. When covering the canvas would crop a wide subject (a car in a 9:16 frame), the
    subject is fitted instead and the rest of the canvas is the frame's own blurred, washed extension."""
    fr = c.fr
    iw, ih = fr.image.size
    sb = fr.subject_box or (0, 0, iw, ih)
    s_cov = max((rect[2] - rect[0]) / iw, (rect[3] - rect[1]) / ih)
    rw = rect[2] - rect[0]
    if (sb[2] - sb[0]) * s_cov > rw * 0.96:
        tgt = (tgt[0], (rect[1] + rect[3]) / 2 - (sb[3] - sb[1]) * 0.0)
        xf = transform_for(fr, rect, tgt, subj_w=rw * 0.92, cover_rect=False)
        layer = warp(fr.image, xf, c.W, c.H)
        # extend the frame's own edges outward (blurred, darkened): no ghost subject, no invented content
        bb = layer.getchannel("A").point(lambda v: 255 if v > 250 else 0).getbbox() or (0, 0, c.W, c.H)
        core = np.asarray(layer.convert("RGB").crop(bb))
        ext = np.pad(core, ((bb[1], c.H - bb[3]), (bb[0], c.W - bb[2]), (0, 0)), mode="edge")
        small = Image.fromarray(ext).resize((max(8, c.W // 8), max(8, c.H // 8)), Image.BILINEAR)
        bg = small.filter(ImageFilter.GaussianBlur(3)).resize((c.W, c.H), Image.BICUBIC)
        bg = vignette(ImageEnhance.Brightness(bg).enhance(0.75), 0.6, 0.5)
        a = layer.getchannel("A").filter(ImageFilter.MinFilter(9)).filter(ImageFilter.GaussianBlur(c.unit * 9))
        return Image.composite(layer.convert("RGB"), bg, a), xf
    xf = transform_for(fr, rect, tgt, zoom=1.0 if c.portrait else zoom, max_zoom=1.6)
    return warp(fr.image, xf, c.W, c.H).convert("RGB"), xf


def t_cinematic_letterbox(c: Ctx) -> tuple[Image.Image, Canvas, str]:
    W, H, u = c.W, c.H, c.unit
    fr = c.fr
    bar = int(H * 0.09) if c.portrait else min(int(H * 0.16), int(max(H * 0.07, (H - W / 2.39) / 2)))
    tgt = (W * 0.5, H * 0.40) if c.portrait else (W * (0.66 if c.text_left else 0.34), H * 0.42)
    scene, xf = _scene(c, (0, bar, W, H - bar), tgt, 1.22)
    img = teal_orange(scene, 0.8)
    img = vignette(ImageEnhance.Brightness(img).enhance(0.92), 0.9, 0.4)
    if c.portrait:
        side = linear_gradient(W, H, [(0, 0), (0.5, 0.0), (0.75, 0.55), (1, 0.7)], "y")
    elif c.text_left:
        side = linear_gradient(W, H, [(0, 0.65), (0.42, 0.3), (0.68, 0.0), (1, 0)], "x")
    else:
        side = linear_gradient(W, H, [(0, 0), (0.32, 0.0), (0.58, 0.3), (1, 0.65)], "x")
    img = overlay_color(img, (4, 8, 12), side)
    img = _finish(img, c, 0.03)
    d = ImageDraw.Draw(img)
    d.rectangle((0, 0, W, bar), fill=(0, 0, 0))
    d.rectangle((0, H - bar, W, H), fill=(0, 0, 0))
    cv = Canvas(c, img, [_forbid(c, xf)])
    kicker, punch, below = split_headline(c.text)
    pst = TStyle(kind="heavy", fill=(246, 238, 226), tracking=0.3, soft_shadow=0.05, shadow_alpha=0.6, leading=0.3,
                 caps=True, align="center" if c.portrait else ("left" if c.text_left else "right"))
    acc = ensure_contrast(c.accent, (10, 10, 10))
    kst = TStyle(kind="sans", fill=acc, caps=True, tracking=0.42)
    if c.portrait:
        region, ha = (c.safe[0], int(H * 0.58), c.safe[2], H - bar - int(3 * u)), "center"
    else:
        x0, x1 = (c.safe[0], int(W * 0.52)) if c.text_left else (int(W * 0.48), c.safe[2])
        region, ha = (x0, int(H * 0.45), x1, H - bar - int(2.5 * u)), ("left" if c.text_left else "right")
    cv.add(lambda w, h: build_group(punch, kicker, w, h, pst, kst, max_size=int(H * (0.09 if not c.portrait else 0.042)),
                                    min_size=int(H * (0.03 if not c.portrait else 0.018)), max_lines=2, kicker_ratio=0.42,
                                    kicker_min=int(H * (0.03 if not c.portrait else 0.016)),
                                    kicker_rule="sides" if c.portrait else "left", rule_color=acc,
                                    kicker_below=below, gap_em=0.5),
           region, ha, "bottom", plate=(6, 8, 10), plate_style="scrim")
    return cv.img, cv, "letterbox"


def t_cinematic_gradient(c: Ctx) -> tuple[Image.Image, Canvas, str]:
    W, H, u = c.W, c.H, c.unit
    fr = c.fr
    tgt = (W * 0.5, H * 0.30) if c.portrait else (W * (0.64 if c.text_left else 0.36), H * 0.32)
    scene, xf = _scene(c, (0, 0, W, H), tgt, 1.15)
    img = teal_orange(scene, 0.45)
    img = ImageEnhance.Brightness(ImageEnhance.Color(img).enhance(0.85)).enhance(0.9)
    img = overlay_color(img, (3, 4, 8), linear_gradient(W, H, [(0, 0.45), (0.2, 0.0), (0.48, 0.05), (0.72, 0.75), (1, 0.97)], "y"))
    img = _finish(vignette(img, 0.7, 0.5), c, 0.026)
    cv = Canvas(c, img, [_forbid(c, xf)])
    kicker, punch, below = split_headline(c.raw if not c.spec.uppercase else c.raw.title())
    acc = ensure_contrast(c.accent, (8, 8, 8))
    pst = TStyle(kind="serif", fill=(250, 246, 238), fill2=(236, 224, 204), soft_shadow=0.05, shadow_alpha=0.7,
                 leading=0.02, caps=False, align="center", highlight="color", accent=acc, key_kind="serif_italic")
    kst = TStyle(kind="sans", fill=acc, caps=True, tracking=0.4)
    tz = _ts_zone(W, H)
    bottom = (tz[1] - int(2 * u)) if not c.portrait else c.safe[3]
    top = int(H * (0.52 if not c.portrait else 0.58))

    def make(w, h):
        return build_group(punch, kicker.upper() if kicker else None, w, h, pst, kst,
                           max_size=int(H * (0.16 if not c.portrait else 0.085)),
                           min_size=int(H * (0.035 if not c.portrait else 0.02)), max_lines=2, kicker_ratio=0.2,
                           kicker_min=int(H * (0.026 if not c.portrait else 0.014)), kicker_rule="sides",
                           rule_color=acc, kicker_below=below, gap_em=0.3)
    region = (c.safe[0] + int(W * 0.08), top, c.safe[2] - int(W * 0.08), bottom)
    g = make(region[2] - region[0], region[3] - region[1])
    pos = place_group(g, cv.region(region), "center", "bottom")
    if not cv.legal((pos[0], pos[1], pos[0] + g.img.width, pos[1] + g.img.height)):
        # a centred title would touch the subject: centre it on the opposite third instead
        x0, x1 = (c.safe[0], int(W * 0.5)) if c.text_left else (int(W * 0.5), c.safe[2])
        region = (x0, top, x1, bottom)
    box = cv.add(make, region, "center", "bottom", plate=(4, 4, 8), plate_style="scrim")
    ry = box[3] + int(1.8 * u)
    rw = int((box[2] - box[0]) * 0.3)
    mid = (box[0] + box[2]) // 2
    rule = (mid - rw, ry, mid + rw, ry + max(1, int(u * 0.14)))
    if ry + 2 < c.safe[3] and _overlap(rule, tz) == 0:
        ImageDraw.Draw(cv.img).rectangle(rule, fill=_mix(acc, (0, 0, 0), 0.15))
    return cv.img, cv, "gradient_title"


_TREAT_FN = {
    "bold_cutout": t_bold_cutout, "bold_split": t_bold_split,
    "editorial_panel": t_editorial_panel, "editorial_card": t_editorial_card,
    "cinematic_letterbox": t_cinematic_letterbox, "cinematic_gradient": t_cinematic_gradient,
}


def design(frame: Frame, spec: ThumbSpec) -> tuple[Image.Image, dict]:
    fr = analyse(frame)
    W, H = FORMATS.get(spec.fmt, FORMATS["youtube"])
    style = spec.style if spec.style in TREATMENTS else "bold_creator"
    treatment = spec.treatment if spec.treatment in _TREAT_FN else TREATMENTS[style][spec.index % 2]
    raw = re.sub(r"\s+", " ", (spec.headline or "").strip()) or " "
    text = raw.upper() if spec.uppercase else raw
    accent = _rgb(spec.accent) if spec.accent else complementary_accent(fr.palette)
    cx, _ = subject_center(fr)
    if spec.position in ("left", "right"):
        text_left = spec.position == "left"
    else:
        text_left = cx >= 0.5 if abs(cx - 0.5) > 0.06 else spec.index % 2 == 0
    pal = fr.palette or [((40, 40, 40), 1.0)]
    darkest = min(pal, key=lambda p: _luma(p[0]))[0]
    dh, ds, dv = _hsv(darkest)
    h, s, v = _hsv(pal[0][0])
    c = Ctx(W=W, H=H, fr=fr, spec=spec, accent=accent, text=text, raw=raw, portrait=H > W * 1.2,
            square=abs(W - H) < 8, safe=_safe_box(W, H, spec.fmt), text_left=text_left, unit=min(W, H) / 100.0,
            dark=_from_hsv(dh, min(0.55, ds + 0.1), min(0.16, dv)), mid=_from_hsv(h, s, max(0.25, v)))
    img, cv, layout = _TREAT_FN[treatment](c)
    img = img.filter(ImageFilter.UnsharpMask(radius=1.1, percent=55, threshold=2))
    tz = _ts_zone(W, H)
    inside = all(_inside(b, c.safe) and _overlap(b, tz) == 0 for b in cv.boxes)
    ratio = min(cv.ratios) if cv.ratios else 21.0
    meta: dict = {"style": style, "headline": text, "format": spec.fmt, "width": W, "height": H,
                  "frame_time": round(fr.time, 3), "face": bool(fr.face), "treatment": treatment,
                  "layout": f"{layout}_stacked" if c.portrait else f"{layout}_{'text_left' if text_left else 'text_right'}",
                  "accent": "#%02X%02X%02X" % accent, "mask_method": fr.mask_method,
                  "safe_margins": bool(inside), "contrast_ratio": round(float(ratio), 2),
                  "readable": bool(ratio >= MIN_CONTRAST), "text_lines": len(cv.boxes), "plates": cv.plates,
                  "palette": ["#%02X%02X%02X" % p[0] for p in fr.palette[:5]]}
    return img, meta


def save_jpeg(img: Image.Image, path: str) -> int:
    for q, sub in ((92, 0), (88, 0), (84, 2), (78, 2), (70, 2), (60, 2)):
        img.save(path, "JPEG", quality=q, optimize=True, progressive=True, subsampling=sub)
        size = os.path.getsize(path)
        if size <= MAX_BYTES:
            return size
    return os.path.getsize(path)


def design_concepts(src: str, duration: float, concepts: list[dict], out_dir: str, *, accent: str | None = None,
                    panel: str = "#111111", fmt: str = "youtube", uppercase: bool = True) -> list[tuple[str, dict]]:
    """
    concepts: [{"id","style","headline","frame_time", "position"?, "accent"?}] → [(jpeg_path, meta)].
    Treatment is chosen by concept index (each style alternates between its two looks).
    Frames shared by several concepts are extracted and analysed once.
    """
    frames: dict[float, Frame] = {}
    seen: dict[str, int] = {}
    out = []
    for i, c in enumerate(concepts):
        t = round(float(c.get("frame_time") or 0.0), 2)
        if t not in frames:
            frames[t] = analyse(best_frame(src, t, duration))
        style = c.get("style") if c.get("style") in TREATMENTS else "bold_creator"
        n = seen.get(style, 0)
        seen[style] = n + 1
        spec = ThumbSpec(style=style, headline=c.get("headline") or "",
                         accent=c.get("accent") or accent, panel=c.get("panel") or panel,
                         position=c.get("position") or "auto", uppercase=c.get("uppercase", uppercase),
                         fmt=c.get("format") or fmt, treatment=c.get("treatment"), index=n)
        img, meta = design(frames[t], spec)
        path = os.path.join(out_dir, f"thumb_{c.get('id', i)}_{spec.style}_{spec.fmt}.jpg")
        meta["bytes"] = save_jpeg(img, path)
        meta["concept_id"] = c.get("id")
        meta["rationale"] = c.get("rationale")
        out.append((path, meta))
    return out
