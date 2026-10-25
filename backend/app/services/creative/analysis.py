"""
Footage analysis → a structured representation reused by planning, beat
sync, rendering and thumbnails.

Cheap, deterministic signals first (sampled low-res frames, audio envelope,
transcript timing); optional face detection when OpenCV is installed. The
vision-model scene descriptions produced elsewhere in the pipeline are merged
in, not recomputed. Nothing here sends frames to a paid API.

Output (JSON, stored on videos.analysis):
  version, media{...}, sample_fps
  shots[]: id, index, start, end, duration, usable_start, usable_end,
           motion, motion_peak_t, sharpness, brightness, quality, audio_energy,
           speech_coverage, text, word_count, sentences[[s,e]], faces, face_center_x,
           emotion, flags[], treatments[], description, tags[], role_hint
  speech_ranges[[s,e]], silences[[s,e]], audio_peaks[t]
  hook_candidates[]: start, end, score, kind, reason, text
  speech_ratio, motion_mean, face_ratio, content_type, mood, energy_mean
"""

from __future__ import annotations

import math
import re
import subprocess
from typing import Any, Iterable

import numpy as np
from loguru import logger

from app.config import settings

ANALYSIS_VERSION = 2
GRAY_W, GRAY_H = 64, 36
AUDIO_RATE = 8000
AUDIO_WIN = 0.25  # seconds per envelope bin


# ── raw signal extraction (ffmpeg) ──────────────────────────────────────────

def sample_gray_frames(path: str, duration: float, fps: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Decode the video once at a low frame rate into 64x36 grayscale frames."""
    fps = fps or settings.analysis_sample_fps
    if duration > 0:
        fps = min(fps, settings.analysis_max_frames / max(duration, 1.0))
    fps = max(fps, 0.2)
    cmd = [
        settings.ffmpeg_bin, "-v", "error", "-i", path,
        "-vf", f"fps={fps:.4f},scale={GRAY_W}:{GRAY_H}:flags=area,format=gray",
        "-f", "rawvideo", "-",
    ]
    res = subprocess.run(cmd, capture_output=True, timeout=max(120, int(duration * 2)))
    if res.returncode != 0:
        raise RuntimeError(f"frame sampling failed: {res.stderr[-400:]!r}")
    buf = np.frombuffer(res.stdout, dtype=np.uint8)
    n = buf.size // (GRAY_W * GRAY_H)
    frames = buf[: n * GRAY_W * GRAY_H].reshape(n, GRAY_H, GRAY_W)
    times = (np.arange(n) + 0.5) / fps
    return frames, times


def audio_rms_db(path: str, timeout: int = 600) -> np.ndarray:
    """Mono 8 kHz decode → RMS level per AUDIO_WIN window in dBFS."""
    cmd = [settings.ffmpeg_bin, "-v", "error", "-i", path, "-vn", "-ac", "1",
           "-ar", str(AUDIO_RATE), "-f", "s16le", "-"]
    res = subprocess.run(cmd, capture_output=True, timeout=timeout)
    if res.returncode != 0 or not res.stdout:
        return np.zeros(0)
    pcm = np.frombuffer(res.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    return envelope_db(pcm, AUDIO_RATE, AUDIO_WIN)


# ── pure signal processing (unit-testable) ──────────────────────────────────

def envelope_db(pcm: np.ndarray, rate: int, win: float) -> np.ndarray:
    hop = max(1, int(rate * win))
    n = pcm.size // hop
    if n == 0:
        return np.zeros(0)
    frames = pcm[: n * hop].reshape(n, hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    return 20 * np.log10(rms + 1e-9)


def frame_signals(frames: np.ndarray) -> dict[str, np.ndarray]:
    """Per-frame brightness, contrast, sharpness (Laplacian variance) and motion."""
    if frames.size == 0:
        z = np.zeros(0)
        return {"brightness": z, "contrast": z, "sharpness": z, "motion": z}
    f = frames.astype(np.float32)
    brightness = f.mean(axis=(1, 2)) / 255.0
    contrast = f.std(axis=(1, 2)) / 128.0
    lap = (
        -4 * f[:, 1:-1, 1:-1] + f[:, :-2, 1:-1] + f[:, 2:, 1:-1] + f[:, 1:-1, :-2] + f[:, 1:-1, 2:]
    )
    sharpness = lap.var(axis=(1, 2))
    motion = np.zeros(len(f))
    if len(f) > 1:
        motion[1:] = np.abs(np.diff(f, axis=0)).mean(axis=(1, 2))
        motion[0] = motion[1]
    return {"brightness": brightness, "contrast": contrast, "sharpness": sharpness, "motion": motion}


def ranges_where(mask: np.ndarray, step: float, min_len: float) -> list[list[float]]:
    out: list[list[float]] = []
    start = None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        elif not m and start is not None:
            if (i - start) * step >= min_len:
                out.append([round(start * step, 3), round(i * step, 3)])
            start = None
    if start is not None and (len(mask) - start) * step >= min_len:
        out.append([round(start * step, 3), round(len(mask) * step, 3)])
    return out


def silence_ranges(rms_db: np.ndarray, threshold_db: float = -42.0, min_len: float = 0.6) -> list[list[float]]:
    if rms_db.size == 0:
        return []
    # Adaptive: treat anything 30 dB under the loud parts as silence too
    loud = float(np.percentile(rms_db, 95))
    thr = max(threshold_db, loud - 30.0)
    return ranges_where(rms_db < thr, AUDIO_WIN, min_len)


def audio_peaks(rms_db: np.ndarray, top: int = 12, min_gap: float = 1.5) -> list[float]:
    if rms_db.size < 3:
        return []
    order = np.argsort(rms_db)[::-1]
    picks: list[float] = []
    for idx in order:
        t = (idx + 0.5) * AUDIO_WIN
        if all(abs(t - p) >= min_gap for p in picks):
            picks.append(round(float(t), 3))
        if len(picks) >= top:
            break
    return sorted(picks)


def _mask_window(times: np.ndarray, start: float, end: float) -> np.ndarray:
    return (times >= start) & (times < end)


_HOOK_WORDS = {
    "secret", "never", "mistake", "mistakes", "why", "how", "best", "worst", "stop", "truth",
    "biggest", "nobody", "everyone", "actually", "insane", "crazy", "wrong", "million", "free",
    "only", "first", "last", "finally", "hack", "proof", "won", "lost", "fail", "failed",
    "easy", "hard", "need", "must", "warning", "shocking", "real", "dollars", "percent",
}
_LAUGH = re.compile(r"\[(laugh|laughter|laughs|applause|cheering)\]|haha|lol", re.I)


def hook_text_score(text: str) -> float:
    """0-1 heuristic for how hook-worthy a line is."""
    t = text.strip()
    if not t:
        return 0.0
    words = re.findall(r"[A-Za-z0-9']+", t.lower())
    if not words:
        return 0.0
    score = 0.0
    if "?" in t:
        score += 0.25
    if any(w.isdigit() for w in words) or re.search(r"\d", t):
        score += 0.2
    score += min(0.35, 0.12 * sum(1 for w in words if w in _HOOK_WORDS))
    if words[0] in {"you", "your", "this", "here's", "stop", "never", "if", "what", "why", "how"}:
        score += 0.15
    n = len(words)
    if 5 <= n <= 18:
        score += 0.15
    elif n > 30:
        score -= 0.15
    if "!" in t:
        score += 0.1
    return float(max(0.0, min(1.0, score)))


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _norm(v: float, lo: float, hi: float) -> float:
    if hi <= lo:
        return 0.0
    return float(max(0.0, min(1.0, (v - lo) / (hi - lo))))


def build_shots(
    scenes: list[dict],
    times: np.ndarray,
    sig: dict[str, np.ndarray],
    rms_db: np.ndarray,
    transcript: list[dict],
    faces: dict[str, dict] | None = None,
    media_fps: float = 30.0,
) -> list[dict]:
    """Combine per-frame and audio signals into per-shot descriptors."""
    faces = faces or {}
    sharp_ref = float(np.percentile(sig["sharpness"], 90)) if sig["sharpness"].size else 1.0
    sharp_ref = sharp_ref or 1.0
    loud = float(np.percentile(rms_db, 95)) if rms_db.size else 0.0
    quiet = float(np.percentile(rms_db, 10)) if rms_db.size else -60.0
    a_times = (np.arange(rms_db.size) + 0.5) * AUDIO_WIN

    shots: list[dict] = []
    for i, sc in enumerate(scenes):
        s, e = float(sc["start_time"]), float(sc["end_time"])
        if e - s < 0.05:
            continue
        m = _mask_window(times, s, e)
        if not m.any() and times.size:
            m = np.abs(times - (s + e) / 2) == np.min(np.abs(times - (s + e) / 2))
        mot = sig["motion"][m] if sig["motion"].size else np.zeros(0)
        bri = sig["brightness"][m] if sig["brightness"].size else np.zeros(0)
        shp = sig["sharpness"][m] if sig["sharpness"].size else np.zeros(0)
        motion = _norm(float(mot.mean()) if mot.size else 0.0, 0.5, 22.0)
        peak_t = float(times[m][int(np.argmax(mot))]) if mot.size else (s + e) / 2
        brightness = float(bri.mean()) if bri.size else 0.5
        sharpness = _norm(float(np.median(shp)) if shp.size else 0.0, 0.0, sharp_ref)

        am = _mask_window(a_times, s, e)
        energy = _norm(float(rms_db[am].mean()) if am.any() else quiet, quiet, loud)

        # transcript overlap
        sentences = []
        text_parts = []
        speech = 0.0
        for seg in transcript:
            ss, se = float(seg["start"]), float(seg["end"])
            ov = _overlap(s, e, ss, se)
            if ov > 0:
                speech += ov
                sentences.append([round(ss, 3), round(se, 3)])
                text_parts.append(seg.get("text", ""))
        dur = e - s
        speech_cov = min(1.0, speech / dur) if dur else 0.0
        text = " ".join(t.strip() for t in text_parts).strip()

        # usable range: trim black / frozen edges
        usable_s, usable_e = s, e
        if bri.size and mot.size:
            tt = times[m]
            good = (bri > 0.06) & (bri < 0.97)
            if good.any():
                usable_s = max(s, float(tt[good][0]) - 0.25)
                usable_e = min(e, float(tt[good][-1]) + 0.25)
        flags = []
        if brightness < 0.12:
            flags.append("dark")
        if brightness > 0.92:
            flags.append("overexposed")
        if sharpness < 0.25 and motion < 0.5:
            flags.append("blurry")
        if motion < 0.04 and speech_cov < 0.2:
            flags.append("static")
        if bri.size and float(bri.max()) < 0.04:
            flags.append("black")

        quality = 1.0
        quality -= 0.35 if "blurry" in flags else 0.0
        quality -= 0.3 if "dark" in flags else 0.0
        quality -= 0.25 if "overexposed" in flags else 0.0
        quality -= 0.6 if "black" in flags else 0.0
        quality -= 0.15 if "static" in flags else 0.0
        quality = max(0.0, min(1.0, 0.5 * quality + 0.5 * sharpness * (1 - abs(brightness - 0.5))))

        laughs = len(_LAUGH.findall(text))
        hook_score = hook_text_score(text[:240])
        emotion = max(0.0, min(1.0, 0.45 * energy + 0.25 * hook_score + 0.2 * min(1, laughs) + 0.1 * motion))

        f = faces.get(str(sc.get("id"))) or {}
        treatments = []
        if speech_cov > 0.5 and motion < 0.35:
            treatments.append("punch_in")
        if motion > 0.55 and media_fps >= 48:
            treatments.append("slow_motion")
        if speech_cov < 0.15 and motion < 0.3 and dur > 4:
            treatments.append("speed_up")
        if speech_cov < 0.15 and quality > 0.5:
            treatments.append("b_roll_candidate")

        if speech_cov > 0.5:
            role = "dialogue"
        elif motion > 0.55:
            role = "action"
        elif quality > 0.6 and motion < 0.3:
            role = "establishing"
        else:
            role = "filler" if quality < 0.35 else "support"

        shots.append({
            "id": str(sc.get("id")) if sc.get("id") is not None else f"shot{i}",
            "index": int(sc.get("scene_number", i + 1)),
            "start": round(s, 3), "end": round(e, 3), "duration": round(dur, 3),
            "usable_start": round(usable_s, 3), "usable_end": round(usable_e, 3),
            "motion": round(motion, 3), "motion_raw": round(float(mot.mean()) if mot.size else 0.0, 3),
            "motion_peak_t": round(peak_t, 3),
            "sharpness": round(sharpness, 3), "brightness": round(brightness, 3),
            "quality": round(quality, 3), "audio_energy": round(energy, 3),
            "speech_coverage": round(speech_cov, 3), "text": text[:600],
            "word_count": len(text.split()), "sentences": sentences,
            "faces": f.get("ratio"), "face_center_x": f.get("center_x"),
            "emotion": round(emotion, 3), "hook_text_score": round(hook_score, 3),
            "flags": flags, "treatments": treatments, "role_hint": role,
            "description": sc.get("description") or "", "tags": list(sc.get("visual_tags") or [])[:12],
        })
    _relative_motion(shots)
    return shots


def _relative_motion(shots: list[dict]) -> None:
    """
    Absolute motion saturates on fast, professionally shot footage (every
    shot reads 1.0), which leaves the planner nothing to rank. Blend in each
    shot's rank within this video so calmer and wilder shots stay distinct.
    """
    if len(shots) < 3:
        return
    vals = sorted(s["motion"] for s in shots)
    if vals[-1] - vals[0] > 0.5:
        return  # already well spread
    order = sorted(range(len(shots)), key=lambda i: shots[i]["motion_raw"])
    n = len(shots)
    for rank, i in enumerate(order):
        rel = rank / (n - 1)
        shots[i]["motion"] = round(0.35 * shots[i]["motion"] + 0.65 * rel, 3)


def hook_candidates(shots: list[dict], transcript: list[dict], rms_db: np.ndarray, top: int = 6) -> list[dict]:
    """Ranked opening candidates: quotable lines, loud moments, action peaks."""
    cands: list[dict] = []
    a_times = (np.arange(rms_db.size) + 0.5) * AUDIO_WIN
    loud = float(np.percentile(rms_db, 95)) if rms_db.size else 0.0
    quiet = float(np.percentile(rms_db, 10)) if rms_db.size else -60.0
    for seg in transcript:
        s, e = float(seg["start"]), float(seg["end"])
        text = seg.get("text", "")
        ts = hook_text_score(text)
        am = (a_times >= s) & (a_times < e)
        en = _norm(float(rms_db[am].mean()), quiet, loud) if am.any() else 0.0
        score = 0.7 * ts + 0.3 * en
        if score > 0.25:
            cands.append({"start": round(s, 3), "end": round(e, 3), "score": round(score, 3),
                          "kind": "statement", "text": text.strip()[:200],
                          "reason": "Quotable line" + (" with a question" if "?" in text else "") + f" (hook score {ts:.2f})"})
    for sh in shots:
        if sh["motion"] > 0.5 and sh["quality"] > 0.35:
            t = sh["motion_peak_t"]
            s = max(sh["start"], t - 1.2)
            e = min(sh["end"], s + 2.5)
            cands.append({"start": round(s, 3), "end": round(e, 3), "score": round(0.55 * sh["motion"] + 0.25 * sh["quality"] + 0.2 * sh["emotion"], 3),
                          "kind": "action", "text": "", "shot_id": sh["id"],
                          "reason": f"Action peak (motion {sh['motion']:.2f}) at {t:.1f}s"})
        elif sh["quality"] > 0.7 and sh["motion"] < 0.3 and sh["speech_coverage"] < 0.2:
            cands.append({"start": sh["usable_start"], "end": min(sh["usable_end"], sh["usable_start"] + 3.5),
                          "score": round(0.5 * sh["quality"], 3), "kind": "scenic", "text": "", "shot_id": sh["id"],
                          "reason": f"Clean, well-exposed establishing shot (quality {sh['quality']:.2f})"})
    cands.sort(key=lambda c: c["score"], reverse=True)
    out: list[dict] = []
    for c in cands:
        if all(_overlap(c["start"], c["end"], o["start"], o["end"]) < 0.5 for o in out):
            out.append(c)
        if len(out) >= top:
            break
    return out


def merge_ranges(ranges: Iterable[Iterable[float]], gap: float = 0.3) -> list[list[float]]:
    rs = sorted([float(a), float(b)] for a, b in ranges if b > a)
    out: list[list[float]] = []
    for a, b in rs:
        if out and a - out[-1][1] <= gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [[round(a, 3), round(b, 3)] for a, b in out]


def summarize(shots: list[dict], speech_ranges: list[list[float]], duration: float) -> dict:
    if not shots:
        return {"speech_ratio": 0.0, "motion_mean": 0.0, "face_ratio": 0.0, "energy_mean": 0.0,
                "content_type": "unknown", "mood": "neutral"}
    total = sum(s["duration"] for s in shots) or 1.0
    w = lambda k: sum(s[k] * s["duration"] for s in shots) / total  # noqa: E731
    speech_ratio = min(1.0, sum(b - a for a, b in speech_ranges) / duration) if duration else 0.0
    motion_mean = w("motion")
    face_vals = [(s["faces"] or 0.0) * s["duration"] for s in shots if s["faces"] is not None]
    face_ratio = (sum(face_vals) / total) if face_vals else 0.0
    energy_mean = w("audio_energy")
    if speech_ratio > 0.5 and face_ratio > 0.3:
        ctype = "talking_head"
    elif speech_ratio > 0.5:
        ctype = "narration"
    elif motion_mean > 0.5:
        ctype = "action"
    elif speech_ratio < 0.15 and motion_mean < 0.3:
        ctype = "scenic"
    else:
        ctype = "mixed"
    if motion_mean > 0.5 or energy_mean > 0.7:
        mood = "energetic"
    elif motion_mean < 0.2 and energy_mean < 0.4:
        mood = "calm"
    else:
        mood = "balanced"
    return {"speech_ratio": round(speech_ratio, 3), "motion_mean": round(motion_mean, 3),
            "face_ratio": round(face_ratio, 3), "energy_mean": round(energy_mean, 3),
            "content_type": ctype, "mood": mood}


# ── optional face detection ─────────────────────────────────────────────────

def detect_faces(path: str, shots_in: list[dict]) -> dict[str, dict]:
    """Haar-cascade face presence + horizontal centre per shot (OpenCV optional)."""
    try:
        import cv2  # type: ignore
    except Exception:
        return {}
    try:
        cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    except AttributeError:  # OpenCV builds without the Haar cascade API
        return {}
    out: dict[str, dict] = {}
    for sc in shots_in[:200]:
        s, e = float(sc["start_time"]), float(sc["end_time"])
        hits, centers, n = 0, [], 0
        for frac in (0.3, 0.7):
            t = s + (e - s) * frac
            res = subprocess.run(
                [settings.ffmpeg_bin, "-v", "error", "-ss", f"{t:.3f}", "-i", path, "-frames:v", "1",
                 "-vf", "scale=320:-2", "-f", "image2pipe", "-vcodec", "png", "-"],
                capture_output=True, timeout=30,
            )
            if res.returncode != 0 or not res.stdout:
                continue
            img = cv2.imdecode(np.frombuffer(res.stdout, np.uint8), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            n += 1
            found = cascade.detectMultiScale(img, scaleFactor=1.15, minNeighbors=5, minSize=(24, 24))
            if len(found):
                hits += 1
                x, y, w, h = max(found, key=lambda r: r[2] * r[3])
                centers.append((x + w / 2) / img.shape[1])
        if n:
            out[str(sc.get("id"))] = {
                "ratio": round(hits / n, 3),
                "center_x": round(float(np.mean(centers)), 3) if centers else None,
            }
    return out


# ── orchestration ───────────────────────────────────────────────────────────

def analyze_video(path: str, scenes: list[dict], transcript: list[dict], media: dict) -> dict:
    """
    Full analysis. `scenes` are dicts with id/scene_number/start_time/end_time
    (+ description/visual_tags from the vision pass); `transcript` items have
    start/end/text(/words).
    """
    duration = float(media.get("duration") or 0.0) or (scenes[-1]["end_time"] if scenes else 0.0)
    try:
        frames, times = sample_gray_frames(path, duration)
        sig = frame_signals(frames)
        sample_fps = round(len(times) / duration, 3) if duration else 0.0
    except Exception as exc:
        logger.warning(f"Frame sampling failed (analysis continues without visual signals): {exc}")
        times, sig, sample_fps = np.zeros(0), frame_signals(np.zeros((0, GRAY_H, GRAY_W), np.uint8)), 0.0
    rms = audio_rms_db(path) if media.get("has_audio") else np.zeros(0)
    faces = detect_faces(path, scenes) if media.get("has_video", True) else {}

    shots = build_shots(scenes, times, sig, rms, transcript, faces, float(media.get("fps") or 30.0))
    speech_ranges = merge_ranges([[t["start"], t["end"]] for t in transcript])
    result = {
        "version": ANALYSIS_VERSION,
        "media": media,
        "sample_fps": sample_fps,
        "face_detection": bool(faces),
        "shots": shots,
        "speech_ranges": speech_ranges,
        "silences": silence_ranges(rms),
        "audio_peaks": audio_peaks(rms),
        "hook_candidates": hook_candidates(shots, transcript, rms),
        "black_ranges": ranges_where(sig["brightness"] < 0.03, 1 / sample_fps, 0.4) if sample_fps else [],
    }
    result.update(summarize(shots, speech_ranges, duration))
    logger.info(
        f"Analysis: {len(shots)} shots, speech {result['speech_ratio']:.0%}, "
        f"motion {result['motion_mean']:.2f}, type {result['content_type']}"
    )
    return result


def shot_score(shot: dict, weights: Any) -> float:
    """Template-weighted usefulness of a shot (0-1)."""
    w = weights
    faces = shot.get("faces") or 0.0
    parts = [
        (w.speech, shot["speech_coverage"]),
        (w.motion, shot["motion"]),
        (w.faces, faces),
        (w.quality, shot["quality"]),
        (w.emotion, shot["emotion"]),
        (w.novelty, 1.0 if shot.get("tags") or shot.get("description") else 0.5),
    ]
    total_w = sum(p[0] for p in parts) or 1.0
    score = sum(a * b for a, b in parts) / total_w
    if "black" in shot["flags"]:
        score *= 0.05
    return float(round(score, 4))


def nan_safe(x: float) -> float:
    return 0.0 if (x is None or (isinstance(x, float) and math.isnan(x))) else x
