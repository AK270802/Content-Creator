"""
Beat analysis and beat-aligned editing.

detect_beats()       BPM, beat times, downbeats (bar starts), onset strength and
                     coarse sections (intro / build / drop / breakdown / outro).
                     Uses librosa when installed, otherwise a NumPy spectral-flux
                     + autocorrelation tracker (no GPU, no extra binaries).
choose_music_offset() where in the track the edit should start so a drop or
                     downbeat lands on a meaningful moment.
align_cuts_to_beats() nudges cut points onto nearby beats without breaking
                     words/sentences or shot bounds. Storytelling wins: a cut
                     that would split speech is left where it is.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass

import numpy as np
from loguru import logger

from app.config import settings

SR = 22050
HOP = 512


@dataclass
class BeatGrid:
    bpm: float
    beats: list[float]
    downbeats: list[float]
    sections: list[dict]
    duration: float
    method: str

    def to_dict(self) -> dict:
        return {"bpm": self.bpm, "beats": self.beats, "downbeats": self.downbeats,
                "sections": self.sections, "duration": self.duration, "method": self.method}

    @classmethod
    def from_dict(cls, d: dict) -> "BeatGrid":
        return cls(bpm=float(d["bpm"]), beats=list(d["beats"]), downbeats=list(d.get("downbeats") or []),
                   sections=list(d.get("sections") or []), duration=float(d.get("duration") or 0.0),
                   method=d.get("method", "cached"))


def load_mono(path: str, sr: int = SR) -> np.ndarray:
    res = subprocess.run(
        [settings.ffmpeg_bin, "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
        capture_output=True, timeout=300,
    )
    if res.returncode != 0:
        raise RuntimeError(f"audio decode failed: {res.stderr[-300:]!r}")
    return np.frombuffer(res.stdout, dtype=np.float32).copy()


def onset_envelope(y: np.ndarray, sr: int = SR, hop: int = HOP, n_fft: int = 2048) -> np.ndarray:
    """Half-wave rectified spectral flux on a log-magnitude spectrogram."""
    if y.size < n_fft:
        return np.zeros(0)
    n = 1 + (y.size - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n)[:, None]
    frames = y[idx] * np.hanning(n_fft)[None, :]
    mag = np.abs(np.fft.rfft(frames, axis=1))
    logmag = np.log1p(100 * mag)
    flux = np.maximum(0.0, np.diff(logmag, axis=0)).sum(axis=1)
    flux = np.concatenate([[0.0], flux])
    if flux.max() > 0:
        flux = flux / flux.max()
    return flux


def estimate_tempo(env: np.ndarray, sr: int = SR, hop: int = HOP, lo: float = 60, hi: float = 180) -> float:
    if env.size < 16:
        return 120.0
    # smooth so impulses that fall between frames still correlate at the true period
    k = np.hanning(7)
    e = np.convolve(env, k / k.sum(), mode="same")
    e = e - e.mean()
    ac = np.correlate(e, e, mode="full")[e.size - 1:]
    fps = sr / hop
    lags = np.arange(ac.size)
    bpms = 60.0 * fps / np.maximum(lags, 1)
    mask = (bpms >= lo) & (bpms <= hi)
    if not mask.any():
        return 120.0
    # Prefer tempos near 120 slightly (log-Gaussian prior) to resolve octave errors
    prior = np.exp(-0.5 * (np.log2(bpms[mask] / 120.0) / 0.9) ** 2)
    best = lags[mask][int(np.argmax(ac[mask] * prior))]
    return float(round(60.0 * fps / best, 2))


def track_beats(env: np.ndarray, bpm: float, sr: int = SR, hop: int = HOP) -> np.ndarray:
    """Pick the beat-grid phase that best matches onsets, then refine each beat locally."""
    fps = sr / hop
    period = 60.0 * fps / bpm
    if env.size == 0 or period <= 1:
        return np.zeros(0)
    best_phase, best_score = 0.0, -1.0
    for phase in np.linspace(0, period, num=max(8, int(period)), endpoint=False):
        pos = np.arange(phase, env.size, period).astype(int)
        score = env[pos].sum()
        if score > best_score:
            best_phase, best_score = phase, score
    pos = np.arange(best_phase, env.size, period)
    refined = []
    win = max(1, int(period * 0.12))
    for p in pos:
        i = int(round(p))
        a, b = max(0, i - win), min(env.size, i + win + 1)
        refined.append(a + int(np.argmax(env[a:b])) if b > a else i)
    return np.array(refined) / fps


def find_downbeats(beats: np.ndarray, env_at_beats: np.ndarray, meter: int = 4) -> list[float]:
    if beats.size == 0:
        return []
    scores = [env_at_beats[k::meter].sum() for k in range(meter)]
    k = int(np.argmax(scores))
    return [round(float(t), 3) for t in beats[k::meter]]


def find_sections(y: np.ndarray, sr: int, duration: float, window: float = 2.0) -> list[dict]:
    """Coarse energy sections: intro, build, drop, breakdown, outro."""
    hop = int(sr * window)
    n = y.size // hop
    if n < 3:
        return [{"label": "body", "start": 0.0, "end": round(duration, 3), "energy": 0.5}]
    rms = np.sqrt((y[: n * hop].reshape(n, hop) ** 2).mean(axis=1))
    rms = rms / (rms.max() or 1.0)
    smooth = np.convolve(rms, np.ones(3) / 3, mode="same")
    sections = []
    drop_idx = int(np.argmax(np.diff(smooth, prepend=smooth[0])))  # biggest jump up
    for i, v in enumerate(smooth):
        t0, t1 = i * window, min(duration, (i + 1) * window)
        if i == drop_idx and v > 0.6:
            label = "drop"
        elif i < 2 and v < 0.55:
            label = "intro"
        elif i >= n - 2 and v < 0.55:
            label = "outro"
        elif i < drop_idx and v > smooth[max(0, i - 1)]:
            label = "build"
        elif v < 0.35:
            label = "breakdown"
        else:
            label = "body"
        if sections and sections[-1]["label"] == label:
            sections[-1]["end"] = round(t1, 3)
        else:
            sections.append({"label": label, "start": round(t0, 3), "end": round(t1, 3), "energy": round(float(v), 3)})
    return sections


def detect_beats(path: str) -> BeatGrid:
    y = load_mono(path)
    duration = y.size / SR
    try:
        import librosa  # type: ignore

        tempo, frames = librosa.beat.beat_track(y=y, sr=SR, hop_length=HOP)
        beats = librosa.frames_to_time(frames, sr=SR, hop_length=HOP)
        env = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)
        bpm = float(np.atleast_1d(tempo)[0])
        method = "librosa"
    except Exception:
        env = onset_envelope(y)
        bpm = estimate_tempo(env)
        beats = track_beats(env, bpm)
        method = "numpy"
    fps = SR / HOP
    idx = np.clip((np.asarray(beats) * fps).astype(int), 0, max(0, len(env) - 1))
    env_at = env[idx] if len(env) else np.zeros(len(beats))
    grid = BeatGrid(
        bpm=round(bpm, 2),
        beats=[round(float(t), 3) for t in beats],
        downbeats=find_downbeats(np.asarray(beats), env_at),
        sections=find_sections(y, SR, duration),
        duration=round(duration, 3),
        method=method,
    )
    logger.info(f"Beat analysis ({method}): {grid.bpm} BPM, {len(grid.beats)} beats, {len(grid.sections)} sections")
    return grid


def choose_music_offset(grid: BeatGrid, edit_duration: float, accent_time: float | None) -> tuple[float, str]:
    """
    Start point in the track. If the track has a drop and the edit has an
    accent (e.g. end of the hook), line the drop up with it; otherwise start
    on the first downbeat. Always leaves enough track to cover the edit.
    """
    latest = max(0.0, grid.duration - edit_duration)
    drop = next((s for s in grid.sections if s["label"] == "drop"), None)
    if drop and accent_time is not None:
        off = drop["start"] - accent_time
        if 0 <= off <= latest:
            return round(off, 3), f"Drop at {drop['start']:.1f}s in the track lands on the edit's accent at {accent_time:.1f}s"
    first = grid.downbeats[0] if grid.downbeats else (grid.beats[0] if grid.beats else 0.0)
    off = min(first, latest)
    return round(off, 3), "Starts on the first downbeat"


def align_cuts_to_beats(
    items: list,               # TimelineItem list, already validated, positions computed
    grid: BeatGrid,
    music_offset: float,
    strength: float,
    transcript: list[dict],
    shot_bounds: dict[str, tuple[float, float]],
    min_len: float = 0.35,
) -> dict:
    """
    Move each cut to the nearest beat when it is close enough. The tolerance
    grows with `strength` (0..1). A cut is skipped when moving it would cut a
    word, leave the shot, or make a clip too short.
    """
    from app.services.creative.validator import boundary_in_speech, compute_timeline_positions

    stats = {"aligned": 0, "total": max(0, len(items) - 1), "skipped_speech": 0, "skipped_bounds": 0}
    if strength <= 0 or not grid.beats or len(items) < 2:
        return stats
    period = 60.0 / grid.bpm if grid.bpm else 0.5
    tol = period * (0.15 + 0.45 * strength)
    beats_tl = np.array([b - music_offset for b in (grid.downbeats if strength > 0.85 and grid.downbeats else grid.beats)])
    all_beats_tl = np.array([b - music_offset for b in grid.beats])
    compute_timeline_positions(items)
    for i in range(len(items) - 1):
        it = items[i]
        boundary = it.timeline_end if items[i + 1].transition_in == "cut" else items[i + 1].timeline_start
        pool = beats_tl if beats_tl.size else all_beats_tl
        cand = pool[(pool > it.timeline_start + min_len)]
        if cand.size == 0:
            continue
        j = int(np.argmin(np.abs(cand - boundary)))
        delta = float(cand[j] - boundary)
        if abs(delta) > tol and pool is beats_tl and all_beats_tl.size:
            cand2 = all_beats_tl[(all_beats_tl > it.timeline_start + min_len)]
            j = int(np.argmin(np.abs(cand2 - boundary)))
            delta = float(cand2[j] - boundary)
        if abs(delta) < 0.02 or abs(delta) > tol:
            continue
        new_src_end = it.source_end + delta * it.speed
        lo, hi = shot_bounds.get(it.shot_id, (it.source_start, it.source_end))
        if new_src_end > hi or new_src_end - it.source_start < min_len:
            stats["skipped_bounds"] += 1
            continue
        if transcript and (boundary_in_speech(new_src_end, transcript) or
                           (delta < 0 and any(seg["start"] < it.source_end and seg["end"] > new_src_end for seg in transcript))):
            stats["skipped_speech"] += 1
            continue
        it.source_end = round(new_src_end, 3)
        it.beat_aligned = True
        stats["aligned"] += 1
        compute_timeline_positions(items)
    return stats


def beat_times_in(grid: BeatGrid, offset: float, start: float, end: float, downbeats_only: bool = False) -> list[float]:
    src = grid.downbeats if downbeats_only and grid.downbeats else grid.beats
    return [round(b - offset, 3) for b in src if start <= b - offset < end]


# ── beat-driven re-timing (montage templates) ───────────────────────────────

_BEAT_CHOICES = {
    "hook": (2, 4), "build": (2, 4, 8), "reveal": (2, 4), "action": (2, 3),
    "payoff": (4, 8), "ending": (4, 8), "setup": (4, 8), "reaction": (2, 3, 4, 8),
    "collage": (2, 4), "burst": (1, 2),
}


def beats_per_shot(role: str, frac_in_section: float, energy: float, period: float, shot_min: float,
                   planned: float | None = None) -> int:
    """
    How many beats a shot holds. Each section has its own vocabulary - the
    build holds 4-8 beats early and tightens to 2-4 approaching the drop, the
    drop and post-drop run 1-2 beats, the hero holds a bar or two - and within
    it the count nearest the planned shot length wins, so the planner's
    accelerating rhythm survives the snap. A very energetic music section
    pushes post-drop shots to a single beat.
    """
    choices = _BEAT_CHOICES.get(role, (1, 2, 4))
    if role == "build" and frac_in_section >= 0.5:
        choices = tuple(c for c in choices if c <= 4)
    ok = [c for c in choices if c * period >= shot_min * 0.95] or [max(choices) * 2]
    if planned is None:
        return ok[0]
    # Shortening is penalised more than lengthening so the snap doesn't
    # collapse the planned rhythm into one-beat flicker (and the edit length).
    def cost(c: int) -> float:
        d = c * period - planned
        return -d * 1.8 if d < 0 else d
    return min(ok, key=lambda c: (cost(c), c))


def _section_energy(grid: BeatGrid, t_track: float) -> float:
    for s in grid.sections:
        if s["start"] <= t_track < s["end"]:
            return float(s.get("energy") or 0.5)
    return 0.5


def retime_to_beats(
    items: list,
    grid: BeatGrid,
    music_offset: float,
    strength: float,
    transcript: list[dict],
    shot_bounds: dict[str, tuple[float, float]],
    *,
    speech_safe: bool = True,
    shot_min: float = 0.35,
    bpm_range: tuple[float, float] | None = None,
) -> dict:
    """
    Re-time every shot so each cut lands ON the beat grid (not merely near it):
    each shot holds 1, 2 or 4 beats depending on its section (see
    beats_per_shot). A shot is lengthened/shortened inside its shot bounds;
    when it can't hold the wanted count it tries fewer beats, then leaves the
    cut where it is. With `speech_safe`, shots containing dialogue are never
    re-timed. The final shot keeps its length (it carries the ending).
    """
    from app.services.creative.validator import compute_timeline_positions, speech_inside

    stats = {"mode": "retime", "aligned": 0, "total": max(0, len(items) - 1), "skipped_speech": 0,
             "skipped_bounds": 0, "beats_per_shot": []}
    if strength <= 0 or not grid.beats or len(items) < 2 or not grid.bpm:
        return stats
    period = 60.0 / grid.bpm
    beats_tl = np.array(sorted(b - music_offset for b in grid.beats))
    if bpm_range and grid.bpm < bpm_range[0] / 1.5 and grid.bpm * 2 <= bpm_range[1] * 1.1 and beats_tl.size > 1:
        # tracker locked to half tempo: cut on the eighth-note grid the template expects
        mids = (beats_tl[:-1] + beats_tl[1:]) / 2
        beats_tl = np.sort(np.concatenate([beats_tl, mids]))
        period /= 2
        stats["tempo_doubled"] = True
    compute_timeline_positions(items)
    n_build = sum(1 for it in items if it.role == "build")
    k_build = 0
    for i in range(len(items) - 1):
        it, nxt = items[i], items[i + 1]
        if it.role == "build":
            k_build += 1
        if speech_safe and transcript and speech_inside(it.source_start, it.source_end, transcript):
            stats["skipped_speech"] += 1
            stats["beats_per_shot"].append(None)
            continue
        td = nxt.transition_duration if nxt.transition_in != "cut" else 0.0
        frac = (k_build - 1) / max(1, n_build - 1) if it.role == "build" else 0.0
        energy = _section_energy(grid, it.timeline_start + music_offset)
        role = it.category if it.category in ("collage", "burst") else it.role
        want = beats_per_shot(role, frac, energy, period, shot_min, planned=it.out_duration)
        lo, hi = shot_bounds.get(it.shot_id, (it.source_start, it.source_end))
        others = [(o.source_start, o.source_end) for o in items if o is not it and o.shot_id == it.shot_id]
        done = False
        for n in dict.fromkeys([want, max(1, want // 2), want * 2]):
            if n * period < shot_min * 0.95:
                continue
            # the cut (next clip's start) goes on the beat nearest start + n beats
            ideal = it.timeline_start + n * period
            cand = beats_tl[beats_tl > it.timeline_start + shot_min * 0.9]
            if cand.size == 0:
                break
            beat = float(cand[int(np.argmin(np.abs(cand - ideal)))])
            out_dur = beat - it.timeline_start + td
            src_dur = out_dur * it.speed
            s, e = it.source_start, it.source_start + src_dur
            if e > hi:  # slide the window back inside the shot
                s, e = hi - src_dur, hi
            if s < lo:
                continue
            if any(min(e, b) - max(s, a) > 0.05 for a, b in others):
                continue
            it.source_start, it.source_end = round(s, 3), round(e, 3)
            it.beat_aligned = True
            stats["aligned"] += 1
            stats["beats_per_shot"].append(n)
            compute_timeline_positions(items)
            done = True
            break
        if not done:
            stats["skipped_bounds"] += 1
            stats["beats_per_shot"].append(None)
    return stats


def lock_drop(grid: BeatGrid, offset: float, drop_tl: float | None, edit_duration: float) -> tuple[float, str | None]:
    """
    After re-timing, shift the music start by a whole number of beats so the
    track's drop lands exactly on the edit's drop cut (cuts stay on the grid).
    """
    drop = next((s for s in grid.sections if s["label"] == "drop"), None)
    if drop is None or drop_tl is None or not grid.bpm:
        return offset, None
    period = 60.0 / grid.bpm
    delta = (drop["start"] - offset) - drop_tl          # where the drop is now vs where we want it
    k = round(delta / period)
    new = offset + k * period
    if k == 0 or not (0.0 <= new <= max(0.0, grid.duration - edit_duration)):
        return offset, None
    return round(new, 3), f"Music shifted {k:+d} beats so the track's drop lands on the drop cut at {drop_tl:.1f}s"


def remap_plan_times(plan, before: list[tuple[float, float]], old_total: float) -> None:
    """
    Keep sound cues and text events attached to the shot they were written
    for after re-timing: each time keeps its offset from the nearest item start
    (a riser stays exactly 1.6s before the drop); end-anchored events
    (closing title, CTA) stay anchored to the end.
    """
    from app.services.creative.validator import compute_timeline_positions

    new_total = compute_timeline_positions(plan.timeline)
    starts_old = [b[0] for b in before]
    starts_new = [it.timeline_start for it in plan.timeline]
    if not starts_old or len(starts_old) != len(starts_new):
        return

    def move(t: float) -> float:
        k = int(np.argmin([abs(t - s) for s in starts_old]))
        return round(max(0.0, starts_new[k] + (t - starts_old[k])), 3)

    for c in plan.sound_design:
        if c.kind == "riser":   # a riser is anchored by its END (the cut it builds into)
            c.time = round(max(0.0, move(c.time + 1.6) - 1.6), 3)
        else:
            c.time = move(c.time)
    for ev in plan.typography.events:
        if abs(ev.start + ev.duration - old_total) < 0.6 or ev.start > old_total - 3.0:
            ev.start = round(max(0.0, new_total - (old_total - ev.start)), 3)
        else:
            ev.start = move(ev.start)
