"""
Creative planner.

1. `deterministic_plan` builds a complete, footage-specific plan from the
   analysis and the template config alone (always available, no LLM).
2. `llm_plan` asks the configured planning model to act as creative director,
   giving it the template config, the analysis, the transcript and the
   deterministic draft. Its JSON is merged onto the draft and validated.
3. `generate_creative_plan` runs 2 → validate, retries the LLM once with the
   validation error, and falls back to 1 if the model is unavailable/invalid.

Precedence (highest first): explicit user instructions and safety rules →
platform/output constraints → template direction → footage analysis →
general defaults.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any

from loguru import logger

from app.config import settings
from app.services.creative.analysis import shot_score, hook_text_score
from app.services.creative.plan_schema import (
    CreativePlan, TimelineItem, HookPlan, NarrativeBeat, MusicBrief, MusicSection, BeatSyncPlan,
    SoundCue, TypographyPlan, TextEvent, VisualPlan, EndingPlan, ThumbnailConcept, OutputSpec,
    LLM_PLAN_SHAPE,
)
from app.services.creative.templates import Template, with_overrides, SUPPORTED_SFX
from app.services.creative.validator import validate_and_repair, PlanInvalid, coerce_llm_json, compute_timeline_positions

PLATFORM_LIMITS = {
    "tiktok": 180, "youtube_shorts": 60, "instagram_reels": 90, "facebook_reels": 90,
    "youtube": 3600, "linkedin": 600, "instagram_feed": 60, "instagram_portrait": 60,
}
ASPECT_SIZES = {"16:9": (1920, 1080), "9:16": (1080, 1920), "1:1": (1080, 1080), "4:5": (1080, 1350)}
_STOP = set("""a an the and or but if then so of to in on at for with from by as is are was were be been
being it its this that these those i you he she we they me him her us them my your our their not no do does
did have has had just very really can will would should could about into over than too also there here what
which who whom when where why how all any some more most such only own same other up down out off again
gonna wanna like um uh yeah okay ok""".split())


_FILLERS = {"um", "uh", "erm", "hmm", "like", "basically", "literally", "actually", "so", "yeah", "okay", "ok",
            "right", "kinda", "sorta", "know", "mean", "anyway"}


def filler_ratio(text: str) -> float:
    words = [w.lower().strip("'’") for w in re.findall(r"[A-Za-z']+", text or "")]
    if not words:
        return 1.0
    return sum(1 for w in words if w in _FILLERS) / len(words)


@dataclass
class PlanContext:
    video_id: str
    title: str
    analysis: dict
    transcript: list[dict]
    template: Template
    template_reason: str = ""
    options: dict = field(default_factory=dict)
    goal: str | None = None
    style_hints: list[str] = field(default_factory=list)
    brand: dict | None = None


@dataclass
class Unit:
    shot_id: str
    start: float
    end: float
    score: float
    kind: str           # speech | visual
    text: str = ""
    role: str = "support"
    peak: float | None = None

    @property
    def duration(self) -> float:
        return self.end - self.start


def fmt(t: float) -> str:
    t = max(0.0, t)
    return f"{int(t // 60)}:{int(t % 60):02d}"


def _seed(*parts: Any) -> int:
    return int(hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def resolve_template(ctx: PlanContext) -> Template:
    o = ctx.options
    return with_overrides(
        ctx.template,
        intensity=o.get("intensity"),
        aspect=o.get("aspect_ratio"),
        target_duration=o.get("target_duration"),
        captions=o.get("captions"),
        music=None if o.get("music_preference") not in ("none", "off", False) else False,
    )


def is_montage(t: Template, analysis: dict) -> bool:
    """Music-led edit: the template says so, or the footage has (almost) no dialogue to follow."""
    return t.dialogue_policy == "music_first" or float(analysis.get("speech_ratio") or 0.0) < 0.1


def footage_target(t: Template, src: float, analysis: dict, explicit: float | None = None) -> tuple[float, str]:
    """
    Target length relative to the footage, not the template's nominal length.

    An explicit user target always wins (bounded by the footage). Otherwise a
    music-led montage keeps roughly the strongest 35-55% of the source (faster
    templates keep less), a dialogue edit keeps 60-80% (dead air, filler and
    the weaker lines go), never below ~8s, and the template's own target and
    range cap it for long footage.
    """
    lo_t, hi_t = float(t.duration_range[0]), float(t.duration_range[1])
    if explicit:
        tgt = min(float(explicit), src) if src else float(explicit)
        return round(tgt, 2), f"your requested {float(explicit):.0f}s"
    if not src:
        return float(t.target_duration), "the template's target"
    if t.bursts:  # creator beat edit: footage is reused across collages/bursts, so it runs longer
        tgt = min(max(src * 0.6, 14.0), float(t.target_duration), src * 0.9 if src > 10 else src)
        return round(tgt, 2), "a beat edit needs room for an intro and at least two calm/explode cycles"
    if is_montage(t, analysis):
        pace = min(1.0, max(0.0, (t.pacing.cuts_per_minute - 14.0) / (55.0 - 14.0)))
        ratio = 0.55 - 0.20 * pace
        floor = max(8.0, min(lo_t, src * 0.55))
        why = f"a music-led cut keeps the strongest ~{ratio:.0%} of the footage"
    else:
        ratio = 0.8 if t.dialogue_policy == "preserve" else 0.68
        floor = max(8.0, min(lo_t, src * ratio))
        why = f"dead air, filler and weaker lines go, keeping ~{ratio:.0%}"
    tgt = max(src * ratio, floor)
    tgt = min(tgt, float(t.target_duration), hi_t)
    tgt = min(tgt, src * 0.9 if src > 10 else src)
    return round(max(min(src, 3.0), tgt), 2), why


def resolve_output(t: Template, ctx: PlanContext) -> OutputSpec:
    o = ctx.options
    aspect = o.get("aspect_ratio") or t.default_aspect
    from app.services.creative.framing import aspect_size
    w, h = ASPECT_SIZES.get(aspect) or aspect_size(aspect) or ASPECT_SIZES["16:9"]
    platform = o.get("platform") or (t.platforms[0] if t.platforms else None)
    src = float((ctx.analysis.get("media") or {}).get("duration") or 0.0)
    explicit = float(o["target_duration"]) if o.get("target_duration") else None
    target, _ = footage_target(t, src, ctx.analysis, explicit)
    hi = float(t.duration_range[1])
    if platform in PLATFORM_LIMITS:
        hi = min(hi, PLATFORM_LIMITS[platform])
    if explicit:
        hi = max(hi, explicit * 1.1) if platform not in PLATFORM_LIMITS else min(PLATFORM_LIMITS[platform], max(hi, explicit * 1.1))
    else:
        # derived targets are editorial decisions: don't let a plan drift back to "keep everything"
        hi = min(hi, max(target * 1.3, target + 4.0))
    target = min(target, hi, src or target)
    return OutputSpec(aspect=aspect, width=w, height=h, fps=settings.render_fps, platform=platform,
                      target_duration=round(target, 2), min_duration=round(min(float(t.duration_range[0]), max(3.0, target * 0.7)), 2),
                      max_duration=round(hi, 2))


# ── units ───────────────────────────────────────────────────────────────────

def build_units(ctx: PlanContext, t: Template) -> list[Unit]:
    shots = ctx.analysis.get("shots", [])
    speech_led = t.dialogue_policy != "music_first"
    units: list[Unit] = []
    src_dur = float((ctx.analysis.get("media") or {}).get("duration") or 0.0) or (shots[-1]["end"] if shots else 0.0)
    speech_shots: set[str] = set()
    if speech_led and ctx.transcript:
        # Sentence units are built from the transcript, not per shot, so a line
        # that crosses a scene change is never split into fragments.
        merged: list[list[float]] = []
        for seg in sorted(ctx.transcript, key=lambda s: s["start"]):
            s, e = max(0.0, seg["start"] - 0.08), min(src_dur, seg["end"] + 0.15)
            if e - s < 0.2:
                continue
            if merged and (s - merged[-1][1] < 0.25 or merged[-1][1] - merged[-1][0] < 1.2):
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        for s, e in merged:
            mid = (s + e) / 2
            sh = next((x for x in shots if x["start"] <= mid < x["end"]), None)
            if sh is None or "black" in sh["flags"]:
                continue
            if sh["speech_coverage"] > 0.3:
                speech_shots.add(sh["id"])
            text = " ".join(seg["text"] for seg in ctx.transcript if seg["start"] < e and seg["end"] > s)
            ts = hook_text_score(text)
            length_ok = 1.0 if 1.2 <= e - s <= 12 else 0.6
            base = shot_score(sh, t.selection)
            score = 0.6 * base + 0.3 * ts + 0.1 * length_ok
            fill = filler_ratio(text)
            if fill > 0.25:  # "um, so, like, you know…" — weaker than a clean line
                score *= max(0.45, 1.0 - fill)
            units.append(Unit(sh["id"], round(s, 3), round(e, 3), round(score, 4),
                              "speech", text.strip(), "dialogue"))
    for sh in shots:
        if "black" in sh["flags"] or sh["id"] in speech_shots:
            continue
        base = shot_score(sh, t.selection)
        lo, hi = sh["usable_start"], sh["usable_end"]
        if hi - lo < 0.3:
            continue
        # Visual units: a window around the motion peak, plus spaced extra
        # windows for long shots so montages can draw several moments from them.
        span = hi - lo
        win = min(span, t.pacing.shot_max)
        peak = sh["motion_peak_t"]
        first_s = min(max(lo, peak - win / 2), hi - win)
        windows = [(first_s, first_s + win)]
        if span > win * 1.6:
            n = min(3, int(span // win))
            for k in range(n):
                s = lo + k * (span - win) / max(1, n - 1) if n > 1 else lo
                if all(abs(s - w0) > win * 0.6 for w0, _ in windows):
                    windows.append((s, s + win))
        for k, (s, e) in enumerate(windows):
            units.append(Unit(sh["id"], round(s, 3), round(e, 3), round(base * (1.0 if k == 0 else 0.85), 4),
                              "visual", sh.get("description", "")[:120], sh["role_hint"], peak))
    return units


# ── hook / ending selection ────────────────────────────────────────────────

def pick_hook(units: list[Unit], ctx: PlanContext, t: Template) -> tuple[Unit | None, str]:
    if not units:
        return None, ""
    a = ctx.analysis
    shots = {s["id"]: s for s in a.get("shots", [])}
    src_dur = float((a.get("media") or {}).get("duration") or 0.0) or max(u.end for u in units)
    speech = [u for u in units if u.kind == "speech"]
    visual = [u for u in units if u.kind == "visual"]
    strat = t.hook
    if strat in ("strongest_statement", "question") and speech:
        key = (lambda u: hook_text_score(u.text) + (0.3 if "?" in u.text else 0) + 0.2 * u.score) if strat == "question" \
            else (lambda u: hook_text_score(u.text) + 0.4 * u.score)
        u = max(speech, key=key)
        return u, f"Strongest {'question' if strat == 'question' else 'statement'} in the footage: \"{u.text[:90]}\""
    if strat == "biggest_action" and visual:
        u = max(visual, key=lambda u: shots[u.shot_id]["motion"] * 0.7 + u.score * 0.3)
        return u, f"Highest-motion moment (motion {shots[u.shot_id]['motion']:.2f}) at {fmt(u.peak or u.start)}"
    if strat == "scenic_establish" and visual:
        u = max(visual, key=lambda u: shots[u.shot_id]["quality"] * (1.2 if shots[u.shot_id]["role_hint"] == "establishing" else 1.0))
        return u, f"Cleanest establishing image (quality {shots[u.shot_id]['quality']:.2f}) at {fmt(u.start)}"
    if strat == "emotional_peak":
        u = max(units, key=lambda u: shots[u.shot_id]["emotion"] + 0.2 * u.score)
        return u, f"Emotional peak (energy {shots[u.shot_id]['audio_energy']:.2f}) at {fmt(u.start)}"
    if strat in ("result_first", "reveal_tease"):
        late = [u for u in units if u.start >= src_dur * 0.5] or units
        u = max(late, key=lambda u: u.score + 0.3 * shots[u.shot_id]["emotion"])
        verb = "Result shown first" if strat == "result_first" else "Teases the reveal"
        return u, f"{verb}: borrows {fmt(u.start)} from the second half to open an open loop"
    u = max(units, key=lambda u: u.score)
    return u, f"Best-scoring moment at {fmt(u.start)}"


def _trim_to(u: Unit, length: float, around: float | None) -> tuple[float, float]:
    if u.kind == "speech" or u.duration <= length:
        return u.start, u.end
    c = around if around is not None else (u.start + u.end) / 2
    s = min(max(u.start, c - length / 2), u.end - length)
    return round(s, 3), round(s + length, 3)


def _shot_lengths(t: Template, n: int, seed: int) -> list[float]:
    base = min(max(60.0 / max(t.pacing.cuts_per_minute, 1.0), t.pacing.shot_min), t.pacing.shot_max)
    out = []
    for i in range(n):
        x = i / max(1, n - 1)
        if t.pacing.rhythm == "accelerating":
            f = 1.4 - 0.7 * x
        elif t.pacing.rhythm == "breathing":
            f = 1.45 if i % 3 == 2 else 0.85
        elif t.pacing.rhythm == "varied":
            f = 0.7 + 0.6 * (((seed >> (i % 24)) & 7) / 7)
        else:
            f = 1.0
        out.append(min(max(base * f, t.pacing.shot_min), t.pacing.shot_max))
    return out


def _emphasis(text: str, n: int = 3) -> list[str]:
    words = re.findall(r"[A-Za-z0-9$%'’-]+", text)
    scored = []
    for w in words:
        lw = w.lower().strip("'’")
        if lw in _STOP or len(lw) < 3:
            continue
        s = len(lw) / 10
        if re.search(r"\d", w) or "$" in w or "%" in w:
            s += 1.5
        if hook_text_score(lw) > 0:
            s += 1.0
        if w[:1].isupper():
            s += 0.3
        scored.append((s, w.strip("'’")))
    seen, out = set(), []
    for _, w in sorted(scored, key=lambda x: -x[0]):
        if w.lower() not in seen:
            seen.add(w.lower())
            out.append(w)
        if len(out) >= n:
            break
    return out


# Platform filler that says nothing about the video (mostly hashtags).
_FILLER = set("""fyp fy fypage foryou foryoupage fypviral viral trending trend edit edits edited reels reel
shorts short tiktok youtube yt explore explorepage xyzbca capcut subscribe like follow share comment 4k hd
video videos clip clips amv""".split())


def clean_title(title: str) -> tuple[str, list[str]]:
    """Title without hashtags / emoji, plus the meaningful hashtags as topics."""
    title = title or ""
    tags = [t for t in re.findall(r"#(\w+)", title) if t.lower() not in _FILLER and not t.lower().startswith("fyp")]
    text = re.sub(r"#\w+", " ", title)
    text = re.sub(r"[^\w\s$%'’!?.,-]", " ", text)
    text = " ".join(w for w in text.split() if w.lower().strip(".,!?") not in _FILLER)
    return text, tags


def _best_phrase(text: str, max_words: int) -> str | None:
    """
    Best contiguous 2..max_words phrase, in its original order — a readable
    headline ("40 SECONDS OF YOUR TIME") instead of top-scored words glued
    together out of order ("SOMEONE RUNWAY BEAT").
    """
    words = re.findall(r"[A-Za-z0-9$%'’]+", text or "")
    if len(words) < 2:
        return None

    def wscore(w: str) -> float:
        lw = w.lower().strip("'’")
        if lw in _FILLER:
            return -3.0
        if lw in _STOP or len(lw) < 3:
            return 0.0
        sc = min(len(lw), 10) / 10
        if re.search(r"\d", w) or "$" in w or "%" in w:
            sc += 1.5
        if hook_text_score(lw) > 0:
            sc += 1.0
        return sc

    best, best_s = None, 0.0
    for size in range(2, max(2, max_words) + 1):
        for i in range(0, len(words) - size + 1):
            win = words[i:i + size]
            # a headline shouldn't start or end on a filler/stop word
            if win[0].lower() in _STOP | _FILLER or win[-1].lower() in _STOP | _FILLER:
                continue
            content = [wscore(w) for w in win]
            if min(content) < 0:
                continue
            sc = sum(content) / (size ** 0.55) + (0.15 if i == 0 else 0.0)
            if sc > best_s:
                best, best_s = win, sc
    return " ".join(best) if best else None


def headline_from(text: str, title: str, max_words: int, upper: bool) -> str:
    max_words = max(2, min(max_words, 4))  # thumbnails read in ~1s: 2-4 big words
    clean, topics = clean_title(title)
    head = _best_phrase(text, max_words) if text else None
    if not head:
        head = _best_phrase(clean, max_words)
    if not head and topics:
        # "#demonslayer" → "DEMONSLAYER"; split camelCase tags ("#DemonSlayer")
        head = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", topics[0])
    if not head:
        head = (clean or "Watch this").split(".")[0][:24]
    return head.upper() if upper else head.title()


# ── montage structure (music-led templates) ────────────────────────────────

def _carve(sh: dict, used: list[tuple[float, float]], length: float, prefer: float, pad: float = 0.25) -> tuple[float, float] | None:
    """Free window of `length` inside the shot's usable range, nearest to `prefer`, not touching `used`."""
    lo, hi = float(sh["usable_start"]), float(sh["usable_end"])
    free, cur = [], lo
    for a, b in sorted(used):
        if a - pad > cur:
            free.append((cur, a - pad))
        cur = max(cur, b + pad)
    if hi > cur:
        free.append((cur, hi))
    best = None
    for a, b in free:
        if b - a < length - 1e-6:
            continue
        st = min(max(a, prefer - length / 2), b - length)
        d = abs(st + length / 2 - prefer)
        if best is None or d < best[0]:
            best = (d, st)
    if best is None:
        return None
    return round(best[1], 3), round(best[1] + length, 3)


def _prefer_point(sh: dict, k: int) -> float:
    lo, hi = float(sh["usable_start"]), float(sh["usable_end"])
    if k == 0:
        return float(sh.get("motion_peak_t") or (lo + hi) / 2)
    return lo + (hi - lo) * (0.2, 0.8, 0.5, 0.35, 0.65, 0.1, 0.9)[(k - 1) % 7]


def _ramp_lengths(budget: float, first: float, last: float, smin: float, smax: float) -> list[float]:
    if budget < smin * 0.9:
        return []
    n = max(1, int(round(budget / max((first + last) / 2, 0.1) + 0.3)))
    raw = [first + (last - first) * i / max(1, n - 1) for i in range(n)]
    k = budget / sum(raw)
    return [round(min(max(x * k, smin), smax), 3) for x in raw]


def _spread(seq: list[dict], prev_id: str | None) -> list[dict]:
    """Keep the order but never put two moments from the same shot back to back when avoidable."""
    out, pool, last = [], list(seq), prev_id
    while pool:
        k = next((i for i, x in enumerate(pool) if x["shot"]["id"] != last), 0)
        x = pool.pop(k)
        out.append(x)
        last = x["shot"]["id"]
    return out


def _shrink(m: dict, length: float) -> None:
    """Trim a carved window to `length` around its peak (stays inside the window, so never overlaps)."""
    s, e = m["s"], m["e"]
    if e - s <= length + 1e-6:
        return
    c = float(m["shot"].get("motion_peak_t") or (s + e) / 2)
    st = min(max(s, c - length / 2), e - length)
    m["s"], m["e"] = round(st, 3), round(st + length, 3)


def montage_edit(t: Template, shots: dict[str, dict], hook: tuple[str, float, float], target: float,
                 fps: float, reorder: bool) -> tuple[list[dict], dict]:
    """
    Editorial structure for a music-led montage:
      cold open (the hook, chosen by the caller) -> build with accelerating shot
      lengths -> drop on the strongest motion moment -> fast post-drop section ->
      a held hero / payoff shot for the ending (title card, loop or fade).
    Long shots supply several non-contiguous sub-moments; moments are reordered
    for energy (music_first) rather than kept in source order; the same shot
    never appears twice in a row when there is an alternative.
    Returns (moments in timeline order, summary for the notes).
    """
    hsid, hs, he = hook
    smin, smax = t.pacing.shot_min, t.pacing.shot_max
    usable = [sh for sh in shots.values() if "black" not in sh["flags"] and sh["usable_end"] - sh["usable_start"] >= smin * 0.9]
    if not usable:
        return [], {}
    base = min(max(60.0 / max(t.pacing.cuts_per_minute, 1.0), smin), smax)
    body = max(smin * 3, target - (he - hs))
    hero_len = min(smax, max(base * 1.8, smin * 2, 2.6 if t.ending == "title_card" else 0.0))
    hero_len = max(smin, min(hero_len, max(body * 0.3, 2.6 if t.ending == "title_card" else 0.0)))
    drop_len = min(max(base * 0.9, smin), smax)
    rest = max(0.0, body - hero_len - drop_len)
    build_lens = _ramp_lengths(rest * 0.58, base * 1.35, base * 0.8, smin, smax)
    post_lens = _ramp_lengths(max(0.0, rest - sum(build_lens)), base * 0.7, base * 0.5, smin, smax)

    ramp = t.motion.speed_ramps
    slowmo = t.motion.slow_motion and fps >= 48
    used: dict[str, list[tuple[float, float]]] = {hsid: [(hs, he)]}
    uses: dict[str, int] = {hsid: 1}
    sc = {sh["id"]: shot_score(sh, t.selection) for sh in usable}

    def pick(length: float, key, avoid: str | None = None, prefer=None) -> dict | None:
        order = sorted(usable, key=lambda sh: -key(sh) * (0.72 ** uses.get(sh["id"], 0)))
        if avoid:
            order = [x for x in order if x["id"] != avoid] + [x for x in order if x["id"] == avoid]
        for f in (1.0, 0.8, 0.65, 0.5, 0.4, 0.3):
            ln = length * f
            if f < 1.0 and ln < smin * 0.9:
                break
            for sh in order:
                k = uses.get(sh["id"], 0)
                w = _carve(sh, used.get(sh["id"], []), ln, prefer(sh) if prefer else _prefer_point(sh, k))
                if w:
                    used.setdefault(sh["id"], []).append(w)
                    uses[sh["id"]] = k + 1
                    return {"shot": sh, "s": w[0], "e": w[1], "use": k}
        return None

    hero_speed = 0.5 if slowmo else (min(t.motion.max_speed, 1.25) if ramp else 1.0)
    hero = pick(hero_len * max(1.0, hero_speed),
                key=lambda sh: sh["emotion"] + sh["motion"] * 0.8 + sh["quality"] * 0.8 + sc[sh["id"]])
    drop = pick(drop_len, key=lambda sh: sh["motion"] * 1.5 + sc[sh["id"]] * 0.5, avoid=hero["shot"]["id"] if hero else None,
                prefer=lambda sh: float(sh.get("motion_peak_t") or 0.0))
    build: list[dict] = []
    pre_speed = min(t.motion.max_speed, 1.35) if ramp else 1.0
    for _ in build_lens:
        m = pick(max(build_lens), key=lambda sh: sc[sh["id"]], avoid=build[-1]["shot"]["id"] if build else None)
        if m:
            build.append(m)
    post: list[dict] = []
    for _ in post_lens:
        m = pick(max(post_lens), key=lambda sh: sh["motion"] * 0.6 + sc[sh["id"]] * 0.4,
                 avoid=post[-1]["shot"]["id"] if post else None)
        if m:
            post.append(m)

    if reorder:
        build = _spread(sorted(build, key=lambda m: m["shot"]["motion"]), hsid)       # energy rises into the drop
        post = _spread(sorted(post, key=lambda m: -m["shot"]["motion"]), drop["shot"]["id"] if drop else None)
        for m, ln in zip(build, build_lens):
            m["role"], m["len"] = "build", ln
        for m, ln in zip(post, post_lens):
            m["role"], m["len"] = "action", ln
        seq = build + ([dict(drop, role="reveal", len=drop_len)] if drop else []) + post
    else:
        seq = sorted(build + post + ([dict(drop, drop=True)] if drop else []), key=lambda m: m["s"])
        di = next((i for i, m in enumerate(seq) if m.get("drop")), len(seq))
        lens = _ramp_lengths(sum(build_lens), base * 1.35, base * 0.8, smin, smax)
        for i, m in enumerate(seq):
            if i < di:
                m["role"], m["len"] = "build", lens[min(i, len(lens) - 1)] if lens else base
            elif i == di:
                m["role"], m["len"] = "reveal", drop_len
            else:
                m["role"], m["len"] = "action", post_lens[min(i - di - 1, len(post_lens) - 1)] if post_lens else base * 0.6
    for m in seq:
        m["speed"] = 1.0
    # the last build shot ramps fast -> real time into the drop
    pre = max((i for i, m in enumerate(seq) if m["role"] == "build"), default=None)
    if pre is not None and ramp:
        seq[pre]["speed"] = pre_speed
    for m in seq:
        _shrink(m, m["len"] * m["speed"])
        if m["speed"] > 1.0:
            m["speed"] = round(min(m["speed"], max(1.0, (m["e"] - m["s"]) / max(m["len"], 0.1))), 3)
    if not hero and seq:
        # footage too short for a dedicated hero window: the last shot carries the ending
        hero = seq.pop()
        hero_speed = 1.0
        hero_len = max(hero_len * 0.6, hero["e"] - hero["s"])
    if hero:
        hero.update(role="payoff" if t.ending in ("payoff", "callback", "loop") else "ending", speed=hero_speed)
        _shrink(hero, hero_len * hero_speed)
        seq.append(hero)
    summary = {
        "base": base, "build": [round((m["e"] - m["s"]) / m["speed"], 2) for m in seq if m["role"] == "build"],
        "post": [round((m["e"] - m["s"]) / m["speed"], 2) for m in seq if m["role"] == "action"],
        "drop": drop, "hero": hero, "hero_len": hero_len, "reordered": reorder,
        "subshots": sum(1 for v in uses.values() if v > 1),
    }
    return seq, summary


# ── deterministic plan ──────────────────────────────────────────────────────

def deterministic_plan(ctx: PlanContext) -> CreativePlan:
    t = resolve_template(ctx)
    out = resolve_output(t, ctx)
    a = ctx.analysis
    shots = {s["id"]: s for s in a.get("shots", [])}
    fps = float((a.get("media") or {}).get("fps") or 30.0)
    units = build_units(ctx, t)
    if not units:
        raise PlanInvalid("No usable footage found (every shot is black, too short or unreadable)")
    seed = _seed(ctx.video_id, t.id)

    hook_u, hook_reason = pick_hook(units, ctx, t)
    speech_led = t.dialogue_policy != "music_first" and any(u.kind == "speech" for u in units)
    hook_len = t.pacing.hook_max_seconds if hook_u.kind == "visual" else min(hook_u.duration, t.pacing.hook_max_seconds * 2.5)
    if not speech_led and hook_u.kind == "visual":
        hook_len = min(hook_len, 2.0)  # cold open: the best 1-2s, not a whole shot
    hs, he = _trim_to(hook_u, hook_len, hook_u.peak)
    target = out.target_duration
    montage_seq: list[dict] = []
    msum: dict = {}
    if not speech_led and t.bursts:
        from app.services.creative.amv import amv_sequence
        montage_seq, msum = amv_sequence(t, shots, (hook_u.shot_id, hs, he), target, fps)
    elif not speech_led:
        montage_seq, msum = montage_edit(t, shots, (hook_u.shot_id, hs, he), target, fps,
                                         reorder=t.dialogue_policy == "music_first")

    # body selection
    remaining = [u for u in units if not (u.shot_id == hook_u.shot_id and min(u.end, he) - max(u.start, hs) > 0.3)]
    chosen: list[tuple[Unit, float, float]] = []
    budget = target - (he - hs)
    if speech_led:
        ranked = sorted([u for u in remaining if u.kind == "speech"], key=lambda u: -u.score)
        for u in ranked:
            if budget <= 0.5:
                break
            if u.duration > budget * 1.5 and chosen:
                continue
            chosen.append((u, u.start, u.end))
            budget -= u.duration
        # visual breathers between dialogue for templates with b-roll appetite
        if t.transitions.intensity > 0.2 or t.motion.animated_zoom:
            vis = sorted([u for u in remaining if u.kind == "visual" and "b_roll_candidate" in shots[u.shot_id]["treatments"]], key=lambda u: -u.score)
            for u in vis[: max(0, len(chosen) // 4)]:
                s, e = _trim_to(u, min(t.pacing.shot_max, 3.0), u.peak)
                chosen.append((u, s, e))
        chosen.sort(key=lambda x: x[1])
    elif not montage_seq:
        ranked = sorted(remaining, key=lambda u: -u.score)
        lengths = _shot_lengths(t, max(4, int(target / max(t.pacing.shot_min, 0.4)) + 2), seed)
        per_shot: dict[str, int] = {}
        avg_len = sum(lengths) / len(lengths)
        cap = max(2, math.ceil(target / max(1, len(shots)) / max(avg_len, 0.4)) + 1)
        for u in ranked:
            if budget <= t.pacing.shot_min * 0.5:
                break
            if per_shot.get(u.shot_id, 0) >= cap:
                continue
            ln = lengths[min(len(chosen), len(lengths) - 1)]
            ln = min(ln, budget) if budget > t.pacing.shot_min else ln
            s, e = _trim_to(u, ln, u.peak)
            if e - s < t.pacing.shot_min * 0.6:
                continue
            chosen.append((u, s, e))
            per_shot[u.shot_id] = per_shot.get(u.shot_id, 0) + 1
            budget -= (e - s)
        chosen.sort(key=lambda x: x[1])
        # re-apply the rhythm in timeline order (accelerating = shorter towards the end)
        lengths = _shot_lengths(t, len(chosen), seed)
        chosen = [(u, *_trim_to(u, lengths[i], u.peak)) for i, (u, _, _) in enumerate(chosen)]
        budget = target - (he - hs) - sum(e - s for _, s, e in chosen)
        # Fill pass: short footage can still reach the target by drawing more
        # non-overlapping moments from the unused parts of good shots.
        if budget > t.pacing.shot_min:
            used: dict[str, list[tuple[float, float]]] = {hook_u.shot_id: [(hs, he)]}
            for u, s, e in chosen:
                used.setdefault(u.shot_id, []).append((s, e))
            for sh in sorted(shots.values(), key=lambda x: -shot_score(x, t.selection)):
                if "black" in sh["flags"] or budget <= t.pacing.shot_min:
                    continue
                cur = sh["usable_start"]
                for u0, u1 in sorted(used.get(sh["id"], [])) + [(sh["usable_end"], sh["usable_end"])]:
                    while u0 - cur >= t.pacing.shot_min and budget > t.pacing.shot_min:
                        ln = min(lengths[min(len(chosen), len(lengths) - 1)], u0 - cur, budget)
                        fu = Unit(sh["id"], round(cur, 3), round(cur + ln, 3), round(shot_score(sh, t.selection) * 0.8, 4),
                                  "visual", sh.get("description", "")[:120], sh["role_hint"], None)
                        chosen.append((fu, fu.start, fu.end))
                        used.setdefault(sh["id"], []).append((fu.start, fu.end))
                        budget -= ln
                        cur = fu.end + 0.25
                    cur = max(cur, u1 + 0.25)
        chosen.sort(key=lambda x: x[1])
        # avoid back-to-back windows from the same shot when alternatives exist
        for i in range(1, len(chosen) - 1):
            if chosen[i][0].shot_id == chosen[i - 1][0].shot_id and chosen[i + 1][0].shot_id != chosen[i][0].shot_id:
                chosen[i], chosen[i + 1] = chosen[i + 1], chosen[i]

    # ending
    ending_desc = ""
    if montage_seq:
        hero = montage_seq[-1]
        ending_desc = {
            "title_card": f"Holds the hero shot from {fmt(hero['s'])} under the closing title, then fades",
            "fade_out": f"Holds the hero shot from {fmt(hero['s'])} and fades out",
            "loop": f"Ends on the hero shot from {fmt(hero['s'])}, which cuts cleanly back into the cold open so the clip loops",
        }.get(t.ending, f"Ends on the held hero shot from {fmt(hero['s'])}")
    elif t.ending == "payoff" and not speech_led and len(chosen) > 2:
        best_i = max(range(len(chosen)), key=lambda i: shots[chosen[i][0].shot_id]["emotion"] + shots[chosen[i][0].shot_id]["motion"])
        payoff = chosen.pop(best_i)
        chosen.append(payoff)
        ending_desc = f"Ends on the strongest payoff moment from {fmt(payoff[1])}"
    elif t.ending == "callback" and hook_u.text:
        hook_words = set(_emphasis(hook_u.text, 6))
        if chosen:
            best = max(range(len(chosen)), key=lambda i: len(hook_words & set(_emphasis(chosen[i][0].text, 6))))
            if best != len(chosen) - 1 and len(hook_words & set(_emphasis(chosen[best][0].text, 6))) > 0:
                chosen.append(chosen.pop(best))
                ending_desc = "Calls back to the opening idea"
    if not ending_desc:
        ending_desc = {
            "loop": "Final beat flows straight back into the opening so the clip loops",
            "cta": "Closes on a short call to action",
            "fade_out": "Fades out on the last moment",
            "title_card": "Closes with a title card",
            "payoff": "Ends on the conclusion of the story",
            "callback": "Returns to the opening idea",
        }[t.ending]

    # timeline items
    items: list[TimelineItem] = []
    hook_shot = shots[hook_u.shot_id]
    items.append(TimelineItem(
        id="c1", shot_id=hook_u.shot_id, source_start=hs, source_end=he, role="hook", category="hook",
        reason=hook_reason, confidence=0.85, text_overlay=None,
        emphasis_words=_emphasis(hook_u.text) if hook_u.text else [],
    ))
    if montage_seq:
        n_build = sum(1 for m in montage_seq if m["role"] == "build")
        kb = 0
        for m in montage_seq:
            sh, s, e = m["shot"], m["s"], m["e"]
            ln = (e - s) / max(m["speed"], 0.05)
            again = f"; a second, separate moment from this shot ({fmt(s)})" if m.get("use") else ""
            if m.get("category") == "collage":
                why = (f"Collage drop: {t.collage_strips} vertical strips build on the half-beats over the {sh['role_hint']} "
                       f"moment at {fmt(s)} (motion {sh['motion']:.2f}), then collapse into the next full shot")
            elif m.get("category") == "burst":
                why = f"Burst: 2-4-frame micro-cuts with colour flashes and glitches, led by {fmt(s)} (motion {sh['motion']:.2f})"
            elif m["role"] == "setup":
                why = f"Breathing intro: held {ln:.1f}s on the cleanest image at {fmt(s)} (quality {sh['quality']:.2f}) with a slow push-in{again}"
            elif m["role"] == "reaction":
                why = f"Hold: calm {ln:.1f}s on a close, clean shot at {fmt(s)} between the explosions{again}"
            elif m["role"] == "build":
                kb += 1
                why = (f"Build {kb}/{n_build}: {sh['role_hint']} moment at {fmt(s)} (motion {sh['motion']:.2f}), {ln:.1f}s"
                       f" - shots shorten as energy rises into the drop" + (" and it speed-ramps into it" if m["speed"] > 1 else "") + again)
            elif m["role"] == "reveal":
                why = f"Drop: strongest motion in the footage (motion {sh['motion']:.2f}) at {fmt(s)}, hard cut on the drop beat{again}"
            elif m["role"] == "action":
                why = f"Post-drop: fast {ln:.1f}s cut at {fmt(s)} keeps the energy up (motion {sh['motion']:.2f}){again}"
            else:
                why = (f"Hero hold: the most striking shot (quality {sh['quality']:.2f}, motion {sh['motion']:.2f}) at {fmt(s)}, "
                       f"held {ln:.1f}s for the ending{again}")
            items.append(TimelineItem(
                id=f"c{len(items) + 1}", shot_id=sh["id"], source_start=s, source_end=e, role=m["role"],
                category=m.get("category") or ("payoff" if m["role"] in ("payoff", "ending") else "highlight"), reason=why, speed=m["speed"],
                confidence=round(min(0.95, 0.5 + shot_score(sh, t.selection) * 0.5), 3),
            ))
    allowed_tr = [x for x in t.transitions.allowed if x != "cut"]
    dyn_punch = t.motion.punch_in == "dynamic"
    for i, (u, s, e) in enumerate(chosen if not montage_seq else []):
        sh = shots[u.shot_id]
        role = "dialogue" if u.kind == "speech" else ("action" if sh["motion"] > 0.55 else ("establishing" if sh["role_hint"] == "establishing" else "support"))
        if i == len(chosen) - 1:
            role = "payoff" if t.ending in ("payoff", "callback") else "ending"
        why = (f"Clear line ({fmt(s)}): \"{u.text[:70]}\"" if u.kind == "speech" else
               f"{sh['role_hint'].capitalize()} shot at {fmt(s)} — motion {sh['motion']:.2f}, quality {sh['quality']:.2f}")
        items.append(TimelineItem(
            id=f"c{len(items) + 1}", shot_id=u.shot_id, source_start=s, source_end=e, role=role,
            category="keep" if u.kind == "speech" else "highlight", reason=why,
            confidence=round(min(0.95, 0.45 + u.score * 0.6), 3),
            emphasis_words=_emphasis(u.text) if u.text else [],
        ))

    # motion, speed, transitions
    n_speech = 0
    if montage_seq:
        _montage_fx(items, t, shots, fps)
    for i, it in enumerate(items if not montage_seq else []):
        sh = shots[it.shot_id]
        speechy = sh["speech_coverage"] > 0.3 and t.dialogue_policy != "music_first"
        if speechy:
            n_speech += 1
            if t.motion.punch_in == "dynamic" and n_speech % 2 == 0:
                it.motion, it.motion_scale = "punch_in", t.motion.punch_scale
            elif t.motion.punch_in == "subtle" and n_speech % 3 == 0:
                it.motion, it.motion_scale = "punch_in", round(1 + (t.motion.punch_scale - 1) / 2, 3)
        elif t.motion.animated_zoom:
            it.motion = ["push_in", "pan_right", "push_in", "pan_left"][i % 4] if sh["role_hint"] == "establishing" else "push_in"
            it.motion_scale = max(1.04, t.motion.punch_scale)
        elif dyn_punch and sh["motion"] > 0.5 and i % 3 == 1:
            it.motion, it.motion_scale = "punch_in", t.motion.punch_scale
        if not speechy and t.motion.speed_ramps and "speed_up" in sh["treatments"]:
            it.speed = min(t.motion.max_speed, 1.5)
        if t.motion.slow_motion and fps >= 48 and it.role in ("hook", "payoff") and sh["motion"] > 0.5 and not speechy:
            it.speed = 0.5
        if i == 0:
            continue
        prev = items[i - 1]
        contiguous = prev.shot_id == it.shot_id and abs(it.source_start - prev.source_end) < 0.6
        if contiguous or not allowed_tr:
            continue
        r = ((seed >> (i % 28)) & 15) / 15
        reset = i == 1 and t.transitions.intensity >= 0.2
        if reset or r < t.transitions.intensity:
            tr = t.transitions.default if (t.transitions.default != "cut" and (reset or r < t.transitions.intensity / 2)) else allowed_tr[i % len(allowed_tr)]
            it.transition_in, it.transition_duration = tr, t.transitions.duration
    if not montage_seq and t.ending in ("fade_out", "title_card") and len(items) > 1 and "fadeblack" in t.transitions.allowed:
        items[-1].transition_in, items[-1].transition_duration = "fadeblack", max(0.5, t.transitions.duration)

    compute_timeline_positions(items)
    total = items[-1].timeline_end

    # typography events
    events: list[TextEvent] = []
    ty = t.typography
    title = ctx.title or ""
    if ty.title_card and title and len(items) > 1:
        events.append(TextEvent(kind="title_card", start=items[1].timeline_start, duration=min(2.4, items[1].out_duration), text=title[:48]))
    if ty.section_labels and len(items) >= 6:
        word = {"high_energy_challenge": "Stage", "educational_explainer": "Step", "fitness_transformation": "Week"}.get(t.id, "Part")
        n_sections = min(4, max(2, len(items) // 5))
        for k in range(1, n_sections + 1):
            idx = min(len(items) - 1, 1 + (k - 1) * (len(items) - 1) // n_sections)
            if idx == 0:
                continue
            events.append(TextEvent(kind="section_label", start=items[idx].timeline_start, duration=1.6, text=f"{word} {k}"))
    if ty.lower_thirds and title:
        first_talk = next((it for it in items if shots[it.shot_id]["speech_coverage"] > 0.3), None)
        if first_talk:
            events.append(TextEvent(kind="lower_third", start=first_talk.timeline_start + 0.4, duration=3.0, text=title[:40]))
    if t.ending == "cta":
        cta = (ctx.options.get("cta_text") or "Follow for more").strip()
        events.append(TextEvent(kind="cta", start=max(0.0, total - 2.4), duration=2.2, text=cta[:40]))
    if t.ending == "title_card" and title:
        events.append(TextEvent(kind="title_card", start=max(0.0, total - 2.6), duration=2.5, text=title[:48]))

    # sound design
    cues: list[SoundCue] = []
    if montage_seq and t.sfx.level != "none":
        cues = _montage_sfx(items, t, shots, events)
    elif t.sfx.level != "none":
        kinds = set(t.sfx.kinds) & SUPPORTED_SFX
        for it in items[1:]:
            if it.transition_in != "cut" and "whoosh" in kinds:
                cues.append(SoundCue(time=max(0.0, it.timeline_start - 0.15), kind="whoosh", gain_db=t.sfx.gain_db, reason=f"Sells the {it.transition_in} into {it.id}"))
        if kinds & {"impact", "boom"}:
            k = "impact" if "impact" in kinds else "boom"
            for it in items:
                sh = shots[it.shot_id]
                if sh["motion"] > 0.6 and it.source_start <= sh["motion_peak_t"] <= it.source_end:
                    tt = it.timeline_start + (sh["motion_peak_t"] - it.source_start) / it.speed
                    cues.append(SoundCue(time=round(tt, 3), kind=k, gain_db=t.sfx.gain_db, reason=f"Lands on the action peak in {it.id}"))
        if "riser" in kinds and len(items) > 3:
            pay = items[-1]
            cues.append(SoundCue(time=max(0.0, pay.timeline_start - 1.4), kind="riser", gain_db=t.sfx.gain_db - 2, reason="Builds into the payoff"))
        if kinds & {"pop", "click"}:
            k = "pop" if "pop" in kinds else "click"
            for ev in events:
                if ev.kind in ("section_label", "callout", "cta"):
                    cues.append(SoundCue(time=ev.start, kind=k, gain_db=t.sfx.gain_db - 4, reason=f"Accents the {ev.kind.replace('_', ' ')}"))
        if "swell" in kinds and t.typography.title_card and events:
            cues.append(SoundCue(time=max(0.0, events[0].start - 0.8), kind="swell", gain_db=t.sfx.gain_db, reason="Lifts into the title"))
        # duck effects that land on dialogue
        for c in cues:
            if any(seg["start"] <= c.time <= seg["end"] for seg in ctx.transcript):
                c.gain_db -= 6
    if ctx.options.get("zoom_sfx"):
        cues = _zoom_sfx_pass(items, cues, ctx.transcript)
    cues.sort(key=lambda c: c.time)

    # music brief
    pref = ctx.options.get("music_preference")
    genres = list(t.music.genres)
    if pref and pref not in ("auto", "none", "off"):
        genres = [pref] + [g for g in genres if g != pref]
    motion_mean = float(a.get("motion_mean") or 0.0)
    energy = round(min(1.0, max(0.05, 0.7 * t.music.energy + 0.3 * motion_mean)), 3)
    hook_end = items[0].timeline_end
    structure = [MusicSection(label="intro", start=0.0, end=round(hook_end, 2))]
    if total - hook_end > 6:
        structure.append(MusicSection(label="drop" if energy > 0.6 else "body", start=round(hook_end, 2), end=round(total - 3, 2)))
        structure.append(MusicSection(label="outro", start=round(total - 3, 2), end=round(total, 2)))
    music = MusicBrief(
        genres=genres, moods=list(t.music.moods), energy=energy, bpm_range=list(t.music.bpm_range),
        vocals_allowed=t.music.vocals_allowed, structure=structure,
        rationale=(f"{', '.join(genres[:2])} at {t.music.bpm_range[0]}-{t.music.bpm_range[1]} BPM suits the "
                   f"{t.name.lower()} pace; energy {energy:.2f} from the template ({t.music.energy:.2f}) and footage motion ({motion_mean:.2f})."
                   + (" Kept low under dialogue." if a.get("speech_ratio", 0) > 0.3 else "")),
    )
    music.choice.status = "disabled" if not t.music.use_music else "pending"
    music.choice.gain_under_speech_db = t.music.bed_db_under_speech
    music.choice.gain_no_speech_db = t.music.bed_db_no_speech
    if montage_seq and float(a.get("speech_ratio") or 0) < 0.15:
        # nobody talks: the track carries the edit, so the bed sits higher
        music.choice.gain_no_speech_db = round(min(-3.0, t.music.bed_db_no_speech + 3.0), 1)

    # thumbnail concepts
    concepts: list[ThumbnailConcept] = []
    sh_list = list(shots.values())
    headline_src = hook_u.text or " ".join(u.text for u, _, _ in chosen[:3])
    style_pref = ctx.options.get("thumbnail_style")
    styles = list(t.thumbnail.concepts)
    if style_pref and style_pref in styles:
        styles.remove(style_pref)
        styles.insert(0, style_pref)
    concepts = thumbnail_concepts(ctx, t, sh_list, styles, headline_src, [u.text for u, _, _ in chosen], title)

    # narrative + notes
    n = len(items)
    narrative = [NarrativeBeat(beat="Hook", description=hook_reason, item_ids=["c1"])]
    if montage_seq:
        for beat, roles, desc in (
            ("Build", ("build",), "Energy rises: shots shorten towards the drop"),
            ("Drop", ("reveal",), "The strongest motion lands on the drop"),
            ("Post-drop", ("action",), "Fast cuts on the beat keep the momentum"),
            ("Payoff" if t.ending in ("payoff", "loop") else "Ending", ("payoff", "ending"), ending_desc),
        ):
            ids = [i.id for i in items if i.role in roles]
            if ids:
                narrative.append(NarrativeBeat(beat=beat, description=desc, item_ids=ids))
    elif n > 3:
        third = max(1, (n - 1) // 3)
        narrative += [
            NarrativeBeat(beat="Context", description="Sets up what the viewer is watching", item_ids=[i.id for i in items[1:1 + third]]),
            NarrativeBeat(beat="Build", description="Develops and escalates", item_ids=[i.id for i in items[1 + third:n - 1]]),
            NarrativeBeat(beat="Payoff" if t.ending in ("payoff", "callback") else "Ending", description=ending_desc, item_ids=[items[-1].id]),
        ]
    devices = []
    if chosen and hs > chosen[0][1] + 5:
        devices.append(f"Open loop: opens on {fmt(hs)} before the chronological story starts at {fmt(chosen[0][1])}")
    if t.ending == "callback":
        devices.append("Callback ending to the opening idea")
    if t.ending == "loop":
        devices.append("Loop: last frame leads back into the hook")

    notes = adaptation_notes(ctx, t, fps)
    notes[:0] = editorial_notes(ctx, t, out, items, msum, total)
    content = a.get("content_type", "mixed")
    direction = (f"{t.creative_direction} This footage reads as {content.replace('_', ' ')} "
                 f"({a.get('speech_ratio', 0):.0%} speech, {len(shots)} shots, {a.get('mood', 'balanced')} mood). "
                 f"Opens on {fmt(hs)} — {hook_reason.lower()[:120]}; {len(items)} moments over {total:.0f}s, "
                 f"{t.pacing.rhythm} rhythm around {60 / max(t.pacing.cuts_per_minute, 1):.1f}s per shot. {ending_desc}.")

    plan = CreativePlan(
        template_id=t.id, template_name=t.name, template_reason=ctx.template_reason, llm_generated=False,
        planner="deterministic", creative_direction=direction, adaptation_notes=notes,
        hook=HookPlan(strategy=t.hook, description=f"First {he - hs:.1f}s: {hook_reason}", source_start=hs, source_end=he, reason=hook_reason),
        narrative=narrative, timeline=items,
        pacing_notes=f"{t.pacing.rhythm.capitalize()} rhythm: shots {t.pacing.shot_min:.1f}-{t.pacing.shot_max:.1f}s, about {t.pacing.cuts_per_minute:.0f} cuts/min" +
                     (", speeds up filler shots" if t.motion.speed_ramps else "") + (", slow motion on peaks (high-fps source)" if t.motion.slow_motion and fps >= 48 else ""),
        music=music,
        beat_sync=BeatSyncPlan(strength=t.music.beat_sync if t.music.use_music else 0.0,
                               targets=["cuts", "transitions", "text"] if t.music.beat_sync > 0.5 else ["cuts"],
                               notes=("At render every shot is re-timed to the beat grid: 2-4 beats per shot in the build, "
                                      "1-2 after the drop, the hero held for a bar"
                                      + ("; lines of dialogue are never re-timed." if speech_led else ".")
                                      if t.music.beat_sync >= 0.6 else
                                      "Cuts move to the nearest beat only where no word or sentence is split.")),
        sound_design=cues,
        typography=TypographyPlan(
            caption_style=ty.caption_style if ctx.options.get("captions", True) is not False else "none",
            caption_position=ty.caption_position, uppercase=ty.uppercase, emphasis=ty.emphasis_words,
            max_words_per_caption=ty.max_words_per_caption, progress_bar=ty.progress_bar, events=events,
            accent_color=(ctx.brand or {}).get("accent_color") or t.thumbnail.accent,
            font_family=(ctx.brand or {}).get("font_family"),
        ),
        visual=VisualPlan(grade=t.grade, grade_strength=0.35 + 0.5 * t.intensity, notes=f"{t.grade.replace('_', ' ')} grade, restrained on skin tones"),
        storytelling_devices=devices,
        ending=EndingPlan(strategy=t.ending, description=ending_desc, item_id=items[-1].id),
        thumbnail_concepts=concepts, output=out,
        keep_original_audio=ctx.options.get("keep_original_audio", True) is not False,
        user_instructions=ctx.options.get("instructions") or None,
    )
    return plan


def _montage_fx(items: list[TimelineItem], t: Template, shots: dict, fps: float) -> None:
    """Motion + transitions for a montage, by section: smooth moves in the build, a hard cut on the drop,
    fast blurred cuts after it, a slow push on the hero."""
    allowed = [x for x in t.transitions.allowed if x != "cut"]
    soft = [x for x in allowed if x not in ("hblur", "fadeblack", "fadewhite", "fade")]
    dyn = t.motion.punch_in == "dynamic"
    nb = na = 0
    for i, it in enumerate(items):
        if it.role == "hook":
            if dyn:
                it.motion, it.motion_scale = "punch_in", t.motion.punch_scale
            elif t.motion.animated_zoom:
                it.motion, it.motion_scale = "push_in", max(1.05, t.motion.punch_scale)
        elif it.role == "build":
            nb += 1
            if t.motion.animated_zoom:
                it.motion = ("push_in", "pan_right", "push_in", "pan_left")[nb % 4]
                it.motion_scale = max(1.05, t.motion.punch_scale)
            elif dyn and nb % 2 == 0:
                it.motion, it.motion_scale = "punch_in", t.motion.punch_scale
        elif it.role == "action":
            na += 1
            if dyn and na % 2 == 1:
                it.motion, it.motion_scale = "punch_in", t.motion.punch_scale
        elif it.role in ("payoff", "ending", "setup", "reaction"):
            it.motion, it.motion_scale = "push_in", (1.1 if it.role == "setup" else 1.06)
        if it.category in ("collage", "burst"):
            it.motion, it.motion_scale = "none", 1.0
        if i == 0:
            continue
        if it.role == "reveal":
            it.transition_in, it.transition_duration = "cut", 0.0       # flash + whip are added at render
        elif it.role == "action" and "hblur" in allowed and na % 2 == 0:
            it.transition_in, it.transition_duration = "hblur", 0.12
        elif it.role == "build" and soft and nb % 2 == 0 and t.transitions.intensity >= 0.2:
            it.transition_in, it.transition_duration = soft[(nb // 2) % len(soft)], t.transitions.duration
        elif it.role in ("payoff", "ending") and "zoomin" in allowed:
            it.transition_in, it.transition_duration = "zoomin", 0.2


def _zoom_sfx_pass(items: list[TimelineItem], cues: list[SoundCue], transcript: list[dict]) -> list[SoundCue]:
    """
    Shorts retention pass (user option `zoom_sfx`): alternate zoom-in / zoom-out
    on every shot and land a whoosh (zoom in) or pop (zoom out) on each cut.
    Existing motion from the template is kept; effects under dialogue are ducked.
    """
    taken = {round(c.time, 1) for c in cues}
    for i, it in enumerate(items):
        if it.motion in ("none", "push_in", "pull_out"):
            zoom_in = i % 2 == 0
            it.motion, it.motion_scale = ("punch_in", 1.12) if zoom_in else ("punch_out", 1.12)
        if i == 0:
            continue
        t = round(max(0.0, it.timeline_start - 0.08), 3)
        if round(t, 1) in taken:
            continue
        kind = "whoosh" if it.motion == "punch_in" else "pop"
        gain = -12.0
        if any(seg["start"] <= t <= seg["end"] for seg in transcript):
            gain -= 6
        cues.append(SoundCue(time=t, kind=kind, gain_db=gain, reason=f"Zoom {'in' if kind == 'whoosh' else 'out'} accent on {it.id}"))
        taken.add(round(t, 1))
    return cues


def _montage_sfx(items: list[TimelineItem], t: Template, shots: dict, events: list[TextEvent]) -> list[SoundCue]:
    kinds = set(t.sfx.kinds) & SUPPORTED_SFX
    g = t.sfx.gain_db
    cues: list[SoundCue] = []
    drop = next((it for it in items if it.role == "reveal"), None)
    hit = "impact" if "impact" in kinds else ("boom" if "boom" in kinds else None)
    if drop and "riser" in kinds:
        cues.append(SoundCue(time=round(max(0.0, drop.timeline_start - 1.6), 3), kind="riser", gain_db=g - 1,
                             reason=f"Riser builds into the drop at {drop.timeline_start:.1f}s"))
    if drop and hit:
        cues.append(SoundCue(time=drop.timeline_start, kind=hit, gain_db=g, reason=f"Lands the drop ({drop.id})"))
        for it in items:
            if it is not drop and it.category in ("collage", "burst"):
                cues.append(SoundCue(time=it.timeline_start, kind=hit, gain_db=g - 2, reason=f"Hit on the {it.category} ({it.id})"))
    if "whoosh" in kinds:
        for it in items[1:]:
            if it.transition_in != "cut":
                cues.append(SoundCue(time=round(max(0.0, it.timeline_start - 0.3), 3), kind="whoosh", gain_db=g - 2,
                                     reason=f"Sells the {it.transition_in} into {it.id}"))
    if t.impact_shake and hit:
        post = [it for it in items if it.role == "action" and shots[it.shot_id]["motion"] > 0.5]
        for it in post[1::2][:3]:
            cues.append(SoundCue(time=it.timeline_start, kind=hit, gain_db=g - 3, reason=f"Impact accent on the cut into {it.id}"))
    if kinds & {"pop", "click"}:
        k = "pop" if "pop" in kinds else "click"
        for ev in events:
            if ev.kind in ("section_label", "callout", "cta"):
                cues.append(SoundCue(time=ev.start, kind=k, gain_db=g - 4, reason=f"Accents the {ev.kind.replace('_', ' ')}"))
    return cues


def editorial_notes(ctx: PlanContext, t: Template, out: OutputSpec, items: list[TimelineItem], msum: dict, total: float) -> list[str]:
    a = ctx.analysis
    src = float((a.get("media") or {}).get("duration") or 0.0)
    notes = []
    if src:
        _, why = footage_target(t, src, a, ctx.options.get("target_duration"))
        notes.append(f"Source is {src:.0f}s; the edit runs about {total:.0f}s ({total / src:.0%} kept) because {why}"
                     f" (template range {t.duration_range[0]:.0f}-{t.duration_range[1]:.0f}s).")
    if msum:
        hook = items[0]
        notes.append(f"Cold open: {hook.out_duration:.1f}s of the biggest moment ({fmt(hook.source_start)}) before anything else.")
        if msum.get("build"):
            b = msum["build"]
            notes.append(f"Build of {len(b)} shots accelerating from {b[0]:.1f}s to {b[-1]:.1f}s"
                         + (", ordered by rising energy rather than source order" if msum.get("reordered") else ", in story order") + ".")
        drop = next((i for i in items if i.role == "reveal"), None)
        if drop:
            notes.append(f"Drop at {drop.timeline_start:.1f}s on the strongest motion ({fmt(drop.source_start)}): hard cut, "
                         f"flash/whip-zoom and an impact" + (" after a riser" if "riser" in t.sfx.kinds else "") + ".")
        if msum.get("post"):
            notes.append(f"{len(msum['post'])} fast post-drop cuts ({min(msum['post']):.1f}-{max(msum['post']):.1f}s) re-timed to the beat at render.")
        if msum.get("hero"):
            notes.append(f"Hero shot held {items[-1].out_duration:.1f}s for the {t.ending.replace('_', ' ')} ending.")
        if msum.get("subshots"):
            notes.append(f"{msum['subshots']} long shot(s) supply several separate moments; the same shot never plays twice in a row.")
        fx = []
        if t.letterbox and out.width > out.height:
            fx.append(f"{t.letterbox:.2f}:1 letterbox")
        if any(i.speed > 1.01 for i in items):
            fx.append("eased speed ramps into the drop")
        if t.impact_shake:
            fx.append("camera shake on impacts")
        if any(i.transition_in == "hblur" for i in items):
            fx.append("motion-blur cuts after the drop")
        fx.append(f"{t.grade.replace('_', ' ')} grade with film grain and vignette")
        notes.append("Finishing: " + ", ".join(fx) + ".")
        if msum.get("amv"):
            notes.append(f"Creator beat-edit shape: breathing intro, then {msum['collages']} strip-collage drop(s), "
                         f"{msum['bursts']} burst(s) and {msum['holds']} held shots alternating calm/explode; "
                         f"16:9 picture letterboxed on black, music only.")
        if t.ambient_audio:
            notes.append("The original engine/ambient sound stays at full level under the score.")
        elif float(a.get("speech_ratio") or 0) < 0.15:
            notes.append("No dialogue, so the music bed sits higher and the camera audio is pulled back.")
    return notes


_STYLE_RANK = {
    "bold_creator": (lambda s: (s["faces"] or 0) * 1.5 + s["emotion"] + s["quality"] * 0.5,
                     "high energy", "Subject large on one side, headline stacked opposite, strong outline"),
    "clean_editorial": (lambda s: s["quality"] + s["sharpness"] * 0.5,
                        "confident", "Image panel with a solid colour block carrying the headline"),
    "cinematic": (lambda s: s["quality"] + s["motion"] * 0.4 + (0.3 if s["role_hint"] == "establishing" else 0),
                  "dramatic", "Letterboxed wide frame, graded, spaced title centred low"),
}
_POSITIONS = {"bold_creator": ["auto", "left", "right"], "clean_editorial": ["auto", "left", "right"], "cinematic": ["auto"]}


def thumbnail_concepts(ctx, t, sh_list, styles, headline_src, texts, title, n=None) -> list:
    """
    settings.thumbnail_concepts (default 6) distinct concepts: styles rotate,
    every concept uses a different frame (best shots per style, then the next
    best), and headlines/positions vary so no two thumbnails look alike.
    """
    n = n or max(3, settings.thumbnail_concepts)
    upper = t.thumbnail.headline_case == "upper"
    heads = [headline_from(headline_src, title, t.thumbnail.max_headline_words, upper)]
    for tx in texts[:6] + [title]:
        h = headline_from(tx, title, t.thumbnail.max_headline_words, upper)
        if h and h not in heads:
            heads.append(h)
    used_frames: list[float] = []
    out = []
    for k in range(n):
        style = styles[k % len(styles)]
        rank, emo, comp = _STYLE_RANK.get(style, _STYLE_RANK["cinematic"])
        ranked = sorted([s for s in sh_list if "black" not in s["flags"]] or sh_list, key=lambda s: -rank(s))
        pick, ft = ranked[0], None
        for s in ranked:
            cand = s["motion_peak_t"] if not s["faces"] else (s["usable_start"] + s["usable_end"]) / 2
            if all(abs(cand - u) > 1.5 for u in used_frames):
                pick, ft = s, cand
                break
        if ft is None:  # few shots: spread over the best shot instead of repeating a frame
            span = max(0.1, pick["usable_end"] - pick["usable_start"])
            ft = pick["usable_start"] + span * ((k * 0.37) % 1.0)
        used_frames.append(ft)
        rnd = k // len(styles)
        out.append(ThumbnailConcept(
            id=f"t{k + 1}", style=style, headline=heads[(k + rnd) % len(heads)],
            frame_time=round(min(max(ft, pick["start"]), pick["end"]), 3), shot_id=pick["id"], emotion=emo,
            composition=comp + (f"; variant {rnd + 1}, text {_POSITIONS[style][rnd % len(_POSITIONS[style])]}" if rnd else ""),
            rationale=f"Frame from shot {pick['index']} ({fmt(ft)}): quality {pick['quality']:.2f}, faces {pick['faces'] or 0:.2f}, emotion {pick['emotion']:.2f}",
            position=_POSITIONS[style][rnd % len(_POSITIONS[style])],
        ))
    return out


def adaptation_notes(ctx: PlanContext, t: Template, fps: float) -> list[str]:
    a = ctx.analysis
    notes = []
    sr = float(a.get("speech_ratio") or 0)
    if t.dialogue_policy == "music_first" and sr > 0.35:
        notes.append(f"{sr:.0%} of the footage is dialogue, so cuts stay sentence-safe and the music ducks under speech instead of driving every cut.")
    if t.dialogue_policy != "music_first" and sr < 0.1:
        notes.append("Very little dialogue, so selection relies on motion, image quality and emotion rather than lines.")
    if t.motion.slow_motion and fps < 48:
        notes.append(f"Slow motion skipped: the source is {fps:.0f} fps and would stutter without interpolation.")
    if not a.get("face_detection") and t.selection.faces > 0.3:
        notes.append("Face detection unavailable on this server; framing and selection use motion and quality instead.")
    for rule in t.adaptation_rules:
        notes.append(rule)
    return notes


# ── LLM creative director ───────────────────────────────────────────────────

def _compact_analysis(ctx: PlanContext) -> dict:
    a = ctx.analysis
    shots = [{
        "id": s["id"], "n": s["index"], "start": s["start"], "end": s["end"],
        "usable": [s["usable_start"], s["usable_end"]], "motion": s["motion"], "quality": s["quality"],
        "speech": s["speech_coverage"], "faces": s["faces"], "emotion": s["emotion"], "role": s["role_hint"],
        "flags": s["flags"], "desc": (s.get("description") or "")[:140], "tags": s.get("tags", [])[:6],
        "text": s["text"][:160],
    } for s in a.get("shots", [])[:90]]
    lines = [{"start": round(t["start"], 2), "end": round(t["end"], 2), "text": t["text"][:200]} for t in ctx.transcript[:180]]
    return {
        "summary": {k: a.get(k) for k in ("content_type", "mood", "speech_ratio", "motion_mean", "face_ratio", "energy_mean")},
        "media": {k: (a.get("media") or {}).get(k) for k in ("duration", "fps", "display_width", "display_height", "has_audio")},
        "shots": shots, "transcript": lines, "hook_candidates": a.get("hook_candidates", [])[:6],
        "silences": a.get("silences", [])[:40],
    }


def _llm_prompt(ctx: PlanContext, t: Template, draft: CreativePlan, error: str | None) -> str:
    tconf = t.to_dict()
    for k in ("preview_palette", "schema_version"):
        tconf.pop(k, None)
    draft_tl = [{"id": i.id, "shot_id": i.shot_id, "source_start": i.source_start, "source_end": i.source_end,
                 "role": i.role, "transition_in": i.transition_in, "motion": i.motion, "speed": i.speed}
                for i in draft.timeline]
    parts = [
        "You are an award-winning video editor and creative director. Plan an edit of THIS footage that feels "
        "deliberately crafted by a skilled creator: a strong hook, intentional story, varied rhythm, purposeful "
        "motion, music-aware timing and a satisfying ending. Every decision must cite real source timestamps from "
        "the analysis below and say why. Do not invent footage, events or B-roll that does not exist.",
        "Precedence: 1) the user's instructions and safety, 2) the output constraints, 3) the template's creative "
        "direction, 4) what the footage actually contains, 5) general editing defaults. If the template conflicts "
        "with the footage, adapt and explain in creative_direction.",
        f"Template (structured config — follow its pacing, transitions, motion, typography and music policies):\n{json.dumps(tconf)}",
        f"Output: aspect {draft.output.aspect}, target {draft.output.target_duration:.0f}s (allowed {draft.output.min_duration:.0f}-{draft.output.max_duration:.0f}s), platform {draft.output.platform}.",
    ]
    if ctx.options.get("instructions"):
        parts.append(f"User instructions (highest priority): {ctx.options['instructions'][:1200]}")
    if ctx.goal:
        parts.append(f"The video is a {ctx.goal}.")
    if ctx.style_hints:
        parts.append("Learned editor preferences: " + "; ".join(ctx.style_hints[:8]))
    parts.append(f"Footage analysis:\n{json.dumps(_compact_analysis(ctx))}")
    parts.append(f"Deterministic draft to improve on (you may reorder, retime, replace or drop items):\n{json.dumps(draft_tl)}")
    parts.append("Rules: source ranges must lie inside the cited shot; never cut inside a sentence when the template "
                 "protects dialogue; transitions must be in the template's allowed list; prefer clean cuts unless a "
                 "transition clearly helps; do not stack effects; speed < 1 only on high-fps footage.")
    parts.append(f"Reply with ONLY a JSON object of this shape:\n{json.dumps(LLM_PLAN_SHAPE)}")
    if error:
        parts.append(f"Your previous reply failed validation: {error[:800]}\nReturn corrected JSON.")
    return "\n\n".join(parts)


def _call_planning_llm(prompt: str, max_tokens: int = 6000, json_mode: bool = False) -> str:
    from app.services.llm_provider import make_client, planning_endpoint

    ep = planning_endpoint()
    client = make_client(ep)
    kwargs = dict(model=ep.model, messages=[{"role": "user", "content": prompt}],
                  max_tokens=max_tokens, temperature=max(0.2, settings.planning_temperature))
    if json_mode:
        try:  # strict JSON where the provider supports it (OpenAI-compatible APIs incl. Gemini)
            resp = client.chat.completions.create(response_format={"type": "json_object"}, **kwargs)
            return resp.choices[0].message.content or ""
        except Exception as exc:
            logger.info(f"JSON mode unavailable ({exc}); retrying without it")
    resp = client.chat.completions.create(**kwargs)
    return resp.choices[0].message.content or ""


def merge_llm(draft: CreativePlan, data: dict) -> dict:
    """Overlay LLM creative fields on the draft; engine-owned fields stay from the draft."""
    base = draft.model_dump()
    for key in ("creative_direction", "hook", "narrative", "pacing_notes", "storytelling_devices", "ending", "thumbnail_concepts"):
        if data.get(key):
            base[key] = data[key]
    if data.get("timeline"):
        base["timeline"] = data["timeline"]
    if isinstance(data.get("music"), dict):
        for k in ("genres", "moods", "energy", "bpm_range", "rationale"):
            if data["music"].get(k) is not None:
                base["music"][k] = data["music"][k]
    if isinstance(data.get("beat_sync"), dict):
        for k in ("strength", "targets", "notes"):
            if data["beat_sync"].get(k) is not None:
                base["beat_sync"][k] = data["beat_sync"][k]
    if isinstance(data.get("sound_design"), list):
        base["sound_design"] = data["sound_design"]
    if isinstance(data.get("typography"), dict) and isinstance(data["typography"].get("events"), list):
        base["typography"]["events"] = data["typography"]["events"]
    if isinstance(data.get("visual"), dict):
        if data["visual"].get("grade"):
            base["visual"]["grade"] = data["visual"]["grade"]
        if data["visual"].get("notes"):
            base["visual"]["notes"] = data["visual"]["notes"]
    llm_c = [c for c in (data.get("thumbnail_concepts") or []) if isinstance(c, dict)]
    draft_c = [c.model_dump() for c in draft.thumbnail_concepts]
    seen = {(c.get("style"), round(float(c.get("frame_time") or 0), 1)) for c in llm_c}
    merged_c = llm_c + [c for c in draft_c if (c["style"], round(c["frame_time"], 1)) not in seen]
    for i, c in enumerate(merged_c):
        c["id"] = f"t{i + 1}"
    base["thumbnail_concepts"] = merged_c[: max(len(draft_c), len(llm_c))]
    base["llm_generated"] = True
    base["planner"] = "llm"
    return base


def generate_creative_plan(ctx: PlanContext) -> tuple[CreativePlan, dict]:
    from app.services.llm_provider import planning_endpoint

    t = resolve_template(ctx)
    draft = deterministic_plan(ctx)
    draft, report = validate_and_repair(draft, ctx.analysis, t, ctx.transcript)
    if not planning_endpoint().configured:
        report["planner"] = "deterministic (no planning model configured)"
        return draft, report

    error = None
    for attempt in (1, 2):
        try:
            raw = _call_planning_llm(_llm_prompt(ctx, t, draft, error))
            data = coerce_llm_json(raw)
            merged = merge_llm(draft, data)
            plan, rep = validate_and_repair(merged, ctx.analysis, t, ctx.transcript)
            if rep["fixed"]:
                plan.planner = "llm+repair"
            rep["planner"] = plan.planner
            rep["attempts"] = attempt
            return plan, rep
        except (PlanInvalid, ValueError, json.JSONDecodeError) as exc:
            error = str(exc)
            logger.warning(f"Creative plan attempt {attempt} invalid for {ctx.video_id}: {error[:300]}")
        except Exception as exc:  # provider/network error — don't retry blindly
            logger.warning(f"Planning model unavailable for {ctx.video_id}: {exc}")
            error = f"provider error: {exc}"
            break
    report["planner"] = "deterministic (model output invalid or unavailable)"
    report["llm_error"] = (error or "")[:500]
    draft.adaptation_notes.append("The AI planner's output could not be validated, so this plan comes from the deterministic planner.")
    return draft, report


# ── targeted revisions ──────────────────────────────────────────────────────

_REV_RULES: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\b(shorter|cut (it )?down|tighter|trim)\b", re.I), "shorter"),
    (re.compile(r"\b(longer|extend)\b", re.I), "longer"),
    (re.compile(r"\b(no|remove|without) transitions?\b", re.I), "no_transitions"),
    (re.compile(r"\b(fewer|less|reduce( the number of)?) transitions?\b", re.I), "fewer_transitions"),
    (re.compile(r"\bmore transitions?\b", re.I), "more_transitions"),
    (re.compile(r"\b(first (few|five|5|3|three) seconds|hook|opening|start) .*?(engaging|stronger|better|punch)|\b(better|stronger) (hook|opening)\b", re.I), "better_hook"),
    (re.compile(r"\b(more|original) (of the )?(dialogue|talking|speech|audio)\b", re.I), "more_dialogue"),
    (re.compile(r"\b(less aggressive|calmer|softer|quieter|gentler) music\b|\bmusic (less aggressive|quieter|softer)\b", re.I), "softer_music"),
    (re.compile(r"\b(no|remove|without) music\b", re.I), "no_music"),
    (re.compile(r"\bmore cinematic\b|\bcinematic version\b", re.I), "cinematic"),
    (re.compile(r"\b(vertical|9:16|shorts?|reels?|tiktok)\b", re.I), "vertical"),
    (re.compile(r"\b(no|remove|without) captions?\b", re.I), "no_captions"),
    (re.compile(r"\b(faster|punchier|more energ\w+|more dynamic)\b", re.I), "faster"),
    (re.compile(r"\b(slower|calmer|more relaxed)\b", re.I), "slower"),
    (re.compile(r"thumbnail (headline|title|text)\b[^\"']*[\"']([^\"']{2,40})[\"']", re.I), "thumbnail_headline"),
]


def revise_deterministic(plan: CreativePlan, instruction: str, ctx: PlanContext) -> tuple[CreativePlan, list[str]]:
    """Rule-based targeted revision; preserves everything the instruction doesn't touch."""
    changes: list[str] = []
    p = plan.model_copy(deep=True)
    opts = dict(ctx.options)
    rebuild = False
    for rx, rule in _REV_RULES:
        m = rx.search(instruction)
        if not m:
            continue
        if rule == "shorter":
            num = re.search(r"(\d{1,4})\s*(s|sec|seconds)\b", instruction)
            opts["target_duration"] = float(num.group(1)) if num else round(p.total_duration() * 0.7, 1)
            rebuild = True
            changes.append(f"Target length → {opts['target_duration']:.0f}s")
        elif rule == "longer":
            opts["target_duration"] = round(p.total_duration() * 1.35, 1)
            rebuild = True
            changes.append(f"Target length → {opts['target_duration']:.0f}s")
        elif rule == "no_transitions":
            for it in p.timeline:
                it.transition_in, it.transition_duration = "cut", 0.0
            changes.append("All transitions replaced with clean cuts")
        elif rule == "fewer_transitions":
            tr = [it for it in p.timeline if it.transition_in != "cut"]
            for it in tr[::2]:
                it.transition_in, it.transition_duration = "cut", 0.0
            changes.append(f"Transitions reduced from {len(tr)} to {len(tr) - len(tr[::2])}")
        elif rule == "more_transitions":
            opts["intensity"] = min(1.0, (opts.get("intensity") or ctx.template.intensity) + 0.3)
            rebuild = True
            changes.append("More transitions (intensity up)")
        elif rule == "better_hook":
            cands = [c for c in ctx.analysis.get("hook_candidates", []) if abs(c["start"] - (p.hook.source_start or -1)) > 1]
            if cands:
                c = cands[0]
                first = p.timeline[0]
                shot = next((s for s in ctx.analysis.get("shots", []) if s["start"] <= c["start"] < s["end"]), None)
                if shot:
                    first.shot_id, first.source_start, first.source_end = shot["id"], c["start"], min(c["end"], shot["end"], c["start"] + 3.5)
                    first.reason = f"Stronger opening: {c['reason']}"
                    p.hook.source_start, p.hook.source_end, p.hook.reason = first.source_start, first.source_end, c["reason"]
                    p.hook.description = f"First {first.source_duration:.1f}s: {c['reason']}"
                    changes.append(f"New hook at {fmt(c['start'])}: {c['reason']}")
            for it in p.timeline[1:3]:
                if it.source_duration > 2.5 and it.role not in ("dialogue",):
                    it.source_end = round(it.source_start + it.source_duration * 0.75, 3)
            changes.append("Tightened the shots right after the hook")
        elif rule == "more_dialogue":
            p.music.choice.gain_under_speech_db -= 4
            opts["intensity"] = max(0.0, (opts.get("intensity") or ctx.template.intensity) - 0.2)
            ctx = PlanContext(**{**ctx.__dict__, "template": _with_policy(ctx.template, "preserve")})
            rebuild = True
            changes.append("Keeps more original dialogue; music 4 dB lower under speech")
        elif rule == "softer_music":
            p.music.energy = round(max(0.05, p.music.energy - 0.3), 3)
            p.music.genres = ["ambient", "chill_electronic", "acoustic", "lofi_hiphop"]
            p.music.choice.status = "pending"
            p.music.choice.gain_under_speech_db -= 4
            p.music.choice.gain_no_speech_db -= 4
            p.beat_sync.strength = round(p.beat_sync.strength * 0.5, 3)
            changes.append("Calmer music (energy −0.3, quieter, lighter beat sync); track will be re-selected")
        elif rule == "no_music":
            p.music.choice.status = "disabled"
            p.beat_sync.strength = 0.0
            changes.append("Music removed")
        elif rule == "cinematic":
            p.visual.grade = "teal_orange" if ctx.analysis.get("motion_mean", 0) > 0.3 else "moody_dark"
            for i, it in enumerate(p.timeline[1:], start=1):
                if i % 3 == 0:
                    it.transition_in, it.transition_duration = "dissolve", 0.7
                if it.motion == "none":
                    it.motion, it.motion_scale = "push_in", 1.06
            p.music.genres = ["cinematic_orchestral", "epic_trailer", "ambient"]
            p.music.choice.status = "pending"
            changes.append("More cinematic: film grade, slow push-ins, dissolves, orchestral score")
        elif rule == "vertical":
            opts["aspect_ratio"] = "9:16"
            p.output.aspect, (p.output.width, p.output.height) = "9:16", ASPECT_SIZES["9:16"]
            if p.total_duration() > 60:
                opts["target_duration"] = 55
                rebuild = True
            changes.append("Vertical 9:16 output" + (" and cut to under 60s" if rebuild else ""))
        elif rule == "no_captions":
            p.typography.caption_style = "none"
            changes.append("Captions turned off")
        elif rule == "faster":
            opts["intensity"] = min(1.0, (opts.get("intensity") or ctx.template.intensity) + 0.25)
            rebuild = True
            changes.append("Faster pacing (intensity up)")
        elif rule == "slower":
            opts["intensity"] = max(0.0, (opts.get("intensity") or ctx.template.intensity) - 0.25)
            rebuild = True
            changes.append("Slower pacing (intensity down)")
        elif rule == "thumbnail_headline":
            new = m.group(2).strip()
            for c in p.thumbnail_concepts:
                c.headline = new
            changes.append(f"Thumbnail headline → \"{new}\"")
    if rebuild:
        keep_hook = p.timeline[0]
        ctx2 = PlanContext(**{**ctx.__dict__, "options": opts})
        fresh = deterministic_plan(ctx2)
        fresh.timeline[0] = keep_hook.model_copy()
        # carry over decisions the instruction didn't touch
        fresh.typography.caption_style = p.typography.caption_style
        fresh.thumbnail_concepts = p.thumbnail_concepts
        fresh.music.genres, fresh.music.energy = p.music.genres, p.music.energy
        fresh.music.choice = p.music.choice
        fresh.visual = p.visual
        fresh.output.aspect, fresh.output.width, fresh.output.height = p.output.aspect, p.output.width, p.output.height
        p = fresh
    return p, changes


def _with_policy(t: Template, policy: str) -> Template:
    from dataclasses import replace
    return replace(t, dialogue_policy=policy)


def revise_creative_plan(plan: CreativePlan, instruction: str, ctx: PlanContext) -> tuple[CreativePlan, dict]:
    from app.services.llm_provider import planning_endpoint

    t = resolve_template(ctx)
    if planning_endpoint().configured:
        try:
            current = plan.model_dump(include={"creative_direction", "hook", "narrative", "timeline", "pacing_notes",
                                                "music", "beat_sync", "sound_design", "typography", "visual",
                                                "storytelling_devices", "ending", "thumbnail_concepts", "output"})
            prompt = "\n\n".join([
                "You are revising an existing video edit plan. Apply ONLY the user's request. Keep every timeline item, "
                "effect and setting the request does not concern exactly as it is (same ids). Cite source timestamps "
                "for any new or moved item. Never cut inside a sentence when the template protects dialogue.",
                f"User request: {instruction[:1500]}",
                f"Template: {json.dumps(t.to_dict())}",
                f"Footage analysis: {json.dumps(_compact_analysis(ctx))}",
                f"Current plan: {json.dumps(current)}",
                "Reply with ONLY a JSON object containing the top-level fields you CHANGE (e.g. just \"timeline\", "
                "or just \"typography\" with its full \"events\" list) — omit every field you leave as it is; "
                "unchanged fields are kept automatically. Include \"changes\": [\"short description of each change\"]. "
                "If the request asks for on-screen text (captions, titles, callouts, labels), add typography events "
                "(kind: title_card | section_label | lower_third | callout | cta; start/duration in timeline seconds).",
            ])
            data = coerce_llm_json(_call_planning_llm(prompt, max_tokens=12000, json_mode=True))
            changes = [str(c) for c in data.pop("changes", [])][:20]
            merged = merge_llm(plan, data)
            merged["music"]["choice"] = plan.music.choice.model_dump() if not data.get("music") else {**plan.music.choice.model_dump(), "status": "pending"}
            new_plan, rep = validate_and_repair(merged, ctx.analysis, t, ctx.transcript)
            rep["changes"] = changes
            rep["planner"] = "llm"
            new_plan.user_instructions = instruction
            return new_plan, rep
        except Exception as exc:
            logger.warning(f"LLM revision failed, using rule-based revision: {exc}")
    new_plan, changes = revise_deterministic(plan, instruction, ctx)
    new_plan, rep = validate_and_repair(new_plan, ctx.analysis, t, ctx.transcript)
    rep["changes"] = changes or ["Nothing was changed: no automatic rule matches this request and the AI revision didn't succeed. Try rephrasing it."]
    rep["planner"] = "rules"
    new_plan.user_instructions = instruction
    return new_plan, rep


# ── persistence mapping ─────────────────────────────────────────────────────

_EFFECT_FOR_MOTION = {"punch_in": "zoom_in", "push_in": "zoom_in", "punch_out": "zoom_out", "pull_out": "zoom_out"}


def plan_to_segments(plan: CreativePlan, analysis: dict, transcript: list[dict] | None = None) -> list[dict]:
    """
    Rows for edit_plan_segments: one KEEP row per timeline item (in order) and
    CUT rows explaining what was left out, so the review UI can show every AI
    decision with a reason.
    """
    rows: list[dict] = []
    for order, it in enumerate(plan.timeline):
        rows.append({
            "item_id": it.id, "scene_id": it.shot_id, "action": "keep", "order": order,
            "start_ts": it.source_start, "end_ts": it.source_end,
            "reason": it.reason, "caption": it.text_overlay or "", "text_overlay": it.text_overlay,
            "effect": _EFFECT_FOR_MOTION.get(it.motion, "fade" if it.transition_in in ("fade", "fadeblack", "fadewhite") else
                                             "dissolve" if it.transition_in == "dissolve" else "none"),
            "fade_in": it.transition_duration if it.transition_in != "cut" else None,
            "confidence": it.confidence, "category": it.category,
        })
    used: dict[str, list[tuple[float, float]]] = {}
    for sh in analysis.get("shots", []):
        for it in plan.timeline:  # dialogue items may run across a scene change
            a0, b0 = max(it.source_start, sh["start"]), min(it.source_end, sh["end"])
            if b0 - a0 > 0.05:
                used.setdefault(sh["id"], []).append((a0, b0))
    silences = analysis.get("silences", [])
    transcript = transcript or []
    shots_all = analysis.get("shots", [])
    kept_shots = [sh for sh in shots_all if sh["id"] in used]
    weakest = min((sh["quality"] * 0.5 + sh["motion"] * 0.5 for sh in kept_shots), default=0.0)
    total = plan.total_duration()
    music_led = plan.music.choice.status != "disabled" and plan.beat_sync.strength >= 0.5
    for sh in shots_all:
        spans = sorted(used.get(sh["id"], []))
        gaps = []
        cur = sh["start"]
        for s, e in spans:
            if s - cur >= 0.5:
                gaps.append((cur, s))
            cur = max(cur, e)
        if sh["end"] - cur >= 0.5:
            gaps.append((cur, sh["end"]))
        kept = sum(max(0.0, min(e, sh["end"]) - max(s, sh["start"])) for s, e in spans)
        for s, e in gaps:
            sil = sum(max(0.0, min(e, b) - max(s, a)) for a, b in silences)
            whole = not spans
            line = next((seg for seg in transcript
                         if min(e, seg["end"]) - max(s, seg["start"]) > 0.5 * max(0.1, seg["end"] - seg["start"])), None)
            handle = (e <= sh["usable_start"] + 0.05) or (s >= sh["usable_end"] - 0.05)
            if "black" in sh["flags"]:
                cat, why = "unusable", "Black / empty frames"
            elif sil > 0.6 * (e - s) and sh["speech_coverage"] > 0.1:
                cat, why = "silence", f"Dead air ({e - s:.1f}s of silence between lines)"
            elif handle:
                cat, why = "trim", "Shot head/tail: camera settling or transition frames"
            elif whole and ("blurry" in sh["flags"] or "dark" in sh["flags"] or "overexposed" in sh["flags"]):
                cat, why = "low_quality", f"Weak image ({', '.join(f for f in sh['flags'] if f in ('blurry', 'dark', 'overexposed'))})"
            elif whole and "static" in sh["flags"]:
                cat, why = "static", "Static shot with no action or dialogue"
            elif line is not None and sh["speech_coverage"] > 0.3:
                txt = (line.get("text") or "").strip()
                cat, why = "trim", (f"Weaker line cut: \"{txt[:70]}\"" if txt else "Lines that are less essential than the ones kept")
            elif whole:
                score = sh["quality"] * 0.5 + sh["motion"] * 0.5
                cat, why = "trim", (f"Not used: motion {sh['motion']:.2f}, quality {sh['quality']:.2f} (score {score:.2f} vs "
                                    f"{weakest:.2f} for the weakest shot kept); the {total:.0f}s cut only has room for the strongest moments")
            else:
                cat, why = "trim", (f"Trimmed for pace: {kept:.1f}s of this {sh['end'] - sh['start']:.1f}s shot is used"
                                    + (" (cut to the beat)" if music_led else "")
                                    + f"; {s:.1f}-{e:.1f}s is the slower, less dynamic part")
            rows.append({
                "item_id": None, "scene_id": sh["id"], "action": "cut", "order": 0,
                "start_ts": round(s, 3), "end_ts": round(e, 3), "reason": why, "caption": "",
                "text_overlay": None, "effect": "none", "fade_in": None,
                "confidence": round(0.9 if cat in ("unusable", "silence") else 0.55 + 0.3 * (1 - sh["quality"]), 3),
                "category": cat,
            })
    return rows
