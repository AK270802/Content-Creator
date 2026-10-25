"""
Plan validation and bounded repair.

The engine never renders unvalidated AI output. `validate_and_repair` runs a
single deterministic pass that fixes what it safely can (clamping ranges,
snapping cuts off words, dropping unsupported effects, enforcing duration)
and reports every change. If nothing renderable survives, it raises
PlanInvalid so the caller can replan (bounded: the planner tries once).
"""

from __future__ import annotations

import math
from typing import Any

from pydantic import ValidationError

from app.services.creative.plan_schema import (
    CreativePlan, TimelineItem, SoundCue, SUPPORTED_MOTIONS,
)
from app.services.creative.templates import (
    Template, SUPPORTED_TRANSITIONS, SUPPORTED_GRADES, SUPPORTED_CAPTION_STYLES, SUPPORTED_SFX,
)

MIN_ITEM_SECONDS = 0.35
MAX_TEXT_CHARS = 64


class PlanInvalid(Exception):
    pass


# ── geometry helpers (pure) ─────────────────────────────────────────────────

def compute_timeline_positions(items: list[TimelineItem]) -> float:
    """Assign timeline_start/end; transitions overlap the previous clip."""
    t = 0.0
    for i, it in enumerate(items):
        overlap = 0.0
        if i > 0 and it.transition_in != "cut":
            overlap = min(it.transition_duration, items[i - 1].out_duration * 0.45, it.out_duration * 0.45)
            it.transition_duration = round(overlap, 3)
        start = max(0.0, t - overlap)
        it.timeline_start = round(start, 3)
        it.timeline_end = round(start + it.out_duration, 3)
        t = it.timeline_end
    return t


def _words_in(transcript: list[dict], start: float, end: float) -> list[dict]:
    out = []
    for seg in transcript:
        if seg["end"] < start - 0.5 or seg["start"] > end + 0.5:
            continue
        words = seg.get("words") or []
        if words:
            out.extend(words)
        else:
            out.append({"start": seg["start"], "end": seg["end"], "text": seg.get("text", ""), "_sentence": True})
    return out


def snap_out_of_words(t: float, transcript: list[dict], *, edge: str, sentence_safe: bool,
                      lo: float, hi: float, max_shift: float = 3.0) -> float:
    """
    Move a cut point so it doesn't split a word (or, if sentence_safe, a
    sentence). `edge` = "start" moves to the beginning of the unit it lands in,
    "end" moves to its end. The result stays inside [lo, hi].
    """
    for seg in transcript:
        s, e = float(seg["start"]), float(seg["end"])
        if not (s + 0.05 < t < e - 0.05):
            continue
        if sentence_safe:
            target = s if edge == "start" else e
            if abs(target - t) <= max_shift and lo <= target <= hi:
                return round(target, 3)
        for w in seg.get("words") or []:
            ws, we = float(w["start"]), float(w["end"])
            if ws + 0.02 < t < we - 0.02:
                target = ws if edge == "start" else we
                if lo <= target <= hi:
                    return round(target, 3)
                return round(t, 3)
        break
    return round(t, 3)


def speech_inside(start: float, end: float, transcript: list[dict]) -> bool:
    return any(seg["start"] < end and seg["end"] > start for seg in transcript)


def boundary_in_speech(t: float, transcript: list[dict], margin: float = 0.08) -> bool:
    for seg in transcript:
        for w in seg.get("words") or [{"start": seg["start"], "end": seg["end"]}]:
            if float(w["start"]) + margin < t < float(w["end"]) - margin:
                return True
    return False


_ROLES = {"hook", "context", "setup", "build", "action", "dialogue", "reaction", "broll", "reveal", "payoff",
          "cta", "ending", "support", "establishing"}


def _sanitize(raw: dict) -> dict:
    """Coerce enum-like fields from model output to supported values before schema validation."""
    raw = dict(raw)
    items = []
    for it in raw.get("timeline") or []:
        if not isinstance(it, dict):
            continue
        it = dict(it)
        if it.get("motion") not in SUPPORTED_MOTIONS:
            it["motion"] = "none"
        if it.get("role") not in _ROLES:
            it["role"] = "support"
        for k in ("speed", "motion_scale", "transition_duration", "confidence"):
            if k in it and not isinstance(it[k], (int, float)):
                it.pop(k)
        items.append(it)
    raw["timeline"] = items
    return raw


# ── main pass ───────────────────────────────────────────────────────────────

def validate_and_repair(
    raw: dict | CreativePlan,
    analysis: dict,
    template: Template,
    transcript: list[dict],
) -> tuple[CreativePlan, dict]:
    fixed: list[str] = []
    warnings: list[str] = []

    if isinstance(raw, CreativePlan):
        plan = raw.model_copy(deep=True)
    else:
        raw = _sanitize(raw)
        try:
            plan = CreativePlan.model_validate(raw)
        except ValidationError as exc:
            raise PlanInvalid(f"Plan does not match schema: {exc.errors()[:5]}") from exc

    shots = {s["id"]: s for s in analysis.get("shots", [])}
    media = analysis.get("media") or {}
    src_duration = float(media.get("duration") or 0.0) or max((s["end"] for s in shots.values()), default=0.0)
    fps = float(media.get("fps") or 30.0)
    # Music-led templates still keep spoken lines whole when the footage has a speaker
    sentence_safe = template.dialogue_policy in ("preserve", "trim_pauses") or (
        not template.free_ranges and float(analysis.get("speech_ratio") or 0) > 0.15)
    allowed_tr = set(template.transitions.allowed) & SUPPORTED_TRANSITIONS
    allowed_tr.add("cut")

    # 1. items: references, ranges, speed, motion, transitions, text
    good: list[TimelineItem] = []
    seen_ids: set[str] = set()
    for idx, it in enumerate(plan.timeline):
        if it.id in seen_ids or not it.id:
            it.id = f"c{idx + 1}"
            fixed.append(f"Item {idx + 1}: duplicate/missing id renamed to {it.id}")
        seen_ids.add(it.id)
        shot = shots.get(it.shot_id)
        if shot is None:
            # LLMs sometimes cite a shot by time only — recover the shot containing the range
            mid = (it.source_start + it.source_end) / 2
            shot = next((s for s in shots.values() if s["start"] <= mid < s["end"]), None)
            if shot is None:
                fixed.append(f"{it.id}: unknown shot '{it.shot_id}' — removed")
                continue
            fixed.append(f"{it.id}: shot id corrected to the shot containing {mid:.1f}s")
            it.shot_id = shot["id"]
        lo, hi = float(shot["start"]), float(shot["end"])
        s0, e0 = it.source_start, it.source_end
        if template.free_ranges or (sentence_safe and speech_inside(s0, e0, transcript)):
            # A spoken line may cross a scene change; sentence integrity wins
            # over shot purity, so dialogue items are bounded by the video.
            lo, hi = 0.0, src_duration or hi
        if not (math.isfinite(s0) and math.isfinite(e0)):
            fixed.append(f"{it.id}: non-numeric range — removed")
            continue
        s, e = max(lo, min(s0, hi)), max(lo, min(e0, hi))
        if e < s:
            s, e = e, s
        if (s, e) != (s0, e0):
            fixed.append(f"{it.id}: range {s0:.2f}-{e0:.2f}s clamped to shot bounds {s:.2f}-{e:.2f}s")
        # Never cut inside a word; also not inside a sentence when the template protects dialogue
        if transcript:
            ns = snap_out_of_words(s, transcript, edge="start", sentence_safe=sentence_safe, lo=lo, hi=hi)
            ne = snap_out_of_words(e, transcript, edge="end", sentence_safe=sentence_safe, lo=lo, hi=hi)
            if (ns, ne) != (round(s, 3), round(e, 3)):
                fixed.append(f"{it.id}: cut points moved off speech ({s:.2f}->{ns:.2f}, {e:.2f}->{ne:.2f})")
            s, e = ns, ne
        if e - s < MIN_ITEM_SECONDS:
            fixed.append(f"{it.id}: shorter than {MIN_ITEM_SECONDS}s after repair — removed")
            continue
        it.source_start, it.source_end = round(s, 3), round(e, 3)

        speed = float(it.speed or 1.0)
        min_speed = 0.5 if fps >= 48 else 0.85
        max_speed = max(1.0, template.motion.max_speed if template.motion.speed_ramps else 1.0)
        if speech_inside(s, e, transcript) and template.dialogue_policy != "music_first":
            min_speed, max_speed = max(min_speed, 0.95), min(max_speed, 1.1)
        new_speed = min(max(speed, min_speed), max_speed)
        if abs(new_speed - speed) > 1e-3:
            fixed.append(f"{it.id}: speed {speed:.2f}x limited to {new_speed:.2f}x (source {fps:.0f}fps / speech / template)")
        it.speed = round(new_speed, 3)

        if it.motion not in SUPPORTED_MOTIONS:
            fixed.append(f"{it.id}: unsupported motion '{it.motion}' → none")
            it.motion = "none"
        if template.motion.punch_in == "none" and it.motion in ("punch_in", "punch_out"):
            it.motion = "push_in" if template.motion.animated_zoom else "none"
            fixed.append(f"{it.id}: template avoids punch-ins → {it.motion}")
        it.motion_scale = round(min(max(it.motion_scale or 1.0, 1.0), 1.35), 3)

        tr = it.transition_in or "cut"
        if tr not in allowed_tr:
            fixed.append(f"{it.id}: transition '{tr}' not allowed by template → {template.transitions.default if template.transitions.default in allowed_tr else 'cut'}")
            tr = template.transitions.default if template.transitions.default in allowed_tr else "cut"
        if not good:
            tr = "cut"
        it.transition_in = tr
        it.transition_duration = 0.0 if tr == "cut" else round(min(max(it.transition_duration or template.transitions.duration, 0.12), 1.2), 3)

        if it.text_overlay:
            txt = " ".join(it.text_overlay.split())
            if len(txt) > MAX_TEXT_CHARS:
                txt = txt[: MAX_TEXT_CHARS - 1].rstrip() + "…"
                fixed.append(f"{it.id}: on-screen text shortened")
            it.text_overlay = txt or None
        it.emphasis_words = [w for w in it.emphasis_words if isinstance(w, str) and w.strip()][:6]
        it.confidence = round(min(max(float(it.confidence or 0.5), 0.0), 1.0), 3)
        good.append(it)

    # 2. remove near-duplicate source ranges (keeps the first occurrence)
    deduped: list[TimelineItem] = []
    for it in good:
        dup = next((d for d in deduped if
                    min(d.source_end, it.source_end) - max(d.source_start, it.source_start)
                    > 0.6 * min(d.source_duration, it.source_duration)), None)
        if dup and not (template.ending == "loop" and it is good[-1]):
            fixed.append(f"{it.id}: repeats {dup.id} ({it.source_start:.1f}s) — removed")
            continue
        deduped.append(it)
    if not deduped:
        raise PlanInvalid("No renderable timeline items after validation")

    # 3. transition density cap
    budget = template.transitions.max_per_minute
    if budget >= 0:
        total_out = sum(i.out_duration for i in deduped)
        cap = max(0, int(round(budget * total_out / 60.0)))
        tr_items = [i for i in deduped if i.transition_in != "cut"]
        if len(tr_items) > cap:
            for it in tr_items[cap:]:
                it.transition_in, it.transition_duration = "cut", 0.0
            fixed.append(f"Transitions reduced to {cap} (template allows {budget:g}/min)")

    # 4. duration constraints (drop lowest-confidence non-hook items; never below min)
    out = plan.output
    max_d = out.max_duration
    total = compute_timeline_positions(deduped)
    if total > max_d * 1.02:
        protected = {deduped[0].id, deduped[-1].id}
        removable = sorted([i for i in deduped if i.id not in protected], key=lambda i: (i.confidence, -i.out_duration))
        while total > max_d * 1.02 and removable:
            victim = removable.pop(0)
            deduped.remove(victim)
            total = compute_timeline_positions(deduped)
            fixed.append(f"{victim.id} dropped to respect the {max_d:.0f}s maximum")
        if total > max_d * 1.02:
            last = deduped[-1]
            excess = total - max_d
            new_end = max(last.source_start + MIN_ITEM_SECONDS, last.source_end - excess * last.speed)
            last.source_end = round(new_end, 3)
            total = compute_timeline_positions(deduped)
            fixed.append(f"{last.id} trimmed to fit {max_d:.0f}s")
    if total < out.min_duration:
        warnings.append(f"Edit is {total:.1f}s, shorter than the {out.min_duration:.0f}s minimum — footage is limited")
    if abs(total - out.target_duration) > max(8.0, 0.35 * out.target_duration):
        warnings.append(f"Edit runs {total:.1f}s vs target {out.target_duration:.0f}s")

    plan.timeline = deduped

    # 5. typography / visual / sfx sanity
    ty = plan.typography
    if ty.caption_style not in SUPPORTED_CAPTION_STYLES:
        fixed.append(f"Caption style '{ty.caption_style}' unsupported → {template.typography.caption_style}")
        ty.caption_style = template.typography.caption_style
    ty.events = [ev for ev in ty.events if ev.text.strip() and 0 <= ev.start < total and ev.duration > 0.2]
    for ev in ty.events:
        ev.text = " ".join(ev.text.split())[:MAX_TEXT_CHARS]
        ev.duration = round(min(ev.duration, max(0.5, total - ev.start)), 3)
    if plan.visual.grade not in SUPPORTED_GRADES:
        fixed.append(f"Grade '{plan.visual.grade}' unsupported → {template.grade}")
        plan.visual.grade = template.grade
    plan.visual.grade_strength = round(min(max(plan.visual.grade_strength, 0.0), 1.0), 3)

    cues: list[SoundCue] = []
    allowed_sfx = set(template.sfx.kinds) & SUPPORTED_SFX
    max_cues = 0
    if template.sfx.level != "none" and template.sfx.max_per_minute > 0:
        max_cues = max(1, int(round(template.sfx.max_per_minute * total / 60.0)))
    for c in sorted(plan.sound_design, key=lambda c: c.time):
        if c.kind not in allowed_sfx or not (0 <= c.time < total):
            continue
        beds = ("riser", "swell", "ambience")
        if cues and c.kind not in beds and cues[-1].kind not in beds and c.time - cues[-1].time < 0.8:
            continue
        c.gain_db = round(min(c.gain_db, template.sfx.gain_db), 1)
        cues.append(c)
    if len(cues) > max_cues:
        fixed.append(f"Sound effects capped at {max_cues} (template density)")
        prio = {"riser": 0, "impact": 1, "boom": 1, "drop": 1, "whoosh": 2}
        keep = sorted(cues, key=lambda c: (prio.get(c.kind, 3), c.time))[:max_cues]
        cues = sorted(keep, key=lambda c: c.time)
    plan.sound_design = cues

    # 6. hook / ending references
    if plan.ending.item_id and plan.ending.item_id not in {i.id for i in plan.timeline}:
        plan.ending.item_id = plan.timeline[-1].id
    for beat in plan.narrative:
        beat.item_ids = [i for i in beat.item_ids if i in {t.id for t in plan.timeline}]
    concepts = []
    for c in plan.thumbnail_concepts:
        if not (0 <= c.frame_time <= src_duration + 0.01):
            c.frame_time = plan.timeline[0].source_start
            fixed.append(f"Thumbnail concept {c.id}: frame time out of range → first timeline frame")
        c.headline = " ".join(c.headline.split())[:40]
        concepts.append(c)
    plan.thumbnail_concepts = concepts

    report = {
        "valid": True,
        "fixed": fixed,
        "warnings": warnings,
        "items": len(plan.timeline),
        "duration": round(total, 3),
        "transitions": sum(1 for i in plan.timeline if i.transition_in != "cut"),
    }
    plan.validation = report
    return plan, report


def coerce_llm_json(text: str) -> dict[str, Any]:
    """Extract the first JSON object from an LLM reply (handles ``` fences / prose)."""
    import json
    import re

    t = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", t, re.S)
    if fence:
        t = fence.group(1)
    start = t.find("{")
    end = t.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("No JSON object in model reply")
    return json.loads(t[start : end + 1])
