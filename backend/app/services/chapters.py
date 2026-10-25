"""
YouTube chapters + description draft, computed on the EDITED timeline.

Rules YouTube enforces (otherwise it ignores chapters): the first chapter is
at 0:00, there are at least three, and each lasts at least 10 seconds.
"""

from __future__ import annotations

import re

from loguru import logger

from app.services.creative.analysis import hook_text_score

MIN_CHAPTER = 10.0
_STOP = set("""a an the and or but if so of to in on at for with from by as is are was were be it this that
i you he she we they my your our not no do just very really can will would about into than then there
here what which who when where why how all some more most only also like um uh yeah okay ok gonna""".split())


def _fmt(t: float) -> str:
    t = int(max(0.0, t))
    h, m, s = t // 3600, (t % 3600) // 60, t % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _timeline_items(plan, segs, scene_map) -> list[dict]:
    """[{start, end, src_start, src_end, speed, beat?}] in timeline order."""
    if plan.creative:
        from app.services.creative.orchestrator import load_plan, sync_with_segments
        from app.services.creative.validator import compute_timeline_positions
        cp = sync_with_segments(load_plan(plan), segs, scene_map)
        compute_timeline_positions(cp.timeline)
        beats = {}
        for b in cp.narrative:
            for iid in b.item_ids:
                beats.setdefault(iid, b.beat)
        return [{"start": it.timeline_start, "end": it.timeline_end, "src_start": it.source_start,
                 "src_end": it.source_end, "speed": it.speed, "beat": beats.get(it.id)} for it in cp.timeline]
    out, t = [], 0.0
    from app.models.edit_plan import EditSegmentAction
    for s in sorted([s for s in segs if s.action == EditSegmentAction.KEEP], key=lambda s: s.order):
        sc = scene_map.get(s.scene_id)
        a = s.start_ts if s.start_ts is not None else (sc.start_time if sc else 0.0)
        b = s.end_ts if s.end_ts is not None else (sc.end_time if sc else a)
        out.append({"start": t, "end": t + (b - a), "src_start": a, "src_end": b, "speed": 1.0, "beat": None})
        t += b - a
    return out


def _lines_on_timeline(items: list[dict], transcript: list[dict]) -> list[dict]:
    lines = []
    for it in items:
        for seg in transcript:
            a, b = max(seg["start"], it["src_start"]), min(seg["end"], it["src_end"])
            if b - a > 0.2:
                lines.append({"t": it["start"] + (a - it["src_start"]) / it["speed"], "text": seg["text"].strip()})
    return lines


def _title_for(texts: list[str], fallback: str) -> str:
    counts: dict[str, int] = {}
    order: list[str] = []
    for txt in texts:
        for w in re.findall(r"[A-Za-z][A-Za-z'-]{2,}", txt):
            lw = w.lower()
            if lw in _STOP:
                continue
            if lw not in counts:
                order.append(w)
            counts[lw] = counts.get(lw, 0) + 1
    if not order:
        return fallback
    best_line = max(texts, key=hook_text_score) if texts else ""
    words = [w for w in re.findall(r"[A-Za-z0-9'-]+", best_line) if w.lower() not in _STOP][:5]
    if 2 <= len(words) <= 5:
        return " ".join(words).capitalize()
    top = sorted(order, key=lambda w: -counts[w.lower()])[:3]
    return " ".join(top).capitalize()


def build_chapters(plan, segs, scene_map, transcript: list[dict], title: str | None = None) -> dict:
    items = _timeline_items(plan, segs, scene_map)
    total = items[-1]["end"] if items else 0.0
    lines = _lines_on_timeline(items, transcript)
    problems: list[str] = []

    # candidate boundaries: narrative beat changes, else evenly spaced item starts
    bounds = [0.0]
    prev_beat = items[0]["beat"] if items else None
    for it in items[1:]:
        if it["beat"] and it["beat"] != prev_beat:
            bounds.append(it["start"])
            prev_beat = it["beat"]
    if len(bounds) < 3 and total >= 3 * MIN_CHAPTER:
        target = max(MIN_CHAPTER, total / min(8, max(3, int(total // 45) or 3)))
        bounds = [0.0]
        for it in items[1:]:
            if it["start"] - bounds[-1] >= target and total - it["start"] >= MIN_CHAPTER:
                bounds.append(it["start"])
    # enforce minimum length
    cleaned = [0.0]
    for b in bounds[1:]:
        if b - cleaned[-1] >= MIN_CHAPTER and total - b >= MIN_CHAPTER:
            cleaned.append(b)
    chapters = []
    for k, b in enumerate(cleaned):
        e = cleaned[k + 1] if k + 1 < len(cleaned) else total
        texts = [l["text"] for l in lines if b <= l["t"] < e]
        beat = next((it["beat"] for it in items if abs(it["start"] - b) < 0.05 and it["beat"]), None)
        fallback = "Intro" if k == 0 else (beat or f"Part {k + 1}")
        chapters.append({"start": round(b, 2), "timestamp": _fmt(b), "title": _title_for(texts, fallback)[:60]})

    if total < 3 * MIN_CHAPTER:
        problems.append(f"The edit is {total:.0f}s; YouTube needs at least 30s for three 10-second chapters.")
    if len(chapters) < 3:
        problems.append("YouTube needs at least three chapters.")
    valid = not problems

    description, source = _description(lines, title, chapters if valid else [])
    block = description
    if valid:
        block += "\n\nChapters:\n" + "\n".join(f"{c['timestamp']} {c['title']}" for c in chapters)
    return {"chapters": chapters, "valid": valid, "problems": problems, "duration": round(total, 2),
            "description": description, "description_source": source, "text": block, "draft": True}


def _description(lines: list[dict], title: str | None, chapters: list[dict]) -> tuple[str, str]:
    from app.services.llm_provider import text_endpoint, make_client

    transcript = " ".join(l["text"] for l in lines)[:6000]
    ep = text_endpoint()
    if ep and transcript:
        try:
            client = make_client(ep)
            resp = client.chat.completions.create(
                model=ep.model, max_tokens=300, temperature=0.4,
                messages=[{"role": "user", "content":
                           "Write a 2-3 sentence YouTube description for this video. Only state what the "
                           "transcript says; no hashtags, no emojis, no made-up claims.\n"
                           f"Title: {title or ''}\nTranscript (edited order): {transcript}"}],
            )
            text = (resp.choices[0].message.content or "").strip()
            if text:
                return text[:900], "ai"
        except Exception as exc:
            logger.warning(f"Description model failed, using extractive draft: {exc}")
    if not lines:
        return (title or "").strip(), "title"
    ranked = sorted(lines, key=lambda l: -hook_text_score(l["text"]))
    picks = sorted(ranked[:2], key=lambda l: l["t"])
    return " ".join(p["text"].rstrip(".") + "." for p in picks)[:500], "extractive"
