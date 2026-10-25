"""
Highlight suggestions from the stored footage analysis.

Candidates come from quotable lines (extended to complete sentences), action
peaks and emotional moments; overlapping candidates are merged and each one
explains why it was picked. Runs on data the pipeline already computed, so it
needs no upload and no external model.
"""

from __future__ import annotations

import re

from app.services.creative.analysis import hook_text_score


def _fmt(t: float) -> str:
    return f"{int(t // 60)}:{int(t % 60):02d}"


def _title(text: str, fallback: str) -> str:
    words = re.findall(r"[A-Za-z0-9'$%-]+", text)
    return (" ".join(words[:7]) + ("…" if len(words) > 7 else "")) if words else fallback


def suggest_highlights(analysis: dict, transcript: list[dict], count: int = 6, clip_seconds: float = 30.0,
                       goal: str | None = None) -> dict:
    shots = analysis.get("shots", [])
    duration = float((analysis.get("media") or {}).get("duration") or (shots[-1]["end"] if shots else 0.0))
    goal_words = {w.lower() for w in re.findall(r"[A-Za-z]{4,}", goal or "")}
    cands: list[dict] = []

    # 1) quotable lines, extended to whole sentences up to clip_seconds
    lines = sorted(transcript, key=lambda s: s["start"])
    for i, seg in enumerate(lines):
        score = hook_text_score(seg["text"])
        if goal_words and goal_words & {w.lower() for w in re.findall(r"[A-Za-z]{4,}", seg["text"])}:
            score += 0.3
        if score < 0.3:
            continue
        start, end, texts = seg["start"], seg["end"], [seg["text"]]
        j = i + 1
        while j < len(lines) and lines[j]["end"] - start <= clip_seconds and lines[j]["start"] - end < 1.5:
            end = lines[j]["end"]
            texts.append(lines[j]["text"])
            j += 1
        cands.append({"start": start, "end": end, "score": min(1.0, score), "kind": "line",
                      "title": _title(seg["text"], f"Moment at {_fmt(start)}"),
                      "reason": f"Strong line at {_fmt(start)}" + (" with a question" if "?" in seg["text"] else "")
                      + (" matching your goal" if goal_words else ""),
                      "caption": seg["text"].strip()[:120]})

    # 2) action peaks and emotional moments
    for sh in shots:
        if "black" in sh["flags"]:
            continue
        if sh["motion"] > 0.5 or sh["emotion"] > 0.6:
            c = sh["motion_peak_t"]
            half = min(clip_seconds, max(4.0, sh["duration"])) / 2
            s, e = max(0.0, c - half), min(duration or c + half, c + half)
            kind = "action" if sh["motion"] >= sh["emotion"] else "emotion"
            cands.append({"start": s, "end": e, "score": round(0.6 * max(sh["motion"], sh["emotion"]) + 0.4 * sh["quality"], 3),
                          "kind": kind,
                          "title": (sh.get("description") or "")[:60] or f"{kind.capitalize()} at {_fmt(c)}",
                          "reason": f"{'High motion' if kind == 'action' else 'Emotional peak'} at {_fmt(c)} "
                                    f"(motion {sh['motion']:.2f}, energy {sh['audio_energy']:.2f})",
                          "caption": (sh.get("text") or "")[:120] or None})

    cands.sort(key=lambda c: -c["score"])
    picked: list[dict] = []
    for c in cands:
        if all(min(c["end"], p["end"]) - max(c["start"], p["start"]) < 0.4 * (c["end"] - c["start"]) for p in picked):
            picked.append(c)
        if len(picked) >= count:
            break
    picked.sort(key=lambda c: c["start"])
    return {
        "source": "analysis",
        "highlights": [{"title": p["title"], "start": round(p["start"], 2), "end": round(p["end"], 2),
                        "reason": p["reason"], "score": round(p["score"] * 100), "caption": p["caption"],
                        "kind": p["kind"]} for p in picked],
    }
