"""
Style memory learned from review decisions.

A decision is recorded as (action, category, verdict): e.g. the user
*rejected* a *cut* in category *silence* — they want pauses kept. Words from
the AI's free-text reason are deliberately not used: they're ambiguous and
can steer the planner the wrong way.
"""

from __future__ import annotations

_PHRASES = {
    ("cut", "silence"): ("keeps more natural pauses", "remove pauses more aggressively"),
    ("cut", "trim"): ("keeps more of the original material", "trims harder"),
    ("cut", "low_quality"): ("keeps imperfect but meaningful shots", "drops weak shots"),
    ("cut", "static"): ("keeps static shots", "drops static shots"),
    ("cut", "filler"): ("keeps filler words", "removes filler words"),
    ("keep", "hook"): ("prefers a different kind of opening", "likes strong cold opens"),
    ("keep", "highlight"): ("is pickier about highlight shots", "likes the highlight picks"),
    ("keep", "keep"): ("is pickier about which lines stay", "agrees with the chosen lines"),
    ("keep", "broll"): ("uses less supporting footage", "likes supporting footage"),
}


def record(memory: dict, action: str, category: str | None, verdict: str) -> dict:
    key = f"{action}:{category or 'other'}"
    entry = dict(memory.get(key) or {"accepted": 0, "rejected": 0})
    if verdict in ("accepted", "rejected"):
        entry[verdict] = int(entry.get(verdict, 0)) + 1
    out = dict(memory)
    out[key] = entry
    return out


def hints(memory: dict, min_events: int = 3) -> list[str]:
    """Plain-language preferences for the planner prompt and the UI."""
    out = []
    for key, e in sorted(memory.items(), key=lambda kv: -(kv[1].get("accepted", 0) + kv[1].get("rejected", 0))):
        acc, rej = int(e.get("accepted", 0)), int(e.get("rejected", 0))
        if acc + rej < min_events:
            continue
        action, _, category = key.partition(":")
        when_rej, when_acc = _PHRASES.get(
            (action, category),
            (f"disagrees with {action}s of type '{category}'", f"agrees with {action}s of type '{category}'"),
        )
        if rej > acc and rej >= 2 * max(acc, 1) - 1:
            out.append(f"Editor {when_rej} (rejected {rej} of {acc + rej} '{category}' {action}s)")
        elif acc >= 3 * max(rej, 1):
            out.append(f"Editor {when_acc} (accepted {acc} of {acc + rej})")
    return out[:8]
