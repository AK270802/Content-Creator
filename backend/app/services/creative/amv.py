"""
Creator beat-edit ("AMV style") section planner.

Shape of the edit, in beats at the template's nominal tempo (the render
re-times everything to the real beat grid):

  intro     2-3 held shots, slow push-in (breathing, ~5-6s incl. the cold open)
  build     2 shots x 2 beats
  then calm / explode cycles until the target length:
    collage   vertical-strip collage on the drop (strips swap on 1/2 beats)
    hold      a held close-up / reaction (calm)
    burst     2-4-frame micro-cuts with colour flashes + glitch (explode)
  outro     a held shot that fades out

Collage and burst items carry one source range (their base shot); the render
draws the other strips / micro-shots from `pick_sources`, deterministically.
"""

from __future__ import annotations

import hashlib

from app.services.creative.analysis import shot_score


def _h(*parts) -> int:
    return int(hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def amv_sequence(t, shots: dict[str, dict], hook: tuple[str, float, float], target: float, fps: float) -> tuple[list[dict], dict]:
    from app.services.creative.planner import _carve, _prefer_point

    hsid, hs, he = hook
    bpm = float(t.music.bpm_range[0])   # plan on the slowest tempo so re-timing can always shorten, never run out of shot
    p = 60.0 / bpm
    usable = [sh for sh in shots.values() if "black" not in sh["flags"] and sh["usable_end"] - sh["usable_start"] >= 0.5]
    if not usable:
        return [], {}
    used: dict[str, list[tuple[float, float]]] = {hsid: [(hs, he)]}
    uses: dict[str, int] = {hsid: 1}
    sc = {sh["id"]: shot_score(sh, t.selection) for sh in usable}
    calm = lambda sh: sh["quality"] * 1.2 + (sh["faces"] or 0) + 0.6 * (1 - sh["motion"]) + sc[sh["id"]] * 0.5
    loud = lambda sh: sh["motion"] * 1.4 + sc[sh["id"]] * 0.6

    def pick(length: float, key, avoid: str | None) -> dict | None:
        order = sorted(usable, key=lambda sh: -key(sh) * (0.7 ** uses.get(sh["id"], 0)))
        if avoid:
            order = [x for x in order if x["id"] != avoid] + [x for x in order if x["id"] == avoid]
        for f in (1.0, 0.75, 0.5):
            for sh in order:
                k = uses.get(sh["id"], 0)
                w = _carve(sh, used.get(sh["id"], []), length * f, _prefer_point(sh, k), pad=0.1)
                if w:
                    used.setdefault(sh["id"], []).append(w)
                    uses[sh["id"]] = k + 1
                    return {"shot": sh, "s": w[0], "e": w[1], "use": k, "speed": 1.0}
        return None

    seq: list[dict] = []
    last = hsid
    elapsed = he - hs

    def add(role: str, beats: int, key, category: str | None = None) -> None:
        nonlocal last, elapsed
        m = pick(beats * p * (1.15 if role in ("setup", "reaction", "ending") else 1.0), key, last)
        if m:
            m.update(role=role, category=category, beats=beats)
            seq.append(m)
            last = m["shot"]["id"]
            elapsed += m["e"] - m["s"]

    # breathing intro: cold open (hook) + 2 more held shots
    intro_n = 2 if elapsed < 2.5 else 1
    for _ in range(intro_n):
        add("setup", 4, calm)
    for _ in range(2):
        add("build", 2, loud)
    outro = 4 * p
    cycle = 0
    while elapsed + outro < target - 0.5 * p and cycle < 8:
        add("reveal", 4, loud, "collage")
        if elapsed + outro >= target:
            break
        add("reaction", 4 if cycle % 2 == 0 else 3, calm)
        if elapsed + outro >= target:
            break
        add("action", 2, loud, "burst")
        cycle += 1
    add("ending", 4, calm)
    summary = {
        "amv": True, "collages": sum(1 for m in seq if m.get("category") == "collage"),
        "bursts": sum(1 for m in seq if m.get("category") == "burst"),
        "holds": sum(1 for m in seq if m["role"] in ("reaction", "setup")),
        "bpm": bpm, "subshots": sum(1 for v in uses.values() if v > 1),
    }
    return seq, summary


def pick_sources(item, analysis: dict, n: int, length: float, salt: str = "") -> list[tuple[float, float]]:
    """
    n (start, duration) source windows for the strips / micro-shots of a
    collage or burst: the item's own range first, then the most dynamic other
    shots (each at a different offset), cycling when footage is short.
    """
    shots = [s for s in analysis.get("shots", []) if "black" not in s["flags"] and s["usable_end"] - s["usable_start"] > 0.2]
    out = [(item.source_start, length)]
    if not shots:
        return out * n
    ranked = sorted(shots, key=lambda s: -(s["motion"] + 0.5 * s["quality"]))
    others = [s for s in ranked if s["id"] != item.shot_id] or ranked
    seed = _h(item.id, item.source_start, salt)
    k = 0
    while len(out) < n:
        sh = others[(seed + k) % len(others)]
        lo, hi = sh["usable_start"], max(sh["usable_start"], sh["usable_end"] - length)
        frac = ((seed >> (k % 20)) & 255) / 255.0
        out.append((round(lo + (hi - lo) * frac, 3), length))
        k += 1
    return out
