"""
Template typography → Advanced SubStation Alpha (ASS) subtitles.

Captions are built from word timings mapped from source time to timeline
time (respecting speed changes and transition overlaps). Emphasis words are
coloured with the accent; `karaoke_highlight` lights each word as it is
spoken. Title cards, section labels, lower thirds and CTAs get their own
styles with fades. Rendered by ffmpeg's libass `ass` filter, so the text is
burnt into the frames — not just metadata.
"""

from __future__ import annotations

import re

from app.services.creative.plan_schema import CreativePlan

# name: (font, size as fraction of height, bold, outline, shadow, alignment, margin_v fraction, box)
_STYLES = {
    "clean_minimal": ("DejaVu Sans", 0.040, 1, 2.0, 0.8, 2, 0.07, False),
    "bold_pop": ("DejaVu Sans", 0.058, 1, 4.0, 1.5, 2, 0.12, False),
    "karaoke_highlight": ("DejaVu Sans", 0.052, 1, 3.5, 1.0, 2, 0.14, False),
    "meme_impact": ("DejaVu Sans Condensed", 0.066, 1, 5.0, 0.0, 5, 0.0, False),
    "documentary_lower": ("Liberation Serif", 0.042, 0, 0.0, 0.0, 1, 0.08, True),
    "cinematic_title": ("Liberation Sans Narrow", 0.044, 1, 1.5, 0.0, 2, 0.10, False),
    "elegant_serif": ("Liberation Serif", 0.042, 0, 1.2, 0.6, 2, 0.09, False),
}
_POSITION_ALIGN = {"bottom": 2, "center": 5, "lower_third": 2}


def _hex_to_ass(color: str, alpha: int = 0) -> str:
    c = (color or "#FFFFFF").lstrip("#")
    if len(c) == 3:
        c = "".join(ch * 2 for ch in c)
    try:
        r, g, b = c[0:2], c[2:4], c[4:6]
        int(r + g + b, 16)
    except (ValueError, IndexError):
        r, g, b = "FF", "FF", "FF"
    return f"&H{alpha:02X}{b}{g}{r}".upper()


def _ts(t: float) -> str:
    t = max(0.0, t)
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = t % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def _esc(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "(").replace("}", ")").replace("\n", " ")


def map_words_to_timeline(plan: CreativePlan, transcript: list[dict]) -> list[dict]:
    """Every spoken word that survives the edit, with timeline start/end."""
    words_out: list[dict] = []
    items = plan.timeline
    for idx, it in enumerate(items):
        next_start = items[idx + 1].timeline_start if idx + 1 < len(items) else it.timeline_end
        for seg in transcript:
            if seg["end"] <= it.source_start or seg["start"] >= it.source_end:
                continue
            words = seg.get("words") or []
            if not words:
                toks = seg["text"].split()
                if not toks:
                    continue
                step = (seg["end"] - seg["start"]) / len(toks)
                words = [{"start": seg["start"] + k * step, "end": seg["start"] + (k + 1) * step, "text": w} for k, w in enumerate(toks)]
            for w in words:
                ws, we = float(w["start"]), float(w["end"])
                if we <= it.source_start or ws >= it.source_end:
                    continue
                ts = it.timeline_start + (max(ws, it.source_start) - it.source_start) / it.speed
                te = it.timeline_start + (min(we, it.source_end) - it.source_start) / it.speed
                te = min(te, max(next_start, ts + 0.05) if idx + 1 < len(items) else te)
                if te - ts < 0.04:
                    continue
                words_out.append({"start": round(ts, 3), "end": round(te, 3), "text": str(w["text"]).strip(),
                                  "item": it.id, "emph": {e.lower() for e in it.emphasis_words}})
    return [w for w in words_out if w["text"]]


def chunk_words(words: list[dict], max_words: int, max_gap: float = 0.45) -> list[list[dict]]:
    chunks: list[list[dict]] = []
    cur: list[dict] = []
    for w in words:
        brk = bool(cur) and (
            len(cur) >= max_words or w["start"] - cur[-1]["end"] > max_gap
            or re.search(r"[.!?,;:]$", cur[-1]["text"]) is not None or w["item"] != cur[-1]["item"]
        )
        if brk:
            chunks.append(cur)
            cur = []
        cur.append(w)
    if cur:
        chunks.append(cur)
    return chunks


def _is_emph(word: str, emph: set[str]) -> bool:
    core = re.sub(r"[^\w$%'-]", "", word).lower()
    return bool(core) and (core in emph or bool(re.search(r"\d", core)))


def build_ass(plan: CreativePlan, transcript: list[dict], width: int, height: int) -> str:
    ty = plan.typography
    accent = _hex_to_ass(ty.accent_color)
    white = _hex_to_ass("#FFFFFF")
    black = _hex_to_ass("#000000")
    style_key = ty.caption_style if ty.caption_style in _STYLES else "clean_minimal"
    font, size_f, bold, outline, shadow, align, mv_f, box = _STYLES[style_key]
    if ty.font_family:
        font = ty.font_family
    align = _POSITION_ALIGN.get(ty.caption_position, align) if style_key != "meme_impact" else 5
    size = int(height * size_f * (0.85 if width > height else 1.0))
    mv = int(height * (0.22 if ty.caption_position == "lower_third" else mv_f))
    border_style = 3 if box else 1
    back = _hex_to_ass("#000000", 0x60) if box else black

    lines = [
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {width}", f"PlayResY: {height}",
        "WrapStyle: 0", "ScaledBorderAndShadow: yes", "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
        "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Caption,{font},{size},{white},{accent},{black},{back},{-1 if bold else 0},0,0,0,100,100,0,0,{border_style},{outline},{shadow},{align},{int(width * 0.08)},{int(width * 0.08)},{mv},1",
        f"Style: Title,{font},{int(min(width, height) * 0.12)},{white},{accent},{black},{_hex_to_ass('#000000', 0x80)},-1,0,0,0,100,100,{int(min(width, height) * 0.012)},0,1,1.5,2.0,2,{int(width * 0.06)},{int(width * 0.06)},{int(height * 0.16)},1",
        f"Style: Label,{font},{int(height * 0.036)},{black},{accent},{accent},{accent},-1,0,0,0,100,100,1,0,3,10,0,8,{int(width * 0.06)},{int(width * 0.06)},{int(height * 0.07)},1",
        f"Style: Lower,{font},{int(height * 0.034)},{white},{accent},{black},{_hex_to_ass('#000000', 0x50)},-1,0,0,0,100,100,0,0,3,8,0,1,{int(width * 0.06)},{int(width * 0.06)},{int(height * 0.12)},1",
        f"Style: CTA,{font},{int(height * 0.05)},{black},{accent},{accent},{accent},-1,0,0,0,100,100,1,0,3,14,0,2,{int(width * 0.1)},{int(width * 0.1)},{int(height * 0.16)},1",
        "", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    if ty.caption_style != "none" and ty.burn_captions:
        words = map_words_to_timeline(plan, transcript)
        for chunk in chunk_words(words, max(1, ty.max_words_per_caption)):
            start, end = chunk[0]["start"], max(chunk[-1]["end"], chunk[0]["start"] + 0.45)
            texts = [(w["text"].upper() if ty.uppercase else w["text"]) for w in chunk]
            if style_key == "karaoke_highlight":
                for k, w in enumerate(chunk):
                    ws = w["start"]
                    we = chunk[k + 1]["start"] if k + 1 < len(chunk) else end
                    parts = []
                    for j, tx in enumerate(texts):
                        if j == k:
                            parts.append("{\\c" + accent + "\\fscx108\\fscy108}" + _esc(tx) + "{\\r}")
                        else:
                            parts.append(_esc(tx))
                    lines.append(f"Dialogue: 0,{_ts(ws)},{_ts(we)},Caption,,0,0,0,,{' '.join(parts)}")
            else:
                parts = []
                for w, tx in zip(chunk, texts):
                    if ty.emphasis and _is_emph(w["text"], w["emph"]):
                        parts.append("{\\c" + accent + "\\fscx112\\fscy112}" + _esc(tx) + "{\\r}")
                    else:
                        parts.append(_esc(tx))
                pop = "{\\fad(60,40)}" if style_key in ("bold_pop", "meme_impact") else "{\\fad(90,90)}"
                if style_key in ("bold_pop", "meme_impact"):
                    pop = "{\\fad(40,40)\\t(0,90,\\fscx104\\fscy104)\\t(90,160,\\fscx100\\fscy100)}"
                lines.append(f"Dialogue: 0,{_ts(start)},{_ts(end)},Caption,,0,0,0,,{pop}{' '.join(parts)}")

    for ev in ty.events:
        text = _esc(ev.text.upper() if ev.kind in ("section_label", "cta") or ty.uppercase else ev.text)
        style = {"title_card": "Title", "section_label": "Label", "lower_third": "Lower", "cta": "CTA", "callout": "Label"}[ev.kind]
        fade = "{\\fad(250,250)}" if ev.kind == "title_card" else "{\\fad(120,160)}"
        if ev.subtext:
            text += "\\N{\\fs" + str(int(height * 0.026)) + "}" + _esc(ev.subtext)
        lines.append(f"Dialogue: 1,{_ts(ev.start)},{_ts(ev.start + ev.duration)},{style},,0,0,0,,{fade}{text}")
    return "\n".join(lines) + "\n"
