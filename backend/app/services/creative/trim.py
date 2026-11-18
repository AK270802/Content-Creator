"""Manual trims (Trimmer page) → a creative plan rendered with clean cuts."""

from __future__ import annotations

from app.services.creative.plan_schema import (
    CreativePlan, TimelineItem, HookPlan, EndingPlan, TypographyPlan, VisualPlan, MusicBrief, OutputSpec,
)
from app.services.creative.templates import MANUAL_TEMPLATE
from app.services.creative.planner import ASPECT_SIZES


def plan_from_ranges(video, ranges: list[dict], burn_captions: bool) -> CreativePlan:
    analysis = video.analysis or {}
    shots = analysis.get("shots", [])
    media = analysis.get("media") or {}
    items = []
    for k, r in enumerate(ranges):
        mid = (r["start"] + r["end"]) / 2
        shot = next((s for s in shots if s["start"] <= mid < s["end"]), shots[-1] if shots else None)
        if shot is None:
            raise ValueError("Video has no analysed shots")
        items.append(TimelineItem(
            id=f"c{k + 1}", shot_id=shot["id"], source_start=r["start"], source_end=r["end"], role="support",
            category="manual", reason=r.get("label") or "Kept in the Trimmer", confidence=1.0,
        ))
    portrait = bool(media.get("portrait"))
    aspect = "9:16" if portrait else "16:9"
    from app.services.creative.framing import aspect_size
    w, h = ASPECT_SIZES.get(aspect) or aspect_size(aspect) or ASPECT_SIZES["16:9"]
    total = sum(i.source_duration for i in items)
    music = MusicBrief()
    music.choice.status = "disabled"
    music.choice.reason = "Trimmer exports keep the original audio only."
    return CreativePlan(
        template_id=MANUAL_TEMPLATE.id, template_name=MANUAL_TEMPLATE.name, creative_direction="Manual trim from the Trimmer.",
        hook=HookPlan(strategy="manual", description="First kept range", source_start=items[0].source_start, source_end=items[0].source_end),
        timeline=items, music=music,
        typography=TypographyPlan(caption_style="clean_minimal" if burn_captions else "none", burn_captions=burn_captions),
        visual=VisualPlan(grade="natural", grade_strength=0.0),
        ending=EndingPlan(strategy="manual", description="Last kept range", item_id=items[-1].id),
        output=OutputSpec(aspect=aspect, width=w, height=h, target_duration=total, min_duration=0.5, max_duration=max(total * 1.05, 1.0)),
    )
