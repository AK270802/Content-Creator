"""
Glue between the database (sync SQLAlchemy session, used by Celery workers)
and the creative services. Keeps the task modules thin.
"""

from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone
from typing import Callable

from loguru import logger

from app.config import settings
from app.services.creative import templates as tpl
from app.services.creative.plan_schema import CreativePlan, TimelineItem
from app.services.creative.planner import PlanContext, generate_creative_plan, plan_to_segments, revise_creative_plan
from app.services.creative.preferences import hints as style_hints_from
from app.services.creative.validator import validate_and_repair, compute_timeline_positions

DEFAULT_OPTIONS = {
    "template_id": None, "target_duration": None, "aspect_ratio": None, "platform": None,
    "music_preference": "auto", "captions": True, "intensity": None, "keep_original_audio": True,
    "thumbnail_style": None, "instructions": None, "auto_render": None, "cta_text": None,
    "project_type": None, "zoom_sfx": False, "generate_thumbnails": True, "crop_bars": True, "frame_fit": None,
}


def options_for(video) -> dict:
    o = dict(DEFAULT_OPTIONS)
    o.update({k: v for k, v in (video.edit_options or {}).items() if v is not None})
    return o


def template_for(video, analysis: dict, opts: dict) -> tuple[tpl.Template, str]:
    tid = opts.get("template_id") or video.template_id or settings.default_template_id
    if tid and tid != tpl.AUTO_TEMPLATE_ID and tid in tpl.TEMPLATES:
        return tpl.TEMPLATES[tid], "Chosen by the user."
    return tpl.choose_auto_template(analysis, video.goal, opts.get("aspect_ratio"))


def transcript_dicts(session, video_id) -> list[dict]:
    from app.models.video import Segment
    rows = session.query(Segment).filter(Segment.video_id == video_id).order_by(Segment.start_time).all()
    return [{"start": r.start_time, "end": r.end_time, "text": r.text, "words": r.words or []} for r in rows]


def scene_dicts(scene_objs) -> list[dict]:
    return [{
        "id": str(sc.id), "scene_number": sc.scene_number, "start_time": sc.start_time, "end_time": sc.end_time,
        "description": sc.description or "", "visual_tags": sc.visual_tags or [],
    } for sc in scene_objs]


def style_hints(session, user_id: str) -> list[str]:
    from app.models.collab import UserPreference
    pref = session.get(UserPreference, user_id)
    return style_hints_from(pref.style_memory or {}) if pref else []


def brand_for(session, user_id: str) -> dict | None:
    from app.models.brand_kit import BrandKit
    kit = (session.query(BrandKit).filter(BrandKit.user_id == user_id)
           .order_by(BrandKit.is_default.desc(), BrandKit.created_at.desc()).first())
    if not kit:
        return None
    return {"id": str(kit.id), "accent_color": kit.accent_color or kit.primary_color,
            "primary_color": kit.primary_color, "font_family": kit.font_family, "logo_key": kit.logo_key}


def make_context(session, video, analysis: dict, transcript: list[dict], opts: dict | None = None) -> PlanContext:
    opts = opts or options_for(video)
    t, reason = template_for(video, analysis, opts)
    return PlanContext(
        video_id=str(video.id), title=video.title or os.path.splitext(video.original_filename or "")[0],
        analysis=analysis, transcript=transcript, template=t, template_reason=reason, options=opts,
        goal=video.goal, style_hints=style_hints(session, video.user_id), brand=brand_for(session, video.user_id),
    )


# ── plan persistence ────────────────────────────────────────────────────────

def save_plan(session, video, plan: CreativePlan, *, parent=None, instruction: str | None = None):
    from app.models.edit_plan import EditPlan, EditPlanSegment, EditPlanStatus, EditSegmentAction

    max_ver = session.query(EditPlan.version).filter(EditPlan.video_id == video.id).order_by(EditPlan.version.desc()).first()
    row = EditPlan(
        video_id=video.id, status=EditPlanStatus.DRAFT, llm_generated=plan.llm_generated,
        version=(max_ver[0] if max_ver else 0) + 1, parent_version_id=parent.id if parent else None,
        revision_instruction=instruction, template_id=plan.template_id,
    )
    session.add(row)
    session.flush()
    by_item: dict[str, str] = {}
    for r in plan_to_segments(plan, video.analysis or {}, transcript_dicts(session, video.id)):
        seg = EditPlanSegment(
            edit_plan_id=row.id, scene_id=uuid.UUID(r["scene_id"]),
            action=EditSegmentAction.KEEP if r["action"] == "keep" else EditSegmentAction.CUT,
            reason=r["reason"][:4000] if r["reason"] else None, caption=(r["caption"] or "")[:1024],
            text_overlay=r["text_overlay"], start_ts=r["start_ts"], end_ts=r["end_ts"], order=r["order"],
            effect=r["effect"], fade_in=r["fade_in"], confidence=r["confidence"], category=r["category"],
        )
        session.add(seg)
        session.flush()
        if r["item_id"]:
            by_item[r["item_id"]] = str(seg.id)
    for it in plan.timeline:
        it.segment_id = by_item.get(it.id)
    row.creative = plan.model_dump(mode="json")
    session.commit()
    return row


def load_plan(row) -> CreativePlan | None:
    if not row.creative:
        return None
    return CreativePlan.model_validate(row.creative)


def sync_with_segments(plan: CreativePlan, segs, scenes: dict) -> CreativePlan:
    """
    The edit_plan_segments rows are the source of truth for selection, order
    and trims (the editor patches them). Creative attributes come from the
    matching timeline item; segments added in the editor get defaults.
    """
    from app.models.edit_plan import EditSegmentAction

    by_seg = {it.segment_id: it for it in plan.timeline if it.segment_id}
    items: list[TimelineItem] = []
    for k, seg in enumerate(sorted([s for s in segs if s.action == EditSegmentAction.KEEP], key=lambda s: s.order)):
        sc = scenes.get(seg.scene_id)
        start = seg.start_ts if seg.start_ts is not None else (sc.start_time if sc else 0.0)
        end = seg.end_ts if seg.end_ts is not None else (sc.end_time if sc else start + 1)
        base = by_seg.get(str(seg.id))
        if base:
            it = base.model_copy()
        else:
            it = TimelineItem(id=f"m{k + 1}", shot_id=str(seg.scene_id), source_start=start, source_end=end,
                              role="support", category="manual", reason="Added in the editor", confidence=1.0)
            if seg.effect in ("zoom_in",):
                it.motion, it.motion_scale = "punch_in", 1.1
            if seg.effect in ("fade", "dissolve") and k > 0:
                it.transition_in, it.transition_duration = ("fade" if seg.effect == "fade" else "dissolve"), max(0.3, seg.fade_in or 0.4)
        it.source_start, it.source_end = float(start), float(end)
        it.text_overlay = seg.text_overlay or (seg.caption or None)
        it.brightness, it.contrast, it.saturation = seg.brightness, seg.contrast, seg.saturation
        if getattr(seg, "muted", None) is not None:
            it.keep_original_audio = not seg.muted
        if getattr(seg, "volume", None) is not None:
            it.audio_gain = float(seg.volume)
        it.segment_id = str(seg.id)
        items.append(it)
    out = plan.model_copy(deep=True)
    out.timeline = items
    return out


def build_initial_plan(session, video, analysis: dict, transcript: list[dict]):
    ctx = make_context(session, video, analysis, transcript)
    plan, report = generate_creative_plan(ctx)
    plan.validation = report
    choose_music(session, plan, video.user_id, analysis)
    return save_plan(session, video, plan), plan


def revise_plan(session, video, parent_row, instruction: str):
    plan = load_plan(parent_row)
    if plan is None:
        raise ValueError("Plan has no creative data")
    from app.models.edit_plan import EditPlanSegment
    from app.models.video import Scene
    segs = session.query(EditPlanSegment).filter(EditPlanSegment.edit_plan_id == parent_row.id).all()
    scenes = {s.id: s for s in session.query(Scene).filter(Scene.video_id == video.id).all()}
    plan = sync_with_segments(plan, segs, scenes)
    transcript = transcript_dicts(session, video.id)
    ctx = make_context(session, video, video.analysis or {}, transcript)
    new_plan, report = revise_creative_plan(plan, instruction, ctx)
    new_plan.validation = report
    if new_plan.music.choice.status == "pending":
        choose_music(session, new_plan, video.user_id, video.analysis or {})
    row = save_plan(session, video, new_plan, parent=parent_row, instruction=instruction)
    return row, new_plan, report


# ── music ───────────────────────────────────────────────────────────────────

def choose_music(session, plan: CreativePlan, user_id: str | None, analysis: dict) -> None:
    """Rank licensed tracks for the brief; record the choice (no download yet)."""
    from app.services.creative import music as mus

    ch = plan.music.choice
    if ch.status == "disabled":
        ch.reason = ch.reason or "Music turned off for this edit."
        return
    brief = plan.music.model_dump()
    ctx = {"duration": plan.total_duration(), "speech_ratio": analysis.get("speech_ratio", 0.0),
           "preference": (plan.music.genres or [None])[0]}
    try:
        cands = mus.gather_candidates(session, brief, user_id)
    except Exception as exc:
        logger.warning(f"Music candidate search failed: {exc}")
        cands = []
    ranked = mus.rank_tracks(cands, brief, ctx)
    ch.ranking = [{
        "track_id": r["track"].db_id, "provider": r["track"].provider, "title": r["track"].title,
        "artist": r["track"].artist, "score": r["score"], "factors": r["factors"], "reasons": r["reasons"],
        "eligible": r["eligible"], "ineligible_reason": r["ineligible_reason"], "license_name": r["track"].license_name,
    } for r in ranked[:5]]
    best = next((r for r in ranked if r["eligible"] and r["score"] >= 0.35), None)
    if best:
        t = best["track"]
        ch.status, ch.track_id, ch.provider = "selected", t.db_id, t.provider
        ch.title, ch.artist, ch.license_name, ch.license_url = t.title, t.artist, t.license_name, t.license_url
        ch.attribution, ch.commercial_use, ch.bpm = t.attribution, t.commercial_use, t.bpm
        ch.reason = f"Best match (score {best['score']:.2f}): " + ", ".join(best["reasons"][:4])
        return
    configured = bool(settings.jamendo_client_id) or os.path.exists(os.path.join(settings.music_library_dir, "library.json"))
    if cands:
        why = f"None of the {len(cands)} tracks found matched well enough with a commercial-use licence"
    elif configured:
        why = "The music providers returned no tracks for this brief"
    else:
        why = "No music library or provider is configured (set MUSIC_LIBRARY_DIR or JAMENDO_CLIENT_ID)"
    gen = mus.generated_choice(brief, f"{why}; using an original generated rhythm bed instead.")
    for k, v in gen.items():
        setattr(ch, k, v)


def materialise_music(session, plan: CreativePlan, tmpdir: str):
    """Download (or synthesise) the chosen music and analyse its beats. Returns (path, grid, credit)."""
    from app.models.collab import MusicTrack
    from app.services.creative import audio_synth, beats, music as mus

    ch = plan.music.choice
    if ch.status in ("disabled", "unavailable"):
        return None, None, None
    path, grid, credit, row = None, None, None, None
    if ch.status == "selected" and ch.track_id:
        row = session.get(MusicTrack, uuid.UUID(ch.track_id))
        if row:
            try:
                cand = mus.candidate_from_row(row)
                if row.provider == "local":
                    local = {c.provider_track_id: c for c in mus.load_local_library("music")}
                    cand.local_path = (local.get(row.provider_track_id) or cand).local_path
                ext = os.path.splitext((cand.local_path or cand.audio_url or ".mp3").split("?")[0])[1] or ".mp3"
                path = mus.fetch_audio(cand, os.path.join(tmpdir, f"music{ext}"))
                credit = ch.attribution
                if row.beat_analysis:
                    grid = beats.BeatGrid.from_dict(row.beat_analysis)
            except Exception as exc:
                logger.warning(f"Selected track unavailable ({exc}); falling back to generated bed")
                path = None
        if not path:
            gen = mus.generated_choice(plan.music.model_dump(), "The selected track could not be downloaded; using an original generated rhythm bed.")
            for k, v in gen.items():
                setattr(ch, k, v)
    if not path:  # generated
        moods = {m.lower() for m in plan.music.moods}
        mood = "dark" if moods & {"dark", "tense", "aggressive", "mysterious"} else ("calm" if moods & {"calm", "reflective", "dreamy", "elegant", "romantic"} else "bright")
        path = audio_synth.write_bed(os.path.join(tmpdir, "music_bed.wav"), plan.total_duration() + 4.0,
                                     ch.bpm or 110.0, plan.music.energy, mood)
    if grid is None:
        grid = beats.detect_beats(path)
        if row is not None:
            row.beat_analysis = grid.to_dict()
            row.bpm = row.bpm or grid.bpm
            row.play_count = (row.play_count or 0) + 1
            session.commit()
    ch.bpm = ch.bpm or grid.bpm
    return path, grid, credit


# ── thumbnails ──────────────────────────────────────────────────────────────

def design_thumbnails(session, video, plan: CreativePlan, video_path: str, tmpdir: str,
                      concepts: list[dict] | None = None, fmt: str = "youtube", label_prefix: str = "") -> list:
    from app.models.brand_kit import GeneratedThumbnail
    from app.services.creative.thumbnail_designer import design_concepts
    from app.services.storage import storage_service

    t = tpl.resolve(plan.template_id)
    concepts = concepts or [c.model_dump() for c in plan.thumbnail_concepts]
    duration = float((video.analysis or {}).get("media", {}).get("duration") or video.duration_seconds or 0)
    brand = brand_for(session, video.user_id) or {}
    results = design_concepts(
        video_path, duration, concepts, tmpdir,
        accent=brand.get("accent_color") or (t.thumbnail.accent if t else "#FFD400"),
        panel=brand.get("primary_color") or "#111111", fmt=fmt,
        uppercase=(t.thumbnail.headline_case == "upper") if t else True,
    )
    rows = []
    for path, meta in results:
        key = f"thumbnails/{video.id}/designed/{uuid.uuid4().hex[:10]}_{meta['style']}_{fmt}.jpg"
        storage_service.upload_file(key, path, content_type="image/jpeg")
        concept = next((c for c in concepts if c.get("id") == meta.get("concept_id")), {})
        meta.update({"concept": concept, "template_id": plan.template_id})
        row = GeneratedThumbnail(
            video_id=video.id, storage_key=key, variant="designed", timestamp=meta["frame_time"],
            label=f"{label_prefix}{meta['style'].replace('_', ' ').title()} · {meta['headline']}"[:255], meta=meta,
        )
        session.add(row)
        rows.append(row)
    session.commit()
    return rows


# ── render ──────────────────────────────────────────────────────────────────

def apply_beat_sync(plan: CreativePlan, grid, analysis: dict, transcript: list[dict], t: tpl.Template) -> tuple[float, str, dict]:
    """
    Lock the edit to the music. Templates with beat_sync >= 0.6 re-time every
    shot to 1/2/4 beats (dialogue shots untouched for speech templates); the
    rest only nudge cuts that are already close to a beat. Sound cues and text
    events follow their shots, and the track's drop is lined up with the
    edit's drop cut.
    """
    from app.services.creative import beats

    compute_timeline_positions(plan.timeline)
    drop_it = next((it for it in plan.timeline if it.role == "reveal"), None)
    accent = drop_it.timeline_start if drop_it else plan.timeline[0].timeline_end
    offset, why = beats.choose_music_offset(grid, plan.total_duration(), accent)
    shot_bounds = {s["id"]: (s["usable_start"] if "usable_start" in s else s["start"],
                             s["usable_end"] if "usable_end" in s else s["end"]) for s in analysis.get("shots", [])}
    if plan.beat_sync.strength >= 0.6:
        before = [(it.timeline_start, it.timeline_end) for it in plan.timeline]
        old_total = plan.total_duration()
        stats = beats.retime_to_beats(plan.timeline, grid, offset, plan.beat_sync.strength, transcript, shot_bounds,
                                      speech_safe=t.dialogue_policy != "music_first" or float(analysis.get("speech_ratio") or 0) > 0.15,
                                      shot_min=max(0.35, t.pacing.shot_min * 0.75), bpm_range=tuple(t.music.bpm_range))
        beats.remap_plan_times(plan, before, old_total)
        if drop_it:
            new_off, why2 = beats.lock_drop(grid, offset, drop_it.timeline_start, plan.total_duration())
            if why2:
                offset, why = new_off, why2
    else:
        stats = beats.align_cuts_to_beats(plan.timeline, grid, offset, plan.beat_sync.strength, transcript,
                                          {s["id"]: (s["start"], s["end"]) for s in analysis.get("shots", [])})
    plan.music.choice.start_offset = offset
    plan.beat_sync.aligned_cuts, plan.beat_sync.total_cuts = stats["aligned"], stats["total"]
    plan.beat_sync.skipped_for_speech = stats["skipped_speech"]
    return offset, why, stats


def _shape(aspect: str | None) -> float | None:
    from app.services.creative.framing import parse_aspect
    p = parse_aspect(aspect)
    return round(p[0] / p[1], 3) if p else None


def render_creative_job(session, job, plan_row, video, tmpdir: str,
                        progress: Callable[[str, int], None], cancelled: Callable[[], bool]) -> tuple[str, dict]:
    from app.models.edit_plan import EditPlanSegment
    from app.models.video import Scene
    from app.services.creative import beats, sfx as sfx_mod
    from app.services.creative.engine import RenderInputs, render_plan
    from app.services.creative.media_probe import probe
    from app.services.creative.planner import ASPECT_SIZES
    from app.services.storage import storage_service

    plan = load_plan(plan_row)
    segs = session.query(EditPlanSegment).filter(EditPlanSegment.edit_plan_id == plan_row.id).all()
    scenes = {s.id: s for s in session.query(Scene).filter(Scene.video_id == video.id).all()}
    plan = sync_with_segments(plan, segs, scenes)
    transcript = transcript_dicts(session, video.id)
    analysis = video.analysis or {}
    t = tpl.resolve(plan.template_id) or tpl.choose_auto_template(analysis)[0]

    # export options (job) override the plan's output where given
    opts = job.options or {}
    project_aspect = plan.output.aspect
    from app.services.creative.framing import aspect_size
    if job.aspect_ratio and (ASPECT_SIZES.get(job.aspect_ratio) or aspect_size(job.aspect_ratio)):
        plan.output.aspect = job.aspect_ratio
        plan.output.width, plan.output.height = ASPECT_SIZES.get(job.aspect_ratio) or aspect_size(job.aspect_ratio)
    if job.preset_id and job.preset_id != "source":
        from app.services.export_presets import get_preset
        try:
            pr = get_preset(job.preset_id)
            plan.output.width, plan.output.height = pr.width, pr.height
            plan.output.aspect = pr.aspect_ratio
            if pr.max_duration_s:
                plan.output.max_duration = min(plan.output.max_duration, pr.max_duration_s)
        except KeyError:
            pass
    # Preset shape ≠ project shape (e.g. 9:16 project → YouTube 16:9): keep the whole picture,
    # centred with black bars — never crop it. Same shape: fill the frame as usual.
    plan.output.fit = "fit" if _shape(plan.output.aspect) != _shape(project_aspect) else None
    if job.burn_captions is False:
        plan.typography.burn_captions = False
    plan, report = validate_and_repair(plan, analysis, t, transcript)
    progress("preparing", 4)

    src = os.path.join(tmpdir, "source" + os.path.splitext(video.filename or ".mp4")[1])
    storage_service.download_to_file(video.s3_key, src)
    media = probe(src)

    # Baked-in black bars: render from a cropped copy so the picture fills the frame.
    if options_for(video).get("crop_bars", True) is not False and media.has_video:
        from app.services.creative.letterbox import crop_source, detect_letterbox
        rect = detect_letterbox(src, media.display_width, media.display_height, media.duration)
        if rect:
            progress("preparing", 5)
            try:
                src = crop_source(src, os.path.join(tmpdir, "source_cropped.mp4"), rect)
                media = probe(src)
                report["letterbox"] = {"crop": list(rect), "note": "Black bars in the upload were cropped"}
            except Exception as exc:
                logger.warning(f"Letterbox crop failed ({exc}); rendering the original frame")

    music_path, offset, credits, beat_times = None, 0.0, [], []
    if plan.music.choice.status not in ("disabled", "unavailable"):
        progress("music", 7)
        music_path, grid, credit = materialise_music(session, plan, tmpdir)
        if credit:
            credits.append({"kind": "music", "text": credit})
        if grid:
            offset, why, stats = apply_beat_sync(plan, grid, analysis, transcript, t)
            beat_times = [round(b - offset, 3) for b in grid.beats]
            report["beat_sync"] = {**stats, "offset_reason": why, "bpm": grid.bpm, "method": grid.method}

    cues = [c.model_dump() for c in plan.sound_design]
    resolved, sfx_credits = sfx_mod.resolve_cues(cues, tmpdir) if cues else ([], [])
    credits += sfx_credits

    logo_path = None
    if job.brand_kit_id:
        from app.models.brand_kit import BrandKit
        kit = session.query(BrandKit).filter(BrandKit.id == job.brand_kit_id, BrandKit.user_id == video.user_id).first()
        if kit and kit.logo_key:
            logo_path = os.path.join(tmpdir, "logo.png")
            try:
                storage_service.download_to_file(kit.logo_key, logo_path)
            except Exception as exc:
                logger.warning(f"Brand logo download failed: {exc}")
                logo_path = None
            if kit.accent_color or kit.primary_color:
                plan.typography.accent_color = kit.accent_color or kit.primary_color

    bitrate = None
    if job.preset_id and job.preset_id != "source":
        from app.services.export_presets import get_preset
        try:
            bitrate = get_preset(job.preset_id).video_bitrate
        except KeyError:
            bitrate = None

    out_path = os.path.join(tmpdir, f"rendered_{job.id}.mp4")
    render_report = render_plan(RenderInputs(
        source_path=src, plan=plan, media=media, analysis=analysis, transcript=transcript, tmpdir=tmpdir,
        out_path=out_path, music_path=music_path, music_offset=offset, sfx=resolved, logo_path=logo_path,
        video_bitrate=bitrate, progress=progress, cancelled=cancelled, beat_times=beat_times,
    ))
    # The thumbnail the user selected: intro frame + MP4 cover art.
    from app.models.brand_kit import GeneratedThumbnail
    picked = next((r for r in session.query(GeneratedThumbnail).filter(GeneratedThumbnail.video_id == video.id).all()
                   if (r.meta or {}).get("selected")), None)
    from app.services.creative import thumbnail_intro as ti
    from app.services.creative.watermark import add_watermark, needs_watermark
    thumb_path = None
    if picked is not None:
        progress("finishing", 95)
        thumb_path = os.path.join(tmpdir, "selected_thumb" + (os.path.splitext(picked.storage_key)[1] or ".jpg"))
        storage_service.download_to_file(picked.storage_key, thumb_path)
        report["thumbnail"] = {"id": str(picked.id)}
        if opts.get("thumbnail_intro", True) is not False:
            try:
                os.replace(ti.add_thumbnail_intro(out_path, thumb_path, os.path.join(tmpdir, "with_intro.mp4"),
                                                  fit_whole=plan.output.fit == "fit"), out_path)
                report["thumbnail"]["intro_seconds"] = 0.7
            except Exception as exc:
                logger.warning(f"Thumbnail intro skipped: {exc}")

    # Free plan: REELZOY watermark, bottom-right, on the whole video
    from app.models.user import User
    try:
        owner = session.get(User, uuid.UUID(str(video.user_id)))
    except (ValueError, TypeError):
        owner = None
    plan_name = getattr(owner, "plan", None) or "free"
    if needs_watermark(plan_name):
        progress("finishing", 97)
        try:
            os.replace(add_watermark(out_path, os.path.join(tmpdir, "watermarked.mp4")), out_path)
            report["watermark"] = {"plan": plan_name}
        except Exception as exc:
            logger.error(f"Watermark failed for free-plan render: {exc}")
            raise

    if thumb_path:
        try:
            os.replace(ti.embed_cover(out_path, thumb_path, os.path.join(tmpdir, "with_cover.mp4")), out_path)
            report["thumbnail"]["cover_art"] = True
        except Exception as exc:
            logger.warning(f"Cover art skipped: {exc}")

    report.update({
        "render": render_report, "credits": credits,
        "music": plan.music.choice.model_dump(include={"status", "title", "artist", "license_name", "license_url",
                                                       "attribution", "provider", "bpm", "start_offset", "reason"}),
        "rendered_at": datetime.now(timezone.utc).isoformat(), "template_id": plan.template_id,
    })
    return out_path, report
