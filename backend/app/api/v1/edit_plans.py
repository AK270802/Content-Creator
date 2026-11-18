import uuid
from datetime import date
from fastapi import APIRouter, Depends, HTTPException, Request, status, Body
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from loguru import logger
from slowapi import Limiter
from slowapi.util import get_remote_address

from app.config import settings
from app.db.session import get_db
from app.dependencies import get_current_user_id
from app.models.video import Video, Scene, Segment
from app.models.edit_plan import EditPlan, EditPlanSegment, EditPlanStatus
from app.models.render_job import RenderJob, RenderStatus
from app.schemas.edit_plan import EditPlanSchema, EditPlanSegmentSchema, EditPlanPatchRequest, EditPlanSegmentCreate, ReviseRequest, DecisionsRequest
from app.schemas.render_job import RenderJobResponse, ExportOptions
from app.services.storage import storage_service
from app.services import analytics

limiter = Limiter(key_func=get_remote_address)
router = APIRouter(tags=["edit-plans"])


# ── revision daily cap ─────────────────────────────────────────────────────────

async def _check_revision_cap(user_id: str, video_id: str) -> None:
    try:
        import redis.asyncio as aioredis
        cap_key = f"revise_cap:{user_id}:{date.today().isoformat()}"
        client = aioredis.from_url(settings.redis_url, decode_responses=True)
        try:
            daily_count = await client.incr(cap_key)
            if daily_count == 1:
                await client.expire(cap_key, 86400)
            if daily_count > settings.revision_daily_cap:
                analytics.capture(user_id, "revision_cap_hit", {
                    "video_id": video_id,
                    "daily_cap": settings.revision_daily_cap,
                    "daily_count": daily_count,
                })
                raise HTTPException(
                    status_code=429,
                    detail=f"Daily revision limit of {settings.revision_daily_cap} reached. Try again tomorrow.",
                )
        finally:
            await client.aclose()
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning(f"Revision cap check failed (failing open): {exc}")


# ── helpers ────────────────────────────────────────────────────────────────────

async def _get_video_for_user(video_id: uuid.UUID, user_id: str, db: AsyncSession) -> Video:
    result = await db.execute(select(Video).where(Video.id == video_id, Video.user_id == user_id))
    video = result.scalar_one_or_none()
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")
    return video


async def _get_plan_for_user(plan_id: uuid.UUID, user_id: str, db: AsyncSession) -> EditPlan:
    result = await db.execute(
        select(EditPlan)
        .join(Video, EditPlan.video_id == Video.id)
        .where(EditPlan.id == plan_id, Video.user_id == user_id)
    )
    plan = result.scalar_one_or_none()
    if not plan:
        raise HTTPException(status_code=404, detail="Edit plan not found")
    return plan


async def _load_segments(plan_id: uuid.UUID, db: AsyncSession) -> list[EditPlanSegment]:
    result = await db.execute(
        select(EditPlanSegment)
        .where(EditPlanSegment.edit_plan_id == plan_id)
        .order_by(EditPlanSegment.order)
    )
    return list(result.scalars().all())


async def _load_scene_map(video_id: uuid.UUID, db: AsyncSession) -> dict[uuid.UUID, Scene]:
    result = await db.execute(select(Scene).where(Scene.video_id == video_id))
    return {s.id: s for s in result.scalars().all()}


def _plan_to_schema(
    plan: EditPlan,
    segments: list[EditPlanSegment],
    scene_map: dict[uuid.UUID, Scene] | None = None,
) -> EditPlanSchema:
    seg_schemas: list[EditPlanSegmentSchema] = []
    for seg in segments:
        scene = scene_map.get(seg.scene_id) if scene_map else None
        start = seg.start_ts if seg.start_ts is not None else (scene.start_time if scene else 0.0)
        end = seg.end_ts if seg.end_ts is not None else (scene.end_time if scene else 0.0)
        thumbnail_url = None
        if scene and scene.thumbnail_key:
            try:
                thumbnail_url = storage_service.presign_url(scene.thumbnail_key)
            except Exception:
                pass
        seg_schemas.append(EditPlanSegmentSchema(
            id=seg.id,
            scene_id=seg.scene_id,
            action=seg.action,
            reason=seg.reason,
            caption=seg.caption,
            text_overlay=seg.text_overlay,
            start_ts=seg.start_ts,
            end_ts=seg.end_ts,
            order=seg.order,
            brightness=seg.brightness,
            contrast=seg.contrast,
            saturation=seg.saturation,
            fade_in=seg.fade_in,
            fade_out=seg.fade_out,
            effect=seg.effect,
            muted=seg.muted,
            volume=seg.volume,
            confidence=seg.confidence,
            category=seg.category,
            start=start,
            end=end,
            thumbnail_url=thumbnail_url,
        ))
    return EditPlanSchema(
        id=plan.id,
        video_id=plan.video_id,
        status=plan.status,
        llm_generated=plan.llm_generated,
        version=plan.version,
        parent_version_id=plan.parent_version_id,
        parent_plan_id=plan.parent_version_id,
        revision_instruction=plan.revision_instruction,
        template_id=plan.template_id,
        creative=plan.creative,
        ai_decisions=plan.ai_decisions or {},
        created_at=plan.created_at,
        updated_at=plan.updated_at,
        segments=seg_schemas,
    )


def _job_out(job: RenderJob, output_url: str | None = None) -> RenderJobResponse:
    return RenderJobResponse(
        id=job.id, edit_plan_id=job.edit_plan_id, video_id=job.video_id,
        status=job.status, output_url=output_url, error_message=job.error_message,
        preset_id=job.preset_id, aspect_ratio=job.aspect_ratio, burn_captions=job.burn_captions,
        stage=job.stage, progress=job.progress, cancel_requested=bool(job.cancel_requested),
        report=job.report, started_at=job.started_at, completed_at=job.completed_at, created_at=job.created_at,
    )


# ── list all versions ──────────────────────────────────────────────────────────

@router.get("/videos/{video_id}/edit-plans", response_model=list[EditPlanSchema])
@limiter.limit(settings.rate_limit_default)
async def list_edit_plans(
    request: Request,
    video_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_current_user_id),
):
    await _get_video_for_user(video_id, user_id, db)
    scene_map = await _load_scene_map(video_id, db)
    result = await db.execute(
        select(EditPlan).where(EditPlan.video_id == video_id).order_by(EditPlan.version)
    )
    plans = result.scalars().all()
    out = []
    for plan in plans:
        segs = await _load_segments(plan.id, db)
        out.append(_plan_to_schema(plan, segs, scene_map))
    return out


# ── latest version ─────────────────────────────────────────────────────────────

@router.get("/videos/{video_id}/edit-plan", response_model=EditPlanSchema)
@limiter.limit(settings.rate_limit_default)
async def get_edit_plan(
    request: Request,
    video_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_current_user_id),
):
    await _get_video_for_user(video_id, user_id, db)
    scene_map = await _load_scene_map(video_id, db)
    result = await db.execute(
        select(EditPlan).where(EditPlan.video_id == video_id).order_by(EditPlan.version.desc())
    )
    plan = result.scalars().first()
    if not plan:
        raise HTTPException(status_code=404, detail="No edit plan generated yet for this video")
    segs = await _load_segments(plan.id, db)
    analytics.capture(user_id, "edit_plan_generated", {
        "video_id": str(video_id), "plan_id": str(plan.id), "llm_generated": plan.llm_generated,
    })
    return _plan_to_schema(plan, segs, scene_map)


# ── single version ─────────────────────────────────────────────────────────────

@router.get("/edit-plans/{plan_id}", response_model=EditPlanSchema)
@limiter.limit(settings.rate_limit_default)
async def get_edit_plan_by_id(
    request: Request,
    plan_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_current_user_id),
):
    plan = await _get_plan_for_user(plan_id, user_id, db)
    scene_map = await _load_scene_map(plan.video_id, db)
    segs = await _load_segments(plan.id, db)
    return _plan_to_schema(plan, segs, scene_map)


# ── patch ──────────────────────────────────────────────────────────────────────

@router.patch("/edit-plans/{plan_id}", response_model=EditPlanSchema)
@limiter.limit(settings.rate_limit_default)
async def patch_edit_plan(
    request: Request,
    plan_id: uuid.UUID,
    body: EditPlanPatchRequest,
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_current_user_id),
):
    plan = await _get_plan_for_user(plan_id, user_id, db)
    if plan.status != EditPlanStatus.DRAFT:
        raise HTTPException(
            status_code=409,
            detail=f"Plan cannot be edited in status '{plan.status}' — only DRAFT plans are editable",
        )

    # Delete segments
    if body.delete_ids:
        del_result = await db.execute(
            select(EditPlanSegment).where(
                EditPlanSegment.edit_plan_id == plan.id,
                EditPlanSegment.id.in_(body.delete_ids),
            )
        )
        for seg in del_result.scalars().all():
            await db.delete(seg)

    # Update existing segments
    if body.segments:
        segment_ids = {u.id for u in body.segments}
        segs_result = await db.execute(
            select(EditPlanSegment).where(
                EditPlanSegment.edit_plan_id == plan.id,
                EditPlanSegment.id.in_(segment_ids),
            )
        )
        seg_map = {s.id: s for s in segs_result.scalars().all()}

        for update in body.segments:
            seg = seg_map.get(update.id)
            if not seg:
                raise HTTPException(status_code=404, detail=f"Segment {update.id} not found in this plan")
            if update.action is not None:
                seg.action = update.action
            if update.caption is not None:
                seg.caption = update.caption
            if update.text_overlay is not None:
                seg.text_overlay = update.text_overlay
            if update.start_ts is not None:
                seg.start_ts = update.start_ts
            if update.end_ts is not None:
                seg.end_ts = update.end_ts
            if update.order is not None:
                seg.order = update.order
            if update.brightness is not None:
                seg.brightness = update.brightness
            if update.contrast is not None:
                seg.contrast = update.contrast
            if update.saturation is not None:
                seg.saturation = update.saturation
            if update.fade_in is not None:
                seg.fade_in = update.fade_in
            if update.fade_out is not None:
                seg.fade_out = update.fade_out
            if update.effect is not None:
                seg.effect = update.effect
            if update.muted is not None:
                seg.muted = update.muted
            if update.volume is not None:
                seg.volume = update.volume

    # Create new segments (e.g. from splits)
    for new_seg in body.create:
        ps = EditPlanSegment(
            edit_plan_id=plan.id,
            scene_id=new_seg.scene_id,
            action=new_seg.action,
            caption=new_seg.caption,
            text_overlay=new_seg.text_overlay,
            start_ts=new_seg.start_ts,
            end_ts=new_seg.end_ts,
            order=new_seg.order,
            brightness=new_seg.brightness,
            contrast=new_seg.contrast,
            saturation=new_seg.saturation,
            fade_in=new_seg.fade_in,
            fade_out=new_seg.fade_out,
            effect=new_seg.effect,
            muted=new_seg.muted,
            volume=new_seg.volume,
        )
        db.add(ps)

    await db.flush()
    analytics.capture(user_id, "edit_plan_edited", {
        "plan_id": str(plan_id),
        "segments_updated": len(body.segments),
        "segments_created": len(body.create),
        "segments_deleted": len(body.delete_ids),
    })
    logger.info(f"Edit plan {plan_id} patched: {len(body.segments)} segment(s)")
    scene_map = await _load_scene_map(plan.video_id, db)
    segs = await _load_segments(plan.id, db)
    return _plan_to_schema(plan, segs, scene_map)


# ── approve ────────────────────────────────────────────────────────────────────

@router.post(
    "/edit-plans/{plan_id}/approve",
    response_model=RenderJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
@limiter.limit(settings.rate_limit_agent)
async def approve_edit_plan(
    request: Request,
    plan_id: uuid.UUID,
    options: ExportOptions = Body(default_factory=ExportOptions),
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_current_user_id),
):
    plan = await _get_plan_for_user(plan_id, user_id, db)
    if plan.status not in (EditPlanStatus.DRAFT, EditPlanStatus.FAILED, EditPlanStatus.COMPLETE):
        raise HTTPException(
            status_code=409,
            detail=f"Plan is '{plan.status}' — wait for the current render to finish or cancel it",
        )
    from app.services.usage import enforce_render_quota
    await enforce_render_quota(db, user_id)

    opts = options
    # Validate preset exists
    if opts.preset_id and opts.preset_id != "source":
        from app.services.export_presets import get_preset
        try:
            preset = get_preset(opts.preset_id)
            aspect = opts.aspect_ratio or preset.aspect_ratio
        except KeyError:
            raise HTTPException(status_code=400, detail=f"Unknown export preset: {opts.preset_id}")
        # Any preset may be chosen: the video fills that preset's frame with a centred crop.
    else:
        # "source" = export at the project's own frame (custom ratios like 21:9 have no platform preset)
        frame = ((plan.creative or {}).get("output") or {}).get("aspect")
        aspect = opts.aspect_ratio or frame

    if opts.brand_kit_id:
        from app.models.brand_kit import BrandKit
        kit_result = await db.execute(
            select(BrandKit).where(
                BrandKit.id == opts.brand_kit_id,
                BrandKit.user_id == user_id,
            )
        )
        if not kit_result.scalar_one_or_none():
            raise HTTPException(status_code=404, detail="Brand kit not found")

    # One render per video at a time: a second export while one is queued/running is refused.
    active = (await db.execute(
        select(RenderJob).where(
            RenderJob.video_id == plan.video_id,
            RenderJob.status.in_([RenderStatus.PENDING, RenderStatus.PROCESSING]),
        ).order_by(RenderJob.created_at.desc())
    )).scalars().first()
    if active:
        raise HTTPException(status_code=409, detail={
            "message": "A render for this video is already queued or running — wait for it or cancel it.",
            "render_job_id": str(active.id),
        })

    plan.status = EditPlanStatus.APPROVED
    await db.flush()

    job = RenderJob(
        edit_plan_id=plan.id,
        video_id=plan.video_id,
        status=RenderStatus.PENDING,
        preset_id=opts.preset_id,
        aspect_ratio=aspect,
        burn_captions=opts.burn_captions,
        brand_kit_id=opts.brand_kit_id,
        options={"prefer_faces": opts.prefer_faces, "resolution": opts.resolution,
                 "thumbnail_intro": opts.thumbnail_intro},
    )
    db.add(job)
    await db.flush()

    # Commit before queueing so the worker can see the job row
    await db.commit()
    from app.models.user import User
    try:
        u = await db.get(User, uuid.UUID(str(user_id)))
    except (ValueError, TypeError):
        u = None
    logger.info(f"Export requested: job={job.id} plan={plan.id} video={plan.video_id} "
                f"user={(u.email if u else '?')} ({user_id}) preset={opts.preset_id}")
    from app.tasks.render_pipeline import render_video
    render_video.delay(str(job.id))

    analytics.capture(user_id, "edit_plan_approved", {
        "plan_id": str(plan_id), "preset_id": opts.preset_id,
    })
    analytics.capture(user_id, "render_started", {
        "render_job_id": str(job.id), "video_id": str(plan.video_id),
        "preset_id": opts.preset_id,
    })
    logger.info(f"Edit plan {plan_id} approved; render job {job.id} queued preset={opts.preset_id}")
    await db.refresh(job)
    return _job_out(job)




# ── revise ─────────────────────────────────────────────────────────────────────

def _revise_creative_sync(video_id: uuid.UUID, plan_id: uuid.UUID, instruction: str) -> tuple[uuid.UUID, dict]:
    from app.db.sync_session import sync_session
    from app.services.creative import orchestrator as orch

    with sync_session() as s:
        video = s.get(Video, video_id)
        parent = s.get(EditPlan, plan_id)
        row, _plan, report = orch.revise_plan(s, video, parent, instruction)
        return row.id, report


@router.post(
    "/videos/{video_id}/edit-plans/{plan_id}/revise",
    response_model=EditPlanSchema,
    status_code=status.HTTP_201_CREATED,
)
@limiter.limit(settings.rate_limit_agent)
async def revise_edit_plan(
    request: Request,
    video_id: uuid.UUID,
    plan_id: uuid.UUID,
    body: ReviseRequest,
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_current_user_id),
):
    """
    Targeted revision. Creative plans are revised by the creative planner
    (LLM when configured, rule-based otherwise) so untouched decisions keep
    their ids and settings; legacy plans use the original scene-level reviser.
    """
    await _get_video_for_user(video_id, user_id, db)
    await _check_revision_cap(user_id, str(video_id))
    current_plan = await _get_plan_for_user(plan_id, user_id, db)

    if current_plan.creative:
        from fastapi.concurrency import run_in_threadpool
        from app.services.creative.validator import PlanInvalid
        await db.commit()  # release locks; the threadpool uses its own session
        try:
            new_id, report = await run_in_threadpool(_revise_creative_sync, video_id, plan_id, body.instruction)
        except PlanInvalid as exc:
            raise HTTPException(status_code=422, detail=f"Revision produced no valid edit: {exc}")
        new_plan = await db.get(EditPlan, new_id)
        await db.refresh(new_plan)
        analytics.capture(user_id, "edit_plan_revised", {
            "plan_id": str(new_id), "parent_plan_id": str(plan_id), "plan_version": new_plan.version,
            "planner": report.get("planner"), "changes": len(report.get("changes", [])),
        })
        scene_map = await _load_scene_map(video_id, db)
        return _plan_to_schema(new_plan, await _load_segments(new_id, db), scene_map)

    current_segs = await _load_segments(plan_id, db)
    scenes = list((await db.execute(
        select(Scene).where(Scene.video_id == video_id).order_by(Scene.scene_number)
    )).scalars().all())
    from app.models.timeline import TimelineEvent
    timeline_events = list((await db.execute(
        select(TimelineEvent).where(TimelineEvent.video_id == video_id).order_by(TimelineEvent.start_ts)
    )).scalars().all())
    transcript = list((await db.execute(
        select(Segment).where(Segment.video_id == video_id).order_by(Segment.start_time).limit(100)
    )).scalars().all())

    from app.services.revision import revision_service
    from app.services.planning import PlanningError

    try:
        new_plan_data = revision_service.revise(
            video_id=str(video_id), current_plan_segments=current_segs, scenes=scenes,
            timeline_events=timeline_events, transcript_segments=transcript,
            instruction=body.instruction, current_version=current_plan.version,
        )
    except PlanningError as exc:
        raise HTTPException(status_code=502, detail=str(exc))

    max_ver = (await db.execute(
        select(EditPlan.version).where(EditPlan.video_id == video_id).order_by(EditPlan.version.desc())
    )).scalars().first() or 0
    new_plan = EditPlan(
        video_id=video_id, status=EditPlanStatus.DRAFT, llm_generated=True, version=max_ver + 1,
        parent_version_id=current_plan.id, revision_instruction=body.instruction,
    )
    db.add(new_plan)
    await db.flush()
    for seg in new_plan_data.segments:
        db.add(EditPlanSegment(edit_plan_id=new_plan.id, scene_id=seg.scene_id, action=seg.action,
                               reason=seg.reason, caption=seg.caption, order=seg.order))
    await db.flush()
    analytics.capture(user_id, "edit_plan_revised", {
        "plan_id": str(new_plan.id), "parent_plan_id": str(current_plan.id),
        "plan_version": new_plan.version, "instruction_length": len(body.instruction),
    })
    logger.info(f"Revised plan v{new_plan.version} created for video {video_id}")
    scene_map = {s.id: s for s in scenes}
    return _plan_to_schema(new_plan, await _load_segments(new_plan.id, db), scene_map)


# ── review decisions (persisted, feed style memory) ────────────────────────────

def _detect_letterbox_fractions(key: str) -> dict | None:
    """Download `key`, find baked-in black bars, return them as 0-1 fractions."""
    import os
    import tempfile
    from app.services.creative.letterbox import detect_letterbox
    from app.services.creative.media_probe import probe

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "v.mp4")
        storage_service.download_to_file(key, path)
        m = probe(path)
        rect = detect_letterbox(path, m.display_width, m.display_height, m.duration)
        if not rect:
            return None
        w, h, x, y = rect
        W, H = m.display_width, m.display_height
        return {"x": round(x / W, 4), "y": round(y / H, 4), "w": round(w / W, 4), "h": round(h / H, 4)}


@router.get("/edit-plans/{plan_id}/preview-assets")
@limiter.limit(settings.rate_limit_default)
async def plan_preview_assets(
    request: Request,
    plan_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_current_user_id),
):
    """
    What the editor preview needs to match the render:
      letterbox — baked-in black bars as 0-1 fractions (cropped at render), or null
      music     — a playable URL for the music bed + its start offset, or null
    """
    from fastapi.concurrency import run_in_threadpool
    from app.models.collab import MusicTrack

    plan = await _get_plan_for_user(plan_id, user_id, db)
    video = await db.get(Video, plan.video_id)

    letterbox = None
    opts = (video.edit_options or {}) if video else {}
    if video and opts.get("crop_bars", True) is not False:
        analysis = dict(video.analysis or {})
        if "letterbox" in analysis:
            letterbox = analysis["letterbox"]
        else:
            key = video.proxy_key or video.s3_key
            try:
                letterbox = await run_in_threadpool(_detect_letterbox_fractions, key) if key else None
            except Exception as exc:
                logger.warning(f"Letterbox detection failed for {video.id}: {exc}")
                letterbox = None
            analysis["letterbox"] = letterbox  # cache (None = no bars)
            video.analysis = analysis
            await db.commit()

    music = None
    choice = ((plan.creative or {}).get("music") or {}).get("choice") or {}
    if choice.get("track_id"):
        try:
            track = await db.get(MusicTrack, uuid.UUID(str(choice["track_id"])))
        except ValueError:
            track = None
        if track is not None:
            url = storage_service.presign_url(track.storage_key) if track.storage_key else track.audio_url
            if url:
                music = {
                    "url": url, "title": track.title, "offset": float(choice.get("start_offset") or 0.0),
                    "muted": choice.get("status") == "disabled",
                }
    return {"letterbox": letterbox, "music": music}


_TEXT_EVENT_KINDS = {"title_card", "section_label", "lower_third", "callout", "cta"}


@router.put("/edit-plans/{plan_id}/text-events", response_model=EditPlanSchema)
@limiter.limit(settings.rate_limit_default)
async def put_text_events(
    request: Request,
    plan_id: uuid.UUID,
    body: dict = Body(..., examples=[{"events": [{"kind": "title_card", "start": 0, "duration": 1.5, "text": "AWAKEN"}]}]),
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_current_user_id),
):
    """Replace the plan's on-screen titles/callouts (creative.typography.events) from the editor."""
    plan = await _get_plan_for_user(plan_id, user_id, db)
    if plan.status != EditPlanStatus.DRAFT:
        raise HTTPException(status_code=409, detail="Only draft plans can be edited")
    events = []
    for ev in (body.get("events") or [])[:200]:
        try:
            kind = str(ev.get("kind") or "callout")
            text = str(ev.get("text") or "").strip()[:120]
            start, duration = max(0.0, float(ev["start"])), max(0.2, float(ev["duration"]))
        except (KeyError, TypeError, ValueError):
            raise HTTPException(status_code=422, detail="Each event needs start, duration and text")
        if not text:
            continue
        events.append({**{k: v for k, v in ev.items() if k in ("subtext",)},
                       "kind": kind if kind in _TEXT_EVENT_KINDS else "callout",
                       "start": round(start, 3), "duration": round(duration, 3), "text": text})
    creative = dict(plan.creative or {})
    typo = dict(creative.get("typography") or {})
    typo["events"] = sorted(events, key=lambda e: e["start"])
    creative["typography"] = typo
    plan.creative = creative
    await db.flush()
    scene_map = await _load_scene_map(plan.video_id, db)
    segs = await _load_segments(plan.id, db)
    return _plan_to_schema(plan, segs, scene_map)


@router.put("/edit-plans/{plan_id}/music", response_model=EditPlanSchema)
@limiter.limit(settings.rate_limit_default)
async def put_plan_music(
    request: Request,
    plan_id: uuid.UUID,
    body: dict = Body(..., examples=[{"track_id": "uuid"}, {"track_id": None}, {"enabled": False}]),
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_current_user_id),
):
    """
    Set the edit's music bed from the editor ("+ audio"): a library track or one
    the user uploaded. `track_id: null` turns music off. Only tracks licensed
    for commercial use (or the user's own uploads) are accepted. The renderer
    already mixes plan.creative.music.choice, so nothing else changes.
    """
    from app.models.collab import MusicTrack

    plan = await _get_plan_for_user(plan_id, user_id, db)
    if plan.status != EditPlanStatus.DRAFT:
        raise HTTPException(status_code=409, detail="Only draft plans can change music")
    creative = dict(plan.creative or {})
    music = dict(creative.get("music") or {})
    tid = body.get("track_id")
    if "enabled" in body and "track_id" not in body:
        # Music-track mute in the editor: switch the bed off/on but remember the track.
        choice = dict(music.get("choice") or {})
        if body["enabled"]:
            if not choice.get("track_id") and choice.get("status") != "generated" and not choice.get("muted_status"):
                raise HTTPException(status_code=409, detail="No music chosen yet — add a track first")
            choice["status"] = choice.pop("muted_status", None) or ("selected" if choice.get("track_id") else "generated")
            choice["reason"] = "Music unmuted in the editor."
        elif choice.get("status") not in ("disabled",):
            choice["muted_status"], choice["status"] = choice.get("status"), "disabled"
            choice["reason"] = "Music muted in the editor."
    elif tid is None:
        choice = {**(music.get("choice") or {}), "status": "disabled", "track_id": None,
                  "reason": "Music removed in the editor."}
    else:
        try:
            track = await db.get(MusicTrack, uuid.UUID(str(tid)))
        except ValueError:
            raise HTTPException(status_code=422, detail="track_id must be a UUID")
        if track is None or (track.owner_user_id and track.owner_user_id != user_id):
            raise HTTPException(status_code=404, detail="Track not found")
        own_upload = track.provider == "user" and track.owner_user_id == user_id
        if not track.commercial_use and not own_upload:
            raise HTTPException(status_code=422, detail="This track's licence doesn't allow commercial use")
        choice = {
            **(music.get("choice") or {}),
            "status": "selected", "track_id": str(track.id), "provider": track.provider,
            "title": track.title, "artist": track.artist, "license_name": track.license_name,
            "license_url": track.license_url, "attribution": track.attribution,
            "commercial_use": track.commercial_use, "bpm": track.bpm, "start_offset": 0.0,
            "reason": "Picked in the editor.",
        }
    music["choice"] = choice
    creative["music"] = music
    plan.creative = creative  # reassign so SQLAlchemy sees the JSONB change
    await db.flush()
    scene_map = await _load_scene_map(plan.video_id, db)
    segs = await _load_segments(plan.id, db)
    return _plan_to_schema(plan, segs, scene_map)


@router.put("/edit-plans/{plan_id}/decisions", response_model=EditPlanSchema)
@limiter.limit(settings.rate_limit_default)
async def put_decisions(
    request: Request,
    plan_id: uuid.UUID,
    body: DecisionsRequest,
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_current_user_id),
):
    """
    Save accept/reject verdicts for AI edits. Each change of verdict also
    updates the user's style memory by (action, category), which the planner
    reads on the next plan or revision.
    """
    from app.models.collab import UserPreference
    from app.services.creative.preferences import record

    plan = await _get_plan_for_user(plan_id, user_id, db)
    segs = {s.id: s for s in await _load_segments(plan.id, db)}
    current = dict(plan.ai_decisions or {})
    pref = await db.get(UserPreference, user_id)
    memory = dict(pref.style_memory or {}) if pref else {}
    for seg_id, verdict in body.decisions.items():
        seg = segs.get(seg_id)
        if seg is None:
            raise HTTPException(status_code=404, detail=f"Segment {seg_id} not found in this plan")
        if verdict not in (None, "accepted", "rejected"):
            raise HTTPException(status_code=422, detail="Verdict must be accepted, rejected or null")
        key = str(seg_id)
        if verdict and current.get(key) != verdict:
            memory = record(memory, seg.action.value, seg.category, verdict)
        if verdict:
            current[key] = verdict
        else:
            current.pop(key, None)
    plan.ai_decisions = current
    if pref:
        pref.style_memory = memory
    else:
        db.add(UserPreference(user_id=user_id, data={}, style_memory=memory))
    await db.flush()
    scene_map = await _load_scene_map(plan.video_id, db)
    return _plan_to_schema(plan, list(segs.values()), scene_map)


# ── chapters + description ─────────────────────────────────────────────────────

@router.get("/edit-plans/{plan_id}/chapters")
@limiter.limit(settings.rate_limit_default)
async def get_chapters(
    request: Request,
    plan_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_current_user_id),
):
    """
    YouTube chapters on the EDITED timeline (not source times) plus a
    description draft. Chapters follow YouTube rules: first at 0:00, at
    least three, each at least 10 seconds; otherwise `valid` is false.
    """
    from app.services.chapters import build_chapters

    plan = await _get_plan_for_user(plan_id, user_id, db)
    video = await db.get(Video, plan.video_id)
    transcript = [
        {"start": s.start_time, "end": s.end_time, "text": s.text}
        for s in (await db.execute(
            select(Segment).where(Segment.video_id == plan.video_id).order_by(Segment.start_time)
        )).scalars().all()
    ]
    segs = await _load_segments(plan.id, db)
    scene_map = await _load_scene_map(plan.video_id, db)
    return build_chapters(plan, segs, scene_map, transcript, title=video.title or video.original_filename)


# ── render jobs ────────────────────────────────────────────────────────────────

async def _job_for_user(job_id: uuid.UUID, user_id: str, db: AsyncSession) -> RenderJob:
    job = (await db.execute(
        select(RenderJob).join(Video, RenderJob.video_id == Video.id)
        .where(RenderJob.id == job_id, Video.user_id == user_id)
    )).scalar_one_or_none()
    if not job:
        raise HTTPException(status_code=404, detail="Render job not found")
    return job


@router.get("/render-jobs/{job_id}", response_model=RenderJobResponse)
@limiter.limit(settings.rate_limit_default)
async def get_render_job(
    request: Request,
    job_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_current_user_id),
):
    job = await _job_for_user(job_id, user_id, db)
    output_url = None
    if job.status == RenderStatus.COMPLETE and job.output_key:
        output_url = storage_service.presign_url(job.output_key)
        analytics.capture(user_id, "render_completed", {"render_job_id": str(job_id)})
    elif job.status == RenderStatus.FAILED:
        analytics.capture(user_id, "render_failed", {"render_job_id": str(job_id), "error": job.error_message or ""})
    return _job_out(job, output_url)


@router.post("/render-jobs/{job_id}/cancel", response_model=RenderJobResponse)
@limiter.limit(settings.rate_limit_default)
async def cancel_render_job(
    request: Request,
    job_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_current_user_id),
):
    """Cooperative cancel: the worker stops between steps; a queued job never starts."""
    job = await _job_for_user(job_id, user_id, db)
    if job.status in (RenderStatus.COMPLETE, RenderStatus.FAILED, RenderStatus.CANCELLED):
        raise HTTPException(status_code=409, detail=f"Job already {job.status.value}")
    job.cancel_requested = True
    if job.status == RenderStatus.PENDING:
        from datetime import datetime, timezone
        job.status = RenderStatus.CANCELLED
        job.completed_at = datetime.now(timezone.utc)
        plan = await db.get(EditPlan, job.edit_plan_id)
        if plan:
            plan.status = EditPlanStatus.DRAFT
    await db.flush()
    analytics.capture(user_id, "render_cancelled", {"render_job_id": str(job_id)})
    return _job_out(job)


@router.post("/render-jobs/{job_id}/retry", response_model=RenderJobResponse, status_code=status.HTTP_202_ACCEPTED)
@limiter.limit(settings.rate_limit_agent)
async def retry_render_job(
    request: Request,
    job_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_current_user_id),
):
    """Re-run a failed or cancelled render with the same options as a new job."""
    old = await _job_for_user(job_id, user_id, db)
    if old.status not in (RenderStatus.FAILED, RenderStatus.CANCELLED):
        raise HTTPException(status_code=409, detail="Only failed or cancelled jobs can be retried")
    plan = await db.get(EditPlan, old.edit_plan_id)
    plan.status = EditPlanStatus.APPROVED
    job = RenderJob(
        edit_plan_id=old.edit_plan_id, video_id=old.video_id, status=RenderStatus.PENDING,
        preset_id=old.preset_id, aspect_ratio=old.aspect_ratio, burn_captions=old.burn_captions,
        brand_kit_id=old.brand_kit_id, options={**(old.options or {}), "retry_of": str(old.id)},
    )
    db.add(job)
    await db.commit()
    from app.tasks.render_pipeline import render_video
    render_video.delay(str(job.id))
    await db.refresh(job)
    return _job_out(job)


@router.get("/videos/{video_id}/render-jobs", response_model=list[RenderJobResponse])
@limiter.limit(settings.rate_limit_default)
async def list_render_jobs(
    request: Request,
    video_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_current_user_id),
):
    """List render jobs for a video (newest first)."""
    await _get_video_for_user(video_id, user_id, db)
    jobs = (await db.execute(
        select(RenderJob).where(RenderJob.video_id == video_id).order_by(RenderJob.created_at.desc()).limit(20)
    )).scalars().all()
    return [
        _job_out(j, storage_service.presign_url(j.output_key) if j.status == RenderStatus.COMPLETE and j.output_key else None)
        for j in jobs
    ]
