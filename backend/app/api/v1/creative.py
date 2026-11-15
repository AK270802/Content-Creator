"""
Creative engine APIs: templates, music catalogue, creative plans, designed
thumbnails, highlights and server-side trims.
"""


import os
import tempfile
import uuid

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field
from slowapi import Limiter
from slowapi.util import get_remote_address
from sqlalchemy import select, or_
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.db.session import get_db
from app.dependencies import get_current_user_id
from app.models.brand_kit import GeneratedThumbnail
from app.models.collab import MusicTrack
from app.models.edit_plan import EditPlan, EditPlanStatus
from app.models.enums import VideoStatus
from app.models.render_job import RenderJob, RenderStatus
from app.models.video import Video
from app.services import analytics
from app.services.creative import templates as tpl
from app.services.storage import storage_service

limiter = Limiter(key_func=get_remote_address)
router = APIRouter(tags=["creative"])


async def _video(db: AsyncSession, video_id: uuid.UUID, user_id: str, ready: bool = False) -> Video:
    v = (await db.execute(select(Video).where(Video.id == video_id, Video.user_id == user_id))).scalar_one_or_none()
    if not v:
        raise HTTPException(status_code=404, detail="Video not found")
    if ready and v.status != VideoStatus.READY:
        raise HTTPException(status_code=409, detail=f"Video not ready (status: {v.status.value})")
    return v


# ── templates ───────────────────────────────────────────────────────────────

@router.get("/templates")
async def list_templates(user_id: str = Depends(get_current_user_id)):
    return {
        "schema_version": tpl.TEMPLATE_SCHEMA_VERSION,
        "categories": tpl.CATEGORY_LABELS,
        "auto": {"id": tpl.AUTO_TEMPLATE_ID, "name": "Auto Edit",
                 "description": "The engine picks the best template from what the footage contains."},
        "templates": tpl.list_templates(),
    }


@router.get("/templates/{template_id}")
async def get_template(template_id: str, user_id: str = Depends(get_current_user_id)):
    try:
        return tpl.get_template(template_id).to_dict()
    except KeyError:
        raise HTTPException(status_code=404, detail="Template not found")


# ── music catalogue ─────────────────────────────────────────────────────────

class MusicTrackOut(BaseModel):
    id: uuid.UUID
    kind: str
    provider: str
    title: str
    artist: str | None = None
    genre: str | None = None
    moods: list[str] = []
    energy: float | None = None
    bpm: float | None = None
    duration_seconds: float | None = None
    instrumental: bool | None = None
    license_name: str
    license_url: str | None = None
    attribution: str | None = None
    commercial_use: bool
    source_url: str | None = None
    preview_url: str | None = None
    eligible: bool
    ineligible_reason: str | None = None


def _track_out(r: MusicTrack) -> MusicTrackOut:
    from app.services.creative.music import candidate_from_row, eligible
    c = candidate_from_row(r)
    if r.provider == "local":
        c.local_path = "library"  # retrievable from the mounted library
    ok, why = eligible(c)
    preview = storage_service.presign_url(r.storage_key) if r.storage_key else r.audio_url
    return MusicTrackOut(
        id=r.id, kind=r.kind, provider=r.provider, title=r.title, artist=r.artist, genre=r.genre,
        moods=list(r.moods or []), energy=r.energy, bpm=r.bpm, duration_seconds=r.duration_seconds,
        instrumental=r.instrumental, license_name=r.license_name, license_url=r.license_url,
        attribution=r.attribution, commercial_use=r.commercial_use, source_url=r.source_url,
        preview_url=preview, eligible=ok, ineligible_reason=None if ok else why,
    )


@router.get("/music/styles")
async def music_styles(user_id: str = Depends(get_current_user_id)):
    from app.services.creative.music import MUSIC_STYLES
    return {
        "styles": [{"id": s["id"], "label": s["label"]} for s in MUSIC_STYLES],
        "providers": {
            "local_library": os.path.exists(os.path.join(settings.music_library_dir, "library.json")),
            "self_hosted": True,
            "jamendo": bool(settings.jamendo_client_id),
            "freesound": bool(settings.freesound_api_key),
            "generated_fallback": True,
        },
        "require_commercial_license": settings.music_require_commercial,
    }


def _refresh_catalogue(genre: str | None, mood: str | None) -> None:
    from app.db.sync_session import sync_session
    from app.services.creative import music as mus
    with sync_session() as s:
        mus.upsert_candidates(s, mus.load_local_library("music"))
        if genre and settings.jamendo_client_id:
            mus.upsert_candidates(s, mus.search_jamendo([genre], [mood] if mood else []))


@router.get("/music/tracks", response_model=list[MusicTrackOut])
@limiter.limit(settings.rate_limit_default)
async def music_tracks(
    request: Request,
    q: str | None = Query(None, max_length=100),
    genre: str | None = Query(None, max_length=64),
    mood: str | None = Query(None, max_length=64),
    kind: str = Query("music", pattern="^(music|sfx)$"),
    refresh: bool = Query(False, description="Re-read the local library and query Jamendo for this genre"),
    limit: int = Query(40, ge=1, le=200),
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_current_user_id),
):
    if refresh:
        await run_in_threadpool(_refresh_catalogue, genre, mood)
    stmt = select(MusicTrack).where(
        MusicTrack.kind == kind,
        or_(MusicTrack.owner_user_id.is_(None), MusicTrack.owner_user_id == user_id),
    )
    if q:
        stmt = stmt.where(or_(MusicTrack.title.ilike(f"%{q}%"), MusicTrack.artist.ilike(f"%{q}%")))
    if genre:
        stmt = stmt.where(MusicTrack.genre.ilike(f"%{genre}%"))
    rows = (await db.execute(stmt.order_by(MusicTrack.play_count.desc(), MusicTrack.created_at.desc()).limit(limit))).scalars().all()
    if mood:
        rows = [r for r in rows if mood.lower() in {m.lower() for m in (r.moods or [])}] or rows
    return [_track_out(r) for r in rows]


ALLOWED_AUDIO = {"audio/mpeg", "audio/mp3", "audio/wav", "audio/x-wav", "audio/wave", "audio/aac",
                 "audio/mp4", "audio/x-m4a", "audio/ogg", "audio/flac", "audio/x-flac"}


@router.post("/music/tracks", response_model=MusicTrackOut, status_code=status.HTTP_201_CREATED)
@limiter.limit(settings.rate_limit_upload)
async def upload_music(
    request: Request,
    file: UploadFile = File(...),
    title: str = Form(..., min_length=1, max_length=200),
    license_name: str = Form(..., min_length=2, max_length=120),
    rights_confirmed: bool = Form(..., description="You own or have licensed this track for your use"),
    commercial_use: bool = Form(False),
    artist: str | None = Form(None),
    genre: str | None = Form(None),
    moods: str | None = Form(None, description="Comma-separated"),
    bpm: float | None = Form(None),
    license_url: str | None = Form(None),
    attribution: str | None = Form(None),
    kind: str = Form("music", pattern="^(music|sfx)$"),
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_current_user_id),
):
    """Add your own track or sound effect. You declare the licence; it is used only in your edits."""
    if not rights_confirmed:
        raise HTTPException(status_code=422, detail="Confirm you have the rights to use this audio")
    if file.content_type not in ALLOWED_AUDIO:
        raise HTTPException(status_code=415, detail=f"Unsupported audio type: {file.content_type}")
    ext = os.path.splitext(os.path.basename(file.filename or "track.mp3"))[1].lower() or ".mp3"
    tid = uuid.uuid4()
    key = f"music/user/{user_id}/{tid}{ext}"
    data = await file.read(60 * 1024 * 1024 + 1)
    if len(data) > 60 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Audio file too large (max 60 MB)")
    storage_service.upload_bytes(key, data, content_type=file.content_type)
    row = MusicTrack(
        id=tid, kind=kind, provider="user", provider_track_id=str(tid), owner_user_id=user_id, title=title.strip(),
        artist=artist, genre=genre, moods=[m.strip() for m in (moods or "").split(",") if m.strip()], bpm=bpm,
        license_name=license_name.strip(), license_url=license_url, attribution=attribution,
        attribution_required=bool(attribution), commercial_use=commercial_use, redistribution=False,
        storage_key=key, status="available",
    )
    db.add(row)
    await db.flush()
    analytics.capture(user_id, "music_uploaded", {"kind": kind})
    return _track_out(row)


@router.delete("/music/tracks/{track_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_music(track_id: uuid.UUID, db: AsyncSession = Depends(get_db), user_id: str = Depends(get_current_user_id)):
    row = await db.get(MusicTrack, track_id)
    if not row or row.owner_user_id != user_id:
        raise HTTPException(status_code=404, detail="Track not found")
    if row.storage_key:
        storage_service.delete(row.storage_key)
    await db.delete(row)


# ── analysis + creative plans ───────────────────────────────────────────────

@router.get("/videos/{video_id}/analysis")
async def get_analysis(video_id: uuid.UUID, db: AsyncSession = Depends(get_db), user_id: str = Depends(get_current_user_id)):
    v = await _video(db, video_id, user_id)
    if not v.analysis:
        raise HTTPException(status_code=404, detail="Analysis not available yet")
    return v.analysis


class CreativePlanRequest(BaseModel):
    template_id: str | None = None
    options: dict | None = None


def _new_plan_sync(video_id: uuid.UUID) -> uuid.UUID:
    from app.db.sync_session import sync_session
    from app.services.creative import orchestrator as orch
    with sync_session() as s:
        video = s.get(Video, video_id)
        row, _ = orch.build_initial_plan(s, video, video.analysis or {}, orch.transcript_dicts(s, video.id))
        return row.id


@router.post("/videos/{video_id}/creative-plan", status_code=status.HTTP_201_CREATED)
@limiter.limit(settings.rate_limit_agent)
async def regenerate_creative_plan(
    request: Request,
    video_id: uuid.UUID,
    body: CreativePlanRequest,
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_current_user_id),
):
    """Build a new plan version with a different template / options (no re-analysis needed)."""
    from app.api.v1.videos import _parse_options
    from app.api.v1.edit_plans import _plan_to_schema, _load_segments, _load_scene_map
    from app.services.creative.validator import PlanInvalid

    v = await _video(db, video_id, user_id, ready=True)
    if not v.analysis:
        raise HTTPException(status_code=409, detail="This video was processed before the creative engine; reprocess it first")
    merged = {**(v.edit_options or {}), **_parse_options(body.options or {}, body.template_id)}
    v.edit_options, v.template_id = merged, merged.get("template_id")
    await db.commit()
    try:
        plan_id = await run_in_threadpool(_new_plan_sync, video_id)
    except PlanInvalid as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    plan = await db.get(EditPlan, plan_id)
    await db.refresh(plan)
    analytics.capture(user_id, "creative_plan_generated", {"video_id": str(video_id), "template_id": plan.template_id})
    return _plan_to_schema(plan, await _load_segments(plan.id, db), await _load_scene_map(video_id, db))


# ── designed thumbnails ─────────────────────────────────────────────────────

class ThumbnailConceptIn(BaseModel):
    style: str = Field("bold_creator", pattern="^(bold_creator|clean_editorial|cinematic)$")
    headline: str = Field(..., min_length=1, max_length=60)
    frame_time: float | None = Field(None, ge=0)
    position: str = Field("auto", pattern="^(auto|left|right|top|bottom|center)$")
    accent: str | None = Field(None, pattern="^#[0-9a-fA-F]{6}$")


class DesignThumbnailsRequest(BaseModel):
    concepts: list[ThumbnailConceptIn] | None = None
    format: str = Field("youtube", pattern="^(youtube|vertical|square)$")
    from_thumbnail_id: uuid.UUID | None = Field(None, description="Start from an existing thumbnail's concept")


class DesignedThumbnailOut(BaseModel):
    id: uuid.UUID
    url: str
    variant: str
    style: str | None = None
    headline: str | None = None
    format: str | None = None
    width: int | None = None
    height: int | None = None
    frame_time: float | None = None
    selected: bool = False
    meta: dict | None = None
    label: str | None = None


def thumb_out(row: GeneratedThumbnail) -> DesignedThumbnailOut:
    m = row.meta or {}
    return DesignedThumbnailOut(
        id=row.id, url=storage_service.presign_url(row.storage_key), variant=row.variant,
        style=m.get("style"), headline=m.get("headline"), format=m.get("format"), width=m.get("width"),
        height=m.get("height"), frame_time=row.timestamp, selected=bool(m.get("selected")), meta=m, label=row.label,
    )


def _design_sync(video_id: uuid.UUID, concepts: list[dict], fmt: str) -> list[uuid.UUID]:
    from app.db.sync_session import sync_session
    from app.services.creative import orchestrator as orch
    with sync_session() as s:
        video = s.get(Video, video_id)
        row = s.query(EditPlan).filter(EditPlan.video_id == video_id).order_by(EditPlan.version.desc()).first()
        plan = orch.load_plan(row) if row else None
        if plan is None:
            raise ValueError("No creative plan for this video yet")
        with tempfile.TemporaryDirectory() as tmp:
            # The 720p proxy is plenty for a 1280x720 thumbnail and much faster to fetch
            key = video.proxy_key or video.s3_key
            src = os.path.join(tmp, "source" + os.path.splitext(key)[1])
            storage_service.download_to_file(key, src)
            rows = orch.design_thumbnails(s, video, plan, src, tmp, concepts=concepts, fmt=fmt)
        return [r.id for r in rows]


@router.post("/videos/{video_id}/thumbnails/design", response_model=list[DesignedThumbnailOut], status_code=status.HTTP_201_CREATED)
@limiter.limit(settings.rate_limit_agent)
async def design_thumbnails(
    request: Request,
    video_id: uuid.UUID,
    body: DesignThumbnailsRequest,
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_current_user_id),
):
    """
    Create designed thumbnails: regenerate the plan's concepts, edit a
    headline / placement / style, or switch visual direction. Text is
    rendered into the image.
    """
    v = await _video(db, video_id, user_id, ready=True)
    concepts: list[dict] = []
    base: dict = {}
    if body.from_thumbnail_id:
        src_row = await db.get(GeneratedThumbnail, body.from_thumbnail_id)
        if not src_row or src_row.video_id != v.id:
            raise HTTPException(status_code=404, detail="Thumbnail not found")
        base = dict((src_row.meta or {}).get("concept") or {})
        base.setdefault("frame_time", src_row.timestamp)
    if body.concepts:
        for k, c in enumerate(body.concepts):
            concepts.append({**base, "id": f"u{k + 1}", "style": c.style, "headline": c.headline,
                             "frame_time": c.frame_time if c.frame_time is not None else base.get("frame_time", 0.0),
                             "position": c.position, **({"accent": c.accent} if c.accent else {})})
    elif base:
        concepts = [{**base, "id": "r1"}]
    await db.commit()
    try:
        ids = await run_in_threadpool(_design_sync, video_id, concepts, body.format)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    rows = [await db.get(GeneratedThumbnail, i) for i in ids]
    analytics.capture(user_id, "thumbnails_designed", {"video_id": str(video_id), "count": len(rows), "format": body.format})
    return [thumb_out(r) for r in rows if r]


@router.post("/videos/{video_id}/thumbnails/{thumbnail_id}/select", response_model=list[DesignedThumbnailOut])
async def select_thumbnail(
    video_id: uuid.UUID,
    thumbnail_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_current_user_id),
):
    """Mark one thumbnail as the chosen one (also used as the video poster)."""
    v = await _video(db, video_id, user_id)
    rows = (await db.execute(select(GeneratedThumbnail).where(GeneratedThumbnail.video_id == video_id))).scalars().all()
    target = next((r for r in rows if r.id == thumbnail_id), None)
    if not target:
        raise HTTPException(status_code=404, detail="Thumbnail not found")
    for r in rows:
        m = dict(r.meta or {})
        m["selected"] = r.id == thumbnail_id
        r.meta = m
    v.thumbnail_key = target.storage_key
    await db.flush()
    return [thumb_out(r) for r in rows]


# ── highlights (replaces the browser-side AI gateway call) ──────────────────

class HighlightRequest(BaseModel):
    goal: str | None = Field(None, max_length=400)
    count: int = Field(6, ge=1, le=12)
    clip_seconds: float = Field(30, ge=5, le=180)


@router.post("/videos/{video_id}/highlights")
@limiter.limit(settings.rate_limit_agent)
async def find_highlights(
    request: Request,
    video_id: uuid.UUID,
    body: HighlightRequest,
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_current_user_id),
):
    """
    Highlight suggestions from the footage analysis (hooks, action peaks,
    emotional moments) refined by the smart-clip scorer, with reasons.
    """
    from app.services.highlights import suggest_highlights
    v = await _video(db, video_id, user_id, ready=True)
    if not v.analysis:
        raise HTTPException(status_code=409, detail="No analysis for this video; reprocess it first")
    from app.models.video import Segment
    transcript = [{"start": s.start_time, "end": s.end_time, "text": s.text}
                  for s in (await db.execute(select(Segment).where(Segment.video_id == video_id).order_by(Segment.start_time))).scalars()]
    result = await run_in_threadpool(suggest_highlights, v.analysis, transcript, body.count, body.clip_seconds, body.goal)
    analytics.capture(user_id, "highlights_found", {"video_id": str(video_id), "count": len(result["highlights"])})
    return result


# ── server-side trim → render ───────────────────────────────────────────────

class TrimRange(BaseModel):
    start: float = Field(..., ge=0)
    end: float = Field(..., gt=0)
    label: str | None = Field(None, max_length=120)


class TrimRequest(BaseModel):
    segments: list[TrimRange] = Field(..., min_length=1, max_length=200)
    preset_id: str = "source"
    aspect_ratio: str | None = None
    burn_captions: bool = False
    render: bool = True


def _trim_sync(video_id: uuid.UUID, ranges: list[dict], burn_captions: bool) -> uuid.UUID:
    from app.db.sync_session import sync_session
    from app.services.creative import orchestrator as orch
    from app.services.creative.trim import plan_from_ranges
    with sync_session() as s:
        video = s.get(Video, video_id)
        plan = plan_from_ranges(video, ranges, burn_captions)
        row = orch.save_plan(s, video, plan, instruction="Trimmer export")
        return row.id


@router.post("/videos/{video_id}/trim", status_code=status.HTTP_202_ACCEPTED)
@limiter.limit(settings.rate_limit_agent)
async def trim_video(
    request: Request,
    video_id: uuid.UUID,
    body: TrimRequest,
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_current_user_id),
):
    """Turn trimmer ranges into a plan version (clean cuts, no music) and optionally render it."""
    from app.services.usage import enforce_render_quota
    v = await _video(db, video_id, user_id, ready=True)
    if not v.analysis:
        raise HTTPException(status_code=409, detail="No analysis for this video; reprocess it first")
    dur = float(v.duration_seconds or (v.analysis.get("media") or {}).get("duration") or 0)
    ranges = []
    for r in body.segments:
        s, e = max(0.0, r.start), min(dur or r.end, r.end)
        if e - s < 0.2:
            raise HTTPException(status_code=422, detail=f"Range {r.start:.2f}-{r.end:.2f}s is empty or outside the video")
        ranges.append({"start": s, "end": e, "label": r.label})
    await db.commit()
    plan_id = await run_in_threadpool(_trim_sync, video_id, ranges, body.burn_captions)
    job_out = None
    if body.render:
        await enforce_render_quota(db, user_id)
        plan = await db.get(EditPlan, plan_id)
        plan.status = EditPlanStatus.APPROVED
        job = RenderJob(edit_plan_id=plan_id, video_id=video_id, status=RenderStatus.PENDING,
                        preset_id=body.preset_id, aspect_ratio=body.aspect_ratio,
                        burn_captions=body.burn_captions, options={"source": "trimmer"})
        db.add(job)
        await db.commit()
        from app.tasks.render_pipeline import render_video
        render_video.delay(str(job.id))
        await db.refresh(job)
        from app.api.v1.edit_plans import _job_out
        job_out = _job_out(job)
    analytics.capture(user_id, "trim_exported", {"video_id": str(video_id), "segments": len(ranges)})
    return {"plan_id": plan_id, "render_job": job_out}
