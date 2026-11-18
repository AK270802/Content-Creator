import uuid
import os
import tempfile
import json
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form, status, Query, Request
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from loguru import logger
from slowapi import Limiter
from slowapi.util import get_remote_address

from app.config import settings
from app.db.session import get_db
from app.dependencies import get_current_user_id
from app.models.video import Video, Scene, Segment
from app.models.enums import VideoStatus
from app.schemas.video import (
    VideoCreateResponse, VideoResponse, VideoStatusResponse,
    SceneResponse, SegmentResponse, TranscriptResponse,
    VideoUpdate, VideoProgressResponse, StageEntry,
)
from app.services.storage import storage_service
from app.services import analytics

limiter = Limiter(key_func=get_remote_address)
router = APIRouter(prefix="/videos", tags=["videos"])

ALLOWED_CONTENT_TYPES = {
    "video/mp4", "video/quicktime", "video/x-msvideo",
    "video/x-matroska", "video/webm", "video/mpeg",
}
MAX_FILE_SIZE_BYTES = 2 * 1024 * 1024 * 1024  # 2 GB


@router.get("", response_model=list[VideoResponse])
@limiter.limit(settings.rate_limit_default)
async def list_videos(
    request: Request,
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_current_user_id),
):
    result = await db.execute(
        select(Video).where(Video.user_id == user_id).order_by(Video.created_at.desc())
    )
    return [VideoResponse.from_orm(v) for v in result.scalars().all()]


@router.get("/{video_id}", response_model=VideoResponse)
@limiter.limit(settings.rate_limit_default)
async def get_video(
    request: Request,
    video_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_current_user_id),
):
    result = await db.execute(select(Video).where(Video.id == video_id, Video.user_id == user_id))
    video = result.scalar_one_or_none()
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")
    return VideoResponse.from_orm(video)


@router.post("/upload", status_code=status.HTTP_202_ACCEPTED, response_model=VideoCreateResponse)
@limiter.limit(settings.rate_limit_upload)
async def upload_video(
    request: Request,
    file: UploadFile = File(...),
    title: str | None = Form(None),
    goal: str | None = Form(None),
    template_id: str | None = Form(None),
    options: str | None = Form(None, description="JSON edit options: target_duration, aspect_ratio, platform, "
                                                  "music_preference, captions, intensity, keep_original_audio, "
                                                  "thumbnail_style, instructions, auto_render"),
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_current_user_id),
):
    from app.services.usage import enforce_upload_quota
    await enforce_upload_quota(db, user_id)
    edit_options = _parse_options(options, template_id)
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported file type: {file.content_type}",
        )

    safe_filename = os.path.basename(file.filename or "upload.mp4")
    video_id = uuid.uuid4()
    s3_key = f"videos/{user_id}/{video_id}/{safe_filename}"

    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(safe_filename)[1]) as tmp:
        total = 0
        chunk_size = 1024 * 1024  # 1 MB
        while chunk := await file.read(chunk_size):
            if total + len(chunk) > MAX_FILE_SIZE_BYTES:
                os.unlink(tmp.name)
                raise HTTPException(status_code=413, detail="File too large (max 2 GB)")
            tmp.write(chunk)
            total += len(chunk)
        tmp_path = tmp.name

    try:
        storage_service.ensure_bucket()
        storage_service.upload_file(s3_key, tmp_path, content_type=file.content_type)
    finally:
        os.unlink(tmp_path)

    video = Video(
        id=video_id,
        user_id=user_id,
        filename=safe_filename,
        original_filename=file.filename or safe_filename,
        status=VideoStatus.PENDING,
        s3_key=s3_key,
        file_size_bytes=total,
        title=(title or "").strip()[:512] or None,
        goal=_check_goal(goal),
        template_id=edit_options.get("template_id"),
        edit_options=edit_options or None,
        processing_stage="queued",
        progress=0,
    )
    db.add(video)
    await db.commit()  # the worker must see the row

    from app.tasks.video_pipeline import process_video
    process_video.delay(str(video_id))

    analytics.capture(user_id, "video_uploaded", {
        "video_id": str(video_id),
        "file_size_bytes": total,
        "content_type": file.content_type,
    })
    logger.info(f"Video {video_id} uploaded by {user_id}, task queued")
    return VideoCreateResponse(video_id=video_id, status=VideoStatus.PENDING)


GOALS = {"tutorial", "ad", "podcast", "vlog", "short"}
OPTION_KEYS = {
    "template_id", "target_duration", "aspect_ratio", "platform", "music_preference", "captions",
    "intensity", "keep_original_audio", "thumbnail_style", "instructions", "auto_render", "cta_text",
    "project_type", "zoom_sfx", "generate_thumbnails", "crop_bars", "frame_fit",
}


def _check_goal(goal: str | None) -> str | None:
    if not goal:
        return None
    if goal not in GOALS:
        raise HTTPException(status_code=422, detail=f"goal must be one of {sorted(GOALS)}")
    return goal


# short: vertical edit, long: horizontal edit, long_to_short: 16:9 source reframed to 9:16.
PROJECT_TYPES = {"short": "9:16", "long": "16:9", "long_to_short": "9:16"}


def _parse_options(raw: str | dict | None, template_id: str | None = None) -> dict:
    """Validate editing options; unknown keys are rejected so typos surface."""
    from app.services.creative.templates import TEMPLATES, AUTO_TEMPLATE_ID
    from app.services.creative.planner import ASPECT_SIZES
    if isinstance(raw, str) and raw.strip():
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            raise HTTPException(status_code=422, detail="options must be a JSON object")
    opts = dict(raw or {})
    unknown = set(opts) - OPTION_KEYS
    if unknown:
        raise HTTPException(status_code=422, detail=f"Unknown option(s): {sorted(unknown)}")
    if template_id:
        opts["template_id"] = template_id
    tid = opts.get("template_id")
    if tid and tid != AUTO_TEMPLATE_ID and tid not in TEMPLATES:
        raise HTTPException(status_code=422, detail=f"Unknown template: {tid}")
    from app.services.creative.framing import is_valid_aspect
    if opts.get("aspect_ratio") and opts["aspect_ratio"] not in ASPECT_SIZES and not is_valid_aspect(opts["aspect_ratio"]):
        raise HTTPException(status_code=422, detail="aspect_ratio must be a ratio like 16:9, 21:9, 9:6 or a size like 1280x720")
    if opts.get("project_type") is not None:
        pt = opts["project_type"]
        if pt == "custom":
            # any frame the user picks (21:9, 3:2, 1280x720…); the picture fills it (centre crop)
            from app.services.creative.framing import is_valid_aspect
            if not is_valid_aspect(opts.get("aspect_ratio")):
                raise HTTPException(status_code=422, detail="A custom project needs aspect_ratio like 21:9, 3:2 or 1280x720")
        elif pt not in PROJECT_TYPES:
            raise HTTPException(status_code=422, detail=f"project_type must be one of {sorted(PROJECT_TYPES) + ['custom']}")
        else:
            # The project type owns the frame; templates only supply the editing style.
            opts["aspect_ratio"] = PROJECT_TYPES[pt]
            opts.setdefault("platform", {"short": "youtube_shorts", "long": "youtube", "long_to_short": "youtube_shorts"}[pt])
            if pt == "long_to_short" and not opts.get("target_duration"):
                opts["target_duration"] = 55.0  # a Short: the strongest moments, under 60s
    if opts.get("zoom_sfx") is not None:
        opts["zoom_sfx"] = bool(opts["zoom_sfx"])
    if opts.get("frame_fit") is not None and opts["frame_fit"] not in ("fit", "fill"):
        raise HTTPException(status_code=422, detail="frame_fit must be 'fit' or 'fill'")
    if opts.get("crop_bars") is not None:
        opts["crop_bars"] = bool(opts["crop_bars"])
    if opts.get("generate_thumbnails") is not None:
        opts["generate_thumbnails"] = bool(opts["generate_thumbnails"])
    if opts.get("target_duration") is not None:
        d = float(opts["target_duration"])
        if not 5 <= d <= 3600:
            raise HTTPException(status_code=422, detail="target_duration must be 5-3600 seconds")
        opts["target_duration"] = d
    if opts.get("intensity") is not None:
        opts["intensity"] = max(0.0, min(1.0, float(opts["intensity"])))
    if opts.get("instructions"):
        opts["instructions"] = str(opts["instructions"])[:2000]
    return {k: v for k, v in opts.items() if v is not None}


async def _owned_video(db: AsyncSession, video_id: uuid.UUID, user_id: str) -> Video:
    video = (await db.execute(select(Video).where(Video.id == video_id, Video.user_id == user_id))).scalar_one_or_none()
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")
    return video


@router.patch("/{video_id}", response_model=VideoResponse)
@limiter.limit(settings.rate_limit_default)
async def update_video(
    request: Request,
    video_id: uuid.UUID,
    body: VideoUpdate,
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_current_user_id),
):
    """Rename, set the goal, or change the template / editing options (used by the next plan)."""
    video = await _owned_video(db, video_id, user_id)
    if body.title is not None:
        video.title = body.title.strip()[:512] or None
    if body.goal is not None:
        video.goal = _check_goal(body.goal) if body.goal else None
    if body.edit_options is not None or body.template_id is not None:
        merged = {**(video.edit_options or {}), **_parse_options(body.edit_options or {}, body.template_id)}
        video.edit_options = merged
        video.template_id = merged.get("template_id")
    await db.flush()
    await db.refresh(video)
    return VideoResponse.from_orm(video)


@router.delete("/{video_id}", status_code=status.HTTP_204_NO_CONTENT)
@limiter.limit(settings.rate_limit_default)
async def delete_video(
    request: Request,
    video_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_current_user_id),
):
    """Delete a video, its derived rows (cascade) and stored media (best effort)."""
    from app.models.render_job import RenderJob
    from app.models.brand_kit import GeneratedThumbnail
    video = await _owned_video(db, video_id, user_id)
    keys = [video.s3_key, video.proxy_key, video.thumbnail_key]
    keys += [r.output_key for r in (await db.execute(select(RenderJob).where(RenderJob.video_id == video_id))).scalars()]
    keys += [t.storage_key for t in (await db.execute(select(GeneratedThumbnail).where(GeneratedThumbnail.video_id == video_id))).scalars()]
    keys += [s.thumbnail_key for s in (await db.execute(select(Scene).where(Scene.video_id == video_id))).scalars()]
    await db.delete(video)
    await db.flush()
    for k in filter(None, keys):
        storage_service.delete(k)
    analytics.capture(user_id, "video_deleted", {"video_id": str(video_id)})


@router.post("/{video_id}/reprocess", response_model=VideoResponse, status_code=status.HTTP_202_ACCEPTED)
@limiter.limit(settings.rate_limit_agent)
async def reprocess_video(
    request: Request,
    video_id: uuid.UUID,
    body: VideoUpdate | None = None,
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_current_user_id),
):
    """Re-run analysis + planning (after a failure, or with a new template). Replaces existing plans."""
    video = await _owned_video(db, video_id, user_id)
    if video.status == VideoStatus.PROCESSING:
        raise HTTPException(status_code=409, detail="Video is already processing")
    if body and (body.edit_options is not None or body.template_id is not None):
        merged = {**(video.edit_options or {}), **_parse_options(body.edit_options or {}, body.template_id)}
        video.edit_options, video.template_id = merged, merged.get("template_id")
    if body and body.goal is not None:
        video.goal = _check_goal(body.goal) if body.goal else None
    video.status, video.processing_stage, video.progress, video.error_message = VideoStatus.PENDING, "queued", 0, None
    await db.commit()
    from app.tasks.video_pipeline import process_video
    process_video.delay(str(video_id))
    await db.refresh(video)
    return VideoResponse.from_orm(video)


@router.get("/{video_id}/progress", response_model=VideoProgressResponse)
@limiter.limit("240/minute")
async def get_video_progress(
    request: Request,
    video_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_current_user_id),
):
    """Real pipeline progress, stage by stage, as recorded by the worker."""
    from app.tasks.video_pipeline import STAGES
    video = await _owned_video(db, video_id, user_id)
    return VideoProgressResponse(
        video_id=video.id, status=video.status, stage=video.processing_stage,
        progress=100 if video.status == VideoStatus.READY else int(video.progress or 0),
        error=video.error_message, stages=[StageEntry(**e) for e in (video.stage_log or [])],
        all_stages=[k for k, _ in STAGES],
    )


@router.get("/{video_id}/status", response_model=VideoStatusResponse)
@limiter.limit(settings.rate_limit_default)
async def get_video_status(
    request: Request,
    video_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_current_user_id),
):
    result = await db.execute(select(Video).where(Video.id == video_id, Video.user_id == user_id))
    video = result.scalar_one_or_none()
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")
    if video.status == VideoStatus.READY:
        analytics.capture(user_id, "video_upload_completed", {"video_id": str(video_id)})
    return video


@router.get("/{video_id}/scenes", response_model=list[SceneResponse])
@limiter.limit(settings.rate_limit_default)
async def get_scenes(
    request: Request,
    video_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_current_user_id),
):
    result = await db.execute(select(Video).where(Video.id == video_id, Video.user_id == user_id))
    video = result.scalar_one_or_none()
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")
    # Partial results are served while processing so the live feed can fill in
    if video.status not in (VideoStatus.READY, VideoStatus.PROCESSING):
        raise HTTPException(status_code=409, detail=f"Video not ready (status: {video.status})")

    scenes_result = await db.execute(
        select(Scene).where(Scene.video_id == video_id).order_by(Scene.scene_number)
    )
    scenes = scenes_result.scalars().all()

    output = []
    for sc in scenes:
        thumbnail_url = None
        if sc.thumbnail_key:
            thumbnail_url = storage_service.presign_url(sc.thumbnail_key)
        output.append(SceneResponse(
            id=sc.id,
            scene_number=sc.scene_number,
            start_time=sc.start_time,
            end_time=sc.end_time,
            thumbnail_url=thumbnail_url,
        ))
    return output


@router.get("/{video_id}/transcript", response_model=TranscriptResponse)
@limiter.limit(settings.rate_limit_default)
async def get_transcript(
    request: Request,
    video_id: uuid.UUID,
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=200),
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_current_user_id),
):
    result = await db.execute(select(Video).where(Video.id == video_id, Video.user_id == user_id))
    video = result.scalar_one_or_none()
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")
    # Partial results are served while processing so the live feed can fill in
    if video.status not in (VideoStatus.READY, VideoStatus.PROCESSING):
        raise HTTPException(status_code=409, detail=f"Video not ready (status: {video.status})")

    offset = (page - 1) * page_size
    segs_result = await db.execute(
        select(Segment)
        .where(Segment.video_id == video_id)
        .order_by(Segment.start_time)
        .offset(offset)
        .limit(page_size)
    )
    segments = segs_result.scalars().all()

    count_result = await db.execute(
        select(Segment).where(Segment.video_id == video_id)
    )
    total = len(count_result.scalars().all())

    return TranscriptResponse(
        video_id=video_id,
        total=total,
        page=page,
        page_size=page_size,
        segments=[SegmentResponse.model_validate(s) for s in segments],
    )


# ── combine several clips into one edit ────────────────────────────────────────

from pydantic import BaseModel as _BM, Field as _F


class CombineRequest(_BM):
    video_ids: list[uuid.UUID] = _F(..., min_length=2, max_length=20)
    title: str | None = None
    goal: str | None = None
    template_id: str | None = None
    options: dict | None = None


async def _create_combined(db, user_id: str, keys: list[str], names: list[str], title, goal, template_id, options):
    edit_options = _parse_options(options or {}, template_id)
    video_id = uuid.uuid4()
    video = Video(
        id=video_id, user_id=user_id, filename="combined.mp4",
        original_filename=(title or f"Combined edit ({len(keys)} clips)")[:512], status=VideoStatus.PENDING,
        title=(title or "").strip()[:512] or f"Combined edit ({len(keys)} clips)", goal=_check_goal(goal),
        template_id=edit_options.get("template_id"),
        edit_options={**edit_options, "combined_from": names}, processing_stage="queued", progress=0,
    )
    db.add(video)
    await db.commit()
    from app.tasks.video_pipeline import combine_videos
    combine_videos.delay(str(video_id), keys)
    analytics.capture(user_id, "videos_combined", {"video_id": str(video_id), "clips": len(keys)})
    return VideoCreateResponse(video_id=video_id, status=VideoStatus.PENDING,
                               message=f"Combining {len(keys)} clips into one edit. Processing started.")


@router.post("/combine", status_code=status.HTTP_202_ACCEPTED, response_model=VideoCreateResponse)
@limiter.limit(settings.rate_limit_upload)
async def combine_existing(
    request: Request,
    body: CombineRequest,
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_current_user_id),
):
    """Make one edit from 2-20 videos you already uploaded (in the given order)."""
    from app.services.usage import enforce_upload_quota
    await enforce_upload_quota(db, user_id)
    rows = (await db.execute(select(Video).where(Video.id.in_(body.video_ids), Video.user_id == user_id))).scalars().all()
    by_id = {v.id: v for v in rows}
    missing = [str(i) for i in body.video_ids if i not in by_id or not by_id[i].s3_key]
    if missing:
        raise HTTPException(status_code=404, detail=f"Video(s) not found: {missing}")
    ordered = [by_id[i] for i in body.video_ids]
    return await _create_combined(db, user_id, [v.s3_key for v in ordered],
                                  [v.title or v.original_filename for v in ordered],
                                  body.title, body.goal, body.template_id, body.options)


@router.post("/upload-batch", status_code=status.HTTP_202_ACCEPTED, response_model=VideoCreateResponse)
@limiter.limit(settings.rate_limit_upload)
async def upload_batch(
    request: Request,
    files: list[UploadFile] = File(..., description="2-20 clips, combined in this order"),
    title: str | None = Form(None),
    goal: str | None = Form(None),
    template_id: str | None = Form(None),
    options: str | None = Form(None),
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_current_user_id),
):
    """Upload several clips at once; they are joined and edited as one video."""
    from app.services.usage import enforce_upload_quota
    await enforce_upload_quota(db, user_id)
    if not 2 <= len(files) <= 20:
        raise HTTPException(status_code=422, detail="Upload between 2 and 20 clips to combine")
    _parse_options(options, template_id)  # validate early
    batch = uuid.uuid4()
    keys, names, total = [], [], 0
    for k, f in enumerate(files):
        if f.content_type not in ALLOWED_CONTENT_TYPES:
            raise HTTPException(status_code=415, detail=f"Unsupported file type: {f.filename} ({f.content_type})")
        name = os.path.basename(f.filename or f"clip{k}.mp4")
        key = f"videos/{user_id}/batch-{batch}/{k:02d}_{name}"
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(name)[1]) as tmp:
            while chunk := await f.read(1024 * 1024):
                total += len(chunk)
                if total > MAX_FILE_SIZE_BYTES:
                    os.unlink(tmp.name)
                    raise HTTPException(status_code=413, detail="Clips too large in total (max 2 GB)")
                tmp.write(chunk)
            tmp_path = tmp.name
        try:
            storage_service.ensure_bucket()
            storage_service.upload_file(key, tmp_path, content_type=f.content_type)
        finally:
            os.unlink(tmp_path)
        keys.append(key)
        names.append(name)
    return await _create_combined(db, user_id, keys, names, title, goal, template_id,
                                  json.loads(options) if options else None)
