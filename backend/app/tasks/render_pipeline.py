import os
import time
import uuid
import tempfile
from datetime import datetime, timezone
from loguru import logger

from app.worker import celery_app
from app.models.render_job import RenderStatus


def _get_db_sync():
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from app.config import settings
    sync_url = settings.database_url.replace("postgresql+asyncpg://", "postgresql+psycopg2://")
    engine = create_engine(sync_url, pool_pre_ping=True)
    return sessionmaker(bind=engine)()


class _Cancelled(Exception):
    pass


@celery_app.task(
    bind=True,
    max_retries=2,
    default_retry_delay=60,
    name="tasks.render_video",
)
def render_video(self, render_job_id: str) -> dict:
    """
    Render an approved plan. Plans with creative data go through the creative
    engine (template-driven clips, transitions, music, SFX, captions,
    validation); legacy plans use the original renderer. The job is only
    COMPLETE once the output passed validation and was uploaded.
    """
    session = _get_db_sync()
    job_uuid = uuid.UUID(render_job_id)
    who = "unknown"

    try:
        from app.models.render_job import RenderJob
        from app.models.edit_plan import EditPlan, EditPlanSegment, EditSegmentAction, EditPlanStatus
        from app.models.video import Video, Scene
        from app.services.storage import storage_service
        from app.config import settings

        job = session.query(RenderJob).filter(RenderJob.id == job_uuid).first()
        if not job:
            logger.error(f"RenderJob {render_job_id} not found")
            return {"status": "not_found"}
        if job.status in (RenderStatus.COMPLETE, RenderStatus.CANCELLED):
            return {"status": job.status.value}  # idempotent re-delivery
        if job.status == RenderStatus.FAILED and (job.error_message or "").startswith(INTERRUPTED_MSG[:30]):
            return {"status": "failed"}  # interrupted by a restart: the user retries it explicitly
        if job.cancel_requested:
            job.status = RenderStatus.CANCELLED
            job.completed_at = datetime.now(timezone.utc)
            session.commit()
            return {"status": "cancelled"}

        job.status = RenderStatus.PROCESSING
        job.started_at = job.started_at or datetime.now(timezone.utc)
        job.stage, job.progress, job.error_message = "starting", 1, None
        session.commit()

        plan = session.query(EditPlan).filter(EditPlan.id == job.edit_plan_id).first()
        if not plan:
            raise ValueError(f"EditPlan {job.edit_plan_id} not found")
        video = session.query(Video).filter(Video.id == job.video_id).first()
        if not video:
            raise ValueError(f"Video {job.video_id} not found")
        plan.status = EditPlanStatus.RENDERING
        session.commit()
        who = _owner_label(session, video)
        logger.info(f"Render start: job={render_job_id} video={video.id} user={who} preset={job.preset_id}")

        last = {"t": 0.0}

        def progress(stage: str, pct: int) -> None:
            job.stage, job.progress = stage, max(job.progress or 0, min(99, pct))
            if time.time() - last["t"] > 1.5:
                session.commit()
                last["t"] = time.time()

        def cancelled() -> bool:
            session.refresh(job, attribute_names=["cancel_requested"])
            return bool(job.cancel_requested)

        output_key = f"{settings.render_output_prefix}/{job.video_id}/{render_job_id}.mp4"
        report: dict = {}
        with tempfile.TemporaryDirectory() as tmpdir:
            if plan.creative:
                from app.services.creative.orchestrator import render_creative_job
                from app.services.creative.engine import RenderCancelled
                try:
                    out_path, report = render_creative_job(session, job, plan, video, tmpdir, progress, cancelled)
                except RenderCancelled:
                    raise _Cancelled()
            else:
                out_path = _render_legacy(session, job, plan, video, tmpdir)
            if cancelled():
                raise _Cancelled()
            progress("uploading", 98)
            storage_service.upload_file(output_key, out_path, content_type="video/mp4")

        job.status = RenderStatus.COMPLETE
        job.output_key = output_key
        job.stage, job.progress = "complete", 100
        job.report = report or None
        job.completed_at = datetime.now(timezone.utc)
        plan.status = EditPlanStatus.COMPLETE
        session.commit()
        logger.info(f"Render complete: job={render_job_id} user={who} key={output_key}")
        _notify(session, job_uuid, ok=True)
        return {"status": "complete", "output_key": output_key}

    except _Cancelled:
        session.rollback()
        _finish(session, job_uuid, RenderStatus.CANCELLED, "Cancelled by user", draft=True)
        logger.info(f"Render cancelled: job={render_job_id} user={who}")
        return {"status": "cancelled"}
    except Exception as exc:
        logger.exception(f"Render failed job={render_job_id} user={who}: {exc}")
        session.rollback()
        # Validation failures and bad plans are deterministic — retrying won't help
        from app.services.creative.engine import RenderFailed
        deterministic = isinstance(exc, (ValueError, RenderFailed)) or "validation" in str(exc).lower()
        will_retry = not deterministic and self.request.retries < self.max_retries
        _finish(session, job_uuid, RenderStatus.PENDING if will_retry else RenderStatus.FAILED, str(exc), draft=not will_retry)
        if will_retry:
            raise self.retry(exc=exc, countdown=60 * (2 ** self.request.retries))
        _notify(session, job_uuid, ok=False, error=str(exc))
        return {"status": "failed", "error": str(exc)[:500]}
    finally:
        session.close()


INTERRUPTED_MSG = "Interrupted by a server restart — press Retry to render it again."


def _owner(session, video):
    from app.models.user import User
    try:
        return session.get(User, uuid.UUID(str(video.user_id)))
    except (ValueError, TypeError):
        return None


def _owner_label(session, video) -> str:
    """'email (user-id)' for logs — who started this export."""
    u = _owner(session, video)
    return f"{u.email} ({u.id})" if u else f"user-id {video.user_id}"


def _notify(session, job_uuid, ok: bool, error: str | None = None) -> None:
    """Email the owner when their render finishes or fails (in-app alerts come from /me/notifications)."""
    try:
        import asyncio
        from app.models.render_job import RenderJob
        from app.models.video import Video
        from app.services import email_templates
        from app.services.auth_service import _frontend_url, _send_template

        job = session.query(RenderJob).filter(RenderJob.id == job_uuid).first()
        video = session.query(Video).filter(Video.id == job.video_id).first() if job else None
        owner = _owner(session, video) if video else None
        if not (job and video and owner and owner.email):
            return
        base = _frontend_url()
        url = f"{base}/videos/{video.id}/render?job={job.id}"
        title = video.title or video.original_filename or "Your video"
        asyncio.run(_send_template(owner.email, email_templates.render_finished(title, ok, url, base, error)))
        logger.info(f"Render notification sent: job={job_uuid} to={owner.email} ok={ok}")
    except Exception as exc:  # never fail a render because of email
        logger.warning(f"Render notification failed for job={job_uuid}: {exc}")


def recover_interrupted_renders() -> int:
    """
    Called when the worker starts. Any render still marked PROCESSING was cut
    off by a restart (this worker is the only one rendering), so mark it
    failed with a clear message and unlock its plan for Retry / a new export.
    """
    from app.models.render_job import RenderJob
    from app.models.edit_plan import EditPlan, EditPlanStatus
    session = _get_db_sync()
    try:
        jobs = session.query(RenderJob).filter(RenderJob.status == RenderStatus.PROCESSING).all()
        for j in jobs:
            j.status = RenderStatus.FAILED
            j.error_message = INTERRUPTED_MSG
            j.stage = "interrupted"
            j.completed_at = datetime.now(timezone.utc)
            plan = session.query(EditPlan).filter(EditPlan.id == j.edit_plan_id).first()
            if plan and plan.status in (EditPlanStatus.RENDERING, EditPlanStatus.APPROVED):
                plan.status = EditPlanStatus.FAILED
            logger.warning(f"Render interrupted by restart: job={j.id} video={j.video_id}")
        session.commit()
        return len(jobs)
    except Exception as exc:
        session.rollback()
        logger.warning(f"Could not recover interrupted renders: {exc}")
        return 0
    finally:
        session.close()


def _finish(session, job_uuid, status, message: str, draft: bool) -> None:
    from app.models.render_job import RenderJob
    from app.models.edit_plan import EditPlan, EditPlanStatus
    try:
        j = session.query(RenderJob).filter(RenderJob.id == job_uuid).first()
        if not j:
            return
        j.status = status
        j.error_message = message[:2048] if status != RenderStatus.PENDING else f"Retrying after error: {message[:1900]}"
        j.stage = status.value
        if status != RenderStatus.PENDING:
            j.completed_at = datetime.now(timezone.utc)
        plan = session.query(EditPlan).filter(EditPlan.id == j.edit_plan_id).first()
        if plan and draft:
            # Let the user fix and re-approve the plan after a failure / cancel
            plan.status = EditPlanStatus.DRAFT if status == RenderStatus.CANCELLED else EditPlanStatus.FAILED
        session.commit()
    except Exception as e:  # pragma: no cover
        logger.warning(f"Could not record render outcome: {e}")


def _render_legacy(session, job, plan, video, tmpdir: str) -> str:
    """Original scene-level renderer for plans created before the creative engine."""
    from app.models.edit_plan import EditPlanSegment, EditSegmentAction
    from app.models.video import Scene
    from app.services.storage import storage_service
    from app.services.render import render_service

    kept_segs = (session.query(EditPlanSegment)
                 .filter(EditPlanSegment.edit_plan_id == plan.id, EditPlanSegment.action == EditSegmentAction.KEEP)
                 .order_by(EditPlanSegment.order).all())
    if not kept_segs:
        raise ValueError("Edit plan has no kept segments to render")
    segments_data = []
    for ps in kept_segs:
        scene = session.query(Scene).filter(Scene.id == ps.scene_id).first()
        if scene:
            start = ps.start_ts if ps.start_ts is not None else scene.start_time
            end = ps.end_ts if ps.end_ts is not None else scene.end_time
            segments_data.append({
                "start_time": max(scene.start_time, min(start, scene.end_time)),
                "end_time": max(scene.start_time, min(end, scene.end_time)),
                "caption": ps.caption or "", "text_overlay": ps.text_overlay or "",
                "brightness": ps.brightness if ps.brightness is not None else 1.0,
                "contrast": ps.contrast if ps.contrast is not None else 1.0,
                "saturation": ps.saturation if ps.saturation is not None else 1.0,
                "fade_in": ps.fade_in or 0.0, "fade_out": ps.fade_out or 0.0, "effect": ps.effect or "none",
            })
    video_path = os.path.join(tmpdir, os.path.basename(video.filename))
    storage_service.download_to_file(video.s3_key, video_path)
    output_path = os.path.join(tmpdir, f"rendered_{job.id}.mp4")
    logo_path = None
    if job.brand_kit_id:
        from app.models.brand_kit import BrandKit
        kit = session.query(BrandKit).filter(BrandKit.id == job.brand_kit_id, BrandKit.user_id == video.user_id).first()
        if kit and kit.logo_key:
            logo_path = os.path.join(tmpdir, "logo.png")
            try:
                storage_service.download_to_file(kit.logo_key, logo_path)
            except Exception as logo_exc:
                logger.warning(f"Brand logo download failed: {logo_exc}")
                logo_path = None
    opts = job.options or {}
    render_service.render(
        video_path, segments_data, output_path, preset_id=job.preset_id, aspect_ratio=job.aspect_ratio,
        burn_captions=bool(job.burn_captions) if job.burn_captions is not None else True,
        prefer_faces=bool(opts.get("prefer_faces", True)), logo_path=logo_path,
    )
    return output_path
