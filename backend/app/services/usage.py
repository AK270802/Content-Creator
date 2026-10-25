"""Per-user usage this month and optional quota enforcement (0 = unlimited)."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import HTTPException
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings


def _month_start() -> datetime:
    now = datetime.now(timezone.utc)
    return now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)


async def usage_for(db: AsyncSession, user_id: str) -> dict:
    from app.models.video import Video
    from app.models.render_job import RenderJob, RenderStatus
    from app.models.edit_plan import EditPlan

    start = _month_start().replace(tzinfo=None)
    uploads = await db.scalar(select(func.count()).select_from(Video).where(Video.user_id == user_id, Video.created_at >= start)) or 0
    upload_seconds = await db.scalar(
        select(func.coalesce(func.sum(Video.duration_seconds), 0.0)).where(Video.user_id == user_id, Video.created_at >= start)
    ) or 0.0
    jobs = (await db.execute(
        select(RenderJob).join(Video, RenderJob.video_id == Video.id)
        .where(Video.user_id == user_id, RenderJob.created_at >= start)
    )).scalars().all()
    done = [j for j in jobs if j.status == RenderStatus.COMPLETE]
    render_seconds = sum(float(((j.report or {}).get("render") or {}).get("duration") or 0.0) for j in done)
    today = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0, tzinfo=None)
    revisions = await db.scalar(
        select(func.count()).select_from(EditPlan).join(Video, EditPlan.video_id == Video.id)
        .where(Video.user_id == user_id, EditPlan.revision_instruction.is_not(None), EditPlan.created_at >= today)
    ) or 0
    return {
        "period_start": _month_start().isoformat(),
        "uploads": int(uploads),
        "upload_minutes": round(float(upload_seconds) / 60, 1),
        "renders": len(jobs),
        "renders_completed": len(done),
        "render_minutes": round(render_seconds / 60, 1),
        "revisions_today": int(revisions),
        "limits": {
            "uploads_per_month": settings.usage_monthly_uploads or None,
            "render_minutes_per_month": settings.usage_monthly_render_minutes or None,
            "revisions_per_day": settings.revision_daily_cap or None,
        },
    }


async def enforce_upload_quota(db: AsyncSession, user_id: str) -> None:
    if not settings.usage_monthly_uploads:
        return
    u = await usage_for(db, user_id)
    if u["uploads"] >= settings.usage_monthly_uploads:
        raise HTTPException(status_code=429, detail=f"Monthly upload limit of {settings.usage_monthly_uploads} reached.")


async def enforce_render_quota(db: AsyncSession, user_id: str) -> None:
    if not settings.usage_monthly_render_minutes:
        return
    u = await usage_for(db, user_id)
    if u["render_minutes"] >= settings.usage_monthly_render_minutes:
        raise HTTPException(status_code=429, detail=f"Monthly render limit of {settings.usage_monthly_render_minutes} minutes reached.")
