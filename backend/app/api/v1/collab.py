"""Comments, preferences, usage, notifications, feedback, analytics summary."""


import uuid
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_db
from app.dependencies import get_current_user, get_current_user_id
from app.models.collab import Feedback, UserPreference, VideoComment
from app.models.edit_plan import EditPlan
from app.models.enums import VideoStatus
from app.models.render_job import RenderJob, RenderStatus
from app.models.video import Video

router = APIRouter(tags=["collab"])


async def _video(db: AsyncSession, video_id: uuid.UUID, user_id: str) -> Video:
    v = (await db.execute(select(Video).where(Video.id == video_id, Video.user_id == user_id))).scalar_one_or_none()
    if not v:
        raise HTTPException(status_code=404, detail="Video not found")
    return v


# ── comments ────────────────────────────────────────────────────────────────

class CommentIn(BaseModel):
    time: float = Field(..., ge=0)
    text: str = Field(..., min_length=1, max_length=2000)


class CommentPatch(BaseModel):
    text: str | None = Field(None, min_length=1, max_length=2000)
    applied: bool | None = None


class CommentOut(BaseModel):
    id: uuid.UUID
    video_id: uuid.UUID
    time: float
    text: str
    author: str
    applied: bool
    applied_plan_id: uuid.UUID | None = None
    created_at: datetime


def _c(c: VideoComment) -> CommentOut:
    return CommentOut(id=c.id, video_id=c.video_id, time=c.time_seconds, text=c.body, author=c.author_name,
                      applied=c.applied, applied_plan_id=c.applied_plan_id, created_at=c.created_at)


@router.get("/videos/{video_id}/comments", response_model=list[CommentOut])
async def list_comments(video_id: uuid.UUID, db: AsyncSession = Depends(get_db), user_id: str = Depends(get_current_user_id)):
    await _video(db, video_id, user_id)
    rows = (await db.execute(select(VideoComment).where(VideoComment.video_id == video_id)
                             .order_by(VideoComment.time_seconds))).scalars().all()
    return [_c(r) for r in rows]


@router.post("/videos/{video_id}/comments", response_model=CommentOut, status_code=status.HTTP_201_CREATED)
async def add_comment(video_id: uuid.UUID, body: CommentIn, db: AsyncSession = Depends(get_db),
                      user: dict = Depends(get_current_user)):
    uid = user.get("sub", "unknown")
    await _video(db, video_id, uid)
    c = VideoComment(video_id=video_id, user_id=uid, author_name=user.get("name") or user.get("email") or "You",
                     time_seconds=body.time, body=body.text.strip())
    db.add(c)
    await db.flush()
    await db.refresh(c)
    return _c(c)


async def _comment(db, comment_id, user_id) -> VideoComment:
    c = (await db.execute(select(VideoComment).join(Video, VideoComment.video_id == Video.id)
                          .where(VideoComment.id == comment_id, Video.user_id == user_id))).scalar_one_or_none()
    if not c:
        raise HTTPException(status_code=404, detail="Comment not found")
    return c


@router.patch("/comments/{comment_id}", response_model=CommentOut)
async def edit_comment(comment_id: uuid.UUID, body: CommentPatch, db: AsyncSession = Depends(get_db),
                       user_id: str = Depends(get_current_user_id)):
    c = await _comment(db, comment_id, user_id)
    if body.text is not None:
        c.body = body.text.strip()
    if body.applied is not None:
        c.applied = body.applied
    await db.flush()
    return _c(c)


@router.delete("/comments/{comment_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_comment(comment_id: uuid.UUID, db: AsyncSession = Depends(get_db), user_id: str = Depends(get_current_user_id)):
    await db.delete(await _comment(db, comment_id, user_id))


@router.post("/comments/{comment_id}/apply")
async def apply_comment(comment_id: uuid.UUID, db: AsyncSession = Depends(get_db), user_id: str = Depends(get_current_user_id)):
    """Send the comment to the planner as a timestamped revision; returns the new plan."""
    from app.api.v1.edit_plans import _revise_creative_sync, _plan_to_schema, _load_segments, _load_scene_map
    c = await _comment(db, comment_id, user_id)
    plan = (await db.execute(select(EditPlan).where(EditPlan.video_id == c.video_id)
                             .order_by(EditPlan.version.desc()))).scalars().first()
    if not plan or not plan.creative:
        raise HTTPException(status_code=409, detail="No creative plan to revise")
    m, s = divmod(int(c.time_seconds), 60)
    await db.commit()
    new_id, _ = await run_in_threadpool(_revise_creative_sync, c.video_id, plan.id, f"At {m}:{s:02d}: {c.body}")
    c = await _comment(db, comment_id, user_id)
    c.applied, c.applied_plan_id = True, new_id
    await db.flush()
    new_plan = await db.get(EditPlan, new_id)
    return _plan_to_schema(new_plan, await _load_segments(new_id, db), await _load_scene_map(c.video_id, db))


# ── preferences / prompts ───────────────────────────────────────────────────

PREF_KEYS = {"prompt_history": 50, "saved_prompts": 30}


class PrefsIn(BaseModel):
    prompt_history: list[str] | None = None
    saved_prompts: list[str] | None = None
    default_template_id: str | None = None
    notifications_seen_at: str | None = None


async def _prefs(db, user_id) -> UserPreference:
    p = await db.get(UserPreference, user_id)
    if not p:
        p = UserPreference(user_id=user_id, data={}, style_memory={})
        db.add(p)
        await db.flush()
    return p


def _prefs_out(p: UserPreference) -> dict:
    from app.services.creative.preferences import hints
    return {"data": p.data or {}, "style_memory": p.style_memory or {}, "style_hints": hints(p.style_memory or {})}


@router.get("/me/preferences")
async def get_prefs(db: AsyncSession = Depends(get_db), user_id: str = Depends(get_current_user_id)):
    return _prefs_out(await _prefs(db, user_id))


@router.put("/me/preferences")
async def put_prefs(body: PrefsIn, db: AsyncSession = Depends(get_db), user_id: str = Depends(get_current_user_id)):
    p = await _prefs(db, user_id)
    data = dict(p.data or {})
    for k, v in body.model_dump(exclude_none=True).items():
        data[k] = [str(x)[:2000] for x in v][: PREF_KEYS[k]] if k in PREF_KEYS else v
    p.data = data
    await db.flush()
    return _prefs_out(p)


class PromptIn(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=2000)


@router.post("/me/prompts")
async def record_prompt(body: PromptIn, db: AsyncSession = Depends(get_db), user_id: str = Depends(get_current_user_id)):
    text = body.prompt.strip()[:2000]
    if not text:
        raise HTTPException(status_code=422, detail="prompt required")
    p = await _prefs(db, user_id)
    data = dict(p.data or {})
    data["prompt_history"] = [text] + [x for x in data.get("prompt_history", []) if x != text][:49]
    p.data = data
    await db.flush()
    return _prefs_out(p)


@router.delete("/me/style-memory")
async def reset_style_memory(db: AsyncSession = Depends(get_db), user_id: str = Depends(get_current_user_id)):
    p = await _prefs(db, user_id)
    p.style_memory = {}
    await db.flush()
    return _prefs_out(p)


# ── usage / notifications ───────────────────────────────────────────────────

@router.get("/me/usage")
async def get_usage(db: AsyncSession = Depends(get_db), user_id: str = Depends(get_current_user_id)):
    from app.models.user import User
    from app.services.creative.watermark import needs_watermark
    from app.services.usage import usage_for
    out = dict(await usage_for(db, user_id))
    try:
        u = await db.get(User, uuid.UUID(str(user_id)))
    except (ValueError, TypeError):
        u = None
    plan = getattr(u, "plan", None) or "free"
    out.update({"plan": plan, "watermark": needs_watermark(plan)})
    return out


@router.get("/me/notifications")
async def notifications(db: AsyncSession = Depends(get_db), user_id: str = Depends(get_current_user_id)):
    """Processing and render outcomes from the last 14 days (derived from job state)."""
    since = datetime.utcnow() - timedelta(days=14)
    p = await db.get(UserPreference, user_id)
    seen = (p.data or {}).get("notifications_seen_at") if p else None
    items = []
    vids = (await db.execute(select(Video).where(Video.user_id == user_id, Video.updated_at >= since,
                                                 Video.status.in_([VideoStatus.READY, VideoStatus.FAILED])))).scalars().all()
    for v in vids:
        name = v.title or v.original_filename
        ok = v.status == VideoStatus.READY
        items.append({"id": f"video:{v.id}", "kind": "video_ready" if ok else "video_failed", "video_id": str(v.id),
                      "title": f"{name} is ready to edit" if ok else f"{name} failed to process",
                      "detail": None if ok else v.error_message, "at": v.updated_at.isoformat()})
    jobs = (await db.execute(select(RenderJob, Video).join(Video, RenderJob.video_id == Video.id)
                             .where(Video.user_id == user_id, RenderJob.updated_at >= since,
                                    RenderJob.status.in_([RenderStatus.COMPLETE, RenderStatus.FAILED])))).all()
    for j, v in jobs:
        ok = j.status == RenderStatus.COMPLETE
        items.append({"id": f"render:{j.id}", "kind": "render_complete" if ok else "render_failed", "video_id": str(v.id),
                      "render_job_id": str(j.id), "title": f"Render {'finished' if ok else 'failed'}: {v.title or v.original_filename}",
                      "detail": None if ok else j.error_message, "at": (j.completed_at or j.updated_at).isoformat()})
    items.sort(key=lambda x: x["at"], reverse=True)
    for it in items:
        it["unread"] = not seen or it["at"] > seen
    return {"items": items[:50], "unread": sum(1 for i in items if i["unread"])}


@router.post("/me/notifications/seen")
async def notifications_seen(db: AsyncSession = Depends(get_db), user_id: str = Depends(get_current_user_id)):
    p = await _prefs(db, user_id)
    p.data = {**(p.data or {}), "notifications_seen_at": datetime.utcnow().isoformat()}
    await db.flush()
    return {"ok": True}


# ── feedback ────────────────────────────────────────────────────────────────

class FeedbackIn(BaseModel):
    kind: str = Field("bug", pattern="^(bug|idea|other)$")
    message: str = Field(..., min_length=3, max_length=5000)
    page: str | None = Field(None, max_length=512)
    video_id: uuid.UUID | None = None
    context: dict | None = None


@router.post("/feedback", status_code=status.HTTP_201_CREATED)
async def send_feedback(body: FeedbackIn, db: AsyncSession = Depends(get_db), user_id: str = Depends(get_current_user_id)):
    f = Feedback(user_id=user_id, kind=body.kind, message=body.message, page=body.page,
                 video_id=body.video_id, context=body.context)
    db.add(f)
    await db.flush()
    return {"id": str(f.id), "ok": True}


# ── analytics summary ───────────────────────────────────────────────────────

@router.get("/analytics/summary")
async def analytics_summary(db: AsyncSession = Depends(get_db), user_id: str = Depends(get_current_user_id)):
    vids = (await db.execute(select(Video).where(Video.user_id == user_id))).scalars().all()
    by_status: dict[str, int] = {}
    proc_times, templates, content = [], {}, {}
    for v in vids:
        by_status[v.status.value] = by_status.get(v.status.value, 0) + 1
        log = v.stage_log or []
        if v.status == VideoStatus.READY and log and log[0].get("started_at") and log[-1].get("started_at"):
            try:
                a = datetime.fromisoformat(log[0]["started_at"])
                b = datetime.fromisoformat(log[-1]["started_at"])
                proc_times.append((b - a).total_seconds())
            except ValueError:
                pass
        ct = (v.analysis or {}).get("content_type")
        if ct:
            content[ct] = content.get(ct, 0) + 1
    plans = (await db.execute(select(EditPlan).join(Video, EditPlan.video_id == Video.id)
                              .where(Video.user_id == user_id))).scalars().all()
    for p in plans:
        if p.template_id:
            templates[p.template_id] = templates.get(p.template_id, 0) + 1
    jobs = (await db.execute(select(RenderJob).join(Video, RenderJob.video_id == Video.id)
                             .where(Video.user_id == user_id))).scalars().all()
    done = [j for j in jobs if j.status == RenderStatus.COMPLETE]
    failed = [j for j in jobs if j.status == RenderStatus.FAILED]
    rtimes = [(j.completed_at - j.started_at).total_seconds() for j in done if j.completed_at and j.started_at]
    avg = lambda xs: round(sum(xs) / len(xs), 1) if xs else None  # noqa: E731
    today = datetime.utcnow().date()
    per_day = {(today - timedelta(days=k)).isoformat(): 0 for k in range(13, -1, -1)}
    for v in vids:
        d = v.created_at.date().isoformat()
        if d in per_day:
            per_day[d] += 1
    return {
        "uploads_by_day": [{"date": d, "count": c} for d, c in per_day.items()],
        "videos": {"total": len(vids), "by_status": by_status,
                   "minutes_uploaded": round(sum(v.duration_seconds or 0 for v in vids) / 60, 1),
                   "avg_processing_seconds": avg(proc_times), "content_types": content},
        "plans": {"total": len(plans), "revisions": sum(1 for p in plans if p.revision_instruction),
                  "ai_generated": sum(1 for p in plans if p.llm_generated), "templates": templates},
        "renders": {"total": len(jobs), "completed": len(done), "failed": len(failed),
                    "success_rate": round(len(done) / max(1, len(done) + len(failed)), 3),
                    "avg_render_seconds": avg(rtimes),
                    "minutes_rendered": round(sum(float(((j.report or {}).get("render") or {}).get("duration") or 0) for j in done) / 60, 1)},
    }
