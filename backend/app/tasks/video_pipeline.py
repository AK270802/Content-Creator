import os
import uuid
import tempfile
from datetime import datetime, timezone

from loguru import logger

from app.worker import celery_app
from app.models.enums import VideoStatus

# Stage keys (shown to the frontend) and their progress floor
STAGES = [
    ("queued", 0), ("downloading", 3), ("probing", 6), ("detecting_scenes", 10), ("timeline_events", 18),
    ("tagging_scenes", 26), ("scene_thumbnails", 34), ("proxy", 40), ("extracting_audio", 46),
    ("transcribing", 52), ("embedding", 62), ("analysing", 68), ("planning", 78), ("music", 86),
    ("thumbnails", 92), ("ready", 100),
]
_STAGE_PCT = dict(STAGES)


def _get_db_sync():
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from app.config import settings
    sync_url = settings.database_url.replace("postgresql+asyncpg://", "postgresql+psycopg2://")
    engine = create_engine(sync_url, pool_pre_ping=True)
    Session = sessionmaker(bind=engine)
    return Session()


def _stage(session, video, key: str, note: str | None = None, status: str = "running") -> None:
    """Persist stage + progress so GET /videos/{id}/progress reflects real worker state."""
    video.processing_stage = key
    video.progress = _STAGE_PCT.get(key, video.progress or 0)
    log = list(video.stage_log or [])
    now = datetime.now(timezone.utc).isoformat()
    if log and log[-1].get("status") == "running":
        log[-1]["status"] = "done"
        log[-1]["finished_at"] = now
    log.append({"stage": key, "status": status, "started_at": now, **({"note": note} if note else {})})
    video.stage_log = log[-40:]
    session.commit()


def _note(session, video, note: str) -> None:
    log = list(video.stage_log or [])
    if log:
        log[-1] = {**log[-1], "note": note}
        video.stage_log = log
        session.commit()


def _reset_derived(session, video_uuid) -> None:
    """Make (re)processing idempotent: drop rows derived from a previous attempt."""
    from app.models.video import Scene, Segment
    from app.models.timeline import TimelineEvent
    from app.models.edit_plan import EditPlan
    from app.models.brand_kit import GeneratedThumbnail

    for model in (EditPlan, TimelineEvent, Segment, Scene, GeneratedThumbnail):
        session.query(model).filter(model.video_id == video_uuid).delete(synchronize_session=False)
    session.commit()


@celery_app.task(bind=True, max_retries=3, default_retry_delay=30, name="tasks.process_video")
def process_video(self, video_id: str) -> dict:
    """
    Ingest pipeline:
      download → probe → scenes → events → vision tags → scene thumbs → proxy
      → audio → transcript (+word timings) → embed → analysis → creative plan
      → music choice → designed thumbnails → READY (→ optional auto render)
    """
    logger.info(f"Pipeline start: video={video_id}")
    session = _get_db_sync()
    vid = uuid.UUID(video_id)

    try:
        from app.models.video import Video, Scene, Segment
        from app.services.storage import storage_service
        from app.services.scene import scene_service
        from app.services.vision import vision_service
        from app.services.transcription import transcription_service
        from app.services.embedding import embedding_service

        video = session.query(Video).filter(Video.id == vid).first()
        if not video:
            logger.error(f"Video {video_id} not found in DB")
            return {"status": "not_found"}

        _reset_derived(session, vid)
        video.status = VideoStatus.PROCESSING
        video.error_message = None
        video.stage_log = []
        session.commit()

        with tempfile.TemporaryDirectory() as tmpdir:
            video_path = os.path.join(tmpdir, os.path.basename(video.filename))
            audio_path = os.path.join(tmpdir, "audio.wav")

            _stage(session, video, "downloading")
            storage_service.download_to_file(video.s3_key, video_path)

            _stage(session, video, "probing")
            from app.services.creative.media_probe import probe
            media = probe(video_path)
            if not media.has_video:
                raise ValueError("The file has no video track")
            video.duration_seconds = media.duration or video.duration_seconds
            session.commit()

            _stage(session, video, "detecting_scenes")
            for sd in scene_service.detect_scenes(video_path):
                session.add(Scene(video_id=vid, scene_number=sd["scene_number"],
                                  start_time=sd["start_time"], end_time=sd["end_time"]))
            session.commit()
            scene_objs = session.query(Scene).filter(Scene.video_id == vid).order_by(Scene.scene_number).all()

            _stage(session, video, "timeline_events")
            timeline_events = []
            try:
                from app.services.event_timeline import event_timeline_service
                from app.models.timeline import TimelineEvent
                scene_boundaries = [sc.start_time for sc in scene_objs]
                if scene_objs:
                    scene_boundaries.append(scene_objs[-1].end_time)
                video_duration = video.duration_seconds or (scene_objs[-1].end_time if scene_objs else 0.0)
                for ev in event_timeline_service.extract_timeline(video_path, video_duration, scene_boundaries):
                    te = TimelineEvent(video_id=vid, chunk_id=ev["chunk_id"], start_ts=ev["start_ts"],
                                       end_ts=ev["end_ts"], description=ev["description"], tags=ev["tags"],
                                       confidence=ev["confidence"])
                    session.add(te)
                    timeline_events.append(te)
                session.commit()
            except Exception as exc:
                logger.warning(f"Timeline extraction failed (non-fatal) for {video_id}: {exc}")
                _note(session, video, "Event timeline unavailable (vision model not reachable)")

            _stage(session, video, "tagging_scenes")
            for sc in scene_objs:
                tags = vision_service.tag_scene(video_path, sc.start_time, sc.end_time)
                sc.description = tags["description"]
                sc.visual_tags = tags["visual_tags"]
                sc.quality_flags = tags["quality_flags"]
            session.commit()

            _stage(session, video, "scene_thumbnails")
            try:
                from app.services.thumbnails import thumbnail_service
                for sc in scene_objs:
                    try:
                        sc.thumbnail_key = thumbnail_service.generate_scene_thumbnail(
                            video_path, video_id, str(sc.id), sc.start_time, sc.end_time).key
                    except Exception as thumb_exc:
                        logger.warning(f"Scene thumbnail failed for {sc.id}: {thumb_exc}")
                video.thumbnail_key = thumbnail_service.generate_video_poster(
                    video_path, video_id, video.duration_seconds).key
                session.commit()
            except Exception as exc:
                logger.warning(f"Scene thumbnails failed (non-fatal) for {video_id}: {exc}")

            _stage(session, video, "proxy")
            try:
                from app.config import settings as _settings
                if _settings.proxy_enabled:
                    from app.services.proxy import generate_proxy
                    video.proxy_key = generate_proxy(video_path, video_id, height=_settings.proxy_height)
                    session.commit()
            except Exception as exc:
                logger.warning(f"Proxy generation failed (non-fatal) for {video_id}: {exc}")

            _stage(session, video, "extracting_audio")
            transcript: list[dict] = []
            has_audio = media.has_audio
            if has_audio:
                import subprocess
                from app.config import settings as _s
                res = subprocess.run(
                    [_s.ffmpeg_bin, "-y", "-v", "error", "-i", video_path, "-vn", "-acodec", "pcm_s16le",
                     "-ar", "16000", "-ac", "1", audio_path],
                    capture_output=True, text=True, timeout=1800,
                )
                if res.returncode != 0:
                    logger.warning(f"Audio extraction failed (non-fatal) for {video_id}: {res.stderr[-800:]}")
                    has_audio = False
            else:
                _note(session, video, "No audio track — transcription skipped")

            _stage(session, video, "transcribing")
            if has_audio:
                transcript = transcription_service.transcribe(audio_path)
            for seg_data in transcript:
                session.add(Segment(video_id=vid, start_time=seg_data["start"], end_time=seg_data["end"],
                                    text=seg_data["text"][:4096], words=seg_data.get("words")))
            session.commit()

            _stage(session, video, "embedding")
            if transcript:
                try:
                    embedding_service.upsert_segments(video_id, transcript)
                except Exception as exc:
                    logger.warning(f"Embedding failed (non-fatal) for {video_id}: {exc}")

            # ── creative engine ─────────────────────────────────────────────
            from app.services.creative import orchestrator as orch
            from app.services.creative.analysis import analyze_video

            _stage(session, video, "analysing")
            analysis = analyze_video(video_path, orch.scene_dicts(scene_objs), transcript, media.to_dict())
            video.analysis = analysis
            session.commit()

            _stage(session, video, "planning")
            plan_row, creative = None, None
            try:
                plan_row, creative = orch.build_initial_plan(session, video, analysis, orch.transcript_dicts(session, vid))
                _note(session, video, f"{creative.template_name}: {len(creative.timeline)} moments, "
                                      f"{creative.total_duration():.0f}s ({creative.planner})")
            except Exception as exc:
                session.rollback()
                logger.exception(f"Creative planning failed for {video_id}; using legacy planner: {exc}")
                _note(session, video, "Creative planner failed — basic plan generated instead")
                seg_objs = session.query(Segment).filter(Segment.video_id == vid).all()
                _run_edit_planning(session, video_id, scene_objs, [s.__dict__ for s in seg_objs], timeline_events)

            _stage(session, video, "music")
            if creative:
                _note(session, video, f"Music: {creative.music.choice.status} — {creative.music.choice.reason[:160]}")

            want_thumbs = orch.options_for(video).get("generate_thumbnails", True) is not False
            _stage(session, video, "thumbnails",
                   note=None if want_thumbs else "Skipped — thumbnails turned off at upload")
            if creative and want_thumbs:
                try:
                    orch.design_thumbnails(session, video, creative, video_path, tmpdir)
                except Exception as exc:
                    session.rollback()
                    logger.warning(f"Designed thumbnails failed (non-fatal) for {video_id}: {exc}")
                    _note(session, video, "Thumbnail design failed — scene thumbnails only")

        video.status = VideoStatus.READY
        _stage(session, video, "ready", status="done")
        logger.info(f"Pipeline complete: video={video_id}")

        from app.config import settings as _cfg
        opts = orch.options_for(video)
        auto = opts.get("auto_render")
        if (auto if auto is not None else _cfg.auto_render_default) and plan_row is not None:
            _queue_auto_render(session, video, plan_row, opts)
        return {"status": "ready", "video_id": video_id}

    except Exception as exc:
        logger.error(f"Pipeline failed video={video_id}: {exc}")
        try:
            session.rollback()
            from app.models.video import Video
            v = session.query(Video).filter(Video.id == vid).first()
            if v:
                v.status = VideoStatus.FAILED
                v.error_message = str(exc)[:2048]
                log = list(v.stage_log or [])
                if log:
                    log[-1] = {**log[-1], "status": "failed", "error": str(exc)[:500]}
                v.stage_log = log
                session.commit()
        except Exception:
            pass
        raise self.retry(exc=exc)
    finally:
        session.close()


def _queue_auto_render(session, video, plan_row, opts: dict) -> None:
    from app.models.edit_plan import EditPlanStatus
    from app.models.render_job import RenderJob, RenderStatus
    from app.services.creative.planner import ASPECT_SIZES

    aspect = opts.get("aspect_ratio")
    preset = {"9:16": "youtube_shorts", "1:1": "instagram_feed", "4:5": "instagram_portrait"}.get(aspect or "", "youtube_1080p")
    plan_row.status = EditPlanStatus.APPROVED
    job = RenderJob(edit_plan_id=plan_row.id, video_id=video.id, status=RenderStatus.PENDING, preset_id=preset,
                    aspect_ratio=aspect if aspect in ASPECT_SIZES else None,
                    burn_captions=opts.get("captions", True) is not False, options={"auto": True})
    session.add(job)
    session.commit()
    from app.tasks.render_pipeline import render_video
    render_video.delay(str(job.id))
    logger.info(f"Auto render queued: job={job.id} video={video.id}")


def _run_edit_planning(session, video_id: str, scene_objs, segment_data: list[dict], timeline_events=None) -> None:
    """Legacy scene-level plan (fallback when the creative planner fails)."""
    from app.models.edit_plan import EditPlan, EditPlanSegment
    from app.services.planning import planning_service, PlanningError
    from app.models.video import Segment

    seg_objs = session.query(Segment).filter(Segment.video_id == uuid.UUID(video_id)).all()
    try:
        plan_data = planning_service.generate_plan(str(video_id), scene_objs, seg_objs, timeline_events or [])
        edit_plan = EditPlan(video_id=uuid.UUID(video_id), llm_generated=bool(planning_service._last_llm_used))
        session.add(edit_plan)
        session.flush()
        for seg in plan_data.segments:
            session.add(EditPlanSegment(edit_plan_id=edit_plan.id, scene_id=seg.scene_id, action=seg.action,
                                        reason=seg.reason, caption=seg.caption, order=seg.order))
        session.commit()
        logger.info(f"EditPlan {edit_plan.id} created for video {video_id}")
    except PlanningError as e:
        logger.error(f"Planning failed for video {video_id}: {e} — video still marked READY")
    except Exception as e:
        logger.error(f"Unexpected planning error for video {video_id}: {e}")


@celery_app.task(bind=True, max_retries=1, name="tasks.generate_thumbnails")
def generate_thumbnails(self, video_id: str, plan_id: str | None, concepts: list[dict], fmt: str = "youtube") -> dict:
    """Designed thumbnails on demand (regenerate / edit headline / new direction)."""
    session = _get_db_sync()
    try:
        from app.models.video import Video
        from app.models.edit_plan import EditPlan
        from app.services.storage import storage_service
        from app.services.creative import orchestrator as orch

        video = session.get(Video, uuid.UUID(video_id))
        q = session.query(EditPlan).filter(EditPlan.video_id == video.id)
        row = q.filter(EditPlan.id == uuid.UUID(plan_id)).first() if plan_id else q.order_by(EditPlan.version.desc()).first()
        plan = orch.load_plan(row) if row else None
        if plan is None:
            return {"status": "no_plan"}
        with tempfile.TemporaryDirectory() as tmpdir:
            src = os.path.join(tmpdir, os.path.basename(video.filename))
            storage_service.download_to_file(video.s3_key, src)
            rows = orch.design_thumbnails(session, video, plan, src, tmpdir, concepts=concepts, fmt=fmt)
        return {"status": "ok", "ids": [str(r.id) for r in rows]}
    finally:
        session.close()


@celery_app.task(bind=True, max_retries=1, name="tasks.combine_videos")
def combine_videos(self, video_id: str, source_keys: list[str]) -> dict:
    """Join several uploaded clips into this video's source, then run the normal pipeline."""
    session = _get_db_sync()
    vid = uuid.UUID(video_id)
    try:
        from app.models.video import Video
        from app.services.storage import storage_service
        from app.services.creative.combine import combine_files

        video = session.get(Video, vid)
        video.status = VideoStatus.PROCESSING
        video.stage_log = []
        _stage(session, video, "downloading", note=f"Combining {len(source_keys)} clips")
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = []
            for k, key in enumerate(source_keys):
                p = os.path.join(tmpdir, f"src_{k:02d}{os.path.splitext(key)[1] or '.mp4'}")
                storage_service.download_to_file(key, p)
                paths.append(p)
            out = os.path.join(tmpdir, "combined.mp4")
            info = combine_files(paths, out, tmpdir)
            key = f"videos/{video.user_id}/{video_id}/combined.mp4"
            storage_service.upload_file(key, out, content_type="video/mp4")
        video.s3_key, video.filename = key, "combined.mp4"
        video.duration_seconds = info["duration"]
        video.edit_options = {**(video.edit_options or {}), "combined_parts": info["parts"]}
        session.commit()
    except Exception as exc:
        session.rollback()
        v = session.get(Video, vid)
        if v:
            v.status = VideoStatus.FAILED
            v.error_message = f"Combining clips failed: {exc}"[:2048]
            session.commit()
        logger.error(f"Combine failed for {video_id}: {exc}")
        return {"status": "failed"}
    finally:
        session.close()
    process_video.delay(video_id)
    return {"status": "combined", "video_id": video_id}
