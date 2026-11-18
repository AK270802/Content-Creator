from celery import Celery
from app.config import settings

celery_app = Celery(
    "editor",
    broker=settings.redis_url,
    backend=settings.redis_url,
    include=["app.tasks.video_pipeline", "app.tasks.render_pipeline"],
)
celery_app.conf.task_serializer = "json"
celery_app.conf.result_serializer = "json"
celery_app.conf.accept_content = ["json"]
celery_app.conf.timezone = "UTC"
celery_app.conf.enable_utc = True
celery_app.conf.task_track_started = True
celery_app.conf.task_acks_late = True


from celery.signals import worker_ready  # noqa: E402


@worker_ready.connect
def _recover_interrupted_renders(**_):
    """Self-heal: renders cut off by a restart are marked failed and their plans unlocked."""
    from app.tasks.render_pipeline import recover_interrupted_renders
    n = recover_interrupted_renders()
    if n:
        from loguru import logger
        logger.warning(f"Marked {n} interrupted render(s) as failed after worker restart")
