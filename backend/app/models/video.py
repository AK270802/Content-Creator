import uuid
from datetime import datetime
from sqlalchemy import String, Float, ForeignKey, Enum as SAEnum, text, Text
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from app.models.enums import VideoStatus


class Base(DeclarativeBase):
    pass


class Video(Base):
    __tablename__ = "videos"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()")
    )
    user_id: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    filename: Mapped[str] = mapped_column(String(512), nullable=False)
    original_filename: Mapped[str] = mapped_column(String(512), nullable=False)
    status: Mapped[VideoStatus] = mapped_column(
        SAEnum(VideoStatus), nullable=False, default=VideoStatus.PENDING
    )
    s3_key: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    thumbnail_key: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    proxy_key: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    duration_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    file_size_bytes: Mapped[int | None] = mapped_column(nullable=True)
    error_message: Mapped[str | None] = mapped_column(String(2048), nullable=True)
    # User-facing title (defaults to the original filename in API responses)
    title: Mapped[str | None] = mapped_column(String(512), nullable=True)
    # What the video is for (tutorial, ad, podcast, vlog, short) — steers planning
    goal: Mapped[str | None] = mapped_column(String(32), nullable=True)
    # Editing template + creative options chosen at upload (or later)
    template_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    edit_options: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    # Structured footage analysis (media metadata, per-shot signals, audio
    # envelope, hook candidates). Reused by planning, render and thumbnails.
    analysis: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    # Pipeline progress: current stage key, 0-100 progress and per-stage log
    processing_stage: Mapped[str | None] = mapped_column(String(64), nullable=True)
    progress: Mapped[int | None] = mapped_column(nullable=True)
    stage_log: Mapped[list | None] = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        server_default=text("now()"), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        server_default=text("now()"), onupdate=datetime.utcnow, nullable=False
    )

    scenes: Mapped[list["Scene"]] = relationship(
        "Scene", back_populates="video", cascade="all, delete-orphan"
    )
    segments: Mapped[list["Segment"]] = relationship(
        "Segment", back_populates="video", cascade="all, delete-orphan"
    )


class Scene(Base):
    __tablename__ = "scenes"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()")
    )
    video_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("videos.id", ondelete="CASCADE"), nullable=False, index=True
    )
    scene_number: Mapped[int] = mapped_column(nullable=False)
    start_time: Mapped[float] = mapped_column(Float, nullable=False)
    end_time: Mapped[float] = mapped_column(Float, nullable=False)
    thumbnail_key: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    visual_tags: Mapped[list | None] = mapped_column(JSONB, nullable=True)
    quality_flags: Mapped[dict | None] = mapped_column(JSONB, nullable=True)

    video: Mapped["Video"] = relationship("Video", back_populates="scenes")


class Segment(Base):
    __tablename__ = "segments"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()")
    )
    video_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("videos.id", ondelete="CASCADE"), nullable=False, index=True
    )
    start_time: Mapped[float] = mapped_column(Float, nullable=False)
    end_time: Mapped[float] = mapped_column(Float, nullable=False)
    text: Mapped[str] = mapped_column(String(4096), nullable=False)
    speaker: Mapped[str | None] = mapped_column(String(255), nullable=True)
    # Word-level timings from Whisper: [{"start", "end", "text"}]
    words: Mapped[list | None] = mapped_column(JSONB, nullable=True)

    video: Mapped["Video"] = relationship("Video", back_populates="segments")

