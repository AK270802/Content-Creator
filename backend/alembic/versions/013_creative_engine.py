"""Creative editing engine: analysis, creative plans, comments, preferences,
feedback, music catalogue, render progress/cancel.

Revision ID: 013
Revises: 012
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import UUID, JSONB

from app.db.schema_patches import PATCHES_013

revision = "013"
down_revision = "012"
branch_labels = None
depends_on = None


def upgrade() -> None:
    for stmt in PATCHES_013:
        if stmt.startswith("ALTER TYPE"):
            with op.get_context().autocommit_block():
                op.execute(stmt)
        else:
            op.execute(stmt)

    op.create_table(
        "video_comments",
        sa.Column("id", UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("video_id", UUID(as_uuid=True), sa.ForeignKey("videos.id", ondelete="CASCADE"), nullable=False, index=True),
        sa.Column("user_id", sa.String(255), nullable=False, index=True),
        sa.Column("author_name", sa.String(255), nullable=False),
        sa.Column("time_seconds", sa.Float(), nullable=False),
        sa.Column("body", sa.Text(), nullable=False),
        sa.Column("applied", sa.Boolean(), nullable=False, server_default="false"),
        sa.Column("applied_plan_id", UUID(as_uuid=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        if_not_exists=True,
    )
    op.create_table(
        "user_preferences",
        sa.Column("user_id", sa.String(255), primary_key=True),
        sa.Column("data", JSONB, nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("style_memory", JSONB, nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        if_not_exists=True,
    )
    op.create_table(
        "feedback",
        sa.Column("id", UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("user_id", sa.String(255), nullable=False, index=True),
        sa.Column("kind", sa.String(32), nullable=False),
        sa.Column("message", sa.Text(), nullable=False),
        sa.Column("page", sa.String(512), nullable=True),
        sa.Column("video_id", UUID(as_uuid=True), nullable=True),
        sa.Column("context", JSONB, nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        if_not_exists=True,
    )
    op.create_table(
        "music_tracks",
        sa.Column("id", UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("kind", sa.String(16), nullable=False, server_default="music"),
        sa.Column("provider", sa.String(32), nullable=False),
        sa.Column("provider_track_id", sa.String(128), nullable=False),
        sa.Column("owner_user_id", sa.String(255), nullable=True, index=True),
        sa.Column("title", sa.String(512), nullable=False),
        sa.Column("artist", sa.String(512), nullable=True),
        sa.Column("genre", sa.String(64), nullable=True),
        sa.Column("subgenre", sa.String(64), nullable=True),
        sa.Column("moods", JSONB, nullable=True),
        sa.Column("tags", JSONB, nullable=True),
        sa.Column("energy", sa.Float(), nullable=True),
        sa.Column("bpm", sa.Float(), nullable=True),
        sa.Column("musical_key", sa.String(16), nullable=True),
        sa.Column("duration_seconds", sa.Float(), nullable=True),
        sa.Column("instrumental", sa.Boolean(), nullable=True),
        sa.Column("license_name", sa.String(128), nullable=False),
        sa.Column("license_url", sa.String(1024), nullable=True),
        sa.Column("attribution", sa.Text(), nullable=True),
        sa.Column("attribution_required", sa.Boolean(), nullable=False, server_default="true"),
        sa.Column("commercial_use", sa.Boolean(), nullable=False, server_default="false"),
        sa.Column("redistribution", sa.Boolean(), nullable=False, server_default="false"),
        sa.Column("source_url", sa.String(1024), nullable=True),
        sa.Column("audio_url", sa.String(2048), nullable=True),
        sa.Column("storage_key", sa.String(1024), nullable=True),
        sa.Column("beat_analysis", JSONB, nullable=True),
        sa.Column("status", sa.String(16), nullable=False, server_default="available"),
        sa.Column("play_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        if_not_exists=True,
    )
    op.create_index(
        "ix_music_tracks_provider_track", "music_tracks", ["provider", "provider_track_id"],
        unique=True, if_not_exists=True,
    )


def downgrade() -> None:
    op.drop_index("ix_music_tracks_provider_track", table_name="music_tracks")
    for table in ("music_tracks", "feedback", "user_preferences", "video_comments"):
        op.drop_table(table)
    for table, col in [
        ("render_jobs", "report"), ("render_jobs", "cancel_requested"), ("render_jobs", "progress"),
        ("render_jobs", "stage"), ("edit_plan_segments", "category"), ("edit_plan_segments", "confidence"),
        ("edit_plans", "ai_decisions"), ("edit_plans", "creative"), ("edit_plans", "template_id"),
        ("segments", "words"), ("videos", "stage_log"), ("videos", "progress"),
        ("videos", "processing_stage"), ("videos", "analysis"), ("videos", "edit_options"),
        ("videos", "template_id"), ("videos", "goal"), ("videos", "title"),
    ]:
        op.drop_column(table, col)
    # Postgres cannot drop an enum label; 'CANCELLED' stays on renderstatus.
