"""
Idempotent column additions for migration 013 (creative editing engine).

`create_all` creates missing tables but never alters existing ones, and the
compose deployment does not run Alembic on start. These statements are used
both by the Alembic revision and at API startup so an existing UAT database
picks up the new columns either way. Every statement is safe to re-run.
"""

PATCHES_013: list[str] = [
    # videos
    "ALTER TABLE videos ADD COLUMN IF NOT EXISTS title VARCHAR(512)",
    "ALTER TABLE videos ADD COLUMN IF NOT EXISTS goal VARCHAR(32)",
    "ALTER TABLE videos ADD COLUMN IF NOT EXISTS template_id VARCHAR(64)",
    "ALTER TABLE videos ADD COLUMN IF NOT EXISTS edit_options JSONB",
    "ALTER TABLE videos ADD COLUMN IF NOT EXISTS analysis JSONB",
    "ALTER TABLE videos ADD COLUMN IF NOT EXISTS processing_stage VARCHAR(64)",
    "ALTER TABLE videos ADD COLUMN IF NOT EXISTS progress INTEGER",
    "ALTER TABLE videos ADD COLUMN IF NOT EXISTS stage_log JSONB",
    # transcript word timings
    "ALTER TABLE segments ADD COLUMN IF NOT EXISTS words JSONB",
    # edit plans
    "ALTER TABLE edit_plans ADD COLUMN IF NOT EXISTS template_id VARCHAR(64)",
    "ALTER TABLE edit_plans ADD COLUMN IF NOT EXISTS creative JSONB",
    "ALTER TABLE edit_plans ADD COLUMN IF NOT EXISTS ai_decisions JSONB",
    "ALTER TABLE edit_plan_segments ADD COLUMN IF NOT EXISTS confidence DOUBLE PRECISION",
    "ALTER TABLE edit_plan_segments ADD COLUMN IF NOT EXISTS category VARCHAR(32)",
    # subscription plan: free (watermarked exports) | pro | business | enterprise
    "ALTER TABLE users ADD COLUMN IF NOT EXISTS plan VARCHAR(16) NOT NULL DEFAULT 'free'",
    # editor: mute a clip's original audio (track/clip mute)
    "ALTER TABLE edit_plan_segments ADD COLUMN IF NOT EXISTS muted BOOLEAN",
    # editor: clip volume for the original audio (1.0 = unchanged, 0-2)
    "ALTER TABLE edit_plan_segments ADD COLUMN IF NOT EXISTS volume DOUBLE PRECISION",
    # render jobs
    "ALTER TABLE render_jobs ADD COLUMN IF NOT EXISTS stage VARCHAR(64)",
    "ALTER TABLE render_jobs ADD COLUMN IF NOT EXISTS progress INTEGER",
    "ALTER TABLE render_jobs ADD COLUMN IF NOT EXISTS cancel_requested BOOLEAN NOT NULL DEFAULT false",
    "ALTER TABLE render_jobs ADD COLUMN IF NOT EXISTS report JSONB",
    # SQLAlchemy stores enum *names*; Postgres needs the new label added explicitly
    "ALTER TYPE renderstatus ADD VALUE IF NOT EXISTS 'CANCELLED'",
]
