from loguru import logger
from sqlalchemy import text

from app.models.video import Base
from app.db.session import engine
from app.db.schema_patches import PATCHES_013

# Register every model on Base.metadata before create_all
import app.models.edit_plan  # noqa: F401
import app.models.render_job  # noqa: F401
import app.models.timeline  # noqa: F401
import app.models.brand_kit  # noqa: F401
import app.models.localization  # noqa: F401
import app.models.user  # noqa: F401
import app.models.collab  # noqa: F401


async def create_tables() -> None:
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    # ALTER TYPE ... ADD VALUE cannot run inside a transaction block on older
    # Postgres, so each patch runs in autocommit mode on its own.
    async with engine.connect() as conn:
        conn = await conn.execution_options(isolation_level="AUTOCOMMIT")
        for stmt in PATCHES_013:
            try:
                await conn.execute(text(stmt))
            except Exception as exc:  # pragma: no cover - depends on live DB
                logger.warning(f"Schema patch skipped ({stmt[:60]}): {exc}")
