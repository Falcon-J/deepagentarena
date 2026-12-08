from __future__ import annotations

import asyncio
import logging

from app.config import get_settings
from app.database import Database
from app.orchestrator import ArenaOrchestrator
from app.repository import RunRepository


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("agentarena.worker")


async def run_worker() -> None:
    settings = get_settings()
    database = Database(settings)
    await database.create_schema()
    repository = RunRepository(database.sessions)
    analyst = None
    if settings.analyst_enabled:
        from app.analyst.client import ClaudeAnalyst

        analyst = ClaudeAnalyst(model=settings.analyst_model, effort=settings.analyst_effort)
        logger.info("analyst_enabled model=%s effort=%s", settings.analyst_model, settings.analyst_effort)
    orchestrator = ArenaOrchestrator(repository, settings, analyst=analyst)
    logger.info("worker_started")
    try:
        while True:
            run_id = await repository.claim_next_run()
            if run_id is None:
                await asyncio.sleep(settings.run_poll_interval_seconds)
                continue
            logger.info("run_claimed run_id=%s", run_id)
            try:
                await orchestrator.run(run_id)
            except Exception:
                logger.exception("run_failed run_id=%s", run_id)
    finally:
        await database.close()


if __name__ == "__main__":
    asyncio.run(run_worker())
