import os
from uuid import uuid4

import pytest

from app.config import Settings
from app.database import Database
from app.repository import RunRepository
from app.strategies.registry import build_agent_configs


@pytest.mark.integration
@pytest.mark.asyncio
async def test_postgres_idempotency_and_agent_rows(snapshot):
    database_url = os.getenv("TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("TEST_DATABASE_URL is not configured")
    database = Database(Settings(database_url=database_url))
    await database.create_schema()
    repository = RunRepository(database.sessions)
    request_id = f"test_{uuid4().hex}"
    agents = build_agent_configs()
    first, first_existing = await repository.create_run(request_id, snapshot, agents)
    second, second_existing = await repository.create_run(request_id, snapshot, agents)
    view = await repository.get_run_view(first)
    assert first == second
    assert first_existing is False
    assert second_existing is True
    assert len(view["agents"]) == 15
    assert view["last_sequence"] == 1
    await database.close()
