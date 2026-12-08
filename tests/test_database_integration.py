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


@pytest.mark.integration
@pytest.mark.asyncio
async def test_postgres_stores_analyst_review_before_completion(snapshot):
    database_url = os.getenv("TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("TEST_DATABASE_URL is not configured")
    from app.orchestrator import ArenaOrchestrator
    from tests.test_analyst import FakeAnalyst

    database = Database(Settings(database_url=database_url))
    await database.create_schema()
    repository = RunRepository(database.sessions)
    run_id, _ = await repository.create_run(f"test_{uuid4().hex}", snapshot, build_agent_configs())
    await ArenaOrchestrator(repository, Settings(), analyst=FakeAnalyst()).run(run_id)
    view = await repository.get_run_view(run_id)
    events = [event.event_type for event in await repository.list_events(run_id)]
    assert view["status"] == "COMPLETED"
    assert view["analyst"]["status"] == "COMPLETED"
    assert view["analyst"]["grounding"]["fully_grounded"] is True
    assert events.index("analyst_completed") < events.index("run_completed")
    await database.close()
