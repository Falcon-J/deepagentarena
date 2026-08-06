import asyncio
from decimal import Decimal
from time import monotonic, sleep

import pytest

from app.config import Settings
from app.domain import AgentConfig, Signal
from app.orchestrator import ArenaOrchestrator
from app.strategies.base import Strategy


class SlowStrategy(Strategy):
    name = "slow"
    active = 0
    maximum_active = 0

    def evaluate(self, snapshot, agent):
        type(self).active += 1
        type(self).maximum_active = max(type(self).maximum_active, type(self).active)
        sleep(0.08)
        type(self).active -= 1
        return Signal.HOLD, Decimal("0.8"), "controlled concurrency fixture"


class FakeRepository:
    def __init__(self, snapshot, agents):
        self.snapshot = snapshot
        self.agents = agents
        self.signals = []
        self.failed = []
        self.decision = None

    async def get_snapshot(self, run_id): return self.snapshot
    async def get_agent_configs(self, run_id): return self.agents
    async def start_agent(self, *args): pass
    async def complete_agent(self, run_id, signal): self.signals.append(signal)
    async def fail_agent(self, run_id, failure): self.failed.append(failure)
    async def complete_run(self, run_id, decision): self.decision = decision
    async def fail_run(self, run_id, message): raise AssertionError(message)


@pytest.mark.asyncio
async def test_langgraph_fanout_executes_agents_concurrently(snapshot):
    agents = [
        AgentConfig(id=f"slow_{index}", strategy="slow", profile="balanced", weight=Decimal("1"))
        for index in range(15)
    ]
    repository = FakeRepository(snapshot, agents)
    strategy = SlowStrategy()
    orchestrator = ArenaOrchestrator(
        repository,
        Settings(agent_timeout_seconds=1, agent_max_attempts=1),
        strategies={"slow": strategy},
    )
    await orchestrator.run("run_test")
    assert len(repository.signals) == 15
    assert SlowStrategy.maximum_active >= 2
    assert repository.decision is not None
