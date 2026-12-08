from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from decimal import Decimal
import operator
from time import monotonic
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from app.aggregation import QuorumNotReachedError, aggregate_signals
from app.analyst.client import Analyst, AnalystReview
from app.config import Settings
from app.domain import AgentConfig, AgentFailure, AgentSignal, AgentStatus, ArenaDecision, MarketSnapshot
from app.repository import RunRepository
from app.strategies.base import Strategy
from app.strategies.registry import STRATEGIES


class ArenaState(TypedDict, total=False):
    run_id: str
    snapshot: MarketSnapshot
    agents: list[AgentConfig]
    signals: Annotated[list[AgentSignal], operator.add]
    failures: Annotated[list[AgentFailure], operator.add]
    decision: ArenaDecision


class AgentState(TypedDict):
    run_id: str
    snapshot: MarketSnapshot
    agent: AgentConfig


class ArenaOrchestrator:
    def __init__(
        self,
        repository: RunRepository,
        settings: Settings,
        strategies: dict[str, Strategy] | None = None,
        analyst: Analyst | None = None,
    ) -> None:
        self.repository = repository
        self.settings = settings
        self.strategies = strategies or STRATEGIES
        self.analyst = analyst
        self.graph = self._build_graph()

    def _build_graph(self):
        builder = StateGraph(ArenaState)
        builder.add_node("execute_agent", self._execute_agent)
        builder.add_node("aggregate", self._aggregate)
        builder.add_node("finalize", self._finalize)
        builder.add_conditional_edges(START, self._dispatch_agents, ["execute_agent"])
        builder.add_edge("execute_agent", "aggregate")
        if self.analyst is not None:
            # The analyst sits between the deterministic aggregate and run
            # completion, so its review is stored before clients see the run
            # finish. It is advisory: it never changes the aggregate decision.
            builder.add_node("analyst", self._review)
            builder.add_edge("aggregate", "analyst")
            builder.add_edge("analyst", "finalize")
        else:
            builder.add_edge("aggregate", "finalize")
        builder.add_edge("finalize", END)
        return builder.compile()

    def _dispatch_agents(self, state: ArenaState):
        return [
            Send(
                "execute_agent",
                {"run_id": state["run_id"], "snapshot": state["snapshot"], "agent": agent},
            )
            for agent in state["agents"]
        ]

    async def _execute_agent(self, state: AgentState) -> dict:
        run_id = state["run_id"]
        snapshot = state["snapshot"]
        agent = state["agent"]
        strategy = self.strategies[agent.strategy]
        started = monotonic()
        last_error: Exception | None = None

        for attempt in range(1, self.settings.agent_max_attempts + 1):
            await self.repository.start_agent(run_id, agent.id, attempt)
            try:
                signal, confidence, reason = await asyncio.wait_for(
                    asyncio.to_thread(strategy.evaluate, snapshot, agent),
                    timeout=self.settings.agent_timeout_seconds,
                )
                result = AgentSignal(
                    agent_id=agent.id,
                    strategy=agent.strategy,
                    profile=agent.profile,
                    signal=signal,
                    confidence=confidence,
                    reason=reason,
                    snapshot_hash=snapshot.sha256,
                    latency_ms=int((monotonic() - started) * 1000),
                    attempts=attempt,
                )
                await self.repository.complete_agent(run_id, result)
                return {"signals": [result], "failures": []}
            except TimeoutError as exc:
                last_error = exc
                if attempt == self.settings.agent_max_attempts:
                    failure = AgentFailure(
                        agent_id=agent.id,
                        status=AgentStatus.TIMED_OUT,
                        error_code="AGENT_TIMEOUT",
                        error_message=f"Agent exceeded {self.settings.agent_timeout_seconds} seconds.",
                        attempts=attempt,
                    )
                    await self.repository.fail_agent(run_id, failure)
                    return {"signals": [], "failures": [failure]}
            except Exception as exc:  # isolated worker failure
                last_error = exc
                if attempt == self.settings.agent_max_attempts:
                    failure = AgentFailure(
                        agent_id=agent.id,
                        status=AgentStatus.FAILED,
                        error_code=type(exc).__name__,
                        error_message=str(exc),
                        attempts=attempt,
                    )
                    await self.repository.fail_agent(run_id, failure)
                    return {"signals": [], "failures": [failure]}

        raise RuntimeError("Unreachable agent execution state") from last_error

    async def _aggregate(self, state: ArenaState) -> dict:
        decision = aggregate_signals(
            state.get("signals", []),
            state["agents"],
            failed_agents=len(state.get("failures", [])),
        )
        return {"decision": decision}

    async def _review(self, state: ArenaState) -> dict:
        assert self.analyst is not None
        started = monotonic()
        try:
            review = await asyncio.wait_for(
                self.analyst.review(state["snapshot"], state.get("signals", []), "with_agents"),
                timeout=self.settings.analyst_timeout_seconds,
            )
        except Exception as exc:  # the analyst must never fail the run
            review = AnalystReview(
                model=self.analyst.model,
                prompt_version="unknown",
                status="FAILED",
                error=f"{type(exc).__name__}: {exc}"[:500],
                latency_ms=int((monotonic() - started) * 1000),
            )
        await self.repository.record_analyst_review(state["run_id"], review)
        return {}

    async def _finalize(self, state: ArenaState) -> dict:
        await self.repository.complete_run(state["run_id"], state["decision"])
        return {}

    async def run(self, run_id: str) -> None:
        snapshot = await self.repository.get_snapshot(run_id)
        agents = await self.repository.get_agent_configs(run_id)
        try:
            await self.graph.ainvoke(
                {
                    "run_id": run_id,
                    "snapshot": snapshot,
                    "agents": agents,
                    "signals": [],
                    "failures": [],
                }
            )
        except QuorumNotReachedError as exc:
            await self.repository.fail_run(run_id, str(exc))
        except Exception as exc:
            await self.repository.fail_run(run_id, f"Unhandled orchestration error: {exc}")
            raise
