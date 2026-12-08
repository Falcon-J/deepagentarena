from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal

from sqlalchemy import delete, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.analyst.client import AnalystReview
from app.database import (
    AgentExecutionRow,
    AnalystReviewRow,
    DecisionContributionRow,
    MarketSnapshotRow,
    RunEventRow,
    RunRow,
    new_id,
)
from app.domain import (
    AgentConfig,
    AgentFailure,
    AgentSignal,
    AgentStatus,
    ArenaDecision,
    MarketSnapshot,
    RunEvent,
    RunStatus,
)


TERMINAL_RUN_STATUSES = {RunStatus.COMPLETED.value, RunStatus.FAILED.value}


class RunRepository:
    def __init__(self, sessions: async_sessionmaker[AsyncSession]) -> None:
        self.sessions = sessions

    async def create_run(
        self,
        client_request_id: str,
        snapshot: MarketSnapshot,
        agents: list[AgentConfig],
    ) -> tuple[str, bool]:
        run_id = new_id("run")
        snapshot_id = new_id("snap")
        async with self.sessions() as session, session.begin():
            existing = await session.scalar(
                select(RunRow).where(RunRow.client_request_id == client_request_id)
            )
            if existing:
                return existing.id, True

            snapshot_insert = pg_insert(MarketSnapshotRow).values(
                id=snapshot_id,
                symbol=snapshot.symbol,
                data_mode=snapshot.mode.value,
                provider=snapshot.provider.value,
                captured_at=snapshot.captured_at,
                normalized_payload=snapshot.model_dump(mode="json"),
                sha256=snapshot.sha256,
            ).on_conflict_do_nothing(index_elements=[MarketSnapshotRow.sha256])
            await session.execute(snapshot_insert)
            stored_snapshot_id = await session.scalar(
                select(MarketSnapshotRow.id).where(MarketSnapshotRow.sha256 == snapshot.sha256)
            )
            assert stored_snapshot_id is not None

            run_insert = pg_insert(RunRow).values(
                id=run_id,
                client_request_id=client_request_id,
                symbol=snapshot.symbol,
                data_mode=snapshot.mode.value,
                provider=snapshot.provider.value,
                snapshot_id=stored_snapshot_id,
                status=RunStatus.PENDING.value,
                last_sequence=1,
            ).on_conflict_do_nothing(index_elements=[RunRow.client_request_id])
            result = await session.execute(run_insert.returning(RunRow.id))
            inserted_run_id = result.scalar_one_or_none()
            if inserted_run_id is None:
                existing_id = await session.scalar(
                    select(RunRow.id).where(RunRow.client_request_id == client_request_id)
                )
                assert existing_id is not None
                return existing_id, True

            session.add_all(
                [
                    AgentExecutionRow(
                        id=new_id("exec"),
                        run_id=run_id,
                        agent_id=agent.id,
                        strategy=agent.strategy,
                        profile=agent.profile,
                        strategy_weight=agent.weight,
                        status=AgentStatus.PENDING.value,
                    )
                    for agent in agents
                ]
            )
            session.add(
                RunEventRow(
                    id=new_id("evt"),
                    run_id=run_id,
                    sequence=1,
                    event_type="run_created",
                    node_id="request",
                    payload={
                        "status": RunStatus.PENDING.value,
                        "symbol": snapshot.symbol,
                        "data_mode": snapshot.mode.value,
                        "provider": snapshot.provider.value,
                        "snapshot_hash": snapshot.sha256,
                    },
                )
            )
        return run_id, False

    async def claim_next_run(self) -> str | None:
        async with self.sessions() as session, session.begin():
            row = await session.scalar(
                select(RunRow)
                .where(RunRow.status == RunStatus.PENDING.value)
                .order_by(RunRow.created_at)
                .with_for_update(skip_locked=True)
                .limit(1)
            )
            if row is None:
                return None
            row.status = RunStatus.RUNNING.value
            row.started_at = datetime.now(timezone.utc)
            await self._append_event_locked(
                session,
                row,
                event_type="run_started",
                node_id="orchestrator",
                payload={"status": RunStatus.RUNNING.value},
            )
            return row.id

    async def get_snapshot(self, run_id: str) -> MarketSnapshot:
        async with self.sessions() as session:
            payload = await session.scalar(
                select(MarketSnapshotRow.normalized_payload)
                .join(RunRow, RunRow.snapshot_id == MarketSnapshotRow.id)
                .where(RunRow.id == run_id)
            )
            if payload is None:
                raise KeyError(run_id)
            return MarketSnapshot.model_validate(payload)

    async def get_agent_configs(self, run_id: str) -> list[AgentConfig]:
        async with self.sessions() as session:
            rows = (
                await session.scalars(
                    select(AgentExecutionRow)
                    .where(AgentExecutionRow.run_id == run_id)
                    .order_by(AgentExecutionRow.agent_id)
                )
            ).all()
            return [
                AgentConfig(
                    id=row.agent_id,
                    strategy=row.strategy,
                    profile=row.profile,
                    weight=row.strategy_weight,
                )
                for row in rows
            ]

    async def start_agent(self, run_id: str, agent_id: str, attempt: int) -> None:
        async with self.sessions() as session, session.begin():
            run = await self._lock_run(session, run_id)
            row = await session.scalar(
                select(AgentExecutionRow)
                .where(AgentExecutionRow.run_id == run_id, AgentExecutionRow.agent_id == agent_id)
                .with_for_update()
            )
            assert row is not None
            row.status = AgentStatus.RUNNING.value
            row.attempts = attempt
            row.started_at = row.started_at or datetime.now(timezone.utc)
            await self._append_event_locked(
                session,
                run,
                event_type="agent_started",
                node_id=agent_id,
                payload={"status": AgentStatus.RUNNING.value, "attempt": attempt},
            )

    async def complete_agent(self, run_id: str, signal: AgentSignal) -> None:
        async with self.sessions() as session, session.begin():
            run = await self._lock_run(session, run_id)
            row = await session.scalar(
                select(AgentExecutionRow)
                .where(AgentExecutionRow.run_id == run_id, AgentExecutionRow.agent_id == signal.agent_id)
                .with_for_update()
            )
            assert row is not None
            row.status = AgentStatus.COMPLETED.value
            row.attempts = signal.attempts
            row.signal = signal.signal.value
            row.confidence = signal.confidence
            row.reason = signal.reason
            row.input_snapshot_hash = signal.snapshot_hash
            row.latency_ms = signal.latency_ms
            row.completed_at = datetime.now(timezone.utc)
            await self._append_event_locked(
                session,
                run,
                event_type="agent_completed",
                node_id=signal.agent_id,
                payload={
                    "status": AgentStatus.COMPLETED.value,
                    "signal": signal.signal.value,
                    "confidence": str(signal.confidence),
                    "reason": signal.reason,
                    "latency_ms": signal.latency_ms,
                    "attempts": signal.attempts,
                },
            )

    async def fail_agent(self, run_id: str, failure: AgentFailure) -> None:
        async with self.sessions() as session, session.begin():
            run = await self._lock_run(session, run_id)
            row = await session.scalar(
                select(AgentExecutionRow)
                .where(AgentExecutionRow.run_id == run_id, AgentExecutionRow.agent_id == failure.agent_id)
                .with_for_update()
            )
            assert row is not None
            row.status = failure.status.value
            row.attempts = failure.attempts
            row.error_code = failure.error_code
            row.error_message = failure.error_message
            row.completed_at = datetime.now(timezone.utc)
            await self._append_event_locked(
                session,
                run,
                event_type="agent_timed_out" if failure.status == AgentStatus.TIMED_OUT else "agent_failed",
                node_id=failure.agent_id,
                payload={
                    "status": failure.status.value,
                    "error_code": failure.error_code,
                    "error_message": failure.error_message,
                    "attempts": failure.attempts,
                },
            )

    async def complete_run(self, run_id: str, decision: ArenaDecision) -> None:
        async with self.sessions() as session, session.begin():
            run = await self._lock_run(session, run_id)
            await session.execute(
                delete(DecisionContributionRow).where(DecisionContributionRow.run_id == run_id)
            )
            session.add_all(
                [
                    DecisionContributionRow(
                        id=new_id("contrib"),
                        run_id=run_id,
                        agent_id=item.agent_id,
                        signal=item.signal.value,
                        signal_value=item.signal_value,
                        confidence=item.confidence,
                        strategy_weight=item.strategy_weight,
                        contribution=item.contribution,
                        aggregation_version=item.aggregation_version,
                    )
                    for item in decision.contributions
                ]
            )
            run.status = RunStatus.COMPLETED.value
            run.aggregation_version = decision.aggregation_version
            run.final_score = decision.score
            run.final_decision = decision.decision.value
            run.successful_agents = decision.successful_agents
            run.failed_agents = decision.failed_agents
            run.completed_at = datetime.now(timezone.utc)
            await self._append_event_locked(
                session,
                run,
                event_type="run_completed",
                node_id="aggregator",
                payload={
                    "status": RunStatus.COMPLETED.value,
                    "decision": decision.decision.value,
                    "score": str(decision.score),
                    "successful_agents": decision.successful_agents,
                    "failed_agents": decision.failed_agents,
                    "aggregation_version": decision.aggregation_version,
                },
            )

    async def record_analyst_review(self, run_id: str, review: AnalystReview) -> None:
        output = review.output
        async with self.sessions() as session, session.begin():
            run = await self._lock_run(session, run_id)
            await session.execute(delete(AnalystReviewRow).where(AnalystReviewRow.run_id == run_id))
            session.add(
                AnalystReviewRow(
                    id=new_id("review"),
                    run_id=run_id,
                    model=review.model,
                    served_by=review.served_by,
                    prompt_version=review.prompt_version,
                    status=review.status,
                    signal=output.signal if output else None,
                    confidence=Decimal(str(round(output.confidence, 4))) if output else None,
                    rationale=output.rationale if output else None,
                    citations=[item.model_dump() for item in output.citations] if output else None,
                    grounding=review.grounding,
                    input_tokens=review.input_tokens,
                    output_tokens=review.output_tokens,
                    latency_ms=review.latency_ms,
                    error_message=review.error,
                )
            )
            await self._append_event_locked(
                session,
                run,
                event_type="analyst_completed",
                node_id="analyst",
                payload={
                    "status": review.status,
                    "signal": output.signal if output else None,
                    "grounding_score": review.grounding["score"] if review.grounding else None,
                    "latency_ms": review.latency_ms,
                },
            )

    async def fail_run(self, run_id: str, message: str) -> None:
        async with self.sessions() as session, session.begin():
            run = await self._lock_run(session, run_id)
            run.status = RunStatus.FAILED.value
            run.error_message = message[:2000]
            run.completed_at = datetime.now(timezone.utc)
            await self._append_event_locked(
                session,
                run,
                event_type="run_failed",
                node_id="aggregator",
                payload={"status": RunStatus.FAILED.value, "error_message": run.error_message},
            )

    async def get_run_view(self, run_id: str) -> dict:
        async with self.sessions() as session:
            run = await session.get(RunRow, run_id)
            if run is None:
                raise KeyError(run_id)
            snapshot = await session.get(MarketSnapshotRow, run.snapshot_id)
            agents = (
                await session.scalars(
                    select(AgentExecutionRow)
                    .where(AgentExecutionRow.run_id == run_id)
                    .order_by(AgentExecutionRow.agent_id)
                )
            ).all()
            review = await session.scalar(select(AnalystReviewRow).where(AnalystReviewRow.run_id == run_id))
            return {
                "run_id": run.id,
                "client_request_id": run.client_request_id,
                "symbol": run.symbol,
                "status": run.status,
                "data_mode": run.data_mode,
                "provider": run.provider,
                "snapshot_hash": snapshot.sha256 if snapshot else None,
                "captured_at": snapshot.captured_at.isoformat() if snapshot else None,
                "final_score": str(run.final_score) if run.final_score is not None else None,
                "final_decision": run.final_decision,
                "successful_agents": run.successful_agents,
                "failed_agents": run.failed_agents,
                "last_sequence": run.last_sequence,
                "error_message": run.error_message,
                "agents": [
                    {
                        "execution_id": agent.id,
                        "agent_id": agent.agent_id,
                        "strategy": agent.strategy,
                        "profile": agent.profile,
                        "status": agent.status,
                        "attempts": agent.attempts,
                        "signal": agent.signal,
                        "confidence": str(agent.confidence) if agent.confidence is not None else None,
                        "reason": agent.reason,
                        "latency_ms": agent.latency_ms,
                        "error_code": agent.error_code,
                        "error_message": agent.error_message,
                    }
                    for agent in agents
                ],
                "analyst": None
                if review is None
                else {
                    "model": review.model,
                    "served_by": review.served_by,
                    "prompt_version": review.prompt_version,
                    "status": review.status,
                    "signal": review.signal,
                    "confidence": str(review.confidence) if review.confidence is not None else None,
                    "rationale": review.rationale,
                    "citations": review.citations,
                    "grounding": review.grounding,
                    "input_tokens": review.input_tokens,
                    "output_tokens": review.output_tokens,
                    "latency_ms": review.latency_ms,
                    "error_message": review.error_message,
                },
            }

    async def get_explanation(self, run_id: str) -> dict:
        async with self.sessions() as session:
            run = await session.get(RunRow, run_id)
            if run is None:
                raise KeyError(run_id)
            rows = (
                await session.scalars(
                    select(DecisionContributionRow)
                    .where(DecisionContributionRow.run_id == run_id)
                    .order_by(DecisionContributionRow.agent_id)
                )
            ).all()
            return {
                "run_id": run_id,
                "decision": run.final_decision,
                "score": str(run.final_score) if run.final_score is not None else None,
                "aggregation_version": run.aggregation_version,
                "formula": "sum(signal_value × confidence × weight) / sum(confidence × weight)",
                "contributions": [
                    {
                        "agent_id": row.agent_id,
                        "signal": row.signal,
                        "signal_value": str(row.signal_value),
                        "confidence": str(row.confidence),
                        "strategy_weight": str(row.strategy_weight),
                        "contribution": str(row.contribution),
                    }
                    for row in rows
                ],
            }

    async def list_events(self, run_id: str, after_sequence: int = 0) -> list[RunEvent]:
        async with self.sessions() as session:
            rows = (
                await session.scalars(
                    select(RunEventRow)
                    .where(RunEventRow.run_id == run_id, RunEventRow.sequence > after_sequence)
                    .order_by(RunEventRow.sequence)
                )
            ).all()
            return [
                RunEvent(
                    run_id=row.run_id,
                    sequence=row.sequence,
                    event_type=row.event_type,
                    node_id=row.node_id,
                    payload=row.payload,
                    created_at=row.created_at,
                )
                for row in rows
            ]

    async def is_terminal(self, run_id: str) -> bool:
        async with self.sessions() as session:
            status = await session.scalar(select(RunRow.status).where(RunRow.id == run_id))
            return status in TERMINAL_RUN_STATUSES

    async def load_replay_inputs(self, run_id: str) -> tuple[list[AgentSignal], list[AgentConfig], dict]:
        async with self.sessions() as session:
            run = await session.get(RunRow, run_id)
            if run is None or run.final_decision is None or run.final_score is None:
                raise KeyError(run_id)
            rows = (
                await session.scalars(
                    select(AgentExecutionRow).where(
                        AgentExecutionRow.run_id == run_id,
                        AgentExecutionRow.status == AgentStatus.COMPLETED.value,
                    )
                )
            ).all()
            signals = [
                AgentSignal(
                    agent_id=row.agent_id,
                    strategy=row.strategy,
                    profile=row.profile,
                    signal=row.signal,
                    confidence=row.confidence,
                    reason=row.reason or "",
                    snapshot_hash=row.input_snapshot_hash or "",
                    latency_ms=row.latency_ms or 0,
                    attempts=max(1, row.attempts),
                )
                for row in rows
            ]
            configs = [
                AgentConfig(
                    id=row.agent_id,
                    strategy=row.strategy,
                    profile=row.profile,
                    weight=row.strategy_weight,
                )
                for row in rows
            ]
            stored = {
                "decision": run.final_decision,
                "score": run.final_score,
                "failed_agents": run.failed_agents,
            }
            return signals, configs, stored

    async def _lock_run(self, session: AsyncSession, run_id: str) -> RunRow:
        run = await session.scalar(select(RunRow).where(RunRow.id == run_id).with_for_update())
        if run is None:
            raise KeyError(run_id)
        return run

    async def _append_event_locked(
        self,
        session: AsyncSession,
        run: RunRow,
        event_type: str,
        node_id: str,
        payload: dict,
    ) -> None:
        run.last_sequence += 1
        session.add(
            RunEventRow(
                id=new_id("evt"),
                run_id=run.id,
                sequence=run.last_sequence,
                event_type=event_type,
                node_id=node_id,
                payload=payload,
            )
        )
