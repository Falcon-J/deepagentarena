from app.aggregation import aggregate_signals
from app.domain import ReplayResult, Signal
from app.repository import RunRepository


async def replay_run(repository: RunRepository, run_id: str) -> ReplayResult:
    signals, configs, stored = await repository.load_replay_inputs(run_id)
    replayed = aggregate_signals(signals, configs, stored["failed_agents"])
    stored_decision = Signal(stored["decision"])
    return ReplayResult(
        run_id=run_id,
        matches=stored_decision == replayed.decision and stored["score"] == replayed.score,
        stored_decision=stored_decision,
        replayed_decision=replayed.decision,
        stored_score=stored["score"],
        replayed_score=replayed.score,
    )
