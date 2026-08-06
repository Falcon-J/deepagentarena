from decimal import Decimal

from app.aggregation import aggregate_signals
from app.domain import AgentSignal, Signal
from app.strategies.registry import build_agent_configs


def make_signal(agent, signal):
    return AgentSignal(
        agent_id=agent.id,
        strategy=agent.strategy,
        profile=agent.profile,
        signal=signal,
        confidence=Decimal("0.8000"),
        reason="fixture",
        snapshot_hash="abc",
        latency_ms=10,
        attempts=1,
    )


def test_aggregation_is_order_independent_and_replayable():
    agents = build_agent_configs()
    signals = [make_signal(agent, Signal.BUY if index < 11 else Signal.HOLD) for index, agent in enumerate(agents)]
    first = aggregate_signals(signals, agents, failed_agents=0)
    second = aggregate_signals(list(reversed(signals)), agents, failed_agents=0)
    assert first == second
    assert first.decision == Signal.BUY
    assert len(first.contributions) == 15
