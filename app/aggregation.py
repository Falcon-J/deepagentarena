from __future__ import annotations

from decimal import Decimal

from app.domain import (
    AgentConfig,
    AgentSignal,
    ArenaDecision,
    DecisionContribution,
    Signal,
    quantize,
)


AGGREGATION_VERSION = "v1"
BUY_THRESHOLD = Decimal("0.2500")
SELL_THRESHOLD = Decimal("-0.2500")
MINIMUM_QUORUM = 10


class QuorumNotReachedError(RuntimeError):
    pass


def aggregate_signals(
    signals: list[AgentSignal],
    agent_configs: list[AgentConfig],
    failed_agents: int,
) -> ArenaDecision:
    if len(signals) < MINIMUM_QUORUM:
        raise QuorumNotReachedError(
            f"Only {len(signals)} agents completed; {MINIMUM_QUORUM} are required."
        )

    config_by_id = {agent.id: agent for agent in agent_configs}
    contributions: list[DecisionContribution] = []
    numerator = Decimal("0")
    denominator = Decimal("0")

    for signal in sorted(signals, key=lambda item: item.agent_id):
        config = config_by_id[signal.agent_id]
        contribution = quantize(signal.signal.numeric_value * signal.confidence * config.weight)
        denominator_part = quantize(signal.confidence * config.weight)
        numerator += contribution
        denominator += denominator_part
        contributions.append(
            DecisionContribution(
                agent_id=signal.agent_id,
                signal=signal.signal,
                signal_value=signal.signal.numeric_value,
                confidence=signal.confidence,
                strategy_weight=config.weight,
                contribution=contribution,
                aggregation_version=AGGREGATION_VERSION,
            )
        )

    score = quantize(numerator / denominator) if denominator else Decimal("0")
    decision = Signal.BUY if score > BUY_THRESHOLD else Signal.SELL if score < SELL_THRESHOLD else Signal.HOLD

    return ArenaDecision(
        decision=decision,
        score=score,
        successful_agents=len(signals),
        failed_agents=failed_agents,
        contributions=contributions,
        aggregation_version=AGGREGATION_VERSION,
    )
