"""Named facts the analyst may cite.

The model sees this table and must cite entries from it by key. Because every
value is computed here from the stored snapshot and agent outputs, a citation
can be checked mechanically: either the key exists and the value matches, or
the model made it up.
"""
from __future__ import annotations

from statistics import mean, pstdev

from app.domain import AgentSignal, MarketSnapshot


def _r(value: float) -> float:
    return round(value, 4)


def market_facts(snapshot: MarketSnapshot) -> dict[str, float]:
    closes = [float(bar.close) for bar in snapshot.bars]
    last = closes[-1]
    returns = [closes[i] / closes[i - 1] - 1 for i in range(len(closes) - 20, len(closes))]
    window20 = closes[-20:]
    std20 = pstdev(window20)
    peak = closes[0]
    drawdown = 0.0
    for close in closes:
        peak = max(peak, close)
        drawdown = min(drawdown, close / peak - 1)
    return {
        "price.last_close": _r(last),
        "price.return_1d_pct": _r((last / closes[-2] - 1) * 100),
        "price.return_5d_pct": _r((last / closes[-6] - 1) * 100),
        "price.return_20d_pct": _r((last / closes[-21] - 1) * 100),
        "price.sma5_vs_sma20_pct": _r((mean(closes[-5:]) / mean(window20) - 1) * 100),
        "price.zscore_20d": _r(0.0 if std20 == 0 else (last - mean(window20)) / std20),
        "price.daily_vol_20d_pct": _r(pstdev(returns) * 100),
        "price.max_drawdown_pct": _r(drawdown * 100),
        "price.high_60d": _r(max(float(bar.high) for bar in snapshot.bars)),
        "price.low_60d": _r(min(float(bar.low) for bar in snapshot.bars)),
    }


def agent_facts(signals: list[AgentSignal]) -> dict[str, float]:
    facts: dict[str, float] = {}
    for item in sorted(signals, key=lambda signal: signal.agent_id):
        facts[f"agent.{item.agent_id}.signal"] = float(item.signal.numeric_value)
        facts[f"agent.{item.agent_id}.confidence"] = float(item.confidence)
    return facts


def build_facts(snapshot: MarketSnapshot, signals: list[AgentSignal] | None) -> dict[str, float]:
    facts = market_facts(snapshot)
    if signals:
        facts.update(agent_facts(signals))
    return facts
