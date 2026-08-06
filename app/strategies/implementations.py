from __future__ import annotations

from decimal import Decimal

from app.domain import AgentConfig, MarketSnapshot, Signal, quantize
from app.strategies.base import PROFILE_MULTIPLIER, Strategy, decimal_mean, decimal_std


class MomentumStrategy(Strategy):
    name = "momentum"

    def evaluate(self, snapshot: MarketSnapshot, agent: AgentConfig) -> tuple[Signal, Decimal, str]:
        closes = [bar.close for bar in snapshot.bars]
        change = (closes[-1] / closes[-6]) - Decimal("1")
        threshold = Decimal("0.025") * PROFILE_MULTIPLIER[agent.profile]
        signal = Signal.BUY if change > threshold else Signal.SELL if change < -threshold else Signal.HOLD
        confidence = self.confidence_from_distance(change, threshold)
        return signal, confidence, f"5-day return {quantize(change * 100)}% versus threshold {quantize(threshold * 100)}%."


class TrendStrategy(Strategy):
    name = "trend"

    def evaluate(self, snapshot: MarketSnapshot, agent: AgentConfig) -> tuple[Signal, Decimal, str]:
        closes = [bar.close for bar in snapshot.bars]
        short = decimal_mean(closes[-5:])
        long = decimal_mean(closes[-20:])
        spread = (short / long) - Decimal("1")
        threshold = Decimal("0.008") * PROFILE_MULTIPLIER[agent.profile]
        signal = Signal.BUY if spread > threshold else Signal.SELL if spread < -threshold else Signal.HOLD
        confidence = self.confidence_from_distance(spread, threshold)
        return signal, confidence, f"5-day SMA is {quantize(spread * 100)}% from the 20-day SMA."


class MeanReversionStrategy(Strategy):
    name = "mean_reversion"

    def evaluate(self, snapshot: MarketSnapshot, agent: AgentConfig) -> tuple[Signal, Decimal, str]:
        closes = [bar.close for bar in snapshot.bars[-20:]]
        average = decimal_mean(closes)
        std = decimal_std(closes)
        z_score = Decimal("0") if std == 0 else (closes[-1] - average) / std
        threshold = Decimal("1.5") * PROFILE_MULTIPLIER[agent.profile]
        signal = Signal.SELL if z_score > threshold else Signal.BUY if z_score < -threshold else Signal.HOLD
        confidence = self.confidence_from_distance(z_score, threshold)
        return signal, confidence, f"Latest close has a 20-day z-score of {quantize(z_score)}."


class VolatilityStrategy(Strategy):
    name = "volatility"

    def evaluate(self, snapshot: MarketSnapshot, agent: AgentConfig) -> tuple[Signal, Decimal, str]:
        closes = [bar.close for bar in snapshot.bars[-21:]]
        returns = [(closes[index] / closes[index - 1]) - Decimal("1") for index in range(1, len(closes))]
        daily_volatility = decimal_std(returns)
        threshold = Decimal("0.025") * PROFILE_MULTIPLIER[agent.profile]
        signal = Signal.SELL if daily_volatility > threshold else Signal.HOLD
        confidence = self.confidence_from_distance(daily_volatility, threshold)
        return signal, confidence, f"20-day daily volatility is {quantize(daily_volatility * 100)}%."


class RiskStrategy(Strategy):
    name = "risk"

    def evaluate(self, snapshot: MarketSnapshot, agent: AgentConfig) -> tuple[Signal, Decimal, str]:
        closes = [bar.close for bar in snapshot.bars]
        peak = closes[0]
        max_drawdown = Decimal("0")
        for close in closes:
            peak = max(peak, close)
            drawdown = (close / peak) - Decimal("1")
            max_drawdown = min(max_drawdown, drawdown)
        threshold = Decimal("0.12") * PROFILE_MULTIPLIER[agent.profile]
        signal = Signal.SELL if max_drawdown < -threshold else Signal.HOLD
        confidence = self.confidence_from_distance(max_drawdown, threshold)
        return signal, confidence, f"Observed maximum drawdown is {quantize(max_drawdown * 100)}%."
