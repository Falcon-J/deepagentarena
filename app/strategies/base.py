from __future__ import annotations

from abc import ABC, abstractmethod
from decimal import Decimal
from statistics import mean, pstdev

from app.domain import AgentConfig, MarketSnapshot, Signal, quantize


PROFILE_MULTIPLIER: dict[str, Decimal] = {
    "conservative": Decimal("1.35"),
    "balanced": Decimal("1.00"),
    "aggressive": Decimal("0.70"),
}


class Strategy(ABC):
    name: str

    @abstractmethod
    def evaluate(self, snapshot: MarketSnapshot, agent: AgentConfig) -> tuple[Signal, Decimal, str]:
        raise NotImplementedError

    @staticmethod
    def confidence_from_distance(distance: Decimal, threshold: Decimal) -> Decimal:
        if threshold <= 0:
            return Decimal("0.5")
        ratio = abs(distance) / threshold
        return min(Decimal("0.99"), max(Decimal("0.50"), quantize(Decimal("0.5") + ratio / Decimal("5"))))


def decimal_mean(values: list[Decimal]) -> Decimal:
    return sum(values, Decimal("0")) / Decimal(len(values))


def decimal_std(values: list[Decimal]) -> Decimal:
    floats = [float(value) for value in values]
    return Decimal(str(pstdev(floats))) if len(floats) > 1 else Decimal("0")
