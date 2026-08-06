from decimal import Decimal

from app.domain import AgentConfig
from app.strategies.base import Strategy
from app.strategies.implementations import (
    MeanReversionStrategy,
    MomentumStrategy,
    RiskStrategy,
    TrendStrategy,
    VolatilityStrategy,
)


STRATEGIES: dict[str, Strategy] = {
    "momentum": MomentumStrategy(),
    "trend": TrendStrategy(),
    "mean_reversion": MeanReversionStrategy(),
    "volatility": VolatilityStrategy(),
    "risk": RiskStrategy(),
}

PROFILE_WEIGHT = {
    "conservative": Decimal("0.90"),
    "balanced": Decimal("1.00"),
    "aggressive": Decimal("0.80"),
}


def build_agent_configs() -> list[AgentConfig]:
    return [
        AgentConfig(
            id=f"{strategy}_{profile}",
            strategy=strategy,
            profile=profile,
            weight=PROFILE_WEIGHT[profile],
        )
        for strategy in STRATEGIES
        for profile in ("conservative", "balanced", "aggressive")
    ]
