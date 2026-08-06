from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from app.domain import DataMode, MarketSnapshot, PriceBar, ProviderName


@pytest.fixture
def snapshot() -> MarketSnapshot:
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    bars = []
    price = Decimal("100")
    for index in range(60):
        close = price * Decimal("1.004")
        bars.append(
            PriceBar(
                timestamp=start + timedelta(days=index),
                open=price,
                high=close * Decimal("1.01"),
                low=price * Decimal("0.99"),
                close=close,
                volume=Decimal("1000000"),
            )
        )
        price = close
    return MarketSnapshot(
        symbol="AMZN",
        mode=DataMode.SYNTHETIC,
        provider=ProviderName.SYNTHETIC,
        captured_at=start + timedelta(days=60),
        bars=bars,
        source_metadata={"fixture": "rising"},
    )
