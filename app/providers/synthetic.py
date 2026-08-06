from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from hashlib import sha256
import random

from app.domain import DataMode, MarketSnapshot, PriceBar, ProviderName, quantize
from app.providers.base import MarketDataProvider


class SyntheticMarketDataProvider(MarketDataProvider):
    async def get_snapshot(self, symbol: str, api_key: str | None = None) -> MarketSnapshot:
        seed = int.from_bytes(sha256(symbol.upper().encode("utf-8")).digest()[:8], "big")
        rng = random.Random(seed)
        now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
        price = Decimal("100") + Decimal(str(rng.uniform(-10, 10)))
        bars: list[PriceBar] = []

        for offset in range(60, 0, -1):
            change = Decimal(str(rng.uniform(-0.025, 0.028)))
            open_price = price
            close = max(Decimal("1"), open_price * (Decimal("1") + change))
            high = max(open_price, close) * (Decimal("1") + Decimal(str(rng.uniform(0, 0.012))))
            low = min(open_price, close) * (Decimal("1") - Decimal(str(rng.uniform(0, 0.012))))
            volume = Decimal(str(rng.randint(100_000, 3_000_000)))
            bars.append(
                PriceBar(
                    timestamp=now - timedelta(days=offset),
                    open=quantize(open_price),
                    high=quantize(high),
                    low=quantize(low),
                    close=quantize(close),
                    volume=volume,
                )
            )
            price = close

        return MarketSnapshot(
            symbol=symbol.upper(),
            mode=DataMode.SYNTHETIC,
            provider=ProviderName.SYNTHETIC,
            captured_at=datetime.now(timezone.utc),
            bars=bars,
            source_metadata={"generator": "deterministic", "seed": str(seed)},
        )
