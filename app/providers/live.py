from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal

import httpx

from app.domain import DataMode, MarketSnapshot, PriceBar, ProviderName
from app.providers.base import MarketDataProvider


class ProviderError(RuntimeError):
    pass


class AlphaVantageProvider(MarketDataProvider):
    endpoint = "https://www.alphavantage.co/query"

    async def get_snapshot(self, symbol: str, api_key: str | None = None) -> MarketSnapshot:
        if not api_key:
            raise ProviderError("Alpha Vantage API key is required.")
        async with httpx.AsyncClient(timeout=15) as client:
            response = await client.get(
                self.endpoint,
                params={
                    "function": "TIME_SERIES_DAILY",
                    "symbol": symbol,
                    "outputsize": "compact",
                    "apikey": api_key,
                },
            )
            response.raise_for_status()
            payload = response.json()
        series = payload.get("Time Series (Daily)")
        if not isinstance(series, dict):
            raise ProviderError(str(payload.get("Note") or payload.get("Error Message") or "Missing daily series."))
        bars = [
            PriceBar(
                timestamp=datetime.fromisoformat(day).replace(tzinfo=timezone.utc),
                open=Decimal(values["1. open"]),
                high=Decimal(values["2. high"]),
                low=Decimal(values["3. low"]),
                close=Decimal(values["4. close"]),
                volume=Decimal(values["5. volume"]),
            )
            for day, values in sorted(series.items())[-60:]
        ]
        return MarketSnapshot(
            symbol=symbol.upper(),
            mode=DataMode.LIVE,
            provider=ProviderName.ALPHA_VANTAGE,
            captured_at=datetime.now(timezone.utc),
            bars=bars,
            source_metadata={"endpoint": self.endpoint},
        )


class TwelveDataProvider(MarketDataProvider):
    endpoint = "https://api.twelvedata.com/time_series"

    async def get_snapshot(self, symbol: str, api_key: str | None = None) -> MarketSnapshot:
        if not api_key:
            raise ProviderError("Twelve Data API key is required.")
        async with httpx.AsyncClient(timeout=15) as client:
            response = await client.get(
                self.endpoint,
                params={
                    "symbol": symbol,
                    "interval": "1day",
                    "outputsize": 60,
                    "apikey": api_key,
                },
            )
            response.raise_for_status()
            payload = response.json()
        values = payload.get("values")
        if not isinstance(values, list):
            raise ProviderError(str(payload.get("message") or "Missing time series values."))
        bars = [
            PriceBar(
                timestamp=datetime.fromisoformat(item["datetime"]).replace(tzinfo=timezone.utc),
                open=Decimal(item["open"]),
                high=Decimal(item["high"]),
                low=Decimal(item["low"]),
                close=Decimal(item["close"]),
                volume=Decimal(item.get("volume") or "0"),
            )
            for item in reversed(values[:60])
        ]
        return MarketSnapshot(
            symbol=symbol.upper(),
            mode=DataMode.LIVE,
            provider=ProviderName.TWELVE_DATA,
            captured_at=datetime.now(timezone.utc),
            bars=bars,
            source_metadata={"endpoint": self.endpoint},
        )
