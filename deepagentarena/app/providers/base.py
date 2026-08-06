from __future__ import annotations

from abc import ABC, abstractmethod

from app.domain import MarketSnapshot


class MarketDataProvider(ABC):
    @abstractmethod
    async def get_snapshot(self, symbol: str, api_key: str | None = None) -> MarketSnapshot:
        raise NotImplementedError
