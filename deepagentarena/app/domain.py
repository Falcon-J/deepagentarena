from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from enum import StrEnum
from hashlib import sha256
import json
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field


FOUR_PLACES = Decimal("0.0001")


def quantize(value: Decimal) -> Decimal:
    return value.quantize(FOUR_PLACES, rounding=ROUND_HALF_UP)


class DataMode(StrEnum):
    SYNTHETIC = "SYNTHETIC"
    LIVE = "LIVE"


class ProviderName(StrEnum):
    SYNTHETIC = "synthetic"
    ALPHA_VANTAGE = "alpha_vantage"
    TWELVE_DATA = "twelve_data"


class RunStatus(StrEnum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class AgentStatus(StrEnum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    TIMED_OUT = "TIMED_OUT"


class Signal(StrEnum):
    BUY = "BUY"
    HOLD = "HOLD"
    SELL = "SELL"

    @property
    def numeric_value(self) -> Decimal:
        return {
            Signal.BUY: Decimal("1"),
            Signal.HOLD: Decimal("0"),
            Signal.SELL: Decimal("-1"),
        }[self]


class PriceBar(BaseModel):
    model_config = ConfigDict(frozen=True)

    timestamp: datetime
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal


class MarketSnapshot(BaseModel):
    model_config = ConfigDict(frozen=True)

    symbol: str
    mode: DataMode
    provider: ProviderName
    captured_at: datetime
    bars: list[PriceBar] = Field(min_length=30)
    source_metadata: dict[str, str] = Field(default_factory=dict)

    @computed_field
    @property
    def sha256(self) -> str:
        canonical = self.model_dump(mode="json", exclude={"sha256"})
        payload = json.dumps(canonical, sort_keys=True, separators=(",", ":"))
        return sha256(payload.encode("utf-8")).hexdigest()


class AgentConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    strategy: str
    profile: Literal["conservative", "balanced", "aggressive"]
    weight: Decimal = Field(gt=0)


class AgentSignal(BaseModel):
    model_config = ConfigDict(frozen=True)

    agent_id: str
    strategy: str
    profile: str
    signal: Signal
    confidence: Decimal = Field(ge=0, le=1)
    reason: str
    snapshot_hash: str
    latency_ms: int = Field(ge=0)
    attempts: int = Field(ge=1)


class AgentFailure(BaseModel):
    model_config = ConfigDict(frozen=True)

    agent_id: str
    status: AgentStatus
    error_code: str
    error_message: str
    attempts: int = Field(ge=1)


class DecisionContribution(BaseModel):
    model_config = ConfigDict(frozen=True)

    agent_id: str
    signal: Signal
    signal_value: Decimal
    confidence: Decimal
    strategy_weight: Decimal
    contribution: Decimal
    aggregation_version: str


class ArenaDecision(BaseModel):
    model_config = ConfigDict(frozen=True)

    decision: Signal
    score: Decimal
    successful_agents: int
    failed_agents: int
    contributions: list[DecisionContribution]
    aggregation_version: str


class CreateRunRequest(BaseModel):
    symbol: str = Field(min_length=1, max_length=20, pattern=r"^[A-Za-z0-9._-]+$")
    client_request_id: str = Field(min_length=8, max_length=100)
    data_mode: DataMode = DataMode.SYNTHETIC
    provider: ProviderName = ProviderName.SYNTHETIC
    session_id: str | None = Field(default=None, min_length=8, max_length=100)


class CredentialRequest(BaseModel):
    provider: ProviderName
    api_key: str = Field(min_length=8, max_length=500)


class CreateRunResponse(BaseModel):
    run_id: str
    status: RunStatus
    existing: bool


class RunEvent(BaseModel):
    run_id: str
    sequence: int
    event_type: str
    node_id: str
    payload: dict[str, object]
    created_at: datetime


class ReplayResult(BaseModel):
    run_id: str
    matches: bool
    stored_decision: Signal
    replayed_decision: Signal
    stored_score: Decimal
    replayed_score: Decimal
