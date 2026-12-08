from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Citation(BaseModel):
    key: str = Field(description="Exact key from the FACTS table, e.g. price.return_5d_pct")
    value: float = Field(description="The value of that key exactly as shown in the FACTS table")


class AnalystOutput(BaseModel):
    """What the model must return. Validated by structured outputs and again by pydantic."""

    signal: Literal["BUY", "HOLD", "SELL"]
    confidence: float = Field(ge=0, le=1, description="Probability that this signal is correct")
    rationale: str = Field(description="Two to four sentences. Every number used must also be cited.")
    citations: list[Citation] = Field(description="The facts the decision relies on, 2 to 6 entries")
