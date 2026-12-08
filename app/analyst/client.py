"""Model-backed analyst agent.

The analyst runs after the deterministic aggregate. Its output is advisory and
stored next to the aggregate; it never changes the audited decision.
"""
from __future__ import annotations

from time import monotonic
from typing import Literal, Protocol

from pydantic import BaseModel, ValidationError

from app.analyst.facts import build_facts
from app.analyst.grounding import check_grounding
from app.analyst.prompt import SYSTEM_PROMPT, build_user_prompt, prompt_version
from app.analyst.schema import AnalystOutput
from app.domain import AgentSignal, MarketSnapshot

Variant = Literal["with_agents", "price_only"]
ReviewStatus = Literal["COMPLETED", "INVALID_OUTPUT", "REFUSED", "FAILED"]


class AnalystReview(BaseModel):
    model: str
    served_by: str | None = None
    prompt_version: str
    status: ReviewStatus
    output: AnalystOutput | None = None
    grounding: dict | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    error: str | None = None


class Analyst(Protocol):
    model: str

    async def review(
        self,
        snapshot: MarketSnapshot,
        signals: list[AgentSignal],
        variant: Variant = "with_agents",
    ) -> AnalystReview: ...


def build_request(snapshot: MarketSnapshot, signals: list[AgentSignal], variant: Variant) -> tuple[dict[str, float], str]:
    use_agents = variant == "with_agents"
    facts = build_facts(snapshot, signals if use_agents else None)
    closes = [float(bar.close) for bar in snapshot.bars[-30:]]
    reasons = {item.agent_id: item.reason for item in signals} if use_agents else None
    return facts, build_user_prompt(facts, closes, reasons)


class ClaudeAnalyst:
    """Calls Claude with structured outputs so the response is schema-valid JSON."""

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "low", client=None) -> None:
        self.model = model
        self.effort = effort
        if client is None:
            from anthropic import AsyncAnthropic  # optional dependency: pip install -e ".[llm]"

            client = AsyncAnthropic()
        self.client = client

    async def review(
        self,
        snapshot: MarketSnapshot,
        signals: list[AgentSignal],
        variant: Variant = "with_agents",
    ) -> AnalystReview:
        import anthropic

        facts, user_prompt = build_request(snapshot, signals, variant)
        version = prompt_version(variant)
        started = monotonic()
        base = {"model": self.model, "prompt_version": version}
        try:
            response = await self.client.beta.messages.parse(
                model=self.model,
                max_tokens=16000,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_prompt}],
                output_format=AnalystOutput,
                thinking={"type": "adaptive"},
                output_config={"effort": self.effort},
                # On a safety decline the API re-runs the request on a fallback model.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except anthropic.RateLimitError:
            raise  # let the caller back off; the SDK has already retried
        except anthropic.APIStatusError as exc:
            return AnalystReview(**base, status="FAILED", error=f"{exc.status_code}: {exc.message}"[:500],
                                 latency_ms=int((monotonic() - started) * 1000))
        except anthropic.APIConnectionError as exc:
            return AnalystReview(**base, status="FAILED", error=f"connection: {exc}"[:500],
                                 latency_ms=int((monotonic() - started) * 1000))
        except ValidationError as exc:
            return AnalystReview(**base, status="INVALID_OUTPUT", error=str(exc)[:500],
                                 latency_ms=int((monotonic() - started) * 1000))

        latency_ms = int((monotonic() - started) * 1000)
        usage = {
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
            "latency_ms": latency_ms,
            "served_by": response.model,
        }
        if response.stop_reason == "refusal":
            return AnalystReview(**base, **usage, status="REFUSED", error="model declined")
        output = response.parsed_output
        if output is None:
            return AnalystReview(**base, **usage, status="INVALID_OUTPUT",
                                 error=f"no parsed output (stop_reason={response.stop_reason})")
        grounding = check_grounding(output, facts)
        return AnalystReview(**base, **usage, status="COMPLETED", output=output, grounding=grounding.as_dict())
