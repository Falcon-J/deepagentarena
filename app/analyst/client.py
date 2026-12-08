"""Model-backed analyst agent.

The analyst runs after the deterministic aggregate. Its output is advisory and
stored next to the aggregate; it never changes the audited decision.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
from time import monotonic
from typing import Literal, Protocol

import httpx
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
            from anthropic import AsyncAnthropic  # optional dependency: pip install -e ".[anthropic]"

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


PROVIDER_DEFAULTS = {
    # Free and local: runs on your own machine, no key, no rate limit.
    "ollama": {"base_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"), "model": "llama3.1:8b"},
    # Ollama's hosted models: free account, no card, no local install. Needs OLLAMA_API_KEY.
    # Cloud models do not support constrained output, so the schema goes in the prompt instead.
    "ollama_cloud": {"base_url": "https://ollama.com/v1", "model": "gpt-oss:120b", "key_env": "OLLAMA_API_KEY",
                     "structured": False, "key_url": "https://ollama.com/settings/keys"},
    # Free hosted tier (no card needed); see README for its daily token cap.
    "groq": {"base_url": "https://api.groq.com/openai/v1", "model": "openai/gpt-oss-20b", "key_env": "GROQ_API_KEY",
             "key_url": "https://console.groq.com/keys"},
}

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")


def parse_json_output(text: str) -> AnalystOutput:
    """Validate a model's JSON answer, tolerating reasoning tags and code fences."""
    cleaned = _FENCE.sub("", _THINK.sub("", text).strip()).strip()
    return AnalystOutput.model_validate(json.loads(cleaned))


class OpenAICompatibleAnalyst:
    """Any server that speaks the OpenAI chat-completions protocol: Ollama, Groq,
    and most other free or local providers. Uses JSON-schema constrained output
    where the server supports it, and validates the answer with pydantic either way."""

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str | None = None,
        timeout: float = 180.0,
        max_retries: int = 4,
        transport: httpx.AsyncBaseTransport | None = None,
        extra_body: dict | None = None,
        structured: bool = True,
    ) -> None:
        self.model = model
        self.extra_body = extra_body or {}
        self.structured = structured
        self.max_retries = max_retries
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.client = httpx.AsyncClient(base_url=base_url.rstrip("/"), headers=headers, timeout=timeout, transport=transport)

    async def review(
        self,
        snapshot: MarketSnapshot,
        signals: list[AgentSignal],
        variant: Variant = "with_agents",
    ) -> AnalystReview:
        facts, user_prompt = build_request(snapshot, signals, variant)
        base = {"model": self.model, "prompt_version": prompt_version(variant)}
        schema = AnalystOutput.model_json_schema()
        system = SYSTEM_PROMPT + "\n\nAnswer with a single JSON object only."
        if not self.structured:
            system += " It must match this JSON schema:\n" + json.dumps(schema)
        body = {
            "model": self.model,
            "temperature": 0,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user_prompt}],
            **self.extra_body,
        }
        if self.structured:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "analyst_output", "schema": schema}}
        started = monotonic()
        response = None
        for attempt in range(self.max_retries + 1):
            try:
                response = await self.client.post("/chat/completions", json=body)
            except httpx.HTTPError as exc:
                if attempt == self.max_retries:
                    return AnalystReview(**base, status="FAILED", error=f"connection: {exc}"[:500],
                                         latency_ms=int((monotonic() - started) * 1000))
                await asyncio.sleep(2 ** attempt)
                continue
            if response.status_code == 429 or response.status_code >= 500:
                if attempt == self.max_retries:
                    break
                retry_after = response.headers.get("retry-after", "")
                wait = float(retry_after) if retry_after.replace(".", "").isdigit() else 2 ** (attempt + 1)
                if wait > 60:
                    break  # a daily quota, not a burst limit: stop and let the caller resume later
                await asyncio.sleep(wait)
                continue
            break
        latency_ms = int((monotonic() - started) * 1000)
        if response is None or response.status_code != 200:
            detail = response.text[:300] if response is not None else "no response"
            code = response.status_code if response is not None else "n/a"
            return AnalystReview(**base, status="FAILED", error=f"{code}: {detail}", latency_ms=latency_ms)

        payload = response.json()
        usage = payload.get("usage") or {}
        choice = (payload.get("choices") or [{}])[0]
        meta = {
            "input_tokens": usage.get("prompt_tokens", 0),
            "output_tokens": usage.get("completion_tokens", 0),
            "latency_ms": latency_ms,
            "served_by": payload.get("model"),
        }
        content = (choice.get("message") or {}).get("content") or ""
        if choice.get("finish_reason") == "content_filter":
            return AnalystReview(**base, **meta, status="REFUSED", error="content filter")
        try:
            output = parse_json_output(content)
        except (ValueError, ValidationError) as exc:
            return AnalystReview(**base, **meta, status="INVALID_OUTPUT", error=f"{exc}"[:500])
        grounding = check_grounding(output, facts)
        return AnalystReview(**base, **meta, status="COMPLETED", output=output, grounding=grounding.as_dict())


def build_analyst(
    provider: str,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    effort: str = "low",
) -> Analyst:
    if provider == "anthropic":
        return ClaudeAnalyst(model=model or "claude-opus-5-5", effort=effort)
    if provider not in PROVIDER_DEFAULTS:
        raise ValueError(f"unknown analyst provider {provider!r}; use {', '.join([*PROVIDER_DEFAULTS, 'anthropic'])}")
    defaults = PROVIDER_DEFAULTS[provider]
    if "key_env" in defaults and not api_key:
        api_key = os.getenv(defaults["key_env"])
        if not api_key:
            raise ValueError(f"{defaults['key_env']} is not set (free key: {defaults['key_url']})")
    model = model or defaults["model"]
    # gpt-oss models reason before answering; low effort keeps free-tier token use down.
    extra = {"reasoning_effort": "low"} if provider == "groq" and model.startswith("openai/gpt-oss") else None
    return OpenAICompatibleAnalyst(model, base_url or defaults["base_url"], api_key, extra_body=extra,
                                   structured=defaults.get("structured", True))
