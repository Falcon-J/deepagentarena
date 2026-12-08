"""Evaluate the LLM analyst against labelled historical windows.

Systems compared on the same 200 cases:
  always_hold   the trivial baseline (predicts the majority class)
  aggregator    the existing deterministic 15-agent weighted vote
  llm:<variant> the Claude analyst, with or without the agents' outputs

Every LLM response is cached under evals/cache/ keyed by model, effort, prompt
version and the exact prompt text, so a re-run costs nothing and anyone can
reproduce the published numbers from the committed cache.

Providers (all free except anthropic):
    ollama_cloud  Ollama's hosted models; free account and OLLAMA_API_KEY (default)
    ollama  local model, no key, no limits
    groq    free hosted tier; needs GROQ_API_KEY; daily token cap, so a full
            run spans a few days. Failed calls are not cached, so re-running
            the same command resumes where the quota stopped it.

Usage:
    python -m evals.run_eval --offline                          # baselines only
    python -m evals.run_eval --limit 5                          # smoke test, Ollama Cloud
    python -m evals.run_eval --sample 60                        # representative subset
    python -m evals.run_eval                                    # full run, Ollama Cloud
    python -m evals.run_eval --provider groq --sample 60 --rpm 25 --tpm 7000   # fits one day's free quota
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from time import monotonic
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from statistics import mean

from app.aggregation import aggregate_signals
from app.analyst.client import Analyst, AnalystReview, build_request
from app.analyst.prompt import SYSTEM_PROMPT, prompt_version
from app.domain import AgentSignal, DataMode, MarketSnapshot, PriceBar, ProviderName
from app.strategies.registry import STRATEGIES, build_agent_configs
from evals import metrics

ROOT = Path(__file__).parent
CASES = ROOT / "data" / "cases.jsonl"
CACHE = ROOT / "cache"
RESULTS = ROOT / "results"
VARIANTS = ("with_agents", "price_only")

# USD per million tokens (input, output), Claude API list prices as of 2026-11.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-fable-5-2": (8.00, 40.00),
}


def load_cases(path: Path = CASES, limit: int | None = None, sample: int | None = None) -> list[dict]:
    """--limit takes the first N cases (fast smoke test, first tickers only).
    --sample takes N cases spread evenly over every ticker and period, so a
    smaller run is still representative; it is deterministic, so repeat runs
    hit the same cases and the same cache entries."""
    with path.open() as handle:
        cases = [json.loads(line) for line in handle if line.strip()]
    if sample and sample < len(cases):
        by_ticker: dict[str, list[dict]] = {}
        for case in cases:
            by_ticker.setdefault(case["source"]["ticker"], []).append(case)
        per_ticker = max(1, sample // len(by_ticker))
        picked = []
        for group in by_ticker.values():
            step = len(group) / per_ticker
            picked += [group[int(i * step)] for i in range(per_ticker)]
        return picked[:sample]
    return cases[:limit] if limit else cases


def to_snapshot(case: dict) -> MarketSnapshot:
    # Anonymised: fixed fake symbol and epoch, so nothing identifies the asset or the period.
    epoch = datetime(2000, 1, 1, tzinfo=timezone.utc)
    bars = [
        PriceBar(
            timestamp=epoch + timedelta(days=bar["day"] + 100),
            open=Decimal(str(bar["open"])),
            high=Decimal(str(bar["high"])),
            low=Decimal(str(bar["low"])),
            close=Decimal(str(bar["close"])),
            volume=Decimal(bar["volume"]),
        )
        for bar in case["bars"]
    ]
    return MarketSnapshot(
        symbol="ASSET",
        mode=DataMode.SYNTHETIC,
        provider=ProviderName.SYNTHETIC,
        captured_at=epoch + timedelta(days=100),
        bars=bars,
        source_metadata={"eval_case": case["case_id"]},
    )


def run_agents(snapshot: MarketSnapshot) -> list[AgentSignal]:
    signals = []
    for agent in build_agent_configs():
        signal, confidence, reason = STRATEGIES[agent.strategy].evaluate(snapshot, agent)
        signals.append(
            AgentSignal(
                agent_id=agent.id, strategy=agent.strategy, profile=agent.profile, signal=signal,
                confidence=confidence, reason=reason, snapshot_hash=snapshot.sha256, latency_ms=0, attempts=1,
            )
        )
    return signals


class RateLimiter:
    """Spaces requests to stay under a provider's requests- and tokens-per-minute caps."""

    def __init__(self, rpm: float | None = None, tpm: float | None = None) -> None:
        self.rpm, self.tpm = rpm, tpm
        self.lock = asyncio.Lock()
        self.next_slot = 0.0

    async def wait(self, estimated_tokens: int) -> None:
        if not self.rpm and not self.tpm:
            return
        interval = max(60 / self.rpm if self.rpm else 0, estimated_tokens * 60 / self.tpm if self.tpm else 0)
        async with self.lock:
            now = monotonic()
            delay = max(0.0, self.next_slot - now)
            self.next_slot = max(now, self.next_slot) + interval
        if delay:
            await asyncio.sleep(delay)


def estimate_tokens(user_prompt: str) -> int:
    # About 4 characters per token, plus the system prompt, schema and answer.
    return (len(SYSTEM_PROMPT) + len(user_prompt)) // 4 + 700


def cache_key(model: str, effort: str, variant: str, user_prompt: str) -> str:
    material = json.dumps([model, effort, prompt_version(variant), SYSTEM_PROMPT, user_prompt])
    return hashlib.sha256(material.encode()).hexdigest()[:24]


async def review_with_cache(
    analyst: Analyst, effort: str, snapshot: MarketSnapshot, signals: list[AgentSignal], variant: str,
    semaphore: asyncio.Semaphore, use_cache: bool = True, limiter: RateLimiter | None = None,
) -> tuple[AnalystReview, bool]:
    _, user_prompt = build_request(snapshot, signals, variant)
    path = CACHE / f"{cache_key(analyst.model, effort, variant, user_prompt)}.json"
    if use_cache and path.exists():
        return AnalystReview.model_validate_json(path.read_text()), True
    async with semaphore:
        if limiter:
            await limiter.wait(estimate_tokens(user_prompt))
        review = await analyst.review(snapshot, signals, variant)
    if use_cache and review.status != "FAILED":  # do not cache transient errors
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_text(review.model_dump_json(indent=1))
    return review, False


def score_system(predictions: list[str], cases: list[dict]) -> dict:
    labels = [case["label"] for case in cases]
    returns = [case["forward_return"] for case in cases]
    hit_rate, calls = metrics.directional_hit_rate(predictions, returns)
    return {
        "accuracy": metrics.accuracy(predictions, labels),
        "macro_f1": metrics.macro_f1(predictions, labels),
        "directional_hit_rate": hit_rate,
        "directional_calls": calls,
        "long_short_return_pct": metrics.long_short_return(predictions, returns),
        "prediction_mix": {label: predictions.count(label) for label in metrics.LABELS},
    }


def score_llm(reviews: list[AnalystReview], cases: list[dict], aggregator: list[str]) -> dict:
    n = len(reviews)
    # A review that failed or returned nothing counts as HOLD, the safe default,
    # so reliability problems show up as lost accuracy instead of being dropped.
    predictions = [r.output.signal if r.output else "HOLD" for r in reviews]
    labels = [case["label"] for case in cases]
    result = score_system(predictions, cases)
    valid = [(r, y) for r, y in zip(reviews, labels) if r.output is not None]
    grounded = [r.grounding for r, _ in valid if r.grounding]
    confidences = [r.output.confidence for r, _ in valid]
    correct = [r.output.signal == y for r, y in valid]
    costs = [
        (r.input_tokens * PRICES.get(r.model, (0, 0))[0] + r.output_tokens * PRICES.get(r.model, (0, 0))[1]) / 1e6
        for r in reviews
    ]
    latencies = [r.latency_ms for r in reviews if r.status == "COMPLETED"]
    result.update(
        {
            "schema_valid_rate": len(valid) / n if n else 0.0,
            "status_counts": {s: sum(1 for r in reviews if r.status == s) for s in ("COMPLETED", "INVALID_OUTPUT", "REFUSED", "FAILED")},
            "fully_grounded_rate": mean(1.0 if g["fully_grounded"] else 0.0 for g in grounded) if grounded else None,
            "citation_accuracy": (sum(g["grounded"] for g in grounded) / sum(g["total"] for g in grounded))
            if grounded and sum(g["total"] for g in grounded) else None,
            "hallucinated_citations": sum(len(g["unknown_keys"]) + len(g["wrong_values"]) for g in grounded),
            "total_citations": sum(g["total"] for g in grounded),
            "agreement_with_aggregator": metrics.accuracy(predictions, aggregator),
            "brier": metrics.brier(confidences, correct) if valid else None,
            "ece": metrics.expected_calibration_error(confidences, correct) if valid else None,
            "mean_confidence": mean(confidences) if confidences else None,
            "mean_input_tokens": mean(r.input_tokens for r in reviews),
            "mean_output_tokens": mean(r.output_tokens for r in reviews),
            "cost_per_1k_reviews_usd": mean(costs) * 1000 if costs else 0.0,
            "latency_p50_ms": metrics.percentile(latencies, 0.5),
            "latency_p95_ms": metrics.percentile(latencies, 0.95),
        }
    )
    return result


async def evaluate(
    cases: list[dict], analyst: Analyst | None, effort: str, variants: tuple[str, ...] = VARIANTS,
    concurrency: int = 8, use_cache: bool = True, limiter: RateLimiter | None = None,
) -> dict:
    snapshots = [to_snapshot(case) for case in cases]
    signals = [run_agents(snapshot) for snapshot in snapshots]
    agents = build_agent_configs()
    aggregator = [aggregate_signals(s, agents, failed_agents=0).decision.value for s in signals]
    labels = [case["label"] for case in cases]

    systems: dict[str, dict] = {
        "always_hold": score_system(["HOLD"] * len(cases), cases),
        "aggregator": score_system(aggregator, cases),
    }
    predictions: dict[str, list[str]] = {"always_hold": ["HOLD"] * len(cases), "aggregator": aggregator}
    per_case: dict[str, list[dict]] = {}

    if analyst is not None:
        semaphore = asyncio.Semaphore(concurrency)
        for variant in variants:
            outcomes = await asyncio.gather(
                *(review_with_cache(analyst, effort, snap, sig, variant, semaphore, use_cache, limiter)
                  for snap, sig in zip(snapshots, signals))
            )
            reviews = [review for review, _ in outcomes]
            name = f"llm:{variant}"
            systems[name] = score_llm(reviews, cases, aggregator)
            systems[name]["cache_hits"] = sum(1 for _, hit in outcomes if hit)
            predictions[name] = [r.output.signal if r.output else "HOLD" for r in reviews]
            per_case[name] = [
                {
                    "case_id": case["case_id"], "label": case["label"], "prediction": pred,
                    "status": review.status, "grounding": review.grounding,
                    "rationale": review.output.rationale if review.output else None,
                }
                for case, pred, review in zip(cases, predictions[name], reviews)
            ]

    comparisons = {}
    for name in predictions:
        if name.startswith("llm:"):
            for baseline in ("aggregator", "always_hold"):
                point, low, high = metrics.bootstrap_accuracy_delta(predictions[name], predictions[baseline], labels)
                comparisons[f"{name} vs {baseline}"] = {"accuracy_delta": point, "ci95": [low, high]}
    if "llm:with_agents" in predictions and "llm:price_only" in predictions:
        point, low, high = metrics.bootstrap_accuracy_delta(predictions["llm:with_agents"], predictions["llm:price_only"], labels)
        comparisons["llm:with_agents vs llm:price_only"] = {"accuracy_delta": point, "ci95": [low, high]}

    return {
        "cases": len(cases),
        "label_mix": {label: labels.count(label) for label in metrics.LABELS},
        "model": analyst.model if analyst else None,
        "effort": effort if analyst else None,
        "systems": systems,
        "comparisons": comparisons,
        "per_case": per_case,
    }


def _fmt(value, pct: bool = False, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if pct:
        return f"{value * 100:.1f}%"
    return f"{value:.{digits}f}" if isinstance(value, float) else str(value)


def to_markdown(report: dict) -> str:
    lines = [
        f"Cases: {report['cases']} ({', '.join(f'{k} {v}' for k, v in report['label_mix'].items())})"
        + (f" · model `{report['model']}` · effort `{report['effort']}`" if report["model"] else ""),
        "",
        "| System | Accuracy | Macro-F1 | Directional hit rate | Long-short 5d return |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, s in report["systems"].items():
        hit = f"{_fmt(s['directional_hit_rate'], pct=True)} ({s['directional_calls']} calls)"
        ls = "n/a" if s["long_short_return_pct"] is None else f"{s['long_short_return_pct']:+.2f} pp"
        lines.append(f"| {name} | {_fmt(s['accuracy'], pct=True)} | {_fmt(s['macro_f1'])} | {hit} | {ls} |")
    llm = {k: v for k, v in report["systems"].items() if k.startswith("llm:")}
    if llm:
        lines += [
            "",
            "| LLM variant | Schema-valid | Fully grounded | Citation accuracy | Hallucinated citations | Brier | ECE | Agrees with aggregator | Cost / 1k reviews | p50 / p95 latency |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for name, s in llm.items():
            lat = f"{_fmt(s['latency_p50_ms'], digits=0)} / {_fmt(s['latency_p95_ms'], digits=0)} ms"
            lines.append(
                f"| {name} | {_fmt(s['schema_valid_rate'], pct=True)} | {_fmt(s['fully_grounded_rate'], pct=True)} | "
                f"{_fmt(s['citation_accuracy'], pct=True)} | {s['hallucinated_citations']} / {s['total_citations']} | "
                f"{_fmt(s['brier'])} | {_fmt(s['ece'])} | {_fmt(s['agreement_with_aggregator'], pct=True)} | "
                f"${s['cost_per_1k_reviews_usd']:.2f} | {lat} |"
            )
    failed = sum(s.get("status_counts", {}).get("FAILED", 0) for s in report["systems"].values())
    if failed:
        lines += ["", f"**Incomplete run:** {failed} reviews failed and were scored as HOLD. Re-run to resume before quoting these numbers."]
    if report["comparisons"]:
        lines += ["", "| Comparison | Accuracy delta | 95% bootstrap CI |", "| --- | ---: | ---: |"]
        for name, c in report["comparisons"].items():
            lo, hi = c["ci95"]
            lines.append(f"| {name} | {c['accuracy_delta'] * 100:+.1f} pp | [{lo * 100:+.1f}, {hi * 100:+.1f}] pp |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--provider", default="ollama_cloud", choices=("ollama_cloud", "ollama", "groq", "anthropic"))
    parser.add_argument("--model", help="defaults: ollama_cloud gpt-oss:120b, ollama llama3.1:8b, groq openai/gpt-oss-20b")
    parser.add_argument("--base-url", help="override the provider's endpoint")
    parser.add_argument("--effort", default="low", help="anthropic only")
    parser.add_argument("--rpm", type=float, help="max requests per minute")
    parser.add_argument("--tpm", type=float, help="max tokens per minute (estimated)")
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    parser.add_argument("--limit", type=int, help="first N cases (smoke test)")
    parser.add_argument("--sample", type=int, help="N cases spread over all tickers and dates")
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--offline", action="store_true", help="baselines only; make no API calls")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--name", help="results file name (default: model-effort or 'baselines')")
    args = parser.parse_args()

    cases = load_cases(limit=args.limit, sample=args.sample)
    analyst = None
    if not args.offline:
        from app.analyst.client import build_analyst

        analyst = build_analyst(args.provider, model=args.model, base_url=args.base_url, effort=args.effort)
    limiter = RateLimiter(args.rpm, args.tpm)
    report = asyncio.run(
        evaluate(cases, analyst, args.effort, tuple(args.variants), args.concurrency, not args.no_cache, limiter)
    )
    slug = (analyst.model if analyst else "").replace("/", "_").replace(":", "_")
    name = args.name or ("baselines" if args.offline else f"{args.provider}-{slug}")
    if args.limit:
        name += f"-n{args.limit}"
    if args.sample:
        name += f"-s{args.sample}"
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(report, indent=1, default=str))
    markdown = to_markdown(report)
    (RESULTS / f"{name}.md").write_text(markdown + "\n")
    print(markdown)
    print(f"\nwrote {RESULTS / name}.json and .md")
    failed = sum(s.get("status_counts", {}).get("FAILED", 0) for s in report["systems"].values())
    if failed:
        print(f"\n{failed} reviews failed (often a free-tier quota). They were not cached: "
              "run the same command again later to resume, then the table is complete.")


if __name__ == "__main__":
    main()
