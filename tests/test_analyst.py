import asyncio
from types import SimpleNamespace

import pytest

from app.analyst.client import AnalystReview, ClaudeAnalyst
from app.analyst.facts import build_facts
from app.analyst.grounding import check_grounding
from app.analyst.schema import AnalystOutput, Citation
from app.config import Settings
from app.orchestrator import ArenaOrchestrator
from app.strategies.registry import build_agent_configs
from tests.test_concurrency import FakeRepository


def output_citing(*citations):
    return AnalystOutput(
        signal="BUY", confidence=0.55, rationale="test",
        citations=[Citation(key=k, value=v) for k, v in citations],
    )


def test_grounding_accepts_exact_and_rounded_values(snapshot):
    facts = build_facts(snapshot, None)
    key = "price.return_5d_pct"
    report = check_grounding(output_citing((key, facts[key]), ("price.zscore_20d", round(facts["price.zscore_20d"], 2))), facts)
    assert report.fully_grounded and report.score == 1.0


def test_grounding_flags_invented_keys_and_wrong_values(snapshot):
    facts = build_facts(snapshot, None)
    report = check_grounding(
        output_citing(("price.rsi_14", 71.0), ("price.return_5d_pct", facts["price.return_5d_pct"] + 3)), facts
    )
    assert report.unknown_keys == ["price.rsi_14"]
    assert len(report.wrong_values) == 1
    assert report.grounded == 0 and not report.fully_grounded


def test_grounding_requires_at_least_two_citations(snapshot):
    facts = build_facts(snapshot, None)
    report = check_grounding(output_citing(("price.last_close", facts["price.last_close"])), facts)
    assert report.score == 1.0 and not report.fully_grounded


class FakeAnalyst:
    model = "fake-model"

    def __init__(self, fail=False):
        self.fail = fail
        self.calls = 0

    async def review(self, snapshot, signals, variant="with_agents"):
        self.calls += 1
        if self.fail:
            raise RuntimeError("provider down")
        facts = build_facts(snapshot, signals)
        output = output_citing(("price.last_close", facts["price.last_close"]), ("price.return_5d_pct", facts["price.return_5d_pct"]))
        return AnalystReview(model=self.model, prompt_version="test-v1", status="COMPLETED", output=output,
                             grounding=check_grounding(output, facts).as_dict())


class RecordingRepository(FakeRepository):
    def __init__(self, snapshot, agents):
        super().__init__(snapshot, agents)
        self.order = []
        self.review = None

    async def record_analyst_review(self, run_id, review):
        self.order.append("review")
        self.review = review

    async def complete_run(self, run_id, decision):
        self.order.append("complete")
        await super().complete_run(run_id, decision)


@pytest.mark.asyncio
async def test_analyst_review_is_stored_before_run_completes(snapshot):
    repository = RecordingRepository(snapshot, build_agent_configs())
    analyst = FakeAnalyst()
    await ArenaOrchestrator(repository, Settings(), analyst=analyst).run("run_test")
    assert analyst.calls == 1
    assert repository.order == ["review", "complete"]
    assert repository.review.grounding["fully_grounded"]


@pytest.mark.asyncio
async def test_analyst_failure_does_not_fail_or_change_the_run(snapshot):
    baseline = RecordingRepository(snapshot, build_agent_configs())
    await ArenaOrchestrator(baseline, Settings()).run("run_a")
    repository = RecordingRepository(snapshot, build_agent_configs())
    await ArenaOrchestrator(repository, Settings(), analyst=FakeAnalyst(fail=True)).run("run_b")
    assert repository.review.status == "FAILED"
    assert "provider down" in repository.review.error
    assert repository.decision == baseline.decision
    assert baseline.order == ["complete"]


class FakeMessages:
    def __init__(self, response):
        self.response = response
        self.kwargs = None

    async def parse(self, **kwargs):
        self.kwargs = kwargs
        return self.response


def fake_client(response):
    messages = FakeMessages(response)
    return SimpleNamespace(beta=SimpleNamespace(messages=messages)), messages


@pytest.mark.asyncio
async def test_claude_analyst_grounds_parsed_output(snapshot):
    facts = build_facts(snapshot, None)
    parsed = output_citing(("price.last_close", facts["price.last_close"]), ("price.fake", 1.0))
    response = SimpleNamespace(parsed_output=parsed, stop_reason="end_turn", model="claude-opus-5-5",
                               usage=SimpleNamespace(input_tokens=900, output_tokens=120))
    client, messages = fake_client(response)
    review = await ClaudeAnalyst(client=client).review(snapshot, [], "price_only")
    assert review.status == "COMPLETED"
    assert review.prompt_version == "price-only-v1"
    assert review.grounding["unknown_keys"] == ["price.fake"]
    assert messages.kwargs["output_format"] is AnalystOutput
    assert messages.kwargs["thinking"] == {"type": "adaptive"}


@pytest.mark.asyncio
async def test_claude_analyst_reports_refusal(snapshot):
    response = SimpleNamespace(parsed_output=None, stop_reason="refusal", model="claude-opus-5-5",
                               usage=SimpleNamespace(input_tokens=10, output_tokens=0))
    client, _ = fake_client(response)
    review = await ClaudeAnalyst(client=client).review(snapshot, [], "price_only")
    assert review.status == "REFUSED" and review.output is None
