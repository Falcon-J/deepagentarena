import pytest

from evals import metrics
from evals.run_eval import evaluate, load_cases, to_markdown
from tests.test_analyst import FakeAnalyst


def test_metrics_on_a_hand_checked_example():
    preds = ["BUY", "SELL", "HOLD", "BUY"]
    labels = ["BUY", "HOLD", "HOLD", "SELL"]
    returns = [0.03, -0.01, 0.0, -0.02]
    assert metrics.accuracy(preds, labels) == 0.5
    hit, calls = metrics.directional_hit_rate(preds, returns)
    assert calls == 3 and hit == pytest.approx(2 / 3)
    assert metrics.long_short_return(preds, returns) == pytest.approx(1.5)
    assert metrics.brier([1.0, 0.0], [True, False]) == 0.0
    assert metrics.expected_calibration_error([0.9, 0.9], [True, False]) == pytest.approx(0.4)


def test_bootstrap_delta_of_identical_systems_is_zero():
    labels = ["BUY", "HOLD", "SELL"] * 10
    point, low, high = metrics.bootstrap_accuracy_delta(labels, labels, labels, samples=200)
    assert point == low == high == 0


def test_dataset_is_anonymised_and_labelled():
    cases = load_cases()
    assert len(cases) == 200
    for case in cases[:20]:
        assert case["label"] in metrics.LABELS
        assert case["bars"][0]["close"] == pytest.approx(100, abs=0.01)
        assert "date" not in case["bars"][0]


@pytest.mark.asyncio
async def test_harness_scores_baselines_and_llm_variants():
    cases = load_cases(limit=12)
    report = await evaluate(cases, FakeAnalyst(), "low", use_cache=False)
    assert set(report["systems"]) == {"always_hold", "aggregator", "llm:with_agents", "llm:price_only"}
    llm = report["systems"]["llm:with_agents"]
    assert llm["schema_valid_rate"] == 1.0
    assert llm["fully_grounded_rate"] == 1.0
    assert "llm:with_agents vs aggregator" in report["comparisons"]
    assert "| llm:price_only |" in to_markdown(report)


@pytest.mark.asyncio
async def test_rate_limiter_spaces_requests():
    import asyncio
    from time import monotonic

    from evals.run_eval import RateLimiter

    limiter = RateLimiter(rpm=600)  # one slot every 0.1 s
    started = monotonic()
    await asyncio.gather(*(limiter.wait(100) for _ in range(4)))
    assert monotonic() - started >= 0.29
