"""Pure metric functions for the analyst eval. No I/O, so they are unit tested."""
from __future__ import annotations

import random
from statistics import mean

LABELS = ("BUY", "HOLD", "SELL")


def accuracy(predictions: list[str], labels: list[str]) -> float:
    return mean(1.0 if p == y else 0.0 for p, y in zip(predictions, labels)) if labels else 0.0


def macro_f1(predictions: list[str], labels: list[str]) -> float:
    scores = []
    for cls in LABELS:
        tp = sum(1 for p, y in zip(predictions, labels) if p == cls and y == cls)
        fp = sum(1 for p, y in zip(predictions, labels) if p == cls and y != cls)
        fn = sum(1 for p, y in zip(predictions, labels) if p != cls and y == cls)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return mean(scores)


def directional_hit_rate(predictions: list[str], forward_returns: list[float]) -> tuple[float | None, int]:
    """Of the BUY/SELL calls made, the share where the price moved that way at all."""
    calls = [(p, r) for p, r in zip(predictions, forward_returns) if p != "HOLD"]
    if not calls:
        return None, 0
    hits = sum(1 for p, r in calls if (p == "BUY" and r > 0) or (p == "SELL" and r < 0))
    return hits / len(calls), len(calls)


def long_short_return(predictions: list[str], forward_returns: list[float]) -> float | None:
    """Mean forward return of BUY calls minus that of SELL calls, in percent. Positive is useful."""
    buys = [r for p, r in zip(predictions, forward_returns) if p == "BUY"]
    sells = [r for p, r in zip(predictions, forward_returns) if p == "SELL"]
    if not buys or not sells:
        return None
    return (mean(buys) - mean(sells)) * 100


def brier(confidences: list[float], correct: list[bool]) -> float:
    return mean((c - (1.0 if ok else 0.0)) ** 2 for c, ok in zip(confidences, correct)) if correct else 0.0


def expected_calibration_error(confidences: list[float], correct: list[bool], bins: int = 5) -> float:
    total = len(correct)
    if not total:
        return 0.0
    error = 0.0
    for index in range(bins):
        low, high = index / bins, (index + 1) / bins
        members = [
            (c, ok) for c, ok in zip(confidences, correct)
            if low <= c < high or (index == bins - 1 and c == 1.0)
        ]
        if members:
            avg_conf = mean(c for c, _ in members)
            avg_acc = mean(1.0 if ok else 0.0 for _, ok in members)
            error += len(members) / total * abs(avg_conf - avg_acc)
    return error


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def bootstrap_accuracy_delta(
    a: list[str], b: list[str], labels: list[str], samples: int = 2000, seed: int = 7
) -> tuple[float, float, float]:
    """Accuracy(a) - accuracy(b) with a paired 95% bootstrap interval over cases."""
    rng = random.Random(seed)
    n = len(labels)
    point = accuracy(a, labels) - accuracy(b, labels)
    deltas = []
    for _ in range(samples):
        idx = [rng.randrange(n) for _ in range(n)]
        deltas.append(
            accuracy([a[i] for i in idx], [labels[i] for i in idx])
            - accuracy([b[i] for i in idx], [labels[i] for i in idx])
        )
    deltas.sort()
    return point, deltas[int(0.025 * samples)], deltas[int(0.975 * samples) - 1]
