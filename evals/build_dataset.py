"""Build the labelled eval set from real daily prices.

Source: the public S&P 500 daily OHLCV dataset (2013-02 to 2018-02) mirrored at
plotly/datasets. Each case is a 60-bar window plus the realised forward return
over the next HORIZON bars. The forward return is the ground truth, so no
hand-labelling is involved.

Leakage control: these dates are inside every modern model's training data, so a
model shown "AAPL, 2015-08-21" could recall what happened next. Every case is
therefore anonymised before it reaches a prompt: the ticker becomes "ASSET",
dates become day offsets, and prices are rescaled so the first close is 100.

Usage:
    python -m evals.build_dataset            # writes evals/data/cases.jsonl
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import random
from collections import defaultdict
from pathlib import Path
from urllib.request import urlopen

SOURCE_URL = "https://raw.githubusercontent.com/plotly/datasets/master/all_stocks_5yr.csv"
TICKERS = ["AAPL", "MSFT", "JPM", "XOM", "JNJ", "WMT", "NVDA", "BA", "NFLX", "GE"]
WINDOW = 60
HORIZON = 5
CASES_PER_TICKER = 20
# A forward move inside +/-LABEL_BAND is labelled HOLD. 1.5% over 5 days is
# roughly half of one weekly standard deviation for large caps, which keeps
# the three classes reasonably balanced.
LABEL_BAND = 0.015
SEED = 20261208
OUT = Path(__file__).parent / "data" / "cases.jsonl"


def label_for(forward_return: float) -> str:
    if forward_return > LABEL_BAND:
        return "BUY"
    if forward_return < -LABEL_BAND:
        return "SELL"
    return "HOLD"


def load_rows(url: str) -> dict[str, list[dict]]:
    with urlopen(url, timeout=120) as response:
        text = response.read().decode("utf-8")
    by_ticker: dict[str, list[dict]] = defaultdict(list)
    for row in csv.DictReader(io.StringIO(text)):
        if row["Name"] in TICKERS and all(row[key] for key in ("open", "high", "low", "close", "volume")):
            by_ticker[row["Name"]].append(row)
    for rows in by_ticker.values():
        rows.sort(key=lambda item: item["date"])
    return by_ticker


def build_cases(by_ticker: dict[str, list[dict]]) -> list[dict]:
    rng = random.Random(SEED)
    cases = []
    for ticker in TICKERS:
        rows = by_ticker[ticker]
        # Window ends are spaced so that no two cases from the same ticker share
        # a forward horizon (no label overlap), then sampled evenly over time.
        candidates = list(range(WINDOW, len(rows) - HORIZON, WINDOW // 2))
        chosen = sorted(rng.sample(candidates, CASES_PER_TICKER))
        for end in chosen:
            window = rows[end - WINDOW:end]
            base = float(window[0]["close"])
            scale = 100.0 / base
            bars = [
                {
                    "day": index - WINDOW + 1,
                    "open": round(float(row["open"]) * scale, 4),
                    "high": round(float(row["high"]) * scale, 4),
                    "low": round(float(row["low"]) * scale, 4),
                    "close": round(float(row["close"]) * scale, 4),
                    "volume": int(float(row["volume"])),
                }
                for index, row in enumerate(window)
            ]
            last_close = float(window[-1]["close"])
            future_close = float(rows[end - 1 + HORIZON]["close"])
            forward_return = future_close / last_close - 1
            cases.append(
                {
                    "case_id": f"{ticker.lower()}_{window[-1]['date']}",
                    # Kept for traceability only; never sent to a model.
                    "source": {"ticker": ticker, "as_of": window[-1]["date"]},
                    "bars": bars,
                    "forward_return": round(forward_return, 6),
                    "label": label_for(forward_return),
                }
            )
    return cases


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=SOURCE_URL)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    cases = build_cases(load_rows(args.url))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as handle:
        for case in cases:
            handle.write(json.dumps(case, separators=(",", ":")) + "\n")
    counts: dict[str, int] = defaultdict(int)
    for case in cases:
        counts[case["label"]] += 1
    print(f"wrote {len(cases)} cases to {args.out}: {dict(counts)}")


if __name__ == "__main__":
    main()
