# DeepAgentArena

DeepAgentArena is a small, auditable multi-agent trading **analysis** orchestrator. It executes 15 configured strategy agents across five deterministic strategy implementations, optionally adds an LLM analyst whose every cited number is checked against stored data, and renders their real backend state as a React Flow graph.

The AI engineering focus of the project is **evaluation**: an offline harness measures, on 200 labelled historical windows, whether the LLM analyst is schema-valid, grounded, calibrated and actually better than the rule-based agents and a trivial baseline. See [LLM analyst and evaluation](#llm-analyst-and-evaluation).

The application does not place trades. Synthetic runs are clearly labelled. Live runs only fetch and persist market snapshots from optional provider adapters.

## What is real

1. `POST /runs` persists one immutable market snapshot, one run, fifteen pending agent execution rows, and the first durable event.
2. A separate worker claims pending runs from PostgreSQL using `FOR UPDATE SKIP LOCKED`.
3. LangGraph dynamically fans out fifteen worker states with `Send` and combines outputs through reducers.
4. Each completed agent stores its signal, confidence, reason, latency, attempts, and input snapshot hash.
5. The deterministic aggregator stores every weighted contribution and the formula version.
6. WebSocket clients receive ordered events that are replayed from PostgreSQL after reconnect.
7. React Flow contains no business-state simulator. It reloads every node from `GET /runs/{id}`.
8. `python -m app.audit <run_id>` recalculates and verifies a stored final decision.

## Architecture

```text
React Flow UI
   │ HTTP + WebSocket
   ▼
FastAPI ── in-memory encrypted credential vault
   │ persists snapshot and pending run
   ▼
PostgreSQL ◄──────── separate worker
   │                      │
   │ ordered events       ▼
   └────────────── LangGraph fan-out
                           │
                    15 strategy agents
                           │
                    deterministic aggregate
                           │
              optional LLM analyst (advisory, grounded)
                           │
                     run completed
```

## Agent matrix

| Strategy implementation | Conservative | Balanced | Aggressive |
| --- | ---: | ---: | ---: |
| Momentum | 1 | 1 | 1 |
| Trend | 1 | 1 | 1 |
| Mean reversion | 1 | 1 | 1 |
| Volatility | 1 | 1 | 1 |
| Risk | 1 | 1 | 1 |

This produces fifteen independently tracked agent executions while keeping one reusable interface per strategy.

## LLM analyst and evaluation

### The analyst

When `ANALYST_ENABLED=true`, the LangGraph gets one extra node between the deterministic aggregate and run completion (`app/analyst/`). It sends an LLM a **FACTS table**: named values computed from the stored snapshot (5-day return, 20-day z-score, volatility, drawdown and so on), plus each agent's signal and confidence. It also sends the agents' reasons. It asks for a structured answer with these fields:

```text
signal      BUY | HOLD | SELL
confidence  probability the signal is correct
rationale   2-4 sentences
citations   2-6 entries of {key, value} copied from FACTS
```

Design choices:

* **Free by default, provider-agnostic.** One adapter speaks the OpenAI chat-completions protocol. The same code therefore runs against **Ollama Cloud** (the default: a free account and no install), a local Ollama model, or the **Groq free tier**. An optional Claude adapter exists for paid comparisons. Pick with `ANALYST_PROVIDER=ollama|groq|anthropic`.
* **Validated output.** Where the provider supports it, the request carries the Pydantic JSON schema as a constrained-output format. Where it doesn't, as on Ollama Cloud, the schema goes into the prompt instead. Either way, the answer is validated with Pydantic after stripping any reasoning tags or code fences. Anything that still fails is recorded as `INVALID_OUTPUT`, and it's never dropped. How often a model fails here is one of the things the eval measures.
* **Mechanical grounding check.** Each citation must name a key that exists in FACTS, and its value must match the computed one within rounding tolerance (`app/analyst/grounding.py`). A made-up key or a wrong number counts as a hallucinated citation. This is a deterministic check, not an LLM judge.
* **Advisory only.** The analyst never changes the audited aggregate decision. If it times out or the provider is down, the run still completes and the review is stored as `FAILED`.
* **Fully audited.** The `analyst_reviews` table stores the model requested, the model the provider reports serving it, the prompt version, output, citations, grounding report, tokens and latency. The `analyst_completed` event is written before `run_completed`, so live clients always see it.
* **Versioned prompts.** Any wording change bumps the version string, so stored reviews and eval results always point to the exact prompt that produced them.

### The eval set

`evals/build_dataset.py` builds 200 cases from real daily S&P 500 prices (10 large caps across sectors, 2013-2018, public dataset). Each case is a 60-bar window. Its label is the **realised forward 5-day return**: BUY above +1.5%, SELL below -1.5%, otherwise HOLD. The labels are objective, so no hand-labelling is needed. Forward horizons never overlap within a ticker.

**Leakage control.** These dates fall inside any modern model's training data, so the model could recall what happened next. To prevent that, every case is anonymised before it reaches a prompt: the ticker becomes `ASSET`, dates become day offsets, and prices are rescaled so the window starts at 100.

### The harness

`python -m evals.run_eval` scores four systems on the same cases:

| System | What it is |
| --- | --- |
| `always_hold` | Trivial majority-class baseline |
| `aggregator` | The existing 15-agent weighted vote |
| `llm:with_agents` | The analyst with the price facts and all agent outputs |
| `llm:price_only` | Ablation: the same analyst without the agents |

It reports these metrics:

* Accuracy and macro-F1.
* Directional hit rate: of the BUY or SELL calls made, the share where the price moved that way.
* Long-short return: the mean 5-day return after BUY calls minus that after SELL calls.
* Schema-valid rate, fully-grounded rate, citation accuracy and hallucinated-citation count.
* Brier score and expected calibration error of the stated confidence.
* Agreement with the aggregator.
* Cost per 1,000 reviews, and p50/p95 latency.

Accuracy differences between systems come with paired 95% bootstrap intervals, so a gap of a few points on 200 cases is not reported as a win.

Every LLM response is cached under `evals/cache/`, keyed by model, prompt version and exact prompt text. Re-running costs nothing, and anyone can reproduce the published table from the committed cache. Failed calls are not cached, so when a free-tier quota stops a run, running the same command again resumes from where it stopped.

**Default: Ollama Cloud (free account, nothing to install).** Sign up at ollama.com (no card), create a key under Settings → API keys, and run:

```bash
pip install -e ".[test]"
export OLLAMA_API_KEY=...
python -m evals.run_eval --offline          # baselines only, no API calls
python -m evals.run_eval --limit 5          # smoke test
python -m evals.run_eval --sample 60        # 60 cases spread over all tickers and dates
python -m evals.run_eval                    # all 200 cases, both variants
python -m evals.run_eval --model <other-cloud-model>   # compare another hosted model
```

The default model is `gpt-oss:120b`; see ollama.com/search?c=cloud for the current list. Ollama Cloud models don't support constrained output, so the JSON schema goes into the system prompt, and the answer is validated with Pydantic. That makes schema validity a real metric here rather than a guarantee. Ollama doesn't publish its free-plan limits (it uses session and weekly usage caps), so start with `--sample 60`. If a run stops on a quota, re-running the same command resumes from the cache.

**Alternatives:** `--provider ollama` runs a local model with no limits. `--provider groq` uses Groq's free tier (`GROQ_API_KEY`; about 200K tokens per day, so `--sample 60 --rpm 25 --tpm 7000` fits in one day). `--provider anthropic` is the paid option.

To enable the analyst in the running app, set `ANALYST_ENABLED=true` and `OLLAMA_API_KEY` before `docker compose up`. Set `ANALYST_PROVIDER` to use a different provider.

### Results

Baselines (deterministic, reproducible with `--offline`):

| System | Accuracy | Macro-F1 | Directional hit rate | Long-short 5d return |
| --- | ---: | ---: | ---: | ---: |
| always_hold | 47.5% | 0.215 | n/a (0 calls) | n/a |
| aggregator | 46.5% | 0.372 | 50.8% (59 calls) | +0.06 pp |

The 15-agent aggregator is **no better than always predicting HOLD**. Its BUY and SELL calls point the right way about as often as a coin flip. That is the expected result for textbook technical rules on large caps over a 5-day horizon, and it sets the bar the LLM analyst has to clear.

LLM results are written to `evals/results/<provider>-<model>.md` by a full run.

## Run locally

```bash
docker compose up --build
```

Open `http://localhost:5173`.

The default path uses deterministic synthetic data. No external credential is required.

## Live provider credentials

The API supports two optional adapters:

* Alpha Vantage
* Twelve Data

A credential is encrypted before being held in API process memory, expires after the configured TTL, is never stored in PostgreSQL, and disappears on restart. This does not protect against compromise of the running API process because that process also owns the encryption key.

## Auditable calculation

Each successful agent maps to a numeric signal:

```text
BUY = 1
HOLD = 0
SELL = -1
```

The final score is:

```text
sum(signal value × confidence × strategy weight)
───────────────────────────────────────────────
       sum(confidence × strategy weight)
```

A score above `0.25` is `BUY`, below `-0.25` is `SELL`, otherwise `HOLD`. At least ten successful agents are required.

Verify a completed run:

```bash
DATABASE_URL=postgresql+asyncpg://agentarena:agentarena@localhost:5432/agentarena \
python -m app.audit run_example
```

## API

```text
POST   /sessions/{session_id}/credentials
DELETE /sessions/{session_id}/credentials/{provider}
POST   /runs
GET    /runs/{run_id}
GET    /runs/{run_id}/events
GET    /runs/{run_id}/explain
GET    /runs/{run_id}/replay
WS     /runs/{run_id}/events/ws
GET    /health
GET    /ready
```

## Tests

```bash
pip install -e ".[test]"
pytest -q
```

CI runs unit tests, a PostgreSQL integration test, a real LangGraph concurrency test with controlled slow strategies, a credential sentinel scan, and the frontend production build.

## Honest limitations

* The credential vault is process-local and therefore requires one API process or session affinity.
* WebSocket delivery polls durable events instead of using a distributed pubsub layer.
* The worker is deliberately single-process in the default Compose deployment. Row claiming is safe for multiple workers, but automatic recovery of a worker that crashes mid-run is not implemented yet.
* There is no user authentication, tenant authorization, trading, portfolio accounting, or order execution.
* External provider availability and free-tier limits are outside this repository's control.
* The eval set is 200 cases from 10 large caps over one five-year period. Confidence intervals are correspondingly wide, and results may not hold for other assets or market regimes.
* Anonymisation removes names and dates, but a model could still in principle recognise a distinctive price path. The `price_only` ablation and the comparison with the rule-based agents help bound this; they do not prove it never happens.
* The analyst runs once per run, sequentially after the aggregate, so it adds its own latency to the run time.

## Resume claims after CI passes

* Built an evaluation harness for an LLM trading analyst over 200 leakage-controlled historical cases labelled by realised forward returns. It measures schema validity, citation grounding against stored data, calibration (Brier/ECE), cost and latency, with paired bootstrap confidence intervals against a 15-agent rule-based baseline and a trivial baseline. Fill in the headline numbers from `evals/results/` once the full run is done.
* Added a provider-agnostic LLM analyst node (Ollama Cloud, local Ollama or Groq) to a LangGraph pipeline, using schema-validated JSON output and a deterministic hallucination check on every cited figure. Each review is persisted with its prompt version, served model, tokens and latency, and analyst failures are isolated so they never affect the audited decision.
* Engineered a configuration-driven coordination layer executing 15 strategy agents concurrently through LangGraph fan-out and typed shared state, with retries, failure isolation, and quorum-based completion.
* Built an auditable decision pipeline persisting market snapshots, per-agent outputs, weighted contributions, and aggregation versions in PostgreSQL, enabling deterministic replay of every result.
* Implemented TTL-bound encrypted in-memory credential handling for two market-data providers and streamed ordered execution events across multiple React Flow sessions through WebSockets with reconnect replay.
