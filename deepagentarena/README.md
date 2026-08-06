# DeepAgentArena

DeepAgentArena is a small, auditable multi-agent trading **analysis** orchestrator. It executes 15 configured strategy agents across five deterministic strategy implementations and renders their real backend state as a React Flow graph.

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

## Resume claims after CI passes

* Engineered a configuration-driven coordination layer executing 15 strategy agents concurrently through LangGraph fan-out and typed shared state, with retries, failure isolation, and quorum-based completion.
* Built an auditable decision pipeline persisting market snapshots, per-agent outputs, weighted contributions, and aggregation versions in PostgreSQL, enabling deterministic replay of every result.
* Implemented TTL-bound encrypted in-memory credential handling for two market-data providers and streamed ordered execution events across multiple React Flow sessions through WebSockets with reconnect replay.
