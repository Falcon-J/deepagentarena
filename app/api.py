from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect, status
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.database import Database
from app.domain import (
    CreateRunRequest,
    CreateRunResponse,
    CredentialRequest,
    DataMode,
    ProviderName,
    RunStatus,
)
from app.providers.registry import PROVIDERS
from app.repository import RunRepository
from app.replay import replay_run
from app.strategies.registry import build_agent_configs
from app.vault import CredentialNotFoundError, CredentialVault


settings = get_settings()
database = Database(settings)
repository = RunRepository(database.sessions)
vault = CredentialVault(settings.credential_ttl_seconds)


@asynccontextmanager
async def lifespan(_: FastAPI):
    await database.create_schema()
    yield
    await database.close()


app = FastAPI(title="DeepAgentArena", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=False,
    allow_methods=["*"] ,
    allow_headers=["*"] ,
)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/ready")
async def ready() -> dict[str, str]:
    async with database.engine.connect() as connection:
        await connection.exec_driver_sql("SELECT 1")
    return {"status": "ready"}


@app.post("/sessions/{session_id}/credentials", status_code=status.HTTP_201_CREATED)
async def put_credential(session_id: str, body: CredentialRequest) -> dict[str, str]:
    if body.provider == ProviderName.SYNTHETIC:
        raise HTTPException(status_code=422, detail="Synthetic provider does not require credentials.")
    expires_at = vault.put(session_id, body.provider, body.api_key)
    return {"provider": body.provider.value, "expires_at": expires_at.isoformat()}


@app.delete("/sessions/{session_id}/credentials/{provider}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_credential(session_id: str, provider: ProviderName) -> None:
    vault.delete(session_id, provider)


@app.post("/runs", response_model=CreateRunResponse, status_code=status.HTTP_202_ACCEPTED)
async def create_run(body: CreateRunRequest) -> CreateRunResponse:
    if body.data_mode == DataMode.SYNTHETIC and body.provider != ProviderName.SYNTHETIC:
        raise HTTPException(status_code=422, detail="Synthetic mode must use the synthetic provider.")
    if body.data_mode == DataMode.LIVE and body.provider == ProviderName.SYNTHETIC:
        raise HTTPException(status_code=422, detail="Live mode requires a live provider.")

    api_key: str | None = None
    if body.data_mode == DataMode.LIVE:
        if not body.session_id:
            raise HTTPException(status_code=422, detail="session_id is required for live mode.")
        try:
            api_key = vault.get(body.session_id, body.provider)
        except CredentialNotFoundError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc

    try:
        snapshot = await PROVIDERS[body.provider].get_snapshot(body.symbol, api_key)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Market provider failed: {exc}") from exc

    run_id, existing = await repository.create_run(
        client_request_id=body.client_request_id,
        snapshot=snapshot,
        agents=build_agent_configs(),
    )
    view = await repository.get_run_view(run_id)
    return CreateRunResponse(run_id=run_id, status=RunStatus(view["status"]), existing=existing)


@app.get("/runs/{run_id}")
async def get_run(run_id: str) -> dict:
    try:
        return await repository.get_run_view(run_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Run not found.") from exc


@app.get("/runs/{run_id}/events")
async def get_events(run_id: str, after_sequence: int = Query(default=0, ge=0)) -> list[dict]:
    events = await repository.list_events(run_id, after_sequence)
    return [event.model_dump(mode="json") for event in events]


@app.get("/runs/{run_id}/explain")
async def explain_run(run_id: str) -> dict:
    try:
        return await repository.get_explanation(run_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Run not found.") from exc


@app.get("/runs/{run_id}/replay")
async def replay(run_id: str) -> dict:
    try:
        result = await replay_run(repository, run_id)
        return result.model_dump(mode="json")
    except KeyError as exc:
        raise HTTPException(status_code=409, detail="Run is not complete or does not exist.") from exc


@app.websocket("/runs/{run_id}/events/ws")
async def run_events(websocket: WebSocket, run_id: str, after_sequence: int = 0) -> None:
    await websocket.accept()
    cursor = max(0, after_sequence)
    try:
        while True:
            events = await repository.list_events(run_id, cursor)
            for event in events:
                await websocket.send_json(event.model_dump(mode="json"))
                cursor = event.sequence
            if await repository.is_terminal(run_id) and not events:
                await websocket.close(code=1000)
                return
            await asyncio.sleep(settings.event_poll_interval_seconds)
    except (WebSocketDisconnect, RuntimeError):
        return
