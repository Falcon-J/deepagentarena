from __future__ import annotations

import argparse
import asyncio
import json

from app.config import get_settings
from app.database import Database
from app.replay import replay_run
from app.repository import RunRepository


async def main(run_id: str) -> int:
    database = Database(get_settings())
    repository = RunRepository(database.sessions)
    try:
        result = await replay_run(repository, run_id)
        print(json.dumps(result.model_dump(mode="json"), indent=2))
        return 0 if result.matches else 1
    finally:
        await database.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Replay and verify a completed run.")
    parser.add_argument("run_id")
    args = parser.parse_args()
    raise SystemExit(asyncio.run(main(args.run_id)))
