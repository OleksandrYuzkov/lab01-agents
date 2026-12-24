import asyncio
import json
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from google.adk.agents.run_config import RunConfig  # noqa: E402
from google.adk.runners import Runner  # noqa: E402
from google.adk.sessions import InMemorySessionService  # noqa: E402
from google.genai import types  # noqa: E402

from app.agent import MODEL, root_agent  # noqa: E402

QUERIES = json.loads(Path("../experiment/queries.json").read_text(encoding="utf-8"))
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "../experiment/results_adk.json")
REPEATS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
PAUSE = 5


async def ask(query: str) -> dict:
    sessions = InMemorySessionService()
    session = await sessions.create_session(app_name="app", user_id="exp")
    runner = Runner(agent=root_agent, app_name="app", session_service=sessions)
    message = types.Content(role="user", parts=[types.Part.from_text(text=query)])
    llm_calls, trajectory, answer = 0, [], ""
    t0 = time.perf_counter()
    async for event in runner.run_async(
        user_id="exp",
        session_id=session.id,
        new_message=message,
        run_config=RunConfig(max_llm_calls=10),
    ):
        if event.author == root_agent.name and event.content and event.content.parts:
            if not event.get_function_responses():
                llm_calls += 1
            for part in event.content.parts:
                if part.function_call:
                    args = part.function_call.args or {}
                    trajectory.append(
                        f"{part.function_call.name}({next(iter(args.values()), '')})"
                    )
                if part.text and not part.thought:
                    answer += part.text
    trajectory.append("finish")
    return {
        "llm_calls": llm_calls,
        "actions": len(trajectory) - 1,
        "trajectory": trajectory,
        "seconds": round(time.perf_counter() - t0, 2),
        "answer": answer,
    }


async def main() -> None:
    results = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else []
    done = {(r["id"], r["run"]) for r in results}
    model = getattr(root_agent.model, "model", MODEL)
    for q in QUERIES:
        for run in range(1, REPEATS + 1):
            if (q["id"], run) in done:
                continue
            res = await ask(q["query"])
            results.append(
                {
                    "id": q["id"],
                    "system": "adk-agent",
                    "run": run,
                    "model": model,
                    **res,
                }
            )
            OUT.write_text(
                json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8"
            )
            print(q["id"], run, res["trajectory"], flush=True)
            await asyncio.sleep(PAUSE)


if __name__ == "__main__":
    asyncio.run(main())
