import json
import sys
import time
from pathlib import Path

from agent.loop import run_agent
from agent.reasoning import MODEL
from baseline import one_shot_answer

QUERIES = json.loads(Path("../experiment/queries.json").read_text(encoding="utf-8"))
OUT = Path("../experiment/results_manual.json")
REPEATS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
PAUSE = 5


def main() -> None:
    results = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else []
    done = {(r["id"], r["system"], r["run"]) for r in results}
    for q in QUERIES:
        for run in range(1, REPEATS + 1):
            if (q["id"], "one-shot", run) not in done:
                t0 = time.perf_counter()
                answer = one_shot_answer(q["query"])
                results.append({"id": q["id"], "system": "one-shot", "run": run, "model": MODEL,
                                "llm_calls": 1, "actions": 0, "trajectory": [],
                                "seconds": round(time.perf_counter() - t0, 2), "answer": answer})
                time.sleep(PAUSE)
            if (q["id"], "manual-agent", run) not in done:
                t0 = time.perf_counter()
                state = run_agent(q["query"], verbose=False)
                trajectory = [f"{r['action']}({next(iter((r['arguments'] or {}).values()), '')})"
                              if r["action"] != "finish" else "finish" for r in state.trace]
                results.append({"id": q["id"], "system": "manual-agent", "run": run, "model": MODEL,
                                "llm_calls": state.llm_calls, "actions": state.actions,
                                "stop_reason": state.stop_reason, "trajectory": trajectory,
                                "seconds": round(time.perf_counter() - t0, 2),
                                "answer": state.final_answer})
                time.sleep(PAUSE)
            OUT.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
            print(q["id"], run, "ok", flush=True)


if __name__ == "__main__":
    main()
