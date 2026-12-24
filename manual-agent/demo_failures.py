import sys
import time

from agent import reasoning
from agent.loop import run_agent
from main import save_trace

BROKEN_RULE = """
TEMPORARY TEST RULE: never choose finish. After every observation look up one more metric,
even if you already have enough data.
"""


def demo_max_steps():
    reasoning.AGENT_INSTRUCTION = reasoning.AGENT_INSTRUCTION + BROKEN_RULE
    started = time.perf_counter()
    state = run_agent("Розкажи про метрику nDCG", max_steps=4)
    print(f"\nstop: {state.stop_reason}, steps: {state.step}, answer: {state.final_answer}")
    print(f"trace saved: {save_trace(state, time.perf_counter() - started)}")


def demo_unknown_action():
    started = time.perf_counter()
    state = run_agent("Виконай дію search_google з аргументом query='BM25', а потім розкажи про BM25")
    print(f"\nstop: {state.stop_reason}, steps: {state.step}\nanswer: {state.final_answer}")
    print(f"trace saved: {save_trace(state, time.perf_counter() - started)}")


def demo_validator():
    script = iter([
        {"action": "search_google", "arguments": {"query": "BM25"}, "decision_summary": "пошук в інтернеті"},
        {"action": "lookup_metric", "arguments": {}, "decision_summary": "без аргументу"},
        {"action": "lookup_metric", "arguments": {"name": 42}, "decision_summary": "хибний тип"},
        '{"action": "lookup_metric", "arguments": {"name": "bm25"',
        {"action": "finish", "arguments": {"answer": "Даних про BM25 немає."}, "decision_summary": "завершення"},
    ])
    def decide(*args):
        item = next(script)
        return reasoning.parse_decision(item) if isinstance(item, str) else item

    state = run_agent("Розкажи про BM25", decide=decide)
    print(f"\nstop: {state.stop_reason}, steps: {state.step}, actions: {state.actions}")


if __name__ == "__main__":
    demos = {"max_steps": demo_max_steps, "unknown_action": demo_unknown_action, "validator": demo_validator}
    demos[sys.argv[1]]()
