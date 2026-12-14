from agent.loop import run_agent


def scripted(decisions):
    queue = list(decisions)

    def decide(goal, observations, step, max_steps):
        return queue.pop(0)

    return decide


def test_finishes_on_finish():
    decide = scripted([
        {"action": "lookup_metric", "arguments": {"name": "mrr"}, "decision_summary": "need mrr"},
        {"action": "finish", "arguments": {"answer": "MRR це ..."}, "decision_summary": "done"},
    ])
    state = run_agent("Що таке MRR?", decide=decide, verbose=False)
    assert state.stop_reason == "finish"
    assert state.llm_calls == 2
    assert state.actions == 1
    assert state.observations[0].startswith("mrr:")


def test_stops_at_max_steps():
    def never_finish(goal, observations, step, max_steps):
        return {"action": "lookup_metric", "arguments": {"name": "ndcg"}}

    state = run_agent("loop", decide=never_finish, max_steps=4, verbose=False)
    assert state.stop_reason == "max_steps"
    assert state.step == 4


def test_unknown_action_becomes_observation():
    decide = scripted([
        {"action": "delete_all_files", "arguments": {}},
        {"action": "finish", "arguments": {"answer": "ok"}},
    ])
    state = run_agent("x", decide=decide, verbose=False)
    assert state.observations[0].startswith("ERROR: unknown action")
    assert state.trace[0]["action"] == "rejected"
    assert state.stop_reason == "finish"


def test_invalid_json_becomes_observation():
    from agent.errors import DecisionError
    from agent.reasoning import parse_decision

    calls = iter(["not json", '{"action": "finish", "arguments": {"answer": "ok"}}'])

    def decide(goal, observations, step, max_steps):
        return parse_decision(next(calls))

    state = run_agent("x", decide=decide, verbose=False)
    assert state.observations[0].startswith("ERROR: invalid JSON")
    assert state.stop_reason == "finish"
    assert issubclass(DecisionError, Exception)


def test_stops_at_max_llm_calls():
    def bad(goal, observations, step, max_steps):
        return {"action": "unknown"}

    state = run_agent("x", decide=bad, max_steps=10, max_llm_calls=3, verbose=False)
    assert state.stop_reason == "max_llm_calls"
    assert state.llm_calls == 3
