from app.agent import INSTRUCTION, root_agent
from app.environment import NOT_FOUND, list_metrics_by_type, lookup_metric


def test_lookup_metric_found():
    assert lookup_metric("NDCG@10").startswith("ndcg:")


def test_lookup_metric_not_found():
    assert lookup_metric("rouge").startswith(NOT_FOUND)


def test_list_by_type():
    assert (
        list_metrics_by_type("set-based")
        == "set-based: hit-rate, precision-at-k, recall-at-k"
    )


def test_agent_has_only_two_tools():
    names = sorted(t.__name__ for t in root_agent.tools)
    assert names == ["list_metrics_by_type", "lookup_metric"]


def test_instruction_has_sections():
    for section in (
        "ROLE:",
        "PURPOSE:",
        "LANGUAGE:",
        "BEHAVIOR RULES:",
        "LIMITATIONS:",
    ):
        assert section in INSTRUCTION
