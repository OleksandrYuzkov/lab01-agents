import pytest

from agent.errors import DecisionError
from agent.validator import validate_decision


def test_valid_lookup_passes():
    validate_decision({"action": "lookup_metric", "arguments": {"name": "mrr"}})


def test_unknown_action_rejected():
    with pytest.raises(DecisionError, match="unknown action"):
        validate_decision({"action": "search_google", "arguments": {"q": "ndcg"}})


def test_missing_argument_rejected():
    with pytest.raises(DecisionError, match="missing arguments"):
        validate_decision({"action": "lookup_metric", "arguments": {}})


def test_wrong_type_rejected():
    with pytest.raises(DecisionError, match="non-empty string"):
        validate_decision({"action": "lookup_metric", "arguments": {"name": 42}})
