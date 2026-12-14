from agent.environment import NOT_FOUND, list_metrics_by_type, lookup_metric, normalize_name


def test_lookup_existing_metric():
    result = lookup_metric("nDCG")
    assert result.startswith("ndcg:")
    assert "Järvelin" in result


def test_lookup_missing_metric():
    assert lookup_metric("f1-score").startswith(NOT_FOUND)


def test_normalize_variants():
    assert normalize_name(" Recall@10 ") == "recall-at-k"
    assert normalize_name("Hit_Rate") == "hit-rate"
    assert normalize_name("Mean Reciprocal Rank") == "mrr"


def test_list_metrics_by_type():
    assert list_metrics_by_type("rank aware") == "rank-aware: map, mrr, ndcg"
    assert list_metrics_by_type("unordered").startswith(NOT_FOUND)
