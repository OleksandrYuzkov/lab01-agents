"""Середовище агента: перевірені відомості про метрики якості пошуку і ранжування.

Детермінований код без LLM. Джерела фактів:
C. D. Manning, P. Raghavan, H. Schütze "Introduction to Information Retrieval" (2008), розділ 8;
K. Järvelin, J. Kekäläinen "Cumulated gain-based evaluation of IR techniques", ACM TOIS 20(4), 2002;
E. Voorhees "The TREC-8 Question Answering Track Report", TREC-8, 1999;
M. Deshpande, G. Karypis "Item-based top-N recommendation algorithms", ACM TOIS 22(1), 2004.
"""

import re

METRICS: dict[str, str] = {
    "precision-at-k": (
        "Precision@k: частка релевантних документів серед перших k результатів видачі. "
        "Не враховує порядок документів усередині топ-k (Manning et al., 2008, розд. 8.4)."
    ),
    "recall-at-k": (
        "Recall@k: частка всіх релевантних документів колекції, які потрапили в перші k результатів. "
        "Для обчислення треба знати загальну кількість релевантних документів (Manning et al., 2008, розд. 8.3)."
    ),
    "mrr": (
        "MRR (Mean Reciprocal Rank): середнє за запитами значення 1/rank, де rank це позиція першого "
        "релевантного результату; якщо релевантного результату немає, внесок запиту дорівнює 0 (Voorhees, 1999)."
    ),
    "map": (
        "MAP (Mean Average Precision): середнє за запитами значень Average Precision; AP це середнє "
        "значень precision у позиціях кожного релевантного документа (Manning et al., 2008, розд. 8.4)."
    ),
    "ndcg": (
        "nDCG: DCG підсумовує релевантність документів з дисконтом за позицією (ділення на log2 позиції), "
        "а потім нормується на DCG ідеального ранжування, тому значення лежить від 0 до 1; підтримує "
        "градуйовану релевантність (Järvelin, Kekäläinen, 2002)."
    ),
    "hit-rate": (
        "Hit Rate@k: частка запитів або користувачів, для яких серед перших k рекомендацій є хоча б один "
        "релевантний об'єкт (Deshpande, Karypis, 2004)."
    ),
}

METRIC_TYPES: dict[str, list[str]] = {
    "set-based": ["hit-rate", "precision-at-k", "recall-at-k"],
    "rank-aware": ["map", "mrr", "ndcg"],
}

NOT_FOUND = "NOT_FOUND"

ALIASES = {
    "precision@k": "precision-at-k",
    "precision": "precision-at-k",
    "recall@k": "recall-at-k",
    "recall": "recall-at-k",
    "hit@k": "hit-rate",
    "hitrate": "hit-rate",
    "hit-rate@k": "hit-rate",
    "ndcg@k": "ndcg",
    "mean-reciprocal-rank": "mrr",
    "mean-average-precision": "map",
}


def normalize_name(name: str) -> str:
    """Зводить 'Recall@K', ' recall_at_k ', 'nDCG@10' до ключів середовища."""
    key = name.strip().lower().replace(" ", "-").replace("_", "-")
    key = re.sub(r"@\d+$", "@k", key)
    return ALIASES.get(key, key)


def lookup_metric(name: str) -> str:
    """Return verified information about one retrieval or ranking quality metric.

    Use it when the user asks about a specific metric such as precision-at-k,
    recall-at-k, mrr, map, ndcg or hit-rate.

    Args:
        name: identifier of the metric, for example "ndcg" or "recall-at-k".

    Returns:
        "<id>: <description>" or a line starting with NOT_FOUND.
    """
    key = normalize_name(name)
    if key not in METRICS:
        return f"{NOT_FOUND}: no verified information about '{name}'."
    return f"{key}: {METRICS[key]}"


def list_metrics_by_type(kind: str) -> str:
    """Return the metrics of one type known to the environment.

    Use it when the user asks which metrics take the order of results into account
    ("rank-aware") or which only check the set of top-k results ("set-based").

    Args:
        kind: "rank-aware" or "set-based".

    Returns:
        "<kind>: <id>, <id>, ..." or a line starting with NOT_FOUND.
    """
    key = kind.strip().lower().replace(" ", "-").replace("_", "-")
    if key not in METRIC_TYPES:
        return (
            f"{NOT_FOUND}: unknown metric type '{kind}', use rank-aware or set-based."
        )
    return f"{key}: {', '.join(METRIC_TYPES[key])}"


def list_metrics() -> str:
    """Return identifiers of all metrics known to the environment."""
    return ", ".join(sorted(METRICS))
