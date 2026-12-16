"""Retrieval metrics on hand-made cases where the right answer is obvious."""

import numpy as np
import pandas as pd
import pytest

from visual_search.metrics import per_query, rank, summarize


def test_rank_orders_by_similarity_and_skips_the_query_itself():
    gallery = np.eye(4, dtype=np.float32)  # 4 products, each its own direction
    queries = np.array([[0.1, 0.9, 0.3, 0.0], [1.0, 0.0, 0.0, 0.0]], np.float32)
    top = rank(queries, gallery, exclude=np.array([-1, 0]), depth=3)
    assert top[0].tolist() == [1, 2, 0]
    assert 0 not in top[1]  # image query 0 never returns itself


def test_perfect_and_hopeless_rankings():
    ranked = np.array([[10, 11, 12, 13, 14, 15, 16, 17, 18, 19]])
    perfect = per_query(ranked, [[10, 11, 12]]).iloc[0]
    assert perfect["recall_at_1"] == 1 and perfect["mrr_at_10"] == 1
    assert perfect["ndcg_at_10"] == pytest.approx(1.0)
    assert perfect["precision_at_10"] == pytest.approx(0.3)
    hopeless = per_query(ranked, [[99]]).iloc[0]
    assert (
        hopeless["recall_at_10"] == 0 and hopeless["ndcg_at_10"] == 0 and hopeless["mrr_at_10"] == 0
    )


def test_lower_ranks_count_less():
    ranked = np.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]])
    third = per_query(ranked, [[3]]).iloc[0]
    assert third["recall_at_1"] == 0 and third["recall_at_5"] == 1
    assert third["mrr_at_10"] == pytest.approx(1 / 3)
    assert third["ndcg_at_10"] == pytest.approx(1 / np.log2(4))  # one relevant, at rank 3


def test_summary_averages_both_kinds_for_the_gate():
    rows = pd.DataFrame(
        {
            "kind": ["text", "text", "image"],
            "articleType": ["a", "b", "a"],
            "ndcg_at_10": [1.0, 0.0, 0.2],
        }
    )
    s = summarize(rows, "val_")
    assert s["val_text_ndcg_at_10"] == 0.5 and s["val_image_ndcg_at_10"] == 0.2
    assert s["val_ndcg_at_10"] == pytest.approx(0.35)