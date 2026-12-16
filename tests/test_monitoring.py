"""Monitoring: quiet on queries like the test set, alarms on queries that are not."""

import numpy as np
import pandas as pd
from conftest import jpeg

from visual_search.api import SearchService
from visual_search.monitoring import Reference, build_reference, check_kind, monitor, pca_columns
from visual_search.query_log import QueryLog, read_log
from visual_search.replay import phone_photo


def unit(n, dim=16, seed=0, shift=0.0):
    v = np.random.default_rng(seed).normal(size=(n, dim))
    v[:, 0] += shift  # shift = queries leaning in a new direction
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def current(vectors, scores):
    return pd.DataFrame({"vector": list(vectors), "top_score": scores, "took_ms": 2.0})


def reference():
    return Reference({"text": unit(400)}, {"text": np.random.default_rng(1).uniform(0.3, 0.6, 400)})


def test_pca_columns_keep_the_main_directions():
    ref, cur = pca_columns(unit(200), unit(50, seed=3), k=4)
    assert list(ref.columns) == ["pc1", "pc2", "pc3", "pc4"] and len(cur) == 50


def test_queries_like_the_test_set_raise_no_alert(tmp_path):
    rng = np.random.default_rng(2)
    result = check_kind(
        "text", current(unit(200, seed=5), rng.uniform(0.3, 0.6, 200)), reference(), tmp_path
    )
    assert not result["drifted"] and result["alerts"] == []
    assert result["low_score_rate"] < 0.1


def test_new_kinds_of_queries_raise_both_alerts(tmp_path):
    result = check_kind(
        "text", current(unit(200, seed=5, shift=3.0), np.full(200, 0.2)), reference(), tmp_path
    )
    assert result["drifted"] and result["low_score_rate"] == 1.0
    assert len(result["alerts"]) == 2 and (tmp_path / "text_drift.html").exists()


def test_query_log_round_trip(tmp_path):
    log = QueryLog(tmp_path / "q.jsonl")
    for i in range(5):
        log.append(endpoint="text", query=f"q{i}", top_score=0.5, vector=np.ones(3))
    log.append(endpoint="similar", query="7", top_score=0.9)
    rows = read_log(tmp_path / "q.jsonl", last=2)
    assert rows.endpoint.tolist() == ["text", "text", "similar"]
    assert rows.vector.iloc[0] == [1.0, 1.0, 1.0]


def test_monitor_end_to_end_on_the_served_index(served, tmp_path):
    root, _, config = served
    service = SearchService(root / "index", root / "onnx", "onnxruntime")
    ref = build_reference(service, config.processed_dir / "test.parquet")
    assert set(ref.vectors) == {"text", "image"} and len(ref.top_scores["text"]) > 0
    log = QueryLog(tmp_path / "q.jsonl")
    for i in range(40):
        vector = service.encode_text(f"men red tshirts {i}")
        top = service.search(vector, 1)[0].score
        log.append(
            endpoint="text", query="x", top_score=top, took_ms=1.0, model_version="1", vector=vector
        )
    results = monitor(service, tmp_path / "q.jsonl", report_dir=tmp_path, reference=ref)
    assert results["text"]["queries"] == 40 and "low_score_rate" in results["text"]
    assert results["image"]["note"] == "too few queries"


def test_phone_photo_is_still_a_valid_but_different_jpeg():
    original = jpeg((200, 30, 30), size=(96, 128))
    shot = phone_photo(original, np.random.default_rng(0))
    assert shot != original and shot[:2] == b"\xff\xd8"  # JPEG magic bytes