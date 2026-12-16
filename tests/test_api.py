"""Search API end to end: tiny CLIP exported to ONNX + a real FAISS index on fake products.

The `served` fixture (conftest.py) writes what build_index and onnx_export write.
"""

import json

import pytest
from conftest import jpeg
from fastapi.testclient import TestClient


@pytest.fixture
def client(served, monkeypatch, tmp_path):
    root = served[0]
    monkeypatch.setenv("SEARCH_INDEX_DIR", str(root / "index"))
    monkeypatch.setenv("SEARCH_ONNX_DIR", str(root / "onnx"))
    monkeypatch.setenv("SEARCH_RUNTIME", "onnxruntime")
    monkeypatch.setenv("SEARCH_QUERY_LOG", str(tmp_path / "queries.jsonl"))
    from visual_search.api import app

    with TestClient(app) as client:
        yield client


def test_health_reports_what_is_served(client, served):
    body = client.get("/health").json()
    assert body["model_version"] == "1" and body["runtime"] == "onnxruntime"
    assert body["products"] == len(served[1]) and body["index"] == "flat"


def test_text_search_returns_k_ranked_products(client):
    body = client.get("/search", params={"q": "women black flats", "k": 5}).json()
    assert len(body["results"]) == 5 and body["model_version"] == "1"
    scores = [r["score"] for r in body["results"]]
    assert scores == sorted(scores, reverse=True)
    assert set(body["results"][0]) == {"id", "name", "gender", "articleType", "baseColour", "score"}


def test_gender_filter(client):
    results = client.get("/search", params={"q": "shoes", "k": 5, "gender": "men"}).json()[
        "results"
    ]
    assert results and all(r["gender"] == "Men" for r in results)


def test_more_like_this_never_returns_the_product_itself(client, served):
    product = int(served[1].id.iloc[0])
    results = client.get(f"/similar/{product}", params={"k": 5}).json()["results"]
    assert len(results) == 5 and product not in [r["id"] for r in results]
    assert client.get("/similar/999999").status_code == 404


def test_image_upload_search(client):
    response = client.post("/search/image", files={"file": ("photo.jpg", jpeg(), "image/jpeg")})
    assert response.status_code == 200 and len(response.json()["results"]) == 10
    bad = client.post("/search/image", files={"file": ("notes.txt", b"not an image", "text/plain")})
    assert bad.status_code == 400


def test_metrics_count_searches(client):
    client.get("/search", params={"q": "red bag"})
    text = client.get("/metrics/").text
    assert 'search_requests_total{endpoint="text",status="ok"}' in text
    assert "search_latency_seconds_bucket" in text and "search_model_version 1.0" in text


def test_refuses_to_start_when_the_encoder_is_another_version(served, tmp_path):
    from visual_search.api import SearchService

    root = served[0]
    (tmp_path / "v2").mkdir()  # an encoder for v2, but the index was built with v1
    with pytest.raises(RuntimeError, match="model v1"):
        SearchService(root / "index", tmp_path, "onnxruntime")


def test_every_search_is_logged_with_its_vector(client, served, tmp_path):
    client.get("/search", params={"q": "red bag", "k": 3})
    client.post("/search/image", files={"file": ("photo.jpg", jpeg(), "image/jpeg")})
    client.get(f"/similar/{int(served[1].id.iloc[0])}")
    rows = [json.loads(line) for line in (tmp_path / "queries.jsonl").read_text().splitlines()]
    assert [r["endpoint"] for r in rows] == ["text", "image", "similar"]
    assert rows[0]["query"] == "red bag" and rows[0]["model_version"] == "1"
    assert len(rows[0]["vector"]) == 64 and 0 < rows[0]["top_score"] <= 1
    assert "vector" not in rows[2]  # "more like this" queries are not user input