"""Search API: text search and "more like this" over the whole catalogue.

Run:     uv run uvicorn visual_search.api:app --port 8001
Docs:    http://127.0.0.1:8001/docs
Metrics: http://127.0.0.1:8001/metrics

It serves files, not the MLflow registry, so it runs anywhere (Step 10: Docker):
- the index     models/index/                (build_index: vectors + product details)
- the encoder   models/onnx/v{version}/      (onnx_export: the SAME model version)

The index records which model version made its vectors. The API loads the encoder of
exactly that version and refuses to start if it's missing: a query embedded by one model
searched against vectors of another returns confident nonsense, and nothing would crash.

Every text and photo search is appended to a query log (Step 9: monitoring reads it):
what was asked, the best result's score, the time, and the query's vector.

Settings (environment variables):
  SEARCH_INDEX_DIR  default models/index
  SEARCH_ONNX_DIR   default models/onnx
  SEARCH_RUNTIME    auto (TensorRT if available, else ONNX Runtime) | tensorrt | onnxruntime
  SEARCH_QUERY_LOG  default data/monitoring/queries.jsonl
"""

import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from mlops_platform.config import ROOT, settings
from prometheus_client import Counter, Gauge, Histogram, make_asgi_app
from pydantic import BaseModel

from visual_search.index import VectorIndex
from visual_search.query_log import QueryLog
from visual_search.runtimes import load_runtime

log = logging.getLogger("visual_search.api")

REQUESTS = Counter("search_requests_total", "Search requests", ["endpoint", "status"])
LATENCY = Histogram(
    "search_latency_seconds",
    "Time per stage of a search",
    ["endpoint", "stage"],  # stage: encode (preprocess + model) | search (FAISS)
    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)
TOP_SCORE = Histogram(
    "search_top_score",
    "Similarity of the best result: low = the catalogue has nothing close to the query",
    ["endpoint"],
    buckets=(0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)
MODEL_VERSION = Gauge("search_model_version", "Model version of the encoder and the index")
PRODUCTS = Gauge("search_catalogue_products", "Products in the index")


class Result(BaseModel):
    id: int
    name: str
    gender: str
    articleType: str
    baseColour: str
    score: float  # cosine similarity with the query (higher = closer)


class SearchResponse(BaseModel):
    query: str
    model_version: str
    runtime: str
    took_ms: float
    results: list[Result]


class SearchService:
    """The index + the encoder of the same model version, loaded once."""

    def __init__(self, index_dir, onnx_dir, runtime: str = "auto"):
        self.index = VectorIndex.load(index_dir)
        self.version = str(self.index.info["model_version"])
        folder = Path(onnx_dir) / f"v{self.version}"
        if not (folder / "onnx_info.json").exists():
            raise RuntimeError(
                f"The index was built with model v{self.version}, but {folder} has no encoder "
                "for it. Run: uv run python -m visual_search.onnx_export"
            )
        exported = str(json.loads((folder / "onnx_info.json").read_text())["model_version"])
        if exported != self.version:
            raise RuntimeError(f"Encoder is v{exported} but the index is v{self.version}")
        self.runtime = load_runtime(folder, runtime)
        self.products = pd.read_parquet(Path(index_dir) / "products.parquet").set_index("id")
        self.position = {int(pid): i for i, pid in enumerate(self.index.ids)}
        if hasattr(self.index.index, "make_direct_map"):
            self.index.index.make_direct_map()  # IVF: allows reading a product's vector back
        self._lock = threading.Lock()  # one query at a time on the GPU (TensorRT isn't shareable)
        MODEL_VERSION.set(float(self.version))
        PRODUCTS.set(len(self.index))
        log.info(
            "Serving %d products, model v%s, %s, %s index",
            len(self.index),
            self.version,
            self.runtime.name,
            self.index.info["kind"],
        )

    def encode_text(self, text: str) -> np.ndarray:
        with self._lock:
            return self.runtime.texts([text])[0]

    def encode_image(self, image: bytes) -> np.ndarray:
        with self._lock:
            return self.runtime.images([image])[0]

    def vector_of(self, product_id: int) -> np.ndarray:
        return self.index.index.reconstruct(self.position[product_id])

    def search(self, vector, k: int, gender: str | None = None, exclude: int | None = None):
        # filters are applied after the search, so ask the index for more than k
        fetch = min(len(self.index), k + 1 if gender is None else max(10 * k, 100))
        ids, scores = self.index.search(vector, fetch)
        results = []
        for pid, score in zip(ids[0], scores[0], strict=True):
            if pid < 0 or pid == exclude:
                continue
            row = self.products.loc[pid]
            if gender and row.gender.lower() != gender.lower():
                continue
            results.append(
                Result(
                    id=int(pid),
                    name=row.productDisplayName,
                    gender=row.gender,
                    articleType=row.articleType,
                    baseColour=row.baseColour,
                    score=round(float(score), 4),
                )
            )
            if len(results) == k:
                break
        return results


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.service = SearchService(
        os.environ.get("SEARCH_INDEX_DIR", ROOT / "models" / "index"),
        os.environ.get("SEARCH_ONNX_DIR", ROOT / "models" / "onnx"),
        os.environ.get("SEARCH_RUNTIME", "auto"),
    )
    app.state.query_log = QueryLog(
        Path(os.environ.get("SEARCH_QUERY_LOG", settings.monitoring_dir / "queries.jsonl"))
    )
    yield


app = FastAPI(title="Visual search", lifespan=lifespan)
app.mount("/metrics", make_asgi_app())


def _respond(endpoint: str, query: str, encode, k: int, gender, exclude=None) -> SearchResponse:
    service: SearchService = app.state.service
    start = time.perf_counter()
    try:
        vector = encode()
    except HTTPException:
        REQUESTS.labels(endpoint, "error").inc()
        raise
    encoded = time.perf_counter()
    results = service.search(vector, k, gender, exclude)
    done = time.perf_counter()
    LATENCY.labels(endpoint, "encode").observe(encoded - start)
    LATENCY.labels(endpoint, "search").observe(done - encoded)
    REQUESTS.labels(endpoint, "ok").inc()
    top = results[0].score if results else None
    if top is not None:
        TOP_SCORE.labels(endpoint).observe(top)
    response = SearchResponse(
        query=query,
        model_version=service.version,
        runtime=service.runtime.name,
        took_ms=round((done - start) * 1000, 2),
        results=results,
    )
    app.state.query_log.append(
        endpoint=endpoint,
        query=query,
        gender=gender,
        results=len(results),
        top_score=top,
        took_ms=response.took_ms,
        model_version=service.version,
        # the query's vector: monitoring compares them with the test queries' vectors
        # ("more like this" queries are catalogue products, not user input: no vector)
        vector=None if endpoint == "similar" else vector,
    )
    return response


@app.get("/health")
def health() -> dict:
    service: SearchService = app.state.service
    return {
        "status": "ok",
        "model_version": service.version,
        "runtime": service.runtime.name,
        "index": service.index.info["kind"],
        "products": len(service.index),
        "index_built_at": service.index.info.get("built_at"),
    }


@app.get("/search", response_model=SearchResponse)
def search_text(
    q: str = Query(..., min_length=1, description="e.g. 'women black flats'"),
    k: int = Query(10, ge=1, le=100),
    gender: str | None = Query(None, description="Men, Women, Boys, Girls or Unisex"),
):
    return _respond("text", q, lambda: app.state.service.encode_text(q), k, gender)


@app.post("/search/image", response_model=SearchResponse)
def search_image(  # plain def: FastAPI runs it in a worker thread, the server stays free
    file: Annotated[UploadFile, File(description="a product photo (JPEG or PNG)")],
    k: int = Query(10, ge=1, le=100),
    gender: str | None = Query(None),
):
    data = file.file.read()

    def encode():
        try:
            return app.state.service.encode_image(data)
        except Exception as e:  # not an image, corrupt file...
            raise HTTPException(400, f"Could not read the image: {e}") from e

    return _respond("image", file.filename or "upload", encode, k, gender)


@app.get("/similar/{product_id}", response_model=SearchResponse)
def similar(product_id: int, k: int = Query(10, ge=1, le=100), gender: str | None = None):
    service: SearchService = app.state.service
    if product_id not in service.position:
        REQUESTS.labels("similar", "not_found").inc()
        raise HTTPException(404, f"Product {product_id} is not in the catalogue")
    # "more like this": the product's own vector, already in the index; never itself
    return _respond(
        "similar", str(product_id), lambda: service.vector_of(product_id), k, gender, product_id
    )