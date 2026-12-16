"""Exact vs approximate search: how much accuracy does each index trade for speed?

Run:  uv run python -m visual_search.index_benchmark                  (the real 42k catalogue)
      uv run python -m visual_search.index_benchmark --scale 1000000  (a simulated 1M one)

For every index and setting:
- recall_at_10  share of the exact top 10 (from flat) that the index also returns
                (a result as similar as the exact 10th counts too: the catalogue has
                duplicate photos, and which twin comes 10th is arbitrary)
- latency_ms    median time of ONE search (how the API will call it), in milliseconds
- build_s       seconds to build the index
- size_mb       memory the index takes

Queries: the test split's text queries + 1,000 product images ("more like this").
The table is printed and logged to MLflow (experiment visual_search_index).
"""

import argparse
import logging
import time

import mlflow
import numpy as np
import pandas as pd
from mlops_platform.config import settings
from mlops_platform.core.tracking import _ensure_experiment

from visual_search.build_index import embed_catalogue, load_catalogue, load_champion
from visual_search.config import SearchConfig
from visual_search.index import VectorIndex
from visual_search.pipeline import MODEL_NAME

log = logging.getLogger(__name__)

# (kind, the search setting that trades speed for accuracy, its values)
SETTINGS = [
    ("flat", None, [None]),
    ("ivf", "nprobe", [1, 4, 16, 64]),
    ("hnsw", "ef_search", [16, 32, 64, 128]),
]


def simulate(vectors: np.ndarray, n: int, seed: int = 0, noise: float = 0.3) -> np.ndarray:
    """A bigger catalogue: the real vectors + near-copies of them (like colour variants)."""
    rng = np.random.default_rng(seed)
    dim = vectors.shape[1]
    out = [vectors]
    for start in range(len(vectors), n, 100_000):  # in chunks: 1M x 512 floats = 2 GB
        rows = rng.integers(0, len(vectors), min(100_000, n - start))
        part = vectors[rows] + rng.normal(0, noise / np.sqrt(dim), (len(rows), dim)).astype(
            np.float32
        )
        out.append(part / np.linalg.norm(part, axis=1, keepdims=True))
    return np.concatenate(out)


def latency_ms(index: VectorIndex, queries: np.ndarray, n: int = 200, **params) -> float:
    times = []
    for q in queries[:n]:
        start = time.perf_counter()
        index.search(q, 10, **params)
        times.append(time.perf_counter() - start)
    return float(np.median(times) * 1000)


def run_benchmark(vectors: np.ndarray, queries: np.ndarray, k: int = 10) -> pd.DataFrame:
    ids = np.arange(len(vectors))
    rows, tenth = [], None
    for kind, knob, values in SETTINGS:
        start = time.perf_counter()
        index = VectorIndex.build(vectors, ids, kind)
        build_s = time.perf_counter() - start
        for value in values:
            params = {knob: value} if knob else {}
            found, scores = index.search(queries, k, **params)
            if tenth is None:
                tenth = scores[:, -1:]  # flat runs first: the exact 10th similarity
            recall = ((found >= 0) & (scores >= tenth - 1e-5)).sum(axis=1).mean() / k
            rows.append(
                {
                    "index": kind,
                    "setting": f"{knob}={value}" if knob else "exact",
                    "recall_at_10": round(float(recall), 4),
                    "latency_ms": round(latency_ms(index, queries, **params), 3),
                    "build_s": round(build_s, 1),
                    "size_mb": round(index.size_mb(), 1),
                }
            )
            log.info("%s", rows[-1])
    return pd.DataFrame(rows)


def benchmark(scale: int | None = None) -> pd.DataFrame:
    products = load_catalogue()
    encoder, version = load_champion()
    vectors = embed_catalogue(encoder, version, products)
    if scale and scale > len(vectors):
        vectors = simulate(vectors, scale)

    texts = pd.read_parquet(SearchConfig().processed_dir / "queries_test.parquet")
    texts = texts[texts.kind == "text"].text.tolist()
    sample = np.random.default_rng(0).choice(len(products), 1000, replace=False)
    queries = np.concatenate([encoder.texts(texts), vectors[sample]])

    table = run_benchmark(vectors, queries)

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    _ensure_experiment(f"{MODEL_NAME}_index")
    with mlflow.start_run(run_name=f"benchmark_{len(vectors)}"):
        mlflow.log_params(
            {
                "model_version": version,
                "products": len(vectors),
                "queries": len(queries),
                "simulated": bool(scale),
            }
        )
        for row in table.itertuples():
            name = f"{row.index}_{row.setting.replace('=', '_')}"
            mlflow.log_metrics(
                {f"{name}_recall_at_10": row.recall_at_10, f"{name}_latency_ms": row.latency_ms}
            )
        mlflow.log_text(table.to_csv(index=False), "index_benchmark.csv")
    return table


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s | %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", type=int, default=None, help="simulate this many products")
    result = benchmark(parser.parse_args().scale)
    print(result.to_string(index=False))