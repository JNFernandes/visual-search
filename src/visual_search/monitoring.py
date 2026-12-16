"""Search monitoring: is the search still answering what shoppers ask?

A search engine has no "correct label" arriving later (unlike fraud), so we watch two
things we CAN measure on every query:

1. Unanswered queries: the best result's similarity (top_score). Queries the catalogue
   has nothing close to ("laptop", a blurry dark photo) score low. "Low" is set by the
   test queries, which the shop CAN answer: below their 5th percentile. Normally ~5% of
   real queries fall below it; many more means shoppers ask for things we can't serve.

2. Query drift: do today's queries still look like the ones the model was tested on?
   Each query is a 512-number vector. We summarise them with PCA (the 10 directions in
   which the test queries vary most) and let Evidently compare the 10 columns, exactly
   like the tabular drift of Phase 1. Drift = the evaluation (nDCG 0.586) no longer
   describes what users experience: time to collect new data and re-evaluate.

Run (with the API running and some traffic, e.g. visual_search.replay):
  uv run python -m visual_search.monitoring              the last 500 queries of each kind
  uv run python -m visual_search.monitoring --window 150
"""

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlops_platform.config import ROOT, settings
from mlops_platform.core.tracking import _ensure_experiment
from mlops_platform.monitoring.drift import detect_drift
from prefect import flow

from visual_search.config import SearchConfig
from visual_search.models.clip_model import load_split
from visual_search.pipeline import MODEL_NAME
from visual_search.query_log import read_log

log = logging.getLogger(__name__)

LOG_PATH = settings.monitoring_dir / "queries.jsonl"
REPORT_DIR = settings.monitoring_dir / "reports"
COMPONENTS = 10  # PCA directions compared for drift
LOW_PERCENTILE = 5  # "low score" = below the 5th percentile of the test queries' scores
LOW_ALERT = 2.0  # alert when low-score queries are 2x more frequent than in the test set
MIN_QUERIES = 30  # fewer queries than this: too few to judge


@dataclass
class Reference:
    """What normal looks like, per kind of query, measured on the test split."""

    vectors: dict[str, np.ndarray]  # kind → query vectors
    top_scores: dict[str, np.ndarray]  # kind → score of the best result


def build_reference(service, test_path=None) -> Reference:
    """Run the test split's queries through the SAME index + encoder as the API."""
    products, queries = load_split(test_path or SearchConfig().processed_dir / "test.parquet")
    texts = queries[queries.kind == "text"].text.tolist()
    text_vectors = service.runtime.texts(texts)
    ids = [i for i in queries[queries.kind == "image"].image_id if i in service.position]
    image_vectors = np.stack([service.vector_of(i) for i in ids])

    def top(vectors, exclude=None):
        return np.array(
            [
                service.search(v, 1, exclude=None if exclude is None else exclude[i])[0].score
                for i, v in enumerate(vectors)
            ]
        )

    return Reference(
        vectors={"text": text_vectors, "image": image_vectors},
        top_scores={"text": top(text_vectors), "image": top(image_vectors, ids)},
    )


def pca_columns(reference: np.ndarray, *others: np.ndarray, k: int = COMPONENTS):
    """Project vectors onto the reference's top-k directions → DataFrames pc1..pck."""
    mean = reference.mean(axis=0)
    _, _, directions = np.linalg.svd(reference - mean, full_matrices=False)
    k = min(k, len(directions))  # a tiny reference has fewer directions than k
    columns = [f"pc{i + 1}" for i in range(k)]
    return [
        pd.DataFrame((v - mean) @ directions[:k].T, columns=columns) for v in (reference, *others)
    ]


def check_kind(kind: str, current: pd.DataFrame, reference: Reference, report_dir: Path) -> dict:
    """Unanswered-query rate + drift for one kind of query ('text' or 'image')."""
    threshold = float(np.percentile(reference.top_scores[kind], LOW_PERCENTILE))
    expected = float((reference.top_scores[kind] < threshold).mean())  # ~5% by construction
    low_rate = float((current.top_score < threshold).mean())
    ref_cols, cur_cols = pca_columns(reference.vectors[kind], np.stack(current.vector.to_numpy()))
    drift = detect_drift(ref_cols, cur_cols, report_dir / f"{kind}_drift.html")
    result = {
        "queries": len(current),
        "low_score_threshold": round(threshold, 4),
        "low_score_rate": round(low_rate, 4),
        "low_score_rate_expected": round(expected, 4),
        "mean_top_score": round(float(current.top_score.mean()), 4),
        "p95_ms": round(float(current.took_ms.quantile(0.95)), 2),
        "drift_share": round(drift.share, 2),
        "drifted": drift.drifted,
        "alerts": [],
    }
    if low_rate > LOW_ALERT * max(expected, 0.01):
        result["alerts"].append(
            f"{low_rate:.0%} of {kind} queries have nothing close in the catalogue "
            f"(normal: ~{expected:.0%}): check what people ask for"
        )
    if drift.drifted:
        result["alerts"].append(
            f"{kind} queries drifted ({drift.share:.0%} of directions changed): the test-set "
            "nDCG may no longer describe real searches. Collect and label new queries."
        )
    return result


def monitor(
    service,
    log_path=LOG_PATH,
    window: int = 500,
    report_dir=REPORT_DIR,
    reference: Reference | None = None,
) -> dict:
    """Check the last `window` text and photo queries of the log."""
    queries = read_log(log_path, last=window)
    reference = reference or build_reference(service)
    results = {}
    for kind in ("text", "image"):
        current = queries[queries.endpoint == kind] if len(queries) else queries
        if len(current):
            current = current[current.vector.notna()]
            # only queries served by the model monitored now (after a release, old ones go)
            current = current[current.model_version.astype(str) == service.version]
        if len(current) < MIN_QUERIES:
            results[kind] = {"queries": len(current), "alerts": [], "note": "too few queries"}
            continue
        results[kind] = check_kind(kind, current, reference, Path(report_dir))
    return results


@flow(name="search-monitoring", log_prints=True)
def search_monitoring(window: int = 500) -> dict:
    from visual_search.api import SearchService  # loads the index + encoder, like the API

    service = SearchService(ROOT / "models" / "index", ROOT / "models" / "onnx")
    results = monitor(service, window=window)

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    _ensure_experiment(f"{MODEL_NAME}_monitoring")
    with mlflow.start_run(run_name=f"monitoring_v{service.version}"):
        mlflow.log_param("model_version", service.version)
        for kind, r in results.items():
            mlflow.log_metrics(
                {f"{kind}_{k}": float(v) for k, v in r.items() if isinstance(v, int | float)}
            )
            report = REPORT_DIR / f"{kind}_drift.html"
            if "drift_share" in r and report.exists():
                mlflow.log_artifact(str(report))

    for kind, r in results.items():
        print(f"[{kind}] " + ", ".join(f"{k}={v}" for k, v in r.items() if k != "alerts"))
        for alert in r["alerts"]:
            print(f"  ALERT: {alert}")
    if not any(r["alerts"] for r in results.values()):
        print("No alerts.")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--window", type=int, default=500, help="last N queries of each kind")
    search_monitoring(parser.parse_args().window)