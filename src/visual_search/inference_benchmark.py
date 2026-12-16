"""Export the @champion to ONNX and compare PyTorch, ONNX Runtime and TensorRT.

Run:  uv run python -m visual_search.inference_benchmark   → models/onnx/v{version}/

For each runtime:
- image_ms / text_ms   time of ONE query through the model (batch 1: how the API calls it)
- images_per_s         throughput in batches of 64 (how build_index embeds the catalogue)
- min_cosine           worst agreement with PyTorch's vectors (1.0 = identical)
- ndcg_at_10           the gate metric on the test queries, end to end with this runtime:
                       a faster runtime is only useful if search quality stays the same
preprocess_ms is the CPU time to decode + resize one photo, the same for every runtime.

Logged to MLflow (experiment visual_search_inference).
"""

import logging
import time

import mlflow
import numpy as np
import pandas as pd
import torch
from mlops_platform.config import ROOT, settings
from mlops_platform.core.tracking import _ensure_experiment

from visual_search.build_index import load_champion
from visual_search.config import SearchConfig
from visual_search.metrics import evaluate_queries, summarize
from visual_search.models.clip_model import load_split
from visual_search.onnx_export import export_onnx
from visual_search.pipeline import MODEL_NAME
from visual_search.runtimes import OnnxRuntime, PyTorchRuntime, TensorRTRuntime

log = logging.getLogger(__name__)

ONNX_DIR = ROOT / "models" / "onnx"


def median_ms(fn, runs: int = 50, warmup: int = 5) -> float:
    for _ in range(warmup):  # first calls allocate memory, pick kernels: not representative
        fn()
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return float(np.median(times) * 1000)


def min_cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float((a * b).sum(axis=1).min())


def measure(runtime, reference, pixels, tokens, products, queries) -> dict:
    one_text = {k: v[:1] for k, v in tokens.items()}
    image_vectors = runtime.run_image(pixels)
    text_vectors = runtime.run_text(tokens)
    return {
        "runtime": runtime.name,
        "image_ms": round(median_ms(lambda: runtime.run_image(pixels[:1])), 2),
        "text_ms": round(median_ms(lambda: runtime.run_text(one_text)), 2),
        "images_per_s": round(
            len(pixels) / median_ms(lambda: runtime.run_image(pixels), 10) * 1000
        ),
        "min_cosine": round(
            min(min_cosine(image_vectors, reference[0]), min_cosine(text_vectors, reference[1])), 5
        ),
        "ndcg_at_10": round(
            summarize(evaluate_queries(runtime, products, queries))["ndcg_at_10"], 4
        ),
    }


def make_runtimes(encoder, folder) -> list:
    runtimes = [PyTorchRuntime(encoder), OnnxRuntime(folder)]
    try:
        runtimes.append(TensorRTRuntime(folder))
    except (ImportError, RuntimeError) as e:  # no GPU / TensorRT not installed: skip it
        log.warning("TensorRT skipped: %s", e)
    return runtimes


def benchmark() -> pd.DataFrame:
    encoder, version = load_champion()
    folder = ONNX_DIR / f"v{version}"
    if not (folder / "onnx_info.json").exists():
        export_onnx(encoder, folder, {"model_name": MODEL_NAME, "model_version": version})

    products, queries = load_split(SearchConfig().processed_dir / "test.parquet")
    runtimes = make_runtimes(encoder, folder)
    reference = runtimes[0]
    pixels = reference.pixels(products.image.iloc[:64].tolist())
    tokens = reference.tokens(queries[queries.kind == "text"].text.iloc[:64].tolist())
    vectors = (reference.run_image(pixels), reference.run_text(tokens))

    rows = [measure(r, vectors, pixels, tokens, products, queries) for r in runtimes]
    table = pd.DataFrame(rows)
    one_photo = products.image.iloc[:1].tolist()
    preprocess_ms = median_ms(lambda: reference.pixels(one_photo))

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    _ensure_experiment(f"{MODEL_NAME}_inference")
    with mlflow.start_run(run_name=f"inference_v{version}"):
        mlflow.log_params(
            {
                "model_version": version,
                "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "none",
                "onnx_provider": getattr(runtimes[1], "provider", "?"),
            }
        )
        mlflow.log_metric("preprocess_ms", preprocess_ms)
        for row in rows:
            name = row["runtime"]
            mlflow.log_metrics({f"{name}_{k}": v for k, v in row.items() if k != "runtime"})
        mlflow.log_text(table.to_csv(index=False), "inference_benchmark.csv")
    print(f"ONNX Runtime used: {getattr(runtimes[1], 'provider', '?')}")
    print(f"Preprocessing one photo (CPU, every runtime): {preprocess_ms:.2f} ms")
    return table


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s | %(message)s")
    print(benchmark().to_string(index=False))