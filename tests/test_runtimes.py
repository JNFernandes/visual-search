"""ONNX export and runtimes: every runtime must return the vectors PyTorch returns."""

import json

import numpy as np
import pandas as pd
import pytest
import torch
from conftest import jpeg

from visual_search.encoder import ClipEncoder
from visual_search.inference_benchmark import measure
from visual_search.metrics import evaluate_queries, summarize
from visual_search.onnx_export import export_onnx
from visual_search.runtimes import OnnxRuntime, PyTorchRuntime, TensorRTRuntime

TINY = "hf-internal-testing/tiny-random-CLIPModel"
TEXTS = ["men black sports shoes", "red handbag", "women navy blue kurtas"]


@pytest.fixture(scope="module")
def encoder() -> ClipEncoder:
    return ClipEncoder(TINY, device="cpu")


@pytest.fixture(scope="module")
def folder(encoder, tmp_path_factory):
    return export_onnx(encoder, tmp_path_factory.mktemp("onnx"), {"model_version": "7"})


@pytest.fixture(scope="module")
def photos() -> list[bytes]:
    return [jpeg(), jpeg((200, 30, 30)), jpeg((20, 20, 160))]


def test_export_writes_both_towers_and_preprocessing(folder):
    names = {p.name for p in folder.iterdir()}
    assert {"image_fp32.onnx", "image_fp16.onnx", "text_fp32.onnx", "onnx_info.json"} <= names
    info = json.loads((folder / "onnx_info.json").read_text())
    assert info["model_version"] == "7" and info["text_length"] == 77


def test_onnx_runtime_matches_pytorch(encoder, folder, photos):
    onnx = OnnxRuntime(folder, device="cpu")
    np.testing.assert_allclose(onnx.images(photos), encoder.images(photos), atol=1e-5)
    # padded to 77 tokens vs padded to the longest text: same vectors
    np.testing.assert_allclose(onnx.texts(TEXTS), encoder.texts(TEXTS), atol=1e-5)


def test_pytorch_runtime_is_the_encoder(encoder, photos):
    runtime = PyTorchRuntime(encoder)
    np.testing.assert_allclose(runtime.images(photos), encoder.images(photos), atol=1e-6)
    np.testing.assert_allclose(runtime.texts(TEXTS), encoder.texts(TEXTS), atol=1e-6)


def test_fp16_image_tower_stays_close(folder, photos):
    import onnxruntime as ort

    pixels = OnnxRuntime(folder, device="cpu").pixels(photos)
    run = {
        p: ort.InferenceSession(str(folder / f"image_{p}.onnx")).run(
            None, {"pixel_values": pixels}
        )[0]
        for p in ("fp32", "fp16")
    }
    assert (run["fp32"] * run["fp16"]).sum(axis=1).min() > 0.999


def test_any_runtime_scores_the_queries_like_pytorch(encoder, folder, dataset):
    products = pd.read_parquet(dataset.run().test)
    queries = pd.read_parquet(dataset.run().test.parent / "queries_test.parquet")
    scores = [
        summarize(evaluate_queries(r, products, queries))["ndcg_at_10"]
        for r in (PyTorchRuntime(encoder), OnnxRuntime(folder, device="cpu"))
    ]
    assert scores[0] == pytest.approx(scores[1], abs=1e-6)


def test_benchmark_row_has_every_measure(encoder, folder, dataset, photos):
    products = pd.read_parquet(dataset.run().test)
    queries = pd.read_parquet(dataset.run().test.parent / "queries_test.parquet")
    reference = PyTorchRuntime(encoder)
    pixels, tokens = reference.pixels(photos), reference.tokens(TEXTS)
    vectors = (reference.run_image(pixels), reference.run_text(tokens))
    row = measure(OnnxRuntime(folder, device="cpu"), vectors, pixels, tokens, products, queries)
    assert row["runtime"] == "onnxruntime" and row["min_cosine"] > 0.9999
    assert row["image_ms"] > 0 and row["images_per_s"] > 0 and 0 <= row["ndcg_at_10"] <= 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="TensorRT needs a CUDA GPU")
def test_tensorrt_matches_pytorch(folder, photos, encoder):
    pytest.importorskip("tensorrt")
    trt = TensorRTRuntime(folder)
    assert (trt.images(photos) * encoder.images(photos)).sum(axis=1).min() > 0.999
    assert (trt.texts(TEXTS) * encoder.texts(TEXTS)).sum(axis=1).min() > 0.999