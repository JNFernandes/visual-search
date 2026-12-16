"""Vector index, catalogue embeddings cache and benchmark, on small random vectors."""

import numpy as np
import pandas as pd
import pytest

from visual_search.build_index import embed_catalogue
from visual_search.index import VectorIndex
from visual_search.index_benchmark import run_benchmark, simulate


def unit(n: int, dim: int = 32, seed: int = 0) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=(n, dim)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


@pytest.fixture(scope="module")
def vectors() -> np.ndarray:
    return unit(2000)


def exact_top(vectors, queries, k=10):
    return np.argsort(-(queries @ vectors.T), axis=1)[:, :k]


def test_flat_is_exact_and_returns_product_ids(vectors):
    ids = np.arange(2000) * 10 + 7  # product ids are not positions
    index = VectorIndex.build(vectors, ids, "flat")
    found, scores = index.search(vectors[:5], 10)
    np.testing.assert_array_equal(found, ids[exact_top(vectors, vectors[:5])])
    assert (np.diff(scores, axis=1) <= 1e-6).all()  # best first


def test_approximate_indexes_find_almost_all_of_the_exact_top10(vectors):
    queries = unit(50, seed=1)
    truth = exact_top(vectors, queries)
    hnsw = VectorIndex.build(vectors, np.arange(2000), "hnsw")
    found, _ = hnsw.search(queries, 10, ef_search=128)
    assert np.mean([len(np.intersect1d(f, t)) for f, t in zip(found, truth, strict=True)]) >= 9
    ivf = VectorIndex.build(vectors, np.arange(2000), "ivf", nlist=16)
    found, _ = ivf.search(queries, 10, nprobe=16)  # every cluster searched = exact
    np.testing.assert_array_equal(np.sort(found), np.sort(truth))


def test_fewer_products_than_k_pads_with_minus_one():
    index = VectorIndex.build(unit(3), np.array([5, 6, 7]), "flat")
    found, _ = index.search(unit(1, seed=2), 5)
    assert sorted(found[0][:3]) == [5, 6, 7] and found[0][3:].tolist() == [-1, -1]


def test_saved_index_keeps_results_and_its_model_version(tmp_path, vectors):
    index = VectorIndex.build(vectors, np.arange(2000), "hnsw", {"model_version": "3"})
    index.save(tmp_path)
    loaded = VectorIndex.load(tmp_path)
    assert loaded.info["model_version"] == "3" and loaded.info["kind"] == "hnsw"
    assert len(loaded) == 2000
    np.testing.assert_array_equal(loaded.search(vectors[:5])[0], index.search(vectors[:5])[0])


class CountingEncoder:
    calls = 0

    def images(self, images):
        self.calls += 1
        return unit(len(images))


def test_embeddings_are_cached_per_model_version(tmp_path):
    products = pd.DataFrame({"id": [1, 2, 3], "image": [b"a", b"b", b"c"]})
    encoder = CountingEncoder()
    first = embed_catalogue(encoder, "1", products, tmp_path)
    again = embed_catalogue(encoder, "1", products, tmp_path)
    np.testing.assert_array_equal(first, again)
    assert encoder.calls == 1
    embed_catalogue(encoder, "2", products, tmp_path)  # new champion → new vectors
    embed_catalogue(encoder, "2", products.iloc[:2], tmp_path)  # catalogue changed → too
    assert encoder.calls == 3


def test_benchmark_compares_every_setting_with_exact_search(vectors):
    big = simulate(vectors, 5000)
    assert big.shape == (5000, 32)
    np.testing.assert_allclose(np.linalg.norm(big, axis=1), 1, rtol=1e-5)
    table = run_benchmark(big, big[:20])
    assert set(table["index"]) == {"flat", "ivf", "hnsw"} and len(table) == 9
    assert table.loc[0, "recall_at_10"] == 1.0
    assert table.recall_at_10.between(0, 1).all() and (table.latency_ms > 0).all()