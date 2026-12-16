"""Vector index: find the products nearest to a query without comparing it to all of them.

Three kinds (FAISS), all on normalized vectors, so inner product = cosine similarity:

- flat  compares the query with every product. Exact; the reference; slow at scale.
- ivf   groups products into `nlist` clusters (k-means); a search looks only inside
        the `nprobe` clusters closest to the query. Misses products in other clusters.
- hnsw  a graph linking each product to `M` neighbours; a search hops through it
        towards the query, keeping `ef_search` candidates. Fast and accurate, more memory.

An index belongs to the model that made its vectors: `info` records which one.
"""

import json
import math
from pathlib import Path

import faiss
import numpy as np

KINDS = ("flat", "ivf", "hnsw")


def make_index(kind: str, dim: int, n: int, nlist: int | None = None, m: int = 32):
    if kind == "flat":
        return faiss.IndexFlatIP(dim)
    if kind == "ivf":
        nlist = nlist or max(1, int(math.sqrt(n)))  # rule of thumb: ~√n clusters
        return faiss.IndexIVFFlat(faiss.IndexFlatIP(dim), dim, nlist, faiss.METRIC_INNER_PRODUCT)
    if kind == "hnsw":
        index = faiss.IndexHNSWFlat(dim, m, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = 80  # build quality: higher = better graph, slower build
        return index
    raise ValueError(f"Unknown index kind {kind!r}, expected one of {KINDS}")


class VectorIndex:
    def __init__(self, index, ids: np.ndarray, info: dict):
        self.index = index
        self.ids = np.asarray(ids)  # FAISS returns positions; ids[position] = product id
        self.info = info

    @classmethod
    def build(
        cls, vectors: np.ndarray, ids, kind: str = "hnsw", info: dict | None = None, **params
    ):
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        index = make_index(kind, vectors.shape[1], len(vectors), **params)
        if not index.is_trained:  # IVF learns its clusters first, on a sample (k-means is slow)
            sample = np.random.default_rng(0).permutation(len(vectors))[: 64 * index.nlist]
            index.train(vectors[np.sort(sample)])
        index.add(vectors)
        return cls(index, ids, {**(info or {}), "kind": kind, "products": len(vectors)})

    def __len__(self) -> int:
        return self.index.ntotal

    def search(self, queries: np.ndarray, k: int = 10, nprobe: int = 8, ef_search: int = 64):
        """Top-k product ids and similarities per query, best first (-1 = no result)."""
        if hasattr(self.index, "nprobe"):
            self.index.nprobe = nprobe  # IVF: clusters searched per query
        if hasattr(self.index, "hnsw"):
            self.index.hnsw.efSearch = max(ef_search, k)  # HNSW: candidates kept per query
        queries = np.ascontiguousarray(np.atleast_2d(queries), dtype=np.float32)
        scores, positions = self.index.search(queries, k)
        ids = np.where(positions >= 0, self.ids[np.maximum(positions, 0)], -1)
        return ids, scores

    def save(self, folder) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(folder / "index.faiss"))
        np.save(folder / "ids.npy", self.ids)
        (folder / "index_info.json").write_text(json.dumps(self.info, indent=2))

    @classmethod
    def load(cls, folder) -> "VectorIndex":
        folder = Path(folder)
        return cls(
            faiss.read_index(str(folder / "index.faiss")),
            np.load(folder / "ids.npy"),
            json.loads((folder / "index_info.json").read_text()),
        )

    def size_mb(self) -> float:
        return faiss.serialize_index(self.index).nbytes / 1e6