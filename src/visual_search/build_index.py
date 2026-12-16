"""Embed the whole catalogue with the @champion model and save a search index.

Run:  uv run python -m visual_search.build_index            → models/index/  (HNSW)
      uv run python -m visual_search.build_index --kind flat

The catalogue is every product (train + validation + test): the shop sells them all.
Vectors are cached per model version in data/processed/embeddings/, so rebuilding the
index (another kind, other settings) does not re-embed 42k images. A new champion has
a new version, so it gets new vectors: old vectors live in another model's space.
"""

import argparse
import logging
from datetime import UTC, datetime

import mlflow
import numpy as np
import pandas as pd
from mlops_platform.config import ROOT, settings
from mlops_platform.core.registry import champion_uri, champion_version

from visual_search.config import SearchConfig
from visual_search.index import KINDS, VectorIndex
from visual_search.pipeline import MODEL_NAME

log = logging.getLogger(__name__)

INDEX_DIR = ROOT / "models" / "index"
EMBEDDINGS_DIR = settings.data_dir / "processed" / "embeddings"
SHOWN = ["id", "productDisplayName", "gender", "articleType", "baseColour"]


def load_catalogue(config: SearchConfig | None = None) -> pd.DataFrame:
    folder = (config or SearchConfig()).processed_dir
    parts = [pd.read_parquet(folder / f"{s}.parquet") for s in ("train", "validation", "test")]
    return pd.concat(parts, ignore_index=True).sort_values("id", ignore_index=True)


def load_champion():
    """The champion's encoder and its registry version."""
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    version = champion_version(MODEL_NAME)
    model = mlflow.pyfunc.load_model(champion_uri(MODEL_NAME))
    return model.unwrap_python_model().encoder, version


def embed_catalogue(encoder, version: str, products: pd.DataFrame, cache_dir=EMBEDDINGS_DIR):
    """Image vectors of every product, from the cache when this version already made them."""
    cache = cache_dir / f"{MODEL_NAME}_v{version}.npz"
    if cache.exists():
        saved = np.load(cache)
        if np.array_equal(saved["ids"], products.id.to_numpy()):
            log.info("Embeddings of v%s from cache (%d products)", version, len(saved["ids"]))
            return saved["vectors"]
    log.info("Embedding %d products with %s v%s ...", len(products), MODEL_NAME, version)
    vectors = encoder.images(products.image.tolist())
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(cache, ids=products.id.to_numpy(), vectors=vectors)
    return vectors


def build_index(kind: str = "flat", target=INDEX_DIR) -> VectorIndex:
    products = load_catalogue()
    encoder, version = load_champion()
    vectors = embed_catalogue(encoder, version, products)
    info = {
        "model_name": MODEL_NAME,
        "model_version": version,
        "dim": int(vectors.shape[1]),
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    index = VectorIndex.build(vectors, products.id.to_numpy(), kind, info)
    index.save(target)
    products[SHOWN].to_parquet(target / "products.parquet", index=False)  # for showing results
    log.info(
        "Saved %s index of %d products (v%s, %.0f MB) → %s",
        kind,
        len(index),
        version,
        index.size_mb(),
        target,
    )
    return index


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=KINDS, default="flat")
    build_index(parser.parse_args().kind)