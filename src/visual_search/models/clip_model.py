"""CLIP as a platform model: evaluated on the Step 3 queries, saved as an encoder.

Step 4 uses CLIP as it comes (zero-shot): fit() only loads it. Step 6 fine-tunes it.
"""

import json
import logging
import tempfile
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from mlops_platform.core.interfaces import DataSplits, ModelAdapter

from visual_search.encoder import ClipEncoder
from visual_search.metrics import evaluate_queries, summarize

log = logging.getLogger(__name__)


def load_split(path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A split's catalogue and its evaluation queries (written by FashionDataset)."""
    path = Path(path)
    return pd.read_parquet(path), pd.read_parquet(path.parent / f"queries_{path.stem}.parquet")


class ClipSearchModel(mlflow.pyfunc.PythonModel):
    """What gets saved and served: text or image in → normalized embedding out.

    Input: a DataFrame with a `text` column (str) and/or an `image` column (JPEG bytes);
    each row is embedded from whichever it has. Output: an `embedding` column.
    """

    def load_context(self, context) -> None:
        self.encoder = ClipEncoder(context.artifacts["clip"])

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        n = len(model_input)
        out = np.zeros((n, self.encoder.dim), np.float32)
        texts = model_input.get("text", pd.Series([None] * n)).to_numpy()
        images = model_input.get("image", pd.Series([None] * n)).to_numpy()
        has_image = np.array([isinstance(b, bytes | bytearray) for b in images])
        has_text = ~has_image & np.array([isinstance(t, str) and t != "" for t in texts])
        if has_image.any():
            out[has_image] = self.encoder.images(list(images[has_image]))
        if has_text.any():
            out[has_text] = self.encoder.texts(list(texts[has_text]))
        return pd.DataFrame({"embedding": list(out)})


class ClipModel(ModelAdapter):
    """Off-the-shelf CLIP (Step 4). `checkpoint` is a Hugging Face name or a local folder."""

    def __init__(self, name: str, checkpoint: str):
        self.name = name
        self.checkpoint = checkpoint

    def params(self) -> dict[str, Any]:
        return {"checkpoint": self.checkpoint, "fine_tuned": False}

    def fit(self, splits: DataSplits) -> None:
        self.encoder = ClipEncoder(self.checkpoint)  # zero-shot: nothing to train
        products, queries = load_split(splits.validation)
        self.validation_metrics = summarize(
            evaluate_queries(self.encoder, products, queries), "val_"
        )

    def evaluate(self, splits: DataSplits) -> dict[str, float]:
        products, queries = load_split(splits.test)
        self.per_query = evaluate_queries(self.encoder, products, queries)
        return {**summarize(self.per_query), **self.validation_metrics}

    def log_model(self) -> str:
        by_type = (
            self.per_query.groupby(["kind", "articleType"])
            .agg(queries=("ndcg_at_10", "size"), ndcg_at_10=("ndcg_at_10", "mean"))
            .round(3)
            .reset_index()
        )
        mlflow.log_text(by_type.to_csv(index=False), "ndcg_by_article_type.csv")
        with tempfile.TemporaryDirectory() as tmp:
            self.encoder.save(tmp)
            json.dump(self.params(), open(Path(tmp) / "search_info.json", "w"))
            info = mlflow.pyfunc.log_model(
                name="model",
                python_model=ClipSearchModel(),
                artifacts={"clip": tmp},
                pip_requirements=["torch", "transformers", "pillow", "pandas"],
            )
        return info.model_uri