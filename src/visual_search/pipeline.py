"""Training pipeline: the platform's standard flow with this project's dataset and models.

The gate compares models on ndcg_at_10: the mean of text→image and image→image nDCG@10
on the test products' queries.

Run:  uv run python -m visual_search.pipeline
"""

import logging

from mlops_platform.pipelines.training import run_training
from prefect import flow

from visual_search.dataset import FashionDataset
from visual_search.models import ClipModel

MODEL_NAME = "visual_search"  # the name in the MLflow model registry


def candidates() -> list:
    return [
        # Off-the-shelf CLIP (Step 4): the baselines fine-tuning must beat
        ClipModel("clip_b32", "openai/clip-vit-base-patch32"),  # faster, 32 px patches
        ClipModel("clip_b16", "openai/clip-vit-base-patch16"),  # 4x the patches: sharper
    ]


@flow(name="search-training", log_prints=True)
def search_training(metric: str = "ndcg_at_10", min_delta: float = 0.0) -> None:
    result = run_training(
        FashionDataset(), candidates(), metric=metric, min_delta=min_delta, model_name=MODEL_NAME
    )
    print(result)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    search_training()