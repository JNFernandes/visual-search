"""Training pipeline: the platform's standard flow with this project's dataset and models.

The gate compares models on ndcg_at_10: the mean of text→image and image→image nDCG@10
on the test products' queries. A new champion must beat the current one (min_delta).
After a promotion, rebuild the index: `uv run python -m visual_search.build_index`.

Run:  uv run python -m visual_search.pipeline
"""

import logging

from mlops_platform.pipelines.training import run_training
from prefect import flow

from visual_search.dataset import FashionDataset
from visual_search.models import ClipModel, FineTunedClipModel

MODEL_NAME = "visual_search"  # the name in the MLflow model registry


def candidates() -> list:
    return [
        # Step 4 baseline, re-scored in the same run for comparison (B/16 lost, so it's gone)
        ClipModel("clip_b32", "openai/clip-vit-base-patch32"),
        # Step 6: B/32 trained on the train split's photos and labels
        FineTunedClipModel("clip_b32_ft", "openai/clip-vit-base-patch32", epochs=3),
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