"""Project settings: where the data lives, how products are split, how queries are built."""

from dataclasses import dataclass, field
from pathlib import Path

from mlops_platform.config import settings


@dataclass
class SearchConfig:
    # Two Hugging Face copies of the same catalogue (Step 1): details + sharp images
    details_dir: Path = field(default_factory=lambda: settings.data_dir / "raw" / "fashion")
    images_dir: Path = field(default_factory=lambda: settings.data_dir / "raw" / "images")
    processed_dir: Path = field(default_factory=lambda: settings.data_dir / "processed" / "fashion")

    # Split by product NAME, so colour variants and near-identical items stay together
    validation_share: float = 0.15
    test_share: float = 0.15

    # Evaluation queries (Step 2: "right answer" = matching attributes, not one product id)
    min_relevant: int = 3  # a text query needs at least this many matching products
    image_queries: int = 1000  # image → image queries per split
    seed: int = 42
