"""Shared test data: a tiny catalogue in the two raw formats of Step 1.

- details: one parquet with the product details (+ a tiny image column we don't use)
- images:  one parquet with the id stored as TEXT and the sharp image, like the real copy
- served:  what build_index + onnx_export write for model v1 (tiny CLIP), for the API
"""

import io

import pandas as pd
import pytest
from PIL import Image

from visual_search.config import SearchConfig
from visual_search.dataset import FashionDataset

COLOURS = {"Black": (20, 20, 20), "Red": (200, 30, 30), "Blue": (30, 30, 200)}


def jpeg(rgb=(128, 128, 128), size=(48, 64)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, rgb).save(buf, format="JPEG")
    return buf.getvalue()


def make_details() -> pd.DataFrame:
    rows = []
    pid = 1000
    for gender in ("Men", "Women"):
        for article_type in ("Tshirts", "Sports Shoes", "Handbags"):
            for colour in COLOURS:
                for k in range(4):  # 4 products per combination, 2 sharing a name
                    pid += 1
                    name = f"Brand{k // 2} {gender} {colour} {article_type}"
                    rows.append((pid, gender, article_type, colour, name))
    df = pd.DataFrame(
        rows, columns=["id", "gender", "articleType", "baseColour", "productDisplayName"]
    )
    df["masterCategory"] = "Apparel"
    df["subCategory"] = "Topwear"
    df["season"] = "Summer"
    df["year"] = 2012.0
    df["usage"] = "Casual"
    df["image"] = [{"bytes": jpeg(size=(6, 8)), "path": None}] * len(df)  # the tiny copy
    return df


def write_raw(root, change_details=None, change_images=None) -> SearchConfig:
    details = make_details()
    images = pd.DataFrame(
        {
            "id": details.id.astype(str),  # text, like the real copy
            "image": [{"bytes": jpeg(COLOURS[c]), "path": None} for c in details.baseColour],
        }
    )
    if change_details:
        details = change_details(details)
    if change_images:
        images = change_images(images)
    (root / "details").mkdir(parents=True, exist_ok=True)
    (root / "images").mkdir(parents=True, exist_ok=True)
    details.to_parquet(root / "details" / "part-0.parquet")
    images.to_parquet(root / "images" / "part-0.parquet")
    return SearchConfig(
        details_dir=root / "details",
        images_dir=root / "images",
        processed_dir=root / "processed",
        validation_share=0.3,
        test_share=0.3,
        min_relevant=2,
        image_queries=10,
    )


@pytest.fixture
def dataset(tmp_path) -> FashionDataset:
    return FashionDataset(write_raw(tmp_path))


TINY = "hf-internal-testing/tiny-random-CLIPModel"


@pytest.fixture(scope="session")
def served(tmp_path_factory):
    """Index + ONNX encoder of model version 1 on the tiny catalogue (built once per run)."""
    from visual_search.build_index import SHOWN, load_catalogue
    from visual_search.encoder import ClipEncoder
    from visual_search.index import VectorIndex
    from visual_search.onnx_export import export_onnx

    root = tmp_path_factory.mktemp("serving")
    dataset = FashionDataset(write_raw(root))
    dataset.run()
    encoder = ClipEncoder(TINY, device="cpu")
    products = load_catalogue(dataset.config)
    index = VectorIndex.build(
        encoder.images(products.image.tolist()),
        products.id.to_numpy(),
        "flat",
        {"model_version": "1"},
    )
    index.save(root / "index")
    products[SHOWN].to_parquet(root / "index" / "products.parquet", index=False)
    export_onnx(encoder, root / "onnx" / "v1", {"model_version": "1"})
    return root, products, dataset.config