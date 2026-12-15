"""Evaluation queries with known answers, built from the product details.

Step 2: names repeat, so "the right answer" is not one product id. A result is
RELEVANT when it matches what the query asks for:

- text → image   "men black sports shoes"
                 relevant = products with that gender, colour AND article type
- image → image  a product's photo
                 relevant = OTHER products with the same article type and colour

Queries are answered within one split (its products are the catalogue searched),
so a model fine-tuned on train is never evaluated on products it saw.
"""

import numpy as np
import pandas as pd

KEY = ["gender", "baseColour", "articleType"]


def query_text(gender: str, colour: str, article_type: str) -> str:
    """'Men', 'Navy Blue', 'Sports Shoes' → 'men navy blue sports shoes'."""
    return f"{gender} {colour} {article_type}".lower()


def build_queries(
    products: pd.DataFrame, min_relevant: int, image_queries: int, seed: int
) -> pd.DataFrame:
    rows = []
    # text → image: every (gender, colour, type) combination with enough matching products
    for (gender, colour, article_type), group in products.groupby(KEY):
        if len(group) >= min_relevant:
            rows.append(
                {
                    "kind": "text",
                    "text": query_text(gender, colour, article_type),
                    "image_id": -1,
                    "relevant": sorted(group.id.tolist()),
                    "articleType": article_type,
                }
            )
    # image → image: a sample of products whose (type, colour) has at least one other product
    same = products.groupby(["articleType", "baseColour"]).id.transform("size")
    candidates = products[same >= 2]
    sample = candidates.sample(min(image_queries, len(candidates)), random_state=seed)
    groups = products.groupby(["articleType", "baseColour"]).id.agg(list)
    for p in sample.itertuples():
        others = [i for i in groups[(p.articleType, p.baseColour)] if i != p.id]
        rows.append(
            {
                "kind": "image",
                "text": "",
                "image_id": int(p.id),
                "relevant": sorted(others),
                "articleType": p.articleType,
            }
        )
    out = pd.DataFrame(rows)
    out.insert(0, "query_id", np.arange(len(out)))
    return out
