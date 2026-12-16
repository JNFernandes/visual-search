"""Retrieval metrics: is what the shopper wanted near the top of the results?

For each query, the catalogue is ranked by cosine similarity, then:

- recall_at_k     1 if at least one relevant product is in the top k (share of queries
                  where the shopper finds something right on the first screen)
- precision_at_10 share of the top 10 that are relevant (how clean the first screen is)
- ndcg_at_10      rewards relevant products more the higher they are ranked, from 0 to 1
- mrr_at_10       1 / rank of the first relevant product in the top 10 (0 if none)

An image query never counts its own product as a result.
"""

import numpy as np
import pandas as pd

KS = (1, 5, 10)


def rank(queries: np.ndarray, gallery: np.ndarray, exclude: np.ndarray | None, depth: int):
    """Top-`depth` gallery positions per query, best first (exclude[i] = position to skip)."""
    depth = min(depth, len(gallery))  # a small catalogue has fewer results than asked
    scores = queries @ gallery.T
    if exclude is not None:
        rows = np.flatnonzero(exclude >= 0)
        scores[rows, exclude[rows]] = -np.inf
    top = np.argpartition(-scores, depth - 1, axis=1)[:, :depth]
    order = np.take_along_axis(scores, top, 1).argsort(axis=1)[:, ::-1]
    return np.take_along_axis(top, order, 1)


def per_query(ranked_ids: np.ndarray, relevant: list) -> pd.DataFrame:
    rows = []
    discounts = 1 / np.log2(np.arange(2, 12))
    for ids, rel in zip(ranked_ids, relevant, strict=True):
        hit = np.isin(ids[:10], rel)  # the first screen: top 10
        first = np.flatnonzero(hit)
        ideal = discounts[: min(len(rel), 10)].sum()
        rows.append(
            {
                **{f"recall_at_{k}": float(hit[:k].any()) for k in KS},
                "precision_at_10": hit.sum() / 10,
                "ndcg_at_10": (hit * discounts[: len(hit)]).sum() / ideal,
                "mrr_at_10": 1 / (first[0] + 1) if len(first) else 0.0,
            }
        )
    return pd.DataFrame(rows)


def evaluate_queries(encoder, products: pd.DataFrame, queries: pd.DataFrame, depth: int = 10):
    """Embed one split's catalogue and its queries; one row of metrics per query."""
    gallery = encoder.images(products.image.tolist())
    ids = products.id.to_numpy()
    position = {pid: i for i, pid in enumerate(ids)}
    results = []
    text = queries[queries.kind == "text"]
    if len(text):
        top = rank(encoder.texts(text.text.tolist()), gallery, None, depth)
        results.append(per_query(ids[top], text.relevant.tolist()).assign(kind="text"))
    image = queries[queries.kind == "image"]
    if len(image):
        where = np.array([position[i] for i in image.image_id])
        top = rank(gallery[where], gallery, where, depth)  # never the product itself
        results.append(per_query(ids[top], image.relevant.tolist()).assign(kind="image"))
    out = pd.concat(results, ignore_index=True)
    out["articleType"] = pd.concat([text.articleType, image.articleType]).to_numpy()
    return out


def summarize(per_query_metrics: pd.DataFrame, prefix: str = "") -> dict:
    """Mean of every metric for text→image and image→image, + the gate metric."""
    out = {}
    for kind, group in per_query_metrics.groupby("kind"):
        for metric in [c for c in group.columns if c not in ("kind", "articleType")]:
            out[f"{prefix}{kind}_{metric}"] = float(group[metric].mean())
    # The gate metric: both kinds of search matter equally
    out[f"{prefix}ndcg_at_10"] = (
        out[f"{prefix}text_ndcg_at_10"] + out[f"{prefix}image_ndcg_at_10"]
    ) / 2
    return out