"""Send search traffic to the running API, to see monitoring react.

Run (with the API running):
  uv run python -m visual_search.replay --n 300            normal traffic
  uv run python -m visual_search.replay --n 300 --shift    what changes in the real world

Normal: the test split's text queries and product photos, like the evaluation.
Shift:  shoppers' phone photos (tilted, cropped, dim, blurry) instead of clean studio
        shots, and half the texts ask for things the shop doesn't sell.
"""

import argparse
import io
import time

import httpx
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter

from visual_search.config import SearchConfig
from visual_search.models.clip_model import load_split

API = "http://127.0.0.1:8001"
NOT_SOLD = [
    "laptop",
    "office chair",
    "coffee machine",
    "guitar",
    "car tyres",
    "garden hose",
    "dog food",
    "printer ink",
    "football",
    "bicycle helmet",
    "phone charger",
    "sofa",
    "something nice for my mum",
    "cheap gift under 10 euros",
    "kitchen knives",
    "tent",
]


def phone_photo(image: bytes, rng: np.random.Generator) -> bytes:
    """A studio product photo → what a shopper's phone might send."""
    img = Image.open(io.BytesIO(image)).convert("RGB")
    img = img.rotate(rng.uniform(-25, 25), expand=True, fillcolor=(90, 80, 70))  # tilted, table
    w, h = img.size
    s = rng.uniform(0.6, 0.8)  # cropped
    left, top = rng.uniform(0, 1 - s) * w, rng.uniform(0, 1 - s) * h
    img = img.crop((left, top, left + s * w, top + s * h))
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.35, 0.6))  # dim room
    img = img.filter(ImageFilter.GaussianBlur(rng.uniform(1, 2.5)))  # shaky hand
    out = io.BytesIO()
    img.save(out, format="JPEG", quality=60)
    return out.getvalue()


def traffic(n: int, shift: bool, seed: int = 0) -> list[tuple[str, object]]:
    rng = np.random.default_rng(seed)
    products, queries = load_split(SearchConfig().processed_dir / "test.parquet")
    texts = queries[queries.kind == "text"].text.to_numpy()
    photos = products.image.to_numpy()
    out = []
    for i in range(n):
        if i % 2 == 0:
            text = rng.choice(texts)
            if shift and rng.random() < 0.5:
                text = rng.choice(NOT_SOLD)
            out.append(("text", str(text)))
        else:
            photo = photos[rng.integers(len(photos))]
            out.append(("image", phone_photo(photo, rng) if shift else photo))
    return out


def replay(n: int, shift: bool, api: str = API) -> pd.DataFrame:
    rows = []
    with httpx.Client(base_url=api, timeout=30) as client:
        for kind, query in traffic(n, shift):
            start = time.perf_counter()
            if kind == "text":
                r = client.get("/search", params={"q": query, "k": 10})
            else:
                r = client.post("/search/image", files={"file": ("photo.jpg", query, "image/jpeg")})
            r.raise_for_status()
            body = r.json()
            rows.append(
                {
                    "kind": kind,
                    "top_score": body["results"][0]["score"] if body["results"] else None,
                    "api_ms": body["took_ms"],
                    "round_trip_ms": (time.perf_counter() - start) * 1000,
                }
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--shift", action="store_true")
    parser.add_argument("--api", default=API)
    args = parser.parse_args()
    result = replay(args.n, args.shift, args.api)
    print(f"Sent {len(result)} queries ({'shifted' if args.shift else 'normal'} traffic)")
    print(result.groupby("kind")[["top_score", "api_ms", "round_trip_ms"]].median().round(3))