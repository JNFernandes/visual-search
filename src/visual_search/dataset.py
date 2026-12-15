"""FashionDataset: this project's BaseDataset.

ingest   -> join the product details with the sharp images, on the product id
validate -> ids, required details, every image decodes
split    -> train / validation / test BY PRODUCT NAME, plus evaluation queries

Run:  uv run python -m visual_search.dataset
"""

import hashlib
import io
import logging

import pandas as pd
from mlops_platform.core.interfaces import BaseDataset, DataSplits
from PIL import Image

from visual_search.config import SearchConfig
from visual_search.queries import build_queries

log = logging.getLogger(__name__)

DETAILS = [
    "id", "gender", "masterCategory", "subCategory", "articleType",
    "baseColour", "season", "year", "usage", "productDisplayName",
]  # fmt: skip
REQUIRED = ["id", "gender", "articleType", "baseColour", "productDisplayName"]
SPLITS = ("train", "validation", "test")


def _parquets(folder) -> list:
    files = sorted(folder.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No .parquet files in {folder} (run `uv run dvc pull`)")
    return files


def split_of(name: str, validation_share: float, test_share: float) -> str:
    """Stable split from the product NAME: the same name always lands in the same split."""
    bucket = int(hashlib.md5(name.encode()).hexdigest(), 16) % 10_000 / 10_000
    if bucket < test_share:
        return "test"
    if bucket < test_share + validation_share:
        return "validation"
    return "train"


class FashionDataset(BaseDataset):
    name = "fashion"

    def __init__(self, config: SearchConfig | None = None):
        self.config = config or SearchConfig()
        self.products = pd.DataFrame()

    # ------------------------------------------------------------------ ingest
    def ingest(self) -> None:
        c = self.config
        details = pd.concat(
            [pd.read_parquet(f, columns=DETAILS) for f in _parquets(c.details_dir)],
            ignore_index=True,
        )
        images = pd.concat(
            [pd.read_parquet(f, columns=["id", "image"]) for f in _parquets(c.images_dir)],
            ignore_index=True,
        )
        images["id"] = pd.to_numeric(images.id, errors="coerce")  # stored as text there
        self._unmatched = len(images) - images.id.isin(details.id).sum()
        images = images.dropna(subset=["id"]).astype({"id": "int64"})
        df = details.merge(images, on="id", how="inner")
        df["image"] = df.image.map(lambda d: d["bytes"])  # keep the JPEG bytes only
        self.products = df.sort_values("id", ignore_index=True)
        log.info(
            "Joined %s products (%s with details, %s images, %s images without details)",
            f"{len(df):,}",
            f"{len(details):,}",
            f"{len(images):,}",
            f"{self._unmatched:,}",
        )

    # ---------------------------------------------------------------- validate
    def validate(self) -> None:
        """Fail fast: duplicated ids, missing details or a broken image must never reach a model."""
        df = self.products
        problems = []
        if df.empty:
            problems.append("no products (call ingest() first)")
        if not df.id.is_unique:
            problems.append(f"{df.id.duplicated().sum()} duplicated ids")
        empty = [
            c for c in REQUIRED if df[c].isna().any() or (df[c].astype(str).str.strip() == "").any()
        ]
        if empty:
            problems.append(f"missing values in {empty}")
        broken = [i for i, b in zip(df.id, df.image, strict=True) if not _decodes(b)]
        if broken:
            problems.append(f"{len(broken)} images don't decode (ids {broken[:5]}...)")
        if problems:
            raise ValueError("Invalid raw data:\n- " + "\n- ".join(problems))
        log.info("Validation passed: %s products, every image decodes", f"{len(df):,}")

    # ------------------------------------------------------------------- split
    def split(self) -> DataSplits:
        c = self.config
        df = self.products.assign(
            split=self.products.productDisplayName.map(
                lambda n: split_of(n, c.validation_share, c.test_share)
            )
        )
        out = c.processed_dir
        out.mkdir(parents=True, exist_ok=True)
        paths = {}
        for name in SPLITS:
            part = df[df.split == name].drop(columns="split").reset_index(drop=True)
            paths[name] = out / f"{name}.parquet"
            part.to_parquet(paths[name], index=False)
            if name != "train":  # queries are answered within their own split
                queries = build_queries(part, c.min_relevant, c.image_queries, c.seed)
                queries.to_parquet(out / f"queries_{name}.parquet", index=False)
            log.info(
                "%-10s %6s products  %4d article types%s",
                name,
                f"{len(part):,}",
                part.articleType.nunique(),
                "" if name == "train" else f"  {len(queries):,} queries",
            )
        return DataSplits(train=paths["train"], validation=paths["validation"], test=paths["test"])

    # ------------------------------------------------------------- fingerprint
    def fingerprint(self) -> str:
        """md5 of every raw file: changes whenever the data changes (logged with every run)."""
        h = hashlib.md5()
        for f in [*_parquets(self.config.details_dir), *_parquets(self.config.images_dir)]:
            with open(f, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
        return h.hexdigest()


def _decodes(data: bytes) -> bool:
    try:
        with Image.open(io.BytesIO(data)) as img:
            img.verify()
        return True
    except Exception:
        return False


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    FashionDataset().run()
