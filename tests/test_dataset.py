"""FashionDataset: join, validation, the split by name, and the evaluation queries."""

import pandas as pd
import pytest
from conftest import write_raw

from visual_search.dataset import FashionDataset, split_of
from visual_search.queries import query_text


def test_ingest_joins_details_and_sharp_images(dataset):
    dataset.ingest()
    df = dataset.products
    assert len(df) == 2 * 3 * 3 * 4
    assert df.id.dtype == "int64"
    first = df.image.iloc[0]
    assert isinstance(first, bytes) and len(first) > 200  # the sharp copy, not the 6x8 one


def test_images_without_details_are_left_out(tmp_path):
    extra = lambda im: pd.concat(  # noqa: E731
        [im, pd.DataFrame({"id": ["999999"], "image": [im.image.iloc[0]]})]
    )
    ds = FashionDataset(write_raw(tmp_path, change_images=extra))
    ds.ingest()
    assert 999999 not in set(ds.products.id)
    assert ds._unmatched == 1


@pytest.mark.parametrize(
    ("change_details", "change_images", "message"),
    [
        (lambda d: d.assign(articleType=d.articleType.where(d.index != 3)), None, "missing"),
        (lambda d: d.assign(gender=d.gender.where(d.index != 5, " ")), None, "missing"),
        (
            None,
            lambda im: im.assign(
                image=[{"bytes": b"not a jpeg", "path": None}] + list(im.image[1:])
            ),
            "decode",
        ),
        (None, lambda im: pd.concat([im, im.iloc[[0]]]), "duplicated ids"),
    ],
)
def test_validation_rejects_bad_data(tmp_path, change_details, change_images, message):
    ds = FashionDataset(write_raw(tmp_path, change_details, change_images))
    ds.ingest()
    with pytest.raises(ValueError, match=message):
        ds.validate()


def test_split_keeps_every_name_in_one_split(dataset):
    splits = dataset.run()
    parts = {n: pd.read_parquet(getattr(splits, n)) for n in ("train", "validation", "test")}
    assert sum(len(p) for p in parts.values()) == len(dataset.products)
    names = {n: set(p.productDisplayName) for n, p in parts.items()}
    assert not names["train"] & names["test"]
    assert not names["train"] & names["validation"]
    assert not names["validation"] & names["test"]


def test_split_is_stable():
    assert split_of("Nike Men Black Shoes", 0.15, 0.15) == split_of(
        "Nike Men Black Shoes", 0.15, 0.15
    )
    shares = pd.Series([split_of(f"product {i}", 0.15, 0.15) for i in range(20_000)]).value_counts(
        normalize=True
    )
    assert shares["test"] == pytest.approx(0.15, abs=0.01)
    assert shares["validation"] == pytest.approx(0.15, abs=0.01)


def test_queries_have_correct_answers(dataset):
    splits = dataset.run()
    test = pd.read_parquet(splits.test)
    queries = pd.read_parquet(splits.test.parent / "queries_test.parquet")
    assert {"text", "image"} == set(queries.kind)
    for q in queries.itertuples():
        relevant = test[test.id.isin(q.relevant)]
        assert len(relevant) == len(q.relevant) > 0  # all answers are in this split
        assert (relevant.articleType == q.articleType).all()
        if q.kind == "text":
            row = relevant.iloc[0]
            assert q.text == query_text(row.gender, row.baseColour, row.articleType)
            assert relevant[["gender", "baseColour"]].nunique().max() == 1
        else:
            assert q.image_id not in q.relevant  # a product is never its own answer
            assert relevant.baseColour.nunique() == 1


def test_query_text_reads_like_a_search():
    assert query_text("Men", "Navy Blue", "Sports Shoes") == "men navy blue sports shoes"


def test_fingerprint_changes_with_the_data(tmp_path):
    a = FashionDataset(write_raw(tmp_path / "a")).fingerprint()
    b = FashionDataset(write_raw(tmp_path / "b", lambda d: d.assign(usage="Sports"))).fingerprint()
    assert a != b
