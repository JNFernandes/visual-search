"""CLIP adapter end to end, with a tiny random CLIP (1 MB) instead of the real 600 MB one."""

import mlflow
import numpy as np
import pandas as pd
import pytest
from conftest import jpeg

from visual_search.encoder import ClipEncoder
from visual_search.models import ClipModel, ClipSearchModel

TINY = "hf-internal-testing/tiny-random-CLIPModel"


@pytest.fixture(scope="module")
def encoder() -> ClipEncoder:
    return ClipEncoder(TINY, device="cpu")


def test_embeddings_are_normalized_and_share_one_space(encoder):
    images = encoder.images([jpeg(), jpeg((200, 30, 30))])
    texts = encoder.texts(["men black sports shoes", "red handbag", "blue tshirt"])
    assert images.shape == (2, encoder.dim) and texts.shape == (3, encoder.dim)
    np.testing.assert_allclose(np.linalg.norm(images, axis=1), 1, rtol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(texts, axis=1), 1, rtol=1e-5)


def test_adapter_evaluates_on_the_split_queries(dataset):
    splits = dataset.run()
    model = ClipModel("tiny", TINY)
    model.fit(splits)
    metrics = model.evaluate(splits)
    for key in ("text_recall_at_10", "image_ndcg_at_10", "ndcg_at_10", "val_ndcg_at_10"):
        assert 0 <= metrics[key] <= 1, key
    assert set(model.per_query.kind) == {"text", "image"}


def test_saved_model_embeds_text_and_images(tmp_path, encoder):
    folder = tmp_path / "clip"
    encoder.save(folder)
    mlflow.pyfunc.save_model(
        tmp_path / "saved", python_model=ClipSearchModel(), artifacts={"clip": str(folder)}
    )
    model = mlflow.pyfunc.load_model(str(tmp_path / "saved"))
    out = model.predict(pd.DataFrame({"text": ["red handbag", None], "image": [None, jpeg()]}))
    vectors = np.stack(out.embedding)
    assert vectors.shape == (2, encoder.dim)
    np.testing.assert_allclose(vectors[0], encoder.texts(["red handbag"])[0], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(vectors[1], encoder.images([jpeg()])[0], rtol=1e-4, atol=1e-5)