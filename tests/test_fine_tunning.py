"""Fine-tuning: the loss rewards the shop's notion of similar; the adapter trains and saves."""

import mlflow
import torch
import torch.nn.functional as F

from visual_search.encoder import ClipEncoder
from visual_search.models import FineTunedClipModel
from visual_search.training import contrastive_loss, same, soft_cross_entropy, unfreeze_top

TINY = "hf-internal-testing/tiny-random-CLIPModel"


def test_same_marks_items_sharing_a_key():
    assert same(["a", "b", "a"]).tolist() == [[1, 0, 1], [0, 1, 0], [1, 0, 1]]


def test_several_right_answers_share_the_target():
    both_right = torch.tensor([[1.0, 1.0, 0.0]])
    equal = soft_cross_entropy(torch.tensor([[5.0, 5.0, -5.0]]), both_right)
    favours_one = soft_cross_entropy(torch.tensor([[10.0, 0.0, -5.0]]), both_right)
    assert equal < favours_one  # no penalty for ranking two right answers side by side


def test_loss_is_lower_when_matching_items_are_close():
    torch.manual_seed(0)
    a, b = F.normalize(torch.randn(2, 16), dim=-1)
    images = torch.stack([a, a, b, b])  # two looks, two products each
    keys = ["black flats", "black flats", "red bag", "red bag"]
    looks = [("Flats", "Black"), ("Flats", "Black"), ("Handbags", "Red"), ("Handbags", "Red")]
    aligned = contrastive_loss(images, images, keys, looks, scale=10)
    shuffled = contrastive_loss(images, images[[2, 3, 0, 1]], keys, looks, scale=10)
    assert aligned < shuffled


def test_only_the_top_of_the_model_is_trained():
    model = ClipEncoder(TINY, device="cpu").model
    total = sum(p.numel() for p in model.parameters())
    trainable = unfreeze_top(model, blocks=1)
    assert 0 < trainable < total
    assert not model.vision_model.embeddings.patch_embedding.weight.requires_grad
    assert model.visual_projection.weight.requires_grad
    assert model.text_model.encoder.layers[-1].mlp.fc1.weight.requires_grad


def test_adapter_trains_keeps_the_best_epoch_and_scores(dataset, tmp_path):
    splits = dataset.run()
    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    model = FineTunedClipModel("tiny_ft", TINY, epochs=2, batch=8, lr=1e-3)
    with mlflow.start_run() as run:
        model.fit(splits)
        metrics = model.evaluate(splits)
    assert 0 <= metrics["ndcg_at_10"] <= 1 and "val_ndcg_at_10" in metrics
    assert model.params()["fine_tuned"] is True and model.params()["epochs"] == 2
    history = mlflow.MlflowClient().get_metric_history(run.info.run_id, "val_ndcg_at_10_by_epoch")
    assert [m.step for m in history] == [0, 1, 2]
    best = max(m.value for m in history)
    assert metrics["val_ndcg_at_10"] == best  # the kept epoch is the best one
    assert not any(p.requires_grad for p in model.encoder.model.parameters())