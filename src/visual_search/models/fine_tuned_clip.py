"""Fine-tuned CLIP (Step 6): CLIP trained on the train split's photos and labels.

fit() trains for `epochs`, scoring the validation queries after each epoch, and keeps the
epoch that scored best (validation picks the epoch; test stays untouched for the gate).
Saved and served exactly like the zero-shot model: the encoder inside ClipSearchModel.
"""

import copy
import logging
import math
from typing import Any

import mlflow
import pandas as pd
import torch
from mlops_platform.core.interfaces import DataSplits

from visual_search.encoder import ClipEncoder
from visual_search.metrics import evaluate_queries, summarize
from visual_search.models.clip_model import ClipModel, load_split
from visual_search.training import train_epoch, unfreeze_top

log = logging.getLogger(__name__)

DEFAULTS = {"epochs": 3, "lr": 2e-5, "batch": 128, "blocks": 2, "weight_decay": 0.1, "seed": 42}


class FineTunedClipModel(ClipModel):
    def __init__(self, name: str, checkpoint: str, **params):
        super().__init__(name, checkpoint)
        self.train_params = {**DEFAULTS, **params}

    def params(self) -> dict[str, Any]:
        return {"checkpoint": self.checkpoint, "fine_tuned": True, **self.train_params}

    def fit(self, splits: DataSplits) -> None:
        p = self.train_params
        torch.manual_seed(p["seed"])
        self.encoder = ClipEncoder(self.checkpoint)
        trainable = unfreeze_top(self.encoder.model, p["blocks"])
        log.info("[%s] training %.1fM parameters", self.name, trainable / 1e6)

        train = pd.read_parquet(splits.train)
        products, queries = load_split(splits.validation)
        steps = p["epochs"] * math.ceil(len(train) / p["batch"])
        optimizer = torch.optim.AdamW(
            [x for x in self.encoder.model.parameters() if x.requires_grad],
            lr=p["lr"],
            weight_decay=p["weight_decay"],
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)

        best = summarize(evaluate_queries(self.encoder, products, queries), "val_")  # epoch 0
        best_state = None  # None = zero-shot stayed best
        mlflow.log_metrics(
            {"val_ndcg_at_10_by_epoch": best["val_ndcg_at_10"], "best_epoch": 0}, step=0
        )
        log.info("[%s] epoch 0 (zero-shot) val_ndcg_at_10=%.4f", self.name, best["val_ndcg_at_10"])
        for epoch in range(1, p["epochs"] + 1):
            loss = train_epoch(
                self.encoder, train, optimizer, scheduler, p["batch"], p["seed"] + epoch
            )
            scores = summarize(evaluate_queries(self.encoder, products, queries), "val_")
            mlflow.log_metrics(
                {"train_loss": loss, "val_ndcg_at_10_by_epoch": scores["val_ndcg_at_10"]},
                step=epoch,
            )
            log.info(
                "[%s] epoch %d loss=%.4f val_ndcg_at_10=%.4f",
                self.name,
                epoch,
                loss,
                scores["val_ndcg_at_10"],
            )
            if scores["val_ndcg_at_10"] > best["val_ndcg_at_10"]:
                best = scores
                best_state = copy.deepcopy(self.encoder.model.state_dict())
                mlflow.log_metric("best_epoch", epoch)

        if best_state is not None:
            self.encoder.model.load_state_dict(best_state)
        self.encoder.model.eval()
        for x in self.encoder.model.parameters():
            x.requires_grad = False
        self.validation_metrics = best