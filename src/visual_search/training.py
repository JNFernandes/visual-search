"""Fine-tuning CLIP on the shop's own labels (Step 6).

Zero-shot CLIP learned "similar" from internet captions, where nobody tells a kurti from
a kurta or flats from sandals. Here it learns the shop's meaning of similar:

- image ↔ text   each photo should match its caption "gender colour type"
                 (products with the SAME caption are all right answers, not wrong ones)
- image ↔ image  photos with the same type AND colour should be close
                 (exactly what "more like this" is scored on)

Only the top of the model is trained (the last blocks of both towers + the projections):
the bottom layers already see shapes and colours well, and freezing them keeps memory low
and stops the model forgetting what it knew (with 30k photos it could overfit).
"""

import io
import logging

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from visual_search.queries import query_text

log = logging.getLogger(__name__)


def captions(products: pd.DataFrame) -> list[str]:
    return [
        query_text(g, c, t)
        for g, c, t in zip(products.gender, products.baseColour, products.articleType, strict=True)
    ]


def same(keys: list) -> torch.Tensor:
    """n×n matrix: 1 where two items share the key."""
    codes = torch.as_tensor(pd.factorize(pd.Series(keys))[0])
    return (codes[:, None] == codes[None, :]).float()


def soft_cross_entropy(logits: torch.Tensor, positives: torch.Tensor) -> torch.Tensor:
    """Cross-entropy where every positive shares the target (several right answers)."""
    targets = positives / positives.sum(dim=1, keepdim=True)
    return -(targets * F.log_softmax(logits, dim=1)).sum(dim=1).mean()


def contrastive_loss(images, texts, caption_keys, look_keys, scale: float) -> torch.Tensor:
    """images, texts: normalized vectors of one batch (row i = product i)."""
    same_caption = same(caption_keys).to(images.device)
    logits = scale * images @ texts.T
    image_text = (
        soft_cross_entropy(logits, same_caption) + soft_cross_entropy(logits.T, same_caption)
    ) / 2

    # image ↔ image: positives = OTHER products with the same type and colour
    same_look = same(look_keys).to(images.device)
    same_look.fill_diagonal_(0)
    has_pair = same_look.sum(dim=1) > 0
    if not has_pair.any():
        return image_text
    sim = (scale * images @ images.T).float()
    sim = sim.masked_fill(torch.eye(len(sim), dtype=torch.bool, device=sim.device), -1e4)
    image_image = soft_cross_entropy(sim[has_pair], same_look[has_pair])
    return image_text + image_image


def unfreeze_top(model, blocks: int) -> int:
    """Freeze everything, then unfreeze the last `blocks` of each tower + projections."""
    for p in model.parameters():
        p.requires_grad = False
    parts = [model.visual_projection, model.text_projection]
    parts += [model.vision_model.post_layernorm, model.text_model.final_layer_norm]
    parts += list(model.vision_model.encoder.layers[-blocks:])
    parts += list(model.text_model.encoder.layers[-blocks:])
    for part in parts:
        for p in part.parameters():
            p.requires_grad = True
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _features(out) -> torch.Tensor:
    v = out if torch.is_tensor(out) else out.pooler_output
    return F.normalize(v.float(), dim=-1)


def train_epoch(encoder, products: pd.DataFrame, optimizer, scheduler, batch: int, seed: int):
    """One pass over the products in random batches. Returns the mean loss."""
    model, processor, device = encoder.model, encoder.processor, encoder.device
    model.train()
    scale = float(model.logit_scale.exp().detach())  # CLIP's own temperature (100), frozen
    caps = captions(products)
    looks = list(zip(products.articleType, products.baseColour, strict=True))
    order = np.random.default_rng(seed).permutation(len(products))
    losses = []
    for start in range(0, len(order) - 1, batch):
        rows = order[start : start + batch]
        if len(rows) < 2:
            break
        pics = [Image.open(io.BytesIO(products.image.iat[i])).convert("RGB") for i in rows]
        inputs = processor(
            text=[caps[i] for i in rows],
            images=pics,
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(device)
        with torch.autocast(device.split(":")[0], torch.bfloat16, enabled=device != "cpu"):
            images = _features(model.get_image_features(pixel_values=inputs["pixel_values"]))
            texts = _features(
                model.get_text_features(
                    input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]
                )
            )
        loss = contrastive_loss(
            images, texts, [caps[i] for i in rows], [looks[i] for i in rows], scale
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        losses.append(loss.item())
    model.eval()
    return float(np.mean(losses))