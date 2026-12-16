"""CLIP encoder: products' photos and shoppers' words → vectors in the same space.

Every vector is normalized (length 1), so the dot product of two vectors is their
cosine similarity: 1 = same direction (very similar), 0 = unrelated.
"""

import io
import logging

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

log = logging.getLogger(__name__)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _vectors(out) -> torch.Tensor:
    """transformers 5 returns an output object, older versions a tensor."""
    v = out if torch.is_tensor(out) else out.pooler_output
    return v / v.norm(dim=-1, keepdim=True)


def decode(image: bytes) -> Image.Image:
    return Image.open(io.BytesIO(image)).convert("RGB")


class ClipEncoder:
    def __init__(self, name_or_path: str, device: str = DEVICE):
        self.name = str(name_or_path)
        self.device = device
        self.model = CLIPModel.from_pretrained(name_or_path).to(device).eval()
        self.processor = CLIPProcessor.from_pretrained(name_or_path)
        self.dim = self.model.config.projection_dim

    @torch.no_grad()
    def images(self, images: list[bytes], batch: int = 64) -> np.ndarray:
        out = []
        for i in range(0, len(images), batch):
            pics = [decode(b) for b in images[i : i + batch]]
            inputs = self.processor(images=pics, return_tensors="pt").to(self.device)
            out.append(_vectors(self.model.get_image_features(**inputs)).float().cpu())
        return torch.cat(out).numpy() if out else np.zeros((0, self.dim), np.float32)

    @torch.no_grad()
    def texts(self, texts: list[str], batch: int = 256) -> np.ndarray:
        out = []
        for i in range(0, len(texts), batch):
            inputs = self.processor(
                text=texts[i : i + batch], return_tensors="pt", padding=True, truncation=True
            ).to(self.device)
            out.append(_vectors(self.model.get_text_features(**inputs)).float().cpu())
        return torch.cat(out).numpy() if out else np.zeros((0, self.dim), np.float32)

    def save(self, path) -> None:
        self.model.save_pretrained(path)
        self.processor.save_pretrained(path)