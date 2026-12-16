"""Export the champion's two CLIP towers to ONNX, a format any runtime can load.

PyTorch runs the model op by op from Python. ONNX saves the whole computation as a graph
(a file), which optimized runtimes then execute: ONNX Runtime (CPU or GPU) and TensorRT
(which compiles the graph into kernels for one specific GPU).

Files:
- image_fp32.onnx, text_fp32.onnx  exact copies of the two towers
- image_fp16.onnx  the image tower in half precision (half the memory, faster on GPUs),
                   for TensorRT. TensorRT 11 has no "use FP16" switch any more: precision
                   comes from the graph itself. Input and output stay float32.
                   (The text tower stays fp32: exporting it in fp16 mixes precisions inside
                   transformers' attention code, and it's the small, cheap tower anyway.)

Both towers return NORMALIZED vectors, exactly like ClipEncoder.
Text is padded to CLIP's fixed 77 tokens, so only the batch size varies.

Run:  uv run python -m visual_search.onnx_export   → models/onnx/v{champion version}/
"""

import copy
import json
import logging
import warnings
from pathlib import Path

import onnx
import torch
import torch.nn.functional as F
from mlops_platform.config import ROOT
from torch import nn

log = logging.getLogger(__name__)

TEXT_LENGTH = 77  # CLIP's maximum (and fixed) text length in tokens
OPSET = 18
ONNX_DIR = ROOT / "models" / "onnx"


def _vectors(out) -> torch.Tensor:
    v = out if torch.is_tensor(out) else out.pooler_output
    return F.normalize(v.float(), dim=-1)


class ImageTower(nn.Module):
    def __init__(self, model, dtype=torch.float32):
        super().__init__()
        self.model, self.dtype = model, dtype

    def forward(self, pixel_values):
        return _vectors(self.model.get_image_features(pixel_values=pixel_values.to(self.dtype)))


class TextTower(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return _vectors(
            self.model.get_text_features(input_ids=input_ids, attention_mask=attention_mask)
        )


def _export(tower: nn.Module, args: tuple, names: list[str], path: Path) -> None:
    with warnings.catch_warnings():  # tracing notes about transformers' internals: harmless
        warnings.simplefilter("ignore")
        _trace(tower, args, names, path)
    onnx.checker.check_model(str(path))


def _trace(tower: nn.Module, args: tuple, names: list[str], path: Path) -> None:
    torch.onnx.export(
        tower,
        args,
        str(path),
        input_names=names,
        output_names=["embedding"],
        dynamic_axes={name: {0: "batch"} for name in [*names, "embedding"]},
        opset_version=OPSET,
        dynamo=False,  # the classic exporter: records one run of the model
    )


def export_onnx(encoder, folder, info: dict | None = None) -> Path:
    """Write the towers, the preprocessing files and an info file into `folder`."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    size = encoder.model.config.vision_config.image_size  # 224 for CLIP B/32
    pixels = torch.zeros(2, 3, size, size)
    tokens = torch.ones(2, TEXT_LENGTH, dtype=torch.long)
    with torch.no_grad():
        model = copy.deepcopy(encoder.model).to("cpu", torch.float32).eval()
        _export(ImageTower(model), (pixels,), ["pixel_values"], folder / "image_fp32.onnx")
        _export(
            TextTower(model),
            (tokens, tokens),
            ["input_ids", "attention_mask"],
            folder / "text_fp32.onnx",
        )
        half = model.to(torch.float16)
        _export(
            ImageTower(half, torch.float16), (pixels,), ["pixel_values"], folder / "image_fp16.onnx"
        )
    log.info("Exported image (fp32, fp16) and text (fp32) towers → %s", folder)
    encoder.processor.save_pretrained(folder)  # tokenizer + image resizing settings
    (folder / "onnx_info.json").write_text(
        json.dumps(
            {**(info or {}), "dim": encoder.dim, "image_size": size, "text_length": TEXT_LENGTH},
            indent=2,
        )
    )
    return folder


def export_champion(target_dir=ONNX_DIR, force: bool = False) -> Path:
    """Export the @champion to target_dir/v{version} (skipped if it's already there)."""
    from visual_search.build_index import load_champion
    from visual_search.pipeline import MODEL_NAME

    encoder, version = load_champion()
    folder = Path(target_dir) / f"v{version}"
    if force or not (folder / "onnx_info.json").exists():
        export_onnx(encoder, folder, {"model_name": MODEL_NAME, "model_version": version})
    else:
        log.info("v%s already exported in %s", version, folder)
    return folder


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    export_champion()