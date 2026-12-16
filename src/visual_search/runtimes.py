"""Three ways to run the same CLIP encoder, with one interface: .images() and .texts().

- PyTorchRuntime   the model as trained (the reference)
- OnnxRuntime      the exported fp32 graph in ONNX Runtime (GPU if available, else CPU)
- TensorRTRuntime  the exported graphs compiled by TensorRT for THIS GPU
                   (image tower in fp16, text tower in fp32)

All share the same preprocessing (photo → 224x224 pixels, text → 77 tokens), so any
difference in the vectors comes from the runtime alone. run_image/run_text take the
preprocessed arrays: that's the "model only" time the benchmark measures.
"""

import json
import logging
from pathlib import Path

import numpy as np
import torch  # import before onnxruntime: it loads the CUDA/cuDNN DLLs ONNX Runtime needs
from transformers import CLIPProcessor

from visual_search.encoder import decode
from visual_search.onnx_export import TEXT_LENGTH

log = logging.getLogger(__name__)


class Runtime:
    name = "runtime"

    def __init__(self, processor, dim: int):
        self.processor = processor
        self.dim = dim

    # preprocessing (CPU)
    def pixels(self, images: list[bytes]) -> np.ndarray:
        out = self.processor.image_processor(
            images=[decode(b) for b in images], return_tensors="np"
        )
        return out["pixel_values"].astype(np.float32)

    def tokens(self, texts: list[str]) -> dict[str, np.ndarray]:
        out = self.processor.tokenizer(
            texts,
            padding="max_length",
            max_length=TEXT_LENGTH,
            truncation=True,
            return_tensors="np",
        )
        return {k: out[k].astype(np.int64) for k in ("input_ids", "attention_mask")}

    # the model (subclasses)
    def run_image(self, pixels: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def run_text(self, tokens: dict[str, np.ndarray]) -> np.ndarray:
        raise NotImplementedError

    # same interface as ClipEncoder, so metrics.evaluate_queries works with any runtime
    def images(self, images: list[bytes], batch: int = 64) -> np.ndarray:
        parts = [
            self.run_image(self.pixels(images[i : i + batch])) for i in range(0, len(images), batch)
        ]
        return np.concatenate(parts) if parts else np.zeros((0, self.dim), np.float32)

    def texts(self, texts: list[str], batch: int = 64) -> np.ndarray:
        parts = [
            self.run_text(self.tokens(texts[i : i + batch])) for i in range(0, len(texts), batch)
        ]
        return np.concatenate(parts) if parts else np.zeros((0, self.dim), np.float32)


def _load(folder) -> tuple:
    folder = Path(folder)
    info = json.loads((folder / "onnx_info.json").read_text())
    return folder, CLIPProcessor.from_pretrained(folder), info


class PyTorchRuntime(Runtime):
    name = "pytorch"

    def __init__(self, encoder):
        super().__init__(encoder.processor, encoder.dim)
        self.encoder = encoder

    @torch.no_grad()
    def _run(self, fn, **inputs) -> np.ndarray:
        out = fn(**{k: torch.from_numpy(v).to(self.encoder.device) for k, v in inputs.items()})
        out = out if torch.is_tensor(out) else out.pooler_output
        return torch.nn.functional.normalize(out.float(), dim=-1).cpu().numpy()

    def run_image(self, pixels):
        return self._run(self.encoder.model.get_image_features, pixel_values=pixels)

    def run_text(self, tokens):
        return self._run(self.encoder.model.get_text_features, **tokens)


class OnnxRuntime(Runtime):
    name = "onnxruntime"

    def __init__(self, folder, device: str = "cuda"):
        import onnxruntime as ort

        folder, processor, info = _load(folder)
        super().__init__(processor, info["dim"])
        use_gpu = device == "cuda" and "CUDAExecutionProvider" in ort.get_available_providers()
        providers = ["CUDAExecutionProvider"] * use_gpu + ["CPUExecutionProvider"]
        self.image = ort.InferenceSession(str(folder / "image_fp32.onnx"), providers=providers)
        self.text = ort.InferenceSession(str(folder / "text_fp32.onnx"), providers=providers)
        self.provider = self.image.get_providers()[0]
        log.info("ONNX Runtime on %s", self.provider)

    def run_image(self, pixels):
        return self.image.run(None, {"pixel_values": pixels})[0]

    def run_text(self, tokens):
        return self.text.run(None, tokens)[0]


class _TensorRTModel:
    """One ONNX graph compiled into a TensorRT engine (built once, then loaded from disk).

    The engine is specific to this GPU and this TensorRT version: its file name carries
    the version, and a new GPU needs a rebuild (delete the .engine file).
    """

    def __init__(self, onnx_path: Path, batch: tuple[int, int, int] = (1, 16, 64)):
        import tensorrt as trt

        self.trt = trt
        logger = trt.Logger(trt.Logger.WARNING)
        engine_path = onnx_path.with_name(f"{onnx_path.stem}.trt{trt.__version__}.engine")
        if not engine_path.exists():
            log.info("Building TensorRT engine for %s (once, ~1-3 min) ...", onnx_path.name)
            engine_path.write_bytes(self._build(onnx_path, logger, batch))
        self.engine = trt.Runtime(logger).deserialize_cuda_engine(engine_path.read_bytes())
        self.context = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()  # its own CUDA stream (the default one adds waits)
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        mode = trt.TensorIOMode.INPUT
        self.inputs = [n for n in names if self.engine.get_tensor_mode(n) == mode]
        self.output = next(n for n in names if n not in self.inputs)
        self.dtypes = {
            trt.DataType.FLOAT: torch.float32,
            trt.DataType.HALF: torch.float16,
            trt.DataType.INT32: torch.int32,
            trt.DataType.INT64: torch.int64,
        }

    def _build(self, onnx_path: Path, logger, batch) -> bytes:
        trt = self.trt
        builder = trt.Builder(logger)
        network = builder.create_network(0)
        parser = trt.OnnxParser(network, logger)
        if not parser.parse_from_file(str(onnx_path)):
            errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
            raise RuntimeError(f"TensorRT could not read {onnx_path.name}: {errors}")
        config = builder.create_builder_config()
        profile = builder.create_optimization_profile()  # the batch sizes it must accept
        for i in range(network.num_inputs):
            tensor = network.get_input(i)
            rest = tuple(tensor.shape)[1:]
            profile.set_shape(tensor.name, *[(b, *rest) for b in batch])  # min, best, max
        config.add_optimization_profile(profile)
        engine = builder.build_serialized_network(network, config)
        if engine is None:
            raise RuntimeError(f"TensorRT could not build an engine for {onnx_path.name}")
        return bytes(engine)

    def __call__(self, feeds: dict[str, np.ndarray]) -> np.ndarray:
        with torch.cuda.stream(self.stream):  # copies + inference all on this stream
            keep = []  # GPU copies of the inputs must live until the run ends
            for name in self.inputs:
                dtype = self.dtypes[self.engine.get_tensor_dtype(name)]
                tensor = torch.from_numpy(np.ascontiguousarray(feeds[name])).to("cuda", dtype)
                self.context.set_input_shape(name, tuple(tensor.shape))
                self.context.set_tensor_address(name, tensor.data_ptr())
                keep.append(tensor)
            out = torch.empty(
                tuple(self.context.get_tensor_shape(self.output)),
                dtype=self.dtypes[self.engine.get_tensor_dtype(self.output)],
                device="cuda",
            )
            self.context.set_tensor_address(self.output, out.data_ptr())
            if not self.context.execute_async_v3(self.stream.cuda_stream):
                raise RuntimeError("TensorRT inference failed")
            return out.float().cpu().numpy()  # .cpu() waits for this stream to finish


class TensorRTRuntime(Runtime):
    name = "tensorrt"
    max_batch = 64

    def __init__(self, folder):
        if not torch.cuda.is_available():
            raise RuntimeError("TensorRT needs a CUDA GPU")
        folder, processor, info = _load(folder)
        super().__init__(processor, info["dim"])
        self.image = _TensorRTModel(folder / "image_fp16.onnx", (1, 16, self.max_batch))
        self.text = _TensorRTModel(folder / "text_fp32.onnx", (1, 16, self.max_batch))

    def run_image(self, pixels):
        return self.image({"pixel_values": pixels})

    def run_text(self, tokens):
        return self.text(tokens)


def load_runtime(folder, choice: str = "auto") -> Runtime:
    """'tensorrt', 'onnxruntime', or 'auto' = TensorRT if this machine can, else ONNX Runtime."""
    if choice in ("tensorrt", "auto"):
        try:
            return TensorRTRuntime(folder)
        except (ImportError, RuntimeError) as e:
            if choice == "tensorrt":
                raise
            log.warning("TensorRT unavailable (%s): using ONNX Runtime", e)
    if choice in ("onnxruntime", "auto"):
        return OnnxRuntime(folder)
    raise ValueError(f"Unknown runtime {choice!r}: use tensorrt, onnxruntime or auto")