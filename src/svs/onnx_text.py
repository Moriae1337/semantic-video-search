"""CLIP text encoder on ONNX Runtime: query embeddings without torch.

Used by the deployed server (512 MB RAM, no GPU). Same vectors as `ClipEmbedder.embed_text`
(checked by scripts/export_onnx.py), so it searches the index built with torch.
Images can't be embedded here: indexing stays on the GPU machine.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Sequence
from html import unescape
from pathlib import Path

import numpy as np

from svs.config import Settings

CONTEXT = 77  # CLIP's fixed text length
SOT, EOT = 49406, 49407  # start/end-of-text token ids


def model_dir(settings: Settings) -> Path:
    slug = re.sub(r"[^a-z0-9]+", "_", settings.model_tag.lower()).strip("_")
    return settings.data_dir / "models" / slug


def _clean(text: str) -> str:
    """open_clip's basic_clean + whitespace_clean (without ftfy, which only fixes mojibake)."""
    return re.sub(r"\s+", " ", unescape(unescape(text))).strip().lower()


class OnnxTextEmbedder:
    def __init__(
        self, onnx_path: Path, tokenizer_path: Path, model_tag: str = "", threads: int = 0
    ):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
            opts.inter_op_num_threads = threads
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        # Measured on the fp16 model, one thread: this cuts the process from ~470 to ~230 MB
        # for ~10-20 ms more per query. The memory arena keeps big buffers between calls, and
        # full graph optimization pre-converts fp16 weights to fp32 copies.
        opts.enable_cpu_mem_arena = False
        opts.enable_mem_pattern = False
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        self.session = ort.InferenceSession(
            str(onnx_path), opts, providers=["CPUExecutionProvider"]
        )
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.model_tag = model_tag
        self.dim = self.session.get_outputs()[0].shape[-1]
        # One inference at a time: on a tiny server parallel runs don't go faster, but each one
        # allocates its own buffers, and a few at once would exceed the memory limit.
        self._lock = threading.Lock()

    def tokenize(self, texts: Sequence[str]) -> np.ndarray:
        """Same ids as open_clip's tokenizer: [SOT] bpe... [EOT], cut to 77, padded with 0."""
        out = np.zeros((len(texts), CONTEXT), dtype=np.int64)
        for i, enc in enumerate(
            self.tokenizer.encode_batch([_clean(t) for t in texts], add_special_tokens=False)
        ):
            ids = [SOT, *enc.ids[: CONTEXT - 2], EOT]
            out[i, : len(ids)] = ids
        return out

    def embed_text(self, texts: Sequence[str]) -> np.ndarray:
        tokens = self.tokenize(texts)
        with self._lock:
            (vecs,) = self.session.run(None, {"tokens": tokens})
        vecs = vecs.astype(np.float32)
        return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)

    def embed_images(self, images):  # pragma: no cover - not available on the server
        raise NotImplementedError("the ONNX backend embeds text only; index on a torch machine")


def onnx_embedder(settings: Settings) -> OnnxTextEmbedder:
    d = model_dir(settings)
    return OnnxTextEmbedder(
        d / settings.onnx_file, d / "tokenizer.json", settings.model_tag, settings.onnx_threads
    )
