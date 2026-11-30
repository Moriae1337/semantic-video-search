"""ONNX text encoder: same tokens and vectors as open_clip. Needs the exported model locally
(scripts/export_onnx.py), so it's skipped in CI."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("tokenizers")

from svs.config import Settings, get_settings  # noqa: E402
from svs.onnx_text import CONTEXT, EOT, SOT, OnnxTextEmbedder, _clean, model_dir  # noqa: E402

MODEL = model_dir(get_settings())
needs_model = pytest.mark.skipif(
    not (MODEL / "text_fp16.onnx").exists(), reason="run scripts/export_onnx.py first"
)


def test_clean_matches_open_clip_rules():
    assert _clean("  A &amp; B\n\tDog  ") == "a & b dog"


def test_model_dir_is_per_model(tmp_path):
    s = Settings(data_dir=tmp_path, _env_file=None)
    assert model_dir(s) == tmp_path / "models" / "vit_b_32_laion2b_s34b_b79k"


@pytest.fixture(scope="module")
def emb():
    return OnnxTextEmbedder(MODEL / "text_fp16.onnx", MODEL / "tokenizer.json", threads=1)


@needs_model
def test_tokens_layout(emb):
    ids = emb.tokenize(["a dog", "word " * 200])
    assert ids.shape == (2, CONTEXT)
    assert ids[0, 0] == SOT and EOT in ids[0] and ids[0, -1] == 0  # padded
    assert ids[1, 0] == SOT and ids[1, -1] == EOT  # long text cut to 77, still ends with EOT


@needs_model
def test_vectors_are_normalised_and_meaningful(emb):
    v = emb.embed_text(["a dog running on grass", "a puppy playing in a park", "a stock chart"])
    assert v.shape == (3, 512)
    assert np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-4)
    assert v[0] @ v[1] > v[0] @ v[2]


@needs_model
@pytest.mark.slow
def test_same_as_open_clip(emb):
    open_clip = pytest.importorskip("open_clip")
    torch = pytest.importorskip("torch")
    s = get_settings()
    model, _, _ = open_clip.create_model_and_transforms(s.model_name, pretrained=s.model_pretrained)
    tok = open_clip.get_tokenizer(s.model_name)
    texts = ["a man cooking in a kitchen", "Two   cats &amp; a DOG", "x " * 100]
    assert (emb.tokenize(texts) == tok(texts).numpy()).all()
    with torch.no_grad():
        ref = model.eval().encode_text(tok(texts), normalize=True).numpy()
    assert ((emb.embed_text(texts) * ref).sum(axis=1) > 0.9999).all()
