"""Fake embedder shared by the end-to-end tests (no real model download)."""

from __future__ import annotations

import numpy as np
from PIL import Image

from svs.embeddings import l2_normalize

WORDS = {"red": [1, 0, 0], "green": [0, 1, 0], "blue": [0, 0, 1]}


class ColorEmbedder:
    """Fake CLIP: image -> mean RGB, text "red"/"green"/"blue" -> that colour. Same space."""

    dim, model_tag = 3, "fake/color"

    def embed_images(self, images):
        means = [np.asarray(Image.open(p), dtype=np.float32).mean(axis=(0, 1)) for p in images]
        return l2_normalize(np.stack(means))

    def embed_text(self, texts):
        return l2_normalize(np.array([WORDS[t] for t in texts], dtype=np.float32))
