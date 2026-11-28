"""Helpers for ingestion tests: tiny synthetic videos, no downloads."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

# One solid colour per second, so a saved frame tells which second it came from.
COLORS = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]


def make_video(path: Path, seconds: float = 3, fps: int = 10, size=(320, 240)) -> Path:
    """Synthetic mp4 without audio: second i is filled with COLORS[i % 4]."""
    import av

    w, h = size
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=fps)
        stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
        for i in range(round(seconds * fps)):
            img = np.full((h, w, 3), COLORS[(i // fps) % len(COLORS)], dtype=np.uint8)
            for packet in stream.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    return path


def dominant(path: Path) -> int:
    """Index of the strongest RGB channel (0=R, 1=G, 2=B)."""
    return int(np.asarray(Image.open(path)).reshape(-1, 3).mean(axis=0).argmax())
