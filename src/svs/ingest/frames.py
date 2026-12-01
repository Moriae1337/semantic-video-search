"""Decode frames at given timestamps and save them as JPEG.

One sequential pass over the video for all requests (frames of every segment + thumbnails).
For short clips this is faster and more reliable than seeking: seeking jumps to a keyframe and
decodes forward anyway, and seek accuracy varies between containers.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import av
from av.error import FFmpegError
from PIL import Image

from svs.ingest.probe import IngestError

# A frame counts as "at" time t if it starts no later than this before t (float noise in pts).
_EPS = 1e-4


@dataclass(frozen=True)
class FrameRequest:
    """Save the frame shown at `time` (seconds) to `path`, short side resized to `size` px."""

    time: float
    path: Path
    size: int


def _save(image: Image.Image, req: FrameRequest, quality: int) -> None:
    w, h = image.size
    scale = req.size / min(w, h)
    if scale < 1:  # downscale only, never upscale
        image = image.resize((round(w * scale), round(h * scale)), Image.Resampling.BICUBIC)
    req.path.parent.mkdir(parents=True, exist_ok=True)
    image.save(req.path, format="JPEG", quality=quality)


def extract_frames(
    video_path: str | Path, requests: list[FrameRequest], quality: int = 90, threads: int = 0
) -> None:
    """Save every requested frame. `threads`: FFmpeg decode threads, 0 = FFmpeg decides.

    - Takes the first decoded frame whose time is >= the requested time.
    - Requests past the real end of the video (metadata often lies) get the last frame.
    - A decode error midway keeps what was decoded so far; only "no frames at all" is fatal.
    """
    if not requests:
        return
    video_path = Path(video_path)
    pending = sorted(requests, key=lambda r: r.time)
    k = 0
    last_frame: av.VideoFrame | None = None  # keep a reference, convert to image only when saved

    try:
        container = av.open(str(video_path))
    except (FFmpegError, OSError) as e:
        raise IngestError(f"{video_path.name}: cannot open ({e})") from e

    with container:
        if not container.streams.video:
            raise IngestError(f"{video_path.name}: no video stream")
        stream = container.streams.video[0]
        if threads == 1:  # one core per video: parallelism comes only from the workers
            stream.codec_context.thread_count = 1
        else:  # FFmpeg also decodes one video with several threads (frame + slice threading)
            stream.thread_type = "AUTO"
            stream.codec_context.thread_count = threads
        try:
            for frame in container.decode(stream):
                if frame.time is None:
                    continue
                last_frame = frame
                image = None
                while k < len(pending) and frame.time >= pending[k].time - _EPS:
                    image = image or frame.to_image()
                    _save(image, pending[k], quality)
                    k += 1
                if k == len(pending):
                    return
        except FFmpegError as e:
            if last_frame is None:
                raise IngestError(f"{video_path.name}: decode failed ({e})") from e

    if last_frame is None:
        raise IngestError(f"{video_path.name}: no frames decoded")
    image = last_frame.to_image()
    for req in pending[k:]:
        _save(image, req, quality)
