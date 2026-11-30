"""Read video metadata: file -> `Video` (duration, fps, resolution). No frames are decoded."""

from __future__ import annotations

from pathlib import Path

import av
from av.error import FFmpegError

from svs.schemas import Video, make_video_id


class IngestError(RuntimeError):
    """A video can't be processed (missing, broken, no video stream). One file, not the run."""


def _duration(container: av.container.InputContainer, stream: av.video.stream.VideoStream) -> float:
    """Stream duration if known, else container duration, else 0 (planner then skips the video)."""
    if stream.duration is not None and stream.time_base is not None:
        return float(stream.duration * stream.time_base)
    if container.duration is not None:
        return container.duration / av.time_base
    return 0.0


def probe_video(path: str | Path, data_dir: str | Path | None = None) -> Video:
    """Metadata of one video. `Video.path` is relative to `data_dir` when the file is inside it."""
    path = Path(path)
    try:
        container = av.open(str(path))
    except (FFmpegError, OSError) as e:
        raise IngestError(f"{path.name}: cannot open ({e})") from e

    with container:
        if not container.streams.video:
            raise IngestError(f"{path.name}: no video stream")
        stream = container.streams.video[0]
        rate = stream.average_rate or stream.guessed_rate
        fps = float(rate) if rate else 0.0
        width, height = stream.codec_context.width, stream.codec_context.height
        duration = _duration(container, stream)

    if fps <= 0 or width <= 0 or height <= 0:
        raise IngestError(f"{path.name}: bad stream info (fps={fps}, size={width}x{height})")

    rel = path
    if data_dir is not None and path.resolve().is_relative_to(Path(data_dir).resolve()):
        rel = path.resolve().relative_to(Path(data_dir).resolve())

    return Video(
        video_id=make_video_id(path),
        path=rel.as_posix(),
        duration=max(duration, 0.0),
        fps=fps,
        width=width,
        height=height,
        title=path.stem,
    )
