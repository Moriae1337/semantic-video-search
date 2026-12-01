"""One video end to end: file -> `Video` + `list[Segment]` with frames and thumbnails on disk.

Layout under SVS_DATA_DIR (paths stored in `Segment` are relative to it, per the contract):

    frames/<video_id>/manifest.json         Video + segments; written last = "video is done"
    frames/<video_id>/<index:05d>/f0.jpg    frames given to the model
    frames/<video_id>/<index:05d>/thumb.jpg thumbnail for the results list
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from svs.config import Settings, get_settings
from svs.ingest.frames import FrameRequest, extract_frames
from svs.ingest.probe import IngestError, probe_video
from svs.ingest.segment import plan_segments
from svs.manifest import (  # noqa: F401  (re-exported: old import path)
    FRAMES_SUBDIR,
    MANIFEST,
    ProcessedVideo,
    load_processed,
    manifest_path,
    video_dir,
)
from svs.schemas import Segment, make_segment_id


def process_video(path: str | Path, settings: Settings | None = None) -> ProcessedVideo:
    """Probe, plan, extract frames and thumbnails, write the manifest.

    Raises `IngestError` for a file that can't be used (broken, no frames, zero duration).
    """
    s = settings or get_settings()
    video = probe_video(path, data_dir=s.data_dir)
    plans = plan_segments(video.duration, s.segment_seconds, s.frames_per_segment)
    if not plans:
        raise IngestError(f"{Path(path).name}: duration {video.duration:.3f}s, nothing to index")

    base = video_dir(video.video_id)
    requests: list[FrameRequest] = []
    segments: list[Segment] = []
    for plan in plans:
        seg_dir = base / f"{plan.index:05d}"
        frame_paths = [(seg_dir / f"f{i}.jpg").as_posix() for i in range(len(plan.frame_times))]
        thumb = (seg_dir / "thumb.jpg").as_posix()

        requests += [
            FrameRequest(t, s.data_dir / p, s.frame_size)
            for t, p in zip(plan.frame_times, frame_paths, strict=True)
        ]
        middle = (plan.start + plan.end) / 2
        requests.append(FrameRequest(middle, s.data_dir / thumb, s.thumbnail_size))

        segments.append(
            Segment(
                segment_id=make_segment_id(video.video_id, plan.index),
                video_id=video.video_id,
                index=plan.index,
                start=plan.start,
                end=plan.end,
                frame_paths=frame_paths,
                frame_times=list(plan.frame_times),
                thumbnail_path=thumb,
                clip_path=None,  # clips are cut on request
            )
        )

    extract_frames(path, requests, quality=s.jpeg_quality, threads=s.decode_threads)
    result = ProcessedVideo(video, segments)
    _write_manifest(result, s)
    return result


def _write_manifest(result: ProcessedVideo, settings: Settings) -> None:
    """Write to a temp file and rename: a manifest on disk is always complete."""
    target = manifest_path(result.video.video_id, settings)
    target.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "video": result.video.model_dump(mode="json"),
        "segments": [seg.model_dump(mode="json") for seg in result.segments],
    }
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, target)
