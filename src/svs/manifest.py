"""Reading the on-disk layout of processed videos, without video decoding (no PyAV).

The server needs titles and paths from manifests but never decodes video, so this lives apart
from `svs.ingest.process`, which imports PyAV.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from svs.config import Settings, get_settings
from svs.schemas import Segment, Video

FRAMES_SUBDIR = "frames"
MANIFEST = "manifest.json"


@dataclass(frozen=True)
class ProcessedVideo:
    video: Video
    segments: list[Segment]


def video_dir(video_id: str) -> PurePosixPath:
    """Folder of one video's outputs, relative to SVS_DATA_DIR."""
    return PurePosixPath(FRAMES_SUBDIR) / video_id


def manifest_path(video_id: str, settings: Settings) -> Path:
    return settings.data_dir / video_dir(video_id) / MANIFEST


def load_processed(video_id: str, settings: Settings | None = None) -> ProcessedVideo | None:
    """Read a finished video back from its manifest, or None if it wasn't processed yet."""
    s = settings or get_settings()
    path = manifest_path(video_id, s)
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return ProcessedVideo(
        video=Video.model_validate(data["video"]),
        segments=[Segment.model_validate(x) for x in data["segments"]],
    )
