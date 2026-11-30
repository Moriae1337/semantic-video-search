"""A1: MSR-VTT dataset — download, captions, dev sample, statistics.

Source: Hugging Face mirror `AlexZigma/msr-vtt`, pinned to one revision so every machine gets
the same files. 10,000 clips (10-30 s, ~41 h), 20 captions per clip, ~6.5 GB.
Videos are streamed out of the remote zips one by one: no zip is stored on disk, and an
interrupted download resumes where it stopped.
"""

from __future__ import annotations

import json
import random
import shutil
import zipfile
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = "AlexZigma/msr-vtt"
REVISION = "07e51da7557bc01590bb841e6ea3fb5526efabdf"

VIDEO_ZIPS = {
    "trainval": "data/MSR-VTT.ZIP",  # 7010 clips + train/val captions, 4.6 GB
    "test": "data/test_videos.zip",  # 2990 clips, 2.0 GB
}
TRAINVAL_ANNOTATION = "MSR-VTT/train_val_annotation/train_val_videodatainfo.json"  # in MSR-VTT.ZIP
TEST_ANNOTATION_ZIP = "data/test_videodatainfo.json.zip"
TEST_ANNOTATION = "test_videodatainfo.json"


def open_remote_zip(path_in_repo: str) -> zipfile.ZipFile:
    """Random-access zip over HTTP: only the parts we read are downloaded."""
    from huggingface_hub import HfFileSystem

    f = HfFileSystem().open(f"datasets/{REPO}@{REVISION}/{path_in_repo}", "rb", block_size=8 << 20)
    return zipfile.ZipFile(f)


def extract_videos(
    zf: zipfile.ZipFile,
    dest: Path,
    limit: int | None = None,
    on_file: Callable[[str, bool], None] | None = None,
) -> tuple[int, int]:
    """Copy the .mp4 members of `zf` into `dest` (flat). Returns (written, skipped).

    - Only the base name is used, so a member path like "../x.mp4" can't escape `dest`.
    - A file that already exists with the right size is skipped (resume after interruption).
    - Each file is written to a temp name and renamed, so a half-written file never looks done.
    """
    dest.mkdir(parents=True, exist_ok=True)
    members = sorted(
        (m for m in zf.infolist() if m.filename.lower().endswith(".mp4") and not m.is_dir()),
        key=lambda m: m.filename,
    )
    if limit is not None:
        members = members[:limit]

    written = skipped = 0
    for m in members:
        target = dest / Path(m.filename).name
        if target.exists() and target.stat().st_size == m.file_size:
            skipped += 1
            if on_file:
                on_file(target.name, False)
            continue
        tmp = target.with_suffix(".part")
        with zf.open(m) as src, open(tmp, "wb") as out:
            shutil.copyfileobj(src, out, length=1 << 20)
        tmp.replace(target)
        written += 1
        if on_file:
            on_file(target.name, True)
    return written, skipped


def build_captions(*annotations: dict) -> dict[str, dict]:
    """MSR-VTT annotation JSONs -> {"video123": {"split", "category", "captions": [...]}}."""
    out: dict[str, dict] = {}
    for ann in annotations:
        for v in ann["videos"]:
            out[v["video_id"]] = {"split": v["split"], "category": v["category"], "captions": []}
        for s in ann["sentences"]:
            if s["video_id"] in out:
                out[s["video_id"]]["captions"].append(s["caption"])
    return dict(sorted(out.items(), key=lambda kv: int(kv[0].removeprefix("video"))))


def make_sample(
    videos_dir: Path, sample_dir: Path, names: list[str], n: int = 20, seed: int = 0
) -> list[str]:
    """Copy a fixed random subset of `names` (file stems) into `sample_dir` for fast dev runs."""
    available = sorted(n_ for n_ in names if (videos_dir / f"{n_}.mp4").exists())
    chosen = sorted(random.Random(seed).sample(available, min(n, len(available))))
    sample_dir.mkdir(parents=True, exist_ok=True)
    for name in chosen:
        target = sample_dir / f"{name}.mp4"
        if not target.exists():
            shutil.copy2(videos_dir / f"{name}.mp4", target)
    return chosen


def dataset_stats(videos_dir: Path, workers: int = 8) -> dict:
    """Count, total duration, resolutions and size on disk. Broken files are counted, not fatal."""
    from svs.ingest.probe import IngestError, probe_video

    paths = sorted(videos_dir.glob("*.mp4"))

    def probe(p: Path):
        try:
            return probe_video(p)
        except IngestError:
            return None

    with ThreadPoolExecutor(workers) as pool:
        videos = list(pool.map(probe, paths))
    ok = [v for v in videos if v is not None]
    durations = sorted(v.duration for v in ok)
    return {
        "videos": len(paths),
        "broken": len(paths) - len(ok),
        "total_seconds": round(sum(durations), 1),
        "total_hours": round(sum(durations) / 3600, 2),
        "duration_s": {
            "min": round(durations[0], 2) if ok else 0,
            "median": round(durations[len(durations) // 2], 2) if ok else 0,
            "max": round(durations[-1], 2) if ok else 0,
        },
        "resolutions": dict(Counter(f"{v.width}x{v.height}" for v in ok).most_common(5)),
        "size_gb": round(sum(p.stat().st_size for p in paths) / 1e9, 2),
    }


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)
