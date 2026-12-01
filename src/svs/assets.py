"""Demo assets for a deployment, kept in a private HF dataset repo (scripts/upload_assets.py).

The server needs, per segment, a thumbnail to show, per video, its manifest (title, path), and
the ONNX text encoder. Not the 2.7 GB of model frames, not the source videos:

  svs_assets.tar.gz             data/frames/*/manifest.json + */thumb.jpg   (343 MB)
  models/<model>/<onnx file>    CLIP text encoder (scripts/export_onnx.py)
  models/<model>/tokenizer.json

ensure_assets() runs on server start and downloads what is missing.
"""

from __future__ import annotations

import logging
import tarfile
import time
from pathlib import Path

from svs.config import Settings

log = logging.getLogger("svs.assets")

ARCHIVE = "svs_assets.tar.gz"
MARKER = ".assets_ok"


def asset_files(settings: Settings) -> list[Path]:
    frames = settings.frames_dir
    return sorted([*frames.glob("*/manifest.json"), *frames.glob("*/*/thumb.jpg")])


def pack_assets(settings: Settings, out: Path) -> tuple[int, int]:
    """Write the archive; paths inside are relative to the data dir (frames/<id>/...)."""
    files = asset_files(settings)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out, "w:gz", compresslevel=6) as tar:
        for f in files:
            tar.add(f, arcname=f.relative_to(settings.data_dir).as_posix())
    return len(files), out.stat().st_size


def model_files(settings: Settings) -> list[str]:
    """Repo paths of the ONNX model files (same layout as under SVS_DATA_DIR)."""
    from svs.onnx_text import model_dir

    rel = model_dir(settings).relative_to(settings.data_dir).as_posix()
    return [f"{rel}/{settings.onnx_file}", f"{rel}/tokenizer.json"]


class AssetsUnavailable(RuntimeError):
    """The server can't start without its assets; says what to check instead of a bare 404."""


def ensure_assets(settings: Settings) -> bool:
    """Download what's missing if `assets_repo` is set. Returns True if anything was fetched."""
    if not settings.assets_repo:
        return False
    from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError

    try:
        return _ensure_assets(settings)
    except RepositoryNotFoundError as e:
        # HF answers 404 both for a missing repo and for a private one the token can't read
        raise AssetsUnavailable(
            f"HF dataset {settings.assets_repo!r} not found or not readable: check that it "
            "exists (python scripts/upload_assets.py --repo ...) and that HF_TOKEN is a token "
            "with read access to it"
        ) from e
    except EntryNotFoundError as e:
        raise AssetsUnavailable(
            f"a file is missing in {settings.assets_repo!r}: re-run scripts/upload_assets.py"
        ) from e


def _ensure_assets(settings: Settings) -> bool:
    from huggingface_hub import hf_hub_download  # token: HF_TOKEN env var (a server secret)

    fetched = False
    if settings.embed_backend == "onnx":
        for rel in model_files(settings):
            if not (settings.data_dir / rel).exists():
                hf_hub_download(
                    settings.assets_repo, rel, repo_type="dataset", local_dir=settings.data_dir
                )
                fetched = True

    marker = settings.data_dir / MARKER
    if marker.exists():
        return fetched

    t0 = time.perf_counter()
    tmp = settings.data_dir / ".download"
    path = Path(hf_hub_download(settings.assets_repo, ARCHIVE, repo_type="dataset", local_dir=tmp))
    with tarfile.open(path) as tar:
        # "data" filter: refuses absolute paths, "..", links outside the target dir
        tar.extractall(settings.data_dir, filter="data")
    path.unlink()  # small disks: keep the unpacked files only
    marker.write_text(settings.assets_repo, encoding="utf-8")
    log.info("assets from %s ready in %.1f s", settings.assets_repo, time.perf_counter() - t0)
    return True
