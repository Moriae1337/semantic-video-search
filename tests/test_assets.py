"""Deployment assets: pack thumbnails + manifests, unpack them on a 'server'."""

from __future__ import annotations

import tarfile

import pytest

pytest.importorskip("av")
pytest.importorskip("huggingface_hub")

from video_utils import make_video  # noqa: E402

from svs.assets import ARCHIVE, MARKER, ensure_assets, pack_assets  # noqa: E402
from svs.config import Settings  # noqa: E402
from svs.ingest.process import load_processed, process_video  # noqa: E402


def test_pack_then_unpack_on_a_server(tmp_path, monkeypatch):
    local = Settings(data_dir=tmp_path / "local", segment_seconds=1.0, _env_file=None)
    (local.data_dir / "raw").mkdir(parents=True)
    vid = process_video(make_video(local.data_dir / "raw" / "a.mp4", seconds=3), local).video

    n, size = pack_assets(local, tmp_path / ARCHIVE)
    assert n == 1 + 3  # one manifest, three thumbnails; no model frames
    with tarfile.open(tmp_path / ARCHIVE) as tar:
        names = tar.getnames()
    assert all(x.startswith("frames/") for x in names)
    assert not any(x.endswith(("f0.jpg", ".mp4")) for x in names)

    import shutil

    import huggingface_hub

    def copy_archive():  # the real download is deleted after unpacking
        return shutil.copy(tmp_path / ARCHIVE, tmp_path / "dl.tar.gz")

    downloads = []
    monkeypatch.setattr(
        huggingface_hub,
        "hf_hub_download",
        lambda repo, f, repo_type, local_dir: downloads.append(repo) or str(copy_archive()),
    )
    server = Settings(data_dir=tmp_path / "server", assets_repo="me/svs-assets", _env_file=None)
    assert ensure_assets(server) is True
    assert ensure_assets(server) is False  # marker: already there, no second download
    assert downloads == ["me/svs-assets"]
    assert (server.data_dir / MARKER).exists()
    assert load_processed(vid.video_id, server).video.title == "a"


def test_no_repo_no_download(tmp_path):
    assert ensure_assets(Settings(data_dir=tmp_path, _env_file=None)) is False


def test_missing_repo_gives_a_clear_error(tmp_path, monkeypatch):
    import huggingface_hub
    from huggingface_hub.errors import RepositoryNotFoundError

    from svs.assets import AssetsUnavailable

    def not_found(*a, **kw):
        err = RepositoryNotFoundError.__new__(RepositoryNotFoundError)  # skip its HTTP response
        Exception.__init__(err, "404")
        raise err

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", not_found)
    s = Settings(data_dir=tmp_path, assets_repo="me/gone", embed_backend="onnx", _env_file=None)
    with pytest.raises(AssetsUnavailable, match="HF_TOKEN"):
        ensure_assets(s)
