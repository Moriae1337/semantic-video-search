from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("av")

from video_utils import make_video  # noqa: E402

from svs.config import Settings  # noqa: E402
from svs.ingest.__main__ import main  # noqa: E402
from svs.ingest.run import REPORT_FILE, find_videos, ingest_folder  # noqa: E402


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        data_dir=tmp_path / "data", segment_seconds=1.0, frames_per_segment=1, _env_file=None
    )


@pytest.fixture
def folder(tmp_path):
    """3 good videos (one in a subfolder), 1 broken file, 1 non-video file."""
    root = tmp_path / "videos"
    (root / "sub").mkdir(parents=True)
    for name in ["a.mp4", "b.mp4", "sub/c.mp4"]:
        make_video(root / name, seconds=2)
    (root / "broken.mp4").write_bytes(b"\x00" * 500)
    (root / "notes.txt").write_text("not a video")
    return root


def test_find_videos_is_recursive_and_sorted(folder):
    names = [p.name for p in find_videos(folder)]
    assert names == ["a.mp4", "b.mp4", "broken.mp4", "c.mp4"]


@pytest.mark.parametrize("workers", [1, 2])
def test_broken_file_does_not_stop_the_run(folder, settings, workers):
    report = ingest_folder(folder, settings, workers=workers)
    assert sorted(Path(r.path).name for r in report.done) == ["a.mp4", "b.mp4", "c.mp4"]
    assert [r.path.endswith("broken.mp4") for r in report.failed] == [True]
    assert "IngestError" in report.failed[0].error
    assert report.video_seconds == pytest.approx(6.0, abs=0.5)


def test_rerun_skips_finished_videos(folder, settings):
    ingest_folder(folder, settings, workers=2)
    again = ingest_folder(folder, settings, workers=2)
    assert (len(again.done), len(again.skipped), len(again.failed)) == (0, 3, 1)  # broken retried

    forced = ingest_folder(folder, settings, workers=2, force=True)
    assert len(forced.done) == 3


def test_duplicate_names_are_rejected(folder, settings):
    make_video(folder / "sub" / "a.mp4", seconds=1)  # same name as folder/a.mp4
    report = ingest_folder(folder, settings, workers=1)
    dups = [r for r in report.failed if r.error == "duplicate file name"]
    assert len(dups) == 2


def test_report_file(folder, settings):
    ingest_folder(folder, settings, workers=1)
    data = json.loads((settings.data_dir / REPORT_FILE).read_text(encoding="utf-8"))
    assert [f["path"].endswith("broken.mp4") for f in data["failed"]] == [True]
    assert "done 3" in data["summary"]


def test_cli_exit_code(folder, settings, monkeypatch):
    monkeypatch.setattr("svs.ingest.__main__.get_settings", lambda: settings)
    assert main([str(folder), "--workers", "1"]) == 1  # broken file -> non-zero exit
