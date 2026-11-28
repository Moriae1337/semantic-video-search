"""Dataset helpers on a local zip that looks like MSR-VTT. No network."""

from __future__ import annotations

import zipfile

import pytest

from svs.datasets import build_captions, dataset_stats, extract_videos, make_sample


@pytest.fixture
def fake_zip(tmp_path):
    path = tmp_path / "fake.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("TestVideo/", "")
        for i in range(5):
            z.writestr(f"TestVideo/video{i}.mp4", b"x" * (100 + i))
        z.writestr("TestVideo/readme.txt", "not a video")
        z.writestr("../../evil.mp4", b"escape attempt")
    return zipfile.ZipFile(path)


def test_extract_flat_and_safe(fake_zip, tmp_path):
    dest = tmp_path / "videos"
    written, skipped = extract_videos(fake_zip, dest)
    assert (written, skipped) == (6, 0)
    assert sorted(p.name for p in dest.iterdir()) == [
        "evil.mp4",  # base name only: stayed inside dest
        *[f"video{i}.mp4" for i in range(5)],
    ]
    assert not (tmp_path.parent / "evil.mp4").exists()
    assert (dest / "video3.mp4").read_bytes() == b"x" * 103


def test_extract_resumes(fake_zip, tmp_path):
    dest = tmp_path / "videos"
    extract_videos(fake_zip, dest, limit=3)  # sorted: ../../evil.mp4, video0, video1
    (dest / "video1.mp4").write_bytes(b"truncated")  # interrupted -> wrong size -> redone
    written, skipped = extract_videos(fake_zip, dest)
    assert (written, skipped) == (4, 2)  # video1..4 written, evil + video0 skipped
    assert (dest / "video1.mp4").read_bytes() == b"x" * 101
    assert not list(dest.glob("*.part"))


def test_build_captions():
    ann = {
        "videos": [
            {"video_id": "video10", "split": "test", "category": 3},
            {"video_id": "video2", "split": "train", "category": 1},
        ],
        "sentences": [
            {"video_id": "video10", "caption": "a dog runs"},
            {"video_id": "video2", "caption": "a man sings"},
            {"video_id": "video10", "caption": "a puppy on grass"},
            {"video_id": "video999", "caption": "orphan sentence is ignored"},
        ],
    }
    caps = build_captions(ann)
    assert list(caps) == ["video2", "video10"]  # numeric order, not string order
    assert caps["video10"] == {
        "split": "test",
        "category": 3,
        "captions": ["a dog runs", "a puppy on grass"],
    }


def test_make_sample_is_deterministic(tmp_path):
    videos = tmp_path / "videos"
    videos.mkdir()
    names = [f"video{i}" for i in range(30)]
    for n in names:
        (videos / f"{n}.mp4").write_bytes(b"x")
    a = make_sample(videos, tmp_path / "s1", names, n=5, seed=0)
    b = make_sample(videos, tmp_path / "s2", names, n=5, seed=0)
    assert a == b and len(a) == 5
    assert sorted(p.stem for p in (tmp_path / "s1").iterdir()) == a


def test_stats_counts_broken_files(tmp_path):
    pytest.importorskip("av")
    from video_utils import make_video

    videos = tmp_path / "videos"
    videos.mkdir()
    make_video(videos / "a.mp4", seconds=2)
    make_video(videos / "b.mp4", seconds=4, size=(160, 120))
    (videos / "bad.mp4").write_bytes(b"\x00" * 100)
    stats = dataset_stats(videos)
    assert (stats["videos"], stats["broken"]) == (3, 1)
    assert stats["total_seconds"] == pytest.approx(6.0, abs=0.3)
    assert set(stats["resolutions"]) == {"320x240", "160x120"}
