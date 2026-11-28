from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

av = pytest.importorskip("av")

from PIL import Image  # noqa: E402

from svs.ingest.frames import FrameRequest, extract_frames  # noqa: E402
from svs.ingest.probe import IngestError, probe_video  # noqa: E402
from svs.schemas import make_video_id  # noqa: E402

# One solid colour per second, so we can tell which second a saved frame came from.
COLORS = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]


def make_video(path: Path, seconds: int = 3, fps: int = 10, size=(320, 240)) -> Path:
    """Tiny synthetic mp4 without audio: second i is filled with COLORS[i]."""
    w, h = size
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=fps)
        stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
        for i in range(seconds * fps):
            img = np.full((h, w, 3), COLORS[(i // fps) % len(COLORS)], dtype=np.uint8)
            for packet in stream.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    return path


def dominant(path: Path) -> int:
    """Index of the strongest RGB channel (0=R, 1=G, 2=B)."""
    return int(np.asarray(Image.open(path)).reshape(-1, 3).mean(axis=0).argmax())


@pytest.fixture
def video(tmp_path) -> Path:
    return make_video(tmp_path / "clip.mp4")


# --- probe ---


def test_probe_reads_metadata(video, tmp_path):
    v = probe_video(video, data_dir=tmp_path)
    assert v.video_id == make_video_id(video)
    assert v.path == "clip.mp4"  # relative to data_dir
    assert v.title == "clip"
    assert v.fps == pytest.approx(10)
    assert (v.width, v.height) == (320, 240)
    assert v.duration == pytest.approx(3.0, abs=0.2)


def test_probe_outside_data_dir_keeps_path(video, tmp_path):
    other = tmp_path / "elsewhere"
    other.mkdir()
    assert probe_video(video, data_dir=other).path == video.as_posix()


def test_probe_missing_file(tmp_path):
    with pytest.raises(IngestError):
        probe_video(tmp_path / "nope.mp4")


def test_probe_not_a_video(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"definitely not a video" * 100)
    with pytest.raises(IngestError):
        probe_video(bad)


# --- frames ---


def test_extract_picks_the_right_moments(video, tmp_path):
    reqs = [FrameRequest(t, tmp_path / f"f{i}.jpg", 336) for i, t in enumerate([0.5, 1.5, 2.5])]
    extract_frames(video, reqs)
    assert [dominant(r.path) for r in reqs] == [0, 1, 2]  # red, green, blue


def test_extract_unsorted_requests(video, tmp_path):
    reqs = [FrameRequest(2.5, tmp_path / "b.jpg", 336), FrameRequest(0.5, tmp_path / "r.jpg", 336)]
    extract_frames(video, reqs)
    assert (dominant(tmp_path / "b.jpg"), dominant(tmp_path / "r.jpg")) == (2, 0)


def test_extract_resizes_short_side_and_never_upscales(video, tmp_path):
    small, big = tmp_path / "small.jpg", tmp_path / "big.jpg"
    extract_frames(video, [FrameRequest(1.0, small, 120), FrameRequest(1.0, big, 1000)])
    assert Image.open(small).size == (160, 120)
    assert Image.open(big).size == (320, 240)


def test_extract_past_the_end_uses_last_frame(video, tmp_path):
    out = tmp_path / "late.jpg"
    extract_frames(video, [FrameRequest(99.0, out, 336)])
    assert dominant(out) == 2  # last second is blue


def test_extract_creates_nested_dirs(video, tmp_path):
    out = tmp_path / "frames" / "abc" / "0" / "f0.jpg"
    extract_frames(video, [FrameRequest(0.0, out, 336)])
    assert out.exists()


def test_extract_broken_file(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"\x00" * 1000)
    with pytest.raises(IngestError):
        extract_frames(bad, [FrameRequest(0.0, tmp_path / "x.jpg", 336)])


def test_extract_nothing_requested_does_not_open_file(tmp_path):
    extract_frames(tmp_path / "missing.mp4", [])  # no error
