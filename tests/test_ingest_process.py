from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("av")

from PIL import Image  # noqa: E402
from video_utils import dominant, make_video  # noqa: E402

from svs.config import Settings  # noqa: E402
from svs.embeddings import l2_normalize, segments_to_points  # noqa: E402
from svs.ingest.probe import IngestError  # noqa: E402
from svs.ingest.process import load_processed, manifest_path, process_video  # noqa: E402
from svs.schemas import VectorMode, make_segment_id  # noqa: E402


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        segment_seconds=2.0,
        frames_per_segment=2,
        frame_size=120,
        thumbnail_size=60,
        _env_file=None,
    )


@pytest.fixture
def video(settings):
    (settings.data_dir / "raw").mkdir(parents=True)
    return make_video(settings.data_dir / "raw" / "clip.mp4", seconds=4)  # 4 s, 4 colours


def test_segments_and_files(video, settings):
    res = process_video(video, settings)
    assert res.video.path == "raw/clip.mp4"
    assert [(s.start, s.end) for s in res.segments] == [(0.0, 2.0), (2.0, 4.0)]

    for seg in res.segments:
        assert seg.segment_id == make_segment_id(res.video.video_id, seg.index)
        # paths are relative to data_dir, per the contract
        assert seg.frame_paths[0].startswith(f"frames/{res.video.video_id}/")
        for p in [*seg.frame_paths, seg.thumbnail_path]:
            assert (settings.data_dir / p).exists()

    # frames at 0.5 / 1.5 s (red / green) and 2.5 / 3.5 s (blue / yellow -> R and G strong)
    first = res.segments[0]
    assert [dominant(settings.data_dir / p) for p in first.frame_paths] == [0, 1]
    assert dominant(settings.data_dir / res.segments[1].frame_paths[0]) == 2

    assert Image.open(settings.data_dir / first.frame_paths[0]).size == (160, 120)
    assert Image.open(settings.data_dir / first.thumbnail_path).size == (80, 60)


def test_manifest_round_trip(video, settings):
    res = process_video(video, settings)
    assert manifest_path(res.video.video_id, settings).exists()
    assert load_processed(res.video.video_id, settings) == res


def test_not_processed_yet(settings):
    assert load_processed("0" * 16, settings) is None


def test_rerun_gives_same_ids(video, settings):
    a, b = process_video(video, settings), process_video(video, settings)
    assert [s.segment_id for s in a.segments] == [s.segment_id for s in b.segments]


def test_broken_file_writes_no_manifest(settings):
    settings.data_dir.mkdir(parents=True)
    bad = settings.data_dir / "bad.mp4"
    bad.write_bytes(b"\x00" * 500)
    with pytest.raises(IngestError):
        process_video(bad, settings)
    assert not (settings.data_dir / "frames").exists()


class MeanColorEmbedder:
    """Stand-in for CLIP: really opens every frame, vector = normalized mean RGB."""

    dim, model_tag = 3, "fake/mean-color"

    def embed_images(self, images):
        means = [np.asarray(Image.open(p), dtype=np.float32).mean(axis=(0, 1)) for p in images]
        return l2_normalize(np.stack(means))

    def embed_text(self, texts):
        raise NotImplementedError


@pytest.mark.parametrize("mode", list(VectorMode))
def test_zone_a_output_feeds_zone_b(video, settings, mode):
    """A -> B handoff: segments from process_video go straight into segments_to_points."""
    res = process_video(video, settings)
    points = segments_to_points(MeanColorEmbedder(), res.segments, mode, root=settings.data_dir)
    per_segment = 1 if mode == VectorMode.segment else settings.frames_per_segment
    assert len(points) == len(res.segments) * per_segment
    assert points[0].payload["video_id"] == res.video.video_id
    assert all(np.isclose(np.linalg.norm(p.vector), 1.0) for p in points)
