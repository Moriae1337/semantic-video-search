"""Download MSR-VTT into data/raw/msrvtt and build the dev sample (A1).

    python scripts/download_dataset.py                 # everything, ~6.5 GB
    python scripts/download_dataset.py --splits test   # test split only, ~2 GB
    python scripts/download_dataset.py --limit 5       # 5 clips per split, to try it out

Safe to re-run: finished files are skipped. Writes
    data/raw/msrvtt/videos/*.mp4     the clips (video0.mp4 ... video9999.mp4)
    data/raw/msrvtt/captions.json    20 captions per clip, split, category (ground truth for B4)
    data/raw/msrvtt/stats.json       count, hours, resolutions, size
    data/sample/*.mp4                20 test clips for fast development
"""

from __future__ import annotations

import argparse
import json
import time

from svs.config import get_settings
from svs.datasets import (
    TEST_ANNOTATION,
    TEST_ANNOTATION_ZIP,
    TRAINVAL_ANNOTATION,
    VIDEO_ZIPS,
    build_captions,
    dataset_stats,
    extract_videos,
    make_sample,
    open_remote_zip,
    write_json,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--splits", nargs="+", choices=list(VIDEO_ZIPS), default=list(VIDEO_ZIPS))
    parser.add_argument("--limit", type=int, help="Max clips per split (for a quick try)")
    parser.add_argument("--sample", type=int, default=20, help="Clips in data/sample (0 = none)")
    parser.add_argument("--no-stats", action="store_true")
    args = parser.parse_args()

    settings = get_settings()
    root = settings.data_dir / "raw" / "msrvtt"
    videos_dir = root / "videos"

    annotations = []
    for split in args.splits:
        print(f"== {split}: {VIDEO_ZIPS[split]}")
        zf = open_remote_zip(VIDEO_ZIPS[split])
        if split == "trainval":
            annotations.append(json.loads(zf.read(TRAINVAL_ANNOTATION)))

        t0, done = time.perf_counter(), [0]

        def progress(name: str, new: bool, t0=t0, done=done) -> None:
            done[0] += 1
            if done[0] % 50 == 0:
                rate = done[0] / (time.perf_counter() - t0)
                print(f"  {done[0]} files ({rate:.1f}/s), last: {name}", flush=True)

        written, skipped = extract_videos(zf, videos_dir, args.limit, progress)
        print(f"  {split}: {written} downloaded, {skipped} already there" + " " * 20)

    if "test" in args.splits:
        with open_remote_zip(TEST_ANNOTATION_ZIP) as zf:
            annotations.append(json.loads(zf.read(TEST_ANNOTATION)))
    captions = build_captions(*annotations)
    write_json(root / "captions.json", captions)
    print(f"captions: {len(captions)} clips")

    if args.sample:
        test_names = [k for k, v in captions.items() if v["split"] == "test"] or list(captions)
        chosen = make_sample(videos_dir, settings.sample_dir, test_names, n=args.sample)
        print(f"sample: {len(chosen)} clips in {settings.sample_dir}")

    if not args.no_stats:
        stats = dataset_stats(videos_dir)
        write_json(root / "stats.json", stats)
        print("stats:", json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
