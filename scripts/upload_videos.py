"""Upload the indexed source videos to the private Cloudflare R2 bucket.

    python scripts/upload_videos.py              # every video with a manifest in SVS_DATA_DIR
    python scripts/upload_videos.py --limit 20   # a few, to try the setup first
    python scripts/upload_videos.py --dry-run    # what would be sent, and how much

Needs SVS_R2_ENDPOINT, SVS_R2_ACCESS_KEY_ID, SVS_R2_SECRET_ACCESS_KEY (and SVS_R2_BUCKET) in .env,
with a token that can write to the bucket. Files already there with the same size are skipped,
so the script can be re-run after an interruption. Keys: videos/<video_id><suffix> (svs.clips).
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from svs.clips import content_type, object_key, s3_client
from svs.config import get_settings
from svs.manifest import FRAMES_SUBDIR, load_processed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, default=0, help="upload at most N videos")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    s = get_settings()
    if not s.r2_enabled and not args.dry_run:
        sys.exit("R2 is not configured: set SVS_R2_ENDPOINT / _ACCESS_KEY_ID / _SECRET_ACCESS_KEY")

    todo = []  # (path on disk, key, size)
    for folder in sorted((s.data_dir / FRAMES_SUBDIR).iterdir()):
        processed = load_processed(folder.name, s) if folder.is_dir() else None
        if processed is None:
            continue
        path = s.data_dir / processed.video.path
        if not path.is_file():
            print(f"missing source file: {path}")
            continue
        todo.append((path, object_key(processed.video.video_id, processed.video.path),
                     path.stat().st_size))  # fmt: skip
        if args.limit and len(todo) >= args.limit:
            break
    total = sum(size for *_, size in todo)
    print(f"{len(todo)} videos, {total / 1e9:.2f} GB -> r2://{s.r2_bucket}/")
    if args.dry_run or not todo:
        return

    client = s3_client(s)
    present = {}  # key -> size, one listing instead of a HEAD per file
    for page in client.get_paginator("list_objects_v2").paginate(
        Bucket=s.r2_bucket, Prefix="videos/"
    ):
        present.update({o["Key"]: o["Size"] for o in page.get("Contents", [])})

    def upload(path, key, size) -> int:
        if present.get(key) == size:
            return 0
        client.upload_file(
            str(path), s.r2_bucket, key, ExtraArgs={"ContentType": content_type(str(path))}
        )
        return size

    t0, sent, done, new = time.perf_counter(), 0, 0, 0
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(upload, *item) for item in todo]
        for f in as_completed(futures):
            size = f.result()
            sent += size
            new += size > 0
            done += 1
            if done % 200 == 0 or done == len(todo):
                mb_s = sent / 1e6 / max(time.perf_counter() - t0, 1e-9)
                print(f"{done}/{len(todo)}  uploaded {sent / 1e9:.2f} GB  ({mb_s:.1f} MB/s)")
    print(f"done: {new} uploaded, {len(todo) - new} already there")


if __name__ == "__main__":
    main()
