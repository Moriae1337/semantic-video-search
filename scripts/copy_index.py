"""Copy an index from the local Qdrant (SVS_QDRANT_PATH) to a Qdrant server (SVS_QDRANT_URL).

    python scripts/copy_index.py

Use it to move vectors computed on the GPU machine to Qdrant Cloud without re-embedding.
The API key comes from SVS_QDRANT_API_KEY in .env and is never printed.
Safe to re-run: same ids overwrite the same points.
"""

from __future__ import annotations

import argparse
import time

from qdrant_client import QdrantClient

from svs.config import get_settings
from svs.store import QdrantStore, copy_points


def main() -> None:
    s = get_settings()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--from-path", default=s.qdrant_path, help="Local Qdrant folder")
    parser.add_argument("--collection", default=s.collection_name)
    args = parser.parse_args()
    if not args.from_path:
        parser.error("set SVS_QDRANT_PATH or pass --from-path")
    if not s.qdrant_url or s.qdrant_url.startswith("http://localhost"):
        parser.error("set SVS_QDRANT_URL to the server (e.g. your Qdrant Cloud cluster URL)")

    source = QdrantStore(QdrantClient(path=str(args.from_path)), args.collection)
    key = s.qdrant_api_key.get_secret_value() if s.qdrant_api_key else None
    target = QdrantStore(QdrantClient(url=s.qdrant_url, api_key=key, timeout=60), args.collection)
    try:
        print(f"{args.collection}: {source.count()} points -> {s.qdrant_url}")
        t0 = time.perf_counter()
        n = copy_points(source, target)
        print(f"copied {n} points in {time.perf_counter() - t0:.1f} s; target has {target.count()}")
        info = target.client.get_collection(args.collection)
        print(f"status {info.status.value}, indexed vectors (HNSW): {info.indexed_vectors_count}")
    finally:
        source.close()
        target.close()


if __name__ == "__main__":
    main()
