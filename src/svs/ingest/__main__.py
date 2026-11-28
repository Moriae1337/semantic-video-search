"""CLI: python -m svs.ingest <folder> [--workers N] [--force]"""

from __future__ import annotations

import argparse
import logging
import sys

from svs.config import get_settings
from svs.ingest.run import ingest_folder


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Cut videos into segments with frames (zone A).")
    parser.add_argument("folder", nargs="?", help="Folder with videos (default: SVS_SAMPLE_DIR)")
    parser.add_argument("--workers", type=int, help="Processes (default: SVS_NUM_WORKERS)")
    parser.add_argument("--force", action="store_true", help="Re-process finished videos too")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    settings = get_settings()
    report = ingest_folder(args.folder or settings.sample_dir, settings, args.workers, args.force)
    return 1 if report.failed else 0


if __name__ == "__main__":
    sys.exit(main())
