"""Upload deployment assets to a private HF dataset repo (see svs.assets).

    hf auth login                                   # once, write token stays local
    python scripts/upload_assets.py --repo <user>/svs-assets [--repack]

Uploads the thumbnails + manifests archive (skipped if already there, unless --repack) and the
ONNX text encoder + tokenizer from data/models/ (run scripts/export_onnx.py first).
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

from svs.assets import ARCHIVE, model_files, pack_assets
from svs.config import get_settings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", required=True, help="<user>/<dataset>, created private")
    parser.add_argument("--repack", action="store_true", help="rebuild and re-upload the archive")
    args = parser.parse_args()

    s = get_settings()
    api = HfApi()
    api.create_repo(args.repo, repo_type="dataset", private=True, exist_ok=True)

    if args.repack or not api.file_exists(args.repo, ARCHIVE, repo_type="dataset"):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / ARCHIVE
            n, size = pack_assets(s, archive)
            print(f"packed {n} files, {size / 1e6:.0f} MB; uploading ...")
            api.upload_file(
                path_or_fileobj=archive, path_in_repo=ARCHIVE, repo_id=args.repo,
                repo_type="dataset", commit_message="thumbnails + manifests",
            )  # fmt: skip
    else:
        print(f"{ARCHIVE} already uploaded (--repack to redo)")

    for rel in model_files(s):
        local = s.data_dir / rel
        if not local.exists():
            raise SystemExit(f"missing {local}: run scripts/export_onnx.py first")
        api.upload_file(
            path_or_fileobj=local, path_in_repo=rel, repo_id=args.repo, repo_type="dataset",
            commit_message=f"model: {rel}",
        )  # fmt: skip
        print(f"uploaded {rel} ({local.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
