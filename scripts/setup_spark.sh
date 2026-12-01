#!/usr/bin/env bash
# Python environment for the Spark pipeline on Linux / macOS / WSL (no sudo needed).
#
#   bash scripts/setup_spark.sh            # -> ~/svs-venv with svs[ml,ingest,store,api,spark,dev]
#   SVS_VENV=/path/to/venv bash scripts/setup_spark.sh
#
# Java 17 must be installed separately (it needs root):
#   Ubuntu/WSL: sudo apt-get install -y openjdk-17-jdk-headless      macOS: brew install openjdk@17
#
# On WSL keep the venv in the Linux filesystem (~): /mnt/c is several times slower for many
# small files. The data can stay on /mnt/c (SVS_DATA_DIR).
set -euo pipefail

VENV="${SVS_VENV:-$HOME/svs-venv}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
uv --version

uv venv -q --allow-existing "$VENV" --python 3.12
uv pip install -q --python "$VENV/bin/python" -e "$REPO[ml,ingest,store,api,spark,dev]"

"$VENV/bin/python" - <<'EOF'
import pyspark, torch
print("pyspark", pyspark.__version__, "| torch", torch.__version__, "| cuda", torch.cuda.is_available())
EOF

if command -v java >/dev/null 2>&1; then
  java -version 2>&1 | head -1
else
  echo "Java not found: sudo apt-get install -y openjdk-17-jdk-headless" >&2
fi
echo "activate: source $VENV/bin/activate"
