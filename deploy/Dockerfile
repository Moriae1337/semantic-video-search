# Render free web service (512 MB RAM, 0.1 CPU): no torch, CLIP text encoder on ONNX Runtime.
FROM python:3.12-slim

RUN useradd -m -u 1000 app
USER app
ENV HOME=/home/app \
    PATH=/home/app/.local/bin:$PATH \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1
WORKDIR /home/app/srv

COPY --chown=app pyproject.toml README.md ./
COPY --chown=app src ./src
RUN pip install --user ".[store,api,mcp,onnx]"

# Model, thumbnails and manifests are downloaded on start from the private HF dataset
# (SVS_ASSETS_REPO, HF_TOKEN), so the image stays small and holds no data.
ENV SVS_DATA_DIR=/home/app/srv/data \
    SVS_EMBED_BACKEND=onnx \
    SVS_UI_KIND=html \
    SVS_QDRANT_PATH= \
    SVS_SEARCH_RATE_PER_MINUTE=60 \
    SVS_ONNX_THREADS=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    MALLOC_ARENA_MAX=2
# One thread everywhere: the container sees all host cores but gets 0.1 CPU and 512 MB. Thread
# pools sized to the host (ONNX Runtime, OpenBLAS) each keep their own buffers -> out of memory.
# MALLOC_ARENA_MAX: glibc keeps a memory arena per thread; two are enough and fragment less.
CMD ["sh", "-c", "uvicorn svs.api:app --host 0.0.0.0 --port ${PORT:-10000} --proxy-headers --forwarded-allow-ips '*'"]
