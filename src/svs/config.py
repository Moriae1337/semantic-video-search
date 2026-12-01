"""All tunable parameters in one place. Set any of them via env or `.env` as SVS_<NAME>."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from svs.schemas import VectorMode


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SVS_", env_file=".env", extra="ignore")

    # data
    data_dir: Path = Path("data")
    sample_dir: Path = Path("data/sample")

    # segmentation (zone A)
    segment_seconds: float = Field(default=5.0, gt=0)
    frames_per_segment: int = Field(default=4, ge=1)
    num_workers: int = Field(default=4, ge=1)
    decode_threads: int = Field(
        default=0, ge=0, description="FFmpeg threads per video, 0 = auto; 1 = scale by workers"
    )
    frame_size: int = Field(default=336, ge=32, description="Short side of saved frames, px")
    thumbnail_size: int = Field(default=180, ge=32, description="Short side of thumbnails, px")
    jpeg_quality: int = Field(default=90, ge=1, le=95)

    # embeddings (zone B)
    model_name: str = "ViT-B-32"
    model_pretrained: str = "laion2b_s34b_b79k"
    device: str = Field(default="auto", description="auto | cpu | cuda | cuda:0 ...")
    embed_batch_size: int = Field(default=64, ge=1)
    embed_loader_threads: int = Field(default=8, ge=1, description="Image decode threads")
    vector_mode: VectorMode = VectorMode.segment
    embed_backend: str = Field(
        default="torch", pattern="^(torch|onnx)$", description="onnx: text only, no torch (server)"
    )
    onnx_file: str = Field(default="text_fp16.onnx", description="In data/models/<model>/")
    onnx_threads: int = Field(default=0, ge=0, description="0 = onnxruntime default")

    # storage and API (zone C)
    qdrant_url: str | None = "http://localhost:6333"
    qdrant_api_key: SecretStr | None = Field(
        default=None, description="Qdrant Cloud API key; keep it in .env, never in git"
    )
    qdrant_path: Path | None = Field(
        default=None, description="If set, use embedded local Qdrant instead of qdrant_url"
    )
    api_base_url: str = "http://localhost:8000"
    max_upload_mb: float = Field(default=512, gt=0, description="Limit for POST /videos")
    ui_kind: str = Field(
        default="gradio", pattern="^(gradio|html)$", description="html: light page, no Gradio"
    )
    public_host: str | None = Field(
        default=None,
        description="Public host of the deployed app (Render sets RENDER_EXTERNAL_HOSTNAME)",
        validation_alias=AliasChoices("SVS_PUBLIC_HOST", "RENDER_EXTERNAL_HOSTNAME"),
    )
    assets_repo: str | None = Field(
        default=None, description="HF dataset repo with thumbnails + manifests (deployment)"
    )
    hf_read_token: SecretStr | None = Field(
        default=None, description="Read-only HF token given to the Space to fetch private assets"
    )
    search_rate_per_minute: int = Field(
        default=0, ge=0, description="Max searches per minute for the whole server, 0 = no limit"
    )
    cors_origins: str = Field(
        default="", description="Comma-separated origins allowed to call the API (the web UI's)"
    )

    # source videos in Cloudflare R2 (S3 API), played through short-lived signed links
    r2_endpoint: str | None = Field(
        default=None, description="https://<account_id>.r2.cloudflarestorage.com"
    )
    r2_bucket: str = "svs-videos"
    r2_access_key_id: str | None = None
    r2_secret_access_key: SecretStr | None = Field(
        default=None, description="R2 API token secret; keep it in .env, never in git"
    )
    clip_link_ttl: int = Field(default=3600, ge=60, description="Signed video link lifetime, s")

    # web UI (zone D3)
    web_dir: Path | None = Field(
        default=Path("web/dist"), description="Built TypeScript UI; served at / when it exists"
    )

    @field_validator("qdrant_path", "qdrant_url", "r2_endpoint", "r2_access_key_id", mode="before")
    @classmethod
    def _empty_is_unset(cls, v):
        """`SVS_QDRANT_PATH=` (empty) means "not set", e.g. to override .env and use the cloud."""
        return None if isinstance(v, str) and not v.strip() else v

    @field_validator("web_dir", mode="before")
    @classmethod
    def _empty_path_is_unset(cls, v):
        """`SVS_WEB_DIR=` (empty) disables the built UI and leaves / to Gradio."""
        return None if isinstance(v, str) and not v.strip() else v

    @property
    def frames_dir(self) -> Path:
        return self.data_dir / "frames"

    @property
    def uploads_dir(self) -> Path:
        """Uploaded videos. Under data/raw so they are playable through /media/raw/..."""
        return self.data_dir / "raw" / "uploads"

    @property
    def model_tag(self) -> str:
        """Model id stored in the Qdrant payload, e.g. 'ViT-B-32/laion2b_s34b_b79k'."""
        return f"{self.model_name}/{self.model_pretrained}"

    @property
    def r2_enabled(self) -> bool:
        return bool(self.r2_endpoint and self.r2_access_key_id and self.r2_secret_access_key)

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip().rstrip("/") for o in self.cors_origins.split(",") if o.strip()]

    @property
    def collection_name(self) -> str:
        """One collection per model and vector mode (different models have different dims)."""
        slug = re.sub(r"[^a-z0-9]+", "_", self.model_tag.lower()).strip("_")
        return f"svs__{slug}__{self.vector_mode.value}"


@lru_cache
def get_settings() -> Settings:
    return Settings()
