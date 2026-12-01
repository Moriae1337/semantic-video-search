"""Source videos in Cloudflare R2: where each file lives and a signed link to play it.

The bucket is private. The API hands out a stable `/clip/<video_id>` link (safe to paste into a
chat or keep in an MCP answer), and each visit redirects to a fresh presigned URL that works for
`clip_link_ttl` seconds. The browser then streams from R2 directly (Range requests, no egress
fees), so the small API server never carries video bytes.

R2 speaks the S3 API. Signing a link is AWS Signature V4 "query auth": an HMAC chain over the
request, computed locally, no network call. It is done here by hand (stdlib only) because the
server has ~30 MB of headroom and importing boto3 alone costs more than that. Uploading
(scripts/upload_videos.py) runs on our machine and uses boto3.
"""

from __future__ import annotations

import hashlib
import hmac
import mimetypes
from datetime import datetime, timezone
from pathlib import PurePosixPath
from urllib.parse import quote, urlsplit

from svs.config import Settings

PREFIX = "videos"
ALGORITHM = "AWS4-HMAC-SHA256"


def object_key(video_id: str, path: str) -> str:
    """Key of a source video in the bucket: videos/<video_id><suffix>.
    By id, not by file name: names may repeat across datasets, ids are what the index knows."""
    suffix = PurePosixPath(path.replace("\\", "/")).suffix.lower() or ".mp4"
    return f"{PREFIX}/{video_id}{suffix}"


def content_type(path: str) -> str:
    return mimetypes.guess_type(path)[0] or "video/mp4"


def _hmac(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode(), hashlib.sha256).digest()


def presign_get(
    *,
    host: str,
    path: str,
    access_key: str,
    secret_key: str,
    expires: int,
    region: str = "auto",
    scheme: str = "https",
    now: datetime | None = None,
) -> str:
    """A GET link for `path` on `host`, valid for `expires` seconds (SigV4 query auth).

    1. canonical request: method, path, sorted query, signed headers (just `host`), and
       UNSIGNED-PAYLOAD (a GET has no body to hash);
    2. string to sign: algorithm, time, scope (date/region/service), sha256 of (1);
    3. signing key: HMAC chain secret -> date -> region -> "s3" -> "aws4_request";
    4. signature = HMAC(key, (2)). The server repeats the same steps and compares.
    Anyone who changes the path, the expiry or the time breaks the signature.
    """
    t = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    amz_date, day = t.strftime("%Y%m%dT%H%M%SZ"), t.strftime("%Y%m%d")
    scope = f"{day}/{region}/s3/aws4_request"
    canonical_uri = quote(path, safe="/-_.~")
    params = {
        "X-Amz-Algorithm": ALGORITHM,
        "X-Amz-Credential": f"{access_key}/{scope}",
        "X-Amz-Date": amz_date,
        "X-Amz-Expires": str(expires),
        "X-Amz-SignedHeaders": "host",
    }
    query = "&".join(
        f"{quote(k, safe='-_.~')}={quote(v, safe='-_.~')}" for k, v in sorted(params.items())
    )
    canonical = f"GET\n{canonical_uri}\n{query}\nhost:{host}\n\nhost\nUNSIGNED-PAYLOAD"
    to_sign = f"{ALGORITHM}\n{amz_date}\n{scope}\n{hashlib.sha256(canonical.encode()).hexdigest()}"
    key = _hmac(f"AWS4{secret_key}".encode(), day)
    for part in (region, "s3", "aws4_request"):
        key = _hmac(key, part)
    signature = hmac.new(key, to_sign.encode(), hashlib.sha256).hexdigest()
    return f"{scheme}://{host}{canonical_uri}?{query}&X-Amz-Signature={signature}"


class ClipStore:
    """Signs links to objects in the private bucket (path-style: endpoint/bucket/key)."""

    def __init__(self, settings: Settings):
        self.settings = settings
        endpoint = urlsplit(settings.r2_endpoint or "")
        self.scheme, self.host = endpoint.scheme or "https", endpoint.netloc

    def signed_url(self, key: str, now: datetime | None = None) -> str:
        s = self.settings
        return presign_get(
            host=self.host,
            path=f"/{s.r2_bucket}/{key}",
            access_key=s.r2_access_key_id or "",
            secret_key=s.r2_secret_access_key.get_secret_value() if s.r2_secret_access_key else "",
            expires=s.clip_link_ttl,
            scheme=self.scheme,
            now=now,
        )


def s3_client(settings: Settings):
    """boto3 client for R2, for uploading from our machine (not used by the server)."""
    import boto3
    from botocore.config import Config

    return boto3.client(
        "s3",
        endpoint_url=settings.r2_endpoint,
        aws_access_key_id=settings.r2_access_key_id,
        aws_secret_access_key=settings.r2_secret_access_key.get_secret_value(),  # type: ignore[union-attr]
        region_name="auto",  # R2 has no regions; the SDK still wants one
        config=Config(signature_version="s3v4", retries={"max_attempts": 3}),
    )


def clip_store(settings: Settings) -> ClipStore | None:
    """None when R2 is not configured: then only locally stored videos are playable."""
    return ClipStore(settings) if settings.r2_enabled else None
