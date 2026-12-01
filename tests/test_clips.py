"""Source videos in R2: object keys and signed links (signing is offline, no network)."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from pydantic import SecretStr

from svs.clips import ClipStore, clip_store, content_type, object_key, presign_get
from svs.config import Settings


def test_object_key_is_by_video_id():
    assert object_key("abc", "raw/msrvtt/video1.MP4") == "videos/abc.mp4"
    assert object_key("abc", "raw\\x\\clip.webm") == "videos/abc.webm"
    assert object_key("abc", "raw/noext") == "videos/abc.mp4"


def test_content_type():
    assert content_type("a.mp4") == "video/mp4"
    assert content_type("a.webm") == "video/webm"


def test_store_only_when_fully_configured(tmp_path):
    s = Settings(data_dir=tmp_path, _env_file=None)
    assert clip_store(s) is None
    s = Settings(
        data_dir=tmp_path,
        r2_endpoint="https://acc.r2.cloudflarestorage.com",
        r2_access_key_id="k",
        _env_file=None,
    )
    assert clip_store(s) is None  # no secret
    s.r2_secret_access_key = SecretStr("x")
    assert isinstance(clip_store(s), ClipStore)


def test_empty_env_values_mean_unset(tmp_path, monkeypatch):
    monkeypatch.setenv("SVS_R2_ENDPOINT", "")
    assert Settings(data_dir=tmp_path, _env_file=None).r2_endpoint is None


def test_presign_matches_the_aws_example():
    """The worked example from the AWS docs ("Authenticating Requests: Using Query Parameters")."""
    url = presign_get(
        host="examplebucket.s3.amazonaws.com",
        path="/test.txt",
        access_key="AKIAIOSFODNN7EXAMPLE",
        secret_key="wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
        expires=86400,
        region="us-east-1",
        now=datetime(2013, 5, 24, tzinfo=timezone.utc),
    )
    assert url == (
        "https://examplebucket.s3.amazonaws.com/test.txt?X-Amz-Algorithm=AWS4-HMAC-SHA256"
        "&X-Amz-Credential=AKIAIOSFODNN7EXAMPLE%2F20130524%2Fus-east-1%2Fs3%2Faws4_request"
        "&X-Amz-Date=20130524T000000Z&X-Amz-Expires=86400&X-Amz-SignedHeaders=host"
        "&X-Amz-Signature=aeeed9bbccd4d02ee5c0109b86d86835f995330da4c265957d157751f604d404"
    )


def _r2_settings(tmp_path, **kw):
    return Settings(
        data_dir=tmp_path,
        r2_endpoint="https://acc.r2.cloudflarestorage.com",
        r2_access_key_id="k",
        r2_secret_access_key="x",
        r2_bucket="b",
        _env_file=None,
        **kw,
    )


def test_signed_url_expires(tmp_path):
    url = clip_store(_r2_settings(tmp_path, clip_link_ttl=120)).signed_url("videos/v.mp4")  # type: ignore[union-attr]
    assert url.startswith("https://acc.r2.cloudflarestorage.com/b/videos/v.mp4?")
    assert "X-Amz-Expires=120" in url


def test_same_link_as_boto3(tmp_path):
    """What the upload side (boto3) would sign for the same object, byte for byte."""
    pytest.importorskip("boto3")
    from svs.clips import s3_client

    s = _r2_settings(tmp_path)
    ours, client = clip_store(s), s3_client(s)
    for _ in range(5):  # both read the clock; retry if a second ticked in between
        theirs = client.generate_presigned_url(
            "get_object", Params={"Bucket": "b", "Key": "videos/v.mp4"}, ExpiresIn=3600
        )
        mine = ours.signed_url("videos/v.mp4")  # type: ignore[union-attr]
        if mine == theirs:
            break
    assert mine == theirs


def test_cors_origins_are_parsed(tmp_path):
    s = Settings(data_dir=tmp_path, cors_origins=" https://a.dev/ ,, http://b:5173", _env_file=None)
    assert s.cors_origin_list == ["https://a.dev", "http://b:5173"]
