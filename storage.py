"""Resolve the local database or fetch a private S3 object into the local cache."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

_DATABASE_PATH: Path | None = None


def _setting(name: str, secrets: Any) -> str:
    value = os.environ.get(name)
    if value:
        return value.strip()
    try:
        value = secrets.get(name, "")
    except (AttributeError, KeyError):
        value = ""
    return str(value).strip()


def _s3_client(secrets: Any):
    import boto3

    options: dict[str, str] = {}
    access_key = _setting("AWS_ACCESS_KEY_ID", secrets)
    secret_key = _setting("AWS_SECRET_ACCESS_KEY", secrets)
    session_token = _setting("AWS_SESSION_TOKEN", secrets)
    region = _setting("AWS_DEFAULT_REGION", secrets) or _setting("AWS_REGION", secrets)
    endpoint = _setting("ACCIDENT_S3_ENDPOINT_URL", secrets)

    if access_key and secret_key:
        options["aws_access_key_id"] = access_key
        options["aws_secret_access_key"] = secret_key
        if session_token:
            options["aws_session_token"] = session_token
    if region:
        options["region_name"] = region
    if endpoint:
        options["endpoint_url"] = endpoint
    return boto3.client("s3", **options)


def _download_database(app_dir: Path, bucket: str, key: str, secrets: Any) -> Path:
    cache_dir = app_dir / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    database_path = cache_dir / "accident_data.db"

    descriptor, temporary_name = tempfile.mkstemp(prefix="accident_data_", suffix=".part", dir=cache_dir)
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        _s3_client(secrets).download_file(bucket, key, str(temporary_path))
        with temporary_path.open("rb") as database_file:
            if database_file.read(16) != b"SQLite format 3\x00":
                raise ValueError("The configured object is not a SQLite database")
        temporary_path.chmod(0o600)
        temporary_path.replace(database_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return database_path


def resolve_database_path(app_dir: Path, secrets: Any) -> Path:
    """Use an explicit local path, otherwise a private S3 object, otherwise the default file."""
    global _DATABASE_PATH
    if _DATABASE_PATH is not None:
        return _DATABASE_PATH

    local_path = _setting("ACCIDENT_DB_PATH", secrets)
    if local_path:
        _DATABASE_PATH = Path(local_path).expanduser().resolve()
        return _DATABASE_PATH

    bucket = _setting("ACCIDENT_S3_BUCKET", secrets)
    key = _setting("ACCIDENT_S3_KEY", secrets)
    if bucket or key:
        if not bucket or not key:
            raise ValueError("Both ACCIDENT_S3_BUCKET and ACCIDENT_S3_KEY must be set")
        _DATABASE_PATH = _download_database(app_dir, bucket, key, secrets)
        return _DATABASE_PATH

    _DATABASE_PATH = (app_dir.parents[1] / "accident_data_v1.0.0_2023.db").resolve()
    return _DATABASE_PATH


def upload_database(database_path: Path, bucket: str, key: str, secrets: Any) -> None:
    """Upload a validated SQLite database to the configured private S3 bucket."""
    database_path = database_path.expanduser().resolve()
    if not database_path.is_file():
        raise FileNotFoundError(f"Database file not found: {database_path}")
    with database_path.open("rb") as database_file:
        if database_file.read(16) != b"SQLite format 3\x00":
            raise ValueError("The selected file is not a SQLite database")
    _s3_client(secrets).upload_file(str(database_path), bucket, key)
