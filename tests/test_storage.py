import pytest

import storage


SQLITE_HEADER = b"SQLite format 3\x00"


@pytest.fixture(autouse=True)
def reset_database_path(monkeypatch):
    monkeypatch.setattr(storage, "_DATABASE_PATH", None)


def test_explicit_local_path_takes_precedence_over_bucket(tmp_path, monkeypatch):
    local_database = tmp_path / "local.db"
    monkeypatch.setenv("ACCIDENT_DB_PATH", str(local_database))
    monkeypatch.setenv("ACCIDENT_S3_BUCKET", "private-bucket")
    monkeypatch.setenv("ACCIDENT_S3_KEY", "data/accidents.db")

    resolved = storage.resolve_database_path(tmp_path, {})

    assert resolved == local_database.resolve()


def test_default_path_points_to_documents_database(tmp_path, monkeypatch):
    monkeypatch.delenv("ACCIDENT_DB_PATH", raising=False)
    monkeypatch.delenv("ACCIDENT_S3_BUCKET", raising=False)
    monkeypatch.delenv("ACCIDENT_S3_KEY", raising=False)

    documents_dir = tmp_path / "Documents"
    app_dir = documents_dir / "dev" / "road-risk-explorer"
    resolved = storage.resolve_database_path(app_dir, {})

    assert resolved == (documents_dir / "accident_data_v1.0.0_2023.db").resolve()


def test_s3_database_downloads_to_private_cache(tmp_path, monkeypatch):
    class FakeS3Client:
        def download_file(self, bucket, key, filename):
            assert bucket == "private-bucket"
            assert key == "data/accidents.db"
            with open(filename, "wb") as database_file:
                database_file.write(SQLITE_HEADER + b"test database")

    monkeypatch.setattr(storage, "_s3_client", lambda secrets: FakeS3Client())

    database_path = storage._download_database(tmp_path, "private-bucket", "data/accidents.db", {})

    assert database_path == tmp_path / ".cache" / "accident_data.db"
    assert database_path.read_bytes() == SQLITE_HEADER + b"test database"
    assert database_path.stat().st_mode & 0o777 == 0o600


def test_invalid_download_does_not_replace_existing_cache(tmp_path, monkeypatch):
    cache_dir = tmp_path / ".cache"
    cache_dir.mkdir()
    database_path = cache_dir / "accident_data.db"
    database_path.write_bytes(SQLITE_HEADER + b"known good database")

    class FakeS3Client:
        def download_file(self, bucket, key, filename):
            with open(filename, "wb") as downloaded_file:
                downloaded_file.write(b"not sqlite")

    monkeypatch.setattr(storage, "_s3_client", lambda secrets: FakeS3Client())

    with pytest.raises(ValueError, match="not a SQLite database"):
        storage._download_database(tmp_path, "private-bucket", "data/accidents.db", {})

    assert database_path.read_bytes() == SQLITE_HEADER + b"known good database"
    assert list(cache_dir.glob("*.part")) == []


def test_bucket_configuration_requires_bucket_and_key(tmp_path, monkeypatch):
    monkeypatch.delenv("ACCIDENT_DB_PATH", raising=False)
    monkeypatch.setenv("ACCIDENT_S3_BUCKET", "private-bucket")
    monkeypatch.delenv("ACCIDENT_S3_KEY", raising=False)

    with pytest.raises(ValueError, match="Both ACCIDENT_S3_BUCKET and ACCIDENT_S3_KEY"):
        storage.resolve_database_path(tmp_path, {})
