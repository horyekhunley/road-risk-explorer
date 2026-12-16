"""Upload a local SQLite database to a private S3-compatible object bucket."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv

from storage import upload_database


def main() -> None:
    app_dir = Path(__file__).resolve().parent
    load_dotenv(app_dir / ".env", override=False)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path, help="Path to the local SQLite database file")
    args = parser.parse_args()

    bucket = os.environ.get("ACCIDENT_S3_BUCKET", "").strip()
    key = os.environ.get(
        "ACCIDENT_S3_KEY", "road-risk-explorer/accident_data_v1.0.0_2023.db"
    ).strip()
    if not bucket:
        parser.error("Set ACCIDENT_S3_BUCKET in the environment or project .env file")

    upload_database(args.database, bucket, key, {})
    print(f"Uploaded {args.database.name} to private object s3://{bucket}/{key}")


if __name__ == "__main__":
    main()
