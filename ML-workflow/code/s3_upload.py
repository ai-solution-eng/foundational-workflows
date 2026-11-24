#!/usr/bin/env python3
"""Upload a local folder to an S3 bucket (recursively).

Point it at a directory and it mirrors the tree into the bucket.

Key layout
----------
    <s3-prefix>/<path relative to the source folder>

--s3-prefix defaults to the source folder's name, so
  --source-dir ./my_app --s3-bucket-name models
produces s3://models/my_app/... . Pass --s3-prefix "" to upload the
folder's *contents* at the bucket root.

Examples
--------
    python s3_upload.py -s ./my_app -b models \
        --endpoint-url http://s3.example.internal:8080 \
        --aws-access-key-id AKIA... --aws-secret-access-key ...

    python s3_upload.py -s ./my_app -b models \
        --endpoint-url https://minio-api.DOMAIN \
        --aws-access-key-id AKIA... --aws-secret-access-key ...
        --skip-auth-token

    python s3_upload.py -s ./my_app -b models --dry-run       # preview only
    python s3_upload.py -s ./my_app -b models --skip-existing --quiet
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import posixpath
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Sequence

os.environ.setdefault("AWS_REQUEST_CHECKSUM_CALCULATION", "WHEN_REQUIRED")
os.environ.setdefault("AWS_RESPONSE_CHECKSUM_VALIDATION", "WHEN_REQUIRED")

try:  # optional: only needed to silence the self-signed-cert warning
    import urllib3

    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
except ImportError:  # pragma: no cover - minimal environments
    pass

try:  # boto3 is only needed for real uploads; --dry-run works without it
    import boto3
    from boto3.s3.transfer import TransferConfig
    from botocore.config import Config
    from botocore.exceptions import BotoCoreError, ClientError
except ImportError:  # pragma: no cover - minimal environments
    boto3 = None
    TransferConfig = None
    Config = None

    class ClientError(Exception):
        """Placeholder so an 'except ClientError' still parses without botocore."""

    class BotoCoreError(Exception):
        """Placeholder so an 'except BotoCoreError' still parses without botocore."""


# Junk that is almost never worth uploading; disable with --no-default-excludes.
DEFAULT_EXCLUDES = (
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
    "*.pyc",
    "*.pyo",
    ".DS_Store",
    "Thumbs.db",
)


# --------------------------------------------------------------------------- #
# planning (no AWS calls -- also used by --dry-run)
# --------------------------------------------------------------------------- #
def _matches(name: str, rel_path: str, patterns: Sequence[str]) -> bool:
    """True if a file/dir name or its relative path matches any pattern.

    Patterns are matched against the basename (at any depth) *and* against the
    POSIX relative path, so both '*.log' and 'tests/*' do what you expect.
    """
    for pattern in patterns:
        if fnmatch.fnmatchcase(name, pattern):
            return True
        if rel_path and fnmatch.fnmatchcase(rel_path, pattern):
            return True
    return False


def iter_source_files(
    source: Path,
    excludes: Sequence[str] = (),
    includes: Sequence[str] = (),
) -> list[Path]:
    """Return every regular file to upload, sorted for deterministic output."""
    if source.is_file():
        return [source]

    files: list[Path] = []
    for root, dirnames, filenames in os.walk(source, followlinks=False):
        root_path = Path(root)
        rel_root = root_path.relative_to(source).as_posix()
        if rel_root == ".":
            rel_root = ""

        # prune excluded directories in place so os.walk never descends into them
        dirnames[:] = [
            d
            for d in sorted(dirnames)
            if not _matches(d, posixpath.join(rel_root, d), excludes)
        ]

        for name in sorted(filenames):
            path = root_path / name
            rel_path = posixpath.join(rel_root, name)
            if _matches(name, rel_path, excludes):
                continue
            if includes and not _matches(name, rel_path, includes):
                continue
            if not path.is_file():  # dangling symlink, fifo, socket, ...
                continue
            files.append(path)
    return files


def normalize_prefix(prefix: str | None) -> str:
    """Strip surrounding whitespace and slashes: '/model/' -> 'model'."""
    return (prefix or "").strip().strip("/")


def build_plan(
    source: Path,
    prefix: str,
    excludes: Sequence[str] = (),
    includes: Sequence[str] = (),
) -> list[tuple[Path, str, int]]:
    """Build the (local_path, s3_key, size_bytes) list for the upload."""
    plan: list[tuple[Path, str, int]] = []
    for path in iter_source_files(source, excludes, includes):
        rel = path.name if source.is_file() else path.relative_to(source).as_posix()
        key = posixpath.join(prefix, rel) if prefix else rel
        plan.append((path, key, path.stat().st_size))
    return plan


# --------------------------------------------------------------------------- #
# S3 helpers
# --------------------------------------------------------------------------- #
def human_bytes(num: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(num) < 1024.0 or unit == "TiB":
            return f"{num:.0f} {unit}" if unit == "B" else f"{num:.1f} {unit}"
        num /= 1024.0
    return f"{num:.1f} TiB"


def build_client(args: argparse.Namespace):
    """Create the boto3 S3 client (path-style + retries for S3-compatible APIs)."""
    config = Config(
        retries={"max_attempts": 5, "mode": "standard"},
        s3={"addressing_style": "path" if args.endpoint_url else "auto"},
        max_pool_connections=max(10, args.max_concurrency * 2),
    )
    return boto3.client(
        "s3",
        aws_access_key_id=args.aws_access_key_id,
        aws_secret_access_key=args.aws_secret_access_key,
        aws_session_token=args.aws_session_token,
        endpoint_url=args.endpoint_url,
        region_name=args.region,
        verify=args.verify_ssl,
        config=config,
    )


def create_bucket_if_needed(
    s3_client, bucket: str, region: str, quiet: bool = False
) -> None:
    """Create the bucket, or reuse it if we already own it."""
    kwargs = {"Bucket": bucket}
    if region and region != "us-east-1":
        kwargs["CreateBucketConfiguration"] = {"LocationConstraint": region}
    try:
        s3_client.create_bucket(**kwargs)
        if not quiet:
            print(f"Created bucket {bucket}")
    except ClientError as exc:
        error = exc.response.get("Error", {})
        code = str(error.get("Code", ""))
        status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        if code == "BucketAlreadyOwnedByYou" or status == 409:
            if not quiet:
                print(f"Bucket {bucket} already exists - reusing it")
            return
        if code == "BucketAlreadyExists":
            raise SystemExit(
                f"Bucket {bucket} exists but is owned by another account; "
                "pick a different --s3-bucket-name."
            ) from exc
        raise


def object_exists(s3_client, bucket: str, key: str) -> bool:
    """True if the key is already present in the bucket."""
    try:
        s3_client.head_object(Bucket=bucket, Key=key)
        return True
    except ClientError as exc:
        code = str(exc.response.get("Error", {}).get("Code", ""))
        if code in ("404", "NoSuchKey", "NotFound"):
            return False
        raise


def upload_one(s3_client, bucket: str, path: Path, key: str, transfer_config):
    """Upload a single file. Returns (status, size, error) with status ok|failed."""
    size = path.stat().st_size
    try:
        s3_client.upload_file(str(path), bucket, key, Config=transfer_config)
        return "ok", size, None
    except (ClientError, BotoCoreError, OSError) as exc:
        return "failed", 0, f"{type(exc).__name__}: {exc}"


def upload_plan(
    s3_client,
    bucket: str,
    plan: Sequence[tuple[Path, str, int]],
    *,
    concurrency: int = 4,
    skip_existing: bool = False,
    transfer_config=None,
    quiet: bool = False,
) -> dict[str, int]:
    """Upload every planned file, returning a small summary dict."""
    total = len(plan)
    uploaded = skipped = failed = 0
    uploaded_bytes = 0
    failures: list[tuple[str, str]] = []
    started = time.monotonic()

    def work(item: tuple[Path, str, int]):
        path, key, _size = item
        if skip_existing and object_exists(s3_client, bucket, key):
            return "skipped", 0, None, key
        status, size, error = upload_one(s3_client, bucket, path, key, transfer_config)
        return status, size, error, key

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futures = [pool.submit(work, item) for item in plan]
        for done, future in enumerate(as_completed(futures), start=1):
            status, size, error, key = future.result()
            if status == "ok":
                uploaded += 1
                uploaded_bytes += size
                if not quiet:
                    print(
                        f"[{done}/{total}] uploaded s3://{bucket}/{key} ({human_bytes(size)})"
                    )
            elif status == "skipped":
                skipped += 1
                if not quiet:
                    print(
                        f"[{done}/{total}] skipped  s3://{bucket}/{key} (already present)"
                    )
            else:
                failed += 1
                failures.append((key, error or "unknown error"))
                print(
                    f"[{done}/{total}] FAILED   s3://{bucket}/{key}: {error}",
                    file=sys.stderr,
                )

    elapsed = time.monotonic() - started
    print(
        f"Done in {elapsed:.1f}s: {uploaded} uploaded ({human_bytes(uploaded_bytes)}), "
        f"{skipped} skipped, {failed} failed, {total} total"
    )
    for key, error in failures:
        print(f"  failed: s3://{bucket}/{key} - {error}", file=sys.stderr)

    return {
        "total": total,
        "uploaded": uploaded,
        "skipped": skipped,
        "failed": failed,
        "bytes": uploaded_bytes,
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Recursively upload a local folder to an S3 bucket.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-s",
        "--source-dir",
        "--source",
        dest="source_dir",
        required=True,
        help="Local folder to upload (a single file also works)",
    )
    parser.add_argument(
        "-b",
        "--s3-bucket-name",
        dest="s3_bucket_name",
        required=True,
        help="Name of the S3 bucket to create or use",
    )
    parser.add_argument(
        "-p",
        "--s3-prefix",
        dest="s3_prefix",
        default=None,
        help="Key prefix for the upload; defaults to the source folder name. "
        'Pass "" to upload at the bucket root',
    )
    parser.add_argument("--aws-access-key-id", default=None, help="AWS Access Key ID")
    parser.add_argument(
        "--aws-secret-access-key", default=None, help="AWS Secret Access Key"
    )
    parser.add_argument(
        "--aws-session-token",
        default=None,
        help="AWS session token (STS / temporary credentials)",
    )
    parser.add_argument("--endpoint-url", default=None, help="Custom S3 endpoint URL")
    parser.add_argument(
        "--region", default="us-east-1", help="AWS region for the bucket"
    )
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        metavar="PATTERN",
        help="Glob to exclude; matches a file/dir name at any depth or a relative path "
        "(repeatable, e.g. --exclude '*.log' --exclude 'tests/*')",
    )
    parser.add_argument(
        "--include",
        action="append",
        default=[],
        metavar="PATTERN",
        help="If given, upload only files matching at least one pattern (repeatable)",
    )
    parser.add_argument(
        "--no-default-excludes",
        action="store_true",
        help=f"Do not skip {', '.join(DEFAULT_EXCLUDES)}",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Do not re-upload keys already in the bucket",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print what would be uploaded and exit"
    )
    parser.add_argument(
        "--no-create-bucket",
        action="store_true",
        help="Do not create the bucket if it is missing",
    )
    parser.add_argument(
        "--max-concurrency", type=int, default=4, help="Files uploaded in parallel"
    )
    parser.add_argument(
        "--multipart-threshold-mb",
        type=int,
        default=8,
        help="Files larger than this use multipart upload",
    )
    parser.add_argument(
        "--multipart-chunksize-mb", type=int, default=8, help="Multipart chunk size"
    )
    parser.add_argument(
        "--verify-ssl",
        action="store_true",
        help="Verify the endpoint's TLS certificate (off by default for self-signed endpoints)",
    )
    parser.add_argument(
        "-q", "--quiet", action="store_true", help="Only print the summary and errors"
    )
    parser.add_argument(
        "--skip-auth-token",
        action="store_true",
        help="Do not call utils.update_auth_token()",
    )
    return parser.parse_args(argv)


def refresh_auth_token(quiet: bool = False) -> None:
    """Best-effort refresh of the platform token file (utils.update_auth_token)."""
    try:
        from utils import update_auth_token  # local project helper, optional
    except ImportError:
        if not quiet:
            print(
                "note: utils.update_auth_token not importable - skipping token refresh"
            )
        return
    try:
        update_auth_token()
    except Exception as exc:  # noqa: BLE001 - token refresh must never block the upload
        print(f"warning: could not refresh auth token: {exc}", file=sys.stderr)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    source = Path(args.source_dir).expanduser()

    if not source.exists():
        print(f"error: source not found: {source}", file=sys.stderr)
        return 2
    if not (source.is_dir() or source.is_file()):
        print(
            f"error: source is not a regular file or directory: {source}",
            file=sys.stderr,
        )
        return 2

    if args.s3_prefix is not None:
        prefix = normalize_prefix(args.s3_prefix)
    else:
        # default prefix is the folder name; a single-file source goes to the root
        prefix = normalize_prefix(source.name) if source.is_dir() else ""

    excludes: list[str] = list(args.exclude)
    if not args.no_default_excludes:
        excludes = list(DEFAULT_EXCLUDES) + excludes

    plan = build_plan(source, prefix, excludes, args.include)
    total_bytes = sum(size for _path, _key, size in plan)
    destination = f"s3://{args.s3_bucket_name}/{prefix + '/' if prefix else ''}"

    if not args.quiet:
        print(f"Source : {source.resolve()}")
        print(f"Target : {destination}")
        print(f"Files  : {len(plan)} ({human_bytes(total_bytes)})")

    if not plan:
        print("Nothing to upload - no files matched the include/exclude rules.")
        return 0

    if args.dry_run:
        if not args.quiet:
            print("Dry run - no uploads performed:")
            for path, key, size in plan:
                print(
                    f"  {path} -> s3://{args.s3_bucket_name}/{key} ({human_bytes(size)})"
                )
        return 0

    if boto3 is None:
        print(
            "error: boto3 is required for uploads (pip install boto3); --dry-run works without it.",
            file=sys.stderr,
        )
        return 2

    if not args.skip_auth_token:
        refresh_auth_token(quiet=args.quiet)

    s3_client = build_client(args)

    if not args.quiet:
        try:
            print(
                "Buckets before:",
                [b["Name"] for b in s3_client.list_buckets().get("Buckets", [])],
            )
        except (ClientError, BotoCoreError) as exc:
            print(f"note: could not list buckets ({exc})", file=sys.stderr)

    if not args.no_create_bucket:
        create_bucket_if_needed(
            s3_client, args.s3_bucket_name, args.region, quiet=args.quiet
        )

    transfer_config = TransferConfig(
        multipart_threshold=args.multipart_threshold_mb * 1024 * 1024,
        multipart_chunksize=args.multipart_chunksize_mb * 1024 * 1024,
    )

    summary = upload_plan(
        s3_client,
        args.s3_bucket_name,
        plan,
        concurrency=args.max_concurrency,
        skip_existing=args.skip_existing,
        transfer_config=transfer_config,
        quiet=args.quiet,
    )
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        raise SystemExit(130)


# python s3_upload.py -s "/mnt/shared/califra-dsh/validated-solution-guides/docs/002-central" -b "validated-solution-guides" --endpoint-url "http://minio.minio.svc.cluster.local:9000" --aws-access-key-id "admin-io" --aws-secret-access-key "MinIO$2K"
