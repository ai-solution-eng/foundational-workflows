#!/usr/bin/env python3
"""Retroactive backup de-duplication for the RAG dataset backup bucket.

Reads every .tar.gz under the configured bucket/prefix, computes the canonical
content hash (hash v1 -- the same function the backup CronJob uses, in
src/multimodal_rag/backup_manifest.py), and plans deletions for consecutive
duplicates.  The digest is logical, not raw bytes: payload JSON key order,
documents.jsonl line order, gzip headers and tar member metadata do not matter,
so weekly archives of an unchanged dataset hash identically even though the
files differ byte-for-byte.

Rules
-----
* KEEP-FIRST: within a chronological run of equal content hashes the FIRST
  (oldest) object is kept and every LATER object is marked for deletion
  ("matches the hash of its prior").  A non-adjacent repeat (A, B, A) keeps
  all three objects.
* This is the forward-equivalent of the CronJob's skip-identical logic: the
  cron compares each new export with manifest.latest (the last unique stored
  object), so week 1 is written and weeks 2..N are skipped -- exactly the
  keep-first plan produced here.  After cleanup, an unchanged dataset's kept
  FIRST object is the newest (and only) remaining object, so retention can
  never prune its sole copy.
* Never deletes the only object of a dataset.  Never deletes non-.tar.gz
  objects (manifests are never in the delete set).
* Manifests are ensured for ALL datasets: <dataset>/.backup-manifest.json
  with latest = newest KEPT object and objects = every KEPT object
  (hash v1 schema; see backup_manifest.py).  The CronJob reads the same file.
* DRY-RUN BY DEFAULT: computes hashes, prints a per-dataset table to stderr
  and the plan JSON to stdout (or --plan-out FILE); changes NOTHING.
  --apply deletes the marked objects (DeleteObjects) and writes the manifests.

Credentials
-----------
From the environment (S3_ACCESS_KEY_ID / S3_SECRET_ACCESS_KEY) or
--access-key / --secret-key.  They are never printed or included in the plan.
Endpoint: --endpoint-url, else S3_ENDPOINT_URL, else the AWS default chain.
--insecure-tls disables TLS verification (self-signed in-cluster endpoints).

Exit status
-----------
0 on a clean dry-run/apply; 1 when any object could not be listed or hashed
(that dataset is skipped for deletion + manifest write) or a delete / manifest
write failed during --apply.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Callable, Iterable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# Runnable directly from the repo root: make the shared hash/manifest module
# importable without an editable install (mirrors the other repo scripts).
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from multimodal_rag.backup_manifest import (  # noqa: E402
    BACKUP_SUFFIX,
    DEFAULT_CHUNK_SIZE,
    HASH_VERSION,
    ArchiveContentDigest,
    build_manifest,
    content_digest,
    dataset_dir_of_key,
    manifest_bytes,
    manifest_key,
    parse_manifest,
    utc_now_iso,
)

DEFAULT_BUCKET = "rag-mcp-backups"
DEFAULT_REGION = "us-east-1"
DELETE_BATCH_SIZE = 1000

Logger = Callable[[str], None]


def _noop_log(_message: str) -> None:
    """Default logger (callers pass one that writes to stderr)."""


def _iso_from_value(value: Any) -> str:
    """Normalize a boto3 LastModified (datetime) or ISO string to ISO-8601 UTC."""
    if isinstance(value, datetime):
        when = value if value.tzinfo is not None else value.replace(tzinfo=UTC)
        return when.astimezone(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
    if isinstance(value, str) and value:
        return value
    return ""


def _fmt_bytes(count: int) -> str:
    """Human-readable byte count (binary units, for the table only)."""
    value = float(count)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(value) < 1024.0 or unit == "TiB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024.0
    return f"{count} B"


# ---------------------------------------------------------------------------
# S3 helpers
# ---------------------------------------------------------------------------


def make_client(
    *,
    endpoint_url: str | None = None,
    access_key: str | None = None,
    secret_key: str | None = None,
    region: str | None = None,
    insecure_tls: bool = False,
) -> Any:
    """Build a boto3 S3 client.  Credentials are used, never logged."""
    import boto3  # local import: tests inject a stub client and need no boto3
    from botocore.config import Config

    if insecure_tls:
        import urllib3

        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    config = Config(
        connect_timeout=30,
        read_timeout=300,
        retries={"max_attempts": 3, "mode": "standard"},
        signature_version="s3v4",
        s3={"addressing_style": "path"},
    )
    kwargs: dict[str, Any] = {
        "region_name": region or DEFAULT_REGION,
        "config": config,
        "verify": not insecure_tls,
    }
    if endpoint_url:
        kwargs["endpoint_url"] = endpoint_url
    if access_key:
        kwargs["aws_access_key_id"] = access_key
    if secret_key:
        kwargs["aws_secret_access_key"] = secret_key
    return boto3.client("s3", **kwargs)


def list_objects(s3: Any, bucket: str, prefix: str = "") -> list[dict[str, Any]]:
    """List every object under *prefix* (paginated), in listing order."""
    objects: list[dict[str, Any]] = []
    token: str | None = None
    while True:
        kwargs: dict[str, Any] = {"Bucket": bucket}
        if prefix:
            kwargs["Prefix"] = prefix
        if token:
            kwargs["ContinuationToken"] = token
        response = s3.list_objects_v2(**kwargs)
        contents = response.get("Contents") or []
        objects.extend(item for item in contents if isinstance(item, dict))
        if not response.get("IsTruncated"):
            return objects
        token = response.get("NextContinuationToken")
        if not token:
            return objects


def group_backup_objects(objects: Iterable[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Group ``.tar.gz`` objects by dataset directory, chronologically by key.

    Returns ``{dataset_dir: [object, ...]}`` sorted by dataset; keys without a
    directory and non-``.tar.gz`` objects are ignored.  Chronological order is
    the key stamp order (``<dataset>/<YYYYMMDD-HHMMSS>.tar.gz``), with the key
    as tiebreaker.
    """
    grouped: dict[str, list[dict[str, Any]]] = {}
    for obj in objects:
        key = obj.get("Key", obj.get("key"))
        if not isinstance(key, str) or not key.endswith(BACKUP_SUFFIX):
            continue
        dataset = dataset_dir_of_key(key)
        if not dataset:
            continue
        grouped.setdefault(dataset, []).append(obj)
    return {
        dataset: sorted(grouped[dataset], key=lambda item: str(item.get("Key", item.get("key", ""))))
        for dataset in sorted(grouped)
    }


def hash_s3_object(
    s3: Any,
    bucket: str,
    key: str,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> ArchiveContentDigest:
    """Stream *key* from S3 and return its canonical content digest (hash v1)."""
    response = s3.get_object(Bucket=bucket, Key=key)
    body = response["Body"]
    try:
        return content_digest(body, chunk_size=chunk_size)
    finally:
        close = getattr(body, "close", None)
        if callable(close):
            close()


def _read_manifest_raw(s3: Any, bucket: str, key: str) -> bytes | None:
    """GET a manifest object; None when it does not exist (NoSuchKey/404)."""
    try:
        response = s3.get_object(Bucket=bucket, Key=key)
    except Exception as exc:
        code = str(getattr(exc, "response", {}).get("Error", {}).get("Code", ""))
        if code in ("NoSuchKey", "404", "NotFound"):
            return None
        raise
    body = response["Body"]
    try:
        raw = body.read()
    finally:
        close = getattr(body, "close", None)
        if callable(close):
            close()
    return raw if isinstance(raw, (bytes, bytearray)) else bytes(raw or b"")


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------


def _plan_dataset(
    s3: Any,
    bucket: str,
    dataset: str,
    objects: list[dict[str, Any]],
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    log: Logger = _noop_log,
) -> dict[str, Any]:
    """Hash + decide one dataset.  Pure read-only; returns its plan entry."""
    mkey = manifest_key(dataset)
    total_objects = len(objects)
    total_bytes = sum(int(o.get("Size", o.get("size")) or 0) for o in objects)
    rows: list[dict[str, Any]] = []
    hash_error: str | None = None
    for position, obj in enumerate(objects, start=1):
        key = str(obj.get("Key", obj.get("key", "")))
        size = obj.get("Size", obj.get("size"))
        size_int = int(size) if isinstance(size, int) and not isinstance(size, bool) else None
        last_modified = _iso_from_value(obj.get("LastModified", obj.get("last_modified")))
        started = time.monotonic()
        log(f"[dedupe]   hashing {position}/{total_objects} {key} ({_fmt_bytes(size_int or 0)}) ...")
        try:
            digest = hash_s3_object(s3, bucket, key, chunk_size=chunk_size)
        except Exception as exc:
            hash_error = f"{key}: {type(exc).__name__}: {exc}"
            log(f"[dedupe] ERROR hashing {key}: {exc}")
            break
        elapsed = time.monotonic() - started
        log(
            f"[dedupe]   hashed {key} in {elapsed:.1f}s: content_sha256={digest.content_sha256}"
            f" docs={digest.docs_count} files={len(digest.files)}"
        )
        rows.append(
            {
                "key": key,
                "size": size_int,
                "last_modified": last_modified,
                "content_sha256": digest.content_sha256,
                "meta_sha256": digest.meta_sha256,
                "docs_count": digest.docs_count,
                "docs_sha256": digest.docs_sha256,
                "file_count": len(digest.files),
                "file_bytes": sum(m.size for m in digest.files),
                "files": digest.files,
            }
        )

    if hash_error is not None:
        # We cannot prove adjacency/equality across an unreadable object, so
        # this dataset is left completely untouched (no deletes, no manifest).
        return {
            "dataset": dataset,
            "manifest_key": mkey,
            "objects": [],
            "kept": [],
            "deleted": [],
            "bytes_total": total_bytes,
            "bytes_kept": 0,
            "bytes_freed": 0,
            "manifest": {"key": mkey, "action": "skip", "reason": "hashing failed; dataset left untouched"},
            "error": hash_error,
        }

    # KEEP-FIRST: consecutive equal content hashes form a run; keep its first
    # object, mark every later object in the run for deletion.  A hash seen in
    # an earlier (non-adjacent) run is kept again -- only ADJACENT duplicates
    # are removed.
    kept: list[dict[str, Any]] = []
    deleted: list[dict[str, Any]] = []
    first_kept_by_hash: dict[str, str] = {}
    previous_hash: str | None = None
    previous_key: str | None = None
    for row in rows:
        digest_hex = row["content_sha256"]
        if previous_hash is not None and digest_hex == previous_hash:
            reason = f"matches the hash of its prior {previous_key} (kept)"
            row["action"] = "delete"
            row["reason"] = reason
            deleted.append(
                {
                    "key": row["key"],
                    "size": row["size"] or 0,
                    "content_sha256": digest_hex,
                    "reason": reason,
                    "matches": previous_key,
                }
            )
        else:
            if digest_hex in first_kept_by_hash:
                row["reason"] = (
                    f"non-adjacent repeat of {first_kept_by_hash[digest_hex]}; kept (only adjacent duplicates are deleted)"
                )
            else:
                first_kept_by_hash[digest_hex] = row["key"]
                row["reason"] = "first of its content run; kept"
            row["action"] = "keep"
            kept.append(row)
        previous_hash = digest_hex
        previous_key = row["key"]

    # Safety: a dataset's only/surviving backup must never be deleted.
    if not kept:
        raise RuntimeError(f"internal error: no kept object for dataset {dataset!r}")

    bytes_freed = sum(item["size"] for item in deleted)
    bytes_kept = sum(int(row["size"] or 0) for row in kept)

    # Planned manifest: latest = newest KEPT object (chronological key order;
    # kept preserves key order), objects = every kept object.
    latest_row = kept[-1]
    manifest_entries: dict[str, dict[str, Any]] = {
        row["key"]: {"content_sha256": row["content_sha256"], "size": int(row["size"] or 0)}
        for row in kept
    }
    planned_manifest = build_manifest(
        dataset,
        manifest_entries,
        latest_key=latest_row["key"],
        last_modified=latest_row["last_modified"] or None,
    )

    # Compare with the manifest currently in the bucket (ignoring the
    # volatile "updated" stamp) so a dry-run reports whether a write is needed
    # and an --apply rerun does not churn identical manifests.
    manifest_action = "write"
    manifest_reason = "no existing manifest"
    try:
        raw_existing = _read_manifest_raw(s3, bucket, mkey)
    except Exception as exc:  # reading the old manifest only informs the plan
        log(f"[dedupe] WARNING: could not read existing manifest {mkey}: {exc} (will be rewritten)")
        raw_existing = None
    existing = parse_manifest(raw_existing) if raw_existing is not None else None
    if existing is None:
        manifest_reason = "no existing manifest" if raw_existing is None else "existing manifest unreadable/invalid"
    elif _manifest_equivalent(existing, planned_manifest):
        manifest_action = "unchanged"
        manifest_reason = "existing manifest already matches the kept objects"
    else:
        manifest_reason = "existing manifest differs from the kept objects"

    public_rows = []
    for row in rows:
        public_rows.append(
            {
                "key": row["key"],
                "size": row["size"],
                "last_modified": row["last_modified"],
                "content_sha256": row["content_sha256"],
                "meta_sha256": row["meta_sha256"],
                "docs_count": row["docs_count"],
                "docs_sha256": row["docs_sha256"],
                "file_count": row["file_count"],
                "file_bytes": row["file_bytes"],
                "action": row["action"],
                "reason": row["reason"],
            }
        )

    return {
        "dataset": dataset,
        "manifest_key": mkey,
        "objects": public_rows,
        "kept": [row["key"] for row in kept],
        "deleted": deleted,
        "bytes_total": total_bytes,
        "bytes_kept": bytes_kept,
        "bytes_freed": bytes_freed,
        "manifest": {
            "key": mkey,
            "action": manifest_action,
            "reason": manifest_reason,
            "document": planned_manifest,
        },
        "error": None,
    }


def _manifest_equivalent(existing: dict[str, Any], planned: dict[str, Any]) -> bool:
    """True when an existing normalized manifest already encodes *planned*.

    ``updated`` is deliberately ignored (it changes on every write); latest
    (including last_modified) and the objects map must match.
    """
    for field in ("version", "hash", "dataset", "latest", "objects"):
        if existing.get(field) != planned.get(field):
            return False
    return True


def build_plan(
    s3: Any,
    bucket: str,
    *,
    prefix: str = "",
    limit: int | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    log: Logger = _noop_log,
) -> dict[str, Any]:
    """Compute the full dry-run plan without mutating the bucket.

    *limit* caps the number of datasets processed (sorted by dataset name);
    it exists for testing and staged runs.  Nothing is changed here: only
    ListObjectsV2, GetObject and HeadObject-equivalent reads happen.
    """
    if limit is not None and limit < 0:
        raise ValueError("--limit must be >= 0")
    all_objects = list_objects(s3, bucket, prefix)
    grouped = group_backup_objects(all_objects)
    dataset_names = list(grouped)
    if limit is not None:
        dataset_names = dataset_names[:limit]

    datasets_plan: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for dataset in dataset_names:
        try:
            entry = _plan_dataset(
                s3, bucket, dataset, grouped[dataset], chunk_size=chunk_size, log=log
            )
        except Exception as exc:
            # Defensive: a plan-time failure must not abort the whole run and
            # must not lead to any deletion for this dataset.
            log(f"[dedupe] ERROR planning {dataset}: {type(exc).__name__}: {exc}")
            entry = {
                "dataset": dataset,
                "manifest_key": manifest_key(dataset),
                "objects": [],
                "kept": [],
                "deleted": [],
                "bytes_total": sum(int(o.get("Size", o.get("size")) or 0) for o in grouped[dataset]),
                "bytes_kept": 0,
                "bytes_freed": 0,
                "manifest": {"key": manifest_key(dataset), "action": "skip", "reason": "planning failed"},
                "error": f"{type(exc).__name__}: {exc}",
            }
        datasets_plan.append(entry)
        if entry["error"] is not None:
            errors.append({"dataset": dataset, "error": entry["error"]})

    totals = {
        "datasets": len(datasets_plan),
        "datasets_with_errors": len(errors),
        "objects": sum(len(entry["objects"]) for entry in datasets_plan),
        "kept": sum(len(entry["kept"]) for entry in datasets_plan),
        "deleted": sum(len(entry["deleted"]) for entry in datasets_plan),
        "bytes_total": sum(entry["bytes_total"] for entry in datasets_plan),
        "bytes_kept": sum(entry["bytes_kept"] for entry in datasets_plan),
        "bytes_freed": sum(entry["bytes_freed"] for entry in datasets_plan),
    }
    delete_keys = [item["key"] for entry in datasets_plan for item in entry["deleted"]]
    return {
        "version": 1,
        "hash": HASH_VERSION,
        "mode": "dry-run",
        "bucket": bucket,
        "prefix": prefix,
        "generated": utc_now_iso(),
        "policy": (
            "keep-first: first of each consecutive identical-content run kept; later duplicates deleted; "
            "non-adjacent repeats kept; never delete the only object of a dataset"
        ),
        "datasets": datasets_plan,
        "totals": totals,
        "delete_keys": delete_keys,
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------


def _chunks(items: list[str], size: int) -> Iterator[list[str]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def apply_plan(s3: Any, bucket: str, plan: dict[str, Any], *, log: Logger = _noop_log) -> dict[str, Any]:
    """Delete the plan's marked duplicates, then write the planned manifests.

    Safety guards (raise before mutating anything if violated):
      * every delete key is a `.tar.gz`` under a dataset directory and was
        marked "delete" by the plan;
      * no dataset's delete set covers all of its objects (never delete the
        only object of a dataset);
      * a dataset whose delete had errors gets NO manifest write (its kept
        objects remain as before; a later run re-plans it).
    """
    datasets = plan.get("datasets") or []
    delete_keys: list[str] = []
    for entry in datasets:
        if entry.get("error"):
            continue
        objects = entry.get("objects") or []
        deleted = entry.get("deleted") or []
        kept = entry.get("kept") or []
        if not deleted:
            continue
        deleted_keys = [item["key"] for item in deleted]
        if not kept:
            raise RuntimeError(f"refusing to delete every object of dataset {entry.get('dataset')!r}")
        if len(deleted_keys) >= len(objects):
            raise RuntimeError(f"refusing to delete every object of dataset {entry.get('dataset')!r}")
        for key in deleted_keys:
            if not isinstance(key, str) or not key.endswith(BACKUP_SUFFIX) or not dataset_dir_of_key(key):
                raise RuntimeError(f"refusing to delete non-backup key {key!r}")
            if key in kept:
                raise RuntimeError(f"internal error: {key!r} is both kept and deleted")
        delete_keys.extend(deleted_keys)

    # 1) DeleteObjects first (as reviewed).
    deleted_ok: list[str] = []
    delete_errors: list[dict[str, str]] = []
    failed_datasets: set[str] = set()
    key_to_dataset = {
        item["key"]: entry["dataset"]
        for entry in datasets
        if not entry.get("error")
        for item in (entry.get("deleted") or [])
    }
    for batch in _chunks(delete_keys, DELETE_BATCH_SIZE):
        response = s3.delete_objects(
            Bucket=bucket,
            Delete={"Objects": [{"Key": key} for key in batch], "Quiet": False},
        )
        errors_here = (response.get("Errors") or []) if isinstance(response, dict) else []
        error_by_key = {
            str(item.get("Key")): item for item in errors_here if isinstance(item, dict) and item.get("Key")
        }
        for key in batch:
            if key in error_by_key:
                detail = error_by_key[key]
                delete_errors.append(
                    {"key": key, "error": f"{detail.get('Code', '')}: {detail.get('Message', '')}".strip(": ")}
                )
                failed_datasets.add(key_to_dataset.get(key, ""))
            else:
                deleted_ok.append(key)
    if deleted_ok:
        log(f"[dedupe] deleted {len(deleted_ok)} duplicate object(s)")
    for err in delete_errors:
        log(f"[dedupe] DELETE FAILED {err['key']}: {err['error']}")

    # 2) Manifests for ALL datasets (kept objects only).  Skip unchanged ones
    #    and datasets whose deletes failed / that errored during hashing.
    manifests_written: list[str] = []
    manifests_unchanged: list[str] = []
    manifests_skipped: list[dict[str, str]] = []
    manifest_errors: list[dict[str, str]] = []
    for entry in datasets:
        dataset = entry["dataset"]
        manifest_plan = entry.get("manifest") or {}
        mkey = manifest_plan.get("key") or manifest_key(dataset)
        if entry.get("error"):
            manifests_skipped.append({"dataset": dataset, "key": mkey, "reason": "dataset had a hashing error"})
            continue
        if dataset in failed_datasets:
            manifests_skipped.append(
                {"dataset": dataset, "key": mkey, "reason": "duplicate deletion failed; manifest left unchanged"}
            )
            continue
        if manifest_plan.get("action") == "unchanged":
            manifests_unchanged.append(mkey)
            log(f"[dedupe] manifest unchanged {mkey}")
            continue
        document = manifest_plan.get("document")
        if not isinstance(document, dict):
            manifest_errors.append({"dataset": dataset, "key": mkey, "error": "plan carries no manifest document"})
            continue
        try:
            s3.put_object(
                Bucket=bucket,
                Key=mkey,
                Body=manifest_bytes(document),
                ContentType="application/json",
            )
        except Exception as exc:
            manifest_errors.append({"dataset": dataset, "key": mkey, "error": f"{type(exc).__name__}: {exc}"})
            log(f"[dedupe] MANIFEST WRITE FAILED {mkey}: {exc}")
            continue
        manifests_written.append(mkey)
        log(f"[dedupe] manifest written {mkey} (latest={document.get('latest', {}).get('key')})")

    return {
        "deleted": deleted_ok,
        "delete_errors": delete_errors,
        "manifests_written": manifests_written,
        "manifests_unchanged": manifests_unchanged,
        "manifests_skipped": manifests_skipped,
        "manifest_errors": manifest_errors,
    }


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def _print_table(plan: dict[str, Any], out: Callable[[str], None] = print) -> None:
    """Print the per-dataset human table to *out* (stderr in the CLI)."""
    out(f"[dedupe] bucket={plan['bucket']} prefix={plan.get('prefix') or ''!r} mode={plan.get('mode')} hash={plan.get('hash')}")
    for entry in plan.get("datasets", []):
        dataset = entry["dataset"]
        if entry.get("error"):
            out(f"[dedupe] {dataset}: ERROR {entry['error']} (left untouched)")
            continue
        out(
            f"[dedupe] {dataset}: {len(entry['objects'])} object(s), kept {len(entry['kept'])}, "
            f"delete {len(entry['deleted'])}, reclaim {_fmt_bytes(entry['bytes_freed'])}; "
            f"manifest {entry['manifest']['action']}"
        )
        for obj in entry["objects"]:
            stamp = obj["last_modified"] or "?"
            action = "KEEP  " if obj["action"] == "keep" else "DELETE"
            out(
                f"[dedupe]   {action} {obj['key']}  size={obj['size']}  last_modified={stamp}"
                f"  content_sha256={obj['content_sha256']}"
            )
            out(f"[dedupe]          {obj['reason']}")
        out(f"[dedupe]   keep: {', '.join(entry['kept'])}")
        for item in entry["deleted"]:
            out(f"[dedupe]   delete: {item['key']} ({_fmt_bytes(item['size'])}): {item['reason']}")
    totals = plan.get("totals", {})
    out(
        f"[dedupe] totals: {totals.get('datasets', 0)} dataset(s), {totals.get('objects', 0)} backup object(s) "
        f"-> {totals.get('kept', 0)} kept, {totals.get('deleted', 0)} duplicate(s) to delete; "
        f"reclaimable {totals.get('bytes_freed', 0)} bytes ({_fmt_bytes(totals.get('bytes_freed', 0))}); "
        f"kept size {_fmt_bytes(totals.get('bytes_kept', 0))}; errors={totals.get('datasets_with_errors', 0)}"
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dedupe_backups.py",
        description=(
            "Retroactive content-hash de-duplication of RAG dataset backups in S3. "
            "DRY-RUN BY DEFAULT; --apply deletes the marked consecutive duplicates and writes manifests."
        ),
    )
    parser.add_argument(
        "--bucket",
        default=None,
        help=f"S3 bucket (default: $BACKUP_BUCKET or {DEFAULT_BUCKET!r})",
    )
    parser.add_argument("--prefix", default="", help="optional key prefix to limit the scan (e.g. 'team-memory/')")
    parser.add_argument(
        "--endpoint-url",
        default=None,
        help="S3 endpoint URL (default: $S3_ENDPOINT_URL or the AWS default chain)",
    )
    parser.add_argument(
        "--insecure-tls",
        action="store_true",
        help="skip TLS certificate verification (self-signed in-cluster endpoints)",
    )
    parser.add_argument("--region", default=None, help=f"AWS region (default: $AWS_DEFAULT_REGION or {DEFAULT_REGION!r})")
    parser.add_argument("--access-key", default=None, help="S3 access key (default: $S3_ACCESS_KEY_ID); never printed")
    parser.add_argument("--secret-key", default=None, help="S3 secret key (default: $S3_SECRET_ACCESS_KEY); never printed")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", dest="apply", action="store_false", help="plan only, change nothing (the default)")
    mode.add_argument(
        "--apply",
        dest="apply",
        action="store_true",
        help="delete the planned duplicate objects, then write the planned manifests",
    )
    parser.set_defaults(apply=False)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help="process at most N datasets (sorted by name); for testing/staged runs",
    )
    parser.add_argument(
        "--plan-out",
        default=None,
        metavar="PATH",
        help="write the plan JSON to PATH instead of stdout (stderr keeps the human table)",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=argparse.SUPPRESS,
    )
    return parser


def main(
    argv: list[str] | None = None,
    *,
    s3: Any | None = None,
    stdout: Any | None = None,
    stderr: Any | None = None,
) -> int:
    """CLI entry point.  *s3* lets tests inject a stub client (no boto3/creds)."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    out = stdout if stdout is not None else sys.stdout
    err = stderr if stderr is not None else sys.stderr

    def log(message: str) -> None:
        print(message, file=err, flush=True)

    bucket = args.bucket or os.environ.get("BACKUP_BUCKET") or DEFAULT_BUCKET
    prefix = args.prefix or ""
    mode = "apply" if args.apply else "dry-run"

    if s3 is None:
        try:
            s3 = make_client(
                endpoint_url=args.endpoint_url or os.environ.get("S3_ENDPOINT_URL") or None,
                access_key=args.access_key or os.environ.get("S3_ACCESS_KEY_ID") or None,
                secret_key=args.secret_key or os.environ.get("S3_SECRET_ACCESS_KEY") or None,
                region=args.region or os.environ.get("AWS_DEFAULT_REGION") or DEFAULT_REGION,
                insecure_tls=args.insecure_tls,
            )
        except Exception as exc:
            log(f"[dedupe] ERROR: cannot create S3 client: {type(exc).__name__}: {exc}")
            return 1

    log(f"[dedupe] starting {mode} on s3://{bucket}/{prefix} (hash {HASH_VERSION})")
    plan = build_plan(s3, bucket, prefix=prefix, limit=args.limit, chunk_size=args.chunk_size, log=log)
    plan["mode"] = mode
    _print_table(plan, out=log)

    if args.apply:
        try:
            plan["applied"] = apply_plan(s3, bucket, plan, log=log)
        except Exception as exc:
            log(f"[dedupe] ERROR during apply (aborted before/while mutating): {type(exc).__name__}: {exc}")
            plan["applied"] = {"error": f"{type(exc).__name__}: {exc}"}
    else:
        log("[dedupe] dry-run: nothing was changed (pass --apply to delete duplicates and write manifests)")

    payload = json.dumps(plan, indent=2, ensure_ascii=False) + "\n"
    if args.plan_out:
        try:
            plan_path = Path(args.plan_out)
            if plan_path.parent and str(plan_path.parent) not in ("", "."):
                plan_path.parent.mkdir(parents=True, exist_ok=True)
            plan_path.write_text(payload, encoding="utf-8")
            log(f"[dedupe] plan JSON written to {args.plan_out}")
        except OSError as exc:
            log(f"[dedupe] ERROR: could not write plan JSON to {args.plan_out}: {exc}")
            return 1
    else:
        out.write(payload)
        out.flush()

    applied = plan.get("applied") or {}
    if args.apply:
        if applied.get("error"):
            return 1
        if plan.get("errors") or applied.get("delete_errors") or applied.get("manifest_errors"):
            return 1
        return 0
    return 1 if plan.get("errors") else 0


if __name__ == "__main__":
    raise SystemExit(main())
