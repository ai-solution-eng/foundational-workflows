"""Canonical content digest + manifest helpers for dataset backups.

Why a canonical content hash instead of the archive bytes
---------------------------------------------------------
``GET /api/datasets/{name}/export`` streams ``tarfile.open(mode="w|gz")``:
gzip stamps the wall-clock mtime into its header and ``tar.add()`` stamps each
file member with its on-disk mtime/uid/gid.  On top of that the exporter
serializes each Qdrant payload with plain ``json.dumps``, whose key order (and
``separators``/whitespace) is not stable between runs.  Two exports of
UNCHANGED data therefore differ byte-for-byte, and a raw archive hash would
treat every weekly copy as new.  This module hashes the LOGICAL content
instead: payload key order, JSON whitespace, document line order, gzip
headers and tar metadata do not matter; a real change to a document, the
dataset metadata, the document set/count or any other file does.

Spec: ``.scratch/shared-playbooks-20261217/BACKUP-HASH.md`` (canonical content
hash v1).  The digest is retroactive: it works on archives written before
this module existed (no per-archive sidecar is needed).

Canonical content hash v1 (``v1``)
-----------------------------------
Stream the tar.gz with ``tarfile.open(mode="r|gz")`` and collect:

1. ``meta.json``: parse JSON, then
   ``json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)``
   -> UTF-8 -> ``sha256`` hex (``meta:<hex>``).  Missing member -> ``-``.
   (Unparseable meta.json is an exporter bug; fall back to sha256 of the
   stripped raw member bytes, mirroring the non-JSON docs-line rule.)
2. ``documents.jsonl``: for every non-empty line (whitespace-stripped), parse
   JSON and canonicalize it the same way -> per-line sha256 hex.  A line that
   is not JSON hashes its stripped raw bytes.  Sort the list of per-line
   hashes (SET semantics: export order, payload key order and whitespace do
   not matter; duplicate identical lines are kept so the count still matters),
   record ``docs_n`` = number of non-empty lines, and
   ``docs_hash = sha256("".join(h + "\n" for h in sorted_hashes))``.
   Missing member -> ``docs_hash = "-"``, ``docs_n = 0``.  A present but empty
   member -> ``docs_n = 0``, ``docs_hash = sha256(b"")``.
3. Every OTHER regular member (files/* or any other name): stream its bytes
   -> sha256 hex and byte size.  Directories, symlinks and hardlink
   placeholders are not regular file content and are ignored.  Sort the
   records by name (Python str order; unique names in practice).
4. Build this UTF-8 text (every line, including the last, ends with `\n`)::

       v1
       meta:<meta_hex>
       docs:<docs_n>:<docs_hash>
       <name>\0<size>\0<hex>
       <name>\0<size>\0<hex>
       ...

   and ``content_sha256 = sha256(text)``.

If ``meta.json`` or ``documents.jsonl`` appears more than once, the last
``meta.json`` wins and ``documents.jsonl`` lines accumulate (the exporter
writes each exactly once).

Manifest
--------
One small object per dataset at ``<dataset>/.backup-manifest.json``::

    {"version": 1, "hash": "v1", "dataset": "<name>", "updated": "<iso>",
     "latest": {"key": "<dataset>/<stamp>.tar.gz",
                "content_sha256": "<hex>", "size": <compressed>,
                "last_modified": "<iso>"},
     "objects": {"<key>": {"content_sha256": "<hex>", "size": <compressed>}}}

``latest`` is the last unique stored backup (chronological key stamp);
``objects`` maps every kept backup object of the dataset to its digest.
Non-``.tar.gz`` objects are ignored by latest-selection and retention.

Keep-first rule
---------------
Consecutive objects with equal content hashes form a run: the FIRST is kept
and the LATER ones are duplicates to delete; a non-adjacent repeat (A, B, A)
is kept.  This is the forward-equivalent plan: a weekly cron that compares
each export with ``manifest.latest`` writes week 1 and skips weeks 2..N.

Retention
---------
``retention_plan(objects, cutoff)`` implements the prune rule shared by the
CronJob and ``scripts/dedupe_backups.py``: only ``*.tar.gz`` objects under a
dataset directory are candidates; the manifest and every non-``.tar.gz``
object are never pruned; per dataset directory the newest backup (by key
stamp AND by LastModified, union) is protected regardless of age.  Because
keep-first leaves the first object of an unchanged run as the only object,
that survivor is the newest present object and is therefore protected even
past retentionDays; when content changes, the new object becomes newest.

CLI
---
``PYTHONPATH=src python -m multimodal_rag.backup_manifest ARCHIVE.tar.gz [--members] [--canonical-text]``
prints the digest as JSON (``-`` reads gzip bytes from stdin).  ``--members``
adds the per-file records; ``--canonical-text`` prints the exact pre-hash
text (useful for cross-checking against an independent implementation).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tarfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

MANIFEST_FILENAME = ".backup-manifest.json"
MANIFEST_VERSION = 1
HASH_VERSION = "v1"
BACKUP_SUFFIX = ".tar.gz"
CONTENT_HASH_FORMAT = "rag-backup-content-v1"

META_MEMBER = "meta.json"
DOCS_MEMBER = "documents.jsonl"
MISSING_MARKER = "-"

DEFAULT_CHUNK_SIZE = 1 << 20  # 1 MiB

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


class BackupContentError(ValueError):
    """The archive could not be read as a tar.gz stream (truncated/corrupt)."""


@dataclass(frozen=True)
class MemberDigest:
    """Digest of one regular ``files/*`` (other) tar member."""

    name: str
    size: int
    sha256: str


@dataclass(frozen=True)
class ArchiveContentDigest:
    """Canonical content digest (v1) of a backup archive."""

    content_sha256: str
    meta_sha256: str
    docs_sha256: str
    docs_count: int
    files: tuple[MemberDigest, ...]

    def canonical_text(self) -> str:
        """The exact UTF-8 text whose sha256 is ``content_sha256``."""
        return format_content_hash_text(
            meta_sha256=self.meta_sha256,
            docs_count=self.docs_count,
            docs_sha256=self.docs_sha256,
            files=self.files,
        )

    def to_dict(self, *, include_members: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "format": CONTENT_HASH_FORMAT,
            "hash": HASH_VERSION,
            "content_sha256": self.content_sha256,
            "meta_sha256": self.meta_sha256,
            "docs_count": self.docs_count,
            "docs_sha256": self.docs_sha256,
            "file_count": len(self.files),
            "file_bytes": sum(m.size for m in self.files),
        }
        if include_members:
            out["members"] = [{"name": m.name, "size": m.size, "sha256": m.sha256} for m in self.files]
        return out


@dataclass(frozen=True)
class RetentionPlan:
    """What a retention sweep may prune, and which newest backups it protects."""

    prune_keys: tuple[str, ...]
    protected_keys: tuple[str, ...]


# ---------------------------------------------------------------------------
# Canonical JSON helpers
# ---------------------------------------------------------------------------


def canonical_json_bytes(obj: Any) -> bytes:
    """Canonical compact JSON: keys sorted, no whitespace, non-ASCII kept as UTF-8."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def canonical_json_sha256(obj: Any) -> str:
    """sha256 hex of :func:`canonical_json_bytes`."""
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def docs_digest_from_line_hashes(line_hashes: Iterable[str]) -> str:
    """``docs_hash``: sha256 of the sorted per-line hexes, each followed by `\n``."""
    ordered = sorted(line_hashes)
    return hashlib.sha256("".join(h + "\n" for h in ordered).encode("utf-8")).hexdigest()


def format_content_hash_text(
    *,
    meta_sha256: str,
    docs_count: int,
    docs_sha256: str,
    files: Iterable[MemberDigest],
) -> str:
    """Build the exact v1 pre-hash text (see module docstring)."""
    lines = [HASH_VERSION, f"meta:{meta_sha256}", f"docs:{docs_count}:{docs_sha256}"]
    # Sort key is the member NAME only (Python str order); unique names are the
    # norm, and a stable sort keeps archive order for a duplicate name.
    for member in sorted(files, key=lambda m: m.name):
        lines.append(f"{member.name}\x00{member.size}\x00{member.sha256}")
    return "\n".join(lines) + "\n"


def compute_content_hash(
    *,
    meta_sha256: str,
    docs_count: int,
    docs_sha256: str,
    files: Iterable[MemberDigest],
) -> str:
    """sha256 hex of :func:`format_content_hash_text` (the v1 ``content_sha256``)."""
    text = format_content_hash_text(
        meta_sha256=meta_sha256, docs_count=docs_count, docs_sha256=docs_sha256, files=files
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Content digest
# ---------------------------------------------------------------------------


def _meta_digest(raw: bytes) -> str:
    try:
        obj = json.loads(raw.strip().decode("utf-8"))
    except (ValueError, TypeError, UnicodeDecodeError):
        # Exporter bug / corrupt meta: same rule as a non-JSON docs line.
        return hashlib.sha256(raw.strip()).hexdigest()
    return canonical_json_sha256(obj)


def _line_digest(stripped_line: bytes) -> str:
    try:
        obj = json.loads(stripped_line.decode("utf-8"))
    except (ValueError, TypeError, UnicodeDecodeError):
        return hashlib.sha256(stripped_line).hexdigest()
    return canonical_json_sha256(obj)


def content_digest(
    source: str | os.PathLike[str] | Any,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> ArchiveContentDigest:
    """Compute the canonical content digest (v1) of a backup tar.gz.

    *source* is a path or a binary file object (e.g. an S3 ``StreamingBody``,
    ideally wrapped in ``io.BufferedReader``).  The archive is streamed
    sequentially (``r|gz``): nothing is extracted and the whole archive is
    never held in memory (only the per-line doc hashes + file records).
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    opened_here = False
    if isinstance(source, (str, os.PathLike)):
        fh: Any = open(source, "rb")
        opened_here = True
    else:
        fh = source
    meta_raw: bytes | None = None
    docs_present = False
    doc_hashes: list[str] = []
    files: list[MemberDigest] = []
    try:
        try:
            tar = tarfile.open(fileobj=fh, mode="r|gz")
        except tarfile.TarError as exc:  # e.g. empty/garbage file
            raise BackupContentError(f"cannot open tar.gz stream: {exc}") from exc
        with tar:
            for member in tar:
                if not member.isfile():
                    # Directories / links / devices carry no regular file content.
                    continue
                extracted = tar.extractfile(member)
                if extracted is None:  # pragma: no cover - tarfile guarantees a stream for regular members
                    raise BackupContentError(f"cannot read regular member {member.name!r}")
                try:
                    if member.name == META_MEMBER:
                        meta_raw = extracted.read()
                    elif member.name == DOCS_MEMBER:
                        docs_present = True
                        for raw_line in extracted:
                            stripped = raw_line.strip()
                            if not stripped:
                                continue
                            doc_hashes.append(_line_digest(stripped))
                    else:
                        digest = hashlib.sha256()
                        size = 0
                        while True:
                            chunk = extracted.read(chunk_size)
                            if not chunk:
                                break
                            digest.update(chunk)
                            size += len(chunk)
                        if size != member.size:
                            raise BackupContentError(
                                f"short read for member {member.name!r}: read {size} bytes, header says {member.size}"
                            )
                        files.append(MemberDigest(name=member.name, size=size, sha256=digest.hexdigest()))
                except BackupContentError:
                    raise
                except (OSError, EOFError, tarfile.TarError) as exc:
                    raise BackupContentError(f"truncated/corrupt member {member.name!r}: {exc}") from exc
                finally:
                    extracted.close()
    except BackupContentError:
        raise
    except (tarfile.TarError, EOFError) as exc:
        raise BackupContentError(f"corrupt tar.gz stream: {exc}") from exc
    finally:
        if opened_here:
            fh.close()

    meta_sha256 = MISSING_MARKER if meta_raw is None else _meta_digest(meta_raw)
    if docs_present:
        docs_count = len(doc_hashes)
        docs_sha256 = docs_digest_from_line_hashes(doc_hashes)
    else:
        docs_count = 0
        docs_sha256 = MISSING_MARKER
    ordered_files = tuple(sorted(files, key=lambda m: m.name))
    content_sha256 = compute_content_hash(
        meta_sha256=meta_sha256,
        docs_count=docs_count,
        docs_sha256=docs_sha256,
        files=ordered_files,
    )
    return ArchiveContentDigest(
        content_sha256=content_sha256,
        meta_sha256=meta_sha256,
        docs_sha256=docs_sha256,
        docs_count=docs_count,
        files=ordered_files,
    )


def content_sha256(
    source: str | os.PathLike[str] | Any,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> str:
    """Return the canonical content hash (v1) of a backup tar.gz (path or binary stream)."""
    return content_digest(source, chunk_size=chunk_size).content_sha256


# ---------------------------------------------------------------------------
# Manifest helpers
# ---------------------------------------------------------------------------


def normalize_content_sha256(value: Any) -> str | None:
    """Return a lowercase 64-hex sha256, or None when *value* is not one."""
    if not isinstance(value, str):
        return None
    candidate = value.strip().lower()
    return candidate if _SHA256_HEX_RE.match(candidate) else None


def utc_now_iso(now: datetime | None = None) -> str:
    """ISO-8601 UTC timestamp with a ``Z`` suffix (second precision)."""
    when = now or datetime.now(UTC)
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return when.astimezone(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def _iso_from_last_modified(value: Any) -> str:
    """Normalize a boto3 ``LastModified`` datetime (or ISO string) to the manifest form."""
    if isinstance(value, datetime):
        when = value if value.tzinfo is not None else value.replace(tzinfo=UTC)
        return when.astimezone(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
    if isinstance(value, str) and value:
        return value
    return utc_now_iso()


def dataset_dir_of_key(key: str) -> str:
    """Directory that owns *key* (``""`` when the key has no directory)."""
    return key.rsplit("/", 1)[0] if "/" in key else ""


def manifest_key(dataset: str) -> str:
    """Object key of the manifest for *dataset*: ``<dataset>/.backup-manifest.json``."""
    name = dataset.strip("/")
    if not name:
        raise ValueError("dataset must be non-empty")
    return f"{name}/{MANIFEST_FILENAME}"


def backup_keys_for_dataset(keys: Iterable[str], dataset: str) -> list[str]:
    """Sorted ``.tar.gz`` keys under ``<dataset>/`` (chronological by key stamp)."""
    prefix = dataset.strip("/") + "/"
    return sorted(
        key for key in keys if isinstance(key, str) and key.startswith(prefix) and key.endswith(BACKUP_SUFFIX)
    )


def _normalize_object_entry(key: Any, entry: Mapping[str, Any]) -> dict[str, Any] | None:
    digest = normalize_content_sha256(entry.get("content_sha256"))
    size = entry.get("size")
    if not isinstance(key, str) or not key or digest is None:
        return None
    if not isinstance(size, int) or isinstance(size, bool) or size < 0:
        return None
    return {"key": key, "content_sha256": digest, "size": size}


def _normalize_latest_entry(entry: Any, *, fallback_last_modified: str = "") -> dict[str, Any] | None:
    if not isinstance(entry, Mapping):
        return None
    normalized = _normalize_object_entry(entry.get("key"), entry)
    if normalized is None:
        return None
    last_modified = entry.get("last_modified")
    if not isinstance(last_modified, str) or not last_modified:
        last_modified = fallback_last_modified
    return {
        "key": normalized["key"],
        "content_sha256": normalized["content_sha256"],
        "size": normalized["size"],
        "last_modified": last_modified,
    }


def parse_manifest(raw: bytes | bytearray | str | None) -> dict[str, Any] | None:
    """Parse and validate a manifest document; return a normalized dict or None.

    Tolerant by design: a missing/corrupt/wrong-version/wrong-hash manifest is
    treated as "no manifest" (None) so callers fall back to object metadata /
    baseline instead of crashing a backup tick.  Entries with an invalid
    digest/size are dropped; ``latest`` is None unless it is fully valid.
    """
    if raw is None:
        return None
    if isinstance(raw, (bytes, bytearray)):
        try:
            raw = bytes(raw).decode("utf-8")
        except UnicodeDecodeError:
            return None
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        doc = json.loads(raw)
    except (ValueError, TypeError):
        return None
    if not isinstance(doc, dict):
        return None
    if doc.get("version") != MANIFEST_VERSION or doc.get("hash") != HASH_VERSION:
        return None
    raw_dataset = doc.get("dataset")
    dataset: str = raw_dataset if isinstance(raw_dataset, str) else ""
    raw_updated = doc.get("updated")
    updated: str = raw_updated if isinstance(raw_updated, str) else ""
    latest = _normalize_latest_entry(doc.get("latest"), fallback_last_modified=updated)
    objects: dict[str, dict[str, Any]] = {}
    raw_objects = doc.get("objects")
    if isinstance(raw_objects, dict):
        for key, entry in raw_objects.items():
            if not isinstance(key, str) or not isinstance(entry, dict):
                continue
            normalized = _normalize_object_entry(key, entry)
            if normalized is not None:
                objects[key] = {"content_sha256": normalized["content_sha256"], "size": normalized["size"]}
    return {
        "version": MANIFEST_VERSION,
        "hash": HASH_VERSION,
        "dataset": dataset,
        "updated": updated,
        "latest": latest,
        "objects": objects,
    }


def new_manifest(
    dataset: str,
    *,
    updated: str | None = None,
    objects: Mapping[str, Mapping[str, Any]] | None = None,
    latest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a fresh manifest dict (schema version 1, hash v1)."""
    stamp = updated or utc_now_iso()
    norm_objects: dict[str, dict[str, Any]] = {}
    for key, entry in (objects or {}).items():
        normalized = _normalize_object_entry(key, entry) if isinstance(entry, Mapping) else None
        if normalized is None:
            raise ValueError(f"invalid manifest object entry for {key!r}")
        norm_objects[key] = {"content_sha256": normalized["content_sha256"], "size": normalized["size"]}
    norm_latest: dict[str, Any] | None = None
    if latest is not None:
        norm_latest = _normalize_latest_entry(latest, fallback_last_modified=stamp)
        if norm_latest is None:
            raise ValueError("invalid manifest latest entry")
    return {
        "version": MANIFEST_VERSION,
        "hash": HASH_VERSION,
        "dataset": dataset,
        "updated": stamp,
        "latest": norm_latest,
        "objects": {k: norm_objects[k] for k in sorted(norm_objects)},
    }


def record_backup(
    manifest: Mapping[str, Any] | None,
    dataset: str,
    key: str,
    content_sha256_value: str,
    size: int,
    *,
    last_modified: Any = None,
    updated: str | None = None,
) -> dict[str, Any]:
    """Return a manifest with backup *key* recorded as the latest upload.

    *manifest* may be None (first backup / unreadable old manifest) — a fresh
    manifest is started.  Existing object entries are preserved; *key* is
    recorded and becomes ``latest`` (the caller just uploaded it).
    """
    digest = normalize_content_sha256(content_sha256_value)
    if digest is None:
        raise ValueError(f"invalid content sha256: {content_sha256_value!r}")
    if not isinstance(key, str) or not key:
        raise ValueError("key must be a non-empty string")
    if not isinstance(size, int) or isinstance(size, bool) or size < 0:
        raise ValueError(f"invalid size: {size!r}")
    stamp = updated or utc_now_iso()
    base_objects: dict[str, dict[str, Any]] = {}
    if isinstance(manifest, Mapping):
        raw_objects = manifest.get("objects")
        if isinstance(raw_objects, Mapping):
            for existing_key, entry in raw_objects.items():
                if isinstance(existing_key, str) and isinstance(entry, Mapping):
                    normalized = _normalize_object_entry(existing_key, entry)
                    if normalized is not None:
                        base_objects[existing_key] = {
                            "content_sha256": normalized["content_sha256"],
                            "size": normalized["size"],
                        }
    base_objects[key] = {"content_sha256": digest, "size": size}
    return {
        "version": MANIFEST_VERSION,
        "hash": HASH_VERSION,
        "dataset": dataset,
        "updated": stamp,
        "latest": {
            "key": key,
            "content_sha256": digest,
            "size": size,
            "last_modified": _iso_from_last_modified(last_modified) if last_modified is not None else stamp,
        },
        "objects": {k: base_objects[k] for k in sorted(base_objects)},
    }


def build_manifest(
    dataset: str,
    entries: Mapping[str, Mapping[str, Any]],
    *,
    updated: str | None = None,
    latest_key: str | None = None,
    last_modified: Any = None,
) -> dict[str, Any]:
    """Build a manifest from ``{key: {"content_sha256", "size"}}`` entries.

    Used by ``scripts/dedupe_backups.py`` to backfill manifests for the
    objects it keeps.  ``latest`` defaults to the newest key (key stamps are
    chronological: ``YYYYMMDD-HHMMSS``); *last_modified* stamps it.
    """
    stamp = updated or utc_now_iso()
    objects: dict[str, dict[str, Any]] = {}
    for key, entry in entries.items():
        if not isinstance(key, str) or not isinstance(entry, Mapping):
            raise TypeError(f"invalid manifest entry for {key!r}")
        normalized = _normalize_object_entry(key, entry)
        if normalized is None:
            raise ValueError(f"invalid manifest entry for {key!r}")
        objects[key] = {"content_sha256": normalized["content_sha256"], "size": normalized["size"]}
    ordered = {k: objects[k] for k in sorted(objects)}
    if latest_key is None:
        latest_key = max(objects) if objects else None
    latest: dict[str, Any] | None = None
    if latest_key is not None:
        if latest_key not in objects:
            raise ValueError(f"latest_key {latest_key!r} is not one of the manifest objects")
        latest = {
            "key": latest_key,
            "content_sha256": objects[latest_key]["content_sha256"],
            "size": objects[latest_key]["size"],
            "last_modified": _iso_from_last_modified(last_modified) if last_modified is not None else stamp,
        }
    return {
        "version": MANIFEST_VERSION,
        "hash": HASH_VERSION,
        "dataset": dataset,
        "updated": stamp,
        "latest": latest,
        "objects": ordered,
    }


def manifest_bytes(manifest: Mapping[str, Any]) -> bytes:
    """Serialize a manifest deterministically (stable key order, trailing newline)."""
    if not isinstance(manifest, Mapping):
        raise TypeError("manifest must be a mapping")
    stamp = manifest.get("updated") if isinstance(manifest.get("updated"), str) else ""
    stamp = stamp or utc_now_iso()
    raw_objects = manifest.get("objects") or {}
    ordered_objects: dict[str, dict[str, Any]] = {}
    if isinstance(raw_objects, Mapping):
        for key in sorted(k for k in raw_objects if isinstance(k, str)):
            entry = raw_objects[key]
            normalized = _normalize_object_entry(key, entry) if isinstance(entry, Mapping) else None
            if normalized is None:
                raise ValueError(f"invalid manifest object entry for {key!r}")
            ordered_objects[key] = {"content_sha256": normalized["content_sha256"], "size": normalized["size"]}
    latest = _normalize_latest_entry(manifest.get("latest"), fallback_last_modified=stamp)
    dataset = manifest.get("dataset") if isinstance(manifest.get("dataset"), str) else ""
    doc = {
        "version": MANIFEST_VERSION,
        "hash": HASH_VERSION,
        "dataset": dataset,
        "updated": stamp,
        "latest": latest,
        "objects": ordered_objects,
    }
    return (json.dumps(doc, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def latest_content_sha256(manifest: Mapping[str, Any] | None) -> str | None:
    """The latest backup's content hash recorded in *manifest*, or None."""
    if not isinstance(manifest, Mapping):
        return None
    latest = manifest.get("latest")
    if not isinstance(latest, Mapping):
        return None
    return normalize_content_sha256(latest.get("content_sha256"))


def latest_backup_key(manifest: Mapping[str, Any] | None) -> str | None:
    """The latest backup object key recorded in *manifest*, or None."""
    if not isinstance(manifest, Mapping):
        return None
    latest = manifest.get("latest")
    if not isinstance(latest, Mapping):
        return None
    key = latest.get("key")
    return key if isinstance(key, str) and key else None


# ---------------------------------------------------------------------------
# Retention
# ---------------------------------------------------------------------------


def _as_utc(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=UTC)
    if isinstance(value, str) and value:
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError:
            return None
        return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)
    return None


def retention_plan(
    objects: Iterable[Mapping[str, Any]],
    cutoff: datetime,
) -> RetentionPlan:
    """Decide which backup objects the retention sweep may prune.

    *objects* are boto3 ``list_objects_v2`` ``Contents`` entries (or any mapping
    with ``Key``/``key`` and ``LastModified``/``last_modified``).

    Rules:
      * only ``*.tar.gz`` keys that live under a directory are candidates —
        the manifest (``.backup-manifest.json``) and every other object are
        never pruned;
      * for each dataset directory the newest backup is protected regardless
        of age — by key stamp AND by ``LastModified`` (the union, so a clock
        skew or a backfilled key can never cost a dataset its only backup);
        after a keep-first cleanup the kept first object is the newest present
        object, so an unchanged dataset's single copy survives retention;
      * every other ``.tar.gz`` older than *cutoff* is pruned;
      * an object without a parseable ``LastModified`` is never pruned (its
        age cannot be proven).
    """
    if cutoff.tzinfo is None:
        cutoff = cutoff.replace(tzinfo=UTC)
    groups: dict[str, list[tuple[str, datetime | None]]] = {}
    for obj in objects:
        if not isinstance(obj, Mapping):
            continue
        key = obj.get("Key", obj.get("key"))
        if not isinstance(key, str) or not key.endswith(BACKUP_SUFFIX):
            continue
        dataset = dataset_dir_of_key(key)
        if not dataset:
            continue
        last_modified = _as_utc(obj.get("LastModified", obj.get("last_modified")))
        groups.setdefault(dataset, []).append((key, last_modified))

    protected: set[str] = set()
    prune: list[str] = []
    for entries in groups.values():
        protected.add(max(key for key, _ in entries))
        dated = [(key, lm) for key, lm in entries if lm is not None]
        if dated:
            protected.add(max(dated, key=lambda item: (item[1], item[0]))[0])
        for key, lm in entries:
            if key in protected:
                continue
            if lm is not None and lm < cutoff:
                prune.append(key)
    return RetentionPlan(prune_keys=tuple(sorted(prune)), protected_keys=tuple(sorted(protected)))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m multimodal_rag.backup_manifest",
        description="Compute the canonical content digest (v1) of a dataset backup .tar.gz.",
    )
    parser.add_argument("archive", help="path to a .tar.gz export, or '-' to read gzip bytes from stdin")
    parser.add_argument("--members", action="store_true", help="include the per-file digests in the JSON output")
    parser.add_argument(
        "--canonical-text",
        action="store_true",
        help="print the exact pre-hash text instead of the JSON summary",
    )
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE, help="streaming read size in bytes")
    args = parser.parse_args(argv)
    try:
        if args.archive == "-":
            digest = content_digest(sys.stdin.buffer, chunk_size=args.chunk_size)
        else:
            digest = content_digest(args.archive, chunk_size=args.chunk_size)
    except (BackupContentError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.canonical_text:
        sys.stdout.write(digest.canonical_text())
        return 0
    print(json.dumps(digest.to_dict(include_members=args.members), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())
