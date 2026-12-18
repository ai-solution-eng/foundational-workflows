"""Tests for backup content-hash de-duplication (canonical hash v1, manifest,
CronJob skip-identical/retention logic, and scripts/dedupe_backups.py).

Layout of this module:

  * hash format: stability across gzip mtime / tar metadata / member order /
    JSON key order / JSON whitespace / documents.jsonl line order, and
    sensitivity to every real content change (docs set+count, payload, meta,
    file bytes/name/size);
  * manifest helpers: schema v1 round-trip, tolerant parsing, keep-first
    manifest backfill;
  * retention: newest-per-dataset protection (by key stamp AND LastModified),
    manifests and non-.tar.gz objects never pruned, only-object protection;
  * scripts/dedupe_backups.py against an in-memory stub S3: dry-run default,
    keep-first deletion plan (adjacent only), apply (DeleteObjects + manifest
    PUTs), idempotence, safety guards, error handling;
  * the rendered backup CronJob script itself (all three charts), executed
    with stub boto3/httpx modules: SKIP-IDENTICAL path, upload + Metadata
    content-sha256 + manifest update, metadata fallback, corrupt manifest,
    baseline, retention newest protection, failure exit code, protected skip.

Run::

    timeout 240 env PYTHONPATH=src python -m pytest tests/full_pipeline/test_backup_dedupe.py -q
"""

from __future__ import annotations

import contextlib
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import types
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Self
from unittest import mock

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))
if str(REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts"))

import dedupe_backups as dedupe  # noqa: E402

from multimodal_rag import backup_manifest as bm  # noqa: E402

CHARTS = ["helm", "helm-scale-medium", "helm-scale-large"]
HELM_AVAILABLE = shutil.which("helm") is not None
HELM_SKIP = pytest.mark.skipif(not HELM_AVAILABLE, reason="helm binary not available")


# ---------------------------------------------------------------------------
# Archive builders (the exporter writes meta.json, documents.jsonl, files/*)
# ---------------------------------------------------------------------------


def _reverse_keys(obj: Any) -> Any:
    """Recursively reverse dict insertion order (emulates unstable payload key order)."""
    if isinstance(obj, dict):
        return {key: _reverse_keys(value) for key, value in reversed(list(obj.items()))}
    if isinstance(obj, list):
        return [_reverse_keys(value) for value in obj]
    return obj


def build_tar_gz(
    members: list[tuple[str, bytes, str]],
    *,
    gzip_mtime: int = 100,
    tar_mtime: int = 111_111,
    uid: int = 1,
    gid: int = 2,
    uname: str = "root",
    gname: str = "root",
) -> bytes:
    """Build a tar.gz with explicit header noise; members are (name, payload, kind)."""
    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w") as tar:
        for name, payload, kind in members:
            info = tarfile.TarInfo(name)
            info.mtime = tar_mtime
            info.uid = uid
            info.gid = gid
            info.uname = uname
            info.gname = gname
            info.mode = 0o644
            if kind == "file":
                info.size = len(payload)
                tar.addfile(info, io.BytesIO(payload))
            elif kind == "dir":
                info.type = tarfile.DIRTYPE
                info.mode = 0o755
                info.size = 0
                tar.addfile(info)
            elif kind == "symlink":
                info.type = tarfile.SYMTYPE
                info.linkname = payload.decode("utf-8")
                info.size = 0
                tar.addfile(info)
            else:  # pragma: no cover - test helper misuse
                raise ValueError(f"unknown member kind {kind!r}")
    raw = tar_buf.getvalue()
    out = io.BytesIO()
    with gzip.GzipFile(filename="", fileobj=out, mode="wb", mtime=gzip_mtime) as gz:
        gz.write(raw)
    return out.getvalue()


def _content_spec(content: str, dataset: str) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, bytes]]:
    """Logical dataset content keyed by a content label ('A', 'B', ...)."""
    docs = [
        {
            "id": f"{content}-doc-1",
            "payload": {
                "page_content": f"text {content} 1",
                "metadata": {"source": "a.pdf", "page": 1, "tags": ["t1", "t2"]},
            },
            "extra": {"z": 1, "a": 2},
        },
        {
            "id": f"{content}-doc-2",
            "payload": {
                "page_content": f"text {content} 2",
                "metadata": {"source": "b.pdf", "page": 2, "tags": ["t3"]},
            },
            "extra": {"z": 2, "a": 3},
        },
        {
            "id": f"{content}-doc-3",
            "payload": {
                "page_content": f"text {content} 3",
                "metadata": {"source": "c.pdf", "page": 3, "tags": []},
            },
            "extra": {"z": 3, "a": 4},
        },
    ]
    meta = {
        "name": dataset,
        "description": f"backup test {dataset}",
        "document_count": len(docs),
        "schema_version": 2,
    }
    files = {
        "files/readme.md": f"# {dataset} {content}\n".encode(),
        "files/data/blob.bin": bytes([0, 1, 2, 255]) + content.encode("utf-8"),
    }
    return docs, meta, files


def _serialize_docs(docs: list[dict[str, Any]], *, variant: bool) -> bytes:
    if not docs:
        return b""
    if variant:
        objs = [_reverse_keys(doc) for doc in docs]
        lines = [json.dumps(obj, separators=(" , ", " : ")) for obj in objs]
        lines = list(reversed(lines))
        return ("\n\n".join(lines) + "\n").encode("utf-8")
    return ("\n".join(json.dumps(doc) for doc in docs) + "\n").encode("utf-8")


def make_export(
    *,
    dataset: str = "ds",
    content: str = "A",
    docs: list[dict[str, Any]] | None = None,
    meta: dict[str, Any] | None = None,
    files: dict[str, bytes] | None = None,
    raw_meta: bytes | None = None,
    raw_docs: bytes | None = None,
    omit_meta: bool = False,
    omit_docs: bool = False,
    variant: bool = False,
    gzip_mtime: int | None = None,
    tar_mtime: int | None = None,
    uid: int | None = None,
    gid: int | None = None,
    uname: str | None = None,
    gname: str | None = None,
    extra_members: list[tuple[str, bytes, str]] | None = None,
) -> bytes:
    """Build a backup archive.

    variant=False: canonical content serialization/order.
    variant=True: SAME logical content with different raw bytes -- reversed
    JSON key order, spaced JSON separators, reversed document lines with blank
    lines between them, reversed member/file order and different gzip/tar
    header metadata.  The canonical content hash MUST be identical.
    """
    base_docs, base_meta, base_files = _content_spec(content, dataset)
    docs = base_docs if docs is None else docs
    meta = base_meta if meta is None else meta
    files = base_files if files is None else files

    if raw_meta is not None:
        meta_bytes = raw_meta
    elif variant:
        meta_bytes = (json.dumps(_reverse_keys(meta), indent=2) + "\n").encode("utf-8")
    else:
        meta_bytes = json.dumps(meta).encode("utf-8")

    if raw_docs is not None:
        docs_bytes = raw_docs
    else:
        docs_bytes = _serialize_docs(docs, variant=variant)

    members: list[tuple[str, bytes, str]] = []
    if not omit_meta:
        members.append(("meta.json", meta_bytes, "file"))
    if not omit_docs:
        members.append(("documents.jsonl", docs_bytes, "file"))
    file_items = list(files.items())
    if variant:
        file_items.reverse()
    for name, data in file_items:
        members.append((name, data, "file"))
    members.extend(extra_members or [])
    if variant:
        members.reverse()

    return build_tar_gz(
        members,
        gzip_mtime=(999 if variant else 100) if gzip_mtime is None else gzip_mtime,
        tar_mtime=(777_777 if variant else 111_111) if tar_mtime is None else tar_mtime,
        uid=(1234 if variant else 1) if uid is None else uid,
        gid=(5678 if variant else 2) if gid is None else gid,
        uname=("someone" if variant else "root") if uname is None else uname,
        gname=("group" if variant else "root") if gname is None else gname,
    )


def _hash_of_bytes(blob: bytes) -> str:
    return bm.content_sha256(io.BytesIO(blob))


# ---------------------------------------------------------------------------
# In-memory S3 stub (boto3-shaped calls used by the cron script + dedupe script)
# ---------------------------------------------------------------------------


class FakeS3:
    """Minimal boto3 S3 client stub backed by an in-memory object store."""

    def __init__(self, *, page_size: int = 1000) -> None:
        self.objects: dict[str, dict[str, Any]] = {}
        self.page_size = page_size
        self.uploads: list[dict[str, Any]] = []
        self.puts: list[dict[str, Any]] = []
        self.deletes: list[dict[str, Any]] = []
        self.get_failures: set[str] = set()
        self.put_failures: set[str] = set()
        self.head_failures: set[str] = set()
        self.delete_errors: dict[str, dict[str, str]] = {}

    # -- test helpers ------------------------------------------------------
    def add(
        self,
        key: str,
        body: bytes,
        *,
        metadata: dict[str, str] | None = None,
        last_modified: datetime | None = None,
        content_type: str | None = None,
    ) -> None:
        self.objects[key] = {
            "body": bytes(body),
            "metadata": dict(metadata or {}),
            "last_modified": last_modified or datetime(2026, 12, 13, tzinfo=UTC),
            "content_type": content_type,
        }

    def snapshot(self) -> dict[str, tuple[bytes, dict[str, str], datetime, str | None]]:
        return {
            key: (value["body"], dict(value["metadata"]), value["last_modified"], value["content_type"])
            for key, value in self.objects.items()
        }

    @staticmethod
    def _error(code: str, message: str = "") -> RuntimeError:
        exc = RuntimeError(f"{code}: {message}")
        exc.response = {  # type: ignore[attr-defined]
            "Error": {"Code": code, "Message": message},
            "ResponseMetadata": {"HTTPStatusCode": 404 if code in ("NoSuchKey", "404", "NotFound") else 500},
        }
        return exc

    # -- boto3 surface -----------------------------------------------------
    def list_objects_v2(
        self,
        Bucket: str,
        Prefix: str | None = None,
        ContinuationToken: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if kwargs.get("Delimiter"):
            raise AssertionError("FakeS3.list_objects_v2 does not implement Delimiter")
        keys = sorted(key for key in self.objects if not Prefix or key.startswith(Prefix))
        start = int(ContinuationToken or 0)
        page = keys[start : start + self.page_size]
        truncated = start + self.page_size < len(keys)
        contents = [
            {
                "Key": key,
                "Size": len(self.objects[key]["body"]),
                "LastModified": self.objects[key]["last_modified"],
                "ETag": '"stub"',
            }
            for key in page
        ]
        response: dict[str, Any] = {"Contents": contents, "IsTruncated": truncated, "KeyCount": len(contents)}
        if truncated:
            response["NextContinuationToken"] = str(start + self.page_size)
        return response

    def get_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        if Key in self.get_failures:
            raise self._error("InternalError", "injected get failure")
        if Key not in self.objects:
            raise self._error("NoSuchKey", "no such key")
        entry = self.objects[Key]
        return {
            "Body": io.BytesIO(entry["body"]),
            "Metadata": dict(entry["metadata"]),
            "ContentLength": len(entry["body"]),
        }

    def head_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        if Key in self.head_failures:
            raise self._error("InternalError", "injected head failure")
        if Key not in self.objects:
            raise self._error("NoSuchKey", "no such key")
        entry = self.objects[Key]
        return {"Metadata": dict(entry["metadata"]), "ContentLength": len(entry["body"])}

    def upload_file(self, Filename: str, Bucket: str, Key: str, ExtraArgs: dict[str, Any] | None = None) -> None:
        data = Path(Filename).read_bytes()
        metadata = dict((ExtraArgs or {}).get("Metadata") or {})
        self.uploads.append({"key": Key, "size": len(data), "metadata": metadata})
        self.add(Key, data, metadata=metadata, last_modified=datetime.now(UTC))

    def put_object(
        self,
        Bucket: str,
        Key: str,
        Body: bytes,
        ContentType: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if Key in self.put_failures:
            raise self._error("AccessDenied", "injected put failure")
        data = bytes(Body)
        self.puts.append({"key": Key, "body": data, "content_type": ContentType})
        self.add(Key, data, content_type=ContentType, last_modified=datetime.now(UTC))
        return {"ETag": '"stub"'}

    def delete_objects(self, Bucket: str, Delete: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        keys = [item["Key"] for item in Delete.get("Objects", [])]
        self.deletes.append({"keys": keys, "quiet": Delete.get("Quiet")})
        deleted: list[dict[str, str]] = []
        errors: list[dict[str, str]] = []
        for key in keys:
            if key in self.delete_errors:
                errors.append({"Key": key, **self.delete_errors[key]})
                continue
            if key in self.objects:
                del self.objects[key]
                deleted.append({"Key": key})
        return {"Deleted": deleted, "Errors": errors}


# ===========================================================================
# 1. Canonical content hash v1
# ===========================================================================


def test_hash_stable_across_gzip_mtime_and_tar_headers():
    canonical = make_export(dataset="ds", content="A")
    noisy = make_export(
        dataset="ds",
        content="A",
        gzip_mtime=987654321,
        tar_mtime=1234567890,
        uid=4321,
        gid=8765,
        uname="builder",
        gname="staff",
    )
    assert canonical != noisy, "fixture must actually differ in raw bytes"
    assert _hash_of_bytes(canonical) == _hash_of_bytes(noisy)


def test_hash_stable_across_member_and_file_order():
    canonical = make_export(dataset="ds", content="A")
    docs, meta, files = _content_spec("A", "ds")
    reordered_files = dict(reversed(list(files.items())))
    reordered = make_export(dataset="ds", content="A", docs=docs, meta=meta, files=reordered_files, variant=True)
    # variant=True also reverses the whole member list (files before docs/meta).
    assert canonical != reordered
    assert _hash_of_bytes(canonical) == _hash_of_bytes(reordered)


def test_hash_stable_across_payload_key_order_whitespace_and_doc_line_order():
    canonical = make_export(dataset="ds", content="A")
    docs, meta, files = _content_spec("A", "ds")
    variant = make_export(dataset="ds", content="A", docs=docs, meta=meta, files=files, variant=True)
    assert canonical != variant
    a = bm.content_digest(io.BytesIO(canonical))
    b = bm.content_digest(io.BytesIO(variant))
    assert a.content_sha256 == b.content_sha256
    assert a.meta_sha256 == b.meta_sha256
    assert a.docs_count == b.docs_count == 3
    assert a.docs_sha256 == b.docs_sha256


def test_hash_stable_across_meta_whitespace_and_key_order():
    meta = {"b": 2, "a": 1, "nested": {"y": True, "x": None}}
    one = make_export(dataset="ds", content="A", meta=meta, raw_meta=json.dumps(meta).encode())
    two = make_export(
        dataset="ds",
        content="A",
        meta=meta,
        raw_meta=json.dumps(_reverse_keys(meta), indent=4, separators=(" , ", " : ")).encode(),
    )
    assert one != two
    assert _hash_of_bytes(one) == _hash_of_bytes(two)


def test_hash_stable_across_non_ascii_serialization():
    meta = {"name": "ds", "description": "café — 日本語"}
    docs = [{"id": "1", "payload": {"page_content": "naïve résumé 日本語"}}]
    files = {"files/café.txt": "déjà vu\n".encode()}
    ascii_raw = make_export(
        dataset="ds",
        content="A",
        meta=meta,
        docs=docs,
        files=files,
        raw_meta=json.dumps(meta, ensure_ascii=True).encode("utf-8"),
        raw_docs=(json.dumps(docs[0], ensure_ascii=True) + "\n").encode("utf-8"),
    )
    utf8_raw = make_export(
        dataset="ds",
        content="A",
        meta=meta,
        docs=docs,
        files=files,
        raw_meta=json.dumps(meta, ensure_ascii=False).encode("utf-8"),
        raw_docs=(json.dumps(docs[0], ensure_ascii=False) + "\n").encode("utf-8"),
    )
    assert ascii_raw != utf8_raw
    assert _hash_of_bytes(ascii_raw) == _hash_of_bytes(utf8_raw)
    digest = bm.content_digest(io.BytesIO(ascii_raw))
    assert [m.name for m in digest.files] == ["files/café.txt"]


def test_hash_changes_on_real_content_changes():
    base = bm.content_digest(io.BytesIO(make_export(dataset="ds", content="A")))
    docs, meta, files = _content_spec("A", "ds")

    changed_cases: dict[str, bytes] = {}

    # file bytes changed
    files_bytes = dict(files)
    files_bytes["files/readme.md"] = b"# changed\n"
    changed_cases["file-bytes"] = make_export(dataset="ds", content="A", docs=docs, meta=meta, files=files_bytes)

    # file added / removed / renamed
    files_added = dict(files)
    files_added["files/extra.txt"] = b"extra"
    changed_cases["file-added"] = make_export(dataset="ds", content="A", docs=docs, meta=meta, files=files_added)

    files_removed = {"files/readme.md": files["files/readme.md"]}
    changed_cases["file-removed"] = make_export(dataset="ds", content="A", docs=docs, meta=meta, files=files_removed)

    files_renamed = {"files/readme-renamed.md": files["files/readme.md"], "files/data/blob.bin": files["files/data/blob.bin"]}
    changed_cases["file-renamed"] = make_export(dataset="ds", content="A", docs=docs, meta=meta, files=files_renamed)

    # payload content changed (same ids)
    docs_payload = json.loads(json.dumps(docs))
    docs_payload[1]["payload"]["page_content"] = "text A 2 CHANGED"
    changed_cases["doc-payload"] = make_export(dataset="ds", content="A", docs=docs_payload, meta=meta, files=files)

    # payload metadata changed
    docs_meta = json.loads(json.dumps(docs))
    docs_meta[0]["payload"]["metadata"]["page"] = 99
    changed_cases["doc-metadata"] = make_export(dataset="ds", content="A", docs=docs_meta, meta=meta, files=files)

    # doc added
    docs_added = docs + [{"id": "A-doc-4", "payload": {"page_content": "new doc"}}]
    changed_cases["doc-added"] = make_export(dataset="ds", content="A", docs=docs_added, meta=meta, files=files)

    # doc removed
    changed_cases["doc-removed"] = make_export(dataset="ds", content="A", docs=docs[:-1], meta=meta, files=files)

    # identical duplicate doc added (count / multiset matters)
    docs_dup = docs + [docs[0]]
    changed_cases["doc-duplicate"] = make_export(dataset="ds", content="A", docs=docs_dup, meta=meta, files=files)

    # meta changed / field added
    meta_changed = dict(meta, description="different")
    changed_cases["meta-changed"] = make_export(dataset="ds", content="A", docs=docs, meta=meta_changed, files=files)
    meta_added = dict(meta, extra_field=True)
    changed_cases["meta-field-added"] = make_export(dataset="ds", content="A", docs=docs, meta=meta_added, files=files)

    for label, blob in changed_cases.items():
        digest = bm.content_digest(io.BytesIO(blob))
        assert digest.content_sha256 != base.content_sha256, f"hash did not change for {label}"


def test_missing_and_empty_meta_docs_markers():
    no_meta_docs = make_export(dataset="ds", content="A", omit_meta=True, omit_docs=True)
    digest = bm.content_digest(io.BytesIO(no_meta_docs))
    assert digest.meta_sha256 == "-"
    assert digest.docs_sha256 == "-"
    assert digest.docs_count == 0
    assert digest.canonical_text() == "v1\nmeta:-\ndocs:0:-\n" + "".join(
        f"{m.name}\x00{m.size}\x00{m.sha256}\n" for m in digest.files
    )

    empty_docs = make_export(dataset="ds", content="A", docs=[], omit_meta=True)
    digest_empty = bm.content_digest(io.BytesIO(empty_docs))
    assert digest_empty.meta_sha256 == "-"
    assert digest_empty.docs_count == 0
    assert digest_empty.docs_sha256 == hashlib.sha256(b"").hexdigest()
    assert digest_empty.docs_sha256 != "-"
    assert digest_empty.content_sha256 != digest.content_sha256


def test_non_regular_members_are_ignored():
    plain = make_export(dataset="ds", content="A")
    with_extras = make_export(
        dataset="ds",
        content="A",
        docs=_content_spec("A", "ds")[0],
        meta=_content_spec("A", "ds")[1],
        files=_content_spec("A", "ds")[2],
        extra_members=[
            ("files/", b"", "dir"),
            ("files/link.txt", b"readme.md", "symlink"),
            ("emptydir/", b"", "dir"),
        ],
    )
    assert plain != with_extras
    assert _hash_of_bytes(plain) == _hash_of_bytes(with_extras)
    digest = bm.content_digest(io.BytesIO(with_extras))
    assert all(m.name.startswith("files/") and m.name not in ("files/", "files/link.txt") for m in digest.files)
    assert [m.name for m in digest.files] == ["files/data/blob.bin", "files/readme.md"]


def test_non_json_docs_lines_fallback_to_stripped_raw_bytes():
    docs = _content_spec("A", "ds")[0]
    base_lines = [json.dumps(doc) for doc in docs] + ["  not json at all  ", "", "   "]
    blob_a = make_export(dataset="ds", content="A", raw_docs=("\n".join(base_lines) + "\n").encode("utf-8"))
    # whitespace around the non-JSON line differs -> stripped fallback => same hash
    lines_b = [json.dumps(doc) for doc in docs] + ["not json at all"]
    blob_b = make_export(dataset="ds", content="A", raw_docs=("\n".join(lines_b) + "\n").encode("utf-8"))
    # same document count (4 non-empty lines), blank lines ignored
    da = bm.content_digest(io.BytesIO(blob_a))
    db = bm.content_digest(io.BytesIO(blob_b))
    assert da.docs_count == db.docs_count == 4
    assert da.content_sha256 == db.content_sha256
    # changing the non-JSON line changes the docs hash
    lines_c = [json.dumps(doc) for doc in docs] + ["not json anymore"]
    blob_c = make_export(dataset="ds", content="A", raw_docs=("\n".join(lines_c) + "\n").encode("utf-8"))
    assert bm.content_digest(io.BytesIO(blob_c)).content_sha256 != da.content_sha256


def test_canonical_format_exact_bytes():
    meta = {"b": 2, "a": 1}
    docs = [{"y": 2, "x": 1}]
    files = {"files/z.txt": b"zz", "files/a.txt": b"a"}
    blob = make_export(dataset="ds", docs=docs, meta=meta, files=files, raw_docs=None)
    digest = bm.content_digest(io.BytesIO(blob))

    meta_hex = hashlib.sha256(json.dumps({"a": 1, "b": 2}, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()
    line_hex = hashlib.sha256(json.dumps({"x": 1, "y": 2}, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()
    docs_hash = hashlib.sha256((line_hex + "\n").encode("utf-8")).hexdigest()
    sha_a = hashlib.sha256(b"a").hexdigest()
    sha_z = hashlib.sha256(b"zz").hexdigest()
    expected_text = (
        "v1\n"
        f"meta:{meta_hex}\n"
        f"docs:1:{docs_hash}\n"
        f"files/a.txt\x001\x00{sha_a}\n"
        f"files/z.txt\x002\x00{sha_z}\n"
    )
    expected_hash = hashlib.sha256(expected_text.encode("utf-8")).hexdigest()

    assert digest.meta_sha256 == meta_hex
    assert digest.docs_count == 1
    assert digest.docs_sha256 == docs_hash
    assert digest.canonical_text() == expected_text
    assert digest.content_sha256 == expected_hash
    # Public format helpers reproduce the same hash from unordered member digests.
    members = [bm.MemberDigest("files/z.txt", 2, sha_z), bm.MemberDigest("files/a.txt", 1, sha_a)]
    assert bm.format_content_hash_text(meta_sha256=meta_hex, docs_count=1, docs_sha256=docs_hash, files=members) == expected_text
    assert bm.compute_content_hash(meta_sha256=meta_hex, docs_count=1, docs_sha256=docs_hash, files=members) == expected_hash
    assert bm.docs_digest_from_line_hashes([line_hex]) == docs_hash


def test_corrupt_or_truncated_archive_raises_backup_content_error():
    good = make_export(dataset="ds", content="A")
    with pytest.raises(bm.BackupContentError):
        bm.content_digest(io.BytesIO(b"this is not a tar.gz"))
    with pytest.raises(bm.BackupContentError):
        bm.content_digest(io.BytesIO(good[: len(good) // 2]))


def test_module_cli_json_members_and_canonical_text(tmp_path, capsys):
    blob = make_export(dataset="ds", content="A")
    path = tmp_path / "ds.tar.gz"
    path.write_bytes(blob)

    assert bm._main([str(path)]) == 0
    out = json.loads(capsys.readouterr().out)
    expected = bm.content_digest(io.BytesIO(blob))
    assert out["format"] == "rag-backup-content-v1"
    assert out["hash"] == "v1"
    assert out["content_sha256"] == expected.content_sha256
    assert out["meta_sha256"] == expected.meta_sha256
    assert out["docs_count"] == expected.docs_count
    assert out["docs_sha256"] == expected.docs_sha256
    assert out["file_count"] == len(expected.files)
    assert "members" not in out

    assert bm._main([str(path), "--members"]) == 0
    out_members = json.loads(capsys.readouterr().out)
    assert [m["name"] for m in out_members["members"]] == [m.name for m in expected.files]

    assert bm._main([str(path), "--canonical-text"]) == 0
    assert capsys.readouterr().out == expected.canonical_text()

    # '-' reads gzip bytes from stdin
    fake_stdin = types.SimpleNamespace(buffer=io.BytesIO(blob))
    with mock.patch.object(sys, "stdin", fake_stdin):
        assert bm._main(["-"]) == 0
    assert json.loads(capsys.readouterr().out)["content_sha256"] == expected.content_sha256

    assert bm._main([str(tmp_path / "missing.tar.gz")]) == 1


# ===========================================================================
# 2. Manifest helpers
# ===========================================================================


SHA_A = "a" * 64
SHA_B = "b" * 64
SHA_C = "c" * 64


def _norm_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    return bm.parse_manifest(bm.manifest_bytes(manifest))


def test_record_backup_schema_and_deterministic_bytes():
    key = "ds/20261213-000007.tar.gz"
    stamp = "2026-12-13T00:00:00Z"
    manifest = bm.record_backup(
        None,
        "ds",
        key,
        SHA_A,
        1234,
        last_modified=datetime(2026, 12, 13, 0, 0, tzinfo=UTC),
        updated=stamp,
    )
    assert manifest["version"] == 1
    assert manifest["hash"] == "v1"
    assert manifest["dataset"] == "ds"
    assert manifest["updated"] == stamp
    assert manifest["latest"] == {
        "key": key,
        "content_sha256": SHA_A,
        "size": 1234,
        "last_modified": "2026-12-13T00:00:00Z",
    }
    assert manifest["objects"] == {key: {"content_sha256": SHA_A, "size": 1234}}

    raw = bm.manifest_bytes(manifest)
    assert raw.endswith(b"\n")
    text = raw.decode("utf-8")
    # Fixed top-level field order, objects sorted by key.
    positions = [text.index(f'"{field}"') for field in ("version", "hash", "dataset", "updated", "latest", "objects")]
    assert positions == sorted(positions)
    assert bm.parse_manifest(raw) == manifest
    assert bm.latest_content_sha256(manifest) == SHA_A
    assert bm.latest_backup_key(manifest) == key


def test_record_backup_preserves_objects_sorted_and_moves_latest():
    k1, k2, k3 = "ds/20261129-000005.tar.gz", "ds/20261206-000006.tar.gz", "ds/20261213-000007.tar.gz"
    m = bm.record_backup(None, "ds", k3, SHA_C, 30, updated="2026-12-13T00:00:00Z")
    m = bm.record_backup(m, "ds", k1, SHA_A, 10, updated="2026-12-14T00:00:00Z")
    m = bm.record_backup(m, "ds", k2, SHA_B, 20, updated="2026-12-15T00:00:00Z")
    assert list(m["objects"]) == [k1, k2, k3], "objects must be sorted by key"
    assert m["objects"][k1] == {"content_sha256": SHA_A, "size": 10}
    assert m["latest"]["key"] == k2, "the just-recorded key becomes latest"
    assert m["updated"] == "2026-12-15T00:00:00Z"
    assert bm.latest_content_sha256(m) == SHA_B
    assert bm.latest_backup_key(m) == k2


def test_parse_manifest_is_tolerant_but_version_and_hash_gated():
    k = "ds/20261213-000007.tar.gz"
    good = bm.record_backup(None, "ds", k, SHA_A, 5, updated="2026-12-13T00:00:00Z")
    raw = bm.manifest_bytes(good)

    assert bm.parse_manifest(None) is None
    assert bm.parse_manifest(b"") is None
    assert bm.parse_manifest(b"{not json") is None
    assert bm.parse_manifest(b"[]") is None
    assert bm.parse_manifest(json.dumps({"version": 2, "hash": "v1"}).encode()) is None
    assert bm.parse_manifest(json.dumps({"version": 1, "hash": "v2"}).encode()) is None
    assert bm.parse_manifest(json.dumps({"version": 1}).encode()) is None, "missing hash field is not v1"

    # Uppercase hash + missing last_modified normalize; invalid object entries drop.
    doc = {
        "version": 1,
        "hash": "v1",
        "dataset": "ds",
        "updated": "2026-12-13T00:00:00Z",
        "latest": {"key": k, "content_sha256": "A" * 64, "size": 5},
        "objects": {
            k: {"content_sha256": "B" * 64, "size": 6},
            "ds/bad-hash.tar.gz": {"content_sha256": "nope", "size": 1},
            "ds/bad-size.tar.gz": {"content_sha256": SHA_A, "size": "1"},
            "ds/negative.tar.gz": {"content_sha256": SHA_A, "size": -1},
            "ds/ok2.tar.gz": {"content_sha256": SHA_C, "size": 0},
            "ignored": "not-a-dict",
        },
    }
    parsed = bm.parse_manifest(json.dumps(doc).encode())
    assert parsed is not None
    assert parsed["latest"] == {"key": k, "content_sha256": "a" * 64, "size": 5, "last_modified": "2026-12-13T00:00:00Z"}
    assert set(parsed["objects"]) == {k, "ds/ok2.tar.gz"}
    assert parsed["objects"][k]["content_sha256"] == "b" * 64

    # Invalid latest -> normalized to None (callers fall back to metadata).
    doc_bad_latest = dict(doc, latest={"key": k, "content_sha256": "bad", "size": 5})
    parsed_bad = bm.parse_manifest(json.dumps(doc_bad_latest).encode())
    assert parsed_bad is not None
    assert parsed_bad["latest"] is None
    assert bm.latest_content_sha256(parsed_bad) is None
    assert bm.latest_backup_key(parsed_bad) is None

    # Wrong-version docs are rejected entirely.
    wrong = dict(doc, version=99)
    assert bm.parse_manifest(json.dumps(wrong).encode()) is None
    # bytes/str and normalized round-trip agree
    assert bm.parse_manifest(raw) == bm.parse_manifest(raw.decode("utf-8")) == good


def test_build_manifest_backfills_kept_objects_with_newest_latest():
    k1, k3 = "ds/20261129-000005.tar.gz", "ds/20261213-000007.tar.gz"
    entries = {k3: {"content_sha256": SHA_C, "size": 30}, k1: {"content_sha256": SHA_A, "size": 10}}
    manifest = bm.build_manifest("ds", entries, updated="2026-12-17T00:00:00Z", last_modified="2026-12-13T00:05:00Z")
    assert list(manifest["objects"]) == [k1, k3]
    assert manifest["latest"] == {
        "key": k3,
        "content_sha256": SHA_C,
        "size": 30,
        "last_modified": "2026-12-13T00:05:00Z",
    }
    # explicit latest key override
    manifest2 = bm.build_manifest("ds", entries, latest_key=k1, updated="2026-12-17T00:00:00Z")
    assert manifest2["latest"]["key"] == k1
    assert manifest2["latest"]["content_sha256"] == SHA_A
    assert manifest2["latest"]["last_modified"] == "2026-12-17T00:00:00Z"
    # empty entries -> no latest
    empty = bm.build_manifest("ds", {}, updated="2026-12-17T00:00:00Z")
    assert empty["latest"] is None and empty["objects"] == {}
    # invalid entries / latest_key raise
    with pytest.raises(ValueError):
        bm.build_manifest("ds", {k1: {"content_sha256": "bad", "size": 1}})
    with pytest.raises(ValueError):
        bm.build_manifest("ds", entries, latest_key="ds/unknown.tar.gz")


def test_record_backup_seeds_from_metadata_fallback():
    # Mirrors the cron's no-manifest + object-metadata fallback: the prior
    # object discovered by HEAD is seeded into the manifest before the new
    # upload is recorded, so the new upload is ADDED (not substituted).
    k1, k2 = "ds/20261129-000005.tar.gz", "ds/20261206-000006.tar.gz"
    seeded = bm.new_manifest("ds", objects={k1: {"content_sha256": SHA_A, "size": 11}}, updated="2026-12-06T00:00:00Z")
    merged = bm.record_backup(seeded, "ds", k2, SHA_B, 22, updated="2026-12-06T00:00:00Z")
    assert merged["objects"] == {
        k1: {"content_sha256": SHA_A, "size": 11},
        k2: {"content_sha256": SHA_B, "size": 22},
    }
    assert merged["latest"]["key"] == k2
    # A corrupt prior manifest is replaced with a fresh objects map (not merged).
    fresh = bm.record_backup(None, "ds", k2, SHA_B, 22, updated="2026-12-06T00:00:00Z")
    assert list(fresh["objects"]) == [k2]


# ===========================================================================
# 3. Retention plan (newest-protection + never manifest/non-tar)
# ===========================================================================


def _obj(key: str, *, days_ago: float | None = 0, now: datetime | None = None, size: int = 10) -> dict[str, Any]:
    entry: dict[str, Any] = {"Key": key, "Size": size}
    if days_ago is not None:
        base = now or datetime(2026, 12, 17, 12, 0, tzinfo=UTC)
        entry["LastModified"] = base - timedelta(days=days_ago)
    return entry


def test_retention_protects_newest_and_never_manifest_or_non_tar():
    now = datetime(2026, 12, 17, 12, 0, tzinfo=UTC)
    objects = [
        _obj("ds/20261129-000005.tar.gz", days_ago=60, now=now),
        _obj("ds/20261206-000006.tar.gz", days_ago=30, now=now),
        _obj("ds/20261213-000007.tar.gz", days_ago=10, now=now),
        _obj("ds/.backup-manifest.json", days_ago=90, now=now, size=300),
        _obj("ds/notes.txt", days_ago=90, now=now),
        _obj("old-only/20260101-000000.tar.gz", days_ago=300, now=now),
        _obj("fresh/20261216-000000.tar.gz", days_ago=1, now=now),
        _obj("stray.tar.gz", days_ago=300, now=now),
        {"Key": "nodate/20260101-000000.tar.gz", "Size": 1},
    ]
    plan = bm.retention_plan(objects, now - timedelta(days=7))
    assert plan.prune_keys == ("ds/20261129-000005.tar.gz", "ds/20261206-000006.tar.gz")
    # newest per dataset is protected regardless of age
    assert set(plan.protected_keys) == {
        "ds/20261213-000007.tar.gz",
        "old-only/20260101-000000.tar.gz",
        "fresh/20261216-000000.tar.gz",
        "nodate/20260101-000000.tar.gz",
    }
    assert "ds/.backup-manifest.json" not in plan.prune_keys
    assert "ds/notes.txt" not in plan.prune_keys
    assert "stray.tar.gz" not in plan.prune_keys
    assert "nodate/20260101-000000.tar.gz" not in plan.prune_keys, "unknown age must never be pruned"


def test_retention_protects_newest_by_key_and_by_lastmodified():
    now = datetime(2026, 12, 17, 12, 0, tzinfo=UTC)
    # key-newest (20260301) has an OLDER LastModified than 20260201: union protects both.
    objects = [
        _obj("skew/20260101-000000.tar.gz", days_ago=60, now=now),
        _obj("skew/20260201-000000.tar.gz", days_ago=20, now=now),
        _obj("skew/20260301-000000.tar.gz", days_ago=40, now=now),
    ]
    plan = bm.retention_plan(objects, now - timedelta(days=7))
    assert plan.prune_keys == ("skew/20260101-000000.tar.gz",)
    assert set(plan.protected_keys) == {"skew/20260201-000000.tar.gz", "skew/20260301-000000.tar.gz"}

    # ISO-string LastModified is accepted; naive cutoff is treated as UTC.
    iso_objects = [
        {"Key": "iso/20260101-000000.tar.gz", "LastModified": (now - timedelta(days=60)).isoformat().replace("+00:00", "Z")},
        {"Key": "iso/20260201-000000.tar.gz", "LastModified": (now - timedelta(days=1)).isoformat().replace("+00:00", "Z")},
    ]
    plan_iso = bm.retention_plan(iso_objects, (now - timedelta(days=7)).replace(tzinfo=None))
    assert plan_iso.prune_keys == ("iso/20260101-000000.tar.gz",)
    assert plan_iso.protected_keys == ("iso/20260201-000000.tar.gz",)


def test_retention_keeps_only_object_and_single_object_runs():
    now = datetime(2026, 12, 17, 12, 0, tzinfo=UTC)
    # A dataset whose only remaining object is old (e.g. keep-first survivor of
    # an unchanged run) must survive retention indefinitely.
    objects = [_obj("kept-forever/20260101-000000.tar.gz", days_ago=300, now=now)]
    plan = bm.retention_plan(objects, now - timedelta(days=7))
    assert plan.prune_keys == ()
    assert plan.protected_keys == ("kept-forever/20260101-000000.tar.gz",)


# ===========================================================================
# 4. scripts/dedupe_backups.py against the stub S3
# ===========================================================================

STAMPS = ["20261129-000005", "20261206-000006", "20261213-000007"]
LM = [
    datetime(2026, 11, 29, 0, 0, tzinfo=UTC),
    datetime(2026, 12, 6, 0, 0, tzinfo=UTC),
    datetime(2026, 12, 13, 0, 0, tzinfo=UTC),
]
BUCKET = "rag-mcp-backups"


def _k(dataset: str, index: int) -> str:
    return f"{dataset}/{STAMPS[index]}.tar.gz"


def _entry(blob: bytes) -> dict[str, Any]:
    return {"content_sha256": _hash_of_bytes(blob), "size": len(blob)}


def _script_bucket() -> FakeS3:
    """alpha: A,A,B | beta: A,B,A | gamma: single | delta: D,D,D (+ non-tar noise)."""
    fake = FakeS3(page_size=2)
    fake.add(_k("alpha", 0), make_export(dataset="alpha", content="A"), last_modified=LM[0])
    fake.add(_k("alpha", 1), make_export(dataset="alpha", content="A", variant=True), last_modified=LM[1])
    fake.add(_k("alpha", 2), make_export(dataset="alpha", content="B"), last_modified=LM[2])
    fake.add("alpha/notes.txt", b"not a backup", last_modified=LM[0])
    fake.add(_k("beta", 0), make_export(dataset="beta", content="A"), last_modified=LM[0])
    fake.add(_k("beta", 1), make_export(dataset="beta", content="B"), last_modified=LM[1])
    fake.add(_k("beta", 2), make_export(dataset="beta", content="A"), last_modified=LM[2])
    fake.add(_k("gamma", 2), make_export(dataset="gamma", content="C"), last_modified=LM[2])
    fake.add(_k("delta", 0), make_export(dataset="delta", content="D"), last_modified=LM[0])
    fake.add(_k("delta", 1), make_export(dataset="delta", content="D", variant=True), last_modified=LM[1])
    fake.add(_k("delta", 2), make_export(dataset="delta", content="D", variant=True), last_modified=LM[2])
    fake.add("stray.tar.gz", b"root-level tar", last_modified=LM[0])
    return fake


def _run_cli(s3: FakeS3, argv: list[str]) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    code = dedupe.main(argv, s3=s3, stdout=out, stderr=err)
    return code, out.getvalue(), err.getvalue()


def test_plan_keep_first_non_adjacent_and_manifest_backfill():
    fake = _script_bucket()
    before = fake.snapshot()
    plan = dedupe.build_plan(fake, BUCKET)
    assert fake.snapshot() == before, "build_plan must be read-only"
    assert plan["mode"] == "dry-run"
    assert plan["hash"] == "v1"
    assert plan["bucket"] == BUCKET
    assert plan["prefix"] == ""
    assert plan["errors"] == []
    # datasets are processed in sorted name order (deterministic plan)
    assert [entry["dataset"] for entry in plan["datasets"]] == ["alpha", "beta", "delta", "gamma"]
    by = {entry["dataset"]: entry for entry in plan["datasets"]}

    # alpha: A, A(variant), B -> keep W1, delete W2 (adjacent duplicate), keep W3.
    alpha = by["alpha"]
    assert [o["key"] for o in alpha["objects"]] == [_k("alpha", i) for i in range(3)]
    assert [o["action"] for o in alpha["objects"]] == ["keep", "delete", "keep"]
    assert alpha["kept"] == [_k("alpha", 0), _k("alpha", 2)]
    assert alpha["deleted"] == [
        {
            "key": _k("alpha", 1),
            "size": len(fake.objects[_k("alpha", 1)]["body"]),
            "content_sha256": _hash_of_bytes(fake.objects[_k("alpha", 0)]["body"]),
            "reason": f"matches the hash of its prior {_k('alpha', 0)} (kept)",
            "matches": _k("alpha", 0),
        }
    ]
    assert alpha["objects"][0]["content_sha256"] == alpha["objects"][1]["content_sha256"]
    assert alpha["objects"][2]["content_sha256"] != alpha["objects"][0]["content_sha256"]
    assert alpha["manifest"]["action"] == "write"
    alpha_doc = alpha["manifest"]["document"]
    assert alpha_doc["latest"]["key"] == _k("alpha", 2)
    assert alpha_doc["latest"]["content_sha256"] == alpha["objects"][2]["content_sha256"]
    assert alpha_doc["latest"]["size"] == len(fake.objects[_k("alpha", 2)]["body"])
    assert alpha_doc["latest"]["last_modified"] == "2026-12-13T00:00:00Z"
    assert list(alpha_doc["objects"]) == alpha["kept"]

    # beta: A, B, A -> non-adjacent repeat stays (all three kept, nothing deleted).
    beta = by["beta"]
    assert [o["action"] for o in beta["objects"]] == ["keep", "keep", "keep"]
    assert beta["deleted"] == [] and beta["kept"] == [_k("beta", i) for i in range(3)]
    assert "non-adjacent repeat of beta/20261129-000005.tar.gz" in beta["objects"][2]["reason"]
    assert beta["manifest"]["document"]["latest"]["key"] == _k("beta", 2)
    assert list(beta["manifest"]["document"]["objects"]) == beta["kept"]

    # gamma: single object -> never deleted; manifest backfilled with latest = that object.
    gamma = by["gamma"]
    assert gamma["kept"] == [_k("gamma", 2)] and gamma["deleted"] == []
    assert gamma["manifest"]["document"]["latest"]["key"] == _k("gamma", 2)
    assert list(gamma["manifest"]["document"]["objects"]) == [_k("gamma", 2)]

    # delta: D, D, D -> keep FIRST (W1), delete W2 + W3; manifest.latest = kept first object.
    delta = by["delta"]
    assert delta["kept"] == [_k("delta", 0)]
    assert [item["key"] for item in delta["deleted"]] == [_k("delta", 1), _k("delta", 2)]
    assert delta["manifest"]["document"]["latest"]["key"] == _k("delta", 0)
    assert list(delta["manifest"]["document"]["objects"]) == [_k("delta", 0)]
    assert delta["manifest"]["document"]["latest"]["size"] == len(fake.objects[_k("delta", 0)]["body"])

    # non-.tar.gz + root-level tar are invisible to every dataset plan
    all_planned = {o["key"] for entry in plan["datasets"] for o in entry["objects"]}
    assert "alpha/notes.txt" not in all_planned and "stray.tar.gz" not in all_planned
    assert all("notes.txt" not in key for key in plan["delete_keys"])

    expected_freed = sum(
        len(fake.objects[key]["body"]) for key in (_k("alpha", 1), _k("delta", 1), _k("delta", 2))
    )
    assert plan["delete_keys"] == [_k("alpha", 1), _k("delta", 1), _k("delta", 2)]
    totals = plan["totals"]
    assert totals["datasets"] == 4
    assert totals["objects"] == 10
    assert totals["kept"] == 7
    assert totals["deleted"] == 3
    assert totals["datasets_with_errors"] == 0
    assert totals["bytes_freed"] == expected_freed
    assert totals["bytes_kept"] + totals["bytes_freed"] == totals["bytes_total"]


def test_plan_hashes_match_module_and_small_chunk_size():
    fake = _script_bucket()
    plan = dedupe.build_plan(fake, BUCKET)
    for entry in plan["datasets"]:
        for obj in entry["objects"]:
            assert obj["content_sha256"] == bm.content_sha256(io.BytesIO(fake.objects[obj["key"]]["body"]))
            assert obj["docs_count"] == 3
            assert obj["meta_sha256"] != "-" and obj["docs_sha256"] != "-"
    # Tiny streaming chunks must not change the digest or the plan.
    small = dedupe.build_plan(fake, BUCKET, chunk_size=7)
    assert small["delete_keys"] == plan["delete_keys"]
    for left, right in zip(plan["datasets"], small["datasets"], strict=True):
        assert [(o["key"], o["content_sha256"]) for o in left["objects"]] == [
            (o["key"], o["content_sha256"]) for o in right["objects"]
        ]
        assert left["kept"] == right["kept"] and left["deleted"] == right["deleted"]


def test_dry_run_is_default_and_changes_nothing():
    fake = _script_bucket()
    before = fake.snapshot()
    code, out, err = _run_cli(fake, [])
    assert code == 0, err
    plan = json.loads(out)
    assert plan["mode"] == "dry-run"
    assert plan["delete_keys"] == [_k("alpha", 1), _k("delta", 1), _k("delta", 2)]
    assert fake.snapshot() == before, "dry-run must not touch any object"
    assert fake.uploads == [] and fake.puts == [] and fake.deletes == []
    assert "dry-run: nothing was changed" in err
    assert "[dedupe] alpha:" in err and "KEEP" in err and "DELETE" in err
    assert "[dedupe] totals:" in err

    # explicit --dry-run behaves identically
    code2, out2, _ = _run_cli(fake, ["--dry-run"])
    assert code2 == 0 and json.loads(out2)["delete_keys"] == plan["delete_keys"]
    assert fake.snapshot() == before


def test_dry_run_plan_out_limit_prefix_and_bucket_args(tmp_path):
    fake = _script_bucket()
    before = fake.snapshot()
    plan_path = tmp_path / "nested" / "plan.json"
    code, out, err = _run_cli(fake, ["--plan-out", str(plan_path)])
    assert code == 0, err
    assert out == "", "with --plan-out the JSON goes to the file, not stdout"
    saved = json.loads(plan_path.read_text())
    assert saved["mode"] == "dry-run"
    assert saved["delete_keys"] == [_k("alpha", 1), _k("delta", 1), _k("delta", 2)]
    assert "plan JSON written" in err
    assert fake.snapshot() == before

    # --limit caps the number of datasets (sorted by name)
    code, out, _ = _run_cli(fake, ["--limit", "2"])
    limited = json.loads(out)
    assert [entry["dataset"] for entry in limited["datasets"]] == ["alpha", "beta"]
    assert limited["delete_keys"] == [_k("alpha", 1)]

    # --prefix narrows the scan to one dataset
    code, out, _ = _run_cli(fake, ["--prefix", "alpha/"])
    prefixed = json.loads(out)
    assert [entry["dataset"] for entry in prefixed["datasets"]] == ["alpha"]
    assert prefixed["prefix"] == "alpha/"
    assert prefixed["delete_keys"] == [_k("alpha", 1)]
    assert prefixed["datasets"][0]["manifest_key"] == "alpha/.backup-manifest.json"

    # --limit 0 -> nothing processed, clean no-op
    code, out, _ = _run_cli(fake, ["--limit", "0"])
    empty = json.loads(out)
    assert code == 0
    assert empty["datasets"] == [] and empty["delete_keys"] == [] and empty["totals"]["objects"] == 0

    # --bucket is reflected in the plan
    code, out, _ = _run_cli(fake, ["--bucket", "custom-bucket", "--limit", "1"])
    assert json.loads(out)["bucket"] == "custom-bucket"
    assert fake.snapshot() == before


def test_apply_deletes_duplicates_writes_manifests_and_is_idempotent():
    fake = _script_bucket()
    before_bodies = {key: value["body"] for key, value in fake.objects.items()}
    code, out, err = _run_cli(fake, ["--apply"])
    assert code == 0, err
    plan = json.loads(out)
    assert plan["mode"] == "apply"
    applied = plan["applied"]
    assert applied["delete_errors"] == []
    assert applied["manifest_errors"] == []
    assert applied["manifests_skipped"] == []
    expected_deleted = [_k("alpha", 1), _k("delta", 1), _k("delta", 2)]
    assert plan["delete_keys"] == expected_deleted
    assert applied["deleted"] == expected_deleted
    assert set(before_bodies) - set(fake.objects) == set(expected_deleted)
    assert [key for call in fake.deletes for key in call["keys"]] == expected_deleted

    for entry in plan["datasets"]:
        dataset = entry["dataset"]
        mkey = f"{dataset}/.backup-manifest.json"
        assert mkey in fake.objects, f"{dataset}: manifest missing after apply"
        assert fake.objects[mkey]["content_type"] == "application/json"
        manifest = bm.parse_manifest(fake.objects[mkey]["body"])
        assert manifest is not None, f"{dataset}: manifest does not parse"
        assert manifest == entry["manifest"]["document"]
        assert manifest["version"] == 1 and manifest["hash"] == "v1" and manifest["dataset"] == dataset
        assert manifest["latest"]["key"] == entry["kept"][-1], "latest must be the newest KEPT object"
        assert list(manifest["objects"]) == entry["kept"]
        for key in entry["kept"]:
            assert key in fake.objects
            assert fake.objects[key]["body"] == before_bodies[key], f"{key} must be byte-unchanged"
        for item in entry["deleted"]:
            assert item["key"] not in fake.objects
    assert fake.objects["alpha/notes.txt"]["body"] == b"not a backup"
    assert fake.objects["stray.tar.gz"]["body"] == b"root-level tar"
    assert {put["key"] for put in fake.puts} == {f"{ds}/.backup-manifest.json" for ds in ("alpha", "beta", "gamma", "delta")}
    assert set(applied["manifests_written"]) == {put["key"] for put in fake.puts}
    assert applied["manifests_unchanged"] == []

    # Idempotent re-run: nothing deleted, no manifest rewritten, all reported unchanged.
    snapshot = fake.snapshot()
    puts_before, deletes_before = len(fake.puts), len(fake.deletes)
    code2, out2, err2 = _run_cli(fake, ["--apply"])
    assert code2 == 0, err2
    plan2 = json.loads(out2)
    assert plan2["delete_keys"] == []
    assert plan2["totals"]["deleted"] == 0 and plan2["totals"]["kept"] == 7
    assert all(entry["manifest"]["action"] == "unchanged" for entry in plan2["datasets"])
    assert plan2["applied"]["deleted"] == [] and plan2["applied"]["manifests_written"] == []
    assert len(fake.puts) == puts_before and len(fake.deletes) == deletes_before
    assert fake.snapshot() == snapshot

    # Dry-run after apply reports the cleaned state, still read-only.
    code3, out3, _ = _run_cli(fake, [])
    after = json.loads(out3)
    assert code3 == 0 and after["delete_keys"] == []
    assert all(entry["manifest"]["action"] == "unchanged" for entry in after["datasets"])
    assert fake.snapshot() == snapshot


def test_apply_handles_hashing_error_by_leaving_dataset_untouched():
    fake = _script_bucket()
    fake.get_failures.add(_k("beta", 1))
    code, out, err = _run_cli(fake, [])
    assert code == 1, "a hashing error must fail the run"
    plan = json.loads(out)
    assert plan["totals"]["datasets_with_errors"] == 1
    assert [item["dataset"] for item in plan["errors"]] == ["beta"]
    beta = next(entry for entry in plan["datasets"] if entry["dataset"] == "beta")
    assert beta["error"] and _k("beta", 1) in beta["error"]
    assert beta["objects"] == [] and beta["kept"] == [] and beta["deleted"] == []
    assert beta["manifest"]["action"] == "skip"
    assert plan["delete_keys"] == [_k("alpha", 1), _k("delta", 1), _k("delta", 2)]
    assert "ERROR hashing" in err

    code2, out2, _ = _run_cli(fake, ["--apply"])
    assert code2 == 1, "errors present -> --apply must exit 1 too"
    plan2 = json.loads(out2)
    assert all(_k("beta", i) in fake.objects for i in range(3)), "beta must be left completely untouched"
    assert "beta/.backup-manifest.json" not in fake.objects
    assert "alpha/.backup-manifest.json" in fake.objects and "delta/.backup-manifest.json" in fake.objects
    assert _k("alpha", 1) not in fake.objects and _k("delta", 1) not in fake.objects
    assert any(item["dataset"] == "beta" for item in plan2["applied"]["manifests_skipped"])


def test_apply_partial_delete_error_skips_manifest_and_exits_1():
    fake = _script_bucket()
    fake.delete_errors[_k("alpha", 1)] = {"Code": "AccessDenied", "Message": "nope"}
    code, out, err = _run_cli(fake, ["--apply"])
    assert code == 1
    plan = json.loads(out)
    applied = plan["applied"]
    assert plan["errors"] == []
    assert applied["delete_errors"] == [{"key": _k("alpha", 1), "error": "AccessDenied: nope"}]
    assert _k("alpha", 1) in fake.objects, "failed delete must leave the object in place"
    assert "alpha/.backup-manifest.json" not in fake.objects, "failed deletes -> no manifest rewrite for alpha"
    assert {f"{ds}/.backup-manifest.json" for ds in ("beta", "gamma", "delta")} <= set(fake.objects)
    assert applied["manifests_skipped"] == [
        {"dataset": "alpha", "key": "alpha/.backup-manifest.json", "reason": "duplicate deletion failed; manifest left unchanged"}
    ]
    assert applied["deleted"] == [_k("delta", 1), _k("delta", 2)]
    assert "DELETE FAILED" in err


def test_apply_manifest_write_failure_exits_1():
    fake = _script_bucket()
    fake.put_failures.add("gamma/.backup-manifest.json")
    code, out, err = _run_cli(fake, ["--apply"])
    assert code == 1
    plan = json.loads(out)
    applied = plan["applied"]
    assert applied["manifest_errors"] == [
        {
            "dataset": "gamma",
            "key": "gamma/.backup-manifest.json",
            "error": "RuntimeError: AccessDenied: injected put failure",
        }
    ]
    assert "gamma/.backup-manifest.json" not in fake.objects
    assert _k("gamma", 2) in fake.objects, "the kept backup object survives a manifest write failure"
    assert {"alpha/.backup-manifest.json", "beta/.backup-manifest.json", "delta/.backup-manifest.json"} <= set(fake.objects)
    assert "MANIFEST WRITE FAILED" in err


def test_apply_safety_guards_and_empty_bucket():
    # Empty bucket: clean no-op.
    empty = FakeS3()
    code, out, err = _run_cli(empty, ["--apply"])
    assert code == 0, err
    plan = json.loads(out)
    assert plan["datasets"] == [] and plan["delete_keys"] == []
    assert plan["applied"]["deleted"] == [] and empty.puts == [] and empty.deletes == []

    def tampered(mutator):
        fake = _script_bucket()
        p = dedupe.build_plan(fake, BUCKET)
        mutator(p)
        return fake, p

    # A plan that would delete every object of a dataset is refused before mutating.
    fake, plan = tampered(lambda p: p["datasets"][0].__setitem__("kept", []))
    with pytest.raises(RuntimeError):
        dedupe.apply_plan(fake, BUCKET, plan)
    assert fake.deletes == [] and fake.puts == [] and _k("alpha", 1) in fake.objects

    # A delete key that is not a .tar.gz backup is refused before mutating.
    def _bad_key(p):
        p["datasets"][0]["deleted"] = [
            {"key": "alpha/notes.txt", "size": 1, "content_sha256": SHA_A, "reason": "x", "matches": _k("alpha", 0)}
        ]

    fake, plan = tampered(_bad_key)
    with pytest.raises(RuntimeError):
        dedupe.apply_plan(fake, BUCKET, plan)
    assert fake.deletes == [] and fake.puts == []

    # A kept object cannot also be marked for deletion.
    def _overlap(p):
        p["datasets"][0]["deleted"].append(
            {"key": _k("alpha", 0), "size": 1, "content_sha256": SHA_A, "reason": "x", "matches": None}
        )

    fake, plan = tampered(_overlap)
    with pytest.raises(RuntimeError):
        dedupe.apply_plan(fake, BUCKET, plan)
    assert fake.deletes == [] and fake.puts == []


def test_plan_json_and_logs_never_contain_credentials():
    fake = _script_bucket()
    secret_env = {"S3_ACCESS_KEY_ID": "AKIA_ENV_KEY_123456", "S3_SECRET_ACCESS_KEY": "ENV_SECRET_VALUE_456"}
    with mock.patch.dict(os.environ, secret_env):
        code, out, err = _run_cli(fake, ["--access-key", "AKIA_ARG_KEY_789", "--secret-key", "ARG_SECRET_VALUE_000"])
    assert code == 0
    combined = out + err
    for secret in ("AKIA_ENV_KEY_123456", "ENV_SECRET_VALUE_456", "AKIA_ARG_KEY_789", "ARG_SECRET_VALUE_000"):
        assert secret not in combined
    assert "access_key" not in out.lower().replace("access-key", "") and "secret_key" not in out.lower()


# ===========================================================================
# 5. Rendered backup CronJob script: skip-identical, manifest, retention
# ===========================================================================

_RENDER_CACHE: dict[str, str] = {}


def _render(chart: str, *set_args: str) -> str:
    cmd = ["helm", "template", "render-test", str(REPO / chart)] + list(set_args)
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, f"helm template failed for {chart}: {proc.stderr[:2000]}"
    return proc.stdout


def _backup_cron(rendered: str) -> dict[str, Any]:
    crons = [
        doc
        for doc in yaml.safe_load_all(rendered)
        if doc and doc.get("kind") == "CronJob" and "backups" in doc["metadata"]["name"]
    ]
    assert len(crons) == 1, f"expected exactly one backup CronJob, got {len(crons)}"
    return crons[0]


def _backup_script(chart: str) -> str:
    cache_key = f"{chart}:script"
    if cache_key not in _RENDER_CACHE:
        rendered = _render(chart, "--set", "backups.enabled=true", "--set", "backups.bucket=test-bucket")
        cron = _backup_cron(rendered)
        containers = cron["spec"]["jobTemplate"]["spec"]["template"]["spec"]["containers"]
        container = next(item for item in containers if item["name"] == "backup")
        _RENDER_CACHE[cache_key] = container["command"][2]
    return _RENDER_CACHE[cache_key]


class _FakeResponse:
    def __init__(self, payload: dict[str, Any], error: Exception | None = None) -> None:
        self._payload = payload
        self._error = error

    def raise_for_status(self) -> None:
        if self._error is not None:
            raise self._error

    def json(self) -> dict[str, Any]:
        return self._payload


class _FakeStream:
    def __init__(self, chunks: list[bytes] | None = None, error: Exception | None = None) -> None:
        self._chunks = list(chunks or [])
        self._error = error

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> bool:
        return False

    def raise_for_status(self) -> None:
        if self._error is not None:
            raise self._error

    def iter_bytes(self):
        if self._error is not None:
            raise self._error
        yield from self._chunks


class _FakeHttp:
    def __init__(self, datasets: list[dict[str, Any]], exports: dict[str, Any]) -> None:
        self.datasets = datasets
        self.exports = exports
        self.requests: list[tuple[str, str, dict[str, str]]] = []

    def get(self, url: str, headers: dict[str, str] | None = None, timeout: Any = None) -> _FakeResponse:
        self.requests.append(("GET", url, dict(headers or {})))
        if not url.endswith("/api/datasets"):
            return _FakeResponse({}, error=RuntimeError(f"unexpected GET {url}"))
        return _FakeResponse({"datasets": self.datasets})

    def stream(self, method: str, url: str, headers: dict[str, str] | None = None, timeout: Any = None) -> _FakeStream:
        self.requests.append((method, url, dict(headers or {})))
        marker = "/api/datasets/"
        if marker not in url or not url.endswith("/export"):
            return _FakeStream(error=RuntimeError(f"unexpected stream {url}"))
        name = url.split(marker, 1)[1].rsplit("/export", 1)[0]
        spec = self.exports.get(name)
        if isinstance(spec, Exception):
            return _FakeStream(error=spec)
        if spec is None:
            return _FakeStream(error=RuntimeError(f"unexpected export for {name!r}"))
        chunks = spec if isinstance(spec, list) else [spec]
        return _FakeStream(chunks=chunks)

    def Timeout(self, *args: Any, **kwargs: Any) -> Any:
        return object()


def _run_backup_tick(
    chart: str,
    *,
    s3: FakeS3,
    datasets: list[dict[str, Any]],
    exports: dict[str, Any],
    retention_days: int = 0,
    env_extra: dict[str, str] | None = None,
) -> tuple[int, str, _FakeHttp]:
    """Execute the rendered backup CronJob script with stub boto3/httpx."""
    script = _backup_script(chart)
    http = _FakeHttp(datasets, exports)
    fake_boto3 = types.ModuleType("boto3")
    fake_boto3.client = lambda *args, **kwargs: s3  # type: ignore[attr-defined]
    fake_httpx = types.ModuleType("httpx")
    fake_httpx.get = http.get  # type: ignore[attr-defined]
    fake_httpx.stream = http.stream  # type: ignore[attr-defined]
    fake_httpx.Timeout = http.Timeout  # type: ignore[attr-defined]

    saved = {name: sys.modules.get(name) for name in ("boto3", "httpx")}
    sys.modules["boto3"] = fake_boto3
    sys.modules["httpx"] = fake_httpx
    env = {
        "BACKUP_API_URL": "http://api.test",
        "BACKUP_BUCKET": "test-bucket",
        "RAG_API_KEY": "test-rag-key",
        "S3_ENDPOINT_URL": "",
        "S3_ACCESS_KEY_ID": "",
        "S3_SECRET_ACCESS_KEY": "",
        "BACKUP_RETENTION_DAYS": str(retention_days),
    }
    env.update(env_extra or {})
    output = io.StringIO()
    exit_code = 0
    try:
        with mock.patch.dict(os.environ, env, clear=False), contextlib.redirect_stdout(output):
            try:
                # Executing the RENDERED CronJob script against stub boto3/httpx is
                # the point of this test (it pins the template's inline logic).
                exec(compile(script, "backup-tick.py", "exec"), {"__name__": "__main__"})  # noqa: S102
            except SystemExit as exc:
                exit_code = exc.code if isinstance(exc.code, int) else (1 if exc.code else 0)
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
    return exit_code, output.getvalue(), http


def _tars(fake: FakeS3, dataset: str) -> list[str]:
    return sorted(key for key in fake.objects if key.startswith(dataset + "/") and key.endswith(".tar.gz"))


def _seed_backup(
    fake: FakeS3,
    dataset: str,
    stamp: str,
    body: bytes,
    *,
    metadata: dict[str, str] | None = None,
    last_modified: datetime | None = None,
) -> str:
    key = f"{dataset}/{stamp}.tar.gz"
    fake.add(key, body, metadata=metadata, last_modified=last_modified)
    return key


def _seed_manifest(
    fake: FakeS3,
    dataset: str,
    entries: dict[str, dict[str, Any]],
    *,
    latest_key: str,
    last_modified: str | None = None,
) -> bytes:
    manifest = bm.build_manifest(
        dataset, entries, latest_key=latest_key, last_modified=last_modified, updated="2026-12-13T00:00:00Z"
    )
    raw = bm.manifest_bytes(manifest)
    fake.add(bm.manifest_key(dataset), raw, last_modified=datetime(2026, 12, 13, tzinfo=UTC))
    return raw


@HELM_SKIP
@pytest.mark.parametrize("chart", CHARTS)
def test_backup_cron_templates_embed_dedupe_contract(chart):
    script = _backup_script(chart)
    compile(script, "backup-tick.py", "exec")
    required = [
        "from multimodal_rag.backup_manifest import",
        "content_sha256(f.name)",
        "SKIP-IDENTICAL",
        'ExtraArgs={"Metadata": {"content-sha256": digest}}',
        "manifest_key(name)",
        "manifest_bytes(updated)",
        "record_backup(prev_manifest",
        "parse_manifest",
        "latest_content_sha256",
        "latest_backup_key",
        "backup_keys_for_dataset",
        "new_manifest",
        "retention_plan(_list_objects(), cutoff)",
        "{unchanged} unchanged",
        "skipped (protected)",
        "protected {len(plan.protected_keys)} newest backup(s)",
        "raise SystemExit(1 if failed else 0)",
    ]
    for token in required:
        assert token in script, f"{chart}: backup cron script is missing {token!r}"
    # All three chart variants must carry the exact same logic.
    scripts = {name: _backup_script(name) for name in CHARTS}
    assert len(set(scripts.values())) == 1, "backup-cronjob script drifted across chart variants"


@HELM_SKIP
@pytest.mark.parametrize("chart", CHARTS)
def test_backup_cron_render_env_and_disable_toggle(chart):
    disabled = _render(chart)
    assert not [
        doc
        for doc in yaml.safe_load_all(disabled)
        if doc and doc.get("kind") == "CronJob" and "backups" in doc["metadata"]["name"]
    ], f"{chart}: backup CronJob rendered while backups.enabled=false"

    cron = _backup_cron(
        _render(
            chart,
            "--set",
            "backups.enabled=true",
            "--set",
            "backups.bucket=test-bucket",
            "--set",
            "backups.retentionDays=7",
        )
    )
    container = next(
        item
        for item in cron["spec"]["jobTemplate"]["spec"]["template"]["spec"]["containers"]
        if item["name"] == "backup"
    )
    env = {item["name"]: item.get("value") for item in container.get("env", []) if "name" in item}
    assert env["BACKUP_BUCKET"] == "test-bucket"
    assert env["BACKUP_RETENTION_DAYS"] == "7"
    assert env["BACKUP_API_URL"].startswith("http://rag-mcp-server-api.")
    script = container["command"][2]
    assert 'os.environ["BACKUP_BUCKET"]' in script
    assert 'os.environ.get("BACKUP_RETENTION_DAYS")' in script


@HELM_SKIP
@pytest.mark.parametrize("chart", CHARTS)
def test_cron_skip_identical_upload_changed_and_metadata_fallback(chart):
    fake = FakeS3(page_size=2)
    exports: dict[str, bytes] = {}

    # 1) ds-unchanged: manifest.latest == export content (raw serialization differs) -> SKIP, no upload.
    a_unchanged = make_export(dataset="ds-unchanged", content="A")
    w1 = _seed_backup(
        fake,
        "ds-unchanged",
        STAMPS[0],
        a_unchanged,
        metadata={"content-sha256": _hash_of_bytes(a_unchanged)},
        last_modified=LM[0],
    )
    _seed_manifest(fake, "ds-unchanged", {w1: _entry(a_unchanged)}, latest_key=w1, last_modified="2026-11-29T00:00:00Z")
    unchanged_manifest_before = fake.objects["ds-unchanged/.backup-manifest.json"]["body"]
    exports["ds-unchanged"] = make_export(dataset="ds-unchanged", content="A", variant=True)

    # 2) ds-changed: manifest.latest == A, export B -> upload + manifest update.
    a_changed = make_export(dataset="ds-changed", content="A")
    w1_changed = _seed_backup(
        fake,
        "ds-changed",
        STAMPS[0],
        a_changed,
        metadata={"content-sha256": _hash_of_bytes(a_changed)},
        last_modified=LM[0],
    )
    _seed_manifest(
        fake, "ds-changed", {w1_changed: _entry(a_changed)}, latest_key=w1_changed, last_modified="2026-11-29T00:00:00Z"
    )
    b_changed = make_export(dataset="ds-changed", content="B")
    exports["ds-changed"] = b_changed

    # 3) ds-new: no objects, no manifest -> baseline upload + first manifest.
    c_new = make_export(dataset="ds-new", content="C")
    exports["ds-new"] = c_new

    # 4) ds-meta: no manifest, newest object Metadata content-sha256 == export -> SKIP via fallback; manifest stays absent.
    a_meta = make_export(dataset="ds-meta", content="A")
    _seed_backup(
        fake,
        "ds-meta",
        STAMPS[0],
        a_meta,
        metadata={"content-sha256": _hash_of_bytes(a_meta)},
        last_modified=LM[0],
    )
    exports["ds-meta"] = make_export(dataset="ds-meta", content="A", variant=True)

    # 5) ds-meta-diff: no manifest, newest object Metadata hash A, export B -> upload; manifest seeded with W1 + new.
    a_md = make_export(dataset="ds-meta-diff", content="A")
    w1_md = _seed_backup(
        fake,
        "ds-meta-diff",
        STAMPS[0],
        a_md,
        metadata={"content-sha256": _hash_of_bytes(a_md)},
        last_modified=LM[0],
    )
    b_md = make_export(dataset="ds-meta-diff", content="B")
    exports["ds-meta-diff"] = b_md

    # 6) ds-baseline: no manifest, newest object has NO metadata hash, export same content -> cannot prove equal -> upload baseline;
    #    the prior object's hash is unknown, so the baseline manifest records only the new object.
    a_base = make_export(dataset="ds-baseline", content="A")
    _seed_backup(fake, "ds-baseline", STAMPS[0], a_base, last_modified=LM[0])
    a_base_export = make_export(dataset="ds-baseline", content="A", variant=True)
    exports["ds-baseline"] = a_base_export

    datasets = [{"name": name, "has_password": False} for name in exports]
    code, output, http = _run_backup_tick(chart, s3=fake, datasets=datasets, exports=exports)
    assert code == 0, output
    assert "[backup] done: 4 exported, 2 unchanged, 0 skipped (protected), 0 failed" in output
    assert "FAILED" not in output
    assert output.count("SKIP-IDENTICAL") == 2
    skip_lines = [line for line in output.splitlines() if "SKIP-IDENTICAL" in line]
    assert any("SKIP-IDENTICAL ds-unchanged" in line and "manifest" in line for line in skip_lines)
    assert any("SKIP-IDENTICAL ds-meta:" in line and "object-metadata" in line for line in skip_lines)

    # API list call carried the deployment key.
    list_requests = [request for request in http.requests if request[1].endswith("/api/datasets")]
    assert list_requests and list_requests[0][2].get("X-RAG-Api-Key") == "test-rag-key"

    # 1) unchanged: no upload, no new object, manifest byte-identical.
    assert _tars(fake, "ds-unchanged") == [_k("ds-unchanged", 0)]
    assert fake.objects["ds-unchanged/.backup-manifest.json"]["body"] == unchanged_manifest_before
    assert [u for u in fake.uploads if u["key"].startswith("ds-unchanged/")] == []

    # 4) metadata fallback skip: no upload and no manifest created.
    assert _tars(fake, "ds-meta") == [_k("ds-meta", 0)]
    assert "ds-meta/.backup-manifest.json" not in fake.objects
    assert [u for u in fake.uploads if u["key"].startswith("ds-meta/")] == []

    # 2) changed: new object carries Metadata content-sha256; manifest latest = new, objects = {old, new}.
    changed_new = [key for key in _tars(fake, "ds-changed") if key != _k("ds-changed", 0)]
    assert len(changed_new) == 1 and re.match(r"^ds-changed/\d{8}-\d{6}\.tar\.gz$", changed_new[0])
    new_key = changed_new[0]
    assert fake.objects[new_key]["body"] == b_changed
    assert fake.objects[new_key]["metadata"]["content-sha256"] == _hash_of_bytes(b_changed)
    manifest = bm.parse_manifest(fake.objects["ds-changed/.backup-manifest.json"]["body"])
    assert manifest is not None
    assert manifest["latest"]["key"] == new_key
    assert manifest["latest"]["content_sha256"] == _hash_of_bytes(b_changed)
    assert manifest["latest"]["size"] == len(b_changed)
    assert manifest["latest"]["last_modified"].endswith("Z")
    assert manifest["latest"]["last_modified"] != "2026-11-29T00:00:00Z"
    assert manifest["objects"] == {
        _k("ds-changed", 0): _entry(a_changed),
        new_key: _entry(b_changed),
    }
    assert not any("ds-changed ->" in line and "baseline" in line for line in output.splitlines())

    # 3) new dataset baseline: upload + manifest with just the uploaded object.
    new_keys = _tars(fake, "ds-new")
    assert len(new_keys) == 1 and re.match(r"^ds-new/\d{8}-\d{6}\.tar\.gz$", new_keys[0])
    assert fake.objects[new_keys[0]]["body"] == c_new
    assert fake.objects[new_keys[0]]["metadata"]["content-sha256"] == _hash_of_bytes(c_new)
    manifest = bm.parse_manifest(fake.objects["ds-new/.backup-manifest.json"]["body"])
    assert manifest is not None
    assert manifest["latest"]["key"] == new_keys[0]
    assert manifest["latest"]["size"] == len(c_new)
    assert manifest["objects"] == {new_keys[0]: _entry(c_new)}
    baseline_lines = [line for line in output.splitlines() if " -> s3://" in line]
    assert any("ds-new ->" in line and "baseline" in line for line in baseline_lines)
    assert any("ds-baseline ->" in line and "baseline" in line for line in baseline_lines)

    # 6) baseline with an unrecognised prior: uploads new baseline; manifest only has the new object.
    base_keys = [key for key in _tars(fake, "ds-baseline") if key != _k("ds-baseline", 0)]
    assert len(base_keys) == 1
    assert fake.objects[base_keys[0]]["body"] == a_base_export
    assert fake.objects[base_keys[0]]["metadata"]["content-sha256"] == _hash_of_bytes(a_base_export)
    manifest = bm.parse_manifest(fake.objects["ds-baseline/.backup-manifest.json"]["body"])
    assert manifest is not None
    assert manifest["latest"]["key"] == base_keys[0]
    assert manifest["objects"] == {base_keys[0]: _entry(a_base_export)}

    # 5) metadata fallback + changed content: W1 seeded from its Metadata hash, new upload added as latest.
    md_keys = [key for key in _tars(fake, "ds-meta-diff") if key != _k("ds-meta-diff", 0)]
    assert len(md_keys) == 1
    manifest = bm.parse_manifest(fake.objects["ds-meta-diff/.backup-manifest.json"]["body"])
    assert manifest is not None
    assert manifest["latest"]["key"] == md_keys[0]
    assert manifest["latest"]["content_sha256"] == _hash_of_bytes(b_md)
    assert manifest["objects"] == {
        w1_md: _entry(a_md),
        md_keys[0]: _entry(b_md),
    }


@HELM_SKIP
@pytest.mark.parametrize("chart", CHARTS)
def test_cron_fallback_paths_corrupt_manifest_and_manifest_authority(chart):
    fake = FakeS3(page_size=2)
    exports: dict[str, bytes] = {}

    # corrupt manifest, W1 metadata hash A, export variant A -> metadata fallback SKIP; corrupt manifest untouched.
    a = make_export(dataset="ds-corrupt-same", content="A")
    _seed_backup(
        fake, "ds-corrupt-same", STAMPS[0], a, metadata={"content-sha256": _hash_of_bytes(a)}, last_modified=LM[0]
    )
    fake.add("ds-corrupt-same/.backup-manifest.json", b"{not json", last_modified=LM[0])
    exports["ds-corrupt-same"] = make_export(dataset="ds-corrupt-same", content="A", variant=True)

    # corrupt manifest, W1 metadata hash A, export B -> upload; manifest rewritten valid with W1 seeded + new.
    a2 = make_export(dataset="ds-corrupt-diff", content="A")
    _seed_backup(
        fake, "ds-corrupt-diff", STAMPS[0], a2, metadata={"content-sha256": _hash_of_bytes(a2)}, last_modified=LM[0]
    )
    fake.add("ds-corrupt-diff/.backup-manifest.json", b"<html>not a manifest</html>", last_modified=LM[0])
    b2 = make_export(dataset="ds-corrupt-diff", content="B")
    exports["ds-corrupt-diff"] = b2

    # valid manifest latest A, W1 metadata lies B; export B -> manifest is authoritative -> upload (B != A).
    a3 = make_export(dataset="ds-authoritative", content="A")
    b3 = make_export(dataset="ds-authoritative", content="B")
    w1_3 = _seed_backup(
        fake, "ds-authoritative", STAMPS[0], a3, metadata={"content-sha256": _hash_of_bytes(b3)}, last_modified=LM[0]
    )
    _seed_manifest(
        fake, "ds-authoritative", {w1_3: _entry(a3)}, latest_key=w1_3, last_modified="2026-11-29T00:00:00Z"
    )
    exports["ds-authoritative"] = b3

    # valid manifest latest A, W1 has no metadata; export variant A -> SKIP via manifest.
    a4 = make_export(dataset="ds-valid-no-meta", content="A")
    w1_4 = _seed_backup(fake, "ds-valid-no-meta", STAMPS[0], a4, last_modified=LM[0])
    _seed_manifest(
        fake, "ds-valid-no-meta", {w1_4: _entry(a4)}, latest_key=w1_4, last_modified="2026-11-29T00:00:00Z"
    )
    exports["ds-valid-no-meta"] = make_export(dataset="ds-valid-no-meta", content="A", variant=True)

    datasets = [{"name": name, "has_password": False} for name in exports]
    code, output, _ = _run_backup_tick(chart, s3=fake, datasets=datasets, exports=exports)
    assert code == 0, output
    assert "[backup] done: 2 exported, 2 unchanged, 0 skipped (protected), 0 failed" in output
    assert output.count("SKIP-IDENTICAL") == 2

    # corrupt manifest left untouched on skip; no new object.
    assert fake.objects["ds-corrupt-same/.backup-manifest.json"]["body"] == b"{not json"
    assert _tars(fake, "ds-corrupt-same") == [_k("ds-corrupt-same", 0)]

    # corrupt manifest replaced with a valid one on upload, W1 seeded from its metadata hash.
    cd_new = [key for key in _tars(fake, "ds-corrupt-diff") if key != _k("ds-corrupt-diff", 0)]
    assert len(cd_new) == 1
    manifest = bm.parse_manifest(fake.objects["ds-corrupt-diff/.backup-manifest.json"]["body"])
    assert manifest is not None and manifest["latest"]["key"] == cd_new[0]
    assert manifest["objects"] == {
        _k("ds-corrupt-diff", 0): _entry(a2),
        cd_new[0]: _entry(b2),
    }

    # manifest.latest wins over a lying W1 Metadata hash.
    au_new = [key for key in _tars(fake, "ds-authoritative") if key != _k("ds-authoritative", 0)]
    assert len(au_new) == 1
    assert fake.objects[au_new[0]]["metadata"]["content-sha256"] == _hash_of_bytes(b3)
    manifest = bm.parse_manifest(fake.objects["ds-authoritative/.backup-manifest.json"]["body"])
    assert manifest is not None
    assert manifest["latest"]["key"] == au_new[0] and manifest["latest"]["content_sha256"] == _hash_of_bytes(b3)
    assert manifest["objects"][_k("ds-authoritative", 0)] == _entry(a3)

    # valid manifest SKIP: nothing uploaded, manifest still names W1.
    assert _tars(fake, "ds-valid-no-meta") == [_k("ds-valid-no-meta", 0)]
    manifest = bm.parse_manifest(fake.objects["ds-valid-no-meta/.backup-manifest.json"]["body"])
    assert manifest is not None and manifest["latest"]["key"] == _k("ds-valid-no-meta", 0)


@HELM_SKIP
@pytest.mark.parametrize("chart", CHARTS)
def test_cron_unchanged_dataset_survives_retention(chart):
    """Keep-first + retention reconciliation: the only remaining object of an
    unchanged dataset is its FIRST object, and it is protected as the newest
    present object even when older than retentionDays."""
    fake = FakeS3(page_size=2)
    now = datetime.now(UTC)
    a = make_export(dataset="kept-forever", content="A")
    w1 = _seed_backup(
        fake,
        "kept-forever",
        STAMPS[0],
        a,
        metadata={"content-sha256": _hash_of_bytes(a)},
        last_modified=now - timedelta(days=60),
    )
    manifest_raw = _seed_manifest(
        fake, "kept-forever", {w1: _entry(a)}, latest_key=w1, last_modified="2026-11-29T00:00:00Z"
    )
    fake.objects["kept-forever/.backup-manifest.json"]["last_modified"] = now - timedelta(days=60)
    _seed_backup(
        fake, "other-old", STAMPS[0], make_export(dataset="other-old", content="Z"), last_modified=now - timedelta(days=60)
    )
    exports = {"kept-forever": make_export(dataset="kept-forever", content="A", variant=True)}
    datasets = [{"name": "kept-forever", "has_password": False}]
    code, output, _ = _run_backup_tick(chart, s3=fake, datasets=datasets, exports=exports, retention_days=7)
    assert code == 0, output
    assert "SKIP-IDENTICAL kept-forever" in output
    assert "[backup] done: 0 exported, 1 unchanged, 0 skipped (protected), 0 failed" in output
    assert "pruned 0 object(s) older than 7d" in output
    assert "protected 2 newest backup(s)" in output
    assert "kept-forever/20261129-000005.tar.gz" in fake.objects
    assert "other-old/20261129-000005.tar.gz" in fake.objects
    assert fake.objects["kept-forever/.backup-manifest.json"]["body"] == manifest_raw
    assert fake.deletes == []
    assert _tars(fake, "kept-forever") == ["kept-forever/20261129-000005.tar.gz"]


@HELM_SKIP
@pytest.mark.parametrize("chart", CHARTS)
def test_cron_retention_prunes_old_but_protects_newest_manifest_and_non_tar(chart):
    fake = FakeS3(page_size=2)
    now = datetime.now(UTC)

    def lm(days: float) -> datetime:
        return now - timedelta(days=days)

    # old-only: one old backup + old manifest -> both survive.
    fake.add("old-only/20260101-000000.tar.gz", b"old-only-body", last_modified=lm(60))
    fake.add("old-only/.backup-manifest.json", b"{}", last_modified=lm(90))
    # stale-multi: three old backups -> two oldest pruned, newest protected; manifest + notes never pruned.
    fake.add("stale-multi/20260101-000000.tar.gz", b"sm1", last_modified=lm(60))
    fake.add("stale-multi/20260201-000000.tar.gz", b"sm2", last_modified=lm(30))
    fake.add("stale-multi/20260301-000000.tar.gz", b"sm3", last_modified=lm(10))
    fake.add("stale-multi/.backup-manifest.json", b"{}", last_modified=lm(60))
    fake.add("stale-multi/notes.txt", b"notes", last_modified=lm(60))
    # skew: newest by key (0301) is not newest by LastModified (0201) -> union protects both; 0101 pruned.
    fake.add("skew/20260101-000000.tar.gz", b"sk1", last_modified=lm(60))
    fake.add("skew/20260201-000000.tar.gz", b"sk2", last_modified=lm(20))
    fake.add("skew/20260301-000000.tar.gz", b"sk3", last_modified=lm(40))
    # fresh + root-level stray (outside any dataset directory).
    fake.add("fresh/20261216-000000.tar.gz", b"fresh", last_modified=lm(1))
    fake.add("stray.tar.gz", b"stray", last_modified=lm(60))

    code, output, _ = _run_backup_tick(chart, s3=fake, datasets=[], exports={}, retention_days=7)
    assert code == 0, output
    expected_deleted = {
        "stale-multi/20260101-000000.tar.gz",
        "stale-multi/20260201-000000.tar.gz",
        "skew/20260101-000000.tar.gz",
    }
    deleted_flat = [key for call in fake.deletes for key in call["keys"]]
    assert set(deleted_flat) == expected_deleted
    assert "pruned 3 object(s) older than 7d" in output
    assert "protected 5 newest backup(s)" in output  # old-only 1, stale-multi 1, skew 2, fresh 1
    assert "[backup] done: 0 exported, 0 unchanged, 0 skipped (protected), 0 failed" in output
    for key in (
        "old-only/20260101-000000.tar.gz",
        "old-only/.backup-manifest.json",
        "stale-multi/20260301-000000.tar.gz",
        "stale-multi/.backup-manifest.json",
        "stale-multi/notes.txt",
        "skew/20260201-000000.tar.gz",
        "skew/20260301-000000.tar.gz",
        "fresh/20261216-000000.tar.gz",
        "stray.tar.gz",
    ):
        assert key in fake.objects, f"{key} should have survived retention"
    for key in expected_deleted:
        assert key not in fake.objects

    # retentionDays=0 -> no retention block at all, old objects stay.
    fake2 = FakeS3()
    fake2.add("stale-multi/20260101-000000.tar.gz", b"sm1", last_modified=lm(60))
    code2, output2, _ = _run_backup_tick(chart, s3=fake2, datasets=[], exports={}, retention_days=0)
    assert code2 == 0
    assert "retention:" not in output2
    assert fake2.deletes == []
    assert "stale-multi/20260101-000000.tar.gz" in fake2.objects


@HELM_SKIP
@pytest.mark.parametrize("chart", CHARTS)
def test_cron_failures_still_exit_1_and_other_datasets_continue(chart):
    fake = FakeS3(page_size=2)
    c_export = make_export(dataset="bad-manifest", content="C")
    fake.put_failures.add("bad-manifest/.backup-manifest.json")
    ok_export = make_export(dataset="ok", content="A")
    datasets = [
        {"name": "bad-export", "has_password": False},
        {"name": "bad-hash", "has_password": False},
        {"name": "bad-manifest", "has_password": False},
        {"name": "ok", "has_password": False},
    ]
    exports: dict[str, Any] = {
        "bad-export": RuntimeError("export endpoint exploded"),
        "bad-hash": b"this is not a tar.gz",
        "bad-manifest": c_export,
        "ok": ok_export,
    }
    code, output, _ = _run_backup_tick(chart, s3=fake, datasets=datasets, exports=exports)
    assert code == 1, "any failed dataset must still fail the tick"
    assert "[backup] done: 1 exported, 0 unchanged, 0 skipped (protected), 3 failed" in output
    assert "[backup] FAILED bad-export: export endpoint exploded" in output
    assert "[backup] FAILED bad-hash:" in output
    failed_manifest_lines = [line for line in output.splitlines() if "FAILED bad-manifest" in line]
    assert len(failed_manifest_lines) == 1
    assert "uploaded bad-manifest/" in failed_manifest_lines[0] and "manifest update failed" in failed_manifest_lines[0]

    assert _tars(fake, "bad-export") == [] and "bad-export/.backup-manifest.json" not in fake.objects
    assert _tars(fake, "bad-hash") == [] and "bad-hash/.backup-manifest.json" not in fake.objects
    bad_manifest_keys = [key for key in fake.objects if key.startswith("bad-manifest/")]
    assert len(bad_manifest_keys) == 1 and bad_manifest_keys[0].endswith(".tar.gz")
    assert "bad-manifest/.backup-manifest.json" not in fake.objects
    # later dataset still processed
    ok_tars = _tars(fake, "ok")
    assert len(ok_tars) == 1
    assert fake.objects[ok_tars[0]]["metadata"]["content-sha256"] == _hash_of_bytes(ok_export)
    manifest = bm.parse_manifest(fake.objects["ok/.backup-manifest.json"]["body"])
    assert manifest is not None
    assert manifest["latest"]["key"] == ok_tars[0] and manifest["latest"]["size"] == len(ok_export)
    assert manifest["objects"] == {ok_tars[0]: _entry(ok_export)}


@HELM_SKIP
@pytest.mark.parametrize("chart", CHARTS)
def test_cron_protected_dataset_without_key_is_skipped(chart):
    if os.path.exists("/etc/rag/dataset-passwords/secret-ds"):
        pytest.skip("test host unexpectedly has a dataset password file")
    fake = FakeS3()
    plain = make_export(dataset="plain", content="A")
    datasets = [
        {"name": "secret-ds", "has_password": True},
        {"name": "plain", "has_password": False},
    ]
    code, output, http = _run_backup_tick(chart, s3=fake, datasets=datasets, exports={"plain": plain})
    assert code == 0, output
    assert "SKIP-PROTECTED secret-ds" in output
    assert "[backup] done: 1 exported, 0 unchanged, 1 skipped (protected), 0 failed" in output
    export_urls = [url for _method, url, _headers in http.requests if url.endswith("/export")]
    assert all("secret-ds" not in url for url in export_urls)
    assert any("plain/export" in url for url in export_urls)
    assert "secret-ds/.backup-manifest.json" not in fake.objects
    plain_tars = _tars(fake, "plain")
    assert len(plain_tars) == 1
    assert fake.objects[plain_tars[0]]["metadata"]["content-sha256"] == _hash_of_bytes(plain)
    assert "plain/.backup-manifest.json" in fake.objects
