"""Audit 2026-12-21 (fix-api zone): auth/query-string/error-hygiene regressions.

Covers the MultimodalRAG audit findings owned by the API implementer:

  * Critical 1 (sec-code #1): api_serve_file anonymous access matrix across
    deployment shapes (registry env, access store, admin overlay, OIDC,
    trust-proxy, single RAG_API_KEY, unconfigured).  A password is proof
    only for a dataset that is FRESHLY confirmed password-protected; a
    valid media token stays sufficient for its own file; the peer-keyed
    unlock cache never satisfies an anonymous media request on a
    key-configured deployment.
  * Critical 2 (sec-code #2): the deployment admin key is never embedded in
    / (any mode), and the documented RAG_SSO_GATE semantics stay intact.
  * Medium sec-code #8: query-string dataset passwords are no longer
    accepted by non-media routes; the SPA sends headers only; the uvicorn
    access-log filter drops query strings.
  * Low sec-code #10: upload / staging / import 500s return a generic
    message + request id and never echo raw exception text.
  * Perf M5: upload writes / staging stats run off the event loop.
  * REST update_dataset PATCH translates ValueError/TypeError into 400.
  * Consolidation REST honours the MEMORY_DATASET fallback (MCP parity).

Run::

    pytest tests/security/test_audit_2026_12_21_api_auth.py -q
"""

import asyncio
import logging
import os
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import multimodal_rag.api_server as api
from multimodal_rag.utils import clients_registry as cr

TOKEN_SECRET = "audit-2026-12-21-media-token-secret-0123456789"  # secret-scan:allow (fake unit-test fixture)


# ---------------------------------------------------------------------------
# Fixtures / doubles
# ---------------------------------------------------------------------------


class _FakeDM:
    """Minimal DatasetManager surface used by the media/export/upload routes."""

    def __init__(self, root: Path, *, cached_pw: bool = False, fresh_pw: bool | None = None, password: str = "pw"):
        self._root = root
        self._cached_pw = cached_pw
        self._fresh_pw = cached_pw if fresh_pw is None else fresh_pw
        self._password = password
        self.add_file_error: Exception | None = None
        self.get_dataset_error: Exception | None = None
        self.update_error: Exception | None = None
        self.prepare_import_error: Exception | None = None
        self.updated: list[tuple[str, dict]] = []

    def _dataset_dir(self, name: str) -> Path:
        return self._root / name

    def has_password(self, name: str) -> bool:
        return self._cached_pw

    def has_password_fresh(self, name: str) -> bool:
        return self._fresh_pw

    def verify_password(self, name: str, password: str) -> bool:
        return password == self._password

    def get_dataset(self, name: str, sync_count: bool = True) -> dict:
        if self.get_dataset_error is not None:
            raise self.get_dataset_error
        return {"name": name, "has_password": self._fresh_pw}

    def list_datasets(self, *a, **k) -> list:
        return [{"name": "dsA", "has_password": self._fresh_pw}]

    def add_file(self, name: str, path: str, filename: str | None = None) -> dict:
        if self.add_file_error is not None:
            raise self.add_file_error
        return {"chunks": 1}

    def update_dataset(self, name: str, body: dict) -> None:
        if self.update_error is not None:
            raise self.update_error
        self.updated.append((name, body))

    def prepare_import(self, *a, **k) -> dict:
        if self.prepare_import_error is not None:
            raise self.prepare_import_error
        return {"dataset": "dsA", "mode": "re-embed-files", "file_count": 1, "document_rows": 0, "had_password": False}


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch, tmp_path):
    for var in (
        "RAG_API_KEY",
        "RAG_API_KEY_CLIENTS",
        "RAG_DATASET_ACLS",
        "RAG_ACCESS_STORE",
        "RAG_ACCESS_ADMIN_FILE",
        "RAG_TRUST_PROXY_IDENTITY",
        "RAG_ENFORCING_PROXY_SIGNAL",
        "OIDC_ENABLED",
        "OIDC_ISSUER",
        "RAG_SSO_GATE",
        "MEMORY_DATASET",
        "RAG_MCP_SHARED_UNLOCK",
        "RAG_STM_MAX_PER_IDENTITY",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(api, "_RAG_API_KEY", "")
    monkeypatch.setattr(api, "_TRUST_PROXY_IDENTITY", False)
    monkeypatch.setenv("DATA_PATH", str(tmp_path))
    api._UNLOCK_CACHE.clear()
    api._pw_fail_buckets.clear()
    yield
    api._UNLOCK_CACHE.clear()
    api._pw_fail_buckets.clear()


@pytest.fixture()
def media_env(monkeypatch, tmp_path):
    """Real FastAPI app + fake manager; dsA/dsB each hold img.jpg."""
    from fastapi.testclient import TestClient

    root = tmp_path / "datasets"
    for ds in ("dsA", "dsB"):
        files = root / ds / "files"
        files.mkdir(parents=True)
        (files / "img.jpg").write_bytes(b"\xff\xd8\xff\xe0jpegdata")
    dm = _FakeDM(root)

    async def _fake_manager():
        return dm

    monkeypatch.setattr(api, "get_manager_async", _fake_manager)
    monkeypatch.setattr(api, "_MEDIA_TOKEN_SECRET", TOKEN_SECRET)
    monkeypatch.setattr(api, "_MEDIA_TOKEN_TTL", 3600)
    client = TestClient(api.app)
    return client, dm, root


def _warm_unlock(name: str, cid: str = "testclient", password: str = "pw") -> None:
    api._UNLOCK_CACHE[(name, cid)] = (time.monotonic() + 300, password)


# ===========================================================================
# Critical 1 — api_serve_file authorization matrix
# ===========================================================================


@pytest.mark.parametrize(
    "shape",
    [
        "registry_env",
        "access_store",
        "admin_overlay",
        "oidc",
        "trust_proxy",
        "single_rag_api_key",
    ],
)
def test_anonymous_passwordless_media_refused_on_key_configured_shapes(media_env, monkeypatch, shape):
    """Anonymous fetch of a passwordless dataset is refused on EVERY
    key-configured shape — with no password AND with a password string.
    The password string is NOT a credential for a passwordless dataset."""
    client, _dm, _root = media_env
    if shape == "registry_env":
        monkeypatch.setenv(cr.CLIENTS_ENV, "alice:alice-key")
        monkeypatch.setenv(cr.ACLS_ENV, "alice:dsA")
    elif shape == "access_store":
        monkeypatch.setenv("RAG_ACCESS_STORE", "1")
    elif shape == "admin_overlay":
        monkeypatch.setenv("RAG_ACCESS_ADMIN_FILE", "1")
    elif shape == "oidc":
        monkeypatch.setenv("OIDC_ENABLED", "1")
        monkeypatch.setenv("OIDC_ISSUER", "https://issuer.example")
    elif shape == "trust_proxy":
        monkeypatch.setenv("RAG_TRUST_PROXY_IDENTITY", "1")
    elif shape == "single_rag_api_key":
        monkeypatch.setattr(api, "_RAG_API_KEY", "deploy-key")
    # Sanity: the shape really engages the auth gate.
    assert cr.registry_configured() or api._RAG_API_KEY
    r = client.get("/api/datasets/dsA/files/img.jpg")
    assert r.status_code == 403, (shape, r.status_code)
    assert b"jpegdata" not in r.content
    # Any ?password=x on a passwordless dataset is rejected too (the audit
    # reproduction: the string used to satisfy the "credential supplied" test).
    r = client.get("/api/datasets/dsA/files/img.jpg?password=anything")
    assert r.status_code == 403, (shape, r.status_code)
    assert b"jpegdata" not in r.content
    # Even a warm peer-keyed unlock cache must not admit an anonymous caller.
    _warm_unlock("dsA")
    r = client.get("/api/datasets/dsA/files/img.jpg")
    assert r.status_code == 403, (shape, r.status_code)
    r = client.get("/api/datasets/dsA/files/img.jpg?password=anything")
    assert r.status_code == 403, (shape, r.status_code)


def test_unconfigured_deployment_legacy_media_flow_unchanged(media_env):
    """No registry and no RAG_API_KEY: the ratified D20 legacy flow keeps
    serving credential-less fetches of passwordless datasets."""
    client, _dm, _root = media_env
    assert not cr.registry_configured() and not api._RAG_API_KEY
    r = client.get("/api/datasets/dsA/files/img.jpg")
    assert r.status_code == 200 and r.content.startswith(b"\xff\xd8\xff")


def test_single_key_valid_deployment_key_still_reads_passwordless_media(media_env, monkeypatch):
    """A valid deployment key presented on the request IS an authenticated
    caller on a single-key deployment (the middleware binds no registry
    identity there; the handler must not treat key-holders as anonymous)."""
    client, _dm, _root = media_env
    monkeypatch.setattr(api, "_RAG_API_KEY", "deploy-key")
    for hdr in ("X-RAG-Api-Key", "X-API-Key", "Authorization"):
        val = "Bearer deploy-key" if hdr == "Authorization" else "deploy-key"
        r = client.get("/api/datasets/dsA/files/img.jpg", headers={hdr: val})
        assert r.status_code == 200, (hdr, r.status_code)
    # A wrong key is still anonymous -> refused.
    r = client.get("/api/datasets/dsA/files/img.jpg", headers={"X-RAG-Api-Key": "wrong"})
    assert r.status_code == 403


def test_registry_identity_acl_still_runs_before_token_and_password(media_env, monkeypatch):
    """D15/D16 ACL: a bound registry identity outside the dataset world is
    403 even when it presents a valid media token or a password."""
    client, _dm, _root = media_env
    monkeypatch.setenv(cr.CLIENTS_ENV, "alice:alice-key;bob:bob-key")
    monkeypatch.setenv(cr.ACLS_ENV, "alice:dsA;bob:dsB")
    token = api._sign_media_token("dsA", "*")
    r = client.get("/api/datasets/dsA/files/img.jpg", params={"token": token}, headers={"X-API-Key": "bob-key"})
    assert r.status_code == 403
    r = client.get("/api/datasets/dsA/files/img.jpg?password=anything", headers={"X-API-Key": "bob-key"})
    assert r.status_code == 403
    # The allowed key reads the same file.
    r = client.get("/api/datasets/dsA/files/img.jpg", headers={"X-API-Key": "alice-key"})
    assert r.status_code == 200


def test_valid_media_token_authorizes_its_own_file_anonymously(media_env, monkeypatch):
    """A signed media token stays a sufficient anonymous credential for its
    specific file (the supported <img> flow), and only for that file."""
    client, _dm, _root = media_env
    monkeypatch.setattr(api, "_RAG_API_KEY", "deploy-key")
    good = api._sign_media_token("dsA", "img.jpg")
    r = client.get("/api/datasets/dsA/files/img.jpg", params={"token": good})
    assert r.status_code == 200 and r.content.startswith(b"\xff\xd8\xff")
    # Dataset-scoped token (what POST /media-token mints) works for the dataset.
    star = api._sign_media_token("dsA", "*")
    assert client.get("/api/datasets/dsA/files/img.jpg", params={"token": star}).status_code == 200
    assert client.get("/api/datasets/dsB/files/img.jpg", params={"token": star}).status_code == 403
    # A forged/foreign token is refused even if a password is also present.
    bad = api._sign_media_token("dsB", "img.jpg")
    assert client.get("/api/datasets/dsA/files/img.jpg", params={"token": bad}).status_code == 403
    assert client.get("/api/datasets/dsA/files/img.jpg?token=" + bad + "&password=pw").status_code == 403


def test_protected_dataset_anonymous_password_proof_and_no_cache_shortcut(media_env, monkeypatch):
    """A supplied password counts ONLY when the dataset is freshly confirmed
    protected AND verification succeeds; the peer-keyed unlock cache never
    grants an anonymous caller access."""
    client, dm, _root = media_env
    monkeypatch.setattr(api, "_RAG_API_KEY", "deploy-key")
    dm._cached_pw = False  # stale negative in the 30s TTL cache
    dm._fresh_pw = True  # the dataset is in fact protected now
    dm._password = "right-pw"
    # No password -> 403, even with a warm unlock entry for this peer.
    _warm_unlock("dsA", password="right-pw")
    r = client.get("/api/datasets/dsA/files/img.jpg")
    assert r.status_code == 403
    # Wrong password -> 403 (it is verified, not accepted on presence).
    r = client.get("/api/datasets/dsA/files/img.jpg?password=wrong")
    assert r.status_code == 403
    # Correct password -> 200.
    r = client.get("/api/datasets/dsA/files/img.jpg?password=right-pw")
    assert r.status_code == 200 and r.content.startswith(b"\xff\xd8\xff")
    # The X-Dataset-Password header is the same proof.
    r = client.get("/api/datasets/dsA/files/img.jpg", headers={"X-Dataset-Password": "right-pw"})
    assert r.status_code == 200


def test_fresh_password_check_governs_the_ordinary_password_gate(media_env, monkeypatch):
    """Audit sec-code #9: _require_dataset_password uses has_password_fresh,
    so a stale TTL-cached negative cannot skip verification on the legacy
    (unconfigured) flow either."""
    client, dm, _root = media_env
    assert not cr.registry_configured() and not api._RAG_API_KEY
    dm._cached_pw = False  # stale cache says "passwordless"
    dm._fresh_pw = True  # but the dataset is now protected
    dm._password = "right-pw"
    r = client.get("/api/datasets/dsA/files/img.jpg")
    assert r.status_code == 401, "stale has_password cache must not skip the gate"
    api._UNLOCK_CACHE.clear()
    r = client.get("/api/datasets/dsA/files/img.jpg?password=wrong")
    assert r.status_code == 403
    api._UNLOCK_CACHE.clear()
    r = client.get("/api/datasets/dsA/files/img.jpg?password=right-pw")
    assert r.status_code == 200


def test_dataset_has_password_helper_prefers_fresh():
    dm = _FakeDM(Path("/tmp/nonexistent-audit"), cached_pw=False, fresh_pw=True)
    assert asyncio.run(api._dataset_has_password(dm, "dsA")) is True
    dm2 = _FakeDM(Path("/tmp/nonexistent-audit"), cached_pw=True, fresh_pw=False)
    assert asyncio.run(api._dataset_has_password(dm2, "dsA")) is False


# ===========================================================================
# Critical 2 — no admin-key embedding; SSO gate semantics preserved
# ===========================================================================


@pytest.mark.parametrize("mode", ["legacy_single_key", "registry", "valid_key_header"])
def test_index_never_embeds_the_deployment_key(monkeypatch, mode):
    from fastapi.testclient import TestClient

    monkeypatch.setattr(api, "_RAG_API_KEY", "deployment-admin-key")
    headers = {}
    if mode == "registry":
        monkeypatch.setenv(cr.CLIENTS_ENV, "alice:alice-key")
    elif mode == "valid_key_header":
        headers = {"X-RAG-Api-Key": "deployment-admin-key"}
    client = TestClient(api.app)
    for path in ("/", "/manage"):
        r = client.get(path, headers=headers)
        assert r.status_code == 200, (mode, path, r.status_code)
        assert 'meta name="rag-api-key"' not in r.text, (mode, path)
        assert "deployment-admin-key" not in r.text, (mode, path)
    # The access page never carried it either.
    r = client.get("/access")
    assert "deployment-admin-key" not in r.text


def test_sso_gate_invalid_credential_gets_signed_out_page_without_secret(monkeypatch):
    """RAG_SSO_GATE stays a sign-in REQUIREMENT, not a resolution: any
    presented credential still gets the page — but the page carries no key,
    so an invalid credential only ever lands on the signed-out view."""
    from fastapi.testclient import TestClient

    monkeypatch.setattr(api, "_RAG_API_KEY", "deployment-admin-key")
    monkeypatch.setenv("RAG_SSO_GATE", "1")
    client = TestClient(api.app)
    anon = client.get("/")
    assert anon.status_code == 401 and "Sign in required" in anon.text
    invalid = client.get("/", headers={"X-API-Key": "x"})
    assert invalid.status_code == 200, "documented gate semantics: credential-presence gate"
    assert 'meta name="rag-api-key"' not in invalid.text
    assert "deployment-admin-key" not in invalid.text


def test_spa_template_has_no_embedded_key_or_query_password():
    html = (Path(api.__file__).parent / "templates" / "index.html").read_text(encoding="utf-8")
    assert 'meta[name="rag-api-key"]' not in html
    assert "RAG_API_KEY =" not in html
    assert "?password=" not in html and "&password=" not in html
    # Password still travels via the header for the download routes.
    assert "X-Dataset-Password" in html
    # Media tokens are minted for every dataset (not only protected ones),
    # so passwordless <img> loads keep working on key-configured deployments.
    assert "function ensureMediaToken" in html
    assert "if (!datasetPasswords[name]) return" not in html


# ===========================================================================
# Medium sec-code #8 — query-string passwords removed / access-log redaction
# ===========================================================================


def test_export_and_download_ignore_query_password_and_accept_header(monkeypatch):
    from fastapi.testclient import TestClient

    root = Path(os.environ["DATA_PATH"]) / "datasets"
    dm = _FakeDM(root, cached_pw=True, fresh_pw=True, password="pw")
    dm.get_dataset_error = FileNotFoundError("dataset gone after auth")

    async def _fake_manager():
        return dm

    monkeypatch.setattr(api, "get_manager_async", _fake_manager)
    monkeypatch.setattr(api, "_RAG_API_KEY", "deploy-key")
    client = TestClient(api.app)
    hdr = {"X-RAG-Api-Key": "deploy-key"}
    for path in ("/api/datasets/dsA/export", "/api/datasets/dsA/documents/download"):
        # Query password is NOT accepted: the protected dataset answers 401.
        api._UNLOCK_CACHE.clear()
        r = client.get(path + "?password=pw", headers=hdr)
        assert r.status_code == 401, (path, r.status_code, r.text[:120])
        # The header IS accepted (auth passes; our fake then 404s on get_dataset).
        api._UNLOCK_CACHE.clear()
        r = client.get(path, headers={**hdr, "X-Dataset-Password": "pw"})
        assert r.status_code == 404, (path, r.status_code, r.text[:120])


def test_media_token_endpoint_ignores_query_password(monkeypatch):
    from fastapi.testclient import TestClient

    root = Path(os.environ["DATA_PATH"]) / "datasets"
    dm = _FakeDM(root, cached_pw=True, fresh_pw=True, password="pw")

    async def _fake_manager():
        return dm

    monkeypatch.setattr(api, "get_manager_async", _fake_manager)
    monkeypatch.setattr(api, "_RAG_API_KEY", "deploy-key")
    monkeypatch.setattr(api, "_MEDIA_TOKEN_SECRET", TOKEN_SECRET)
    client = TestClient(api.app)
    hdr = {"X-RAG-Api-Key": "deploy-key"}
    r = client.post("/api/datasets/dsA/media-token?password=pw", headers=hdr)
    assert r.status_code == 401
    r = client.post("/api/datasets/dsA/media-token", headers={**hdr, "X-Dataset-Password": "pw"})
    assert r.status_code == 200 and r.json()["token"]


def test_uvicorn_access_log_filter_strips_query_strings():
    record = logging.LogRecord(
        name="uvicorn.access",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="%s - \"%s %s HTTP/%s\" %s",
        args=("1.2.3.4", "GET", "/api/datasets/dsA/files/img.jpg?token=SECRET&password=PW", "1.1", 200),
        exc_info=None,
    )
    assert api._QueryRedactingFilter().filter(record) is True
    assert record.args[2] == "/api/datasets/dsA/files/img.jpg"
    assert "SECRET" not in repr(record.args) and "PW" not in repr(record.args)
    # A query-less record is untouched.
    record2 = logging.LogRecord(
        name="uvicorn.access",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="%s - \"%s %s HTTP/%s\" %s",
        args=("1.2.3.4", "GET", "/healthz", "1.1", 200),
        exc_info=None,
    )
    assert api._QueryRedactingFilter().filter(record2) is True
    assert record2.args[2] == "/healthz"
    # The log_config passed to uvicorn.run wires the filter onto the access handler.
    cfg = api._uvicorn_log_config()
    assert cfg["handlers"]["access"]["filters"] == ["redact_query"]
    assert cfg["filters"]["redact_query"]["()"].endswith("_QueryRedactingFilter")


# ===========================================================================
# Low sec-code #10 — generic errors + request id (no raw exception text)
# ===========================================================================


def test_staging_failure_returns_generic_message_with_request_id(monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setattr(api, "_RAG_API_KEY", "deploy-key")
    monkeypatch.setattr(api, "_STAGING_SWEEP_RATE", 0)

    async def _boom(file, dest, max_bytes=0):
        raise RuntimeError("secret /mnt/nfs/private/path upstream details")

    monkeypatch.setattr(api, "_stream_upload", _boom)
    client = TestClient(api.app, raise_server_exceptions=False)
    r = client.post(
        "/api/staging",
        files={"file": ("x.jpg", b"data", "image/jpeg")},
        headers={"X-RAG-Api-Key": "deploy-key"},
    )
    assert r.status_code == 500
    detail = r.json()["detail"]
    assert "request_id=" in detail
    assert "secret" not in detail and "/mnt/nfs" not in detail


def test_upload_failure_returns_generic_message_with_request_id(monkeypatch):
    from fastapi.testclient import TestClient

    root = Path(os.environ["DATA_PATH"]) / "datasets"
    dm = _FakeDM(root)
    dm.add_file_error = RuntimeError("secret /mnt/nfs/private/path upstream details")

    async def _fake_manager():
        return dm

    monkeypatch.setattr(api, "get_manager_async", _fake_manager)
    monkeypatch.setattr(api, "_RAG_API_KEY", "deploy-key")
    client = TestClient(api.app, raise_server_exceptions=False)
    r = client.post(
        "/api/datasets/dsA/files",
        files={"file": ("a.txt", b"hello", "text/plain")},
        headers={"X-RAG-Api-Key": "deploy-key"},
    )
    assert r.status_code == 500
    detail = r.json()["detail"]
    assert "request_id=" in detail
    assert "secret" not in detail and "/mnt/nfs" not in detail


def test_upload_file_not_found_does_not_leak_path(monkeypatch):
    from fastapi.testclient import TestClient

    root = Path(os.environ["DATA_PATH"]) / "datasets"
    dm = _FakeDM(root)
    dm.add_file_error = FileNotFoundError("/mnt/nfs/private/staging/tmp-123")

    async def _fake_manager():
        return dm

    monkeypatch.setattr(api, "get_manager_async", _fake_manager)
    monkeypatch.setattr(api, "_RAG_API_KEY", "deploy-key")
    client = TestClient(api.app, raise_server_exceptions=False)
    r = client.post(
        "/api/datasets/dsA/files",
        files={"file": ("a.txt", b"hello", "text/plain")},
        headers={"X-RAG-Api-Key": "deploy-key"},
    )
    assert r.status_code == 404
    detail = r.json()["detail"]
    assert "request_id=" in detail
    assert "/mnt/nfs" not in detail


def test_import_errors_keep_caller_contracts_and_hide_internal_paths(monkeypatch):
    from fastapi.testclient import TestClient

    root = Path(os.environ["DATA_PATH"]) / "datasets"
    dm = _FakeDM(root)

    async def _fake_manager():
        return dm

    monkeypatch.setattr(api, "get_manager_async", _fake_manager)
    monkeypatch.setattr(api, "_RAG_API_KEY", "deploy-key")
    monkeypatch.setattr(api, "_STAGING_SWEEP_RATE", 0)
    client = TestClient(api.app, raise_server_exceptions=False)
    hdr = {"X-RAG-Api-Key": "deploy-key"}

    def _post():
        return client.post(
            "/api/admin/datasets/import",
            files={"file": ("backup.tar.gz", b"not-a-real-tar", "application/gzip")},
            headers=hdr,
        )

    # 409 FileExistsError keeps its actionable "already exists" contract.
    dm.prepare_import_error = FileExistsError("Dataset 'dsA' already exists; pass overwrite=true to replace it.")
    r = _post()
    assert r.status_code == 409 and "already exists" in r.json()["detail"]
    # 400 ValueError keeps the caller-facing archive-validation message.
    dm.prepare_import_error = ValueError("Backup archive has no meta.json — not a dataset export")
    r = _post()
    assert r.status_code == 400 and "no meta.json" in r.json()["detail"]
    # 404 FileNotFoundError is generic and hides the internal path.
    dm.prepare_import_error = FileNotFoundError("/mnt/nfs/private/staging/tmp-456")
    r = _post()
    assert r.status_code == 404
    assert "request_id=" in r.json()["detail"] and "/mnt/nfs" not in r.json()["detail"]
    # 500 RuntimeError is generic + request id, never the raw exception text.
    dm.prepare_import_error = RuntimeError("secret /mnt/nfs/private/path upstream details")
    r = _post()
    assert r.status_code == 500
    detail = r.json()["detail"]
    assert "request_id=" in detail and "secret" not in detail and "/mnt/nfs" not in detail


# ===========================================================================
# Perf M5 — offload blocking writes / stats
# ===========================================================================


def test_stream_upload_writes_off_the_event_loop():
    class _FakeUpload:
        def __init__(self, chunks):
            self._chunks = iter(chunks)

        async def read(self, n: int) -> bytes:
            return next(self._chunks, b"")

    class _Dest:
        def __init__(self):
            self.threads: list[int] = []
            self.data = bytearray()

        def write(self, chunk: bytes) -> int:
            self.threads.append(threading.get_ident())
            self.data.extend(chunk)
            return len(chunk)

    async def _run():
        loop_tid = threading.get_ident()
        dest = _Dest()
        total = await api._stream_upload(_FakeUpload([b"a" * 10, b"b" * 5]), dest)
        return loop_tid, dest, total

    loop_tid, dest, total = asyncio.run(_run())
    assert total == 15 and bytes(dest.data) == b"a" * 10 + b"b" * 5
    assert dest.threads and all(tid != loop_tid for tid in dest.threads), "writes ran on the event loop"


def test_staging_upload_end_to_end_size_bytes(monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setattr(api, "_RAG_API_KEY", "deploy-key")
    monkeypatch.setattr(api, "_STAGING_SWEEP_RATE", 0)
    # Skip PIL/ffmpeg preprocessing: return the staged path unchanged.
    monkeypatch.setattr(api, "_preprocess_staged_file", lambda dest: dest)
    client = TestClient(api.app)
    payload = b"\xff\xd8\xff\xe0" + b"x" * 1024
    r = client.post(
        "/api/staging",
        files={"file": ("pic.jpg", payload, "image/jpeg")},
        headers={"X-RAG-Api-Key": "deploy-key"},
    )
    assert r.status_code == 200, r.text
    assert r.json()["size_bytes"] == len(payload)


# ===========================================================================
# REST PATCH contract + consolidation MEMORY_DATASET fallback
# ===========================================================================


def test_patch_update_dataset_translates_value_error_and_type_error_to_400(monkeypatch):
    from fastapi.testclient import TestClient

    root = Path(os.environ["DATA_PATH"]) / "datasets"
    dm = _FakeDM(root)
    dm.update_error = ValueError("Unknown PATCH field(s): contextul. Allowed: description, chunk, ...")

    async def _fake_manager():
        return dm

    monkeypatch.setattr(api, "get_manager_async", _fake_manager)
    monkeypatch.setattr(api, "_RAG_API_KEY", "deploy-key")
    client = TestClient(api.app)
    hdr = {"X-RAG-Api-Key": "deploy-key"}
    r = client.patch("/api/datasets/dsA", json={"contextul": True}, headers=hdr)
    assert r.status_code == 400
    assert "Unknown PATCH field" in r.json()["detail"]
    dm.update_error = TypeError("chunk overrides must be an object")
    r = client.patch("/api/datasets/dsA", json={"chunk": []}, headers=hdr)
    assert r.status_code == 400 and "chunk overrides" in r.json()["detail"]
    dm.update_error = None
    r = client.patch("/api/datasets/dsA", json={"description": "ok"}, headers=hdr)
    assert r.status_code == 200 and dm.updated[-1] == ("dsA", {"description": "ok"})


def test_require_memory_dataset_uses_memory_dataset_env_fallback(monkeypatch):
    monkeypatch.setenv("MEMORY_DATASET", "env-memory")
    assert api._require_memory_dataset(None) == "env-memory"
    monkeypatch.delenv("MEMORY_DATASET", raising=False)
    with pytest.raises(api.HTTPException) as exc:
        api._require_memory_dataset(None)
    assert exc.value.status_code == 400

