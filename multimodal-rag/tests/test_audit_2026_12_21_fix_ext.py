"""Regression tests for the 2026-12-21 audit — ext zone.

Covers: OWUI filter SSRF (same-origin file fetch + redirect validation),
configure-oidc-rag.sh TLS/secret handling, pcai-token TLS/JWT transport,
playbook credential-assignment regex, SQL-lessons deploy hardening, and
stmem/k8s job manifests.

Offline: every HTTP call is stubbed; nothing touches the real hardlink mesh.
"""

from __future__ import annotations

import asyncio
import base64
import importlib.util
import json
import logging
import os
import shlex
import stat
import subprocess
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DIGEST = "sha256:22eafb370920ad8b429e0aec3fff433e0669968519f5d60469d83729c138b28b"
PYTHON_DIGEST = "python:3.14.10-slim-trixie@" + DIGEST


def load_module(name: str, rel_path: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None, f"cannot load {rel_path}"
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# ===========================================================================
# OWUI filter — same-origin file fetch (SSRF, sec-supply #1)
# ===========================================================================


class _FakeResponse:
    def __init__(self, status_code: int = 200, content: bytes = b"", headers: dict[str, str] | None = None):
        self.status_code = status_code
        self.content = content
        self.headers = headers or {}

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class _FakeClient:
    def __init__(self, responses: list[_FakeResponse] | None = None, default_content: bytes = b"ok"):
        self._responses = list(responses or [])
        self._default_content = default_content
        self.requests: list[str] = []
        self.knobs: list[dict[str, Any]] = []

    async def get(self, url: str, **kwargs: Any) -> _FakeResponse:
        self.requests.append(url)
        if self._responses:
            return self._responses.pop(0)
        return _FakeResponse(200, self._default_content)


def _wire_filter(monkeypatch: pytest.MonkeyPatch, client: _FakeClient) -> Any:
    module = load_module("openwebui_filter_ssrf_under_test", "openwebui_extension/filter.py")

    @asynccontextmanager
    async def fake_shared_client(timeout: float = 30.0, follow_redirects: bool = False):
        client.knobs.append({"timeout": timeout, "follow_redirects": follow_redirects})
        yield client

    monkeypatch.setattr(module, "_shared_client", fake_shared_client)
    return module


def _req(base: str = "https://owui.example/") -> SimpleNamespace:
    return SimpleNamespace(base_url=base)


def test_filter_fetches_relative_url_same_origin(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _FakeClient(default_content=b"hello file")
    module = _wire_filter(monkeypatch, client)
    data = asyncio.run(
        module.Filter._fetch_file_bytes(
            {"filename": "f.txt", "url": "/api/files/f1/content"}, _req()
        )
    )
    assert data == b"hello file"
    assert client.requests == ["https://owui.example/api/files/f1/content"]
    assert client.knobs == [{"timeout": 60.0, "follow_redirects": False}]


def test_filter_fetches_absolute_same_origin_url(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _FakeClient(default_content=b"abs file")
    module = _wire_filter(monkeypatch, client)
    data = asyncio.run(
        module.Filter._fetch_file_bytes(
            {"filename": "f.txt", "url": "https://owui.example:443/api/files/f2/content"}, _req()
        )
    )
    assert data == b"abs file"
    assert client.requests == ["https://owui.example:443/api/files/f2/content"]


@pytest.mark.parametrize(
    "url",
    [
        "https://evil.example/steal",
        "http://owui.example/api/files/x",
        "https://owui.example.evil.example/x",
        "https://owui.example:8443/x",
        "https://user:pass@owui.example/x",
        "file:///etc/passwd",
        "ftp://owui.example/x",
        "gopher://127.0.0.1:6379/_INFO",
        "data:text/plain,hello",
    ],
)
def test_filter_refuses_non_same_origin_urls(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, url: str
) -> None:
    client = _FakeClient(default_content=b"should never be read")
    module = _wire_filter(monkeypatch, client)
    with caplog.at_level(logging.WARNING, logger=module.logger.name):
        data = asyncio.run(module.Filter._fetch_file_bytes({"filename": "evil.txt", "url": url}, _req()))
    assert data is None
    assert client.requests == [], f"the filter fetched a disallowed URL: {client.requests}"
    assert any("SSRF guard" in rec.getMessage() for rec in caplog.records)


def test_filter_rejects_cross_origin_redirect(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    client = _FakeClient(
        [
            _FakeResponse(302, headers={"location": "https://evil.example/steal"}),
            _FakeResponse(200, b"should never be read"),
        ]
    )
    module = _wire_filter(monkeypatch, client)
    with caplog.at_level(logging.WARNING, logger=module.logger.name):
        data = asyncio.run(
            module.Filter._fetch_file_bytes(
                {"filename": "r.txt", "url": "/api/files/redir"}, _req()
            )
        )
    assert data is None
    assert client.requests == ["https://owui.example/api/files/redir"]
    assert any("cross-origin redirect" in rec.getMessage() for rec in caplog.records)


def test_filter_follows_same_origin_redirect(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _FakeClient(
        [
            _FakeResponse(302, headers={"location": "/api/files/final"}),
            _FakeResponse(200, b"final bytes"),
        ]
    )
    module = _wire_filter(monkeypatch, client)
    data = asyncio.run(
        module.Filter._fetch_file_bytes({"filename": "r.txt", "url": "/api/files/redir"}, _req())
    )
    assert data == b"final bytes"
    assert client.requests == [
        "https://owui.example/api/files/redir",
        "https://owui.example/api/files/final",
    ]


def test_filter_inlet_skips_foreign_file_and_keeps_allowed_text(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    client = _FakeClient(default_content=b"safe file body")
    module = _wire_filter(monkeypatch, client)
    chat_filter = module.Filter()
    chat_filter.valves.MEMORY_ENABLED = False
    chat_filter.valves.SQL_LESSONS_ENABLED = False
    chat_filter.valves.DEFER_TO_MCP = False
    chat_filter.valves.INJECT_AS_SYSTEM = False
    body: dict[str, Any] = {"messages": [{"role": "user", "content": "summarize these"}]}
    files = [
        {"filename": "ok.txt", "type": "text/plain", "url": "/api/files/ok/content"},
        {"filename": "evil.txt", "type": "text/plain", "url": "https://evil.example/steal"},
    ]
    with caplog.at_level(logging.WARNING, logger=module.logger.name):
        asyncio.run(chat_filter.inlet(body, __files__=files, __request__=_req()))
    content = body["messages"][-1]["content"]
    assert "safe file body" in content
    assert "evil.txt" in content
    assert "Uploaded files (not readable as text): evil.txt" in content
    assert client.requests == ["https://owui.example/api/files/ok/content"]
    assert any("SSRF guard" in rec.getMessage() for rec in caplog.records)


# ===========================================================================
# configure-oidc-rag.sh — TLS fail-closed + secret never printed
# ===========================================================================

_CURL_STUB = """#!/usr/bin/env python3
import json, os, sys

argv = sys.argv[1:]
with open(os.environ['FIX_CURL_ARGV_LOG'], 'a', encoding='utf-8') as fh:
    fh.write(json.dumps(argv) + '\\n')
sys.stdin.buffer.read()
if '-o' in argv:
    print('redirect-URI registration HTTP 200')
    sys.exit(0)
url = next((a for a in argv if a.startswith('http')), '')
if url.endswith('/token'):
    print(json.dumps({'access_token': 'ADMIN-TOKEN'}))
elif 'clientId=' in url:
    print(json.dumps([{'id': 'CLIENT-ID'}]))
elif '/clients/' in url:
    print(json.dumps({'secret': 'CLIENT-SECRET', 'redirectUris': []}))
else:
    print('')"""

_KUBECTL_STUB = """#!/usr/bin/env python3
import sys

args = ' '.join(sys.argv[1:])
if 'ezapp-manager-parameters' in args:
    print('example.test')
elif 'admin-pass' in args:
    print('S3CRET-ADMIN-PW')"""


def _oidc_env(tmp_path: Path, *, ca_bundle: str | None = None) -> tuple[dict[str, str], Path, Path]:
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for name, body in (("curl", _CURL_STUB), ("kubectl", _KUBECTL_STUB)):
        stub = bindir / name
        stub.write_text(body, encoding="utf-8")
        stub.chmod(0o755)
    home = tmp_path / "home"
    home.mkdir()
    tmpdir = tmp_path / "tmp"
    tmpdir.mkdir()
    argv_log = tmp_path / "curl-argv.jsonl"
    argv_log.write_text("", encoding="utf-8")
    env = {
        "PATH": f"{bindir}:{os.environ.get('PATH', '')}",
        "HOME": str(home),
        "TMPDIR": str(tmpdir),
        "FIX_CURL_ARGV_LOG": str(argv_log),
    }
    if ca_bundle is not None:
        env["RAG_CA_BUNDLE"] = ca_bundle
    return env, argv_log, tmpdir


def test_oidc_script_fails_closed_when_explicit_ca_bundle_is_missing(tmp_path: Path) -> None:
    env, argv_log, _ = _oidc_env(tmp_path, ca_bundle=str(tmp_path / "missing-ca.crt"))
    proc = subprocess.run(
        ["bash", str(REPO_ROOT / "scripts" / "configure-oidc-rag.sh")],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(tmp_path),
        timeout=120,
    )
    assert proc.returncode != 0
    assert "RAG_CA_BUNDLE" in proc.stderr and "TLS" in proc.stderr
    assert argv_log.read_text(encoding="utf-8") == "", "curl ran without a valid CA bundle"


def test_oidc_script_never_prints_full_client_secret(tmp_path: Path) -> None:
    ca = tmp_path / "ca.crt"
    ca.write_text("-----BEGIN CERTIFICATE-----\n", encoding="utf-8")
    env, _argv_log, tmpdir = _oidc_env(tmp_path, ca_bundle=str(ca))
    proc = subprocess.run(
        ["bash", str(REPO_ROOT / "scripts" / "configure-oidc-rag.sh")],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(tmp_path),
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert "CLIENT-SECRET" not in proc.stdout, "the full client secret was printed to stdout"
    assert "CLIENT-SECRET" not in proc.stderr, "the full client secret was printed to stderr"
    assert 'clientId: "ua"' in proc.stdout
    assert 'issuer: "https://keycloak.example.test/realms/UA"' in proc.stdout
    values_files = [p for p in tmpdir.iterdir() if p.name.startswith("oidc-rag-values.")]
    assert len(values_files) == 1, f"expected exactly one 0600 values file, got {list(tmpdir.iterdir())}"
    values_file = values_files[0]
    assert stat.S_IMODE(values_file.stat().st_mode) == 0o600
    body = values_file.read_text(encoding="utf-8")
    assert "CLIENT-SECRET" in body
    assert 'clientId: "ua"' in body
    assert "was NOT printed" in proc.stderr
    assert str(values_file) in proc.stderr
    assert {p.name for p in tmpdir.iterdir()} == {values_file.name}, "temp auth/template files were left behind"


# ===========================================================================
# pcai-token — TLS on, JWT never in argv (sec-supply low)
# ===========================================================================

_TOKEN_CURL_STUB = """#!/usr/bin/env python3
import json, os, sys

argv = sys.argv[1:]
with open(os.environ['FIX_CURL_ARGV_LOG'], 'a', encoding='utf-8') as fh:
    fh.write(json.dumps(argv) + '\\n')
hdr = ''
for arg in argv:
    if arg.startswith('@') and os.path.isfile(arg[1:]):
        with open(arg[1:], encoding='utf-8') as fh:
            hdr = fh.read()
with open(os.environ['FIX_CURL_HDR_LOG'], 'w', encoding='utf-8') as fh:
    fh.write(hdr)
print('{"ok": true, "user": "alice"}')"""


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _fake_jwt(claims: dict[str, Any]) -> str:
    header = _b64url(json.dumps({"alg": "none", "typ": "JWT"}).encode())
    payload = _b64url(json.dumps(claims).encode())
    return f"{header}.{payload}.{_b64url(b'sig')}"


def _token_env(
    tmp_path: Path, token: str, *, ca_bundle: str | None = None, with_python_wrapper: bool = False
) -> tuple[dict[str, str], Path, Path, Path, Path]:
    bindir = tmp_path / "bin"
    bindir.mkdir()
    curl = bindir / "curl"
    curl.write_text(_TOKEN_CURL_STUB, encoding="utf-8")
    curl.chmod(0o755)
    py_log = tmp_path / "python-argv.log"
    if with_python_wrapper:
        wrapper = bindir / "python3"
        wrapper.write_text(
            "#!/bin/sh\n"
            f'printf "%s\\n" "$@" >> "{py_log}"\n'
            f'exec {shlex.quote(sys.executable)} "$@"\n',
            encoding="utf-8",
        )
        wrapper.chmod(0o755)
    home = tmp_path / "home"
    home.mkdir()
    tmpdir = tmp_path / "tmp"
    tmpdir.mkdir()
    tokfile = tmp_path / "token.txt"
    tokfile.write_text(token, encoding="utf-8")
    argv_log = tmp_path / "curl-argv.jsonl"
    hdr_log = tmp_path / "curl-hdr.txt"
    env = {
        "PATH": f"{bindir}:{os.environ.get('PATH', '')}",
        "HOME": str(home),
        "TMPDIR": str(tmpdir),
        "PCAI_TOKEN_FILE": str(tokfile),
        "PCAI_NAMESPACE": "project-user-test",
        "PCAI_RAG_URL": "https://rag.example.test",
        "PCAI_PROXY": "",
        "FIX_CURL_ARGV_LOG": str(argv_log),
        "FIX_CURL_HDR_LOG": str(hdr_log),
        "PY_ARGV_LOG": str(py_log),
    }
    if ca_bundle is not None:
        env["PCAI_CA_BUNDLE"] = ca_bundle
    return env, argv_log, hdr_log, tmpdir, py_log


def _run_token(tmp_path: Path, env: dict[str, str], *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(REPO_ROOT / "scripts" / "pcai-token"), *args],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(tmp_path),
        timeout=60,
    )


def test_pcai_token_whoami_verifies_tls_and_keeps_jwt_out_of_argv(tmp_path: Path) -> None:
    token = _fake_jwt(
        {"exp": int(time.time()) + 3600, "preferred_username": "alice", "namespace": "project-user-test"}
    )
    ca = tmp_path / "ca.crt"
    ca.write_text("-----BEGIN CERTIFICATE-----\n", encoding="utf-8")
    env, argv_log, hdr_log, tmpdir, _ = _token_env(tmp_path, token, ca_bundle=str(ca))
    proc = _run_token(tmp_path, env, "whoami")
    assert proc.returncode == 0, proc.stderr
    assert '"ok": true' in proc.stdout
    assert "verifying with CA bundle" in proc.stderr
    argv = json.loads(argv_log.read_text(encoding="utf-8").splitlines()[0])
    assert "-k" not in argv, f"curl ran with verification disabled: {argv}"
    assert "--cacert" in argv and str(ca) in argv
    assert token not in " ".join(argv), "the JWT leaked into curl argv"
    assert any(a.startswith("@") for a in argv), "the Authorization header was not passed via -H @file"
    assert hdr_log.read_text(encoding="utf-8").strip() == f"Authorization: Bearer {token}"
    assert list(tmpdir.iterdir()) == [], "temporary JWT/header files were left behind"


def test_pcai_token_whoami_fails_closed_on_missing_ca_bundle(tmp_path: Path) -> None:
    token = _fake_jwt(
        {"exp": int(time.time()) + 3600, "preferred_username": "alice", "namespace": "project-user-test"}
    )
    env, argv_log, _hdr_log, tmpdir, _ = _token_env(
        tmp_path, token, ca_bundle=str(tmp_path / "missing-ca.crt")
    )
    proc = _run_token(tmp_path, env, "whoami")
    assert proc.returncode != 0
    assert "CA bundle" in proc.stderr and "not found" in proc.stderr
    assert not argv_log.exists() or argv_log.read_text(encoding="utf-8") == ""
    assert token not in proc.stdout and token not in proc.stderr
    assert list(tmpdir.iterdir()) == []


def test_pcai_token_never_passes_the_jwt_in_python_argv(tmp_path: Path) -> None:
    token = _fake_jwt(
        {"exp": int(time.time()) + 3600, "preferred_username": "alice", "namespace": "project-user-test"}
    )
    env, _argv_log, _hdr_log, tmpdir, py_log = _token_env(tmp_path, token, with_python_wrapper=True)
    proc = _run_token(tmp_path, env, "--info")
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == token
    assert "identity=alice" in proc.stderr
    logged = py_log.read_text(encoding="utf-8") if py_log.exists() else ""
    assert logged, "the python3 wrapper was not exercised"
    assert token not in logged, "the JWT leaked into python argv"
    assert list(tmpdir.iterdir()) == [], "temporary JWT files were left behind"


# ===========================================================================
# playbook credential assignment regex (sec-supply low)
# ===========================================================================

pb = load_module("pcai_llm_playbook_overlay_fix_ext", "integrations/pcai_llm_playbook/playbook.py")

_VALID_PLAYBOOK: dict[str, Any] = {
    "task_signature": "recover a stuck pod finalizer",
    "applies_when": ["deletionTimestamp set"],
    "steps": [
        "check the pod finalizers and deletionTimestamp",
        "inspect the admission webhook chain for the stuck finalizer",
        "clear the blocking finalizer and verify the pod is recreated",
    ],
    "failure_modes": ["assumed RBAC"],
    "outcome": "success",
}


@pytest.mark.parametrize(
    "assignment",
    [
        "client_secret: abcdef123456",
        "secret_key: abcdef123456",
        "aws_secret_access_key = abcdef123456",
        '{"client_secret": "abcdef123456"}',
        "access_token=abcdef123456",
        "x-api-key: abcdef123456",
        "my_refresh_token: abcdef123456",
        "db_password = abcdef123456",
        "API_KEY: abcdef123456",
    ],
)
def test_playbook_rejects_prefixed_credential_assignments(assignment: str) -> None:
    steps = [f"read the config {assignment}", _VALID_PLAYBOOK["steps"][1], _VALID_PLAYBOOK["steps"][2]]
    errors = pb.playbook_quality_errors({**_VALID_PLAYBOOK, "steps": steps})
    assert any("credential-like material" in e for e in errors), (assignment, errors)
    assert not any("abcdef123456" in e for e in errors), "the credential value was echoed"


@pytest.mark.parametrize(
    "text",
    [
        "record max_tokens: 12345678 in the trace",
        "set token_count: 12345678 for the budget",
        "the secretary: alice@example.com owns the calendar",
        "tokens: 10000000 are available in the context window",
        "passwordless: true for the local account",
    ],
)
def test_playbook_regex_does_not_flag_non_credential_shapes(text: str) -> None:
    steps = [text, _VALID_PLAYBOOK["steps"][1], _VALID_PLAYBOOK["steps"][2]]
    errors = pb.playbook_quality_errors({**_VALID_PLAYBOOK, "steps": steps})
    assert not any("credential-like material" in e for e in errors), (text, errors)


def test_playbook_still_rejects_provider_key_without_echoing_it() -> None:
    secret = "sk-" + "a" * 24
    steps = ["export the key " + secret, _VALID_PLAYBOOK["steps"][1], _VALID_PLAYBOOK["steps"][2]]
    errors = pb.playbook_quality_errors({**_VALID_PLAYBOOK, "steps": steps})
    assert any("credential-like material" in e for e in errors)
    assert not any(secret in e for e in errors)


# ===========================================================================
# SQL-lessons deploy + stmem/k8s manifests (sec-supply #8 + low)
# ===========================================================================

def _yaml_docs(rel_path: str) -> list[dict[str, Any]]:
    docs = [d for d in yaml.safe_load_all((REPO_ROOT / rel_path).read_text(encoding="utf-8")) if d]
    return docs


def _yaml(rel_path: str) -> dict[str, Any]:
    docs = _yaml_docs(rel_path)
    assert len(docs) == 1, rel_path
    return docs[0]


def test_stmem_jobs_disable_token_automount_and_pin_image() -> None:
    reaper_docs = _yaml_docs("stmem/k8s/cronjob-stmem-reaper.yaml")
    reaper = next(d for d in reaper_docs if d.get("kind") == "CronJob")
    rpod = reaper["spec"]["jobTemplate"]["spec"]["template"]["spec"]
    assert rpod["automountServiceAccountToken"] is False
    assert [c["image"] for c in rpod["containers"]] == [PYTHON_DIGEST]
    assert [c["image"] for c in rpod["initContainers"]] == [PYTHON_DIGEST]
    for rel in ("stmem/k8s/smoke-job.yaml", "stmem/k8s/unlock-probe.yaml"):
        pod = _yaml(rel)["spec"]["template"]["spec"]
        assert pod["automountServiceAccountToken"] is False, rel
        assert [c["image"] for c in pod["containers"]] == [PYTHON_DIGEST], rel


def test_sql_lessons_cronjob_is_hardened_and_wires_rag_api_key() -> None:
    doc = _yaml("openwebui_extension/sql_lessons/deploy/cronjob.yaml")
    pod = doc["spec"]["jobTemplate"]["spec"]["template"]["spec"]
    assert pod["automountServiceAccountToken"] is False
    pod_sc = pod["securityContext"]
    assert pod_sc["runAsNonRoot"] is True
    assert pod_sc["seccompProfile"]["type"] == "RuntimeDefault"
    container = pod["containers"][0]
    sc = container["securityContext"]
    assert sc["allowPrivilegeEscalation"] is False
    assert sc["readOnlyRootFilesystem"] is True
    assert sc["capabilities"]["drop"] == ["ALL"]
    envs = {e["name"]: e for e in container["env"]}
    ref = envs["RAG_API_KEY"]["valueFrom"]["secretKeyRef"]
    assert ref["key"] == "RAG_API_KEY"
    assert any(m["name"] == "tmp" for m in container.get("volumeMounts", []))
    assert any(v["name"] == "tmp" for v in pod.get("volumes", []))


def test_sql_lessons_dockerfile_digest_matches_app_and_runs_non_root() -> None:
    df = (REPO_ROOT / "openwebui_extension/sql_lessons/deploy/Dockerfile").read_text(encoding="utf-8")
    app_df = (REPO_ROOT / "docker/Dockerfile").read_text(encoding="utf-8")
    pinned = "python:3.14.10-slim-trixie@" + DIGEST
    assert pinned in app_df, "app Dockerfile digest changed; update the pin deliberately"
    assert f"FROM {pinned}" in df
    assert "httpx2" in df, "promote.py imports httpx2, so the image must install it"
    assert "httpx==" not in df, "httpx is the wrong module: promote.py imports httpx2"
    user_lines = [ln for ln in df.splitlines() if ln.startswith("USER ")]
    assert user_lines == ["USER 10001"], "runtime user must be a non-root USER"
    assert df.index("USER 10001") < df.index("ast.parse("), "ast.parse must run as the non-root user"


def test_promote_headers_send_rag_api_key_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    promote = load_module("sql_lessons_promote_under_test", "openwebui_extension/sql_lessons/promote.py")
    monkeypatch.setenv("RAG_API_KEY", "key-123")
    monkeypatch.setenv("RAG_LESSONS_PASSWORD", "pw-456")
    h = promote.headers()
    assert h["X-RAG-Api-Key"] == "key-123"
    assert h["X-Dataset-Password"] == "pw-456"
    assert h["Content-Type"] == "application/json"
    monkeypatch.delenv("RAG_API_KEY")
    monkeypatch.delenv("RAG_LESSONS_PASSWORD")
    assert "X-RAG-Api-Key" not in promote.headers()
    assert "X-Dataset-Password" not in promote.headers()
