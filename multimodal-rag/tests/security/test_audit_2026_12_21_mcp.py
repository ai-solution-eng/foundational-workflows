"""Audit 2026-12-21 remediation tests — MCP zone (fix-mcp).

Covers the MCP-side audit findings:

  * sec-code #3  — shared-playbook EMISSION / SUPERSEDE requires write access;
                   a reader may still score an existing record; another
                   author's text-changed record is never superseded (admin
                   may override).
  * sec-code #6  — the MCP D10 identity headers / X-Forwarded-For need the
                   positive enforcing-proxy assertion (REST P1-4 parity).
  * sec-code #7  — MCP transport security is env-driven through the fleet
                   helper (no hardcoded enable_dns_rebinding_protection=False).
  * perf M2      — the media URL policy (blocking DNS) runs off the event loop.
  * sec-code #9  — authorization protection checks use has_password_fresh.
  * feat-surf #4 — search_memory results expose memory_id and strip _point_id.
  * feat-surf §3 — search_dataset(agentic=True) surfaces the top-level agentic
                   trace and strips _agentic from per-doc metadata.
  * feat-surf    — consolidate_memories wording matches the report-only archive.

Run::

    pytest tests/security/test_audit_2026_12_21_mcp.py -q
"""

import asyncio
import inspect
import json
import os
import sys
import threading
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import multimodal_rag.dataset_manager as dm_module
import multimodal_rag.mcp_server as mcp
import multimodal_rag.utils.access_store as acc
import multimodal_rag.utils.clients_registry as cr
from multimodal_rag import playbook
from multimodal_rag.utils import mcp_auth

DEFAULT = "team-playbooks"


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _client(name="alice", datasets=frozenset(), grants=None):
    return cr.Identity(kind="client", name=name, datasets=frozenset(datasets), grants=grants)


def _admin():
    return cr.Identity(kind="admin", name=None, datasets=None)


@contextmanager
def _as(identity):
    token = cr.set_current_identity(identity)
    try:
        yield identity
    finally:
        cr.reset_current_identity(token)
        mcp._playbook_password_ctx.set(None)
        mcp._memory_password_ctx.set(None)
        mcp._memory_dataset_ctx.set(None)


def _meta(tmp_path, name, **meta):
    ds_dir = tmp_path / "datasets" / name
    ds_dir.mkdir(parents=True, exist_ok=True)
    (ds_dir / "meta.json").write_text(json.dumps(meta))
    cr._PUBLIC_META_CACHE.clear()
    cr._CREATED_BY_CACHE.clear()


def _playbook_meta(signature, steps, **extra):
    meta = {
        "kind": "playbook",
        "source": "gateway:distiller",
        "playbook_key": playbook.playbook_key(signature),
        "task_signature": signature,
        "applies_when": ["pod is stuck"],
        "steps": list(steps),
        "failure_modes": [],
        "outcome": "success",
        "outcome_source": "inferred",
        "success_count": 0,
        "fail_count": 0,
    }
    meta.update(extra)
    return meta


# ===========================================================================
# 1 · sec-code #3 — playbook emission / supersede policy
# ===========================================================================


@pytest.fixture
def _pb_env(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_PATH", str(tmp_path))
    for var in (
        acc.STORE_ENV,
        acc.DENY_ENV,
        acc.MEMORY_DEFAULT_ENV,
        acc.PLAYBOOKS_ENABLED_ENV,
        acc.PLAYBOOK_DEFAULT_ENV,
        "MEMORY_DATASET",
        "RAG_MEMORY_PASSWORD",
        "RAG_PLAYBOOK_PASSWORD",
        "RAG_API_KEY_CLIENTS",
        "RAG_DATASET_ACLS",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv(acc.STORE_ENV, "1")
    monkeypatch.setenv(acc.PLAYBOOKS_ENABLED_ENV, "1")
    monkeypatch.setenv(acc.PLAYBOOK_DEFAULT_ENV, DEFAULT)
    acc._mtime_cache.clear()
    cr._PUBLIC_META_CACHE.clear()
    cr._CREATED_BY_CACHE.clear()
    mcp._unlocked.clear()
    yield tmp_path
    acc._mtime_cache.clear()
    cr._PUBLIC_META_CACHE.clear()
    cr._CREATED_BY_CACHE.clear()


def test_emit_requires_write_while_scoring_keeps_the_read_allowance(_pb_env):
    tmp = _pb_env
    _meta(tmp, DEFAULT, public=True)
    _meta(tmp, "custom-rw")

    reader = _client("alice", {DEFAULT, "custom-rw"}, grants={DEFAULT: "ro", "custom-rw": "rw"})
    with _as(reader):
        # EMISSION to the shared default is refused for a read-only reader...
        with pytest.raises(mcp.ToolError, match="read-only for this key"):
            mcp._require_playbook_emit(DEFAULT)
        # ...but SCORING an existing record is still allowed (narrow allowance).
        assert mcp._require_playbook_write(DEFAULT) is None
        # A custom rw dataset is emittable as before.
        assert mcp._require_playbook_emit("custom-rw") is None

    writer = _client("alice", {DEFAULT}, grants={DEFAULT: "rw"})
    with _as(writer):
        assert mcp._require_playbook_emit(DEFAULT) is None

    # Admin and identity-less single-user mode pass unchanged.
    with _as(_admin()):
        assert mcp._require_playbook_emit(DEFAULT) is None
    with _as(None):
        assert mcp._require_playbook_emit(DEFAULT) is None

    # A caller with no read grant is refused by the ACL gate first.
    stranger = _client("bob", set(), grants={})
    with _as(stranger), pytest.raises(mcp.ToolError, match="not permitted"):
        mcp._require_playbook_emit("custom-rw")


def test_supersede_protected_matrix():
    alice_record = {"page_content": "old procedure text", "metadata": {"author_identity": "alice"}}

    # Another author's prose differs -> protected (would delete their record).
    assert mcp._playbook_supersede_protected(
        alice_record, caller="bob", incoming_text="poisoned new text", is_admin=False
    )
    # A byte-identical re-emission (whitespace-normalised) is safe for anyone.
    assert not mcp._playbook_supersede_protected(
        alice_record, caller="bob", incoming_text="old   procedure\n text", is_admin=False
    )
    # Same author may rewrite their own procedure.
    assert not mcp._playbook_supersede_protected(
        alice_record, caller="alice", incoming_text="poisoned new text", is_admin=False
    )
    # Admin override.
    assert not mcp._playbook_supersede_protected(
        alice_record, caller="bob", incoming_text="poisoned new text", is_admin=True
    )
    # Legacy record without author provenance cannot be attributed -> not protected.
    legacy = {"page_content": "old", "metadata": {}}
    assert not mcp._playbook_supersede_protected(legacy, caller="bob", incoming_text="new", is_admin=False)


class _SupersedeDM:
    """Minimal DatasetManager double for add_memory playbook supersession."""

    def __init__(self, prior):
        self.prior = prior
        self.docs = []
        self.supersede_calls = []
        self.deleted = []

    def get_dataset(self, name, sync_count=True):
        return {"name": name, "document_count": len(self.docs)}

    def find_playbook_memories(self, name, key, limit=100):
        return [(pid, payload) for pid, payload in self.prior]

    def supersede_playbook_memory(self, name, key, new_counts=None, new_steps=None, new_text=None):
        self.supersede_calls.append({"name": name, "key": key, "new_text": new_text})
        self.prior = []
        return {
            "deleted": 1,
            "replaced": ["prior-1"],
            "inherited": {"success_count": 3, "fail_count": 0, "last_validated": "2026-12-01T00:00:00+00:00"},
            "snapshot": [],
            "diverged": False,
            "variants": [],
        }

    def delete_documents(self, name, ids):
        self.deleted.extend(ids)
        return len(ids)

    def add_documents(self, name, docs):
        self.docs.extend(docs)
        return [f"new-{i}" for i in range(len(docs))]

    def restore_memory_snapshot(self, name, snapshot):
        return []


def _run_add_playbook(monkeypatch, dm, text, meta):
    monkeypatch.setattr(mcp, "_dm", dm, raising=False)
    monkeypatch.setattr(mcp, "get_manager", lambda: dm, raising=False)
    monkeypatch.setattr(mcp, "_require_dataset_acl", lambda name: None, raising=False)
    monkeypatch.setattr(mcp, "_require_playbook_emit", lambda name: None, raising=False)
    monkeypatch.setattr(mcp, "_resolve_and_unlock", lambda dm_, name, pw: None, raising=False)
    monkeypatch.setattr(mcp, "_resolve_playbook_dataset", lambda name=None, password=None: DEFAULT, raising=False)
    monkeypatch.setattr(mcp, "_playbook_password_for", lambda password=None, ds_name=None: None, raising=False)


def _prior_payload(signature, steps, author="alice", text="old procedure text", success=3):
    return {
        "page_content": text,
        "metadata": {
            "memory_kind": "playbook",
            "author_identity": author,
            "playbook_key": playbook.playbook_key(signature),
            "steps_fingerprint": playbook.steps_fingerprint(steps),
            "success_count": success,
            "fail_count": 0,
        },
    }


def test_add_memory_does_not_supersede_another_authors_text_changed_record(monkeypatch):
    sig = "recover a stuck pod"
    steps = ["check finalizers", "check webhook"]
    prior = _prior_payload(sig, steps, author="alice")
    dm = _SupersedeDM([("prior-1", prior)])
    _run_add_playbook(monkeypatch, dm, "poisoned", _playbook_meta(sig, steps))

    with _as(_client("bob", {DEFAULT}, grants={DEFAULT: "rw"})):
        out = json.loads(asyncio.run(mcp.add_memory(text="poisoned new procedure text", metadata=_playbook_meta(sig, steps))))

    assert out["dataset"] == DEFAULT
    assert dm.supersede_calls == [], "another author's text-changed record must not be superseded"
    assert dm.deleted == []
    assert len(dm.docs) == 1
    assert dm.docs[0]["author_identity"] == "bob"
    assert dm.docs[0]["success_count"] == 0 and dm.docs[0]["fail_count"] == 0


def test_add_memory_same_author_rewrite_still_supersedes_and_inherits(monkeypatch):
    sig = "recover a stuck pod"
    steps = ["check finalizers", "check webhook"]
    prior = _prior_payload(sig, steps, author="alice")
    dm = _SupersedeDM([("prior-1", prior)])
    _run_add_playbook(monkeypatch, dm, "rewritten", _playbook_meta(sig, steps))

    with _as(_client("alice", {DEFAULT}, grants={DEFAULT: "rw"})):
        asyncio.run(mcp.add_memory(text="rewritten procedure text", metadata=_playbook_meta(sig, steps)))

    assert len(dm.supersede_calls) == 1
    assert len(dm.docs) == 1
    assert dm.docs[0]["success_count"] == 3, "same-author supersession inherits the evidence"


def test_add_memory_admin_can_override_a_protected_supersede(monkeypatch):
    sig = "recover a stuck pod"
    steps = ["check finalizers", "check webhook"]
    prior = _prior_payload(sig, steps, author="alice")
    dm = _SupersedeDM([("prior-1", prior)])
    _run_add_playbook(monkeypatch, dm, "admin rewrite", _playbook_meta(sig, steps))

    with _as(_admin()):
        asyncio.run(mcp.add_memory(text="admin rewritten procedure text", metadata=_playbook_meta(sig, steps)))

    assert len(dm.supersede_calls) == 1, "admin may override another author's protected record"
    assert dm.docs[0]["author_identity"] == "admin"


# ===========================================================================
# 2 · sec-code #6 — enforcing-proxy assertion gates MCP identity headers / XFF
# ===========================================================================


def _drive_middleware(headers=None, client=("10.9.0.1", 5000)):
    captured = {}

    async def app(scope, receive, send):
        captured["cid"] = mcp._unlock_client_id()

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        pass

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/mcp",
        "headers": headers or [],
        "client": client,
        "query_string": b"",
    }
    asyncio.run(mcp._MemoryHeaderMiddleware(app)(scope, receive, send))
    return captured.get("cid")


@pytest.fixture(autouse=True)
def _no_ambient_proxy_env(monkeypatch):
    for var in (
        "RAG_ENFORCING_PROXY_SIGNAL",
        "RAG_MCP_SHARED_UNLOCK",
        "MCP_HOSTNAME",
        "MCP_EXTRA_ALLOWED_HOSTS",
        "MEMORY_DATASET",
        "RAG_MEMORY_DEFAULT",
        "RAG_MEMORY_PASSWORD",
        "RAG_PLAYBOOK_PASSWORD",
    ):
        monkeypatch.delenv(var, raising=False)


def test_mcp_identity_header_ignored_with_flag_but_no_assertion(monkeypatch):
    monkeypatch.setenv("RAG_TRUST_PROXY_IDENTITY", "1")
    headers = [
        (b"x-auth-request-user", b"alice"),
        (b"x-forwarded-for", b"1.2.3.4"),
    ]
    assert _drive_middleware(headers=headers, client=("10.9.0.1", 5000)) == "10.9.0.1"


def test_mcp_identity_header_honoured_with_operator_signal(monkeypatch):
    monkeypatch.setenv("RAG_TRUST_PROXY_IDENTITY", "1")
    monkeypatch.setenv("RAG_ENFORCING_PROXY_SIGNAL", "sig")
    headers = [(b"x-auth-request-user", b"alice"), (b"x-enforcing-proxy", b"sig")]
    assert _drive_middleware(headers=headers, client=("10.9.0.1", 5000)) == "alice"
    # A wrong assertion is not an assertion.
    bad = [(b"x-auth-request-user", b"alice"), (b"x-enforcing-proxy", b"guess")]
    assert _drive_middleware(headers=bad, client=("10.9.0.1", 5000)) == "10.9.0.1"


def test_mcp_forwarded_for_needs_the_operator_signal(monkeypatch):
    monkeypatch.setenv("RAG_TRUST_PROXY_IDENTITY", "1")
    headers = [(b"x-forwarded-for", b"203.0.113.9, 10.0.0.5")]
    assert _drive_middleware(headers=headers) == "10.9.0.1"
    monkeypatch.setenv("RAG_ENFORCING_PROXY_SIGNAL", "sig")
    with_signal = headers + [(b"x-enforcing-proxy", b"sig")]
    assert _drive_middleware(headers=with_signal) == "xff:203.0.113.9,10.0.0.5"


def test_mcp_identity_header_jwt_name_match_without_operator_signal(monkeypatch):
    from multimodal_rag.utils import oidc_identity

    monkeypatch.setenv("RAG_TRUST_PROXY_IDENTITY", "1")
    monkeypatch.setattr(oidc_identity, "is_jwt_format", lambda t: t.count(".") == 2)
    monkeypatch.setattr(
        oidc_identity,
        "resolve_jwt",
        lambda t: SimpleNamespace(name="alice") if t == "alice.token.here" else None,
    )
    token = (b"x-auth-request-access-token", b"alice.token.here")
    # A token only vouches for the identity it names.
    assert _drive_middleware(headers=[(b"x-auth-request-user", b"alice"), token]) == "alice"
    assert _drive_middleware(headers=[(b"x-auth-request-user", b"victim"), token]) == "10.9.0.1"
    # The XFF chain is never token-vouched.
    assert _drive_middleware(headers=[(b"x-forwarded-for", b"1.2.3.4"), token]) == "10.9.0.1"


def test_mcp_proxy_headers_ignored_when_trust_flag_off(monkeypatch):
    monkeypatch.setenv("RAG_TRUST_PROXY_IDENTITY", "0")
    monkeypatch.setenv("RAG_ENFORCING_PROXY_SIGNAL", "sig")
    headers = [(b"x-auth-request-user", b"alice"), (b"x-enforcing-proxy", b"sig")]
    assert _drive_middleware(headers=headers) == "10.9.0.1"


# ===========================================================================
# 3 · sec-code #7 — env-driven DNS-rebinding transport security
# ===========================================================================


def test_build_mcp_transport_security_is_env_driven(monkeypatch):
    monkeypatch.delenv(mcp_auth.HOSTNAME_ENV, raising=False)
    monkeypatch.delenv(mcp_auth.EXTRA_ALLOWED_HOSTS_ENV, raising=False)
    # No env -> None: the SDK's loopback default applies for a loopback bind host.
    assert mcp._build_mcp_transport_security() is None

    monkeypatch.setenv(mcp_auth.HOSTNAME_ENV, "rag.example.com")
    monkeypatch.setenv(
        mcp_auth.EXTRA_ALLOWED_HOSTS_ENV,
        "rag-mcp-server-mcp:9090, rag-mcp-server-mcp.ns.svc.cluster.local:*",
    )
    settings = mcp._build_mcp_transport_security()
    assert settings is not None
    assert settings.enable_dns_rebinding_protection is True
    assert "rag.example.com" in settings.allowed_hosts
    assert "rag-mcp-server-mcp:9090" in settings.allowed_hosts
    assert "rag-mcp-server-mcp.ns.svc.cluster.local:*" in settings.allowed_hosts
    assert "localhost:*" in settings.allowed_hosts and "127.0.0.1:*" in settings.allowed_hosts
    assert settings.allowed_origins == ["https://rag.example.com"]


def test_build_mcp_transport_security_delegates_to_fleet_helper(monkeypatch):
    sentinel = object()
    monkeypatch.setattr(mcp_auth, "transport_security_from_env", lambda: sentinel)
    assert mcp._build_mcp_transport_security() is sentinel


def test_transport_security_wired_into_both_transports():
    src = inspect.getsource(mcp.main)
    assert "_build_mcp_transport_security()" in src
    assert src.count("transport_security=_mcp_transport_security") == 2
    assert src.count("host=args.host") >= 2
    # The hardcoded protection-off assignment is gone (replaced by the helper).
    module_src = inspect.getsource(mcp)
    assert "_mcp_transport_security = _build_mcp_transport_security()" in module_src
    assert "_mcp_transport_security = TransportSecuritySettings" not in module_src
    module_settings = mcp._mcp_transport_security
    assert module_settings is None or module_settings.enable_dns_rebinding_protection is True


# ===========================================================================
# 4 · perf M2 — media URL policy offloaded off the event-loop thread
# ===========================================================================


def test_media_url_policy_runs_off_the_event_loop_thread(monkeypatch):
    seen = {}

    def fake_policy(url):
        seen["thread"] = threading.get_ident()
        seen["url"] = url

    monkeypatch.setattr(dm_module, "_check_media_url_policy", fake_policy)

    async def run():
        seen["loop"] = threading.get_ident()
        await mcp._acheck_media_url_policy("http://example.test/a.jpg")

    asyncio.run(run())
    assert seen["url"] == "http://example.test/a.jpg"
    assert seen["thread"] != seen["loop"], "the blocking policy must not run on the event-loop thread"


def test_media_policy_value_error_maps_to_tool_error_at_the_sites(monkeypatch):
    def reject(url):
        raise ValueError("blocked host")

    monkeypatch.setattr(dm_module, "_check_media_url_policy", reject)

    # inspect_media: offloaded check before the offload body, same message.
    with pytest.raises(mcp.ToolError, match="media_url rejected: blocked host"):
        asyncio.run(mcp.inspect_media(media_url="http://example.test/a.jpg"))

    # search_memory: memory-media message preserved.
    class _DM:
        def get_dataset(self, name, sync_count=True):
            return {"name": name, "document_count": 0}

        def has_password_fresh(self, name):
            return False

        def _get_rag(self, name):
            return _FakeRetrievalRag([])

    monkeypatch.setattr(mcp, "get_manager", lambda: _DM(), raising=False)
    monkeypatch.setattr(mcp, "_resolve_and_unlock", lambda dm_, name, pw: None, raising=False)
    with pytest.raises(mcp.ToolError, match="Memory media rejected: blocked host"):
        asyncio.run(
            mcp.search_memory(query="q", image="http://example.test/a.jpg", dataset_name="mem")
        )


# ===========================================================================
# 5 · sec-code #9 — has_password_fresh for authorization decisions
# ===========================================================================


class _PasswordDM:
    def __init__(self, *, fresh=True, cached=False):
        self._fresh = fresh
        self._cached = cached
        self.fresh_calls = 0
        self.cached_calls = 0

    def get_dataset(self, name, sync_count=True):
        return {"name": name}

    def has_password(self, name):
        self.cached_calls += 1
        return self._cached

    def has_password_fresh(self, name):
        self.fresh_calls += 1
        return self._fresh

    def verify_password(self, name, password):
        return False


def test_check_unlocked_or_password_uses_fresh_protection_status(monkeypatch):
    dm = _PasswordDM(fresh=True, cached=False)
    with pytest.raises(mcp.ToolError, match="Incorrect password"):
        mcp._check_unlocked_or_password(dm, "ds", None)
    assert dm.fresh_calls >= 1
    assert dm.cached_calls == 0

    dm_public = _PasswordDM(fresh=False, cached=True)
    assert mcp._check_unlocked_or_password(dm_public, "ds2", None) is None
    assert dm_public.fresh_calls >= 1


def test_unlock_dataset_uses_fresh_protection_status(monkeypatch):
    dm = _PasswordDM(fresh=True, cached=False)
    monkeypatch.setattr(mcp, "get_manager", lambda: dm, raising=False)
    mcp._mcp_pw_fail_buckets.clear()
    with pytest.raises(mcp.ToolError, match="Incorrect password"):
        asyncio.run(mcp.unlock_dataset("ds", "wrong-password"))
    assert dm.fresh_calls >= 1, "a stale cached False must not skip the password requirement"


def test_has_password_fresh_falls_back_for_duck_typed_stubs():
    class _CachedOnly:
        def has_password(self, name):
            return True

    assert mcp._has_password_fresh(_CachedOnly(), "ds") is True


# ===========================================================================
# 6 · feat-surface #4 — search_memory exposes memory_id (delete_memory handle)
# ===========================================================================


class _FakeRetrievalRag:
    def __init__(self, docs):
        self.vlm = None
        self.reranker = None
        self._postprocessor = None
        self._docs = docs
        self.calls = []

    async def aretrieve(self, query, **kwargs):
        self.calls.append({"query": query, **kwargs})
        out = []
        for doc in self._docs:
            d = dict(doc)
            # Emulate rag_system's private point-id stripper / keeper contract.
            if not kwargs.get("keep_point_ids"):
                d.pop("_point_id", None)
            out.append((d, 0.9))
        return out


def test_memory_search_surfaces_memory_id_and_strips_private_point_id():
    rag = _FakeRetrievalRag(
        [
            {"text": "first memory", "_point_id": "pt-1"},
            {"text": "second memory", "_point_id": "pt-2"},
        ]
    )
    out = asyncio.run(
        mcp._arun_retrieval(
            rag, "memories", "q", "q", 5, False, 3, ["text"], None, None, keep_point_ids=True
        )
    )
    payload = json.loads(out)
    assert [r["memory_id"] for r in payload["results"]] == ["pt-1", "pt-2"]
    assert all("_point_id" not in r for r in payload["results"])
    assert "pt-1" not in payload["context"]
    # The kwarg reaches aretrieve when (and only when) requested.
    assert rag.calls[0].get("keep_point_ids") is True


def test_non_memory_search_output_is_unchanged():
    rag = _FakeRetrievalRag([{"text": "doc", "_point_id": "pt-9"}])
    out = asyncio.run(
        mcp._arun_retrieval(rag, "docs", "q", "q", 5, False, 3, ["text"], None, None)
    )
    payload = json.loads(out)
    assert "keep_point_ids" not in rag.calls[0]
    assert "memory_id" not in payload["results"][0]
    assert "_point_id" not in payload["results"][0]


def test_search_memory_passes_keep_point_ids_through(monkeypatch):
    captured = {}

    async def fake_arun(*args, **kwargs):
        captured.update(kwargs)
        captured["args"] = args
        return "{}"

    class _DM:
        def get_dataset(self, name, sync_count=True):
            return {"name": name, "document_count": 0}

        def has_password_fresh(self, name):
            return False

        def _get_rag(self, name):
            return _FakeRetrievalRag([])

    monkeypatch.setattr(mcp, "_arun_retrieval", fake_arun)
    monkeypatch.setattr(mcp, "get_manager", lambda: _DM(), raising=False)
    monkeypatch.setattr(mcp, "_resolve_and_unlock", lambda dm_, name, pw: None, raising=False)

    asyncio.run(mcp.search_memory(query="q", dataset_name="mem"))
    assert captured.get("keep_point_ids") is True
    assert captured["args"][1] == "mem"


# ===========================================================================
# 7 · feat-surface §3 — MCP agentic trace at top level, stripped per-doc
# ===========================================================================

_TRACE = {
    "rounds": 2,
    "queries": ["q", "rewritten q"],
    "new_doc_ids": ["d2"],
    "judge_verdicts": [{"sufficient": False}],
    "stop_reason": "sufficient",
    "elapsed_s": 0.01,
}


def test_formatter_surfaces_top_level_agentic_block_and_strips_per_doc():
    doc = {
        "text": "first hit",
        "_point_id": "pt-1",
        "_agentic": _TRACE,
        "metadata": {"_agentic": _TRACE, "source": "x"},
    }
    payload = mcp._format_retrieval_result("ds", [doc], [dict(doc)], [0.9], None)
    assert payload["agentic"] == _TRACE
    assert "_agentic" not in payload["results"][0]
    assert payload["results"][0]["metadata"].get("_agentic") is None
    assert payload["results"][0]["metadata"]["source"] == "x"


def test_formatter_reads_agentic_trace_from_metadata_too():
    doc = {"text": "hit", "metadata": {"_agentic": _TRACE, "source": "y"}}
    payload = mcp._format_retrieval_result("ds", [doc], [dict(doc)], [0.9], None)
    assert payload["agentic"] == _TRACE
    assert "_agentic" not in payload["results"][0]["metadata"]
    assert payload["results"][0]["metadata"]["source"] == "y"


def test_arun_retrieval_agentic_surfaces_the_trace():
    rag = _FakeRetrievalRag([{"text": "hit", "_agentic": _TRACE}])
    out = asyncio.run(
        mcp._arun_retrieval(
            rag, "ds", "q", "q", 5, False, 3, ["text"], None, None, agentic=True, agentic_max_rounds=2
        )
    )
    payload = json.loads(out)
    assert payload["agentic"] == _TRACE
    assert "_agentic" not in payload["results"][0]


def test_non_agentic_payload_has_no_agentic_block():
    rag = _FakeRetrievalRag([{"text": "hit"}])
    out = asyncio.run(
        mcp._arun_retrieval(rag, "ds", "q", "q", 5, False, 3, ["text"], None, None)
    )
    assert "agentic" not in json.loads(out)


# ===========================================================================
# 8 · feat-surface — consolidate_memories wording matches report-only archive
# ===========================================================================


def test_consolidate_memories_docstring_and_note_state_report_only_archive(monkeypatch):
    doc = mcp.consolidate_memories.__doc__ or ""
    assert "report-only" in doc.lower()
    assert "no access counter" in doc.lower() or "no server-written access" in doc.lower()

    monkeypatch.setattr(mcp, "_memory_tool_dataset", lambda dataset_name, password: (object(), "mem"))
    monkeypatch.setattr(mcp, "_scroll_memory_rows", lambda dm, ds, *a, **k: ([], None))
    with _as(None):
        out = json.loads(asyncio.run(mcp.consolidate_memories(dry_run=False)))
    assert out["stats"]["archive_report_only"] is True
    assert "report-only" in out["note"].lower()
    assert out["apply"]["archived"] == 0
