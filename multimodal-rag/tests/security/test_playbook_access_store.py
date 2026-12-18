"""Shared playbooks (Feature A) — access-store binding + MCP resolution/gates.

Two layers, both offline:

* **store** (src/multimodal_rag/utils/access_store.py) — the per-identity
  PLAYBOOK binding: feature flag (RAG_PLAYBOOKS_ENABLED, default ON),
  deployment default (RAG_PLAYBOOK_DEFAULT), stored explicit binding,
  fail-soft resolution, the narrow default-store read-to-bind allowance, and
  the stats/coexistence guarantees with the memory (★) binding.
* **MCP resolution + gates** (src/multimodal_rag/mcp_server.py) — the
  two-scope resolution helpers (_resolve_playbook_dataset /
  _resolve_playbook_password / _playbook_scope_plan), the narrow
  _require_playbook_write allowance (default playbook dataset: readable is
  enough; custom dataset: normal write access), the prompt-injection guard
  (an explicit dataset_name must not disagree with a resolved playbook
  binding), the set_playbook_dataset tool, and the memory_status additions.

Run::

    pytest tests/security/test_playbook_access_store.py -q
"""

import asyncio
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import multimodal_rag.mcp_server as mcp
import multimodal_rag.utils.access_store as acc
import multimodal_rag.utils.clients_registry as cr


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    """Fresh store dir + clean env for every test (store OFF unless enabled)."""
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
    acc._mtime_cache.clear()
    cr._PUBLIC_META_CACHE.clear()
    cr._CREATED_BY_CACHE.clear()
    mcp._unlocked.clear()
    mcp._playbook_password_ctx.set(None)
    mcp._memory_password_ctx.set(None)
    mcp._memory_dataset_ctx.set(None)
    yield
    acc._mtime_cache.clear()
    cr._PUBLIC_META_CACHE.clear()
    cr._CREATED_BY_CACHE.clear()
    mcp._playbook_password_ctx.set(None)
    mcp._memory_password_ctx.set(None)
    mcp._memory_dataset_ctx.set(None)


def _client(name="alice", datasets=frozenset(), grants=None):
    return cr.Identity(kind="client", name=name, datasets=frozenset(datasets), grants=grants)


def _admin():
    return cr.Identity(kind="admin", name=None, datasets=None)


@contextmanager
def _as(identity):
    """Bind *identity* as the current D15 request identity."""
    token = cr.set_current_identity(identity)
    try:
        yield identity
    finally:
        cr.reset_current_identity(token)
        mcp._playbook_password_ctx.set(None)
        mcp._memory_password_ctx.set(None)
        mcp._memory_dataset_ctx.set(None)


def _meta(tmp_path, name, **meta):
    """Write a dataset's meta.json (so public/writability predicates are real)."""
    ds_dir = tmp_path / "datasets" / name
    ds_dir.mkdir(parents=True, exist_ok=True)
    (ds_dir / "meta.json").write_text(json.dumps(meta))
    cr._PUBLIC_META_CACHE.clear()
    cr._CREATED_BY_CACHE.clear()


# ===========================================================================
# Store layer
# ===========================================================================


def test_playbooks_enabled_defaults_on_and_parses_off_values(monkeypatch):
    """Feature default ON; only an explicit 0/false/no/off disables it."""
    assert acc.playbooks_enabled() is True
    for falsy in ("0", "false", "no", "off", "FALSE", " no "):
        monkeypatch.setenv(acc.PLAYBOOKS_ENABLED_ENV, falsy)
        assert acc.playbooks_enabled() is False, falsy
    monkeypatch.delenv(acc.PLAYBOOKS_ENABLED_ENV)
    for truthy in ("1", "true", "yes", "on", "garbage"):
        monkeypatch.setenv(acc.PLAYBOOKS_ENABLED_ENV, truthy)
        assert acc.playbooks_enabled() is True, truthy


def test_playbook_default_strips_and_is_none_when_unset(monkeypatch):
    assert acc.playbook_default() is None
    monkeypatch.setenv(acc.PLAYBOOK_DEFAULT_ENV, "   ")
    assert acc.playbook_default() is None
    monkeypatch.setenv(acc.PLAYBOOK_DEFAULT_ENV, " team-playbooks ")
    assert acc.playbook_default() == "team-playbooks"


def test_playbook_binding_empty_for_admin_none_and_store_off(tmp_path, monkeypatch):
    """Same admin/None/store-off semantics as the memory helpers."""
    ident = _client("alice", {"pb"})
    (tmp_path / "access").mkdir(parents=True, exist_ok=True)
    (tmp_path / "access" / "alice.json").write_text(json.dumps({"playbook_dataset": "pb"}))
    assert acc.playbook_binding_for(None) == ""
    assert acc.playbook_binding_for(_admin()) == ""
    assert acc.playbook_binding_for(ident) == ""  # store OFF -> inert
    monkeypatch.setenv(acc.STORE_ENV, "1")
    assert acc.playbook_binding_for(ident) == "pb"
    assert acc.playbook_binding_for(_admin()) == ""
    assert acc.playbook_binding_for(None) == ""


def test_playbook_binding_roundtrip_and_stats(tmp_path, monkeypatch):
    monkeypatch.setenv(acc.STORE_ENV, "1")
    ident = _client("alice", {"my-playbooks"})
    _meta(tmp_path, "my-playbooks")  # non-public, ACL-granted -> writable
    assert acc.playbook_dataset_for(ident, "team-playbooks") == "team-playbooks"  # unbound -> fallback

    assert acc.set_playbook_dataset(ident, "my-playbooks") == "my-playbooks"
    assert acc.playbook_binding_for(ident) == "my-playbooks"
    assert acc.playbook_dataset_for(ident, "team-playbooks") == "my-playbooks"

    st = acc.stats(ident)
    assert st["playbook_dataset"] == "my-playbooks"
    # Existing stats keys are all preserved.
    assert {"enabled", "selections", "memory_dataset", "with_password"} <= set(st)
    assert st["memory_dataset"] is None and st["enabled"] is True

    # Persisted to the per-identity store file (0600 like the rest of the store).
    path = Path(os.environ["DATA_PATH"]) / "access" / "alice.json"
    assert json.loads(path.read_text())["playbook_dataset"] == "my-playbooks"

    # Clearing returns to the deployment fallback.
    assert acc.set_playbook_dataset(ident, None) is None
    assert acc.playbook_binding_for(ident) == ""
    assert acc.playbook_dataset_for(ident, "team-playbooks") == "team-playbooks"
    assert acc.stats(ident)["playbook_dataset"] is None


def test_playbook_binding_requires_accessibility(tmp_path, monkeypatch):
    monkeypatch.setenv(acc.STORE_ENV, "1")
    ident = _client("alice")
    _meta(tmp_path, "not-mine")
    with pytest.raises(acc.SelectionDenied, match="not accessible"):
        acc.set_playbook_dataset(ident, "not-mine")
    assert acc.playbook_binding_for(ident) == ""
    assert acc.stats(ident)["playbook_dataset"] is None


def test_playbook_binding_default_allowed_when_read_only(tmp_path, monkeypatch):
    """The narrow allowance: the deployment default is bindable on READ access."""
    monkeypatch.setenv(acc.STORE_ENV, "1")
    monkeypatch.setenv(acc.PLAYBOOK_DEFAULT_ENV, "team-playbooks")
    _meta(tmp_path, "team-playbooks", public=True)
    ident = _client("alice")  # no ACL grant: the public global is readable, ro
    assert acc.dataset_allowed(ident, "team-playbooks") is True
    assert acc.dataset_write_allowed(ident, "team-playbooks") is False

    assert acc.set_playbook_dataset(ident, "team-playbooks") == "team-playbooks"
    assert acc.playbook_binding_for(ident) == "team-playbooks"

    # A read-only dataset that is NOT the deployment default is refused.
    _meta(tmp_path, "other-public", public=True)
    with pytest.raises(acc.SelectionDenied, match="read-only"):
        acc.set_playbook_dataset(ident, "other-public")
    assert acc.playbook_binding_for(ident) == "team-playbooks"


def test_playbook_binding_custom_dataset_needs_write_access(tmp_path, monkeypatch):
    monkeypatch.setenv(acc.STORE_ENV, "1")
    _meta(tmp_path, "my-pb")
    ro = _client("alice", {"my-pb"}, grants={"my-pb": "ro"})
    with pytest.raises(acc.SelectionDenied, match="read-only"):
        acc.set_playbook_dataset(ro, "my-pb")
    assert acc.playbook_binding_for(ro) == ""

    rw = _client("alice", {"my-pb"}, grants={"my-pb": "rw"})
    assert acc.set_playbook_dataset(rw, "my-pb") == "my-pb"


def test_playbook_binding_feature_disabled_refuses_bind_and_clear(tmp_path, monkeypatch):
    """Feature OFF: both binding and clearing are refused, and resolution is None."""
    monkeypatch.setenv(acc.STORE_ENV, "1")
    _meta(tmp_path, "my-pb")
    ident = _client("alice", {"my-pb"})
    assert acc.set_playbook_dataset(ident, "my-pb") == "my-pb"

    monkeypatch.setenv(acc.PLAYBOOKS_ENABLED_ENV, "0")
    _meta(tmp_path, "my-pb-2")
    ident2 = _client("alice", {"my-pb", "my-pb-2"})
    with pytest.raises(acc.SelectionDenied, match="not enabled"):
        acc.set_playbook_dataset(ident2, "my-pb-2")
    with pytest.raises(acc.SelectionDenied, match="not enabled"):
        acc.set_playbook_dataset(ident2, None)
    # The stored binding is untouched (inert while disabled) and still reported.
    assert acc.playbook_binding_for(ident2) == "my-pb"
    assert acc.stats(ident2)["playbook_dataset"] == "my-pb"
    # Resolution is None while the feature is off — even with a fallback.
    assert acc.playbook_dataset_for(ident2, "team-playbooks") is None
    assert acc.playbook_dataset_for(_admin(), "team-playbooks") is None
    assert acc.playbook_dataset_for(None, "team-playbooks") is None


def test_playbook_binding_admin_none_and_store_off_refused(tmp_path, monkeypatch):
    with pytest.raises(acc.SelectionDenied, match="per-user API keys"):
        acc.set_playbook_dataset(None, "x")
    with pytest.raises(acc.SelectionDenied, match="per-user API keys"):
        acc.set_playbook_dataset(_admin(), "x")
    monkeypatch.setenv(acc.STORE_ENV, "1")
    with pytest.raises(acc.SelectionDenied, match="per-user API keys"):
        acc.set_playbook_dataset(_admin(), "x")
    monkeypatch.delenv(acc.STORE_ENV)
    with pytest.raises(acc.SelectionDenied, match="RAG_ACCESS_STORE"):
        acc.set_playbook_dataset(_client("alice"), "x")


def test_playbook_binding_fails_soft_when_acl_shrinks(tmp_path, monkeypatch):
    monkeypatch.setenv(acc.STORE_ENV, "1")
    _meta(tmp_path, "my-pb")
    ident = _client("alice", {"my-pb"})
    acc.set_playbook_dataset(ident, "my-pb")

    # ACL shrinks (same name, no grants): the binding is ignored -> fallback.
    shrunk = _client("alice")
    assert acc.playbook_binding_for(shrunk) == "my-pb"  # stored value is still readable
    assert acc.playbook_dataset_for(shrunk, "team-playbooks") == "team-playbooks"
    assert acc.playbook_dataset_for(shrunk, None) is None
    # The fallback is passed through as given; accessibility of the fallback is
    # checked by the caller (MCP / REST) so an unreachable default is never
    # advertised as effective.
    assert acc.playbook_dataset_for(shrunk, "unreachable-default") == "unreachable-default"


def test_playbook_binding_coexists_with_memory_binding(tmp_path, monkeypatch):
    monkeypatch.setenv(acc.STORE_ENV, "1")
    _meta(tmp_path, "my-mem")
    _meta(tmp_path, "my-pb")
    ident = _client("alice", {"my-mem", "my-pb"})
    acc.set_memory_dataset(ident, "my-mem")
    acc.set_playbook_dataset(ident, "my-pb")
    st = acc.stats(ident)
    assert st["memory_dataset"] == "my-mem"
    assert st["playbook_dataset"] == "my-pb"

    acc.set_playbook_dataset(ident, None)
    st = acc.stats(ident)
    assert st["memory_dataset"] == "my-mem"  # clearing playbooks never touches the ★
    assert st["playbook_dataset"] is None
    assert acc.memory_dataset_for(ident, "fallback") == "my-mem"


def test_stats_without_store_keeps_existing_keys_and_adds_playbook_key(monkeypatch):
    st = acc.stats(_client("alice"))
    assert st == {"enabled": False, "selections": 0, "memory_dataset": None, "playbook_dataset": None}
    st_none = acc.stats(None)
    assert st_none["playbook_dataset"] is None
    assert "memory_dataset" in st_none


# ===========================================================================
# MCP resolution helpers
# ===========================================================================


def test_resolve_playbook_dataset_default_and_explicit_binding(tmp_path, monkeypatch):
    monkeypatch.setenv(acc.STORE_ENV, "1")
    monkeypatch.setenv(acc.PLAYBOOK_DEFAULT_ENV, "team-playbooks")
    _meta(tmp_path, "team-playbooks", public=True)
    alice = _client("alice")
    with _as(alice):
        assert mcp._resolve_playbook_dataset() == "team-playbooks"
        # An agreeing explicit arg is redundant, not conflicting.
        assert mcp._resolve_playbook_dataset("team-playbooks") == "team-playbooks"

    _meta(tmp_path, "my-pb")
    bound = _client("alice", {"my-pb"})
    acc.set_playbook_dataset(bound, "my-pb")
    with _as(bound):
        assert mcp._resolve_playbook_dataset() == "my-pb"
        assert mcp._resolve_playbook_dataset("my-pb") == "my-pb"


def test_resolve_playbook_dataset_refuses_a_disagreeing_explicit_arg(tmp_path, monkeypatch):
    """Prompt-injection guard: an explicit dataset_name cannot retarget the read."""
    monkeypatch.setenv(acc.STORE_ENV, "1")
    monkeypatch.setenv(acc.PLAYBOOK_DEFAULT_ENV, "team-playbooks")
    _meta(tmp_path, "team-playbooks", public=True)
    _meta(tmp_path, "other")
    with (
        _as(_client("alice", {"team-playbooks", "other"})),
        pytest.raises(mcp.ToolError, match="does not match your playbook binding"),
    ):
        mcp._resolve_playbook_dataset("other")


def test_resolve_playbook_dataset_explicit_only_when_nothing_resolved(tmp_path, monkeypatch):
    monkeypatch.setenv(acc.STORE_ENV, "1")
    _meta(tmp_path, "custom")
    with _as(_client("alice", {"custom"})):
        assert mcp._resolve_playbook_dataset() is None
        assert mcp._resolve_playbook_dataset("custom") == "custom"


def test_resolve_playbook_dataset_inaccessible_default_is_not_effective(tmp_path, monkeypatch):
    """A default the caller cannot read never resolves (store-off client path too)."""
    monkeypatch.setenv(acc.STORE_ENV, "1")
    monkeypatch.setenv(acc.PLAYBOOK_DEFAULT_ENV, "secret-team")
    _meta(tmp_path, "secret-team")  # not public, not granted
    alice = _client("alice", {"allowed"})
    _meta(tmp_path, "allowed")
    with _as(alice):
        assert mcp._resolve_playbook_dataset() is None
        # Nothing resolved -> an explicit arg is allowed (the ACL gate still runs
        # in the tool; resolution alone never grants access).
        assert mcp._resolve_playbook_dataset("allowed") == "allowed"
        assert mcp._resolve_playbook_dataset("forbidden") == "forbidden"
        with pytest.raises(mcp.ToolError, match="not permitted"):
            mcp._require_dataset_acl("forbidden")

    # ...and an EXCLUDED default is not effective either (user's checked set wins).
    _meta(tmp_path, "team-playbooks", public=True)
    monkeypatch.setenv(acc.PLAYBOOK_DEFAULT_ENV, "team-playbooks")
    bob = _client("bob")
    with _as(bob):
        assert acc.dataset_allowed(bob, "team-playbooks") is True
        assert mcp._resolve_playbook_dataset() == "team-playbooks"
        acc.deselect_dataset(bob, "team-playbooks")  # records an exclusion
        assert acc.dataset_allowed(bob, "team-playbooks") is False
        assert mcp._resolve_playbook_dataset() is None


def test_resolve_playbook_dataset_store_off_still_checks_read_access(tmp_path, monkeypatch):
    """Store OFF: playbook_dataset_for returns the fallback as given; MCP checks access."""
    monkeypatch.setenv(acc.PLAYBOOK_DEFAULT_ENV, "team-playbooks")
    _meta(tmp_path, "team-playbooks")  # non-public
    with _as(_client("alice")):  # no grant -> cannot read
        assert mcp._resolve_playbook_dataset() is None
    _meta(tmp_path, "team-playbooks", public=True)  # public global -> readable
    with _as(_client("alice")):
        assert mcp._resolve_playbook_dataset() == "team-playbooks"


def test_resolve_playbook_dataset_feature_disabled_is_none(tmp_path, monkeypatch):
    monkeypatch.setenv(acc.STORE_ENV, "1")
    monkeypatch.setenv(acc.PLAYBOOK_DEFAULT_ENV, "team-playbooks")
    _meta(tmp_path, "team-playbooks", public=True)
    monkeypatch.setenv(acc.PLAYBOOKS_ENABLED_ENV, "0")
    with _as(_client("alice")):
        assert mcp._resolve_playbook_dataset() is None
        assert mcp._resolve_playbook_dataset("team-playbooks") is None
    with _as(None):
        assert mcp._resolve_playbook_dataset() is None


def test_resolve_playbook_password_chain(tmp_path, monkeypatch):
    """explicit -> header -> saved selection -> RAG_PLAYBOOK_PASSWORD -> RAG_MEMORY_PASSWORD."""
    monkeypatch.setenv(acc.STORE_ENV, "1")
    _meta(tmp_path, "team-playbooks", public=True)
    alice = _client("alice")
    with _as(alice):
        acc.select_dataset(alice, "team-playbooks", password="saved-pw")
        # 1. explicit arg wins over everything.
        assert mcp._resolve_playbook_password("explicit", "team-playbooks") == "explicit"
        # 3. saved selection password (no header / no env).
        assert mcp._resolve_playbook_password(None, "team-playbooks") == "saved-pw"
        # 2. header beats the saved selection.
        tok = mcp._memory_password_ctx.set("header-pw")
        try:
            assert mcp._resolve_playbook_password(None, "team-playbooks") == "header-pw"
        finally:
            mcp._memory_password_ctx.reset(tok)

    bob = _client("bob")  # no saved selection
    monkeypatch.setenv("RAG_PLAYBOOK_PASSWORD", "env-pb")
    monkeypatch.setenv("RAG_MEMORY_PASSWORD", "env-mem")
    with _as(bob):
        assert mcp._resolve_playbook_password(None, "team-playbooks") == "env-pb"
    monkeypatch.delenv("RAG_PLAYBOOK_PASSWORD")
    with _as(bob):
        # Legacy single-user fallback: RAG_MEMORY_PASSWORD is the last source.
        assert mcp._resolve_playbook_password(None, "team-playbooks") == "env-mem"
    monkeypatch.delenv("RAG_MEMORY_PASSWORD")
    with _as(bob):
        assert mcp._resolve_playbook_password(None, "team-playbooks") is None


def test_resolve_playbook_dataset_caches_the_resolved_password(tmp_path, monkeypatch):
    monkeypatch.setenv(acc.STORE_ENV, "1")
    monkeypatch.setenv(acc.PLAYBOOK_DEFAULT_ENV, "team-playbooks")
    monkeypatch.setenv("RAG_PLAYBOOK_PASSWORD", "env-pb")
    _meta(tmp_path, "team-playbooks", public=True)
    with _as(_client("bob")):
        assert mcp._resolve_playbook_dataset() == "team-playbooks"
        assert mcp._playbook_password_for(None) == "env-pb"
        assert mcp._playbook_password_ctx.get() == "env-pb"


# ===========================================================================
# Narrow playbook-write gate
# ===========================================================================


def test_require_playbook_write_narrow_default_store_allowance(tmp_path, monkeypatch):
    """Default store: readable is enough. Custom dataset: normal write access."""
    monkeypatch.setenv(acc.STORE_ENV, "1")
    monkeypatch.setenv(acc.PLAYBOOK_DEFAULT_ENV, "team-playbooks")
    _meta(tmp_path, "team-playbooks", public=True)  # global -> readable, ro
    _meta(tmp_path, "custom-rw")
    _meta(tmp_path, "custom-ro", public=True)  # readable, ro, NOT the default
    alice = _client(
        "alice",
        {"team-playbooks", "custom-rw", "custom-ro"},
        grants={"team-playbooks": "ro", "custom-rw": "rw", "custom-ro": "ro"},
    )
    with _as(alice):
        assert mcp._require_playbook_write("team-playbooks") is None  # narrow allowance
        assert mcp._require_playbook_write("custom-rw") is None  # normal rw
        with pytest.raises(mcp.ToolError, match="read-only for this key"):
            mcp._require_playbook_write("custom-ro")
        with pytest.raises(mcp.ToolError, match="not permitted"):
            mcp._require_playbook_write("not-granted")
    # Admin and identity-less callers pass unchanged.
    with _as(_admin()):
        assert mcp._require_playbook_write("custom-ro") is None
    with _as(None):
        assert mcp._require_playbook_write("custom-ro") is None


def test_require_playbook_write_feature_disabled_removes_the_allowance(tmp_path, monkeypatch):
    """With shared playbooks disabled there is no default-store allowance left."""
    monkeypatch.setenv(acc.STORE_ENV, "1")
    monkeypatch.setenv(acc.PLAYBOOK_DEFAULT_ENV, "team-playbooks")
    _meta(tmp_path, "team-playbooks", public=True)
    monkeypatch.setenv(acc.PLAYBOOKS_ENABLED_ENV, "0")
    with _as(_client("alice")), pytest.raises(mcp.ToolError, match="read-only for this key"):
        mcp._require_playbook_write("team-playbooks")


# ===========================================================================
# Scope plan (shared-first, single read when both slots name one dataset)
# ===========================================================================


def test_playbook_scope_plan_matrix(monkeypatch):
    assert mcp._playbook_scope_plan(None, None) == []
    assert mcp._playbook_scope_plan("mem", None) == [("personal", "mem")]
    assert mcp._playbook_scope_plan(None, "team") == [("shared", "team")]
    assert mcp._playbook_scope_plan("mem", "team") == [("shared", "team"), ("personal", "mem")]
    # Same dataset, NOT the deployment default: opt-out / legacy explicit target
    # -> read once as PERSONAL (the narrow shared allowance does not apply).
    assert mcp._playbook_scope_plan("mem", "mem") == [("personal", "mem")]
    monkeypatch.setenv(acc.PLAYBOOK_DEFAULT_ENV, "team")
    assert mcp._playbook_scope_plan("team", "team") == [("shared", "team")]
    # Feature off can never earn the "shared" label.
    monkeypatch.setenv(acc.PLAYBOOKS_ENABLED_ENV, "0")
    assert mcp._playbook_scope_plan("team", "team") == [("personal", "team")]


# ===========================================================================
# memory_status additions + set_playbook_dataset tool
# ===========================================================================


class _FakeDM:
    def has_password(self, name):
        return False


def test_memory_status_adds_playbook_fields_without_changing_memory_ones(tmp_path, monkeypatch):
    monkeypatch.setenv(acc.STORE_ENV, "1")
    monkeypatch.setenv(acc.PLAYBOOK_DEFAULT_ENV, "team-playbooks")
    _meta(tmp_path, "team-playbooks", public=True)
    monkeypatch.setattr(mcp, "get_manager", lambda: _FakeDM())
    alice = _client("alice", {"mem"})  # ACL-granted personal dataset below
    with _as(alice):
        out = json.loads(asyncio.run(mcp.memory_status()))
        assert out["playbooks_enabled"] is True
        assert out["playbook_dataset"] == "team-playbooks"
        # No memory dataset resolves -> the historical early return, with the
        # playbook fields still reported.
        assert out["memory_available"] is False
        assert out["dataset"] is None
        assert "No memory dataset" in out["detail"]

        monkeypatch.setenv("MEMORY_DATASET", "mem")
        _meta(tmp_path, "mem")
        out = json.loads(asyncio.run(mcp.memory_status()))
        assert out["memory_available"] is True
        assert out["dataset"] == "mem"
        assert out["writable"] is True
        assert out["unlocked"] is True
        assert out["playbook_dataset"] == "team-playbooks"

    monkeypatch.setenv(acc.PLAYBOOKS_ENABLED_ENV, "0")
    monkeypatch.delenv("MEMORY_DATASET")
    with _as(_client("alice")):
        out = json.loads(asyncio.run(mcp.memory_status()))
        assert out["playbooks_enabled"] is False
        assert out["playbook_dataset"] is None


def test_set_playbook_dataset_tool_roundtrip_and_guards(tmp_path, monkeypatch):
    monkeypatch.setenv(acc.STORE_ENV, "1")
    monkeypatch.setenv(acc.PLAYBOOK_DEFAULT_ENV, "team-playbooks")
    _meta(tmp_path, "team-playbooks", public=True)
    alice = _client("alice")
    with _as(alice):
        out = asyncio.run(mcp.set_playbook_dataset(dataset_name="team-playbooks"))
        assert "bound" in out and "team-playbooks" in out
        assert acc.playbook_binding_for(alice) == "team-playbooks"
        out = asyncio.run(mcp.set_playbook_dataset())
        assert "cleared" in out
        assert acc.playbook_binding_for(alice) == ""

    with _as(_admin()), pytest.raises(mcp.ToolError, match="per-user API keys"):
        asyncio.run(mcp.set_playbook_dataset(dataset_name="team-playbooks"))
    with _as(None), pytest.raises(mcp.ToolError, match="per-user API keys"):
        asyncio.run(mcp.set_playbook_dataset(dataset_name="team-playbooks"))
    monkeypatch.setenv(acc.PLAYBOOKS_ENABLED_ENV, "0")
    with _as(alice), pytest.raises(mcp.ToolError, match="not enabled"):
        asyncio.run(mcp.set_playbook_dataset(dataset_name="team-playbooks"))


def test_set_playbook_dataset_tool_is_registered():
    names = [tool.name for tool in asyncio.run(mcp.mcp.list_tools())]
    assert "set_playbook_dataset" in names
    assert len(names) == 26
