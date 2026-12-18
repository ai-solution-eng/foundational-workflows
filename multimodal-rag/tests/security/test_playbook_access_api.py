"""REST API for the shared-playbook dataset binding (Feature A).

Covers the two /api/access surfaces from DESIGN.md:

* ``GET /api/access/selections`` adds ``playbooks_enabled``,
  ``playbook_default``, ``playbook_dataset`` (stored EXPLICIT binding) and
  ``playbook_effective`` (what the MCP playbook tools resolve), keeping the
  pre-existing keys unchanged.
* ``POST /api/access/playbook-dataset`` binds ``{"dataset": name}``,
  clears on omit/empty, uses the same per-user-key guard as the ★ memory
  binding (``_require_select_identity``), maps ``SelectionDenied`` to 409,
  and answers ``{status, message, playbook_dataset, playbook_effective}``.

The access store's playbook helpers live in ``access_store.py`` (owned by
rag-core, tested in tests/security/test_playbook_access_store.py); these tests
drive the REST handler through the real store with temp DATA_PATH + env
fixtures, mirroring tests/security/test_access_store.py.

Run::

    pytest tests/security/test_playbook_access_api.py -q
"""

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import multimodal_rag.api_server as api
import multimodal_rag.utils.access_store as acc
import multimodal_rag.utils.clients_registry as cr

# Contract spellings from DESIGN.md (asserted against access_store below).
PLAYBOOKS_ENABLED_ENV = "RAG_PLAYBOOKS_ENABLED"
PLAYBOOK_DEFAULT_ENV = "RAG_PLAYBOOK_DEFAULT"


# ---------------------------------------------------------------------------
# Fixtures: temp access store, alice (+bob) registry keys, public datasets
# ---------------------------------------------------------------------------
# Datasets in the fake world:
#   proj-playbooks — alice & bob hold a RW ACL grant → bindable
#   team-playbooks — public/global (read-only for everyone) → only bindable
#                    when it IS the deployment default (narrow allowance)
#   public-ds      — public/global (read-only) → not bindable by default
#   ro-ds          — alice holds a RO ACL grant → readable, not bindable
#   secret-default — no grant, not public → not accessible


def _write_public_meta(tmp_path, name: str) -> None:
    ds_dir = tmp_path / "datasets" / name
    ds_dir.mkdir(parents=True, exist_ok=True)
    (ds_dir / "meta.json").write_text(json.dumps({"public": True}), encoding="utf-8")


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    """Fresh store + registry under tmp; shared playbooks ON by default,
    no deployment default unless a test sets one."""
    monkeypatch.setenv("DATA_PATH", str(tmp_path))
    monkeypatch.setenv(acc.STORE_ENV, "1")
    monkeypatch.setenv(cr.CLIENTS_ENV, "alice:alice-key;bob:bob-key")
    monkeypatch.setenv(cr.ACLS_ENV, "alice:proj-playbooks:rw,ro-ds:ro;bob:proj-playbooks:rw")
    monkeypatch.delenv(acc.DENY_ENV, raising=False)
    monkeypatch.delenv(acc.MEMORY_DEFAULT_ENV, raising=False)
    # Feature A knobs: unset = feature ON (code default), no deployment default.
    monkeypatch.delenv(PLAYBOOKS_ENABLED_ENV, raising=False)
    monkeypatch.delenv(PLAYBOOK_DEFAULT_ENV, raising=False)
    for public in ("team-playbooks", "public-ds"):
        _write_public_meta(tmp_path, public)
    acc._mtime_cache.clear()
    cr._PUBLIC_META_CACHE.clear()
    cr._CREATED_BY_CACHE.clear()
    yield
    acc._mtime_cache.clear()
    cr._PUBLIC_META_CACHE.clear()
    cr._CREATED_BY_CACHE.clear()


@pytest.fixture
def rest_client(monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setattr(api, "_RAG_API_KEY", "deployment-key")
    api._UNLOCK_CACHE.clear()
    yield TestClient(api.app)
    api._UNLOCK_CACHE.clear()


def _selections(client, key: str = "alice-key"):
    r = client.get("/api/access/selections", headers={"X-RAG-Api-Key": key})
    assert r.status_code == 200, r.text
    return r.json()


def _bind(client, body, key: str = "alice-key"):
    return client.post("/api/access/playbook-dataset", json=body, headers={"X-RAG-Api-Key": key})


# ---------------------------------------------------------------------------
# Contract constants (access_store owns them; API tests pin the spellings)
# ---------------------------------------------------------------------------


def test_access_store_exposes_the_contract_env_names_and_helpers():
    assert acc.PLAYBOOKS_ENABLED_ENV == PLAYBOOKS_ENABLED_ENV
    assert acc.PLAYBOOK_DEFAULT_ENV == PLAYBOOK_DEFAULT_ENV
    for helper in (
        "playbooks_enabled",
        "playbook_default",
        "playbook_binding_for",
        "playbook_dataset_for",
        "set_playbook_dataset",
    ):
        assert callable(getattr(acc, helper, None)), f"access_store.{helper} missing"


# ---------------------------------------------------------------------------
# GET /api/access/selections — new fields, old keys kept
# ---------------------------------------------------------------------------


def test_selections_endpoint_keeps_existing_shape_and_adds_playbook_fields(rest_client):
    body = _selections(rest_client)
    for key in ("enabled", "selections", "memory_dataset"):
        assert key in body, f"pre-existing key {key!r} must be kept"
    assert body["enabled"] is True
    assert body["selections"] == {}
    assert body["memory_dataset"] is None
    # Feature on by default (env unset); no deployment default configured;
    # no explicit binding → nothing resolves.
    assert body["playbooks_enabled"] is True
    assert body["playbook_default"] is None
    assert body["playbook_dataset"] is None
    assert body["playbook_effective"] is None


def test_selections_reports_deployment_default_and_effective(rest_client, monkeypatch):
    monkeypatch.setenv(PLAYBOOK_DEFAULT_ENV, "team-playbooks")
    body = _selections(rest_client)
    assert body["playbook_default"] == "team-playbooks"
    assert body["playbook_dataset"] is None  # no EXPLICIT binding yet
    # The public/default store is readable by the caller → effective default.
    assert body["playbook_effective"] == "team-playbooks"


# ---------------------------------------------------------------------------
# POST /api/access/playbook-dataset — bind / clear round-trip
# ---------------------------------------------------------------------------


def test_bind_explicit_playbook_dataset_then_clear(rest_client):
    r = _bind(rest_client, {"dataset": "proj-playbooks"})
    assert r.status_code == 200, r.text
    body = r.json()
    # DESIGN response shape: exactly these four keys.
    assert set(body) == {"status", "message", "playbook_dataset", "playbook_effective"}
    assert body["status"] == "ok"
    assert body["playbook_dataset"] == "proj-playbooks"
    assert body["playbook_effective"] == "proj-playbooks"
    assert "proj-playbooks" in body["message"]

    sel = _selections(rest_client)
    assert sel["playbook_dataset"] == "proj-playbooks"
    assert sel["playbook_effective"] == "proj-playbooks"

    # Clear with an empty JSON object → explicit binding dropped.
    r = _bind(rest_client, {})
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body) == {"status", "message", "playbook_dataset", "playbook_effective"}
    assert body["playbook_dataset"] is None
    assert body["playbook_effective"] is None
    assert "cleared" in body["message"].lower()

    sel = _selections(rest_client)
    assert sel["playbook_dataset"] is None
    assert sel["playbook_effective"] is None


def test_clear_with_empty_string_or_null_or_no_body(rest_client):
    # Each clearing spelling first binds, then clears.
    for body in ({"dataset": ""}, {"dataset": None}, {}):
        assert _bind(rest_client, {"dataset": "proj-playbooks"}).status_code == 200
        r = _bind(rest_client, body)
        assert r.status_code == 200, (body, r.text)
        assert r.json()["playbook_dataset"] is None, body
        assert _selections(rest_client)["playbook_dataset"] is None, body

    # No request body at all (omit the field altogether).
    assert _bind(rest_client, {"dataset": "proj-playbooks"}).status_code == 200
    r = rest_client.post("/api/access/playbook-dataset", headers={"X-RAG-Api-Key": "alice-key"})
    assert r.status_code == 200, r.text
    assert r.json()["playbook_dataset"] is None
    assert _selections(rest_client)["playbook_dataset"] is None


def test_clear_returns_to_the_deployment_default(rest_client, monkeypatch):
    monkeypatch.setenv(PLAYBOOK_DEFAULT_ENV, "team-playbooks")
    # Unbound: following the deployment default.
    sel = _selections(rest_client)
    assert sel["playbook_default"] == "team-playbooks"
    assert sel["playbook_dataset"] is None
    assert sel["playbook_effective"] == "team-playbooks"

    # Explicit binding overrides the default.
    r = _bind(rest_client, {"dataset": "proj-playbooks"})
    assert r.status_code == 200, r.text
    assert r.json()["playbook_effective"] == "proj-playbooks"
    assert _selections(rest_client)["playbook_effective"] == "proj-playbooks"

    # Clear → back to the deployment default; the message names it.
    r = _bind(rest_client, {})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["playbook_dataset"] is None
    assert body["playbook_effective"] == "team-playbooks"
    assert "team-playbooks" in body["message"]
    sel = _selections(rest_client)
    assert sel["playbook_dataset"] is None
    assert sel["playbook_effective"] == "team-playbooks"


def test_binding_the_read_only_default_is_allowed(rest_client, monkeypatch):
    """The narrow shared-playbook allowance: the deployment default is bindable
    by any caller that can READ it — even when it is read-only (a public/global
    dataset)."""
    monkeypatch.setenv(PLAYBOOK_DEFAULT_ENV, "team-playbooks")
    r = _bind(rest_client, {"dataset": "team-playbooks"})
    assert r.status_code == 200, r.text
    assert r.json()["playbook_dataset"] == "team-playbooks"
    assert r.json()["playbook_effective"] == "team-playbooks"
    sel = _selections(rest_client)
    assert sel["playbook_dataset"] == "team-playbooks"
    assert sel["playbook_effective"] == "team-playbooks"


# ---------------------------------------------------------------------------
# Refusals → 409 with the caller-safe reason
# ---------------------------------------------------------------------------


def test_binding_read_only_non_default_is_refused(rest_client, monkeypatch):
    """A read-only dataset that is NOT the deployment default cannot be bound
    (mirrors the ★ rule "bind a dataset you can write")."""
    for name in ("ro-ds", "public-ds"):
        r = _bind(rest_client, {"dataset": name})
        assert r.status_code == 409, (name, r.text)
        detail = r.json()["detail"]
        assert name in detail
        assert "read-only" in detail.lower() or "writable" in detail.lower() or "write" in detail.lower()
    assert _selections(rest_client)["playbook_dataset"] is None


def test_binding_inaccessible_dataset_is_refused(rest_client):
    r = _bind(rest_client, {"dataset": "not-mine"})
    assert r.status_code == 409, r.text
    assert "not-mine" in r.json()["detail"]
    assert _selections(rest_client)["playbook_dataset"] is None


def test_binding_a_read_only_dataset_becomes_allowed_when_it_is_the_default(rest_client, monkeypatch):
    """Same dataset, same key: refused as a custom store, accepted as the
    deployment default (the allowance is tied to playbook_default())."""
    assert _bind(rest_client, {"dataset": "team-playbooks"}).status_code == 409
    monkeypatch.setenv(PLAYBOOK_DEFAULT_ENV, "team-playbooks")
    r = _bind(rest_client, {"dataset": "team-playbooks"})
    assert r.status_code == 200, r.text
    assert r.json()["playbook_dataset"] == "team-playbooks"


def test_inaccessible_default_is_not_reported_effective(rest_client, monkeypatch):
    """A default the caller cannot reach is NOT advertised as effective (the
    MCP resolver's "default (if allowed for this caller)" rule) — and it
    cannot be bound either."""
    monkeypatch.setenv(PLAYBOOK_DEFAULT_ENV, "secret-default")
    sel = _selections(rest_client)
    assert sel["playbook_default"] == "secret-default"
    assert sel["playbook_dataset"] is None
    assert sel["playbook_effective"] is None
    r = _bind(rest_client, {"dataset": "secret-default"})
    assert r.status_code == 409, r.text
    assert _selections(rest_client)["playbook_dataset"] is None


# ---------------------------------------------------------------------------
# Feature flag off / store off / admin key — graceful degradation
# ---------------------------------------------------------------------------


def test_feature_disabled_reports_off_and_refuses_bindings(rest_client, monkeypatch):
    monkeypatch.setenv(PLAYBOOKS_ENABLED_ENV, "0")
    sel = _selections(rest_client)
    assert sel["enabled"] is True  # access store itself is still on
    assert sel["playbooks_enabled"] is False
    assert sel["playbook_dataset"] is None
    assert sel["playbook_effective"] is None
    r = _bind(rest_client, {"dataset": "proj-playbooks"})
    assert r.status_code == 409, r.text
    assert "playbook" in r.json()["detail"].lower()
    assert _selections(rest_client)["playbook_dataset"] is None


def test_feature_disabled_keeps_a_stored_binding_inert(rest_client, monkeypatch):
    """Turning the feature off after a binding was stored: the stored explicit
    binding is reported as stored but NOTHING resolves (effective is null),
    and no new binding can be written."""
    assert _bind(rest_client, {"dataset": "proj-playbooks"}).status_code == 200
    monkeypatch.setenv(PLAYBOOKS_ENABLED_ENV, "0")
    sel = _selections(rest_client)
    assert sel["playbooks_enabled"] is False
    assert sel["playbook_dataset"] == "proj-playbooks"  # stored, never effective while off
    assert sel["playbook_effective"] is None
    # A stored binding is inert for resolution; clearing is still refused while
    # the feature is off, so the binding cannot be silently mutated.
    r = _bind(rest_client, {"dataset": "public-ds"})
    assert r.status_code == 409, r.text


def test_feature_enabled_values_are_truthy_parsed(rest_client, monkeypatch):
    """The API surfaces the access store's flag parsing: 0/false/no/off disable."""
    for off in ("0", "false", "FALSE", "no", "off"):
        monkeypatch.setenv(PLAYBOOKS_ENABLED_ENV, off)
        assert _selections(rest_client)["playbooks_enabled"] is False, off
    for on in ("1", "true", "yes", "on"):
        monkeypatch.setenv(PLAYBOOKS_ENABLED_ENV, on)
        assert _selections(rest_client)["playbooks_enabled"] is True, on


def test_access_store_off_reports_feature_fields_and_refuses_binding(rest_client, monkeypatch):
    """Store off: the selection endpoint still answers (enabled=false) and the
    playbook fields are present (feature flag is independent); binding is
    refused with the store-off reason."""
    monkeypatch.delenv(acc.STORE_ENV, raising=False)
    sel = _selections(rest_client)
    assert sel["enabled"] is False
    assert sel["selections"] == {}
    assert sel["memory_dataset"] is None
    assert sel["playbook_dataset"] is None
    assert sel["playbooks_enabled"] is True
    assert sel["playbook_default"] is None
    assert sel["playbook_effective"] is None
    r = _bind(rest_client, {"dataset": "proj-playbooks"})
    assert r.status_code == 409, r.text
    assert "RAG_ACCESS_STORE" in r.json()["detail"]


def test_admin_key_is_refused_for_binding(rest_client, monkeypatch):
    r = _bind(rest_client, {"dataset": "proj-playbooks"}, key="deployment-key")
    assert r.status_code == 409, r.text
    assert "per-user" in r.json()["detail"].lower() or "api keys" in r.json()["detail"].lower()
    # Admin keys have no per-key binding; no default configured → nothing resolves.
    sel = _selections(rest_client, key="deployment-key")
    assert sel["playbook_dataset"] is None
    assert sel["playbook_effective"] is None


def test_admin_key_effective_is_the_deployment_default(rest_client, monkeypatch):
    monkeypatch.setenv(PLAYBOOK_DEFAULT_ENV, "team-playbooks")
    sel = _selections(rest_client, key="deployment-key")
    assert sel["playbook_dataset"] is None
    assert sel["playbook_default"] == "team-playbooks"
    assert sel["playbook_effective"] == "team-playbooks"


# ---------------------------------------------------------------------------
# Fail-soft resolution + per-identity isolation
# ---------------------------------------------------------------------------


def test_binding_falls_back_to_default_when_the_bound_dataset_becomes_inaccessible(rest_client, monkeypatch):
    """D16's checked set is authoritative: deselecting the bound dataset hides
    it from the caller.  The stored explicit binding stays recorded, but the
    effective resolution fail-softs to the deployment default — exactly what
    the MCP resolver does."""
    monkeypatch.setenv(PLAYBOOK_DEFAULT_ENV, "team-playbooks")
    assert _bind(rest_client, {"dataset": "proj-playbooks"}).status_code == 200
    assert _selections(rest_client)["playbook_effective"] == "proj-playbooks"

    r = rest_client.post("/api/datasets/proj-playbooks/deselect", headers={"X-RAG-Api-Key": "alice-key"})
    assert r.status_code == 200, r.text

    sel = _selections(rest_client)
    assert sel["playbook_dataset"] == "proj-playbooks"  # stored explicit binding
    assert sel["playbook_effective"] == "team-playbooks"  # fail-soft to the default
    # Clearing works from this state too and keeps the default effective.
    r = _bind(rest_client, {})
    assert r.status_code == 200, r.text
    assert r.json()["playbook_dataset"] is None
    assert r.json()["playbook_effective"] == "team-playbooks"


def test_binding_falls_back_to_none_when_default_also_inaccessible(rest_client, monkeypatch):
    monkeypatch.setenv(PLAYBOOK_DEFAULT_ENV, "team-playbooks")
    assert _bind(rest_client, {"dataset": "proj-playbooks"}).status_code == 200
    # Exclude both the bound dataset and the default.
    for name in ("proj-playbooks", "team-playbooks"):
        r = rest_client.post(f"/api/datasets/{name}/deselect", headers={"X-RAG-Api-Key": "alice-key"})
        assert r.status_code == 200, r.text
    sel = _selections(rest_client)
    assert sel["playbook_dataset"] == "proj-playbooks"
    assert sel["playbook_effective"] is None


def test_bindings_are_per_identity(rest_client):
    """alice's binding never leaks into bob's state (per-key storage)."""
    assert _bind(rest_client, {"dataset": "proj-playbooks"}).status_code == 200
    alice = _selections(rest_client, key="alice-key")
    bob = _selections(rest_client, key="bob-key")
    assert alice["playbook_dataset"] == "proj-playbooks"
    assert alice["playbook_effective"] == "proj-playbooks"
    assert bob["playbook_dataset"] is None
    assert bob["playbook_effective"] is None
