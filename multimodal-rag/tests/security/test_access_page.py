"""The /access page and the unlock TTL bounds (RAG_UNLOCK_MAX_TTL).

The /access page is the per-user key-holder's counterpart to the operator
dashboard: public like / and /manage (the page is its own auth boundary — the
user pastes their own key, the server injects none), and it drives the same
unlock/lock endpoints.

RAG_UNLOCK_MAX_TTL bounds every explicit unlock TTL (default 86400, the
historical hard cap).  The special value 0 opts the deployment into
NO-EXPIRY unlocks: ttl=0 persists until an explicit lock (REST) or eviction
(MCP's bounded in-memory cache).  Bounded by default, opt-in to open — the
same values-gated posture as every other knob in this repo.

Run::

    pytest tests/security/test_access_page.py -q
"""

import asyncio
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import multimodal_rag.api_server as api
import multimodal_rag.mcp_server as mcp

_ACCESS_TEMPLATE = Path(api.__file__).parent / "templates" / "access.html"


# ---------------------------------------------------------------------------
# /access page
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _ACCESS_TEMPLATE.exists(), reason="access.html not yet present")
def test_access_page_is_public_under_auth(monkeypatch):
    """With the REST key set, /access must behave like / and /manage: public."""
    from fastapi.testclient import TestClient

    monkeypatch.setattr(api, "_RAG_API_KEY", "deployment-key")
    client = TestClient(api.app)
    for path in ("/", "/manage", "/access"):
        assert client.get(path).status_code == 200, path


@pytest.mark.skipif(not _ACCESS_TEMPLATE.exists(), reason="access.html not yet present")
def test_access_page_injects_no_api_key():
    """The operator dashboard embeds RAG_API_KEY as a meta tag (its own auth
    boundary context); /access must NEVER carry any key material — under D15
    it is used with per-user registry keys and an injected deployment key
    would leak admin credentials onto a public page.  The meta tag NAME may
    legitimately appear in the page's own JS (it must not read it); no KEY
    VALUE may ever appear."""
    page = asyncio.run(api.access())
    # No injected meta tag (the route never adds one).
    assert '<meta name="rag-api-key"' not in page
    # And no key material even if a deployment env leaks into the render.
    assert "deployment-key" not in page


@pytest.mark.skipif(not _ACCESS_TEMPLATE.exists(), reason="access.html not yet present")
def test_access_page_carries_ttl_bound_meta(monkeypatch):
    """The page's TTL selector mirrors the deployment's configured bound."""
    monkeypatch.setenv("RAG_UNLOCK_MAX_TTL", "3600")
    try:
        page = asyncio.run(api.access())
    finally:
        os.environ.pop("RAG_UNLOCK_MAX_TTL", None)
    assert 'name="rag-unlock-ttl-max" content="3600"' in page


@pytest.mark.skipif(not _ACCESS_TEMPLATE.exists(), reason="access.html not yet present")
def test_access_page_consumes_ttl_bound_meta():
    """The injected bound must be CONSUMED, not just carried: the page gates
    its "No expiry (0)" option on the meta so a default deployment (bound
    86400, ttl=0 rejected by the server) never shows a doomed option."""
    page = asyncio.run(api.access())
    assert 'meta[name="rag-unlock-ttl-max"]' in page
    assert "applyTtlPolicy" in page
    assert "noExpiryEnabled" in page


def test_access_page_falls_back_to_index_when_template_missing(monkeypatch):
    """A deployment whose wheel predates access.html still serves something
    sane (the dashboard) instead of 500ing."""
    monkeypatch.setattr(api, "_load_html", lambda name: None)
    page = asyncio.run(api.access())
    assert "Frontend not found" in page or len(page) > 0


# ---------------------------------------------------------------------------
# RAG_UNLOCK_MAX_TTL — the bound resolver
# ---------------------------------------------------------------------------


def test_ttl_max_default_is_24h():
    assert api._unlock_ttl_max() == 86400
    assert mcp._unlock_ttl_max() == 86400


def test_ttl_max_reads_env_per_call(monkeypatch):
    monkeypatch.setenv("RAG_UNLOCK_MAX_TTL", "600")
    assert api._unlock_ttl_max() == 600
    assert mcp._unlock_ttl_max() == 600
    monkeypatch.setenv("RAG_UNLOCK_MAX_TTL", "0")
    assert api._unlock_ttl_max() == 0
    monkeypatch.setenv("RAG_UNLOCK_MAX_TTL", "-5")
    assert api._unlock_ttl_max() == 86400  # malformed/negative → default
    monkeypatch.setenv("RAG_UNLOCK_MAX_TTL", "banana")
    assert api._unlock_ttl_max() == 86400


# ---------------------------------------------------------------------------
# ttl=0 no-expiry unlock — REST cache primitives
# ---------------------------------------------------------------------------


def test_rest_unlock_cache_no_expiry_entry_survives():
    api._UNLOCK_CACHE.clear()
    try:
        api._unlock_cache_set("ds", "cid", "secret-a", ttl=0)
        # An entry set "now" with no expiry must still be readable long
        # after any real TTL would have lapsed — simulate by asserting the
        # stored expiry is the no-expiry sentinel.
        expiry, pw = api._UNLOCK_CACHE[("ds", "cid")]
        assert expiry == api._UNLOCK_NO_EXPIRY
        assert pw == "secret-a"
        assert api._unlock_cache_get("ds", "cid") == "secret-a"
    finally:
        api._UNLOCK_CACHE.clear()


def test_rest_unlock_cache_ttl_entry_still_expires(monkeypatch):
    api._UNLOCK_CACHE.clear()
    try:
        api._unlock_cache_set("ds", "cid", "secret-a", ttl=300)
        expiry, _ = api._UNLOCK_CACHE[("ds", "cid")]
        assert expiry != api._UNLOCK_NO_EXPIRY
        # Force expiry and confirm the read path evicts it.
        api._UNLOCK_CACHE[("ds", "cid")] = (0.0, "secret-a")
        assert api._unlock_cache_get("ds", "cid") is None
    finally:
        api._UNLOCK_CACHE.clear()


# ---------------------------------------------------------------------------
# ttl=0 no-expiry unlock — REST endpoint behaviour (full stack)
# ---------------------------------------------------------------------------


class _FakeDM:
    """The minimum DatasetManager surface the unlock endpoints touch."""

    def get_dataset(self, name, sync_count=False):
        if name == "missing":
            raise FileNotFoundError(f"Dataset '{name}' not found")
        return {"name": name, "document_count": 0}

    def has_password(self, name):
        return name == "protected"

    def verify_password(self, name, pw):
        return pw == "correct-pw"


@pytest.fixture
def unlock_client(monkeypatch):
    from fastapi.testclient import TestClient

    async def _fake_manager():
        return _FakeDM()

    monkeypatch.setattr(api, "get_manager_async", _fake_manager)
    monkeypatch.setattr(api, "_RAG_API_KEY", "deployment-key")
    api._UNLOCK_CACHE.clear()
    yield TestClient(api.app)
    api._UNLOCK_CACHE.clear()


def test_rest_unlock_rejects_ttl_zero_by_default(unlock_client):
    """Bounded by default: ttl=0 without the opt-in is a 400, not a silent
    forever-unlock."""
    r = unlock_client.post(
        "/api/datasets/protected/unlock",
        json={"password": "correct-pw", "ttl": 0},
        headers={"X-RAG-Api-Key": "deployment-key"},
    )
    assert r.status_code == 400
    assert "RAG_UNLOCK_MAX_TTL" in r.json()["detail"]


def test_rest_unlock_accepts_ttl_zero_when_opted_in(unlock_client, monkeypatch):
    monkeypatch.setenv("RAG_UNLOCK_MAX_TTL", "0")
    r = unlock_client.post(
        "/api/datasets/protected/unlock",
        json={"password": "correct-pw", "ttl": 0},
        headers={"X-RAG-Api-Key": "deployment-key"},
    )
    assert r.status_code == 200
    assert r.json()["ttl_seconds"] == 0
    assert "no expiry" in r.json()["message"]
    # And the cache entry really is no-expiry (tuple shape: (expiry, password)).
    entries = [v for k, v in api._UNLOCK_CACHE.items() if k[0] == "protected"]
    assert entries and entries[0][0] == api._UNLOCK_NO_EXPIRY
    assert entries[0][1] == "correct-pw"


def test_rest_unlock_clamps_to_configured_max(unlock_client, monkeypatch):
    monkeypatch.setenv("RAG_UNLOCK_MAX_TTL", "3600")
    r = unlock_client.post(
        "/api/datasets/protected/unlock",
        json={"password": "correct-pw", "ttl": 7200},
        headers={"X-RAG-Api-Key": "deployment-key"},
    )
    assert r.status_code == 400
    assert "3600" in r.json()["detail"]


def test_rest_unlock_default_bound_still_applies(unlock_client, monkeypatch):
    """No env → the historical 24h cap (byte-identical default behaviour)."""
    monkeypatch.delenv("RAG_UNLOCK_MAX_TTL", raising=False)
    r = unlock_client.post(
        "/api/datasets/protected/unlock",
        json={"password": "correct-pw", "ttl": 86401},
        headers={"X-RAG-Api-Key": "deployment-key"},
    )
    assert r.status_code == 400


def test_rest_unlock_rejects_non_integer_ttl(unlock_client):
    r = unlock_client.post(
        "/api/datasets/protected/unlock",
        json={"password": "correct-pw", "ttl": "soon"},
        headers={"X-RAG-Api-Key": "deployment-key"},
    )
    assert r.status_code == 400


def test_rest_lock_still_revokes_no_expiry_unlock(unlock_client, monkeypatch):
    """The point of ttl=0: revocation stays caller-controlled."""
    monkeypatch.setenv("RAG_UNLOCK_MAX_TTL", "0")
    unlock_client.post(
        "/api/datasets/protected/unlock",
        json={"password": "correct-pw", "ttl": 0},
        headers={"X-RAG-Api-Key": "deployment-key"},
    )
    cid = "testclient"  # TestClient presents itself as this socket peer
    assert api._unlock_cache_get("protected", cid) is not None
    r = unlock_client.post("/api/datasets/protected/lock", headers={"X-RAG-Api-Key": "deployment-key"})
    assert r.status_code == 200
    assert api._unlock_cache_get("protected", cid) is None


# ---------------------------------------------------------------------------
# ttl=0 no-expiry unlock — MCP tool semantics
# ---------------------------------------------------------------------------


class _StubDM:
    def get_dataset(self, name, check_embedder=True):
        return {"name": name}

    def has_password(self, name):
        return True

    def verify_password(self, name, pw):
        return pw == "correct-pw"


def _run_unlock(ttl, monkeypatch):
    """Drive the MCP unlock_dataset tool body offline; return its message."""
    monkeypatch.setattr(mcp, "get_manager", lambda: _StubDM())
    token = mcp._client_id_ctx.set("caller-T")
    try:
        # nosemgrep: AEGIS-LLM-010 — a stub access store's hardcoded test password, not a real credential
        return asyncio.run(mcp.unlock_dataset(dataset_name="ds", password="correct-pw", ttl=ttl))
    finally:
        mcp._client_id_ctx.reset(token)


def test_mcp_unlock_rejects_ttl_zero_by_default(monkeypatch):
    mcp._unlocked.clear()
    try:
        with pytest.raises(Exception, match="RAG_UNLOCK_MAX_TTL"):
            _run_unlock(0, monkeypatch)
        assert not mcp._unlocked
    finally:
        mcp._unlocked.clear()


def test_mcp_unlock_accepts_ttl_zero_when_opted_in(monkeypatch):
    mcp._unlocked.clear()
    monkeypatch.setenv("RAG_UNLOCK_MAX_TTL", "0")
    try:
        msg = _run_unlock(0, monkeypatch)
        assert "no expiry" in msg
        entries = list(mcp._unlocked.values())
        assert entries and entries[0][0] == mcp._MCP_UNLOCK_NO_EXPIRY
    finally:
        mcp._unlocked.clear()
        os.environ.pop("RAG_UNLOCK_MAX_TTL", None)


def test_mcp_unlock_honours_configured_max(monkeypatch):
    mcp._unlocked.clear()
    monkeypatch.setenv("RAG_UNLOCK_MAX_TTL", "600")
    try:
        with pytest.raises(Exception, match="600"):
            _run_unlock(601, monkeypatch)
    finally:
        mcp._unlocked.clear()
        os.environ.pop("RAG_UNLOCK_MAX_TTL", None)


def test_mcp_no_expiry_entry_is_readable_via_is_unlocked(monkeypatch):
    """A no-expiry cached unlock actually satisfies the check helpers."""
    mcp._unlocked.clear()
    try:
        token = mcp._client_id_ctx.set("caller-NX")
        try:
            mcp._cache_unlock("ds", "correct-pw", ttl=0)
            assert mcp._is_unlocked("ds") == "correct-pw"
        finally:
            mcp._client_id_ctx.reset(token)
    finally:
        mcp._unlocked.clear()

# ---------------------------------------------------------------------------
# Feature A — shared-playbook binding UI: 📘 per-row control + status line
# ---------------------------------------------------------------------------
# The /access page mirrors the ★ memory binding for the shared-playbook
# dataset (DESIGN.md): a per-row binding control (active 📘 / inactive ▷),
# a status line showing the effective dataset / deployment default, a
# "Use deployment default" clear button, and graceful degradation when the
# feature is off or the server predates the fields.  These tests pin the
# template wiring, run the page's script blocks through node --check, and
# execute the actual playbook-binding functions + renderRow in Node against
# stub state/DOM/API (same style as tests/full_pipeline/test_folder_upload_ui.py).

_PLAYBOOK_UI_START = "// Shared-playbook binding (Feature A; server-side per-key, mirrors the ★)"
_PLAYBOOK_UI_END = "// Admin panel: per-user key minting + grants (admin key only, D17)."
_ROW_RENDER_START = "function renderRow(d) {"
_ROW_RENDER_END = "function renderList() {"


def _access_page_html() -> str:
    return asyncio.run(api.access())


def test_access_page_ships_the_playbook_binding_controls():
    """Template smoke: the playbook status line, clear button and per-row
    control ship; the existing ★ memory-binding UI is kept intact."""
    page = _access_page_html()
    for required in (
        'id="playbook-hint"',
        'id="playbook-status"',
        'id="playbook-clear-btn"',
        "clearPlaybookBinding()",
        "togglePlaybook(this)",
        "renderPlaybookHint()",
        "applyPlaybookSelectionState(sel)",
        "playbookBindingOn()",
        "/api/access/playbook-dataset",
        "playbooks_enabled",
        "playbook_default",
        "playbook_dataset",
        "playbook_effective",
        "📘",
        "▷",
    ):
        assert required in page, f"access page must contain {required!r}"
    # The pre-existing memory star / binding endpoint / hint are untouched.
    for existing in ("toggleStar(this)", "/api/access/memory-dataset", "Use as memory dataset"):
        assert existing in page, f"existing memory-binding UI lost {existing!r}"
    # The playbook binding is server-side only: no localStorage key for it.
    assert "rag-playbook" not in page


def test_access_page_script_blocks_parse_with_node():
    """Every inline script block of /access is syntactically valid JS."""
    node = shutil.which("node")
    if node is None:
        print("  (node not available — skipping the JS syntax check)")
        return
    scripts = re.findall(r"<script>(.*?)</script>", _access_page_html(), re.DOTALL)
    assert scripts, "the access page must carry its inline script"
    workdir = Path(tempfile.mkdtemp(prefix="access-js-"))
    try:
        for i, script in enumerate(scripts):
            tmp = workdir / f"script-{i}.js"
            tmp.write_text(script, encoding="utf-8")
            proc = subprocess.run([node, "--check", str(tmp)], capture_output=True, text=True, timeout=30)
            assert proc.returncode == 0, f"script block {i} is not valid JS: {proc.stderr}"
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


_PLAYBOOK_UI_HARNESS = r"""'use strict';
// ---- state the extracted page functions close over -----------------------
let accessStoreOn = true;
let playbooksOn = false;
let playbookDefault = '';
let serverPlaybook = '';
let playbookEffective = '';
let serverMemory = '';
let selections = {};
let openUnlockRow = null;
let openSelectRow = null;
let unlockError = null;
let selectError = null;

// ---- stubs ---------------------------------------------------------------
const domEls = {};
function _el(id) {
  if (!domEls[id]) domEls[id] = { id: id, style: {}, textContent: '', innerHTML: '' };
  return domEls[id];
}
const document = { getElementById: _el };
function escHtml(s) {
  return String(s === null || s === undefined ? '' : s)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
}
function starredDataset() { return serverMemory || ''; }
const toasts = [];
function toast(msg, type) { toasts.push({ msg: String(msg), type: type || 'success' }); }
let renderListCalls = 0;
function renderList() { renderListCalls += 1; }
function rowNameFrom(el) { return el && el._name ? el._name : null; }
function handleAuthRejected() { throw new Error('unexpected auth rejection'); }
const apiCalls = [];
let apiResult = {};
async function api(method, path, body) {
  apiCalls.push({ method: method, path: path, body: body });
  if (apiResult instanceof Error) throw apiResult;
  return apiResult;
}
function assert(cond, what) { if (!cond) throw new Error('assertion failed: ' + what); }
function assertEqual(actual, expected, what) {
  const a = JSON.stringify(actual);
  const e = JSON.stringify(expected);
  if (a !== e) throw new Error(what + ': expected ' + e + ', got ' + a);
}
function _lastToast() { return toasts[toasts.length - 1] || { msg: '', type: '' }; }

__PLAYBOOK_SECTION__

__ROW_SECTION__

async function main() {
  // --- per-row control: inactive ▷ / active 📘, hidden when off -----------
  accessStoreOn = true;
  playbooksOn = true;
  serverPlaybook = '';
  serverMemory = '';
  selections = {};
  const rowInactive = renderRow({ name: 'ds-a', document_count: 2 });
  assert(rowInactive.includes('class="playbook"'), 'inactive playbook control rendered');
  assert(rowInactive.includes('>▷</button>'), 'inactive glyph is ▷');
  assert(!rowInactive.includes('📘'), 'inactive row carries no active glyph');
  assert(rowInactive.includes('togglePlaybook(this)'), 'control calls togglePlaybook');
  assert(rowInactive.includes('aria-pressed="false"'), 'inactive aria-pressed=false');
  assert(rowInactive.includes('toggleStar(this)'), 'memory star is still rendered');

  serverPlaybook = 'ds-a';
  const rowActive = renderRow({ name: 'ds-a', document_count: 2 });
  assert(rowActive.includes('class="playbook bound"'), 'active playbook control styled');
  assert(rowActive.includes('>📘</button>'), 'active glyph is 📘');
  assert(rowActive.includes('aria-pressed="true"'), 'active aria-pressed=true');
  assert(rowActive.includes('shared-playbook binding'), 'row meta marks the binding');
  const rowOther = renderRow({ name: 'ds-b', document_count: 1 });
  assert(!rowOther.includes('📘'), 'non-bound row has no active glyph');
  assert(rowOther.includes('>▷</button>'), 'non-bound row shows inactive glyph');

  playbooksOn = false;
  const rowFeatureOff = renderRow({ name: 'ds-a', document_count: 2 });
  assert(!rowFeatureOff.includes('togglePlaybook'), 'feature off hides the control');
  assert(!rowFeatureOff.includes('📘') && !rowFeatureOff.includes('▷'), 'feature off renders no glyph');
  assert(rowFeatureOff.includes('toggleStar(this)'), 'star unaffected when feature off');

  playbooksOn = true;
  accessStoreOn = false;
  const rowNoStore = renderRow({ name: 'ds-a', document_count: 2 });
  assert(!rowNoStore.includes('togglePlaybook'), 'store off hides the binding control (nothing persists)');
  assert(rowNoStore.includes('toggleStar(this)'), 'star unaffected when store off');

  // --- selection state parsing: pre-feature servers degrade gracefully -----
  accessStoreOn = true;
  applyPlaybookSelectionState({ enabled: true, selections: {}, memory_dataset: null });
  assertEqual([playbooksOn, playbookDefault, serverPlaybook, playbookEffective], [false, '', '', ''], 'absent playbook fields mean feature off');
  applyPlaybookSelectionState({ enabled: true, playbooks_enabled: true, playbook_default: 'team-playbooks', playbook_dataset: 'proj-playbooks', playbook_effective: 'proj-playbooks' });
  assertEqual([playbooksOn, playbookDefault, serverPlaybook, playbookEffective], [true, 'team-playbooks', 'proj-playbooks', 'proj-playbooks'], 'playbook fields parsed');
  applyPlaybookSelectionState(null);
  assertEqual([playbooksOn, playbookDefault, serverPlaybook, playbookEffective], [false, '', '', ''], 'null resets playbook state');

  // --- status line: effective / default / binding / inaccessible ----------
  accessStoreOn = true;
  playbooksOn = false;
  serverPlaybook = ''; playbookEffective = ''; playbookDefault = '';
  renderPlaybookHint();
  assertEqual(_el('playbook-hint').style.display, 'none', 'feature off hides the status line');
  assertEqual(_el('playbook-clear-btn').style.display, 'none', 'feature off hides the clear button');

  playbooksOn = true;
  serverPlaybook = ''; playbookEffective = ''; playbookDefault = '';
  renderPlaybookHint();
  assertEqual(_el('playbook-hint').style.display, 'block', 'feature on shows the status line');
  assert(_el('playbook-status').textContent.includes('no deployment default'), 'no-default status');
  assertEqual(_el('playbook-clear-btn').style.display, 'none', 'no binding → no clear button');

  playbookDefault = 'team-playbooks'; playbookEffective = 'team-playbooks';
  renderPlaybookHint();
  let txt = _el('playbook-status').textContent;
  assert(txt.includes('deployment default') && txt.includes('team-playbooks'), 'default status names the default');
  assert(txt.includes("effective: 'team-playbooks'"), 'default status names the effective dataset');
  assertEqual(_el('playbook-clear-btn').style.display, 'none', 'default-only → no clear button');

  serverPlaybook = 'proj-playbooks'; playbookEffective = 'proj-playbooks';
  renderPlaybookHint();
  txt = _el('playbook-status').textContent;
  assert(txt.includes("your binding is 'proj-playbooks'"), 'binding status names the binding');
  assertEqual(_el('playbook-clear-btn').style.display, 'inline-flex', 'explicit binding → clear button shown');

  playbookEffective = 'team-playbooks';
  renderPlaybookHint();
  txt = _el('playbook-status').textContent;
  assert(txt.includes('not accessible right now'), 'inaccessible binding stated');
  assert(txt.includes('team-playbooks'), 'fail-soft default named');

  playbookEffective = ''; playbookDefault = '';
  renderPlaybookHint();
  txt = _el('playbook-status').textContent;
  assert(txt.includes('personal memory'), 'no-resolution status says playbooks stay personal');

  serverPlaybook = ''; playbookDefault = 'secret-default'; playbookEffective = '';
  renderPlaybookHint();
  txt = _el('playbook-status').textContent;
  assert(txt.includes('secret-default') && txt.includes('not accessible'), 'inaccessible default stated');

  accessStoreOn = false;
  serverPlaybook = 'proj-playbooks'; playbookEffective = 'proj-playbooks';
  renderPlaybookHint();
  txt = _el('playbook-status').textContent;
  assert(txt.includes('RAG_ACCESS_STORE'), 'store-off note explains binding is read-only');
  assertEqual(_el('playbook-clear-btn').style.display, 'none', 'store off → clear hidden (cannot persist)');

  // --- togglePlaybook: bind, move, clear; failures toast and keep state ----
  accessStoreOn = true; playbooksOn = true;
  serverPlaybook = ''; playbookEffective = ''; playbookDefault = 'team-playbooks';
  renderListCalls = 0; apiCalls.length = 0;
  apiResult = { status: 'ok', message: 'Playbook dataset bound: proj-playbooks.', playbook_dataset: 'proj-playbooks', playbook_effective: 'proj-playbooks' };
  await togglePlaybook({ _name: 'proj-playbooks' });
  assertEqual(apiCalls.length, 1, 'one POST on bind');
  assertEqual(apiCalls[0], { method: 'POST', path: '/api/access/playbook-dataset', body: { dataset: 'proj-playbooks' } }, 'bind POST shape');
  assertEqual(serverPlaybook, 'proj-playbooks', 'bind stores explicit binding');
  assertEqual(playbookEffective, 'proj-playbooks', 'bind stores effective');
  assertEqual(renderListCalls, 1, 'bind re-renders the list');
  assertEqual(_lastToast().type, 'success', 'bind toast is success');
  assert(_lastToast().msg.includes('bound'), 'bind toast carries the server message');

  apiCalls.length = 0;
  apiResult = { status: 'ok', message: 'Playbook dataset bound: other-ds.', playbook_dataset: 'other-ds', playbook_effective: 'other-ds' };
  await togglePlaybook({ _name: 'other-ds' });
  assertEqual(apiCalls[0].body, { dataset: 'other-ds' }, 'clicking another row moves the single binding');

  apiCalls.length = 0;
  apiResult = { status: 'ok', message: 'Playbook dataset binding cleared — following the deployment default (team-playbooks).', playbook_dataset: null, playbook_effective: 'team-playbooks' };
  await togglePlaybook({ _name: 'other-ds' });
  assertEqual(apiCalls[0], { method: 'POST', path: '/api/access/playbook-dataset', body: {} }, 'clicking the active row clears with an empty body');
  assertEqual(serverPlaybook, '', 'active-row click drops the explicit binding');
  assertEqual(playbookEffective, 'team-playbooks', 'active-row click falls back to the default effective');
  assert(_lastToast().msg.includes('cleared'), 'clear toast carries the server message');

  // clear button path
  serverPlaybook = 'proj-playbooks'; playbookEffective = 'proj-playbooks';
  apiCalls.length = 0;
  apiResult = { status: 'ok', message: 'Playbook dataset binding cleared — following the deployment default (team-playbooks).', playbook_dataset: null, playbook_effective: 'team-playbooks' };
  await clearPlaybookBinding();
  assertEqual(apiCalls.length, 1, 'clear POSTs once');
  assertEqual(apiCalls[0], { method: 'POST', path: '/api/access/playbook-dataset', body: {} }, 'clear POST shape');
  assertEqual(serverPlaybook, '', 'clear button drops the explicit binding');
  assertEqual(playbookEffective, 'team-playbooks', 'clear button restores the effective default');

  apiCalls.length = 0;
  await clearPlaybookBinding();
  assertEqual(apiCalls.length, 0, 'clear with no binding is a no-op');

  playbooksOn = false;
  apiCalls.length = 0;
  await togglePlaybook({ _name: 'proj-playbooks' });
  assertEqual(apiCalls.length, 0, 'feature off toggle is a no-op');

  playbooksOn = true; serverPlaybook = ''; playbookEffective = '';
  apiResult = Object.assign(new Error('Dataset is read-only for your key'), { status: 409 });
  apiCalls.length = 0;
  await togglePlaybook({ _name: 'ro-ds' });
  assertEqual(_lastToast().type, 'error', '409 surfaces as an error toast');
  assert(_lastToast().msg.includes('read-only'), 'server detail surfaced in the toast');
  assertEqual(serverPlaybook, '', 'failed bind leaves the binding untouched');

  console.log('playbook ui ok');
}

main().then(
  () => process.exit(0),
  (err) => { console.error(err && err.stack ? err.stack : String(err)); process.exit(1); },
);
"""


def test_playbook_binding_ui_behaviour_in_node():
    """Behaviour: the real playbook-binding JS + renderRow are executed in Node
    with stub state/DOM/API — per-row active/inactive/hidden control, status
    line states, bind/move/clear POSTs, and failure handling."""
    node = shutil.which("node")
    if node is None:
        print("  (node not available — skipping the playbook UI behaviour check)")
        return
    html = _access_page_html()
    start = html.index(_PLAYBOOK_UI_START)
    end = html.index(_PLAYBOOK_UI_END)
    assert start < end, "playbook-binding section markers are out of order"
    playbook_section = html[start:end]
    for fn in ("function applyPlaybookSelectionState", "function playbookBindingOn",
               "function applyPlaybookResponse", "function renderPlaybookHint",
               "async function togglePlaybook", "async function clearPlaybookBinding"):
        assert fn in playbook_section, f"playbook UI section lost {fn!r}"
    row_start = html.index(_ROW_RENDER_START)
    row_end = html.index(_ROW_RENDER_END)
    assert row_start < row_end, "renderRow markers are out of order"
    row_section = html[row_start:row_end]
    assert "playbookBindingOn()" in row_section, "renderRow must consult playbookBindingOn()"
    script = (
        _PLAYBOOK_UI_HARNESS.replace("__PLAYBOOK_SECTION__", playbook_section).replace("__ROW_SECTION__", row_section)
    )
    workdir = Path(tempfile.mkdtemp(prefix="playbook-ui-"))
    js = workdir / "playbook-ui-check.js"
    js.write_text(script, encoding="utf-8")
    try:
        proc = subprocess.run([node, str(js)], capture_output=True, text=True, timeout=60)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    assert proc.returncode == 0, f"playbook UI check failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "playbook ui ok" in proc.stdout
