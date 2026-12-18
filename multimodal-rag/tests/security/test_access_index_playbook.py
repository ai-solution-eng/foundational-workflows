"""Shared-playbook binding UI in the unified shell (index.html, served at /).

The first cut of the playbook binding UI landed only in the legacy /access page
(access.html); the live site's main page is / -> index.html (unified shell with
Dataset/Access/Stats/Inspector/Memory tabs), so the Access tab must mirror it:

* a status line (id=access-playbook-hint / access-playbook-status) under the
  Access-tab dataset list, plus the "Use deployment default" clear button
  (id=access-playbook-clear-btn) — hidden when the feature is off;
* a per-row binding control beside the ★ in the Access-tab row renderer
  (active 📘 / inactive ▷; click to bind, click the bound row to clear);
* playbooks_enabled / playbook_default / playbook_dataset / playbook_effective
  read from the existing GET /api/access/selections call in the Access-tab
  loader; absent fields (pre-feature server) mean "feature off", never a crash;
* the Datasets tab's ★ memory behaviour is untouched, and the playbook ids are
  namespaced access-* so they cannot collide in the merged shell.

Tests: static template wiring, node --check over every inline script block, and
a Node harness that executes the REAL playbook-binding JS + renderAccessRow
against stub state/DOM/API (same style as tests/full_pipeline/test_folder_upload_ui.py).

Run::

    pytest tests/security/test_access_index_playbook.py -q
"""

import asyncio
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import multimodal_rag.api_server as api

_INDEX_TEMPLATE = Path(api.__file__).parent / "templates" / "index.html"

_PLAYBOOK_START = "// Shared-playbook binding (Feature A; server-side per-key, mirrors the ★)"
_PLAYBOOK_END = "// Escape closes the open inline unlock form (dropping the typed password)."
_ROW_START = "function renderAccessRow(d) {"
_ROW_END = "function renderAccessList() {"

# Literal JS template-literal opener, assembled so this file's own tooling
# never mistakes it for a template substitution.
_D = "$" + "{"


def _index_page() -> str:
    """The rendered / page (index.html with the server-injected meta tags)."""
    return asyncio.run(api.index())


def _index_template() -> str:
    return _INDEX_TEMPLATE.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Static template wiring
# ---------------------------------------------------------------------------


def test_index_page_ships_the_access_tab_playbook_controls():
    """The rendered / page carries the playbook status line, clear button and
    per-row control, wired to the real endpoint and the access-* state."""
    page = _index_page()
    for required in (
        'id="access-playbook-hint"',
        'id="access-playbook-status"',
        'id="access-playbook-clear-btn"',
        "Shared playbooks:",
        "Use deployment default",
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
        assert required in page, f"the / page (index.html) must contain {required!r}"


def test_index_playbook_ids_are_unique_and_sit_under_the_access_list():
    """Unique DOM ids (the merged shell already carries access-* ids) and the
    hint sits after the Access-tab dataset list and the ★ hint."""
    html = _index_template()
    assert html.count('id="access-playbook-hint"') == 1
    assert html.count('id="access-playbook-status"') == 1
    assert html.count('id="access-playbook-clear-btn"') == 1
    # The playbook block does NOT reuse the legacy access.html ids in the shell.
    assert 'id="playbook-hint"' not in html
    assert 'id="playbook-status"' not in html
    assert 'id="playbook-clear-btn"' not in html
    assert html.index('id="access-dataset-list"') < html.index('id="access-memory-hint"') < html.index('id="access-playbook-hint"')
    # Every playbook control id is used by the playbook JS (no dead markup).
    for el_id in ("access-playbook-hint", "access-playbook-status", "access-playbook-clear-btn"):
        assert f"getElementById('{el_id}')" in html, el_id


def test_index_access_tab_loader_reads_the_playbook_fields():
    """The existing /api/access/selections call feeds the playbook state; the
    absent-fields path resets to feature-off (graceful on a pre-feature server)."""
    html = _index_template()
    # Parsing helper: only playbooks_enabled / playbook_default /
    # playbook_dataset / playbook_effective, defensively coerced.
    for required in (
        "playbooksOn = !!(sel && sel.playbooks_enabled);",
        "playbookDefault = (sel && sel.playbook_default) || '';",
        "serverPlaybook = (sel && sel.playbook_dataset) || '';",
        "playbookEffective = (sel && sel.playbook_effective) || '';",
    ):
        assert required in html, f"playbook state parser lost {required!r}"
    # Called with the selections payload, and reset to null on failure/auth loss.
    assert "applyPlaybookSelectionState(sel);" in html
    assert html.count("applyPlaybookSelectionState(null);") >= 2
    # renderAccessList renders the hint in both the populated and empty branches.
    list_fn = html[html.index(_ROW_END): html.index(_ROW_END) + 900]
    assert list_fn.count("renderPlaybookHint();") == 2, "hint must render after populated and empty lists"


def test_index_playbook_control_respects_feature_and_store():
    """Per-row control only when feature + access store are on; status line
    hidden when the feature is off; the ★ memory star stays untouched."""
    html = _index_template()
    row = html[html.index(_ROW_START): html.index(_ROW_END)]
    assert "const playbookBound = playbookBindingOn() && serverPlaybook === name;" in row
    assert "if (playbookBindingOn()) {" in row
    # The playbook button is rendered beside the star, both in the actions row.
    assert "let playbookBtn = '';" in row
    assert "playbookBound ? ' bound' : ''" in row
    assert "playbookBound ? '📘' : '▷'" in row
    actions_expected = (
        "<div class=\"dataset-actions\">"
        + _D + "checkbox}" + _D + "star}" + _D + "playbookBtn}" + _D + "action}</div>"
    )
    assert actions_expected in row, "playbook control must sit in the row actions beside the star"
    # Existing ★ memory binding is unchanged: the star button + toggleStar stay.
    star_expected = (
        "const star = `<button class=\"star"
        + _D + "starred ? ' starred' : ''}\" onclick=\"toggleStar(this)\" "
        + "title=\"Use as memory dataset\" aria-label=\"Use as memory dataset\">"
        + _D + "starred ? '★' : '☆'}</button>`;"
    )
    assert star_expected in row, "the ★ memory star button must be unchanged"
    assert "async function toggleStar(btn)" in html
    assert "/api/access/memory-dataset" in html
    # Feature-off short-circuit in the hint renderer hides the whole line.
    pb = html[html.index(_PLAYBOOK_START): html.index(_PLAYBOOK_END)]
    assert "if (!playbooksOn) {" in pb
    assert "box.style.display = 'none';" in pb
    assert "clearBtn.style.display = 'none';" in pb


def test_index_playbook_section_is_declared_in_the_access_tab_block():
    """The playbook functions are declared in the Access-tab script block and
    called from renderAccessRow / renderAccessList / loadAccessDatasets, all in
    that same block (classic-script function declarations hoist within it)."""
    html = _index_template()
    access_block_start = html.index("<script>\n// =======================================================================\n// Access tab")
    access_block_end = html.index("</script>", access_block_start)
    block = html[access_block_start:access_block_end]
    for marker in (
        "function applyPlaybookSelectionState(sel)",
        "function playbookBindingOn()",
        "function applyPlaybookResponse(res)",
        "function renderPlaybookHint()",
        "async function togglePlaybook(btn)",
        "async function clearPlaybookBinding()",
        "function renderAccessRow(d) {",
        "function renderAccessList() {",
        "async function loadAccessDatasets()",
    ):
        assert marker in block, f"Access-tab block lost {marker!r}"
    # handleAuthRejected lives in the previous script block (global scope in the
    # browser); the playbook section only references it on 401, like toggleStar.
    assert "handleAuthRejected(" in block
    # The playbook section sits between toggleStar and the Escape listener, so
    # the extraction markers used by the behaviour harness stay valid.
    assert block.index("async function toggleStar(btn)") < block.index(_PLAYBOOK_START) < block.index(_PLAYBOOK_END)


# ---------------------------------------------------------------------------
# JS syntax gate (real parser over every inline script block)
# ---------------------------------------------------------------------------


def test_index_all_inline_script_blocks_parse_with_node():
    """Every inline <script> block of index.html is syntactically valid JS."""
    node = shutil.which("node")
    if node is None:
        print("  (node not available — skipping the JS syntax check)")
        return
    scripts = re.findall(r"<script>(.*?)</script>", _index_page(), re.DOTALL)
    assert len(scripts) >= 12, f"expected the shell's inline scripts, found {len(scripts)}"
    workdir = Path(tempfile.mkdtemp(prefix="index-js-"))
    try:
        for i, script in enumerate(scripts):
            tmp = workdir / f"script-{i}.js"
            tmp.write_text(script, encoding="utf-8")
            proc = subprocess.run([node, "--check", str(tmp)], capture_output=True, text=True, timeout=30)
            assert proc.returncode == 0, f"script block {i} is not valid JS: {proc.stderr}"
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Behaviour: the real playbook JS + renderAccessRow executed in Node
# ---------------------------------------------------------------------------

_INDEX_PLAYBOOK_HARNESS = r"""'use strict';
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
function renderAccessList() { renderListCalls += 1; }
function rowNameFrom(el) { return el && el._name ? el._name : null; }
function handleAuthRejected(msg) { throw new Error('unexpected auth rejection: ' + msg); }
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
  // --- per-row control: inactive ▷ / active 📘, beside the ★ --------------
  accessStoreOn = true;
  playbooksOn = true;
  serverPlaybook = '';
  serverMemory = '';
  selections = {};
  const rowInactive = renderAccessRow({ name: 'ds-a', document_count: 2 });
  assert(rowInactive.includes('class="playbook"'), 'inactive playbook control rendered');
  assert(rowInactive.includes('>▷</button>'), 'inactive glyph is ▷');
  assert(!rowInactive.includes('📘'), 'inactive row carries no active glyph');
  assert(rowInactive.includes('togglePlaybook(this)'), 'control calls togglePlaybook');
  assert(rowInactive.includes('aria-pressed="false"'), 'inactive aria-pressed=false');
  assert(rowInactive.includes('toggleStar(this)'), 'memory star is still rendered');
  assert(rowInactive.includes('class="star"'), 'memory star keeps its class');
  assert(rowInactive.indexOf('toggleStar(this)') < rowInactive.indexOf('togglePlaybook(this)'), 'playbook control sits beside the ★ (after it)');
  assert(rowInactive.includes('<div class="dataset-actions">'), 'actions row intact');
  assert(!rowInactive.includes('shared-playbook binding'), 'unbound row has no binding meta');

  serverPlaybook = 'ds-a';
  const rowActive = renderAccessRow({ name: 'ds-a', document_count: 2 });
  assert(rowActive.includes('class="playbook bound"'), 'active playbook control styled');
  assert(rowActive.includes('>📘</button>'), 'active glyph is 📘');
  assert(rowActive.includes('aria-pressed="true"'), 'active aria-pressed=true');
  assert(rowActive.includes('shared-playbook binding'), 'row meta marks the binding');
  const rowOther = renderAccessRow({ name: 'ds-b', document_count: 1 });
  assert(!rowOther.includes('📘'), 'non-bound row has no active glyph');
  assert(rowOther.includes('>▷</button>'), 'non-bound row shows inactive glyph');

  playbooksOn = false;
  const rowFeatureOff = renderAccessRow({ name: 'ds-a', document_count: 2 });
  assert(!rowFeatureOff.includes('togglePlaybook'), 'feature off hides the control');
  assert(!rowFeatureOff.includes('📘') && !rowFeatureOff.includes('▷'), 'feature off renders no glyph');
  assert(rowFeatureOff.includes('toggleStar(this)'), 'star unaffected when feature off');

  playbooksOn = true;
  accessStoreOn = false;
  const rowNoStore = renderAccessRow({ name: 'ds-a', document_count: 2 });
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
  assertEqual(_el('access-playbook-hint').style.display, 'none', 'feature off hides the status line');
  assertEqual(_el('access-playbook-clear-btn').style.display, 'none', 'feature off hides the clear button');

  playbooksOn = true;
  serverPlaybook = ''; playbookEffective = ''; playbookDefault = '';
  renderPlaybookHint();
  assertEqual(_el('access-playbook-hint').style.display, 'block', 'feature on shows the status line');
  assert(_el('access-playbook-status').textContent.includes('no deployment default'), 'no-default status');
  assertEqual(_el('access-playbook-clear-btn').style.display, 'none', 'no binding → no clear button');

  playbookDefault = 'team-playbooks'; playbookEffective = 'team-playbooks';
  renderPlaybookHint();
  let txt = _el('access-playbook-status').textContent;
  assert(txt.includes('deployment default') && txt.includes('team-playbooks'), 'default status names the default');
  assert(txt.includes("effective: 'team-playbooks'"), 'default status names the effective dataset');
  assertEqual(_el('access-playbook-clear-btn').style.display, 'none', 'default-only → no clear button');

  serverPlaybook = 'proj-playbooks'; playbookEffective = 'proj-playbooks';
  renderPlaybookHint();
  txt = _el('access-playbook-status').textContent;
  assert(txt.includes("your binding is 'proj-playbooks'"), 'binding status names the binding');
  assertEqual(_el('access-playbook-clear-btn').style.display, 'inline-flex', 'explicit binding → clear button shown');

  playbookEffective = 'team-playbooks';
  renderPlaybookHint();
  txt = _el('access-playbook-status').textContent;
  assert(txt.includes('not accessible right now'), 'inaccessible binding stated');
  assert(txt.includes('team-playbooks'), 'fail-soft default named');

  playbookEffective = ''; playbookDefault = '';
  renderPlaybookHint();
  txt = _el('access-playbook-status').textContent;
  assert(txt.includes('personal memory'), 'no-resolution status says playbooks stay personal');

  serverPlaybook = ''; playbookDefault = 'secret-default'; playbookEffective = '';
  renderPlaybookHint();
  txt = _el('access-playbook-status').textContent;
  assert(txt.includes('secret-default') && txt.includes('not accessible'), 'inaccessible default stated');

  accessStoreOn = false;
  serverPlaybook = 'proj-playbooks'; playbookEffective = 'proj-playbooks';
  renderPlaybookHint();
  txt = _el('access-playbook-status').textContent;
  assert(txt.includes('RAG_ACCESS_STORE'), 'store-off note explains binding is read-only');
  assertEqual(_el('access-playbook-clear-btn').style.display, 'none', 'store off → clear hidden (cannot persist)');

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
  assertEqual(renderListCalls, 1, 'bind re-renders the Access list');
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

  console.log('index playbook ui ok');
}

main().then(
  () => process.exit(0),
  (err) => { console.error(err && err.stack ? err.stack : String(err)); process.exit(1); },
);
"""


def test_index_playbook_binding_ui_behaviour_in_node():
    """Behaviour: the real index.html playbook JS + renderAccessRow execute in
    Node against stub state/DOM/API — per-row active/inactive/hidden control,
    the full status-line matrix, bind/move/clear POST shapes, absent-fields
    degradation and failure handling."""
    node = shutil.which("node")
    if node is None:
        print("  (node not available — skipping the index playbook UI behaviour check)")
        return
    html = _index_template()
    start = html.index(_PLAYBOOK_START)
    end = html.index(_PLAYBOOK_END)
    assert start < end, "playbook-binding section markers are out of order"
    playbook_section = html[start:end]
    for fn in ("function applyPlaybookSelectionState", "function playbookBindingOn",
               "function applyPlaybookResponse", "function renderPlaybookHint",
               "async function togglePlaybook", "async function clearPlaybookBinding"):
        assert fn in playbook_section, f"index playbook UI section lost {fn!r}"
    row_start = html.index(_ROW_START)
    row_end = html.index(_ROW_END)
    assert row_start < row_end, "renderAccessRow markers are out of order"
    row_section = html[row_start:row_end]
    assert "playbookBindingOn()" in row_section, "renderAccessRow must consult playbookBindingOn()"
    script = (
        _INDEX_PLAYBOOK_HARNESS.replace("__PLAYBOOK_SECTION__", playbook_section).replace("__ROW_SECTION__", row_section)
    )
    workdir = Path(tempfile.mkdtemp(prefix="index-playbook-ui-"))
    js = workdir / "index-playbook-ui-check.js"
    js.write_text(script, encoding="utf-8")
    try:
        proc = subprocess.run([node, str(js)], capture_output=True, text=True, timeout=60)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    assert proc.returncode == 0, f"index playbook UI check failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "index playbook ui ok" in proc.stdout
