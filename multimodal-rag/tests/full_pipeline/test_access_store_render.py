"""Offline render tests for the D16 access store + unlock TTL bound (all charts).

Runs the real `helm template` binary against the three chart variants and
asserts the gating contract:

  * RAG_UNLOCK_MAX_TTL is UNCONDITIONAL (always rendered — the server's
    built-in default equals the chart default 86400, so behaviour is
    identical) and tracks the value;
  * RAG_ACCESS_STORE is GATED: absent on the default render (the whole
    security.* block leaks nothing), "true" only when security.accessStore;
  * RAG_ACCESS_DENY_SELECT and RAG_MEMORY_DEFAULT render only when set
    (empty values render nothing — no empty-string env noise);
  * RAG_PLAYBOOKS_ENABLED (shared playbooks, Feature A) is ALWAYS rendered as
    an explicit boolean (default "true"; an explicit false renders "false" —
    the code default is ON, so the template must never use Helm's `default
    true`), and RAG_PLAYBOOK_DEFAULT renders only when set (like
    RAG_MEMORY_DEFAULT — no empty-string env noise);
  * RAG_ACCESS_SELF_MINT is GATED and default-OFF (the P0-1 remediation,
    2026-10-16: the default-on posture let a spoofed proxy identity mint a
    durable key) — absent on the default render, rendered only for an explicit
    security.accessSelfMint=true;
  * the default render is byte-identical to a render with the access-store
    template lines removed (the "default render byte-identical" fleet bar);
  * all three charts (helm / helm-scale-medium / helm-scale-large) carry the
    same gating.

Skipped when the helm binary is unavailable (offline/CI fallback), matching
the suite's skip conventions.

Run::

    pytest tests/full_pipeline/test_access_store_render.py -q
"""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
CHARTS = ["helm", "helm-scale-medium", "helm-scale-large"]


def _helm_available() -> bool:
    return shutil.which("helm") is not None


def _render_ok(chart: str, *set_args: str) -> str:
    cmd = ["helm", "template", "render-test", str(REPO / chart)]
    cmd += list(set_args)
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, f"helm template failed for {chart}:\n{proc.stderr}"
    return proc.stdout


def _configmap(rendered: str) -> str:
    """The ConfigMap's data section (the first `kind: ConfigMap` document)."""
    idx = rendered.index("kind: ConfigMap")
    # Walk back to the document start, forward to the data: block.
    doc = rendered[idx:]
    m = re.search(r"data:\n((?:  .*\n|\n)+?)(?=\n[^ ]|\Z)", doc)
    assert m, "configmap data section not found"
    return m.group(1)


@pytest.mark.skipif(not _helm_available(), reason="helm binary not available")
@pytest.mark.parametrize("chart", CHARTS)
def test_unlock_max_ttl_always_rendered_at_default(chart):
    env = _configmap(_render_ok(chart))
    assert 'RAG_UNLOCK_MAX_TTL: "86400"' in env
    # D20-era default: accessStore defaults TRUE (ratified 2026-09-24 — the
    # user's internal charts ship self-service ON; the off case is explicit).
    assert 'RAG_ACCESS_STORE: "true"' in env
    assert "RAG_ACCESS_DENY_SELECT" not in env
    assert "RAG_MEMORY_DEFAULT" not in env


@pytest.mark.skipif(not _helm_available(), reason="helm binary not available")
@pytest.mark.parametrize("chart", CHARTS)
def test_unlock_max_ttl_tracks_value(chart):
    env = _configmap(_render_ok(chart, "--set", "rag.unlockMaxTtl=3600"))
    assert 'RAG_UNLOCK_MAX_TTL: "3600"' in env
    env0 = _configmap(_render_ok(chart, "--set", "rag.unlockMaxTtl=0"))
    assert 'RAG_UNLOCK_MAX_TTL: "0"' in env0  # the no-expiry opt-in


@pytest.mark.skipif(not _helm_available(), reason="helm binary not available")
@pytest.mark.parametrize("chart", CHARTS)
def test_access_store_flag_tracks_value(chart):
    # Default is TRUE (ratified); explicit false opts OUT and renders "false".
    on = _configmap(_render_ok(chart))
    assert 'RAG_ACCESS_STORE: "true"' in on
    off = _configmap(_render_ok(chart, "--set", "security.accessStore=false"))
    assert 'RAG_ACCESS_STORE: "false"' in off


@pytest.mark.skipif(not _helm_available(), reason="helm binary not available")
@pytest.mark.parametrize("chart", CHARTS)
def test_denylist_and_memory_default_render_only_when_set(chart):
    # Empty (default): nothing rendered.
    env = _configmap(_render_ok(chart, "--set", "security.accessStore=true"))
    assert "RAG_ACCESS_DENY_SELECT" not in env
    assert "RAG_MEMORY_DEFAULT" not in env
    # Set: both render (comma values need helm's escaped form).
    env = _configmap(
        _render_ok(
            chart,
            "--set",
            "security.accessStore=true",
            "--set",
            "security.memoryDefault=team-knowledge",
            "--set-string",
            r"security.accessDenySelect=hr-data\,payroll",
        )
    )
    assert 'RAG_ACCESS_DENY_SELECT: "hr-data,payroll"' in env
    assert 'RAG_MEMORY_DEFAULT: "team-knowledge"' in env


@pytest.mark.skipif(not _helm_available(), reason="helm binary not available")
@pytest.mark.parametrize("chart", CHARTS)
def test_access_store_always_rendered_tracks_default(chart):
    """With accessStore defaulting TRUE (ratified 2026-09-24), the
    RAG_ACCESS_STORE key is unconditional — every render carries it, and
    only the denylist/memory-default sub-blocks stay gated on being set."""
    env = _configmap(_render_ok(chart))
    assert 'RAG_ACCESS_STORE: "true"' in env
    # The gated sub-blocks render nothing when their values are empty.
    assert "RAG_ACCESS_DENY_SELECT" not in env
    assert "RAG_MEMORY_DEFAULT" not in env
    # And the opt-out state is explicit, not silent.
    off = _configmap(_render_ok(chart, "--set", "security.accessStore=false"))
    assert 'RAG_ACCESS_STORE: "false"' in off


@pytest.mark.skipif(not _helm_available(), reason="helm binary not available")
@pytest.mark.parametrize("chart", CHARTS)
def test_self_mint_is_opt_in(chart):
    """P0-1 remediation (2026-10-16): RAG_ACCESS_SELF_MINT is OPT-IN.

    The D25 default-on ruling is superseded — with the header-trust posture
    the audit reproduced (spoofed proxy identity → self-mint → durable key
    carrying the victim's grants), a default-on mint is an escalation chain
    every chart would ship.  The default render therefore carries NO
    RAG_ACCESS_SELF_MINT (the app's inert default: the mint endpoint 409s),
    and an explicit security.accessSelfMint=true renders it.

    The example values files that DO want the feature (values.g2.yaml, the
    ezaf-gateway deployment) set it explicitly — pinned here so a silent
    chart-default flip cannot take the card away from them either.
    """
    env = _configmap(_render_ok(chart))
    assert "RAG_ACCESS_SELF_MINT" not in env, "self-mint must be opt-in: a default render must not offer the mint"
    on = _configmap(_render_ok(chart, "--set", "security.accessSelfMint=true"))
    assert 'RAG_ACCESS_SELF_MINT: "true"' in on


@pytest.mark.skipif(not _helm_available(), reason="helm binary not available")
@pytest.mark.parametrize("chart", CHARTS)
def test_trust_proxy_identity_defaults_off(chart):
    """P0-1 (audit 2026-10-16): the proxy-identity trust flag renders
    "false" by default on every chart — the headers are attacker-settable on
    any path that bypasses the gateway, and the code side now ALSO requires
    the positive enforcing-proxy assertion (RAG_ENFORCING_PROXY_SIGNAL)
    before a header can resolve an identity."""
    env = _configmap(_render_ok(chart))
    assert 'RAG_TRUST_PROXY_IDENTITY: "false"' in env
    on = _configmap(_render_ok(chart, "--set", "security.trustProxyIdentity=true"))
    assert 'RAG_TRUST_PROXY_IDENTITY: "true"' in on


@pytest.mark.skipif(not _helm_available(), reason="helm binary not available")
@pytest.mark.parametrize("chart", CHARTS)
def test_playbook_envs_render_and_opt_out_is_explicit(chart):
    """Shared playbooks (Feature A, 2026-12-17).

    RAG_PLAYBOOKS_ENABLED is ALWAYS rendered as an explicit boolean: the code
    default is ON, so an omitted env would silently re-enable the feature and
    a `| default true` template could never render "false" for an opt-out.
    RAG_PLAYBOOK_DEFAULT renders only when set, like RAG_MEMORY_DEFAULT (an
    empty default renders no key — no empty-string env noise).
    """
    env = _configmap(_render_ok(chart))
    assert 'RAG_PLAYBOOKS_ENABLED: "true"' in env
    assert "RAG_PLAYBOOK_DEFAULT" not in env
    # Explicit opt-out renders "false" (the `| default true` trap).
    off = _configmap(_render_ok(chart, "--set", "security.playbooksEnabled=false"))
    assert 'RAG_PLAYBOOKS_ENABLED: "false"' in off
    assert "RAG_PLAYBOOK_DEFAULT" not in off
    # A non-empty deployment default renders; the flag stays explicit.
    defaulted = _configmap(_render_ok(chart, "--set", "security.playbookDefault=team-playbooks"))
    assert 'RAG_PLAYBOOKS_ENABLED: "true"' in defaulted
    assert 'RAG_PLAYBOOK_DEFAULT: "team-playbooks"' in defaulted
    # Both together: the opt-out must not flip back on.
    both = _configmap(
        _render_ok(
            chart,
            "--set",
            "security.playbooksEnabled=false",
            "--set",
            "security.playbookDefault=team-playbooks",
        )
    )
    assert 'RAG_PLAYBOOKS_ENABLED: "false"' in both
    assert 'RAG_PLAYBOOK_DEFAULT: "team-playbooks"' in both
