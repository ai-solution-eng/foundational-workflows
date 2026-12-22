"""Zone: helm — remediation tests for the 2026-12-21 audit wave.

Fails-before / passes-after coverage for the helm/* chart fixes:

  * NetworkPolicies for the co-deployed qdrant / redis / embed-batcher pods
    (only the release workloads that talk to each are admitted);
  * Qdrant API key (QDRANT__SERVICE__API_KEY on qdrant, QDRANT_API_KEY on
    clients) — sticky/generated in chart-managed mode, user-Secret mode maps
    the envFrom key, allowUnauthenticated opt-out;
  * embed-batcher bearer token (EMBED_BATCHER_TOKEN) — sticky/generated, only
    while embedBatcher.enabled;
  * /metrics hardening: metricsAuth true in the shipped profiles, /metrics
    answered with 404 at the VirtualService while metricsAuth is false, the
    ServiceMonitor auto-wiring its bearer token;
  * STM Phase-2 opt-in: --delete-expired-datasets rendered ONLY when
    shortTermMemory.deleteDatasetsOnExpiry is true;
  * STM nameSalt from an existing Secret, inline env omitted when unset;
  * platformCa (REMOTE_CA_BUNDLE + mount) on embed-batcher and stm-reaper;
  * values-examples sanitised + excluded from packaging; README claims honest;
  * drift: base/medium hybridEmbeddingScores + QDRANT_REPLICAS + ServiceMonitor
    selector, ezua gating (AuthorizationPolicy/Kyverno/VS), /mcp route gated on
    mcp.enabled, backups.bucket render guard.

Run::

    pytest tests/test_helm_zone_remediation_20261221.py -q
"""

import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
CHARTS = ["helm", "helm-scale-medium", "helm-scale-large"]
SCALE_CHARTS = ["helm-scale-medium", "helm-scale-large"]
HELMSKIP = pytest.mark.skipif(shutil.which("helm") is None, reason="helm binary not available")


def _render_ok(chart: str, *args: str) -> str:
    proc = subprocess.run(
        ["helm", "template", "render-test", str(REPO / chart), *args],
        capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, f"helm template failed for {chart}:\n{proc.stderr}"
    return proc.stdout


def _render_fail(chart: str, *args: str) -> str:
    proc = subprocess.run(
        ["helm", "template", "render-test", str(REPO / chart), *args],
        capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode != 0, "expected the render to FAIL, got:\n" + proc.stdout[:600]
    return proc.stderr


def _docs(rendered: str) -> list[dict]:
    return [d for d in yaml.safe_load_all(rendered) if isinstance(d, dict)]


def _by_kind(rendered: str, kind: str) -> list[dict]:
    return [d for d in _docs(rendered) if d.get("kind") == kind]


def _model_keys(rendered: str) -> dict:
    for d in _by_kind(rendered, "Secret"):
        if d["metadata"]["name"].endswith("-model-keys"):
            return d.get("stringData") or {}
    raise AssertionError("model-keys Secret not found")


def _pod_spec(rendered: str, needle: str) -> dict:
    for d in _docs(rendered):
        if d.get("kind") in ("Deployment", "StatefulSet", "CronJob") and needle in d["metadata"]["name"]:
            if d["kind"] == "CronJob":
                return d["spec"]["jobTemplate"]["spec"]["template"]["spec"]
            return d["spec"]["template"]["spec"]
    raise AssertionError(f"no workload named like {needle!r}")


def _container(spec: dict, name: str) -> dict:
    return next(c for c in spec["containers"] if c["name"] == name)


def _env_map(container: dict) -> dict:
    return {e["name"]: e for e in container.get("env", [])}


def _values(chart: str, rel: str) -> dict:
    return yaml.safe_load((REPO / chart / rel).read_text()) or {}


# ---------------------------------------------------------------------------
# 1. NetworkPolicy for qdrant / redis / embed-batcher
# ---------------------------------------------------------------------------


@HELMSKIP
@pytest.mark.parametrize("chart", CHARTS)
def test_networkpolicy_default_render_clean(chart: str) -> None:
    assert not _by_kind(_render_ok(chart), "NetworkPolicy"), "default render must ship no NetworkPolicy"


@HELMSKIP
@pytest.mark.parametrize("chart", CHARTS)
def test_networkpolicy_selects_data_plane(chart: str) -> None:
    np = {
        d["metadata"]["name"]: d
        for d in _by_kind(
            _render_ok(
                chart, "--set", "networkPolicy.enabled=true",
                "--set", "networkPolicy.probeCidrs[0]=10.9.0.1/32",
            ),
            "NetworkPolicy",
        )
    }
    name = _values(chart, "values.yaml")["deployment"]["name"]
    assert f"{name}-netpol" in np, "the original app policy must stay"
    qd = np[f"{name}-qdrant-netpol"]
    assert qd["spec"]["podSelector"]["matchLabels"]["app"] == f"{name}-qdrant"
    sources = qd["spec"]["ingress"]
    # peers allowed on p2p + http + grpc
    peer = next(r for r in sources if r["from"][0]["podSelector"]["matchLabels"]["app"] == f"{name}-qdrant")
    assert {p["port"] for p in peer["ports"]} >= {6335, 6333, 6334}
    # release workloads (app deployment + cron pods) allowed
    app_rule = next(r for r in sources if r["from"][0]["podSelector"]["matchLabels"]["app"] == name)
    assert {p["port"] for p in app_rule["ports"]} >= {6333, 6334}
    assert qd["spec"]["policyTypes"] == ["Ingress"], "egress must stay unrestricted"

    if chart == "helm":
        assert f"{name}-redis-netpol" not in np, "base chart ships no redis workload"
        assert f"{name}-embed-batcher-netpol" not in np
        return
    redis_np = np[f"{name}-redis-netpol"]
    redis_src = redis_np["spec"]["ingress"][0]["from"][0]["podSelector"]["matchLabels"]
    assert redis_src == {"app": name, "app.kubernetes.io/component": "api"}, (
        "only the app Deployment pod (REST container) may reach Redis; cron pods must not"
    )
    if chart == "helm-scale-medium":
        assert f"{name}-embed-batcher-netpol" not in np
        return
    eb_np = np[f"{name}-embed-batcher-netpol"]
    eb_from = eb_np["spec"]["ingress"][0]["from"]
    comps = {f["podSelector"]["matchLabels"]["app.kubernetes.io/component"] for f in eb_from}
    assert comps == {"api", "stm-reaper"}, f"embed-batcher callers must be exactly api + stm-reaper, got {comps}"


@HELMSKIP
@pytest.mark.parametrize("chart", CHARTS)
def test_networkpolicy_probe_relief_required(chart: str) -> None:
    """Wave-1 rework: enabled + empty probeCidrs renders ZERO ipBlock rules, so
    node-originated probes / port-forward are denied on strict CNIs. The render
    must FAIL unless node IPs/CIDRs are supplied or the opt-out is explicit."""
    err = _render_fail(chart, "--set", "networkPolicy.enabled=true")
    assert "probeCidrs" in err and "allowNoProbeRelief" in err, err[:600]
    # probeExceptCidrs alone does NOT satisfy the guard (no cidr to carve from)
    err2 = _render_fail(
        chart, "--set", "networkPolicy.enabled=true",
        "--set", "networkPolicy.probeExceptCidrs[0]=10.0.0.0/16",
    )
    assert "probeCidrs" in err2
    # explicit opt-out renders the policies
    out = _render_ok(
        chart, "--set", "networkPolicy.enabled=true",
        "--set", "networkPolicy.allowNoProbeRelief=true",
    )
    assert _by_kind(out, "NetworkPolicy"), "opt-out must still render the policies"
    # existing 0.0.0.0/0-with-empty-except guard still fires
    err3 = _render_fail(
        chart, "--set", "networkPolicy.enabled=true",
        "--set", "networkPolicy.probeCidrs[0]=0.0.0.0/0",
    )
    assert "0.0.0.0/0" in err3 and "probeExceptCidrs" in err3
    # values default is the explicit opt-out false
    assert _values(chart, "values.yaml")["networkPolicy"]["allowNoProbeRelief"] is False


@HELMSKIP
@pytest.mark.parametrize("chart", CHARTS)
def test_networkpolicy_probe_cidr_validation(chart: str) -> None:
    """Wave-2 rework: probeCidrs/probeExceptCidrs entries are trimmed and
    validated; broad prefixes (< /8) need a non-empty except list; blank /
    malformed entries fail the render instead of shipping an invalid ipBlock."""
    def fail(args: tuple[str, ...], *needles: str) -> str:
        err = _render_fail(chart, "--set", "networkPolicy.enabled=true", *args)
        for n in needles:
            assert n in err, f"{chart}: stderr missing {n!r}: {err[:500]}"
        return err

    # IPv6 default route and IPv4 supernets shorter than /8 with no except
    fail(("--set", "networkPolicy.probeCidrs[0]=::/0"), "probeCidrs", "probeExceptCidrs", "shorter than /8")
    fail(("--set", "networkPolicy.probeCidrs[0]=0.0.0.0/1"), "probeCidrs", "probeExceptCidrs", "shorter than /8")
    fail(("--set", "networkPolicy.probeCidrs[0]=0.0.0.0/7"), "probeCidrs", "probeExceptCidrs", "shorter than /8")
    # 0.0.0.0/0 with an EMPTY-STRING except entry is invalid, not a carve-out
    fail(
        ("--set", "networkPolicy.probeCidrs[0]=0.0.0.0/0", "--set", "networkPolicy.probeExceptCidrs[0]="),
        "probeExceptCidrs", "empty/blank",
    )
    # blank entries in either list fail
    fail(("--set", "networkPolicy.probeCidrs[0]=   "), "probeCidrs", "empty/blank")
    fail(("--set", "networkPolicy.probeCidrs[0]=10.9.0.1/32", "--set", "networkPolicy.probeExceptCidrs[0]= "), "probeExceptCidrs", "empty/blank")
    # no "/" and non-numeric prefix fail
    fail(("--set", "networkPolicy.probeCidrs[0]=10.0.0.1"), "probeCidrs", "not a CIDR")
    fail(("--set", "networkPolicy.probeCidrs[0]=10.0.0.1/abc"), "probeCidrs", "non-numeric prefix")
    fail(("--set", "networkPolicy.probeExceptCidrs[0]=10.0.0.0"), "probeExceptCidrs", "not a CIDR")

    # broad range WITH a valid except is the documented carve-out case -> renders
    out = _render_ok(
        chart, "--set", "networkPolicy.enabled=true",
        "--set", "networkPolicy.probeCidrs[0]=0.0.0.0/0",
        "--set", "networkPolicy.probeExceptCidrs[0]=10.0.0.0/8",
    )
    app_np = next(d for d in _by_kind(out, "NetworkPolicy") if d["metadata"]["name"].endswith("-netpol"))
    block = next(f["ipBlock"] for r in app_np["spec"]["ingress"] for f in r["from"] if "ipBlock" in f)
    assert block == {"cidr": "0.0.0.0/0", "except": ["10.0.0.0/8"]}, block
    qdrant_np = next(d for d in _by_kind(out, "NetworkPolicy") if d["metadata"]["name"].endswith("-qdrant-netpol"))
    qblock = next(f["ipBlock"] for r in qdrant_np["spec"]["ingress"] for f in r["from"] if "ipBlock" in f)
    assert qblock == {"cidr": "0.0.0.0/0", "except": ["10.0.0.0/8"]}, qblock

    # whitespace is trimmed before rendering (both lists)
    padded = _render_ok(
        chart, "--set", "networkPolicy.enabled=true",
        "--set", "networkPolicy.probeCidrs[0]= 10.9.0.1/32 ",
        "--set", "networkPolicy.probeExceptCidrs[0]= 10.0.0.0/16 ",
    )
    app_pad = next(d for d in _by_kind(padded, "NetworkPolicy") if d["metadata"]["name"].endswith("-netpol"))
    pblock = next(f["ipBlock"] for r in app_pad["spec"]["ingress"] for f in r["from"] if "ipBlock" in f)
    assert pblock == {"cidr": "10.9.0.1/32", "except": ["10.0.0.0/16"]}, pblock

    # node /32s (no except) still render
    node = _render_ok(
        chart, "--set", "networkPolicy.enabled=true",
        "--set", "networkPolicy.probeCidrs[0]=10.9.0.1/32",
        "--set", "networkPolicy.probeCidrs[1]=10.9.0.2/32",
    )
    assert len(_by_kind(node, "NetworkPolicy")) >= 2


@HELMSKIP
def test_networkpolicy_hardened_overlay_still_renders() -> None:
    out = _render_ok("helm", "-f", str(REPO / "helm/values-examples/values-hardened-g2.yaml"))
    nps = _by_kind(out, "NetworkPolicy")
    names = {n["metadata"]["name"] for n in nps}
    assert "rag-mcp-server-netpol" in names and "rag-mcp-server-qdrant-netpol" in names, names
    blocks = [f["ipBlock"]["cidr"] for n in nps for r in n["spec"]["ingress"] for f in r["from"] if "ipBlock" in f]
    assert "<NODE_IP_1>/32" in blocks, "hardened overlay node /32 probeCidrs must reach the ipBlock rules"


@HELMSKIP
def test_networkpolicy_probe_relief_on_data_plane() -> None:
    out = _render_ok(
        "helm-scale-large",
        "--set", "networkPolicy.enabled=true",
        "--set", "networkPolicy.probeCidrs[0]=10.9.8.7/32",
    )
    np = {d["metadata"]["name"]: d for d in _by_kind(out, "NetworkPolicy")}
    for suffix, port in (("qdrant", 6333), ("redis", 6379), ("embed-batcher", 8002)):
        rules = np[f"rag-mcp-server-{suffix}-netpol"]["spec"]["ingress"]
        blocks = [f["ipBlock"]["cidr"] for r in rules for f in r["from"] if "ipBlock" in f]
        assert "10.9.8.7/32" in blocks, f"{suffix}: node probe CIDR not admitted"
        assert any(p["port"] == port for r in rules if any("ipBlock" in f for f in r["from"]) for p in r["ports"])


# ---------------------------------------------------------------------------
# 2. Qdrant API key
# ---------------------------------------------------------------------------


@HELMSKIP
@pytest.mark.parametrize("chart", CHARTS)
def test_qdrant_api_key_generated_and_wired(chart: str) -> None:
    rendered = _render_ok(chart)
    data = _model_keys(rendered)
    assert len(data.get("QDRANT_API_KEY", "")) == 64, "chart-managed install must generate a 64-hex qdrant key"
    sts = next(d for d in _by_kind(rendered, "StatefulSet") if d["metadata"]["name"].endswith("-qdrant"))
    c = sts["spec"]["template"]["spec"]["containers"][0]
    env = _env_map(c)
    # chart-managed mode injects QDRANT_API_KEY by secretKeyRef; the command
    # wrapper maps it to qdrant's own QDRANT__SERVICE__API_KEY only when set.
    assert env["QDRANT_API_KEY"]["valueFrom"]["secretKeyRef"] == {
        "name": "rag-mcp-server-model-keys", "key": "QDRANT_API_KEY",
    }
    assert "QDRANT__SERVICE__API_KEY" not in env, "an empty opt-out must not set an empty API-key env"
    cmd = " ".join(c.get("command", []))
    assert "QDRANT_API_KEY" in cmd and "QDRANT__SERVICE__API_KEY" in cmd, "the command must map the key"
    assert "envFrom" not in c, "chart-managed qdrant must not be given the whole model-keys Secret"
    # every client workload picks QDRANT_API_KEY up through envFrom model-keys
    dep = _pod_spec(rendered, "rag-mcp-server")
    for cname in ("rag-api-server", "rag-mcp-server"):
        refs = [s["secretRef"]["name"] for s in _container(dep, cname).get("envFrom", []) if "secretRef" in s]
        assert "rag-mcp-server-model-keys" in refs, f"{cname} must envFrom model-keys for QDRANT_API_KEY"
    enabled = _render_ok(
        chart,
        "--set", "backups.enabled=true", "--set", "backups.bucket=b",
        "--set", "watchedSources.enabled=true",
        "--set", "watchedSources.sources[0].dataset=d",
        "--set", "watchedSources.sources[0].prefixes[0]=s3://b/d/",
        "--set", "shortTermMemory.enabled=true", "--set", "shortTermMemory.nameSalt=s",
    )
    for needle in ("-backups", "-watched-sources"):
        for c in _pod_spec(enabled, needle)["containers"]:
            refs = [s["secretRef"]["name"] for s in c.get("envFrom", []) if "secretRef" in s]
            assert "rag-mcp-server-model-keys" in refs, f"{needle}/{c['name']} must envFrom model-keys"
    if chart == "helm-scale-large":
        reaper = _container(_pod_spec(enabled, "-stm-reaper"), "stm-reaper")
        refs = [s["secretRef"]["name"] for s in reaper.get("envFrom", []) if "secretRef" in s]
        assert "rag-mcp-server-model-keys" in refs, "stm-reaper must envFrom model-keys for QDRANT_API_KEY"


@HELMSKIP
@pytest.mark.parametrize("chart", CHARTS)
def test_qdrant_api_key_override_and_opt_out(chart: str) -> None:
    pinned = _model_keys(_render_ok(chart, "--set", "qdrant.apiKey=my-pinned-qdrant-key"))
    assert pinned["QDRANT_API_KEY"] == "my-pinned-qdrant-key"
    open_ = _model_keys(_render_ok(chart, "--set", "qdrant.allowUnauthenticated=true"))
    assert open_["QDRANT_API_KEY"] == "", "explicit opt-out restores keyless qdrant"
    # user-secret mode: chart invents no key; qdrant reads via envFrom both Secrets
    out = _render_ok(chart, "--set", "modelSecrets.existingSecret=user-keys")
    assert _model_keys(out)["QDRANT_API_KEY"] == ""
    sts = next(d for d in _by_kind(out, "StatefulSet") if d["metadata"]["name"].endswith("-qdrant"))
    c = sts["spec"]["template"]["spec"]["containers"][0]
    assert "QDRANT__SERVICE__API_KEY" not in _env_map(c), "explicit env would shadow the user Secret"
    refs = [s["secretRef"]["name"] for s in c.get("envFrom", [])]
    assert refs == ["rag-mcp-server-model-keys", "user-keys"], refs
    # requirePinnedKeys covers the generated qdrant key
    err = _render_fail(
        chart, "--set", "security.requirePinnedKeys=true",
        "--set", "security.apiKey=k", "--set", "security.mediaTokenSecret=t",
        "--set", "redis.password=p",
    )
    assert "QDRANT_API_KEY" in err


# ---------------------------------------------------------------------------
# 3. Embed-batcher token
# ---------------------------------------------------------------------------


@HELMSKIP
def test_embed_batcher_token_large() -> None:
    rendered = _render_ok("helm-scale-large")
    data = _model_keys(rendered)
    assert len(data.get("EMBED_BATCHER_TOKEN", "")) == 64, "embed-batcher token must be generated"
    eb = _container(_pod_spec(rendered, "-embed-batcher"), "embed-batcher")
    refs = [s["secretRef"]["name"] for s in eb.get("envFrom", []) if "secretRef" in s]
    assert "rag-mcp-server-model-keys" in refs
    dep = _pod_spec(rendered, "rag-mcp-server")
    for cname in ("rag-api-server", "rag-mcp-server"):
        c = _container(dep, cname)
        refs = [s["secretRef"]["name"] for s in c.get("envFrom", []) if "secretRef" in s]
        assert "rag-mcp-server-model-keys" in refs, f"{cname} must receive EMBED_BATCHER_TOKEN"
    # pinned override + disabled => empty (no generated token)
    pinned = _model_keys(_render_ok("helm-scale-large", "--set", "embedBatcher.token=my-batcher-token"))
    assert pinned["EMBED_BATCHER_TOKEN"] == "my-batcher-token"
    off = _model_keys(_render_ok("helm-scale-large", "--set", "embedBatcher.enabled=false"))
    assert off["EMBED_BATCHER_TOKEN"] == ""
    open_ = _model_keys(_render_ok("helm-scale-large", "--set", "embedBatcher.allowUnauthenticated=true"))
    assert open_["EMBED_BATCHER_TOKEN"] == "", "explicit opt-out restores the open batcher"
    assert _values("helm-scale-large", "values.yaml")["embedBatcher"]["allowUnauthenticated"] is False
    # user-secret mode never invents material
    user = _model_keys(_render_ok("helm-scale-large", "--set", "modelSecrets.existingSecret=user-keys"))
    assert user["EMBED_BATCHER_TOKEN"] == ""
    # requirePinnedKeys covers the token
    err = _render_fail(
        "helm-scale-large", "--set", "security.requirePinnedKeys=true",
        "--set", "security.apiKey=k", "--set", "security.mediaTokenSecret=t",
        "--set", "redis.password=p", "--set", "qdrant.apiKey=q",
    )
    assert "EMBED_BATCHER_TOKEN" in err


@HELMSKIP
@pytest.mark.parametrize("chart", ["helm", "helm-scale-medium"])
def test_no_embed_batcher_token_where_no_batcher(chart: str) -> None:
    assert "EMBED_BATCHER_TOKEN" not in _model_keys(_render_ok(chart))


# ---------------------------------------------------------------------------
# 4. /metrics exposure
# ---------------------------------------------------------------------------


@HELMSKIP
@pytest.mark.parametrize("chart", CHARTS)
def test_metrics_blocked_at_gateway_while_unauthenticated(chart: str) -> None:
    vs = _by_kind(_render_ok(chart), "VirtualService")[0]
    rules = vs["spec"]["http"]
    blocked = [r for r in rules if r.get("match", [{}])[0].get("uri", {}).get("exact") == "/metrics"]
    assert blocked and blocked[0].get("directResponse", {}).get("status") == 404, (
        "metricsAuth false + rendered VirtualService must answer /metrics with 404"
    )
    authed = _by_kind(_render_ok(chart, "--set", "security.metricsAuth=true"), "VirtualService")[0]
    assert not [r for r in authed["spec"]["http"] if r.get("match", [{}])[0].get("uri", {}).get("exact") == "/metrics"]
    dep = _pod_spec(_render_ok(chart, "--set", "security.metricsAuth=true"), "rag-mcp-server")
    assert _env_map(_container(dep, "rag-api-server"))["RAG_METRICS_AUTH"]["value"] == "true"


@HELMSKIP
@pytest.mark.parametrize("chart", CHARTS)
def test_servicemonitor_auto_bearer_and_selector(chart: str) -> None:
    out = _render_ok(chart, "--set", "metrics.serviceMonitor=true", "--set", "security.metricsAuth=true")
    sm = _by_kind(out, "ServiceMonitor")[0]
    assert sm["spec"]["selector"]["matchLabels"]["app.kubernetes.io/component"] == "api"
    ep = sm["spec"]["endpoints"][0]
    assert ep["bearerTokenSecret"] == {"name": "rag-mcp-server-model-keys", "key": "RAG_API_KEY"}
    # security.existingSecret supplies RAG_API_KEY -> bearer follows it
    out2 = _render_ok(
        chart, "--set", "metrics.serviceMonitor=true", "--set", "security.metricsAuth=true",
        "--set", "security.existingSecret=rag-platform-keys",
    )
    ep2 = _by_kind(out2, "ServiceMonitor")[0]["spec"]["endpoints"][0]
    assert ep2["bearerTokenSecret"] == {"name": "rag-platform-keys", "key": "RAG_API_KEY"}
    # explicit override still wins
    out3 = _render_ok(
        chart, "--set", "metrics.serviceMonitor=true", "--set", "security.metricsAuth=true",
        "--set", "metrics.serviceMonitorBearerSecret=scrape-secret",
        "--set", "metrics.serviceMonitorBearerSecretKey=token",
    )
    ep3 = _by_kind(out3, "ServiceMonitor")[0]["spec"]["endpoints"][0]
    assert ep3["bearerTokenSecret"] == {"name": "scrape-secret", "key": "token"}
    # metricsAuth off -> no bearer token (in-cluster-only posture)
    off = _by_kind(_render_ok(chart, "--set", "metrics.serviceMonitor=true"), "ServiceMonitor")[0]
    assert "bearerTokenSecret" not in off["spec"]["endpoints"][0]
    # only the API Service carries the component label the monitor selects
    svcs = {(s["metadata"]["name"], s["metadata"]["labels"].get("app.kubernetes.io/component")) for s in _by_kind(out, "Service")}
    assert ("rag-mcp-server-api", "api") in svcs
    assert ("rag-mcp-server-mcp", "mcp") in svcs


@HELMSKIP
@pytest.mark.parametrize("chart", CHARTS)
def test_shipped_profiles_enable_metrics_auth(chart: str) -> None:
    for name in ("values.g2.yaml", "values.hosted-trial.yaml"):
        vals = _values(chart, f"values-examples/{name}")
        assert vals["security"]["metricsAuth"] is True, f"{chart}/{name}: metricsAuth must ship true"


# ---------------------------------------------------------------------------
# 5. STM delete opt-in
# ---------------------------------------------------------------------------


@HELMSKIP
def test_stm_delete_opt_in_flag() -> None:
    vals = _values("helm-scale-large", "values.yaml")["shortTermMemory"]
    assert vals["deleteDatasetsOnExpiry"] is False
    base = _render_ok("helm-scale-large", "--set", "shortTermMemory.enabled=true", "--set", "shortTermMemory.nameSalt=s")
    args = next(c for c in _pod_spec(base, "-stm-reaper")["containers"] if c["name"] == "stm-reaper")["args"]
    assert "--delete-expired-datasets" not in args, "default (false) must not pass the Phase-2 flag"
    opt = _render_ok(
        "helm-scale-large", "--set", "shortTermMemory.enabled=true", "--set", "shortTermMemory.nameSalt=s",
        "--set", "shortTermMemory.deleteDatasetsOnExpiry=true",
    )
    args2 = next(c for c in _pod_spec(opt, "-stm-reaper")["containers"] if c["name"] == "stm-reaper")["args"]
    assert "--delete-expired-datasets" in args2, "opt-in true must pass the Phase-2 flag"
    tpl = (REPO / "helm-scale-large/templates/stm-reaper-cronjob.yaml").read_text()
    assert "never deletes a dataset" not in tpl.replace("NEVER deletes a dataset", "")


# ---------------------------------------------------------------------------
# 6. STM nameSalt existingSecret / no-shadow
# ---------------------------------------------------------------------------


@HELMSKIP
def test_stm_name_salt_sources() -> None:
    base = _render_ok("helm-scale-large", "--set", "shortTermMemory.enabled=true")
    for cname in ("rag-api-server", "rag-mcp-server"):
        c = _container(_pod_spec(base, "rag-mcp-server"), cname)
        assert "RAG_STM_NAME_SALT" not in _env_map(c), (
            f"{cname}: unset inline salt must be OMITTED so envFrom/existingSecret is not shadowed"
        )
    inline = _render_ok(
        "helm-scale-large", "--set", "shortTermMemory.enabled=true", "--set", "shortTermMemory.nameSalt=inline-salt",
    )
    for cname in ("rag-api-server", "rag-mcp-server"):
        e = _env_map(_container(_pod_spec(inline, "rag-mcp-server"), cname))["RAG_STM_NAME_SALT"]
        assert e["value"] == "inline-salt"
    existing = _render_ok(
        "helm-scale-large", "--set", "shortTermMemory.enabled=true",
        "--set", "shortTermMemory.nameSaltExistingSecret=stm-salt", "--set", "shortTermMemory.nameSalt=s",
    )
    for cname in ("rag-api-server", "rag-mcp-server"):
        e = _env_map(_container(_pod_spec(existing, "rag-mcp-server"), cname))["RAG_STM_NAME_SALT"]
        assert e["valueFrom"]["secretKeyRef"] == {"name": "stm-salt", "key": "RAG_STM_NAME_SALT"}
    keyed = _render_ok(
        "helm-scale-large", "--set", "shortTermMemory.enabled=true",
        "--set", "shortTermMemory.nameSaltExistingSecret=stm-salt",
        "--set", "shortTermMemory.nameSaltExistingSecretKey=my-salt-key",
    )
    e = _env_map(_container(_pod_spec(keyed, "rag-mcp-server"), "rag-api-server"))["RAG_STM_NAME_SALT"]
    assert e["valueFrom"]["secretKeyRef"] == {"name": "stm-salt", "key": "my-salt-key"}
    # map form accepted too
    mapped = _render_ok(
        "helm-scale-large", "--set", "shortTermMemory.enabled=true",
        "--set", "shortTermMemory.nameSaltExistingSecret.name=stm-salt",
        "--set", "shortTermMemory.nameSaltExistingSecret.key=salt",
    )
    e = _env_map(_container(_pod_spec(mapped, "rag-mcp-server"), "rag-api-server"))["RAG_STM_NAME_SALT"]
    assert e["valueFrom"]["secretKeyRef"] == {"name": "stm-salt", "key": "salt"}


# ---------------------------------------------------------------------------
# 7. platformCa on embed-batcher + stm-reaper
# ---------------------------------------------------------------------------


@HELMSKIP
def test_platform_ca_wired_to_model_workloads() -> None:
    out = _render_ok(
        "helm-scale-large",
        "--set", "security.oidc.platformCa.configMapName=ezaf-root-ca",
        "--set", "shortTermMemory.enabled=true", "--set", "shortTermMemory.nameSalt=s",
    )
    for needle, cname in (("-embed-batcher", "embed-batcher"), ("-stm-reaper", "stm-reaper")):
        spec = _pod_spec(out, needle)
        c = _container(spec, cname)
        assert _env_map(c)["REMOTE_CA_BUNDLE"]["value"] == "/etc/platform-ca/ca-certificates.crt", cname
        mounts = {m["name"]: m["mountPath"] for m in c["volumeMounts"]}
        assert mounts["platform-ca"] == "/etc/platform-ca", cname
        vols = {v["name"]: v for v in spec["volumes"]}
        assert vols["platform-ca"]["configMap"]["name"] == "ezaf-root-ca", cname
    # absent when platformCa is unset (default render unchanged)
    plain = _render_ok("helm-scale-large", "--set", "shortTermMemory.enabled=true", "--set", "shortTermMemory.nameSalt=s")
    for needle in ("-embed-batcher", "-stm-reaper"):
        spec = _pod_spec(plain, needle)
        assert not any(v["name"] == "platform-ca" for v in spec["volumes"])


# ---------------------------------------------------------------------------
# 8. values-examples sanitisation + packaging
# ---------------------------------------------------------------------------


def test_examples_sanitised_and_helmignored() -> None:
    for chart in CHARTS:
        hi = (REPO / chart / ".helmignore").read_text()
        assert "values-examples/" in hi, f"{chart}: values-examples must be excluded from packaging"
        assert "local/" in hi
        for f in (REPO / chart / "values-examples").glob("*.yaml"):
            text = f.read_text()
            for bad in ("project-user-andrew-bydlon", "rdlabs.hpecorp.net", "172.28.1."):
                assert bad not in text, f"{f}: live internal value {bad!r} leaked into examples"
    base_g2 = (REPO / "helm/values-examples/values.g2.yaml").read_text()
    assert "redis:\n  enabled:" not in base_g2, "base examples must not set the dead redis.enabled key"
    hardened = (REPO / "helm/values-examples/values-hardened-g2.yaml").read_text()
    for bad in ("pcai-llm", "dsh-web-helm", "owebui0-11-0", "opencode-web-helm", "172.28."):
        assert bad not in hardened, f"hardened overlay still names live topology {bad!r}"
    assert "<NODE_IP_1>/32" in hardened and "<LLM_GATEWAY_NAMESPACE>" in hardened


def test_readme_claims_accurate() -> None:
    for chart in CHARTS:
        readme = (REPO / chart / "values-examples/README.md").read_text()
        assert "complete paste-ready values documents" not in readme
        assert "near-complete" in readme, f"{chart}: README must state the profiles are not exhaustive"
        assert "rdlabs.hpecorp.net" not in readme
        assert "excluded from the packaged chart" in readme


# ---------------------------------------------------------------------------
# 9. Drift fixes
# ---------------------------------------------------------------------------


@HELMSKIP
@pytest.mark.parametrize("chart", CHARTS)
def test_hybrid_embedding_scores_off_everywhere(chart: str) -> None:
    assert _values(chart, "values.yaml")["app"]["hybridEmbeddingScores"] is False
    cm = _by_kind(_render_ok(chart), "ConfigMap")[0]["data"]
    assert cm["RAG_HYBRID_EMBEDDING_SCORES"] == "0"


@HELMSKIP
def test_medium_renders_qdrant_replicas() -> None:
    cm = _by_kind(_render_ok("helm-scale-medium"), "ConfigMap")[0]["data"]
    assert cm["QDRANT_REPLICAS"] == "2", cm.get("QDRANT_REPLICAS")
    large = _by_kind(_render_ok("helm-scale-large"), "ConfigMap")[0]["data"]
    assert large["QDRANT_REPLICAS"] == "3"


@HELMSKIP
@pytest.mark.parametrize("chart", CHARTS)
def test_ezua_gating_and_mcp_route(chart: str) -> None:
    default = _docs(_render_ok(chart))
    assert any(d["kind"] == "AuthorizationPolicy" for d in default)
    assert any(d["kind"] == "ClusterPolicy" for d in default)
    assert any(d["kind"] == "VirtualService" for d in default)
    off = _docs(_render_ok(chart, "--set", "ezua.enabled=false"))
    for kind in ("AuthorizationPolicy", "ClusterPolicy", "VirtualService"):
        assert not [d for d in off if d["kind"] == kind], f"{chart}: {kind} must not render with ezua.enabled=false"
    vs_on = _by_kind(_render_ok(chart), "VirtualService")[0]
    assert any(r.get("match", [{}])[0].get("uri", {}).get("prefix") == "/mcp" for r in vs_on["spec"]["http"])
    no_mcp = _docs(_render_ok(chart, "--set", "mcp.enabled=false"))
    vs_off = next(d for d in no_mcp if d["kind"] == "VirtualService")
    assert not any(r.get("match", [{}])[0].get("uri", {}).get("prefix") == "/mcp" for r in vs_off["spec"]["http"]), (
        f"{chart}: /mcp route must be gated on mcp.enabled"
    )


@HELMSKIP
@pytest.mark.parametrize("chart", CHARTS)
def test_backup_bucket_render_guard(chart: str) -> None:
    err = _render_fail(chart, "--set", "backups.enabled=true")
    assert "backups.bucket" in err
    ok = _render_ok(chart, "--set", "backups.enabled=true", "--set", "backups.bucket=s3://bkt")
    assert any(d["kind"] == "CronJob" and "backups" in d["metadata"]["name"] for d in _docs(ok))


@HELMSKIP
def test_stm_reaper_component_label() -> None:
    out = _render_ok("helm-scale-large", "--set", "shortTermMemory.enabled=true", "--set", "shortTermMemory.nameSalt=s")
    for d in _by_kind(out, "CronJob"):
        labels = d["spec"]["jobTemplate"]["spec"]["template"]["metadata"]["labels"]
        if "stm-reaper" in d["metadata"]["name"]:
            assert labels.get("app.kubernetes.io/component") == "stm-reaper"
        else:
            assert "app.kubernetes.io/component" not in labels, "backup/watched cron pods stay bare app label"

# ---------------------------------------------------------------------------
# 10. MCP DNS-rebinding host allowlist + gunicorn access-log query redaction
#     (lead notes from fix-mcp / fix-api, 2026-12-21)
# ---------------------------------------------------------------------------


@HELMSKIP
@pytest.mark.parametrize("chart", CHARTS)
def test_remote_tls_insecure_opt_in(chart: str) -> None:
    """Late rework (sec-supply #3): remote model TLS verification is ON by
    default (no REMOTE_TLS_INSECURE); rag.remoteInsecureTls=true is the ONLY
    way the chart renders the explicit insecure opt-in."""
    assert _values(chart, "values.yaml")["rag"]["remoteInsecureTls"] is False
    default_cm = _by_kind(_render_ok(chart), "ConfigMap")[0]["data"]
    assert "REMOTE_TLS_INSECURE" not in default_cm, "default must keep TLS verification ON"
    insecure_cm = _by_kind(
        _render_ok(chart, "--set", "rag.remoteInsecureTls=true"), "ConfigMap"
    )[0]["data"]
    assert insecure_cm["REMOTE_TLS_INSECURE"] == "true"
    # falsy spellings do not render the env either
    still_on = _by_kind(
        _render_ok(chart, "--set", "rag.remoteInsecureTls=false"), "ConfigMap"
    )[0]["data"]
    assert "REMOTE_TLS_INSECURE" not in still_on


@HELMSKIP
@pytest.mark.parametrize("chart", CHARTS)
def test_mcp_host_allowlist_wired(chart: str) -> None:
    cm = _by_kind(_render_ok(chart), "ConfigMap")[0]["data"]
    assert cm["MCP_HOSTNAME"] == "rag-mcp-server.${DOMAIN_NAME}", cm.get("MCP_HOSTNAME")
    assert cm["MCP_EXTRA_ALLOWED_HOSTS"].split(",") == [
        "rag-mcp-server-mcp:*",
        "rag-mcp-server-mcp.default:*",
        "rag-mcp-server-mcp.default.svc:*",
        "rag-mcp-server-mcp.default.svc.cluster.local:*",
    ]
    ov = _by_kind(
        _render_ok(
            chart, "--set", "mcp.hostname=my.example.com",
            "--set", "mcp.extraAllowedHosts[0]=custom.example:*",
        ),
        "ConfigMap",
    )[0]["data"]
    assert ov["MCP_HOSTNAME"] == "my.example.com"
    assert ov["MCP_EXTRA_ALLOWED_HOSTS"].endswith(",custom.example:*")
    # no public VirtualService -> no pinned public FQDN, in-cluster hosts still wired
    off = _by_kind(_render_ok(chart, "--set", "ezua.enabled=false"), "ConfigMap")[0]["data"]
    assert off["MCP_HOSTNAME"] == ""
    assert "rag-mcp-server-mcp.default.svc.cluster.local:*" in off["MCP_EXTRA_ALLOWED_HOSTS"]
    # mcp disabled -> no MCP env keys rendered
    nomcp = _by_kind(_render_ok(chart, "--set", "mcp.enabled=false"), "ConfigMap")[0]["data"]
    assert "MCP_HOSTNAME" not in nomcp and "MCP_EXTRA_ALLOWED_HOSTS" not in nomcp


@HELMSKIP
@pytest.mark.parametrize("chart", ["helm-scale-medium", "helm-scale-large"])
def test_gunicorn_access_logformat_omits_query(chart: str) -> None:
    cmd = _container(_pod_spec(_render_ok(chart), "rag-mcp-server"), "rag-api-server")["command"]
    i = cmd.index("--access-logformat")
    fmt = cmd[i + 1]
    assert "%(U)s" in fmt and "%(r)s" not in fmt and "%(q)s" not in fmt, fmt

