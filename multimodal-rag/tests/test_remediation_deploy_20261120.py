"""Remediation tests for the deploy zone (audit 2026-11-20).

Fails-before / passes-after coverage for every deploy-zone fix of the
2026-11-20 audit wave (P2-25 … P2-33 + P3), across all THREE charts where a
finding touches charts:

  * P2-25  the cron readiness gate must require ALL qdrant peers — the
            Service is headless with publishNotReadyAddresses=true, so ONE
            urlopen against its DNS name samples ONE random peer and a
            half-joined cluster passed with ~(ready/N) probability;
  * P2-26  pod-level seccompProfile: RuntimeDefault + runAsNonRoot in every
            chart; the chown init container is the single DOCUMENTED
            exception; qdrant non-root is a documented opt-in (live PVCs are
            root-owned — flipping it blind crash-loops the STS);
  * P2-27  docker/requirements.txt pins openai EXACTLY and documents the
            pin policy;
  * P2-28  the Dockerfile tokenizer ADD carries --checksum (build-arg fed,
            fail-closed default);
  * P2-29  Redis no longer ships unauthenticated by default: the scale
            charts generate a sticky password when none is sourced, redis-
            server ALWAYS runs --requirepass, redis.allowUnauthenticated is
            the explicit opt-out, and security.requirePinnedKeys covers the
            new randomness;
  * P2-30  the REMOTE_CA_BUNDLE / security.oidc.platformCa TLS opt-out is
            wired in ALL charts and documented in every values.yaml;
  * P2-31  bump_version.sh must handle a digest-pinned image (the shared
            root script is OUTSIDE this zone — the test pins the contract
            the cross-zone patch must satisfy);
  * P2-32  scripts/generate_model_values.py defaults to a SECRET-FREE
            modelSecrets block (--include-secrets is the opt-in);
  * P2-33  the image interpreter matches the interpreter CI tests;
  * P3     qdrant PVC retention policy in every chart with a StatefulSet, a
            gated PrometheusRule alert pack, and the /metrics exposure
            documented next to metricsAuth.

Skipped when the helm binary is unavailable (suite skip conventions).

Run::

    pytest tests/test_remediation_deploy_20261120.py -q
"""

import contextlib
import io
import re
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
CHARTS = ["helm", "helm-scale-medium", "helm-scale-large"]
SCALE_CHARTS = ["helm-scale-medium", "helm-scale-large"]


def _helm_available() -> bool:
    return shutil.which("helm") is not None


HELMSKIP = pytest.mark.skipif(not _helm_available(), reason="helm binary not available")


def _render_ok(chart: str, *set_args: str) -> str:
    proc = subprocess.run(
        ["helm", "template", "render-test", str(REPO / chart), *set_args],
        capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, f"helm template failed for {chart}:" + chr(10) + proc.stderr
    return proc.stdout


def _render_err(chart: str, *set_args: str) -> str:
    proc = subprocess.run(
        ["helm", "template", "render-test", str(REPO / chart), *set_args],
        capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode != 0, "expected the render to FAIL, got:" + chr(10) + proc.stdout[:800]
    return proc.stderr


def _docs(rendered: str) -> list[dict]:
    return [d for d in yaml.safe_load_all(rendered) if isinstance(d, dict)]


def _pod_specs(rendered: str) -> list[tuple[str, dict]]:
    """(object name, pod spec) for every workload pod template in the render."""
    out = []
    for d in _docs(rendered):
        kind = d.get("kind")
        if kind in ("Deployment", "StatefulSet"):
            out.append((d["metadata"]["name"], d["spec"]["template"]["spec"]))
        elif kind == "CronJob":
            out.append((d["metadata"]["name"], d["spec"]["jobTemplate"]["spec"]["template"]["spec"]))
    return out


def _doc_by(rendered: str, kind: str, needle: str) -> dict:
    for d in _docs(rendered):
        if d.get("kind") == kind and needle in d["metadata"]["name"]:
            return d
    raise AssertionError(f"no {kind} named like {needle!r} in the render")


def _model_keys_secret(rendered: str) -> dict:
    for d in _docs(rendered):
        if d.get("kind") == "Secret" and d["metadata"]["name"].endswith("-model-keys"):
            return d.get("stringData") or {}
    raise AssertionError("model-keys Secret not found in render")


def _gate_code(rendered: str, cron_needle: str) -> str:
    cron = _doc_by(rendered, "CronJob", cron_needle)
    inits = cron["spec"]["jobTemplate"]["spec"]["template"]["spec"]["initContainers"]
    gate = [c for c in inits if c["name"] == "wait-for-qdrant"]
    assert len(gate) == 1, "exactly one wait-for-qdrant init container"
    cmd = gate[0]["command"]
    assert cmd[:2] == ["python", "-c"], cmd
    code = cmd[2]
    compile(code, "gate", "exec")  # the rendered embedded script must be valid Python
    return code


# ---------------------------------------------------------------------------
# P2-25 — the cron readiness gate requires ALL qdrant peers
# ---------------------------------------------------------------------------


def _enabled_args(cron: str) -> tuple[str, ...]:
    if cron == "backups":
        # 2026-12-21: backups.enabled now fails the render without a bucket.
        return ("--set", "backups.enabled=true", "--set", "backups.bucket=test-bucket")
    if cron == "watched-sources":
        return (
            "--set", "watchedSources.enabled=true",
            "--set", "watchedSources.sources[0].dataset=reports",
            "--set", "watchedSources.sources[0].prefixes[0]=s3://mm-rag-drop/reports/",
        )
    return ("--set", "shortTermMemory.enabled=true")  # stm-reaper (large only)


GATES = [
    ("helm", "backups"),
    ("helm", "watched-sources"),
    ("helm-scale-medium", "backups"),
    ("helm-scale-medium", "watched-sources"),
    ("helm-scale-large", "backups"),
    ("helm-scale-large", "watched-sources"),
    ("helm-scale-large", "stm-reaper"),
]


@HELMSKIP
@pytest.mark.parametrize("chart,cron", GATES)
def test_p2_25_cron_gate_resolves_all_peers(chart: str, cron: str) -> None:
    """The gate must enumerate the headless Service membership and require
    every peer — not sample ONE urlopen against the Service DNS name."""
    code = _gate_code(_render_ok(chart, *_enabled_args(cron)), cron)
    assert "getaddrinfo" in code, "the gate must resolve the peer list via DNS"
    assert "peer_ips" in code, "the gate must iterate over the resolved peers"
    assert "for ip in peers" in code, "every resolved peer must be probed"
    # the old single-URL shape is gone: no bare service-DNS urlopen target
    assert "url = " not in code, "no single pre-built URL — each PEER gets its own"


_WRAPPER = """import sys, types
code = open(sys.argv[1]).read()
scenario = sys.argv[2]

class _Resp:
    def __init__(self, status):
        self.status = status
    def __enter__(self):
        return self
    def __exit__(self, *a):
        return False

probed = []

def fake_urlopen(url, timeout=None):
    host = url.split("//")[1].split(":")[0]
    probed.append(host)
    if scenario == "half" and host == "10.0.0.2":
        raise OSError("connection refused")
    return _Resp(200)

fake_urllib = types.ModuleType("urllib.request")
fake_urllib.urlopen = fake_urlopen
fake_socket = types.ModuleType("socket")
fake_socket.getaddrinfo = lambda h, p, *a, **k: [
    (2, 1, 6, "", (ip, p)) for ip in ("10.0.0.1", "10.0.0.2")
]
fake_socket.gaierror = OSError
fake_socket.SOCK_STREAM = 1
class _FakeTime:
    t = 1000.0
    @staticmethod
    def time():
        return _FakeTime.t
    @staticmethod
    def sleep(s):
        _FakeTime.t += s
fake_time = types.ModuleType("time")
fake_time.time = _FakeTime.time
fake_time.sleep = _FakeTime.sleep
sys.modules.update({"urllib.request": fake_urllib, "socket": fake_socket, "time": fake_time})
import urllib  # noqa: E402  — bind the fake on the REAL parent package too: the gate
urllib.request = fake_urllib  # does `import urllib.request` then uses urllib.request.urlopen
g = {"__name__": "gate"}
rc = 0
try:
    # nosemgrep: AEGIS-LLM-002 — the test executes the gate script rendered from the chart; that is the test
    exec(compile(code, "gate", "exec"), g)
except SystemExit as e:
    rc = int(e.code or 0)
print("PROBED:" + ",".join(sorted(probed)))
sys.exit(rc)
"""


@HELMSKIP
@pytest.mark.parametrize("scenario,expected_rc", [("half", 1), ("full", 0)])
def test_p2_25_gate_behavior(scenario: str, expected_rc: int, tmp_path: Path) -> None:
    """Behavioural pin: with one of TWO peers answering 503 the gate must
    keep waiting and FAIL the tick (old code exited 0 on the first 200);
    with both peers answering 200 it passes."""
    code = _gate_code(_render_ok("helm", *_enabled_args("backups")), "backups")
    (tmp_path / "gate.py").write_text(code)
    (tmp_path / "wrapper.py").write_text(_WRAPPER)
    proc = subprocess.run(
        [sys.executable, str(tmp_path / "wrapper.py"), str(tmp_path / "gate.py"), scenario],
        capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == expected_rc, (
        f"scenario {scenario}: exit {proc.returncode} != {expected_rc}" + chr(10) + proc.stdout + proc.stderr
    )
    probed = proc.stdout.strip().split("PROBED:", 1)[1]
    assert "10.0.0.1" in probed and "10.0.0.2" in probed, f"all peers probed, got {probed}"


# ---------------------------------------------------------------------------
# P2-26 — pod-level seccompProfile + runAsNonRoot (documented exceptions)
# ---------------------------------------------------------------------------


_ALL_ENABLED = (
    "--set", "backups.enabled=true",
    # 2026-12-21: backups.enabled now fails the render without a bucket.
    "--set", "backups.bucket=test-bucket",
    "--set", "watchedSources.enabled=true",
    "--set", "watchedSources.sources[0].dataset=reports",
    "--set", "watchedSources.sources[0].prefixes[0]=s3://mm-rag-drop/reports/",
    "--set", "redis.enabled=true",
    "--set", "shortTermMemory.enabled=true",
    "--set", "embedBatcher.enabled=true",
)


@HELMSKIP
@pytest.mark.parametrize("chart", CHARTS)
def test_p2_26_every_pod_has_runtimedefault_seccomp(chart: str) -> None:
    pods = _pod_specs(_render_ok(chart, *_ALL_ENABLED))
    assert pods, "the enabled render must contain workload pods"
    for name, spec in pods:
        sc = spec.get("securityContext") or {}
        assert (sc.get("seccompProfile") or {}).get("type") == "RuntimeDefault", (
            f"pod {name}: pod-level seccompProfile RuntimeDefault missing"
        )


@HELMSKIP
@pytest.mark.parametrize("chart", CHARTS)
def test_p2_26_pods_run_nonroot_except_qdrant(chart: str) -> None:
    pods = _pod_specs(_render_ok(chart, *_ALL_ENABLED))
    for name, spec in pods:
        sc = spec.get("securityContext") or {}
        if "-qdrant" in name:
            # documented opt-in (live PVCs are root-owned) — OFF by default
            assert sc.get("runAsNonRoot") is False, f"qdrant pod {name}: default must stay root-compatible"
        else:
            assert sc.get("runAsNonRoot") is True, f"pod {name}: pod-level runAsNonRoot missing"


@HELMSKIP
@pytest.mark.parametrize("chart", CHARTS)
def test_p2_26_qdrant_nonroot_opt_in(chart: str) -> None:
    sts = _doc_by(_render_ok(chart, "--set", "qdrant.runAsNonRoot=true"), "StatefulSet", "-qdrant")
    sc = sts["spec"]["template"]["spec"]["securityContext"]
    assert sc.get("runAsNonRoot") is True
    assert sc.get("runAsUser") == 1000 and sc.get("fsGroup") == 1000


@HELMSKIP
@pytest.mark.parametrize("chart", CHARTS)
def test_p2_26_chown_init_container_is_the_documented_exception(chart: str) -> None:
    dep = _doc_by(_render_ok(chart), "Deployment", "")
    inits = dep["spec"]["template"]["spec"]["initContainers"]
    chown = [c for c in inits if c["name"] == "fix-pvc-permissions"]
    assert len(chown) == 1
    sc = chown[0]["securityContext"]
    assert sc.get("runAsUser") == 0 and sc.get("runAsNonRoot") is False, (
        "the chown init container must EXPLICITLY declare its root exception"
    )
    tpl = (REPO / chart / "templates" / "deployment.yaml").read_text()
    assert "deliberate, DOCUMENTED exception" in tpl, (
        "the root init container must carry the P2-26 annotation comment"
    )


# ---------------------------------------------------------------------------
# P2-29 — Redis no longer ships unauthenticated by default (scale charts)
# ---------------------------------------------------------------------------


@HELMSKIP
@pytest.mark.parametrize("chart", SCALE_CHARTS)
def test_p2_29_redis_password_generated_by_default(chart: str) -> None:
    data = _model_keys_secret(_render_ok(chart))
    pw = data.get("REDIS_PASSWORD", "")
    assert re.fullmatch(r"[0-9a-f]{64}", pw), f"expected a generated password, got {pw!r}"


@HELMSKIP
@pytest.mark.parametrize("chart", SCALE_CHARTS)
def test_p2_29_redis_server_always_requires_pass(chart: str) -> None:
    rendered = _render_ok(chart, "--set", "redis.enabled=true")
    redis_doc = next(d for d in rendered.split(chr(10) + "---" + chr(10)) if "redis-server" in d)
    assert "--requirepass \"$REDIS_PASSWORD\"" in redis_doc, "redis-server must ALWAYS run --requirepass"
    # the auth-off branch is gone: requirepass is not behind an if any more
    assert not re.search(r"exec redis-server --save . --appendonly no$", redis_doc, re.MULTILINE), (
        "the unauthenticated redis-server invocation must no longer exist"
    )


@HELMSKIP
@pytest.mark.parametrize("chart", SCALE_CHARTS)
def test_p2_29_allow_unauthenticated_opt_out(chart: str) -> None:
    data = _model_keys_secret(_render_ok(chart, "--set", "redis.allowUnauthenticated=true"))
    assert data.get("REDIS_PASSWORD") == "", "the explicit opt-out must restore auth-off"


@HELMSKIP
@pytest.mark.parametrize("chart", SCALE_CHARTS)
def test_p2_29_values_seed_still_wins(chart: str) -> None:
    data = _model_keys_secret(_render_ok(chart, "--set", "redis.password=seed-pw"))
    assert data.get("REDIS_PASSWORD") == "seed-pw", "an operator-pinned password must seed verbatim"


@HELMSKIP
@pytest.mark.parametrize("chart", SCALE_CHARTS)
def test_p2_29_user_secret_mode_stays_deterministic(chart: str) -> None:
    args = (
        "--set", "modelSecrets.existingSecret=user-keys",
        "--set", "models.embedder.url=https://emb.example/v1",
        "--set", "security.existingSecret=operator-owned",
    )
    assert _render_ok(chart, *args) == _render_ok(chart, *args), (
        "user-secret mode never invents material — renders must stay byte-identical"
    )


@HELMSKIP
@pytest.mark.parametrize("chart", SCALE_CHARTS)
def test_p2_29_require_pinned_keys_covers_redis(chart: str) -> None:
    err = _render_err(
        chart,
        "--set", "security.requirePinnedKeys=true",
        "--set", "security.apiKey=k",
        "--set", "security.mediaTokenSecret=t",
    )
    assert "no REDIS_PASSWORD source" in err, (
        "the P2-13 offline-rotation guard must also cover the generated redis password"
    )


@HELMSKIP
def test_p2_29_base_chart_keeps_seed_only_semantics() -> None:
    """helm/ ships no redis-server: its Secret must keep rendering "" (an
    external redis is the operator\u0027s to configure) — unchanged by P2-29."""
    data = _model_keys_secret(_render_ok("helm"))
    assert data.get("REDIS_PASSWORD") == ""


# ---------------------------------------------------------------------------
# P2-30 — REMOTE_CA_BUNDLE / platformCa wiring + documentation in ALL charts
# ---------------------------------------------------------------------------


@HELMSKIP
@pytest.mark.parametrize("chart", CHARTS)
def test_p2_30_platform_ca_wiring_renders(chart: str) -> None:
    rendered = _render_ok(chart, "--set", "security.oidc.platformCa.configMapName=ezaf-root-ca")
    dep = _doc_by(rendered, "Deployment", "")
    envs = []
    mounts = []
    for c in dep["spec"]["template"]["spec"]["containers"]:
        envs += [e for e in c.get("env", []) if e.get("name") == "REMOTE_CA_BUNDLE"]
        mounts += [m for m in c.get("volumeMounts", []) if m.get("name") == "platform-ca"]
    assert len(envs) == 2, "BOTH containers (api + mcp) must receive REMOTE_CA_BUNDLE"
    assert all(e["value"] == "/etc/platform-ca/ca-certificates.crt" for e in envs)
    assert len(mounts) == 2, "BOTH containers must mount the bundle read-only"
    vols = [v for v in dep["spec"]["template"]["spec"].get("volumes", []) if v.get("name") == "platform-ca"]
    assert len(vols) == 1 and vols[0]["configMap"]["name"] == "ezaf-root-ca"


@HELMSKIP
@pytest.mark.parametrize("chart", CHARTS)
def test_p2_30_platform_ca_gated_by_default(chart: str) -> None:
    assert "REMOTE_CA_BUNDLE" not in _render_ok(chart), "default render must stay clean"


@pytest.mark.parametrize("chart", CHARTS)
def test_p2_30_tls_verify_knob_documented(chart: str) -> None:
    values = (REPO / chart / "values.yaml").read_text()
    assert "REMOTE_CA_BUNDLE" in values, "the REMOTE_CA_BUNDLE opt-out must be documented in values.yaml"
    # Late TLS rework (2026-12-21): the old "verify=False default" note is gone.
    # values.yaml must document the NEW truth — verification ON by default, the
    # platformCa CA pin, and the explicit rag.remoteInsecureTls opt-out.
    assert "remoteInsecureTls" in values, "the rag.remoteInsecureTls opt-in must be documented in values.yaml"
    assert "system trust store" in values, "values.yaml must state remote model TLS verification is ON (system trust store)"
    parsed = yaml.safe_load(values)
    pca = parsed["security"]["oidc"].get("platformCa")
    assert pca is not None and "configMapName" in pca, "security.oidc.platformCa must exist in every chart"


# ---------------------------------------------------------------------------
# P2-27 / P2-28 / P2-33 — image supply chain and interpreter alignment
# ---------------------------------------------------------------------------


def test_p2_27_openai_pinned_with_policy() -> None:
    reqs = (REPO / "docker" / "requirements.txt").read_text()
    assert re.search(r"(?m)^openai==[0-9]+[.][0-9]+[.][0-9]+$", reqs), (
        "openai must be EXACTLY pinned (bare name = two builds, different bits)"
    )
    assert "PIN POLICY" in reqs, "the pin policy must be documented next to the pin"


def test_p2_28_tokenizer_add_has_checksum() -> None:
    dockerfile = (REPO / "docker" / "Dockerfile").read_text()
    assert "ADD --checksum=" in dockerfile, "the tokenizer ADD must be checksum-pinned (P2-28)"
    assert re.search(r"ARG QWEN_TOKENIZER_SHA256=sha256:[0-9a-f]{64}", dockerfile), (
        "the checksum must arrive via a sha256 build ARG"
    )
    # P2-28 completion (2026-11-20): the default is now the VERIFIED digest, so a
    # plain build works.  Guard against a re-introduced all-zero placeholder,
    # which made every un-argumented build fail closed.
    default = re.search(r"ARG QWEN_TOKENIZER_SHA256=sha256:([0-9a-f]{64})", dockerfile)
    assert default is not None
    assert default.group(1) != "0" * 64, (
        "the ARG default must be the verified tokenizer digest, not the all-zero placeholder"
    )
    add_line = [ln for ln in dockerfile.splitlines() if ln.startswith("ADD --checksum=")]
    assert len(add_line) == 1 and add_line[0].endswith("/app/tokenizer.json"), (
        "the checksummed ADD must still fetch the same Qwen tokenizer to the same path"
    )


def test_p2_33_image_interpreter_matches_ci() -> None:
    dockerfile = (REPO / "docker" / "Dockerfile").read_text()
    froms = re.findall(r"(?m)^FROM python:([0-9.]+)-slim", dockerfile)
    assert len(froms) >= 2 and len(set(froms)) == 1, "builder and runtime stages must use ONE interpreter"
    ci = (REPO / ".github" / "workflows" / "faithfulness-gate.yml").read_text()
    ci_version = re.search(r"python-version: \"([0-9.]+)\"", ci).group(1)
    # P2-33's contract is the interpreter SERIES, not the patch: the image
    # deliberately pins a reviewed full patch (3.14.10) while setup-python's
    # "3.14" resolves to whatever 3.14.x is current, and that expected patch
    # drift must not fail the gate.  A series mismatch (image 3.13 vs CI 3.14)
    # still fails — that is the drift this test exists to catch.
    image_series = ".".join(froms[0].split(".")[:2])
    ci_series = ".".join(ci_version.split(".")[:2])
    assert image_series == ci_series, (
        f"image ships python {froms[0]} but CI tests {ci_version} — the image and CI must run the same "
        f"interpreter series (P2-33)"
    )


# ---------------------------------------------------------------------------
# P2-31 — bump_version.sh must not silently redeploy an old digest-pinned image
# ---------------------------------------------------------------------------


@pytest.mark.xfail(
    reason="P2-31 cross-zone patch pending: bump_version.sh is a shared root script OUTSIDE the deploy "
    "zone — the lead applies the digest guard serially after the wave; this test pins that contract",
    strict=False,
)
def test_p2_31_bump_version_handles_digest() -> None:
    script = (REPO / "bump_version.sh").read_text()
    assert "digest" in script, (
        "bump_version.sh ignores image.digest entirely (0 matches): a digest-pinned site bumping versions "
        "silently redeploys the OLD image. The shared root script is outside the deploy zone — apply the "
        "cross-zone patch from the remediation report; it must refuse or clear the digest."
    )
    assert "P2-31" in script, "the digest handling must be annotated with the audit id (P2-31)"


# ---------------------------------------------------------------------------
# P2-32 — generate_model_values.py defaults to a secret-free block
# ---------------------------------------------------------------------------


def _run_gmv(monkeypatch: pytest.MonkeyPatch, argv: list[str]) -> dict:
    fake = types.ModuleType("multimodal_rag.utils.pcai_models")

    class _M:  # a minimal stand-in for one pcai model object
        model_name = "m"
        url_remote = "https://ep.example/v1"
        currently_deployed = True
        model_instantiation_class = None
        def __init__(self, key: str) -> None:
            self.api_key = key

    fake.qwen3_vl_8B = _M("JWT-EMBED")
    fake.qwen3_vl_reranker_8B = _M("JWT-RERANK")
    fake.qwen38_27B = _M("JWT-VLM")
    fake.cohere_transcribe_2_0 = _M("JWT-ASR")
    monkeypatch.setitem(sys.modules, "multimodal_rag.utils.pcai_models", fake)
    # A sys.modules stub alone is not enough: if ANY earlier test imported the
    # real pcai_models, the import system leaves it as an ATTRIBUTE on the
    # multimodal_rag.utils package, and "from multimodal_rag.utils import
    # pcai_models" resolves that attribute in preference to sys.modules.  That
    # is why this file passed alone and failed in a full run.
    import multimodal_rag.utils as _rag_utils

    monkeypatch.setattr(_rag_utils, "pcai_models", fake, raising=False)
    monkeypatch.setattr(sys, "argv", ["generate_model_values.py", *argv])
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        runpy = __import__("runpy")
        runpy.run_path(str(REPO / "scripts" / "generate_model_values.py"), run_name="__main__")
    return yaml.safe_load(buf.getvalue())


def test_p2_32_default_output_is_secret_free(monkeypatch: pytest.MonkeyPatch) -> None:
    values = _run_gmv(monkeypatch, [])
    assert values["models"]["embedder"]["url"] == "https://ep.example/v1"
    for role_key in ("embedderApiKey", "rerankerApiKey", "vlmApiKey", "asrApiKey"):
        assert values["modelSecrets"][role_key] == "", (
            f"{role_key}: the DEFAULT must be blank — live JWTs never land in a values YAML by default"
        )
    assert "JWT-" not in str(values), "no key material anywhere in the default output"


def test_p2_32_include_secrets_is_explicit_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    values = _run_gmv(monkeypatch, ["--include-secrets"])
    for role_key in ("embedderApiKey", "rerankerApiKey", "vlmApiKey", "asrApiKey"):
        assert values["modelSecrets"][role_key], f"{role_key}: --include-secrets must opt IN to the keys"


def test_p2_32_skip_secrets_still_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    """Back-compat: older invocations used --skip-secrets; it must stay a
    no-op alias of the (now default) blank behaviour."""
    values = _run_gmv(monkeypatch, ["--skip-secrets"])
    assert set(values["modelSecrets"].values()) == {""}


# ---------------------------------------------------------------------------
# P3 — retention policy, PrometheusRule pack, /metrics exposure note
# ---------------------------------------------------------------------------


@HELMSKIP
@pytest.mark.parametrize("chart", CHARTS)
def test_p3_qdrant_pvc_retention_policy(chart: str) -> None:
    sts = _doc_by(_render_ok(chart), "StatefulSet", "-qdrant")
    pol = sts["spec"].get("persistentVolumeClaimRetentionPolicy")
    assert pol == {"whenDeleted": "Retain", "whenScaled": "Retain"}, (
        "the Retain intent must be explicit in EVERY chart with a qdrant STS (P3)"
    )


@HELMSKIP
@pytest.mark.parametrize("chart", CHARTS)
def test_p3_prometheusrule_gated_and_rendering(chart: str) -> None:
    assert not [d for d in _docs(_render_ok(chart)) if d.get("kind") == "PrometheusRule"], (
        "default render stays clean — no PrometheusRule unless enabled"
    )
    both = _render_ok(chart, "--set", "metrics.serviceMonitor=true", "--set", "metrics.prometheusRule=true")
    rules = [d for d in _docs(both) if d.get("kind") == "PrometheusRule"]
    assert len(rules) == 1
    alerts = {r["alert"] for g in rules[0]["spec"]["groups"] for r in g["rules"]}
    assert {
        "RagApiTargetDown",
        "RagApiScrapeAbsent",
        "RagApiHTTP5xxRateHigh",
        "RagQdrantOpErrorRateHigh",
    } <= alerts
    # the alerts key off the app\u0027s own exported counters — keep the names honest
    metrics_src = (REPO / "src" / "multimodal_rag" / "utils" / "metrics.py").read_text()
    for metric in ("rag_http_requests_total", "rag_qdrant_ops_total"):
        assert metric in metrics_src, f"{metric} must exist in utils/metrics.py"
    # each half of the gate alone renders nothing
    only_rule = _render_ok(chart, "--set", "metrics.prometheusRule=true")
    assert not [d for d in _docs(only_rule) if d.get("kind") == "PrometheusRule"]


@pytest.mark.parametrize("chart", CHARTS)
def test_p3_metrics_exposure_documented(chart: str) -> None:
    values = (REPO / chart / "values.yaml").read_text()
    assert "app-key-EXEMPT" in values, (
        "metricsAuth: false while /metrics is routed externally must be called out in values.yaml (P3)"
    )


# ---------------------------------------------------------------------------
# Drift guard — the three charts must not re-diverge on the shared fixes
# ---------------------------------------------------------------------------


@HELMSKIP
@pytest.mark.parametrize("feature", ["peer_ips", "type: RuntimeDefault", "runAsNonRoot"])
def test_p2_fixes_present_in_all_three_chart_trees(feature: str) -> None:
    for chart in CHARTS:
        tpl_dir = REPO / chart / "templates"
        hits = sum(1 for f in tpl_dir.glob("*.yaml") if feature in f.read_text())
        assert hits >= 2, (
            f"{chart}: feature {feature!r} must appear across its templates (found in {hits} files)"
        )