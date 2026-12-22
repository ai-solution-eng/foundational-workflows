"""Secret-manifest template guard (2026-12-22).

The 2026-12-21 audit added two internal service-auth credentials
(QDRANT_API_KEY, EMBED_BATCHER_TOKEN).  In user-secret mode the chart never
generates them, so the operator-owned Secret MUST carry them — and the
placeholder template in values-examples/ is what operators copy.  When the
live G2 deployment enabled Qdrant auth, the in-tree companion lacked those two
keys; these tests make the "full scope + placeholders only + documented" claim
enforceable:

* secrets.template.yaml exists, is identical in all three charts'
  values-examples/, and lists every key the chart consumes through the four
  documented *.existingSecret hooks (incl. QDRANT_API_KEY + EMBED_BATCHER_TOKEN,
  and the optional URL/OIDC/STM/Redis entries as comments or active keys).
* The G2 companion secrets.g2.yaml is a superset of the template's active keys.
* Every non-empty stringData value in both files is a placeholder or an
  empty string; no live-looking credential shapes appear.
* The templates are documented from the values-examples READMEs, README.md,
  DEPLOYMENT.md, CONFIGURATION.md and helm/ROTATION.md, and the docs no longer
  send operators to the gitignored helm/local/secrets.template.yaml as the
  canonical source.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = [
    ROOT / "helm" / "values-examples",
    ROOT / "helm-scale-medium" / "values-examples",
    ROOT / "helm-scale-large" / "values-examples",
]
TEMPLATE_NAME = "secrets.template.yaml"
G2_COMPANION = ROOT / "helm-scale-large" / "values-examples" / "secrets.g2.yaml"

SECRET_NAMES = ["rag-model-keys", "rag-platform-keys", "mcp-fleet-apikeys", "rag-dataset-passwords"]

# Keys the chart consumes through modelSecrets.existingSecret.  The URL
# overrides are optional (commented in the generic template, active in the G2
# companion); the rest MUST be active in both files.
REQUIRED_MODEL_KEYS = [
    "MODEL_EMBEDDER_API_KEY",
    "MODEL_RERANKER_API_KEY",
    "MODEL_VLM_API_KEY",
    "MODEL_ASR_API_KEY",
    "S3_ACCESS_KEY_ID",
    "S3_SECRET_ACCESS_KEY",
    "REDIS_PASSWORD",
    "QDRANT_API_KEY",
    "EMBED_BATCHER_TOKEN",
]
OPTIONAL_MODEL_KEYS = [
    "MODEL_EMBEDDER_URL",
    "MODEL_RERANKER_URL",
    "MODEL_VLM_URL",
    "MODEL_ASR_URL",
]
SECRET_KEY_REQUIREMENTS: dict[str, list[str]] = {
    "rag-model-keys": REQUIRED_MODEL_KEYS,
    "rag-platform-keys": ["RAG_API_KEY", "MEDIA_TOKEN_SECRET"],
    "mcp-fleet-apikeys": ["api-keys"],
    "rag-dataset-passwords": ["example-dataset"],
}

# Live-credential shapes that must never appear in a values-examples file.
LIVE_SECRET_PATTERNS = [
    re.compile(r"\b[0-9a-fA-F]{40,}\b"),          # long hex key / token
    re.compile(r"\beyJ[A-Za-z0-9_-]{16,}"),          # JWT
    re.compile(r"\bsk-[A-Za-z0-9]{16,}"),            # OpenAI-style key
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),            # AWS access key id
]


def _docs(path: Path) -> list[dict[str, Any]]:
    return [d for d in yaml.safe_load_all(path.read_text(encoding="utf-8")) if d]


def _string_data(doc: dict[str, Any]) -> dict[str, str]:
    return dict(doc.get("stringData") or {})


@pytest.mark.parametrize("directory", EXAMPLES, ids=lambda p: p.parent.name)
def test_template_exists_and_is_placeholder_only(directory: Path) -> None:
    path = directory / TEMPLATE_NAME
    assert path.is_file(), f"missing full-scope secret template in {directory}"
    text = path.read_text(encoding="utf-8")
    docs = _docs(path)
    assert [d["metadata"]["name"] for d in docs] == SECRET_NAMES
    for doc in docs:
        name = doc["metadata"]["name"]
        data = _string_data(doc)
        for key in SECRET_KEY_REQUIREMENTS[name]:
            assert key in data, f"{path.name}: doc {name} is missing required key {key}"
        for key, value in data.items():
            assert isinstance(value, str), f"{name}.{key} must be a string"
            if value == "":
                continue  # explicit "inherit" marker (e.g. REDIS_PASSWORD)
            assert "<" in value and ">" in value, (
                f"{path.name}: {name}.{key} must be a <FILL:...> placeholder or empty, got {value!r}"
            )
    # Optional keys must at least be documented in the file (active or commented).
    for key in OPTIONAL_MODEL_KEYS + ["oidc-client-secret", "stm-name-salt", "QDRANT_HTTPS"]:
        assert key in text, f"{path.name} does not document optional key/secret {key}"
    for pattern in LIVE_SECRET_PATTERNS:
        assert not pattern.search(text), f"{path.name} looks like it contains live key material: {pattern.pattern}"


# Expected fill hint per key (substring, lower-cased) — the "what do I put
# here" guidance must sit next to the key, not only in the file header.
EXPECTED_HINTS: dict[str, str] = {
    "MODEL_EMBEDDER_API_KEY": "from the embedder",
    "MODEL_RERANKER_API_KEY": "from the reranker",
    "MODEL_VLM_API_KEY": "from the vlm",
    "MODEL_ASR_API_KEY": "from the asr",
    "S3_ACCESS_KEY_ID": "from the object-store",
    "S3_SECRET_ACCESS_KEY": "from the matching object-store",
    "REDIS_PASSWORD": "openssl rand -hex 32",
    "QDRANT_API_KEY": "openssl rand -hex 32",
    "EMBED_BATCHER_TOKEN": "openssl rand -hex 32",
    "RAG_API_KEY": "openssl rand -hex 16",
    "MEDIA_TOKEN_SECRET": "openssl rand -hex 32",
    "api-keys": "openssl rand -hex 16",
    "example-dataset": "from the dataset",
}


def _hint_text_for_key(lines: list[str], idx: int) -> str:
    """The inline comment on the key's line plus its contiguous comment block above."""
    line = lines[idx]
    tail = line.split("#", 1)[1] if "#" in line else ""
    prev: list[str] = []
    j = idx - 1
    while j >= 0 and lines[j].strip().startswith("#"):
        prev.append(lines[j])
        j -= 1
    return (tail + "\n" + "\n".join(reversed(prev))).lower()


def _assert_every_active_key_has_a_fill_hint(path: Path) -> None:
    lines = path.read_text(encoding="utf-8").splitlines()
    in_string_data = False
    seen: set[str] = set()
    missing: list[str] = []
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped == "stringData:":
            in_string_data = True
            continue
        if in_string_data and stripped and not stripped.startswith("#") and not line.startswith("  "):
            in_string_data = False  # next document / top-level key
        if not in_string_data:
            continue
        m = re.match(r"^  ([A-Za-z0-9_-]+):", line)
        if not m or stripped.startswith("#"):
            continue
        key = m.group(1)
        seen.add(key)
        hint = _hint_text_for_key(lines, i)
        if not any(tok in hint for tok in ("openssl rand", "from ")):
            missing.append(f"{key} (line {i + 1})")
        expected = EXPECTED_HINTS.get(key)
        if expected is not None and expected not in hint:
            missing.append(f"{key}: expected hint containing {expected!r} (line {i + 1})")
    assert not missing, f"{path.name}: keys without a fill hint: {missing}"
    assert set(EXPECTED_HINTS) <= seen, f"{path.name}: expected keys not found as active entries"


@pytest.mark.parametrize("path", [EXAMPLES[0] / TEMPLATE_NAME, G2_COMPANION], ids=["template", "g2-companion"])
def test_every_secret_key_comments_how_to_fill_it(path: Path) -> None:
    """Each active key must say what to fill it with (openssl rand -hex N or copy-from)."""
    _assert_every_active_key_has_a_fill_hint(path)
    text = path.read_text(encoding="utf-8")
    # The generate/copy summary must also be in the header for quick scanning.
    assert "openssl rand -hex 16" in text and "openssl rand -hex 32" in text
    assert "COPY, do NOT generate" in text or "COPY, do not generate" in text


def test_templates_are_identical_across_charts() -> None:
    bodies = {d: (d / TEMPLATE_NAME).read_bytes() for d in EXAMPLES}
    first = next(iter(bodies.values()))
    for directory, body in bodies.items():
        assert body == first, f"{directory / TEMPLATE_NAME} drifted from the other charts' copy"


def test_g2_companion_is_a_full_scope_superset() -> None:
    docs = _docs(G2_COMPANION)
    assert [d["metadata"]["name"] for d in docs] == SECRET_NAMES
    by_name = {d["metadata"]["name"]: _string_data(d) for d in docs}
    template = {d["metadata"]["name"]: _string_data(d) for d in _docs(EXAMPLES[0] / TEMPLATE_NAME)}
    for name, data in template.items():
        missing = set(data) - set(by_name[name])
        assert not missing, f"secrets.g2.yaml doc {name} is missing template keys: {sorted(missing)}"
    # The G2 companion carries the endpoint overrides actively.
    for key in OPTIONAL_MODEL_KEYS:
        assert key in by_name["rag-model-keys"]
    # Two internal service-auth keys MUST be present and must be placeholders.
    for key in ("QDRANT_API_KEY", "EMBED_BATCHER_TOKEN"):
        value = by_name["rag-model-keys"][key]
        assert "<" in value and ">" in value, f"secrets.g2.yaml {key} must be a placeholder, not {value!r}"
    text = G2_COMPANION.read_text(encoding="utf-8")
    for pattern in LIVE_SECRET_PATTERNS:
        assert not pattern.search(text), f"secrets.g2.yaml contains live-looking material: {pattern.pattern}"


def test_templates_are_documented_for_users() -> None:
    # Every values-examples README names the template and the full key scope.
    for directory in EXAMPLES:
        readme = (directory / "README.md").read_text(encoding="utf-8")
        assert TEMPLATE_NAME in readme, f"{directory}/README.md must document {TEMPLATE_NAME}"
        assert "Full-scope secret manifest" in readme
        assert "inline fill hint" in readme, f"{directory}/README.md must mention the per-key fill hints"
    root_readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "secrets.template.yaml" in root_readme
    assert "QDRANT_API_KEY" in root_readme and "EMBED_BATCHER_TOKEN" in root_readme

    deployment = (ROOT / "documentation" / "DEPLOYMENT.md").read_text(encoding="utf-8")
    assert "secrets.template.yaml" in deployment
    assert "secrets.g2.yaml" in deployment
    # User-secret mode rule + rollout nuance + the 7.3.0 TLS incident are documented.
    assert "never generates" in deployment
    assert "Tls handshake failed" in deployment
    assert "QDRANT_HTTPS" in deployment
    # The old pointer to the gitignored local template must be gone.
    assert "helm/local/secrets.template.yaml" not in deployment

    config = (ROOT / "documentation" / "CONFIGURATION.md").read_text(encoding="utf-8")
    assert "QDRANT_HTTPS" in config
    assert "secrets.template.yaml" in config

    rotation = (ROOT / "helm" / "ROTATION.md").read_text(encoding="utf-8")
    assert "QDRANT_API_KEY" in rotation and "EMBED_BATCHER_TOKEN" in rotation
    assert "secrets.template.yaml" in rotation

    local_readme = (ROOT / "helm" / "local" / "README.md").read_text(encoding="utf-8")
    assert "values-examples/secrets.template.yaml" in local_readme


def test_template_keys_match_chart_secret_wiring() -> None:
    """The template's key names must exist in the chart's own secret wiring.

    Guards against renaming a key in the templates or chart without the other:
    the chart's secret.yaml derives the user-secret keys from envFrom/env names,
    and the Qdrant statefulset maps QDRANT_API_KEY -> QDRANT__SERVICE__API_KEY.
    """
    secret_tpl = (ROOT / "helm-scale-large" / "templates" / "secret.yaml").read_text(encoding="utf-8")
    qdrant_tpl = (ROOT / "helm-scale-large" / "templates" / "qdrant-statefulset.yaml").read_text(encoding="utf-8")
    for key in REQUIRED_MODEL_KEYS:
        if key == "REDIS_PASSWORD":
            continue  # scale-chart only; asserted via values below
        assert key in secret_tpl, f"chart secret.yaml no longer wires {key}"
    assert "QDRANT__SERVICE__API_KEY" in qdrant_tpl and "QDRANT_API_KEY" in qdrant_tpl
    values = (ROOT / "helm-scale-large" / "values.yaml").read_text(encoding="utf-8")
    for key in ("QDRANT_API_KEY", "EMBED_BATCHER_TOKEN", "REDIS_PASSWORD"):
        assert key in values, f"values.yaml lost its documentation of {key}"


def test_qdrant_https_pin_is_in_force_in_code() -> None:
    """The Qdrant client construction must pin https explicitly (7.3.1 hotfix)."""
    src = (ROOT / "src" / "multimodal_rag" / "rag_system.py").read_text(encoding="utf-8")
    assert "def _qdrant_https()" in src
    assert "https=_qdrant_https()" in src
    assert 'os.environ.get("QDRANT_HTTPS", "false")' in src
