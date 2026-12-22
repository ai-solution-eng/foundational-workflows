"""Regression pins for the late-found audit High finding (sec-code #5 /
sec-supply #3, REPORT.md item 7): remote model endpoint TLS verification was
DISABLED by default.

Policy under test (``utils.pcai_model_classes``):

* default (REMOTE_CA_BUNDLE unset, REMOTE_TLS_INSECURE unset) -> verify ON
  against the system trust store (``True``);
* REMOTE_CA_BUNDLE set to an existing file/dir -> verify against that bundle;
* REMOTE_CA_BUNDLE set to a missing path -> FAIL CLOSED (``RuntimeError``);
* REMOTE_TLS_INSECURE truthy ("1", "true", "yes", "on", case-insensitive
  exact match) -> explicit opt-in: verification DISABLED (``False``) plus a
  one-time stderr warning;
* anything else for REMOTE_TLS_INSECURE -> treated as not set;
* local (non-remote) endpoints always keep verification ON.

Precedence pinned below: an existing CA bundle wins over an opt-in; the
explicit opt-in still wins over a MISSING bundle (the RuntimeError names it as
one of the two remedies, and an operator may have both env vars set).

Everything here is offline: clients are replaced by recorders and the policy
module globals are monkeypatched (the one import-time test runs a subprocess).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from multimodal_rag.utils import pcai_model_classes as pmc

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MISSING_CA = "/nonexistent/platform-ca.pem"

_TRUTHY_OPT_INS = ["1", "true", "TRUE", "True", "yes", "YES", "on", "On"]
_NON_TRUTHY = [
    "",
    "0",
    "false",
    "FALSE",
    "no",
    "NO",
    "off",
    "OFF",
    "2",
    "enabled",
    "tru",
    " true ",
    "true ",
]


@pytest.fixture(autouse=True)
def _policy_globals(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start each test from the default policy (verification ON, no opt-in)."""
    monkeypatch.setattr(pmc, "_REMOTE_CA_BUNDLE", "")
    monkeypatch.setattr(pmc, "_REMOTE_TLS_INSECURE", "")
    monkeypatch.setattr(pmc, "_REMOTE_VERIFY_WARNED", False, raising=False)


@pytest.fixture
def ca_bundle(tmp_path: Path) -> Path:
    ca = tmp_path / "platform-ca.pem"
    ca.write_text("-----BEGIN CERTIFICATE-----\nMIIB\n-----END CERTIFICATE-----\n")
    return ca


def _bare_model(
    usage: str = "remote",
    url_remote: str = "https://model.example",
    url_local: str = "http://model.local",
) -> Any:
    """A BaseModel instance with only the attributes the curl renderer touches."""
    model = object.__new__(pmc.BaseModel)
    model.model_usage = usage
    model.url_remote = url_remote
    model.url_local = url_local
    model.api_key = ""
    return model


def _curl_body(rendered: str) -> str:
    """The curl command lines of a rendered recipe (drop the '#' comments)."""
    return "\n".join(line for line in rendered.splitlines() if not line.lstrip().startswith("#"))


# -- policy helper ---------------------------------------------------------


def test_default_is_verification_on_with_system_trust_store(capsys: pytest.CaptureFixture[str]) -> None:
    assert pmc._remote_verify() is True
    assert pmc._client_verify(remote=True) is True
    assert pmc._client_verify(remote=False) is True
    assert capsys.readouterr().err == "", "verification ON must not emit the insecure-TLS warning"


def test_ca_bundle_pins_verification(monkeypatch: pytest.MonkeyPatch, ca_bundle: Path) -> None:
    monkeypatch.setattr(pmc, "_REMOTE_CA_BUNDLE", str(ca_bundle))
    assert pmc._remote_verify() == str(ca_bundle)
    assert pmc._client_verify(remote=True) == str(ca_bundle)


def test_ca_bundle_directory_is_returned_for_capath(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(pmc, "_REMOTE_CA_BUNDLE", str(tmp_path))
    assert pmc._remote_verify() == str(tmp_path)


def test_missing_ca_bundle_fails_closed_with_actionable_runtime_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(pmc, "_REMOTE_CA_BUNDLE", _MISSING_CA)
    with pytest.raises(RuntimeError) as excinfo:
        pmc._remote_verify()
    message = str(excinfo.value)
    assert "REMOTE_CA_BUNDLE" in message
    assert _MISSING_CA in message
    assert "cannot fall back to disabled" in message, "must say verification cannot silently degrade"
    assert "REMOTE_TLS_INSECURE=true" in message, "must name the explicit opt-in remedy"
    with pytest.raises(RuntimeError):
        pmc._client_verify(remote=True)
    assert capsys.readouterr().err == "", "fail closed must raise, not warn-and-degrade"


def test_missing_ca_bundle_with_explicit_insecure_opt_in_warns_and_disables(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """REMOTE_CA_BUNDLE missing + REMOTE_TLS_INSECURE=true: the explicit opt-in is a remedy."""
    monkeypatch.setattr(pmc, "_REMOTE_CA_BUNDLE", _MISSING_CA)
    monkeypatch.setattr(pmc, "_REMOTE_TLS_INSECURE", "true")
    assert pmc._remote_verify() is False
    err = capsys.readouterr().err
    assert "[security]" in err
    assert "REMOTE_CA_BUNDLE" in err
    assert "REMOTE_TLS_INSECURE" in err
    assert pmc._remote_verify() is False
    assert capsys.readouterr().err == "", "the insecure warning is once per process"


def test_existing_ca_bundle_takes_precedence_over_insecure_opt_in(
    monkeypatch: pytest.MonkeyPatch, ca_bundle: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(pmc, "_REMOTE_CA_BUNDLE", str(ca_bundle))
    monkeypatch.setattr(pmc, "_REMOTE_TLS_INSECURE", "true")
    assert pmc._remote_verify() == str(ca_bundle)
    assert pmc._client_verify(remote=True) == str(ca_bundle)
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("raw", _TRUTHY_OPT_INS)
def test_explicit_opt_in_truthy_values_disable_verification(
    monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    monkeypatch.setattr(pmc, "_REMOTE_TLS_INSECURE", raw)
    monkeypatch.setattr(pmc, "_REMOTE_VERIFY_WARNED", True)  # silence the once-warning
    assert pmc._remote_verify() is False
    assert pmc._client_verify(remote=True) is False


@pytest.mark.parametrize("raw", _NON_TRUTHY)
def test_non_truthy_remote_tls_insecure_keeps_verification_on(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], raw: str
) -> None:
    monkeypatch.setattr(pmc, "_REMOTE_TLS_INSECURE", raw)
    assert pmc._remote_verify() is True
    assert pmc._client_verify(remote=True) is True
    assert capsys.readouterr().err == ""


def test_explicit_opt_in_warns_once_on_stderr(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(pmc, "_REMOTE_TLS_INSECURE", "yes")
    assert pmc._remote_verify() is False
    first = capsys.readouterr().err
    assert "[security]" in first
    assert "REMOTE_TLS_INSECURE" in first
    assert "DISABLED" in first
    assert pmc._remote_verify() is False
    assert capsys.readouterr().err == ""


def test_local_clients_always_keep_verification_on(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(pmc, "_REMOTE_TLS_INSECURE", "true")
    assert pmc._client_verify(remote=False) is True
    monkeypatch.setattr(pmc, "_REMOTE_CA_BUNDLE", _MISSING_CA)
    assert pmc._client_verify(remote=False) is True, "local clients are unaffected by remote CA failures"
    assert pmc._client_verify(remote=True) is False, "the explicit opt-in still wins over a missing bundle"
    capsys.readouterr()  # once-warning emitted above; irrelevant to this test
    monkeypatch.setattr(pmc, "_REMOTE_TLS_INSECURE", "")
    assert pmc._client_verify(remote=False) is True, "local clients ignore the remote fail-closed error"
    with pytest.raises(RuntimeError):
        pmc._client_verify(remote=True)


def test_module_globals_are_read_from_env_at_import() -> None:
    """The env -> module-global wiring: both globals are read at import time."""
    default = _import_probe({})
    assert default == {"ca": "", "insecure": "", "verify": True}
    opted_out = _import_probe({"REMOTE_TLS_INSECURE": "TRUE"})
    assert opted_out == {"ca": "", "insecure": "TRUE", "verify": False}
    padded = _import_probe({"REMOTE_TLS_INSECURE": "true "})
    assert padded["verify"] is True, "only the exact truthy set opts out"


def _import_probe(env_overrides: dict[str, str]) -> dict[str, Any]:
    env = os.environ.copy()
    for key in ("REMOTE_CA_BUNDLE", "REMOTE_TLS_INSECURE"):
        env.pop(key, None)
    env.update(env_overrides)
    code = (
        "import json, sys; sys.path.insert(0, 'src'); "
        "from multimodal_rag.utils import pcai_model_classes as pmc; "
        "print(json.dumps({'ca': pmc._REMOTE_CA_BUNDLE, "
        "'insecure': pmc._REMOTE_TLS_INSECURE, 'verify': pmc._remote_verify()}))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(_REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert proc.returncode == 0, f"import probe failed: {proc.stderr}"
    return json.loads(proc.stdout.strip().splitlines()[-1])


# -- HTTP/async client wiring ----------------------------------------------


class _DummyClient:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


def _capture_shared_remote_client(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    captured: list[dict[str, Any]] = []

    def fake_new_http_client(**kwargs: Any) -> _DummyClient:
        captured.append(kwargs)
        return _DummyClient(**kwargs)

    monkeypatch.setattr(pmc, "_new_http_client", fake_new_http_client)
    monkeypatch.setitem(pmc.__dict__, "_SHARED_REMOTE_HTTP_CLIENT", None)
    return captured


def test_shared_remote_http_client_defaults_to_verified(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = _capture_shared_remote_client(monkeypatch)
    client = pmc._shared_remote_http_client()
    assert client.kwargs["verify"] is True
    assert len(captured) == 1


def test_shared_remote_http_client_bundle_and_opt_in(
    monkeypatch: pytest.MonkeyPatch, ca_bundle: Path
) -> None:
    _capture_shared_remote_client(monkeypatch)
    monkeypatch.setattr(pmc, "_REMOTE_CA_BUNDLE", str(ca_bundle))
    assert pmc._shared_remote_http_client().kwargs["verify"] == str(ca_bundle)
    monkeypatch.setattr(pmc, "_REMOTE_CA_BUNDLE", "")
    monkeypatch.setattr(pmc, "_REMOTE_TLS_INSECURE", "true")
    monkeypatch.setitem(pmc.__dict__, "_SHARED_REMOTE_HTTP_CLIENT", None)
    assert pmc._shared_remote_http_client().kwargs["verify"] is False


def test_shared_remote_http_client_fails_closed_without_building(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = _capture_shared_remote_client(monkeypatch)
    monkeypatch.setattr(pmc, "_REMOTE_CA_BUNDLE", _MISSING_CA)
    with pytest.raises(RuntimeError) as excinfo:
        pmc._shared_remote_http_client()
    assert "REMOTE_CA_BUNDLE" in str(excinfo.value)
    assert captured == [], "fail-closed must raise before constructing the httpx client"


def _record_async_clients(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pmc.httpx2, "AsyncClient", _DummyClient)


def test_streamable_http_factory_defaults_to_verified(monkeypatch: pytest.MonkeyPatch) -> None:
    _record_async_clients(monkeypatch)
    client = pmc._streamable_http_factory(headers={"X-Test": "1"})
    assert client.kwargs["verify"] is True
    assert client.kwargs["follow_redirects"] is False
    assert client.kwargs["headers"] == {"X-Test": "1"}


def test_streamable_http_factory_bundle_and_opt_in(
    monkeypatch: pytest.MonkeyPatch, ca_bundle: Path
) -> None:
    _record_async_clients(monkeypatch)
    monkeypatch.setattr(pmc, "_REMOTE_CA_BUNDLE", str(ca_bundle))
    assert pmc._streamable_http_factory().kwargs["verify"] == str(ca_bundle)
    monkeypatch.setattr(pmc, "_REMOTE_CA_BUNDLE", "")
    monkeypatch.setattr(pmc, "_REMOTE_TLS_INSECURE", "on")
    assert pmc._streamable_http_factory().kwargs["verify"] is False


def test_streamable_http_factory_fails_closed_on_missing_bundle(monkeypatch: pytest.MonkeyPatch) -> None:
    _record_async_clients(monkeypatch)
    monkeypatch.setattr(pmc, "_REMOTE_CA_BUNDLE", _MISSING_CA)
    with pytest.raises(RuntimeError):
        pmc._streamable_http_factory()


def test_async_remote_client_uses_verified_default(monkeypatch: pytest.MonkeyPatch) -> None:
    _record_async_clients(monkeypatch)
    monkeypatch.setattr(pmc, "_async_client_fallback", None)
    assert pmc._get_async_client(remote=True).kwargs["verify"] is True
    monkeypatch.setattr(pmc, "_async_client_fallback", None)
    monkeypatch.setattr(pmc, "_REMOTE_TLS_INSECURE", "true")
    assert pmc._get_async_client(remote=True).kwargs["verify"] is False
    monkeypatch.setattr(pmc, "_async_client_fallback", None)
    assert pmc._get_async_client(remote=False).kwargs["verify"] is True


# -- curl recipe rendering --------------------------------------------------


def test_curl_remote_default_verifies_against_system_store(curl_model: Any) -> None:
    flags, summary = curl_model._curl_tls()
    assert flags == []
    assert "system CA store" in summary
    body = _curl_body(curl_model.curl_command("models", usage="remote"))
    assert " -k" not in body
    assert "--cacert" not in body


def test_curl_remote_pins_ca_bundle(
    monkeypatch: pytest.MonkeyPatch, curl_model: Any, ca_bundle: Path
) -> None:
    monkeypatch.setattr(pmc, "_REMOTE_CA_BUNDLE", str(ca_bundle))
    flags, summary = curl_model._curl_tls()
    assert flags == ["--cacert", str(ca_bundle)]
    assert "pinned CA bundle" in summary


def test_curl_remote_uses_capath_for_bundle_directory(
    monkeypatch: pytest.MonkeyPatch, curl_model: Any, tmp_path: Path
) -> None:
    monkeypatch.setattr(pmc, "_REMOTE_CA_BUNDLE", str(tmp_path))
    flags, summary = curl_model._curl_tls()
    assert flags == ["--capath", str(tmp_path)]
    assert "pinned CA bundle" in summary


def test_curl_remote_missing_bundle_fails_closed(
    monkeypatch: pytest.MonkeyPatch, curl_model: Any
) -> None:
    monkeypatch.setattr(pmc, "_REMOTE_CA_BUNDLE", _MISSING_CA)
    with pytest.raises(RuntimeError):
        curl_model._curl_tls()
    with pytest.raises(RuntimeError):
        curl_model.curl_command("models", usage="remote")


def test_curl_remote_only_uses_k_under_explicit_opt_in(
    monkeypatch: pytest.MonkeyPatch, curl_model: Any
) -> None:
    monkeypatch.setattr(pmc, "_REMOTE_TLS_INSECURE", "true")
    flags, summary = curl_model._curl_tls()
    assert flags == ["-k"]
    assert "REMOTE_TLS_INSECURE" in summary
    assert "DISABLED" in summary
    body = _curl_body(curl_model.curl_command("models", usage="remote"))
    assert " -k" in body
    assert "--cacert" not in body


def test_curl_local_http_needs_no_flags(curl_model: Any) -> None:
    flags, summary = curl_model._curl_tls("local")
    assert flags == []
    assert "in-cluster HTTP" in summary


def test_curl_local_https_stays_verified_even_with_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _bare_model(url_local="https://model.local")
    monkeypatch.setattr(pmc, "_REMOTE_TLS_INSECURE", "true")
    flags, summary = model._curl_tls("local")
    assert flags == []
    assert "system CA store" in summary


@pytest.fixture
def curl_model() -> Any:
    return _bare_model()
