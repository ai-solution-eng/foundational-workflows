"""Regression pin: the model-endpoint probe must follow the fleet TLS policy.

AEGIS-SAST-014 flagged ``DatasetManager._verify_endpoint`` for an unconditional
``httpx2.Client(verify=False)``.  That probe sends ``Authorization: Bearer
<api_key>`` to ``<model.url_remote>/v1/models``, so accepting ANY certificate
let a MITM read the key -- the exact credential the verification was there to
protect.

The fleet already has ONE policy helper, ``utils.pcai_model_classes
._client_verify(remote=True)``: ``REMOTE_CA_BUNDLE`` (the pinned platform CA)
turns verification ON, unset keeps the documented legacy self-signed fallback
with its one-time warning.  These tests pin the WIRING (the probe asks the
helper) and the preserved behaviour (URL shape, bearer header, early return for
a missing model) -- they do not re-test the helper itself.

Offline throughout: the httpx2 client is replaced by a recorder on the
``dataset_manager`` module object, and the helper's module globals are
monkeypatched, so no client is constructed and nothing touches the network.
"""

from __future__ import annotations

import os
import sys
import types
from typing import Any, ClassVar, Self

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from multimodal_rag import dataset_manager as dm_module
from multimodal_rag.utils import pcai_model_classes as pmc


class _RecordingClient:
    """Just enough of an httpx2.Client: records constructor kwargs + get() calls."""

    instances: ClassVar[list[_RecordingClient]] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.requests: list[tuple[str, dict[str, str]]] = []
        _RecordingClient.instances.append(self)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> bool:
        return False

    def get(self, url: str, headers: dict[str, str] | None = None) -> Any:
        self.requests.append((url, dict(headers or {})))
        return types.SimpleNamespace(raise_for_status=lambda: None)


@pytest.fixture
def client_recorder(monkeypatch: pytest.MonkeyPatch) -> type[_RecordingClient]:
    """Replace the module-local httpx2 with a recorder; silence the once-warning."""
    _RecordingClient.instances = []
    monkeypatch.setattr(dm_module, "httpx2", types.SimpleNamespace(Client=_RecordingClient))
    monkeypatch.setattr(pmc, "_REMOTE_VERIFY_WARNED", True, raising=False)
    return _RecordingClient


def _model(url: str = "https://model.example", api_key: str = "sk-unit-test") -> Any:
    return types.SimpleNamespace(url_remote=url, api_key=api_key)


def test_probe_keeps_the_legacy_self_signed_fallback_without_a_ca_bundle(
    client_recorder: type[_RecordingClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unset REMOTE_CA_BUNDLE: the documented legacy behaviour (verify=False) stays."""
    monkeypatch.setattr(pmc, "_REMOTE_CA_BUNDLE", "")
    dm_module.DatasetManager._verify_endpoint(_model(), "embed")
    (client,) = client_recorder.instances
    assert client.kwargs["verify"] is False
    assert client.kwargs["timeout"] == 5.0


def test_probe_verifies_against_the_pinned_platform_ca(
    client_recorder: type[_RecordingClient], monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """A pinned platform CA must reach the client -- this is the AEGIS-SAST-014 fix."""
    ca = tmp_path / "platform-ca.pem"
    ca.write_text("-----BEGIN CERTIFICATE-----\nMIIB\n-----END CERTIFICATE-----\n")
    monkeypatch.setattr(pmc, "_REMOTE_CA_BUNDLE", str(ca))
    dm_module.DatasetManager._verify_endpoint(_model(), "embed")
    (client,) = client_recorder.instances
    assert client.kwargs["verify"] == str(ca), "the probe must verify against REMOTE_CA_BUNDLE, not disable TLS"


def test_probe_treats_a_missing_ca_bundle_as_the_warned_fallback(
    client_recorder: type[_RecordingClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A path that does not exist degrades to the warned legacy fallback, never a silent CA swap."""
    monkeypatch.setattr(pmc, "_REMOTE_CA_BUNDLE", "/nonexistent/platform-ca.pem")
    dm_module.DatasetManager._verify_endpoint(_model(), "embed")
    (client,) = client_recorder.instances
    assert client.kwargs["verify"] is False


def test_probe_still_sends_the_bearer_key_to_v1_models(
    client_recorder: type[_RecordingClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fix must not change the probe's contract: trailing slash stripped, bearer header set."""
    monkeypatch.setattr(pmc, "_REMOTE_CA_BUNDLE", "")
    dm_module.DatasetManager._verify_endpoint(_model(url="https://model.example/"), "embed")
    (client,) = client_recorder.instances
    ((url, headers),) = client.requests
    assert url == "https://model.example/v1/models"
    assert headers["Authorization"] == "Bearer sk-unit-test"


def test_probe_without_an_api_key_sends_no_authorization_header(
    client_recorder: type[_RecordingClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pmc, "_REMOTE_CA_BUNDLE", "")
    dm_module.DatasetManager._verify_endpoint(_model(api_key=""), "embed")
    (client,) = client_recorder.instances
    ((_, headers),) = client.requests
    assert "Authorization" not in headers


def test_probe_returns_early_for_a_missing_model(client_recorder: type[_RecordingClient]) -> None:
    dm_module.DatasetManager._verify_endpoint(None, "embed")
    assert client_recorder.instances == [], "a None model must not construct a client"
