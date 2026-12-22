"""Qdrant API-key transport pin (live incident 2026-12-22, v7.3.0).

Enabling QDRANT_API_KEY without pinning https made qdrant-client >=1.19
default the transport to TLS (api_key implies https when https is omitted),
so every Qdrant call hit the chart's plaintext gRPC/REST with a TLS handshake
(WRONG_VERSION_NUMBER) and search/memory writes failed while /healthz and
/readyz stayed green.  These tests pin both halves:

* MultimodalRAG._build_qdrant_vector_store passes https=False by default and
  only switches to https=True when QDRANT_HTTPS is explicitly truthy.
* The installed qdrant-client really does default https=True with an api_key
  when https is omitted, and https=False really produces an "http" scheme —
  so the explicit pin is the thing keeping the live client off TLS.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from multimodal_rag.rag_system import MultimodalRAG


def _capture_client_kwargs(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    import qdrant_client

    captured: list[dict[str, Any]] = []

    class _RecordingClient:
        def __init__(self, **kwargs: Any) -> None:
            captured.append(kwargs)
            raise RuntimeError("stop-after-construct")

    monkeypatch.setattr(qdrant_client, "QdrantClient", _RecordingClient)
    return captured


def _build(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(RuntimeError, match="stop-after-construct"):
        MultimodalRAG._build_qdrant_vector_store(
            embedding=SimpleNamespace(embed_query=lambda _q: [0.0]),
            qdrant_host="qdrant",
            qdrant_port=6333,
        )


def test_tls_is_off_by_default_and_with_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = _capture_client_kwargs(monkeypatch)
    monkeypatch.delenv("QDRANT_API_KEY", raising=False)
    monkeypatch.delenv("QDRANT_HTTPS", raising=False)
    _build(monkeypatch)
    assert captured[-1]["api_key"] is None
    assert captured[-1]["https"] is False, "plaintext Qdrant must not be probed over TLS"

    monkeypatch.setenv("QDRANT_API_KEY", "secret-key")
    _build(monkeypatch)
    assert captured[-1]["api_key"] == "secret-key"
    assert captured[-1]["https"] is False, "the API key must never switch the transport to TLS"


def test_tls_is_opt_in_via_env(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = _capture_client_kwargs(monkeypatch)
    monkeypatch.setenv("QDRANT_API_KEY", "secret-key")
    monkeypatch.setenv("QDRANT_HTTPS", "true")
    _build(monkeypatch)
    assert captured[-1]["https"] is True

    for raw, expected in (("1", True), ("YES", True), ("false", False), ("", False)):
        monkeypatch.setenv("QDRANT_HTTPS", raw)
        _build(monkeypatch)
        assert captured[-1]["https"] is expected, raw


def test_installed_qdrant_client_defaults_api_key_to_https() -> None:
    """Pin the library behaviour that makes the explicit https pin necessary."""
    from qdrant_client import QdrantClient

    implicit = QdrantClient(host="127.0.0.1", port=6333, prefer_grpc=True, api_key="secret-key")
    try:
        assert implicit._client._https is True, (
            "qdrant-client changed: api_key no longer implies https; the https=False pin may be droppable"
        )
    finally:
        implicit.close()

    pinned = QdrantClient(host="127.0.0.1", port=6333, prefer_grpc=True, https=False, api_key="secret-key")
    try:
        assert pinned._client._https is False
        assert pinned._client._scheme == "http"
        # The key still travels as the api-key header on the (insecure) channel.
        assert ("api-key", "secret-key") in pinned._client._grpc_headers
    finally:
        pinned.close()
