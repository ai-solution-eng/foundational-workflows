"""Audit 2026-12-21 sec-code #4 — query-time media loopback SSRF remediation.

Finding: ``url_policy._check_media_url_policy`` and
``validate_fetch_url(..., allow_loopback=True)`` used to allow EVERY loopback
address (and the literal name ``localhost``) for query-time media fetches,
including across redirect hops; the own-media-host exemption compared the
hostname only (ignoring scheme/port/path).  A media ref pointing at
``http://127.0.0.1:<any-port>/...`` — or a public URL redirecting there — was
therefore fetched server-side.

Fix pinned here:

* Loopback (``localhost``, 127.0.0.0/8, ``::1``) is allowed ONLY when the URL
  is this deployment's own media surface:
    - ``MEDIA_BASE_URL`` set: the URL origin (scheme + host + effective port)
      matches MEDIA_BASE_URL's origin AND the path is the media file-serving
      shape ``/api/datasets/<name>/files/<path>`` (the route ``api_serve_file``
      serves, the only shape the server mints);
    - ``MEDIA_BASE_URL`` unset (local dev): loopback + that same path shape on
      the API server's documented default port 8000.
* A non-loopback own-media host is origin-checked (scheme + host + port), not
  hostname-only.
* Redirect hops go through the SAME validation: a public URL redirecting to a
  non-own-media loopback URL is refused at the hop, before a second request.
* ``INGEST_ALLOW_HOSTS`` stays authoritative (checked first); the ingest policy
  (``allow_loopback=False``) is unchanged — loopback is always blocked, even
  for the own media path.

Run::

    pytest tests/security/test_audit_2026_12_21_url_policy.py -q
"""

import asyncio
import os
import socket
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from multimodal_rag.utils import url_policy as up

_MEDIA_PATH = "/api/datasets/ds/files"


@pytest.fixture(autouse=True)
def _clean_policy_env(monkeypatch):
    """Every test starts from the default media/ingest policy."""
    monkeypatch.setattr(up, "_INGEST_ALLOW_HOSTS", ())
    monkeypatch.setattr(up, "_INGEST_BLOCK_PRIVATE", True)
    monkeypatch.setattr(up, "_own_host_allowlist_warned", False)
    monkeypatch.delenv("MEDIA_BASE_URL", raising=False)
    for name in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    yield


def _patch_resolver(monkeypatch, table):
    """Deterministic offline DNS: only hosts in *table* resolve."""

    def _getaddrinfo(host, port=None, *args, **kwargs):
        ip = table.get(str(host).lower())
        if ip is None:
            raise socket.gaierror(-2, f"Name or service not known ({host})")
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port or 0))]

    monkeypatch.setattr(socket, "getaddrinfo", _getaddrinfo)


# ---------------------------------------------------------------------------
# Loopback without a matching own media surface → refused
# ---------------------------------------------------------------------------


def test_loopback_arbitrary_port_or_path_refused_when_media_base_unset():
    for url in (
        "http://127.0.0.1:6379/api/datasets/ds/files/a.jpg",
        "http://127.0.0.1:8001/api/datasets/ds/files/a.jpg",
        "http://127.0.0.1:8000/x.jpg",
        "http://127.0.0.1:8000/healthz",
        "http://localhost:8000/admin",
        "http://127.0.0.1/api/datasets/ds/files/a.jpg",  # default port 80 != 8000
        "http://[::1]:6379/api/datasets/ds/files/a.jpg",
    ):
        with pytest.raises(ValueError):
            up._check_media_url_policy(url)
        with pytest.raises(ValueError):
            up.validate_fetch_url(url)


def test_loopback_own_media_path_allowed_on_8000_when_media_base_unset():
    for url in (
        f"http://localhost:8000{_MEDIA_PATH}/a.jpg?token=t",
        f"http://127.0.0.1:8000{_MEDIA_PATH}/a.jpg?token=t",
        f"http://[::1]:8000{_MEDIA_PATH}/a.jpg?token=t",
    ):
        up._check_media_url_policy(url)
    pinned = up.validate_fetch_url(f"http://127.0.0.1:8000{_MEDIA_PATH}/a.jpg?token=t")
    assert pinned.pin_active is False
    assert pinned.host == "127.0.0.1" and pinned.port == 8000


def test_media_serving_path_shape_is_strict():
    assert up._is_media_serving_path("/api/datasets/ds/files/a.jpg")
    assert up._is_media_serving_path("/api/datasets/ds/files/sub/a.jpg")
    assert up._is_media_serving_path("/rag/api/datasets/ds/files/a.jpg", base_path="/rag")
    for bad in (
        "/api/datasets/ds/files/",
        "/api/datasets//files/a.jpg",
        "/api/datasets/ds/other/a.jpg",
        "/api/datasets/ds/files/../admin",
        "/api/datasets/ds/files/%2e%2e/admin",
        "/api/datasets/ds/files/a.jpg%5c..%5cadmin",
        "/API/datasets/ds/files/a.jpg",
        "/healthz",
        "",
    ):
        assert not up._is_media_serving_path(bad), bad


# ---------------------------------------------------------------------------
# MEDIA_BASE_URL public → loopback is never the own origin
# ---------------------------------------------------------------------------


def test_public_media_base_url_rejects_loopback(monkeypatch):
    monkeypatch.setenv("MEDIA_BASE_URL", "https://rag.example.com")
    for url in (
        f"http://127.0.0.1:8000{_MEDIA_PATH}/a.jpg?token=t",
        f"http://localhost:8000{_MEDIA_PATH}/a.jpg?token=t",
        f"http://[::1]:8000{_MEDIA_PATH}/a.jpg?token=t",
        f"http://127.0.0.1:6379{_MEDIA_PATH}/a.jpg",
    ):
        with pytest.raises(ValueError):
            up._check_media_url_policy(url)
        with pytest.raises(ValueError):
            up.validate_fetch_url(url)


def test_public_media_base_url_own_origin_allowed_without_dns(monkeypatch):
    monkeypatch.setenv("MEDIA_BASE_URL", "https://rag.example.com")

    def _no_dns(*args, **kwargs):
        raise AssertionError("own-media origin must not resolve DNS")

    monkeypatch.setattr(socket, "getaddrinfo", _no_dns)
    up._check_media_url_policy(f"https://rag.example.com{_MEDIA_PATH}/a.jpg?token=t")


def test_own_origin_requires_the_media_path_shape(monkeypatch):
    """Own media surface = origin AND the media file-serving path shape.  A
    non-media path on the own host that resolves privately is NOT exempt (the
    old hostname-only exemption allowed any path)."""
    monkeypatch.setenv("MEDIA_BASE_URL", "https://media.internal:8443")
    _patch_resolver(monkeypatch, {"media.internal": "10.9.8.7"})
    for url in ("https://media.internal:8443/healthz", "https://media.internal:8443/api/datasets/ds/other/a.jpg"):
        with pytest.raises(ValueError):
            up._check_media_url_policy(url)
        with pytest.raises(ValueError):
            up.validate_fetch_url(url)
    # the media path shape on the same origin IS exempt (and pinned)
    own = f"https://media.internal:8443{_MEDIA_PATH}/a.jpg"
    up._check_media_url_policy(own)
    assert up.validate_fetch_url(own).ip == "10.9.8.7"


def test_own_media_host_is_origin_checked_not_hostname_only(monkeypatch):
    monkeypatch.setenv("MEDIA_BASE_URL", "http://media.internal:8000")
    _patch_resolver(monkeypatch, {"media.internal": "10.9.8.7"})
    # exact own origin: exempt (and pinned to the validated private in-cluster IP)
    own = f"http://media.internal:8000{_MEDIA_PATH}/a.jpg"
    up._check_media_url_policy(own)
    pinned = up.validate_fetch_url(own)
    assert pinned.pin_active and pinned.ip == "10.9.8.7"
    # same hostname on another port / scheme: NOT exempt → private-range block
    for url in (
        "http://media.internal:9999/api/datasets/ds/files/a.jpg",
        "https://media.internal:8000/api/datasets/ds/files/a.jpg",
    ):
        with pytest.raises(ValueError):
            up._check_media_url_policy(url)
        with pytest.raises(ValueError):
            up.validate_fetch_url(url)


# ---------------------------------------------------------------------------
# MEDIA_BASE_URL loopback → only the matching own loopback origin + media path
# ---------------------------------------------------------------------------


def test_loopback_media_base_url_matches_own_loopback_origin(monkeypatch):
    # MEDIA_BASE_URL itself is loopback: the URL must match its origin exactly
    # (scheme + host + effective port) and the media path shape.
    monkeypatch.setenv("MEDIA_BASE_URL", "http://localhost:8000")
    _patch_resolver(monkeypatch, {"localhost": "127.0.0.1"})
    url = f"http://localhost:8000{_MEDIA_PATH}/a.jpg?token=t"
    up._check_media_url_policy(url)
    assert up.validate_fetch_url(url).port == 8000
    # A different loopback spelling is NOT the advertised origin (host is part
    # of the origin); neither are wrong port/scheme/path/traversal.
    for bad in (
        f"http://127.0.0.1:8000{_MEDIA_PATH}/a.jpg?token=t",
        f"http://[::1]:8000{_MEDIA_PATH}/a.jpg?token=t",
        f"http://127.0.0.1:8001{_MEDIA_PATH}/a.jpg",
        "http://localhost:8000/healthz",
        f"https://localhost:8000{_MEDIA_PATH}/a.jpg",
        "http://localhost:8000/api/datasets/ds/files/../admin",
    ):
        with pytest.raises(ValueError):
            up._check_media_url_policy(bad)
        with pytest.raises(ValueError):
            up.validate_fetch_url(bad)
    # Likewise with MEDIA_BASE_URL on 127.0.0.1: only that exact host matches.
    monkeypatch.setenv("MEDIA_BASE_URL", "http://127.0.0.1:8000")
    up._check_media_url_policy(f"http://127.0.0.1:8000{_MEDIA_PATH}/a.jpg?token=t")
    with pytest.raises(ValueError):
        up._check_media_url_policy(f"http://localhost:8000{_MEDIA_PATH}/a.jpg?token=t")


# ---------------------------------------------------------------------------
# Redirect hops are re-validated under the SAME predicate
# ---------------------------------------------------------------------------


async def _fetch_following(start_url: str, location: str, seen: list[str]) -> bytes:
    """Run rag_system._afetch_media_bytes against a stub transport that
    answers the first hop with a 302 to *location*."""
    import httpx2

    from multimodal_rag.rag_system import _afetch_media_bytes

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(str(request.url))
        return httpx2.Response(302, headers={"location": location})

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler), follow_redirects=False)
    try:
        return await _afetch_media_bytes(start_url, async_client=client)
    finally:
        await client.aclose()


@pytest.mark.parametrize(
    "target",
    [
        "http://127.0.0.1:6379/api/datasets/ds/files/a.jpg",  # arbitrary loopback port
        "http://127.0.0.1:8000/x.jpg",  # loopback, non-media path
        "http://localhost:8000/admin",
    ],
)
def test_public_redirect_to_loopback_refused_when_media_base_unset(target, monkeypatch):
    _patch_resolver(monkeypatch, {"public.example": "93.184.216.34", "localhost": "127.0.0.1"})
    seen: list[str] = []
    with pytest.raises(ValueError, match="private/internal"):
        asyncio.run(_fetch_following("http://public.example/start.jpg", target, seen))
    assert len(seen) == 1, f"redirect target must not be fetched: {seen}"


def test_public_redirect_to_own_media_shaped_loopback_refused_when_base_public(monkeypatch):
    monkeypatch.setenv("MEDIA_BASE_URL", "https://rag.example.com")
    _patch_resolver(monkeypatch, {"rag.example.com": "93.184.216.34"})
    seen: list[str] = []
    with pytest.raises(ValueError, match="private/internal"):
        asyncio.run(
            _fetch_following(
                "https://rag.example.com/start.jpg",
                f"http://127.0.0.1:8000{_MEDIA_PATH}/a.jpg?token=t",
                seen,
            )
        )
    assert len(seen) == 1, f"redirect target must not be fetched: {seen}"


# ---------------------------------------------------------------------------
# Allowlist authority + ingest policy unchanged
# ---------------------------------------------------------------------------


def test_allowlist_remains_authoritative_over_loopback_rules(monkeypatch):
    monkeypatch.setattr(up, "_INGEST_ALLOW_HOSTS", ("127.0.0.1", "cdn.corp"))
    # A listed loopback host is the explicit operator override: any port/path,
    # in both the media and the ingest policies.
    for url in ("http://127.0.0.1:6379/anything", "http://127.0.0.1:8000/healthz"):
        up._check_media_url_policy(url)
        up._check_url_policy(url)
        assert up.validate_fetch_url(url).pin_active is False
        up.validate_fetch_url(url, allow_loopback=False)
    # Unlisted hosts are refused even when they are public.
    for url in ("https://public.example/a.jpg", "https://cdn.corp.example/a.jpg"):
        with pytest.raises(ValueError, match="INGEST_ALLOW_HOSTS"):
            up._check_media_url_policy(url)
        with pytest.raises(ValueError, match="INGEST_ALLOW_HOSTS"):
            up.validate_fetch_url(url)
    # The allowlist wins over the own-media exemption (own host must be listed).
    monkeypatch.setenv("MEDIA_BASE_URL", "https://rag.example.com")
    with pytest.raises(ValueError, match="INGEST_ALLOW_HOSTS"):
        up._check_media_url_policy(f"https://rag.example.com{_MEDIA_PATH}/a.jpg")


def test_ingest_policy_unchanged_blocks_loopback_even_for_own_media(monkeypatch):
    monkeypatch.setenv("MEDIA_BASE_URL", "http://localhost:8000")
    url = f"http://127.0.0.1:8000{_MEDIA_PATH}/a.jpg?token=t"
    with pytest.raises(ValueError):
        up._check_url_policy(url)
    with pytest.raises(ValueError):
        up.validate_fetch_url(url, allow_loopback=False)
    # public literal still allowed by ingest
    up._check_url_policy("http://93.184.216.34/x.jpg")
    assert up.validate_fetch_url("http://93.184.216.34/x.jpg", allow_loopback=False).pin_active is False


def test_ingest_policy_does_not_exempt_own_media_origin(monkeypatch):
    monkeypatch.setenv("MEDIA_BASE_URL", "http://media.internal:8000")
    _patch_resolver(monkeypatch, {"media.internal": "10.9.8.7"})
    own = f"http://media.internal:8000{_MEDIA_PATH}/a.jpg"
    with pytest.raises(ValueError):
        up._check_url_policy(own)
    with pytest.raises(ValueError):
        up.validate_fetch_url(own, allow_loopback=False)
