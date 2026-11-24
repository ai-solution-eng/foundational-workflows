"""Remediation wave 2026-11-20 — API-zone regression pins (fix-api).

One test per assigned finding, written to FAIL on the pre-fix tree and PASS
on the fixed tree:

* P1-15 — an existing-but-empty MCP_API_KEYS_FILE is authoritative-empty
  (revocation), never a fallback to the stale process-start env snapshot;
  the auth middleware DENIES on that state instead of opening.
* P1-16 — the POST-search media policy (blocking DNS) runs off the event
  loop.
* P1-17 — the SSO login/callback handlers are sync (threadpool-offloaded)
  and the discovery fetch runs outside its lock.
* P1-18 — _require_dataset_password's selection-store read and the
  unlock-cache Redis GET/SET run in sync_pool.
* P1-19 — the request-body cap honours the RFC 6839 +json suffix.
* P2-1  — a resolvable explicit credential outranks the proxy-identity
  candidate (LOWEST precedence, as the docstring documents).
* P2-2  — the RFC 9068 typ check beside the alg guard; the audience
  requirement is documented and advised on at startup.
* P2-3  — the SSO authorization-code flow carries PKCE S256 end to end.
* P2-20 — the password-failure buckets are shared via Redis when configured.
* P2-21 — POST /api/staging refuses the D20 anonymous identity and
  zero-grant keys.
* P2-23 — MEDIA_ALLOW_PATH_PREFIXES is re-read per call and the rejection
  message reports the enforced allowlist.
* P2-37 — /api/stats storage_bytes is TTL-cached per dataset.

Run::

    pytest tests/test_remediation_api_20261120.py -q
"""

import asyncio
import base64
import hashlib
import json
import os
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

# ===========================================================================
# Shared helpers
# ===========================================================================

BLOCK_SECONDS = 1.2      # how long a simulated blocking leg sleeps
PING_BUDGET = 0.6        # the event loop must answer a 10ms ping inside this


async def _measure_ping_while(coro_factory):
    """Run *coro_factory()* as a task and measure when a 10ms loop ping
    actually fires — the event-loop-blocking discriminator (audit test-gap
    5): if the coroutine blocks the loop inline, the ping's timer can only
    fire after the block ends, so the measured latency is ~BLOCK_SECONDS."""
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    ping = asyncio.create_task(asyncio.sleep(0.01))
    task = asyncio.create_task(coro_factory())
    done, _pending = await asyncio.wait({ping}, timeout=BLOCK_SECONDS * 4)
    latency = loop.time() - t0
    result = await task
    return latency, ping in done, result


class _FakeRedis:
    """Minimal Redis double for the unlock cache + pw-failure buckets.

    *delay* applies ONLY to unlock-cache keys: the throttle functions are
    intentionally fast (they are NOT offloaded; P1-18 names the unlock legs)
    and must not pollute the event-loop-blocking measurement."""

    def __init__(self, delay: float = 0.0):
        self.store = {}
        self.ttls = {}
        self.delay = delay
        self.calls = []

    def _pause(self, key):
        if self.delay and str(key).startswith("unlock"):
            time.sleep(self.delay)

    def get(self, key):
        self.calls.append(("get", key))
        self._pause(key)
        return self.store.get(key)

    def set(self, key, value, ex=None):
        self.calls.append(("set", key))
        self._pause(key)
        self.store[key] = value
        if ex is not None:
            self.ttls[key] = ex

    def incr(self, key):
        self.calls.append(("incr", key))
        current = self.store.get(key)
        n = int(current) + 1 if current is not None else 1
        self.store[key] = str(n).encode() if isinstance(current, bytes) else str(n)
        return n

    def expire(self, key, ttl):
        self.calls.append(("expire", key))
        self.ttls[key] = ttl

    def delete(self, key):
        self.calls.append(("delete", key))
        self._pause(key)
        return 1 if self.store.pop(key, None) is not None else 0


def _asgi_call(app, method, path, *, headers=None, body=b"", query=b""):
    """Drive *app* with a raw ASGI call inside the CURRENT event loop — the
    only honest way to observe event-loop blocking (TestClient runs the
    app's loop in a portal thread).  Returns a zero-arg coroutine factory."""

    def factory():
        hdrs = [(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()]
        if body and not any(k == b"content-length" for k, _ in hdrs):
            hdrs.append((b"content-length", str(len(body)).encode("ascii")))
        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": method,
            "scheme": "http",
            "path": path,
            "raw_path": path.encode("ascii"),
            "query_string": query,
            "root_path": "",
            "server": ("testserver", 80),
            "client": ("203.0.113.7", 1234),
            "headers": hdrs,
        }
        response = {"status": None, "headers": [], "body": b""}
        sent_body_start = {"v": False}

        async def receive():
            if not sent_body_start["v"]:
                sent_body_start["v"] = True
                return {"type": "http.request", "body": body, "more_body": False}
            return {"type": "http.disconnect"}

        async def send(message):
            if message["type"] == "http.response.start":
                response["status"] = message["status"]
                response["headers"] = message.get("headers", [])
            elif message["type"] == "http.response.body":
                response["body"] += message.get("body", b"")

        async def run():
            await app(scope, receive, send)
            return response

        return run()

    return factory


def _header_values(response, name):
    name = name.lower().encode()
    return [v.decode("latin-1") for k, v in response.get("headers", []) if k.lower() == name]


# ===========================================================================
# P1-15 — the key-FILE channel is authoritative (even when empty)
# ===========================================================================

def test_p15_empty_key_file_is_authoritative_empty(tmp_path, monkeypatch):
    from multimodal_rag.utils import mcp_auth as ma

    keyfile = tmp_path / "keys"
    monkeypatch.setenv("MCP_API_KEYS", "old-env-key,brand-new-key")
    monkeypatch.setenv("MCP_API_KEYS_FILE", str(keyfile))

    # A rotated file content wins over the env snapshot.
    keyfile.write_text("brand-new-key\n")
    ma._KEY_FILE_CACHE.clear()
    assert ma.configured_keys(("MCP_API_KEYS",)) == ["brand-new-key"]

    # THE FIX: emptying the file revokes EVERYTHING — the env snapshot (with
    # its still-listed old key) must NOT resurface.  Pre-fix this returned
    # ["old-env-key", "brand-new-key"] (fail-open rotation).
    keyfile.write_text("")
    ma._KEY_FILE_CACHE.clear()
    assert ma.configured_keys(("MCP_API_KEYS",)) == []

    # A GONE file keeps the documented env fallback.
    keyfile.unlink()
    ma._KEY_FILE_CACHE.clear()
    assert ma.configured_keys(("MCP_API_KEYS",)) == ["old-env-key", "brand-new-key"]

    # No FILE var at all: env only (unchanged bootstrap semantics).
    monkeypatch.delenv("MCP_API_KEYS_FILE")
    assert ma.configured_keys(("MCP_API_KEYS",)) == ["old-env-key", "brand-new-key"]


def test_p15_empty_file_channel_denies_instead_of_opening(tmp_path, monkeypatch):
    """The middleware must treat an authoritative-empty key file as
    "revoked — deny" and never as "no keys configured — dev open" (without
    this branch the P1-15 fix alone would turn emptying the file into an
    OPEN server).  The stale env key stops working the moment the file is
    emptied."""
    from multimodal_rag.utils import mcp_auth as ma

    async def dummy_app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    keyfile = tmp_path / "keys"
    monkeypatch.setenv("MCP_API_KEYS", "stale-env-key")
    monkeypatch.setenv("MCP_API_KEYS_FILE", str(keyfile))
    middleware = ma.ApiKeyAuthMiddleware(dummy_app, protected=lambda p: True)

    async def call(present):
        scope = {
            "type": "http",
            "path": "/p",
            "headers": [(b"authorization", ("Bearer " + present).encode())] if present else [],
        }
        got = {"status": None}

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message):
            if message["type"] == "http.response.start":
                got["status"] = message["status"]

        await middleware(scope, receive, send)
        return got["status"]

    keyfile.write_text("")  # authoritative-empty (revoked)
    ma._KEY_FILE_CACHE.clear()
    assert asyncio.run(call("stale-env-key")) == 401

    # A present key (file repopulated) is accepted again.
    keyfile.write_text("fresh-key\n")
    ma._KEY_FILE_CACHE.clear()
    assert asyncio.run(call("fresh-key")) == 200

    # With NO file channel configured, the dev-mode-open semantics are
    # byte-identical (guard against over-reach).
    monkeypatch.delenv("MCP_API_KEYS_FILE")
    assert asyncio.run(call("stale-env-key")) == 200


# ===========================================================================
# P1-16 — the POST-search media policy DNS runs off the event loop
# ===========================================================================

def test_p16_search_media_policy_dns_off_the_loop(monkeypatch):
    """While the media-policy DNS resolution is IN FLIGHT, the event loop
    must stay responsive (probed with call_soon_threadsafe from a watcher
    thread — a wall-clock probe that cannot be fooled by the request's own
    await points).  Inline (pre-fix) the probe is answered only after the
    ~1.2s resolver block; offloaded it is answered in milliseconds."""
    import multimodal_rag.api_server as api

    started = threading.Event()
    ack = threading.Event()
    measured = {"latency": None}

    def slow_getaddrinfo(*args, **kwargs):
        started.set()
        time.sleep(BLOCK_SECONDS)
        raise socket.gaierror(8, "nodename nor servname provided")

    monkeypatch.setattr(socket, "getaddrinfo", slow_getaddrinfo)
    monkeypatch.setattr(api, "_RAG_API_KEY", "test-key")
    monkeypatch.delenv("RAG_API_KEY_CLIENTS", raising=False)

    body = json.dumps({"query": {"image": "http://unresolvable.invalid/x.jpg"}}).encode()
    call = _asgi_call(
        api.app,
        "POST",
        "/api/datasets/ds/search",
        headers={"X-RAG-Api-Key": "test-key", "Content-Type": "application/json"},
        body=body,
    )

    async def scenario():
        loop = asyncio.get_running_loop()

        def prober():
            assert started.wait(10), "the DNS leg never started"
            t0 = time.monotonic()
            loop.call_soon_threadsafe(ack.set)
            ack.wait(10)
            measured["latency"] = time.monotonic() - t0

        watcher = threading.Thread(target=prober)
        watcher.start()
        try:
            response = await task_or_none(call)
        finally:
            watcher.join()
        return response

    async def task_or_none(factory):
        return await factory()

    response = asyncio.run(scenario())
    assert measured["latency"] is not None, "the loop-liveness probe never ran"
    # The policy still ENFORCES (400 — behaviour preserved).
    assert response["status"] == 400, response["body"][:200]
    assert b"Query media rejected" in response["body"], response["body"][:200]
    assert measured["latency"] < PING_BUDGET, (
        f"event loop was unresponsive ~{measured['latency']:.2f}s while the "
        "media-policy DNS check ran (inline on the loop, not offloaded)"
    )


# ===========================================================================
# P1-17 — the SSO handlers never block the event loop
# ===========================================================================

def _sso_env(monkeypatch):
    monkeypatch.setenv("OIDC_SSO_ENABLED", "1")
    monkeypatch.setenv("OIDC_SSO_CLIENT_SECRET", "unit-secret")
    monkeypatch.setenv("OIDC_SSO_REDIRECT_URI", "https://app.test/oauth/oidc/callback")
    # The D21 resolver must be on too (sso_enabled() requires it).
    monkeypatch.setenv("OIDC_ENABLED", "1")
    monkeypatch.setenv("OIDC_ISSUER", "https://idp.test/realm")


def _fake_discovery(auth="https://idp.test/authorize", tok="https://idp.test/token"):
    return lambda url, timeout: {
        "authorization_endpoint": auth,
        "token_endpoint": tok,
    }


def _clear_sso_caches():
    from multimodal_rag.utils import oidc_sso

    oidc_sso._discovery_cache.clear()
    oidc_sso._discovery_negative.clear()


def test_p17_sso_login_discovery_off_the_loop(monkeypatch):
    import multimodal_rag.api_server as api
    from multimodal_rag.utils import oidc_sso

    _sso_env(monkeypatch)
    _clear_sso_caches()

    def slow_discovery(url, timeout):
        time.sleep(BLOCK_SECONDS)
        return {
            "authorization_endpoint": "https://idp.test/authorize",
            "token_endpoint": "https://idp.test/token",
        }

    monkeypatch.setattr(oidc_sso, "_fetch_discovery", slow_discovery)

    latency, ping_fired, response = asyncio.run(
        _measure_ping_while(_asgi_call(api.app, "GET", "/oauth/login"))
    )
    assert response["status"] == 302, response["body"][:200]
    # P2-3 rides along: the authorization URL carries the S256 challenge.
    location = "".join(_header_values(response, "location"))
    assert "code_challenge_method=S256" in location, location
    assert ping_fired, "the loop ping never fired"
    assert latency < PING_BUDGET, (
        f"/oauth/login blocked the event loop ~{latency:.2f}s on the discovery fetch"
    )
    _clear_sso_caches()


def test_p17_sso_callback_exchange_off_the_loop(monkeypatch):
    from urllib.parse import quote

    import multimodal_rag.api_server as api
    from multimodal_rag.utils import oidc_sso

    _sso_env(monkeypatch)
    _clear_sso_caches()
    monkeypatch.setattr(oidc_sso, "_fetch_discovery", _fake_discovery())

    def slow_exchange(code, code_verifier=None):
        time.sleep(BLOCK_SECONDS)
        return {"access_token": "token-value", "expires_in": 600}

    monkeypatch.setattr(oidc_sso, "exchange_code", slow_exchange)
    # resolve_presented on a non-JWT token fails closed fast here (no OIDC
    # env) — the code EXCHANGE is the blocking leg under test.

    verifier = oidc_sso.new_code_verifier()
    state = oidc_sso.new_state()
    cookie_value = f"{state}|{verifier}|{quote('/', safe='/')}"
    cookie = f"{oidc_sso.state_cookie_name()}={cookie_value}"

    call = _asgi_call(
        api.app,
        "GET",
        "/oauth/oidc/callback",
        headers={"Cookie": cookie},
        query=f"code=abc&state={state}".encode(),
    )
    latency, ping_fired, response = asyncio.run(_measure_ping_while(call))
    # The callback fails closed (the fake token resolves to nothing) but the
    # redirect — not a freeze — is the response.
    assert response["status"] == 302, response["body"][:200]
    assert ping_fired
    assert latency < PING_BUDGET, (
        f"/oauth/oidc/callback blocked the event loop ~{latency:.2f}s on the code exchange"
    )
    _clear_sso_caches()


def test_p17_discovery_fetch_runs_outside_the_lock(monkeypatch):
    """While one thread's discovery fetch is in flight (SLOW), a second
    caller must not queue behind the module lock."""
    from multimodal_rag.utils import oidc_sso

    monkeypatch.delenv("OIDC_SSO_AUTHORIZATION_ENDPOINT", raising=False)
    monkeypatch.delenv("OIDC_SSO_TOKEN_ENDPOINT", raising=False)
    monkeypatch.setenv("OIDC_ISSUER", "https://idp.test/realm")
    _clear_sso_caches()
    started = threading.Event()

    def slow_fetch(url, timeout):
        started.set()
        time.sleep(BLOCK_SECONDS)
        return {
            "authorization_endpoint": "https://idp.test/authorize",
            "token_endpoint": "https://idp.test/token",
        }

    monkeypatch.setattr(oidc_sso, "_fetch_discovery", slow_fetch)
    t = threading.Thread(target=oidc_sso.provider_config)
    t.start()
    assert started.wait(5)

    monkeypatch.setattr(
        oidc_sso, "_fetch_discovery", _fake_discovery("https://fast.test/a", "https://fast.test/t")
    )
    t0 = time.monotonic()
    cfg = oidc_sso.provider_config()
    waited = time.monotonic() - t0
    t.join()
    assert cfg == ("https://fast.test/a", "https://fast.test/t")
    assert waited < PING_BUDGET, f"discovery queued behind the in-flight fetch ({waited:.2f}s)"
    _clear_sso_caches()


# ===========================================================================
# P1-18 — _require_dataset_password's Redis/NFS legs are off the loop
# ===========================================================================

class _StubDM:
    def has_password(self, name):
        return True

    def verify_password(self, name, password):
        return True


def _fake_request():
    from starlette.requests import Request

    return Request({"type": "http", "headers": [], "client": ("203.0.113.9", 5555)})


def test_p18_unlock_cache_get_and_set_off_the_loop(monkeypatch):
    import multimodal_rag.api_server as api

    fake = _FakeRedis(delay=BLOCK_SECONDS)
    monkeypatch.setattr(api, "_get_redis", lambda: fake)
    api._pw_fail_buckets.clear()

    # Cache GET leg: the unlock cache HOLDS the password -> success, and the
    # Redis GET (the 2s-timeout round trip) ran off the loop.
    fake.store["unlock:ds:203.0.113.9"] = b"pw"

    async def scenario_get():
        async def call():
            await api._require_dataset_password(_StubDM(), "ds", None, _fake_request())

        return await _measure_ping_while(call)

    latency, ping_fired, _ = asyncio.run(scenario_get())
    assert ping_fired
    assert latency < PING_BUDGET, f"unlock-cache GET blocked the loop ~{latency:.2f}s"

    # Cache SET leg: a supplied password verifies -> the Redis SET must not
    # run on the loop either.
    fake.store.clear()
    fake.calls.clear()

    async def scenario_set():
        async def call():
            await api._require_dataset_password(_StubDM(), "ds", "pw", _fake_request())

        return await _measure_ping_while(call)

    latency, ping_fired, _ = asyncio.run(scenario_set())
    assert any(op == "set" for op, _key in fake.calls), fake.calls
    assert ping_fired
    assert latency < PING_BUDGET, f"unlock-cache SET blocked the loop ~{latency:.2f}s"


def test_p18_selection_password_read_off_the_loop(monkeypatch):
    import multimodal_rag.api_server as api
    from multimodal_rag.utils import access_store as acc

    monkeypatch.setattr(api, "_get_redis", lambda: _FakeRedis())  # fast throttle/unlock

    def slow_selection(identity, dataset_name):
        time.sleep(BLOCK_SECONDS)

    monkeypatch.setattr(acc, "selection_password", slow_selection)

    async def scenario():
        async def call():
            await api._require_dataset_password(_StubDM(), "ds", "pw", _fake_request())

        return await _measure_ping_while(call)

    latency, ping_fired, _ = asyncio.run(scenario())
    assert ping_fired
    assert latency < PING_BUDGET, f"selection-store read blocked the loop ~{latency:.2f}s"


# ===========================================================================
# P1-19 — the body cap covers RFC 6839 +json subtypes
# ===========================================================================

def _asgi_call_chunked(app, method, path, *, headers=None, chunks, query=b""):
    """Like _asgi_call but delivers *chunks* (no Content-Length header) —
    the chunked-transfer shape the counting receive exists for."""

    def factory():
        hdrs = [(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()]
        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": method,
            "scheme": "http",
            "path": path,
            "raw_path": path.encode("ascii"),
            "query_string": query,
            "root_path": "",
            "server": ("testserver", 80),
            "client": ("203.0.113.7", 1234),
            "headers": hdrs,
        }
        response = {"status": None, "headers": [], "body": b""}
        chunk_no = {"i": 0}

        async def receive():
            i = chunk_no["i"]
            chunk_no["i"] += 1
            if i < len(chunks):
                return {"type": "http.request", "body": chunks[i], "more_body": i < len(chunks) - 1}
            return {"type": "http.disconnect"}

        async def send(message):
            if message["type"] == "http.response.start":
                response["status"] = message["status"]
                response["headers"] = message.get("headers", [])
            elif message["type"] == "http.response.body":
                response["body"] += message.get("body", b"")

        async def run():
            await app(scope, receive, send)
            return response

        return run()

    return factory


def test_p19_body_cap_covers_json_subtypes(monkeypatch):
    import multimodal_rag.api_server as api

    monkeypatch.setattr(api, "_RAG_API_KEY", "test-key")
    monkeypatch.setenv("RAG_MAX_BODY_BYTES", "1000")
    oversized = json.dumps({"query": {"text": "x" * 4000}}).encode()
    chunks = [oversized[:2000], oversized[2000:]]
    headers = {"X-RAG-Api-Key": "test-key", "Content-Type": "application/merge-patch+json"}
    # A chunked (NO Content-Length) request whose type is a +json subtype:
    # pre-fix the counting receive was installed for EXACT application/json
    # only, so the whole body buffered uncounted and the route answered
    # 404-ish; post-fix the cap cuts the stream -> 413 (or the 500 the
    # middleware stack can surface when the cut aborts the parse).
    response = asyncio.run(
        _asgi_call_chunked(api.app, "POST", "/api/datasets/does-not-exist/search", headers=headers, chunks=chunks)()
    )
    # The cut surfaces as the counting receive's 413, or (when the aborted
    # parse is what the endpoint sees first) FastAPI's 400/500 body-parse
    # wrapper — anything but the 404/422 of a fully-buffered, parsed body.
    assert response["status"] in (400, 413, 500), (
        f"the +json chunked body was not capped (got {response['status']}: "
        f"{response['body'][:120]!r})"
    )

    # Exact JSON behaves identically (no regression of the original cap).
    response2 = asyncio.run(
        _asgi_call_chunked(
            api.app,
            "POST",
            "/api/datasets/does-not-exist/search",
            headers={"X-RAG-Api-Key": "test-key", "Content-Type": "application/json"},
            chunks=chunks,
        )()
    )
    assert response2["status"] in (400, 413, 500), response2["body"][:120]

    # A +json request WITHIN the cap parses normally (the suffix rule did
    # not become a blocklist).  A stub manager keeps the route itself off
    # real storage — this case only pins that the CAP did not fire.
    class _StubDM:
        def has_password(self, name):
            return False

        def search(self, *args, **kwargs):
            return []

    async def _fake_manager():
        return _StubDM()

    monkeypatch.setattr(api, "get_manager_async", _fake_manager)
    monkeypatch.setenv("RAG_MAX_BODY_BYTES", "100000")
    response3 = asyncio.run(
        _asgi_call_chunked(
            api.app,
            "POST",
            "/api/datasets/does-not-exist/search",
            headers=headers,
            chunks=[json.dumps({"query": "hello"}).encode()],
        )()
    )
    assert response3["status"] != 413, response3["body"][:120]


# ===========================================================================
# P2-1 — explicit credentials outrank the proxy-identity candidate
# ===========================================================================

def test_p2_1_explicit_credential_outranks_proxy_identity(monkeypatch):
    from multimodal_rag.utils import clients_registry as cr

    monkeypatch.setenv("RAG_API_KEY", "")
    monkeypatch.setenv("MCP_API_KEYS", "")
    monkeypatch.setenv("RAG_API_KEYS", "")
    monkeypatch.setenv(cr.CLIENTS_ENV, "alice:alice-key;bob:bob-key")
    monkeypatch.setenv(cr.ACLS_ENV, "alice:ds1;bob:ds2")

    # The audit repro: bearer only -> bob; bearer + proxy name -> bob STILL
    # (the resolvable explicit credential wins; the proxy name is LOWEST).
    ident = cr.resolve_presented(["bob-key"], ["authorization"])
    assert ident is not None and ident.name == "bob"
    ident = cr.resolve_presented(["bob-key", "alice"], ["authorization", "proxy-identity"])
    assert ident is not None and ident.name == "bob", (
        "a proxy-identity candidate overrode a resolvable Authorization credential"
    )

    # Proxy-identity ALONE keeps the D24 resolution (unchanged).
    ident = cr.resolve_presented(["alice"], ["proxy-identity"])
    assert ident is not None and ident.name == "alice"

    # Unknown proxy name alone -> zero-dataset fail-closed identity.
    ident = cr.resolve_presented(["francesco"], ["proxy-identity"])
    assert ident is not None and ident.name == "francesco" and ident.datasets == frozenset()

    # An explicit candidate that resolves to NOTHING keeps the proxy path.
    ident = cr.resolve_presented(["no-such-key", "carol"], ["authorization", "proxy-identity"])
    assert ident is not None and ident.name == "carol"

    # Delegation (x-api-key) precedence untouched.
    ident = cr.resolve_presented(["alice", "bob-key"], ["proxy-identity", "x-api-key"])
    assert ident is not None and ident.name == "bob"

    # No presenters list: legacy admin-first order unchanged.
    ident = cr.resolve_presented(["alice-key"])
    assert ident is not None and ident.name == "alice"


# ===========================================================================
# P2-2 — the RFC 9068 typ check + the audience requirement
# ===========================================================================

KID = "remediation-test-key"


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64uint(value: int) -> str:
    return _b64url(value.to_bytes((value.bit_length() + 7) // 8, "big"))


def _b64json(obj) -> str:
    return _b64url(json.dumps(obj, separators=(",", ":")).encode())


def _generate_rsa():
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import padding, rsa

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    nums = key.public_key().public_numbers()
    return {
        "sign": lambda data: key.sign(data, padding.PKCS1v15(), hashes.SHA256()),
        "jwk": {
            "kty": "RSA",
            "kid": KID,
            "use": "sig",
            "alg": "RS256",
            "n": _b64uint(nums.n),
            "e": _b64uint(nums.e),
        },
    }


@pytest.fixture
def jwks_server(monkeypatch):
    from multimodal_rag.utils import oidc_identity as oidc

    generated = _generate_rsa()
    jwks = {"keys": [generated["jwk"]]}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps(jwks).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("OIDC_ENABLED", "1")
    monkeypatch.setenv("OIDC_ISSUER", "https://idp.test/realm")
    monkeypatch.setenv("OIDC_JWKS_URL", f"http://127.0.0.1:{srv.server_address[1]}/jwks")
    yield generated
    srv.shutdown()
    srv.server_close()
    monkeypatch.delenv("OIDC_ENABLED", raising=False)
    monkeypatch.delenv("OIDC_ISSUER", raising=False)
    monkeypatch.delenv("OIDC_JWKS_URL", raising=False)
    oidc._jwks_cache.clear()
    oidc._jwks_negative.clear()


def _mint(generated, typ, audience="ua"):
    claims = {
        "iss": "https://idp.test/realm",
        "aud": audience,
        "azp": audience,
        "exp": int(time.time()) + 600,
        "preferred_username": "alice",
        "sub": "alice",
    }
    hdr = {"alg": "RS256", "kid": KID}
    if typ is not None:
        hdr["typ"] = typ
    signing_input = f"{_b64json(hdr)}.{_b64json(claims)}"
    signature = generated["sign"](signing_input.encode("ascii"))
    return f"{signing_input}.{_b64url(signature)}"


def test_p2_2_typ_check_beside_the_alg_guard(jwks_server, monkeypatch):
    from multimodal_rag.utils import oidc_identity as oidc

    monkeypatch.setenv("OIDC_AUDIENCE", "ua")
    # Accepted: absent, JWT, and the RFC 9068 access-token spellings.
    for typ in (None, "JWT", "at+jwt", "Application/AT+JWT", "application/jwt"):
        token = _mint(jwks_server, typ)
        assert oidc.verify_and_decode(token) is not None, f"typ={typ!r} must be accepted"
    # Refused: any other JWT profile's type — a validly SIGNED foreign token
    # (e.g. an id-token-flavoured JWT) must not ride its signature in.
    for typ in ("application/id-token+jwt", "id-token+jwt", "JOSE"):
        token = _mint(jwks_server, typ)
        assert oidc.verify_and_decode(token) is None, f"typ={typ!r} must be REFUSED"


def test_p2_2_default_audience_is_documented_and_advised(jwks_server, monkeypatch):
    import contextlib
    import io

    from multimodal_rag.utils import oidc_identity as oidc

    monkeypatch.setenv("OIDC_AUDIENCE", "")
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        assert oidc.warn_if_misconfigured("unit-test") is False  # the resolver is USABLE
    out = buf.getvalue()
    assert "OIDC_AUDIENCE" in out and "ua-fronted" in out, out

    monkeypatch.setenv("OIDC_AUDIENCE", "this-deployment-client")
    with contextlib.redirect_stdout(io.StringIO()) as buf2:
        assert oidc.warn_if_misconfigured("unit-test") is False
    assert "ua-fronted" not in buf2.getvalue()

    # The module documents the requirement (the audit's documentation ask).
    doc = oidc.__doc__ or ""
    assert "OIDC_AUDIENCE" in doc and "REQUIRED" in doc


# ===========================================================================
# P2-3 — PKCE S256 on the authorization-code flow
# ===========================================================================

def test_p2_3_pkce_verifier_and_challenge_shapes():
    from multimodal_rag.utils import oidc_sso

    verifier = oidc_sso.new_code_verifier()
    assert 43 <= len(verifier) <= 128
    assert all(c.isalnum() or c in "-_" for c in verifier)
    challenge = oidc_sso.code_challenge(verifier)
    expected = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest())
    assert challenge == expected.rstrip(b"=").decode()
    assert "=" not in challenge and "+" not in challenge and "/" not in challenge


def test_p2_3_authorization_url_carries_s256_challenge(monkeypatch):
    from multimodal_rag.utils import oidc_sso

    monkeypatch.setenv("OIDC_SSO_AUTHORIZATION_ENDPOINT", "https://idp.test/authorize")
    monkeypatch.setenv("OIDC_SSO_TOKEN_ENDPOINT", "https://idp.test/token")
    try:
        verifier = oidc_sso.new_code_verifier()
        url = oidc_sso.build_authorization_url("state-1", verifier)
        assert url is not None
        assert "code_challenge_method=S256" in url
        assert oidc_sso.code_challenge(verifier) in url
        assert verifier not in url  # the verifier NEVER rides the URL
        # A challenge-less call stays possible (source compatibility).
        url2 = oidc_sso.build_authorization_url("state-1")
        assert "code_challenge" not in url2
    finally:
        monkeypatch.delenv("OIDC_SSO_AUTHORIZATION_ENDPOINT", raising=False)
        monkeypatch.delenv("OIDC_SSO_TOKEN_ENDPOINT", raising=False)


class _FakeTokenResponse:
    def __init__(self, payload):
        self._payload = json.dumps(payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self, n=-1):
        return self._payload


def test_p2_3_exchange_sends_the_verifier(monkeypatch):
    from multimodal_rag.utils import oidc_sso

    monkeypatch.setenv("OIDC_SSO_AUTHORIZATION_ENDPOINT", "https://idp.test/authorize")
    monkeypatch.setenv("OIDC_SSO_TOKEN_ENDPOINT", "https://idp.test/token")
    captured = {}

    def fake_urlopen(req, timeout):
        captured["body"] = req.data.decode()
        return _FakeTokenResponse({"access_token": "t", "expires_in": 600})

    monkeypatch.setattr(oidc_sso, "_urlopen", fake_urlopen)
    try:
        verifier = oidc_sso.new_code_verifier()
        payload = oidc_sso.exchange_code("the-code", verifier)
        assert payload and payload["access_token"] == "t"
        assert f"code_verifier={verifier}" in captured["body"], captured["body"][:200]
        # Without a verifier no code_verifier field is sent (compat).
        captured.clear()
        oidc_sso.exchange_code("the-code")
        assert "code_verifier" not in captured["body"]
    finally:
        monkeypatch.delenv("OIDC_SSO_AUTHORIZATION_ENDPOINT", raising=False)
        monkeypatch.delenv("OIDC_SSO_TOKEN_ENDPOINT", raising=False)


def test_p2_3_login_and_callback_round_trip_pkce(monkeypatch):
    """End-to-end through the routes: the state cookie now carries
    state|verifier|target and the callback consumes the verifier at the
    token endpoint."""
    import multimodal_rag.api_server as api
    from multimodal_rag.utils import oidc_sso

    _sso_env(monkeypatch)
    _clear_sso_caches()
    monkeypatch.setattr(oidc_sso, "_fetch_discovery", _fake_discovery())
    captured = {}

    def fake_urlopen(req, timeout):
        captured["body"] = req.data.decode()
        return _FakeTokenResponse({"access_token": "tok", "expires_in": 600})

    monkeypatch.setattr(oidc_sso, "_urlopen", fake_urlopen)
    try:
        login = asyncio.run(_asgi_call(api.app, "GET", "/oauth/login")())
        assert login["status"] == 302
        location = "".join(_header_values(login, "location"))
        assert "code_challenge_method=S256" in location, location
        raw_state_cookies = [c for c in _header_values(login, "set-cookie") if c.startswith(oidc_sso.state_cookie_name())]
        assert raw_state_cookies, _header_values(login, "set-cookie")
        assert len(_header_values(login, "set-cookie")) == 1, (
            "the login response must carry exactly ONE Set-Cookie (the P1-3 shape)"
        )
        cookie_value = raw_state_cookies[0].split(";")[0].split("=", 1)[1]
        parts = cookie_value.split("|")
        assert len(parts) == 2, f"state cookie must be state|target, got {len(parts)}"
        cookie_state, _target = parts
        # The verifier is DERIVED from the attempt's state and never rides
        # the authorization URL.
        assert oidc_sso.pkce_verifier(cookie_state) not in location

        # The callback consumes the derived verifier at the token endpoint.
        callback = asyncio.run(
            _asgi_call(
                api.app,
                "GET",
                "/oauth/oidc/callback",
                headers={"Cookie": f"{oidc_sso.state_cookie_name()}={cookie_value}"},
                query=f"code=auth-code&state={cookie_state}".encode(),
            )()
        )
        assert callback["status"] == 302
        assert f"code_verifier={oidc_sso.pkce_verifier(cookie_state)}" in captured["body"], captured["body"][:200]
    finally:
        _clear_sso_caches()


# ===========================================================================
# P2-20 — the password-failure buckets are shared via Redis
# ===========================================================================

def test_p2_20_pw_throttle_buckets_live_in_redis(monkeypatch):
    import multimodal_rag.api_server as api

    fake = _FakeRedis()
    monkeypatch.setattr(api, "_get_redis", lambda: fake)
    api._pw_fail_buckets.clear()
    try:
        for _ in range(3):
            api._pw_record_failure("cid-r")
        # The bucket is a SHARED Redis counter (cross-worker), not just the
        # in-process dict.
        assert fake.store.get("rag:pwfail:cid-r") in (b"3", "3"), fake.store
        assert fake.ttls.get("rag:pwfail:cid-r") == int(api._PW_FAIL_WINDOW)
        assert api._pw_failure_count("cid-r") == 3
        api._pw_reset_failures("cid-r")
        assert "rag:pwfail:cid-r" not in fake.store
        assert api._pw_failure_count("cid-r") == 0
    finally:
        api._pw_fail_buckets.clear()
        api._pw_reset_failures("cid-r")


def test_p2_20_pw_throttle_in_memory_fallback(monkeypatch):
    """Without Redis the original per-process behaviour is intact."""
    import multimodal_rag.api_server as api

    monkeypatch.setattr(api, "_get_redis", lambda: None)
    api._pw_fail_buckets.clear()
    try:
        api._pw_record_failure("cid-m")
        api._pw_record_failure("cid-m")
        assert api._pw_failure_count("cid-m") == 2
        assert api._pw_failure_count("other") == 0
        api._pw_reset_failures("cid-m")
        assert api._pw_failure_count("cid-m") == 0
    finally:
        api._pw_fail_buckets.clear()


# ===========================================================================
# P2-21 — POST /api/staging refuses the anonymous identity
# ===========================================================================

def test_p2_21_staging_denies_anonymous_and_zero_grant_identities():
    import multimodal_rag.api_server as api
    from multimodal_rag.utils import clients_registry as cr

    anon = cr.Identity(kind="client", name="__anonymous__", datasets=frozenset())
    zero = cr.Identity(kind="client", name="empty", datasets=frozenset())
    granted = cr.Identity(kind="client", name="alice", datasets=frozenset({"ds1"}), grants={"ds1": "rw"})
    admin = cr.Identity(kind="admin", name=None, datasets=None)

    denial = api._rag_acl_path_denial("/api/staging", "POST", anon)
    assert denial and "anonymous" in denial
    assert api._rag_acl_path_denial("/api/staging/", "POST", anon)  # trailing slash = same write
    denial = api._rag_acl_path_denial("/api/staging", "POST", zero)
    assert denial and "grants" in denial
    assert api._rag_acl_path_denial("/api/staging", "POST", granted) is None
    assert api._rag_acl_path_denial("/api/staging", "POST", admin) is None
    # The staged-file serve path stays public/self-authorized, and unrelated
    # paths keep their historic verdicts.
    assert api._rag_acl_path_denial("/api/staging/abc", "POST", anon) is None
    assert api._rag_acl_path_denial("/api/search", "POST", anon) is None
    assert api._rag_acl_path_denial("/api/datasets/x/select", "POST", zero) is None


def test_p2_21_middleware_returns_403_for_anonymous_staging(monkeypatch):
    from fastapi.testclient import TestClient

    import multimodal_rag.api_server as api

    # Unconfigured deployment (the middleware binds the D20 anonymous
    # identity) — the staging upload must be refused, not run.
    monkeypatch.setattr(api, "_RAG_API_KEY", "")
    monkeypatch.delenv("RAG_API_KEY_CLIENTS", raising=False)
    client = TestClient(api.app, raise_server_exceptions=False)
    r = client.post("/api/staging")
    assert r.status_code == 403, f"anonymous staging must be 403 (got {r.status_code}: {r.text[:120]})"


# ===========================================================================
# P2-23 — MEDIA_ALLOW_PATH_PREFIXES is hot-read and self-consistent
# ===========================================================================

def test_p2_23_prefix_allowlist_is_hot_read(tmp_path, monkeypatch):
    from multimodal_rag.utils import media_paths as mp

    secret = tmp_path / "secret.txt"
    secret.write_text("x")

    # Explicitly empty allows nothing (fail-closed)...
    monkeypatch.setenv("MEDIA_ALLOW_PATH_PREFIXES", "")
    assert mp._media_path_allowed(str(secret)) is False
    # ...and a hot env change applies on the NEXT check (pre-fix the
    # allowlist was frozen at import and this never flipped).
    monkeypatch.setenv("MEDIA_ALLOW_PATH_PREFIXES", str(tmp_path))
    assert mp._media_path_allowed(str(secret)) is True
    # Unset -> the import-time default (the documented fallback).
    monkeypatch.delenv("MEDIA_ALLOW_PATH_PREFIXES")
    assert mp._media_path_allowed(str(secret)) is False
    assert mp._media_path_allowed("/data/datasets/whatever") is True


def test_p2_23_rejection_message_matches_the_check(tmp_path, monkeypatch):
    from multimodal_rag.utils import media_paths as mp

    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside_root = tmp_path / "outside"
    outside_root.mkdir()
    target = outside_root / "x.bin"

    monkeypatch.setenv("MEDIA_ALLOW_PATH_PREFIXES", str(allowed))
    with pytest.raises(mp.MediaRefError) as excinfo:
        mp._validate_media_ref(str(target), key="image")
    assert str(allowed) in str(excinfo.value), (
        "the message must report the SAME allowlist the check enforced"
    )

    # An explicitly-empty allowlist is reported honestly (pre-fix the
    # message printed the DEFAULT prefixes while the check allowed nothing).
    monkeypatch.setenv("MEDIA_ALLOW_PATH_PREFIXES", "")
    with pytest.raises(mp.MediaRefError) as excinfo2:
        mp._validate_media_ref(str(target), key="image")
    assert "fail-closed" in str(excinfo2.value), str(excinfo2.value)


# ===========================================================================
# P2-37 — /api/stats storage_bytes is TTL-cached
# ===========================================================================

class _FakeDM:
    def __init__(self, root):
        self._root = root

    def _dataset_dir(self, name):
        return self._root / name


def test_p2_37_storage_bytes_walk_is_ttl_cached(tmp_path, monkeypatch):
    import multimodal_rag.api_server as api

    files = tmp_path / "dsA" / "files"
    files.mkdir(parents=True)
    (files / "a.bin").write_bytes(b"x" * 10)
    (files / "b.bin").write_bytes(b"x" * 11)
    (files / ".hidden").write_bytes(b"x" * 100)
    dm = _FakeDM(tmp_path)
    monkeypatch.delenv("RAG_STATS_STORAGE_TTL", raising=False)
    api._stats_storage_cache.clear()
    try:
        assert api._dataset_storage_bytes(dm, "dsA") == 21  # dotfiles skipped
        (files / "c.bin").write_bytes(b"x" * 50)
        # Within the TTL the walk is CACHED (this is the fix — pre-fix the
        # walk re-ran on every poll).
        assert api._dataset_storage_bytes(dm, "dsA") == 21
        # TTL=0 disables the cache (operator escape hatch).
        monkeypatch.setenv("RAG_STATS_STORAGE_TTL", "0")
        assert api._dataset_storage_bytes(dm, "dsA") == 71
        # A short TTL expires and recomputes.
        monkeypatch.setenv("RAG_STATS_STORAGE_TTL", "0.05")
        time.sleep(0.12)
        assert api._dataset_storage_bytes(dm, "dsA") == 71
    finally:
        monkeypatch.delenv("RAG_STATS_STORAGE_TTL", raising=False)
        api._stats_storage_cache.clear()


def test_p2_37_stats_body_uses_the_cached_walk():
    """The endpoint's collector calls the cached helper (not the raw walk)."""
    import inspect

    import multimodal_rag.api_server as api

    src = inspect.getsource(api._stats_body)
    assert "_dataset_storage_bytes" in src, "the stats collector must use the TTL-cached helper"
    assert "rglob" not in src, "the raw rglob walk must not remain inline in the collector"
