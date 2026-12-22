"""Shared URL-fetch policy (SSRF guards) for remote http(s) fetches.

Used by:

* ``dataset_manager._download_url`` — ingest-time downloads of user-supplied
  URLs (``batch-urls``, ``add_file`` with a URL);
* ``rag_system`` — media refs inside user-supplied documents (``image`` /
  ``video`` / ``audio`` keys), fetched at embed time and query time;
* ``mcp_server`` — query-time media URLs on the MCP tools.

Lives in ``utils/`` (not ``dataset_manager``) so ``rag_system`` can import it
without a circular import (``dataset_manager`` imports ``rag_system`` at
module level).  ``dataset_manager`` re-exports the public names so existing
``from multimodal_rag.dataset_manager import _check_media_url_policy`` call
sites keep working.

Configuration (read once at import):

* ``INGEST_ALLOW_HOSTS`` — comma-separated host allowlist.  An entry like
  ``.minio.svc.cluster.local`` matches the zone and subdomains.  When set it
  is authoritative: listed hosts are allowed (even when they resolve
  privately — that is how in-cluster MinIO/internal ingestions are
  permitted) and everything else is rejected.
* ``INGEST_BLOCK_PRIVATE_HOSTS`` — private/loopback/link-local block toggle,
  default on.  ``false`` restores the legacy permissive behaviour.

DNS pinning (fleet audit MED: DNS-rebinding TOCTOU): validating a URL only
checks the DNS answer at CHECK time — between the check and the actual
fetch a rebinding DNS answer can hand the fetch a private address.  The
fetch helpers therefore call :func:`validate_fetch_url`, which returns a
:class:`PinnedUrl`: the connection is made to the *validated IP* with the
original ``Host`` header (and TLS SNI) preserved, so check-time DNS =
fetch-time DNS.  When an HTTP(S) proxy is configured the pin is skipped
(the proxy performs egress DNS; rewriting would break TLS SNI behind it —
the same documented residual as the searxng port); the denylist still ran
on the check-time resolution.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from multimodal_rag.utils.logging_utils import logging

logger = logging.getLogger(__name__)

# Optional comma-separated allowlist of hosts for http(s) fetches.  Empty
# = all hosts allowed (subject to the private-range block below).
_INGEST_ALLOW_HOSTS = tuple(h.strip().lower() for h in os.environ.get("INGEST_ALLOW_HOSTS", "").split(",") if h.strip())

# Private-range block (DNS + literal-IP).  On by default so remote fetches
# cannot reach internal/loopback targets (SSRF).
_INGEST_BLOCK_PRIVATE = os.environ.get("INGEST_BLOCK_PRIVATE_HOSTS", "true").lower() in ("1", "true", "yes")

_DEFAULT_PORTS = {"http": 80, "https": 443}

#: Documented default port of the REST API server (api_server.py:6, --port
#: default 8000).  With MEDIA_BASE_URL unset (local dev) this is the only
#: loopback port accepted for the server's own media-file route; any other
#: loopback port is some other process on the host and is refused.
_DEFAULT_API_PORT = 8000


def _host_matches_allowlist(host: str) -> bool:
    host = host.lower()
    for pat in _INGEST_ALLOW_HOSTS:
        if pat.startswith("."):
            if host == pat[1:] or host.endswith(pat):
                return True
        elif host == pat:
            return True
    return False


def _host_is_private(host: str, allow_loopback: bool = False) -> bool:
    """Return True if *host* is or resolves to a private/loopback/link-local address.

    Raw classification helper.  ``allow_loopback=True`` only reclassifies
    loopback addresses/names as non-private for callers that have ALREADY
    decided a loopback target is permitted (the query-time media policy does
    that with the URL-aware own-media-surface predicate
    :func:`_media_origin_exempt`; it never blanket-allowlists loopback).
    """
    import ipaddress
    import socket

    # Bracketed / bare IPv6 literals must survive intact: the port-strip
    # below (for direct "host:port" callers) mangles them ("::1".rsplit →
    # ":"), which over-refused every IPv6 URL.  An IP literal is never
    # port-split; only a name with EXACTLY one colon can be "host:port".
    hostname = host.strip("[]")
    try:
        ipaddress.ip_address(hostname)
    except ValueError:
        if hostname.count(":") == 1:
            hostname = hostname.rsplit(":", 1)[0].strip("[]")
    if hostname == "localhost":
        return not allow_loopback
    try:
        ip = ipaddress.ip_address(hostname)
    except ValueError:
        ip = None
    if ip is not None:
        if ip.is_loopback and allow_loopback:
            return False
        return ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved
    try:
        addrinfos = socket.getaddrinfo(hostname, None)
    except socket.gaierror:
        return True  # unresolved — safest to treat as suspicious when blocking is on
    return _addresses_private([info[4][0] for info in addrinfos], allow_loopback=allow_loopback)


def _addresses_private(addrs, allow_loopback: bool = False) -> bool:
    """True when any of the already-resolved *addrs* is private/loopback/
    link-local (classification shared by :func:`_host_is_private` and the
    DNS pin, so both judge the SAME address set)."""
    import ipaddress

    for addr in addrs:
        try:
            ip = ipaddress.ip_address(addr)
        except ValueError:
            continue
        if ip.is_loopback and allow_loopback:
            continue
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved:
            return True
    return False


def _parse_origin(url: str) -> tuple[str, str, int, str]:
    """Return ``(scheme, host, effective_port, path)`` for *url*.

    Scheme/host are lowercased, a trailing hostname dot is stripped, and an
    omitted port is filled in from the scheme (http 80 / https 443).  Raises
    :class:`ValueError` on a malformed port or an unparseable URL.
    """
    from urllib.parse import urlsplit

    try:
        parts = urlsplit(str(url).strip())
    except ValueError as e:
        raise ValueError(f"URL could not be parsed: {e}") from e
    scheme = parts.scheme.lower()
    host = (parts.hostname or "").lower().rstrip(".")
    try:
        port = parts.port
    except ValueError as e:
        raise ValueError(f"URL has a malformed port: {e}") from e
    port = port or _DEFAULT_PORTS.get(scheme, 0)
    return scheme, host, port, parts.path or "/"


def _is_loopback_host(host: str) -> bool:
    """True when *host* is a loopback IP literal (127.0.0.0/8, ::1), the
    literal name ``localhost``, or a name under the reserved ``.localhost``
    suffix.  Pure string/ipaddress classification — no DNS lookup."""
    import ipaddress

    hostname = (host or "").strip().strip("[]").lower().rstrip(".")
    if not hostname:
        return False
    if hostname == "localhost" or hostname.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        return False


def _own_media_origin() -> tuple[str, str, int, str] | None:
    """Parse ``MEDIA_BASE_URL`` into ``(scheme, host, effective_port, base_path)``.

    Read per call (env convention: tests/operators change it without
    re-importing).  Returns ``None`` when unset/blank or not an http(s) URL
    with a host; ``base_path`` is the URL path prefix with trailing slashes
    stripped (usually ``""`` — the charts render ``https://<endpoint>``).
    """
    raw = (os.environ.get("MEDIA_BASE_URL", "") or "").strip()
    if not raw:
        return None
    try:
        scheme, host, port, path = _parse_origin(raw)
    except ValueError:
        return None
    if scheme not in _DEFAULT_PORTS or not host:
        return None
    return scheme, host, port, path.rstrip("/")


def _origin_matches(target: tuple[str, str, int], own: tuple[str, str, int, str]) -> bool:
    """True when *target* (scheme, host, effective port) is the same origin
    as *own* (``_own_media_origin()`` result).

    Host comparison is exact (both already lowercased, trailing dot
    stripped): loopback hostnames are NOT collapsed into one class, so a URL
    must use the host MEDIA_BASE_URL advertises (fail-closed; matches the
    documented "scheme + host + effective port" origin contract).  A public
    MEDIA_BASE_URL therefore never admits a loopback URL.
    """
    t_scheme, t_host, t_port = target
    o_scheme, o_host, o_port = own[0], own[1], own[2]
    return t_scheme == o_scheme and t_port == o_port and t_host == o_host


def _is_media_serving_path(path: str, *, base_path: str = "") -> bool:
    """True when *path* is the server's media file-serving shape
    ``{base_path}/api/datasets/<dataset>/files/<file>`` — the route
    ``api_serve_file`` serves, and the only shape the server mints with
    ``MEDIA_BASE_URL`` (``mcp_server._public_media_url``,
    ``rag_system._pvc_to_http_url``).

    Both the raw and percent-decoded forms must have the shape, with no
    ``.``/``..`` segments (raw or encoded) and no backslashes — so a loopback
    URL cannot be shaped to reach another route or a traversal path.
    """
    from urllib.parse import unquote

    if not path or not path.startswith("/"):
        return False
    prefix = (base_path.rstrip("/") if base_path else "") + "/api/datasets/"
    decoded = unquote(path)
    if "\\" in path or "\\" in decoded:
        return False
    for candidate in (path, decoded):
        if not candidate.startswith(prefix):
            return False
        rest = candidate[len(prefix) :]
        bits = rest.split("/", 2)
        if len(bits) != 3:
            return False
        dataset, files_literal, file_path = bits
        if not dataset or files_literal != "files" or not file_path:
            return False
        if any(seg in (".", "..") for seg in candidate.split("/")):
            return False
    return True


def _media_origin_exempt(scheme: str, host: str, port: int, path: str) -> bool:
    """True when a media-mode URL targets this deployment's own media surface
    and is therefore exempt from the private/loopback block — the ONE
    loopback/own-origin predicate, shared by ``_check_media_url_policy`` and
    every hop of ``validate_fetch_url`` (so redirects are judged exactly like
    the original URL).

    An own-media-surface URL is:

    * ``MEDIA_BASE_URL`` set — origin (scheme + host + effective port) equal
      to MEDIA_BASE_URL's origin AND path equal to the media file-serving
      shape the server mints (``/api/datasets/<dataset>/files/<path>``,
      served by ``api_serve_file``).  The host is matched exactly, so a
      public MEDIA_BASE_URL never admits a loopback URL; the old hostname-only
      exemption (any scheme/port/path on that host) is gone.
    * ``MEDIA_BASE_URL`` unset (local dev; the server falls back to relative
      paths) — a loopback host (``localhost``, 127.0.0.0/8, ``::1``) on the API
      server's documented default port 8000 with that same media path shape.
      Any other loopback port is refused (fail-closed: it is some other
      process on the pod/host).
    """
    own = _own_media_origin()
    if own is not None:
        if not _origin_matches((scheme, host, port), own):
            return False
        return _is_media_serving_path(path, base_path=own[3])
    return _is_loopback_host(host) and port == _DEFAULT_API_PORT and _is_media_serving_path(path)


def _check_url_policy(url: str) -> None:
    """Raise :class:`ValueError` if *url* violates the configured URL policy.

    Ingest-time variant: loopback is blocked like every other private range
    (a remote ingest URL has no business pointing at the server itself).
    """
    if not url.startswith(("http://", "https://")):
        return
    from urllib.parse import urlparse

    host = urlparse(url).hostname or ""
    # An explicit allowlist is authoritative: hosts not listed are rejected,
    # and listed hosts are allowed even when they resolve privately (that is
    # how in-cluster MinIO/internal ingestions are permitted).
    if _INGEST_ALLOW_HOSTS:
        if not _host_matches_allowlist(host):
            raise ValueError(
                f"URL host '{host}' is not allowed by INGEST_ALLOW_HOSTS"
                + (f"={','.join(_INGEST_ALLOW_HOSTS)}" if _INGEST_ALLOW_HOSTS else "")
            )
        return
    if _INGEST_BLOCK_PRIVATE and _host_is_private(host):
        raise ValueError(f"URL host '{host}' resolves to a private/internal address (INGEST_BLOCK_PRIVATE_HOSTS=true)")


_own_host_allowlist_warned = False


def _warn_own_host_not_allowlisted(own_host: str) -> None:
    """One-time advisory: INGEST_ALLOW_HOSTS excludes the deployment own
    media host, so self-referential media URLs are refused.

    Wave-2 (cross-review): P2-5 correctly made the allowlist authoritative, but
    every chart renders MEDIA_BASE_URL, so a deployment that sets
    ``security.ingestAllowHosts`` WITHOUT also listing its own endpoint host
    silently loses ``inspect_media`` / search-preview fetches of the media this
    server itself issued (they used to be exempt).  Naming both values turns a
    silent 400 into a diagnosis.  Once per process.
    """
    global _own_host_allowlist_warned
    if _own_host_allowlist_warned:
        return
    _own_host_allowlist_warned = True
    logger.warning(
        "INGEST_ALLOW_HOSTS=%s does not list this deployment's own media host %r "
        "(from MEDIA_BASE_URL): self-referential media URLs will now be REFUSED, so "
        "inspect_media and search previews of the media this server issued stop "
        "working. Add %r to INGEST_ALLOW_HOSTS (helm: security.ingestAllowHosts) "
        "to restore them.",
        ",".join(_INGEST_ALLOW_HOSTS),
        own_host,
        own_host,
    )


def _check_media_url_policy(url: str) -> None:
    """Policy for *media* fetches of user-supplied refs (http(s) AND local).

    Covers both query-time media URLs (search with image/video/audio,
    ``inspect_media``) and media refs embedded in user-supplied documents
    (``POST /documents``, MCP ``add_memory``), which the server fetches at
    embed time and again at query time.

    For http(s): same rules as :func:`_check_url_policy` with ONE carefully
    scoped difference — loopback (and ``localhost``) is allowed ONLY for this
    deployment's own media surface, because clients legitimately hand the
    server's own media URLs back to these tools:

    * ``MEDIA_BASE_URL`` set: a loopback URL must match MEDIA_BASE_URL's
      origin (scheme + host + effective port) AND be the media file-serving
      path shape the server mints (``/api/datasets/<dataset>/files/<path>``,
      served by ``api_serve_file``).  A public MEDIA_BASE_URL therefore never
      admits a loopback URL, and any other loopback port/path is refused.
    * ``MEDIA_BASE_URL`` unset (local dev; the server mints relative paths):
      loopback is allowed only for that same media path shape on the API
      server's documented default port 8000.
    * A non-loopback host is exempt only when its origin matches
      ``MEDIA_BASE_URL`` (host + scheme + port — not hostname alone) AND its
      path is that same media file-serving shape.

    ``INGEST_ALLOW_HOSTS`` remains authoritative when set (checked first, so
    listing a loopback host there is the explicit operator override); set
    ``INGEST_BLOCK_PRIVATE_HOSTS=false`` to disable the block entirely (not
    recommended).

    For everything else (audit P0-2 — this used to be a silent ``return``,
    so ``file:///etc/passwd`` sailed through every entry gate that funnels
    through this policy and was then opened by the embedder):

    * ``data:`` — inert (never read from disk; size-bounded by the request
      body cap);
    * ``s3://`` — inert here by design; the dedicated rejection lives in
      ``media_paths._validate_media_ref`` (S3 objects are ingested via
      ``/batch-urls``, never fetched from this layer);
    * ``file://`` / bare paths — REUSE the canonical allowlist helper
      ``media_paths._media_path_allowed`` (realpath-resolved, prefix
      allowlist, fail-closed) and raise :class:`MediaRefError` on refusal —
      the same contract the fetch layer (``model_adapters``) and
      ``rag_system`` raise.  ``MediaRefError`` is a ``ValueError``, so every
      existing ``except ValueError`` entry gate keeps working.
    """
    if not url.startswith(("http://", "https://")):
        if url.startswith(("data:", "s3://")):
            return
        from multimodal_rag.utils.media_paths import MediaRefError, _media_path_allowed

        path = url.removeprefix("file://")
        if not _media_path_allowed(path):
            # Message parity with rag_system's local-media refusals.
            raise MediaRefError(
                f"Local media path '{path}' is outside the allowed prefixes (MEDIA_ALLOW_PATH_PREFIXES)"
            )
        return
    from urllib.parse import urlparse

    parsed = urlparse(url)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower().rstrip(".")
    path = parsed.path or "/"
    try:
        port = parsed.port or _DEFAULT_PORTS.get(scheme, 0)
    except ValueError:
        port = 0  # malformed port: cannot be the own origin (fetch re-checks it)
    own_origin = _own_media_origin()
    own_media_host = own_origin[1] if own_origin else ""
    # P2-5 (audit 2026-11-10): the explicit allowlist is checked FIRST.  It is
    # the operator's authoritative egress policy (see the docstring), so the
    # own-media-surface exemption below must never pre-empt it — otherwise a
    # strict INGEST_ALLOW_HOSTS silently admits every URL on the
    # MEDIA_BASE_URL hostname (and skips the private-range block with it).
    #
    # Wave-2 (cross-review): that ordering is a real operational trap for a
    # deployment whose allowlist omits its own endpoint host, so say so once,
    # loudly, with both values named.
    if _INGEST_ALLOW_HOSTS:
        if own_media_host and not _host_matches_allowlist(own_media_host):
            _warn_own_host_not_allowlisted(own_media_host)
        if not _host_matches_allowlist(host):
            raise ValueError(
                f"URL host '{host}' is not allowed by INGEST_ALLOW_HOSTS"
                + (f"={','.join(_INGEST_ALLOW_HOSTS)}" if _INGEST_ALLOW_HOSTS else "")
            )
        return
    # The server's OWN media surface is trusted: search results mint
    # self-referential media URLs on it by design (HMAC-token protected), so
    # refusing to fetch them back breaks inspect_media and client previews for
    # exactly the URLs this server issued.  Origin-checked, and loopback only
    # for the own media origin + media-file path shape (audit 2026-12-21,
    # sec-code #4: the old blanket allow_loopback=True admitted every loopback
    # address/port and localhost back into the server).
    if _media_origin_exempt(scheme, host, port, path):
        return
    if not _INGEST_BLOCK_PRIVATE:
        return
    if _is_loopback_host(host) or _host_is_private(host, allow_loopback=False):
        raise ValueError(
            f"URL host '{host}' resolves to a private/internal address "
            f"(INGEST_BLOCK_PRIVATE_HOSTS=true; loopback is allowed only for this deployment's "
            f"own media surface — MEDIA_BASE_URL origin + /api/datasets/<name>/files/<path>; "
            f"add it to INGEST_ALLOW_HOSTS to permit)"
        )


# ---------------------------------------------------------------------------
# DNS-rebinding pin (check-time DNS == fetch-time DNS)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PinnedUrl:
    """A validated URL plus everything needed to connect to the exact IP
    that was validated.

    ``pin_active`` is False when an HTTP(S) proxy is configured: the proxy
    performs egress DNS, so rewriting the URL to the IP would break TLS SNI
    behind it; the request then goes out with the original hostname (the
    policy still ran on the check-time resolution).
    """

    url: str  # the original, validated URL
    scheme: str
    host: str  # lowercase hostname (no brackets)
    port: int
    ip: str  # the validated address to connect to ("" when pin inactive)
    pinned_url: str  # URL with the host replaced by ``ip`` (= url when inactive)
    host_header: str  # original authority for the Host header ("" when inactive)
    sni_hostname: str  # TLS SNI / cert name ("" when inactive or http)
    pin_active: bool


def _proxy_configured() -> bool:
    """True when an HTTP(S) proxy env is set (fetch egress then goes through
    the proxy, which performs its own DNS — the pin is skipped)."""
    return any(
        os.environ.get(name, "").strip()
        for name in (
            "HTTP_PROXY",
            "http_proxy",
            "HTTPS_PROXY",
            "https_proxy",
            "ALL_PROXY",
            "all_proxy",
        )
    )


def validate_fetch_url(url: str, *, allow_loopback: bool = True) -> PinnedUrl:
    """Validate *url* against the fetch policy and pin it to the validated IP.

    Same deny classes as :func:`_check_media_url_policy` (pass
    ``allow_loopback=False`` for the ingest-time policy of
    :func:`_check_url_policy`), plus the rebinding pin: the host is
    resolved ONCE, the resolved address set is classified, and the returned
    :class:`PinnedUrl` connects to a member of that same set — so a DNS
    answer that changes between the check and the connect cannot reroute
    the fetch.

    ``allow_loopback=True`` (the query-time media mode) is NOT a blanket
    loopback pass: a loopback target is allowed only when
    :func:`_media_origin_exempt` says it is this deployment's own media
    surface (MEDIA_BASE_URL origin + media-file path shape; or, with
    MEDIA_BASE_URL unset, a loopback media-file path on port 8000).  That
    same predicate also gates the non-loopback own-origin exemption.  Every
    redirect hop is validated through this same function, so a public URL
    redirecting to an arbitrary loopback address/port is refused.

    Raises :class:`ValueError` on any policy violation (unresolved hosts
    included — fail-closed, matching :func:`_host_is_private`).
    """
    from ipaddress import ip_address
    from urllib.parse import urlsplit, urlunsplit

    try:
        parts = urlsplit(str(url).strip())
    except ValueError as e:
        raise ValueError(f"URL could not be parsed: {e}") from e
    scheme = parts.scheme.lower()
    if scheme not in _DEFAULT_PORTS:
        raise ValueError(f"URL scheme must be http(s), got {scheme!r}")
    host = (parts.hostname or "").lower().rstrip(".")
    if not host:
        raise ValueError("URL has no host")
    try:
        port = parts.port
    except ValueError as e:
        raise ValueError(f"URL has a malformed port: {e}") from e
    port = port or _DEFAULT_PORTS[scheme]
    path = parts.path or "/"

    allowlisted = bool(_INGEST_ALLOW_HOSTS) and _host_matches_allowlist(host)
    if _INGEST_ALLOW_HOSTS and not allowlisted:
        raise ValueError(
            f"URL host '{host}' is not allowed by INGEST_ALLOW_HOSTS" + f"={','.join(_INGEST_ALLOW_HOSTS)}"
        )

    # Media-mode own-media-surface exemption.  Loopback is admitted ONLY when
    # the URL is this deployment's own media surface (origin + path shape);
    # allow_loopback=False (ingest) never gets the exemption.  Redirect hops
    # go through this same validation, so a public URL bouncing to an
    # arbitrary loopback target is refused here.
    exempt = bool(allow_loopback) and _media_origin_exempt(scheme, host, port, path)

    literal = False
    try:
        ip_address(host)
        literal = True  # nothing to resolve — no rebinding possible
    except ValueError:
        pass

    if literal or _proxy_configured():
        # Literal IP: the URL itself is the address (no name to rebind).
        # Proxy: egress DNS belongs to the proxy (pin skipped — the same
        # documented residual as the searxng port); the check-time
        # resolution is still classified below.
        if (
            not allowlisted
            and _INGEST_BLOCK_PRIVATE
            and not exempt
            and _host_is_private(host, allow_loopback=False)
        ):
            _raise_private_host_error(host, allow_loopback)
        return PinnedUrl(
            url=str(url).strip(),
            scheme=scheme,
            host=host,
            port=port,
            ip="",
            pinned_url=str(url).strip(),
            host_header="",
            sni_hostname="",
            pin_active=False,
        )

    # ONE resolution: classified AND pinned from the same address set.
    import socket

    try:
        infos = socket.getaddrinfo(host, port)
    except OSError as e:
        raise ValueError(f"URL host '{host}' could not be resolved ({e})") from e
    ips: list[str] = []
    for info in infos:
        addr = str(info[4][0] or "").strip(
            "[]"
        )  # typeshed: getaddrinfo sockaddr[0] is str|int; host component is always str
        if addr and addr not in ips:
            ips.append(addr)
    if not ips:
        raise ValueError(f"URL host '{host}' resolved to no address")

    if (
        not allowlisted
        and _INGEST_BLOCK_PRIVATE
        and not exempt
        and _addresses_private(ips, allow_loopback=False)
    ):
        _raise_private_host_error(host, allow_loopback)

    # Prefer an IPv4 answer when the host has both families: pods commonly
    # lack an IPv6 route, and the pin commits the fetch to ONE address (no
    # per-address fallback — falling back would re-open the rebinding window).
    ipv4 = next((a for a in ips if ":" not in a), "")
    ip = ipv4 or ips[0]

    host_for_url = f"[{ip}]" if ":" in ip else ip
    raw_netloc = parts.netloc
    userinfo, at, hostport = raw_netloc.rpartition("@")
    if hostport.startswith("["):
        closing = hostport.find("]")
        rest = hostport[closing + 1 :] if closing != -1 else ""
        new_hostport = f"{host_for_url}{rest}"
    else:
        _stem, colon, port_part = hostport.partition(":")
        new_hostport = host_for_url + colon + port_part
    new_netloc = (userinfo + at + new_hostport) if at else new_hostport
    pinned_url = urlunsplit((parts.scheme, new_netloc, parts.path, parts.query, parts.fragment))
    default_port = _DEFAULT_PORTS[scheme]
    host_header = host if port == default_port else f"{host}:{port}"
    sni = host if scheme == "https" else ""
    return PinnedUrl(
        url=str(url).strip(),
        scheme=scheme,
        host=host,
        port=port,
        ip=ip,
        pinned_url=pinned_url,
        host_header=host_header,
        sni_hostname=sni,
        pin_active=True,
    )


def _raise_private_host_error(host: str, allow_loopback: bool) -> None:
    """Raise the same ValueError the plain policy checks emit (message
    parity for callers/tests)."""
    if allow_loopback:
        raise ValueError(
            f"URL host '{host}' resolves to a private/internal address "
            f"(INGEST_BLOCK_PRIVATE_HOSTS=true; loopback is allowed only for this deployment's "
            f"own media surface — MEDIA_BASE_URL origin + /api/datasets/<name>/files/<path>; "
            f"add it to INGEST_ALLOW_HOSTS to permit)"
        )
    raise ValueError(f"URL host '{host}' resolves to a private/internal address (INGEST_BLOCK_PRIVATE_HOSTS=true)")
