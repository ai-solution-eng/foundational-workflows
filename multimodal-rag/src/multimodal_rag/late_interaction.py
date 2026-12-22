"""Multi-vector late interaction (Feature D) — MaxSim machinery + honest gating.

Late interaction (ColBERT-style) keeps ONE embedding vector per TOKEN and
scores a query/document pair as

    maxsim(q, d) = (1 / |Q|) * sum_i max_j ( q_i . d_j )

where Q is the query's token matrix and D the document's.  Unlike a single
pooled vector this preserves term-level alignment, at the cost of storing
tokens_per_doc vectors per document instead of one.

Honesty constraint (wave contract, section 5): the deployment's configured
document embedder is a SINGLE-vector OpenAI-style endpoint and cannot produce
token embeddings.  Nothing in this module fakes token vectors from it — no
hashed-token projection, no splitting of a pooled vector into pseudo-tokens.
When no token-level embedder is configured, resolve_token_embedder returns
:class:'UnconfiguredTokenEmbedder' and every operation that needs token
matrices raises :class:'LateInteractionUnavailable' with a remediation
message.  Features built on top (the vector_store.py sidecar, the search
rerank) fail closed the same way: enabling late interaction without a token
embedder is an error, and a search on a late-enabled dataset with no embedder
degrades to the ordinary dense+BM25 result stamped metadata
['_late'] = "unavailable" — never silently wrong, never a crash.

Token embedder configuration
----------------------------

'resolve_token_embedder' accepts an explicit config dict and falls back to
the environment:

    RAG_TOKEN_EMBEDDER_URL        base URL of an OpenAI-style /embeddings
                                  endpoint that returns TOKEN-level matrices
                                  (list[list[float]] per input)
    RAG_TOKEN_EMBEDDER_MODEL      model name sent in the request body
    RAG_TOKEN_EMBEDDER_API_KEY    optional bearer token
    RAG_TOKEN_EMBEDDER_TIMEOUT_S  request timeout (default 10)

:class:'HttpTokenEmbedder' validates the response shape: an endpoint that
returns one pooled list[float] per input is a single-vector embedder and is
REFUSED (:class:'LateInteractionUnavailable'), never repurposed.  Token
vectors are L2-normalized client-side so maxsim scores are cosine-bounded.

Sidecar collection (Lead-approved design, 2026-11-10)
-----------------------------------------------------

A dataset's main collection is created by rag_system.py (not this module),
and adding a named vector to an EXISTING collection is not supported by this
qdrant-client/server combination — update_collection returns without error
but silently keeps the old schema (verified locally 2026-11-10).  The
late-interaction lane therefore lives in a SIDECAR collection
'<dataset>__late' with a single named multivector 'late' (COSINE +
MultiVectorConfig(comparator=MultiVectorComparator.MAX_SIM)).  Sidecar points
mirror main-collection point ids and carry {'doc_id': <main point id>}
payloads, so the search-side rerank can fetch candidate token matrices by id.

Storage cost
------------

STORAGE_MULTIPLIER_NOTE (and :func:'storage_multiplier') COMPUTE the
per-document cost of the token matrices from token counts and dimension —
the multiplier is arithmetic, not a constant to believe.
"""

import hashlib
import itertools
import json
import logging
import os
import threading
import urllib.error
import urllib.request
import weakref
from array import array
from collections import OrderedDict
from pathlib import Path
from typing import Any, Protocol

import numpy as np

logger = logging.getLogger(__name__)

#: Name of the multivector inside the sidecar collection.
LATE_VECTOR_NAME = "late"

# -- token-embedder configuration keys ---------------------------------------

# nosemgrep: AEGIS-SAST-015 — env-var NAME, not a credential
TOKEN_EMBEDDER_URL_ENV = "RAG_TOKEN_EMBEDDER_URL"  # env-var NAME (not a credential) # secret-scan:allow
# nosemgrep: AEGIS-SAST-015 — env-var NAME, not a credential
TOKEN_EMBEDDER_MODEL_ENV = "RAG_TOKEN_EMBEDDER_MODEL"
# nosemgrep: AEGIS-SAST-015 — env-var NAME, not a credential
TOKEN_EMBEDDER_API_KEY_ENV = "RAG_TOKEN_EMBEDDER_API_KEY"  # env-var NAME (not a credential) # secret-scan:allow
# nosemgrep: AEGIS-SAST-015 — env-var NAME, not a credential
TOKEN_EMBEDDER_TIMEOUT_ENV = "RAG_TOKEN_EMBEDDER_TIMEOUT_S"  # env-var NAME (not a credential) # secret-scan:allow

# -- ingest-side size caps (audit 2026-11-20, P1-7) ---------------------------

#: Env var capping TOKENS per stored document matrix.
# nosemgrep: AEGIS-SAST-015 — env-var NAME, not a credential
TOKEN_EMBEDDER_MAX_TOKENS_ENV = "RAG_LATE_MAX_TOKENS"  # env-var NAME (not a credential) # secret-scan:allow
#: Env var capping the BYTES of one token-embedder HTTP response.
TOKEN_EMBEDDER_RESPONSE_BYTES_ENV = (
    "RAG_LATE_EMBED_RESPONSE_BYTES_MAX"  # env-var NAME (not a credential) # secret-scan:allow
)

#: Env var bounding the in-process query token-matrix LRU (perf audit
#: 2026-12-21, M4).  0 disables the cache; blank/invalid falls back to default.
# nosemgrep: AEGIS-SAST-015 — env-var NAME, not a credential
QUERY_TOKEN_CACHE_ENTRIES_ENV = "RAG_LATE_QUERY_CACHE_ENTRIES"  # env-var NAME (not a credential) # secret-scan:allow
LATE_QUERY_CACHE_ENTRIES_DEFAULT = 256

#: Default tokens kept per document matrix.  512 tokens at the module-default
#: dim 4096 is 8 MiB per sidecar point; 2048 tokens is 32 MiB - at Qdrant's
#: default max_request_size_mb, so the request is rejected outright.
LATE_MAX_TOKENS_DEFAULT = 512

#: Default byte ceiling for one token-embedder response (64 MiB).  Bounds the
#: read; the ingest path additionally batches by bytes so a normal batch
#: stays far below it.
LATE_EMBED_RESPONSE_BYTES_MAX_DEFAULT = 64 * 1024 * 1024

_REMEDIATION = (
    "No token-level embedder is configured, so late interaction cannot run. "
    "Set RAG_TOKEN_EMBEDDER_URL (and RAG_TOKEN_EMBEDDER_MODEL, optionally "
    "RAG_TOKEN_EMBEDDER_API_KEY) to an embeddings endpoint that returns "
    "TOKEN-level matrices - list[list[float]] per input, one vector per token "
    "(a ColBERT / late-interaction serving endpoint). The configured document "
    "embedder is single-vector and cannot be substituted; token vectors are "
    "not faked from it."
)


class LateInteractionUnavailable(RuntimeError):
    """Raised when late interaction is requested but cannot be served.

    Callers catch this to DEGRADE honestly (stamp metadata
    ["_late"] = "unavailable" and return the dense+BM25 result) rather than
    to fake a late-interaction score.
    """


def late_max_tokens() -> int:
    """Tokens kept per document matrix (RAG_LATE_MAX_TOKENS, default 512).

    A blank, unparseable or non-positive value falls back to the default -
    a bad env var must not remove the bound that keeps one 2048-token chunk
    from becoming a 32 MiB sidecar point (P1-7).
    """
    raw = (os.environ.get(TOKEN_EMBEDDER_MAX_TOKENS_ENV) or "").strip()
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return LATE_MAX_TOKENS_DEFAULT
    return value if value > 0 else LATE_MAX_TOKENS_DEFAULT


def embed_response_bytes_max() -> int:
    """Byte ceiling for one token-embedder response (RAG_LATE_EMBED_RESPONSE_BYTES_MAX)."""
    raw = (os.environ.get(TOKEN_EMBEDDER_RESPONSE_BYTES_ENV) or "").strip()
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return LATE_EMBED_RESPONSE_BYTES_MAX_DEFAULT
    return value if value > 0 else LATE_EMBED_RESPONSE_BYTES_MAX_DEFAULT


def cap_token_matrix(
    matrix: list[list[float]],
    max_tokens: int | None = None,
) -> list[list[float]]:
    """Truncate a token matrix to at most ``max_tokens`` rows (P1-7 ingest cap).

    The sidecar stores tokens x dim floats per document, so an unbounded
    token count is an unbounded point: 2048 tokens at dim 4096 is 32 MiB,
    larger than Qdrant's default request limit.  Truncating to a PREFIX is
    the cheap, deterministic bound (the first tokens of a chunk carry its
    head terms); it never invents or reorders tokens, and a matrix already
    within the cap is returned unchanged (same list identity).
    """
    limit = late_max_tokens() if max_tokens is None else int(max_tokens)
    if limit <= 0 or len(matrix) <= limit:
        return matrix
    return matrix[:limit]


def _read_bounded(response: Any, limit: int) -> bytes:
    """Read an HTTP response body in chunks, refusing more than *limit* bytes.

    Unbounded ``response.read()`` sized the process heap by whatever the
    endpoint sent - a 32-text batch of 2048-token x 4096-dim matrices is a
    2.5 GiB body (audit 2026-11-20, P1-7).  Chunked reading bounds that and
    turns an oversized body into an honest LateInteractionUnavailable
    instead of an OOM kill.
    """
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = response.read(64 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            raise LateInteractionUnavailable(
                f"token-embedder response exceeded {limit} bytes; lower "
                f"{TOKEN_EMBEDDER_MAX_TOKENS_ENV} / the ingest batch size, or raise "
                f"{TOKEN_EMBEDDER_RESPONSE_BYTES_ENV}"
            )
        chunks.append(chunk)
    return b"".join(chunks)


class TokenEmbedder(Protocol):
    """Protocol for an endpoint that embeds text into TOKEN matrices.

    'embed_tokens(texts)' returns one matrix per input text: a list of token
    vectors, each a list[float].  Token counts may differ between texts
    (late interaction is ragged by nature); all token vectors of one text
    must share the same dimension.  Implementations should return unit-norm
    token vectors so maxsim scores are cosine-bounded.
    """

    def embed_tokens(self, texts: list[str]) -> list[list[list[float]]]: ...


class UnconfiguredTokenEmbedder:
    """Sentinel implementing :class:'TokenEmbedder' by FAILING CLOSED.

    Every call raises :class:'LateInteractionUnavailable' with the remediation
    message - nothing is scored, nothing is faked.
    """

    def embed_tokens(self, texts: list[str]) -> list[list[list[float]]]:
        raise LateInteractionUnavailable(_REMEDIATION)


class HttpTokenEmbedder:
    """Token embedder backed by an OpenAI-style 'POST {base_url}/embeddings'.

    The endpoint MUST return token-level matrices (data[i].embedding is a
    list[list[float]]).  A response whose embeddings are flat list[float]
    vectors is a single-vector embedder and is REFUSED with
    :class:'LateInteractionUnavailable' - a pooled vector cannot be turned
    into token vectors without inventing data, which this module does not do.
    """

    def __init__(
        self,
        base_url: str,
        model: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 10.0,
    ):
        base_url = str(base_url or "").strip()
        if not base_url:
            raise ValueError("HttpTokenEmbedder requires a non-empty base_url")
        if not base_url.startswith(("http://", "https://")):
            raise ValueError(f"HttpTokenEmbedder base_url must be http(s), got {base_url!r}")
        self.base_url = base_url.rstrip("/")
        self.model = (model or "").strip() or None
        self.api_key = (api_key or "").strip() or None
        self.timeout_s = max(0.1, float(timeout_s))

    def label(self) -> str:
        return f"{self.model or 'unspecified-model'}@{self.base_url}"

    def embed_tokens(self, texts: list[str]) -> list[list[list[float]]]:
        texts = [str(t) for t in texts]
        if not texts:
            return []
        body = json.dumps({"model": self.model, "input": texts}).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            f"{self.base_url}/embeddings",
            data=body,
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                # Chunked, byte-capped read: the response is tokens x dim floats
                # per text, so an unbounded read sizes the heap by whatever the
                # endpoint sends (P1-7).
                payload = json.loads(_read_bounded(response, embed_response_bytes_max()).decode("utf-8"))
        except LateInteractionUnavailable:
            raise
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", "replace")[:200]
            except Exception:  # pragma: no cover - body already consumed
                pass
            raise LateInteractionUnavailable(
                f"token-embedder endpoint {self.base_url}/embeddings returned HTTP {exc.code}: {detail}"
            ) from exc
        except Exception as exc:
            raise LateInteractionUnavailable(
                f"token-embedder endpoint {self.base_url}/embeddings failed: {type(exc).__name__}: {exc}"
            ) from exc

        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, list) or len(data) != len(texts):
            got = len(data) if isinstance(data, list) else type(data).__name__
            raise LateInteractionUnavailable(
                f"token-embedder endpoint {self.base_url}/embeddings returned "
                f"{got} entries for {len(texts)} input(s); refusing to guess "
                "the alignment"
            )
        # Honour the documented 'index' field when present (OpenAI shape);
        # otherwise the response order is taken as-is.
        if all(isinstance(item, dict) and isinstance(item.get("index"), int) for item in data):
            data = sorted(data, key=lambda item: item["index"])

        return [self._token_matrix(item) for item in data]

    def _token_matrix(self, item: Any) -> list[list[float]]:
        embedding = item.get("embedding") if isinstance(item, dict) else None
        if not isinstance(embedding, list):
            raise LateInteractionUnavailable(
                f"token-embedder endpoint {self.base_url}/embeddings returned "
                f"{type(embedding).__name__} where a token matrix was expected"
            )
        if not embedding:
            # A text with zero tokens scores -inf in maxsim (ranks last); the
            # shape is legal, so pass it through rather than inventing rows.
            return []
        first = embedding[0]
        if not isinstance(first, list):
            # A pooled single vector: the endpoint is NOT token-level.  Fail
            # closed - this is the honesty constraint of the whole feature.
            raise LateInteractionUnavailable(
                f"embeddings endpoint {self.base_url}/embeddings returned a "
                f"single pooled vector per input (list[float], dim "
                f"{len(embedding)}); late interaction requires TOKEN-level "
                "matrices (list[list[float]]). Point RAG_TOKEN_EMBEDDER_URL at "
                "a late-interaction/ColBERT-style endpoint - the configured "
                "document embedder cannot be substituted and token vectors "
                "will not be faked from pooled vectors."
            )
        dim = len(first)
        matrix: list[list[float]] = []
        for row in embedding:
            if not isinstance(row, list) or len(row) != dim:
                raise LateInteractionUnavailable(
                    f"token-embedder endpoint {self.base_url}/embeddings "
                    "returned a ragged token matrix (token vectors of differing "
                    "length); late interaction requires a shared dimension "
                    "per text"
                )
            matrix.append(_l2_normalized([float(v) for v in row]))
        return matrix


def _l2_normalized(vec: list[float]) -> list[float]:
    """*vec* scaled to unit L2 norm; a zero vector is returned unchanged."""
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if not np.isfinite(norm) or norm == 0.0:
        return [0.0] * len(vec)
    scaled = arr / np.float32(norm)
    return [float(v) for v in scaled]


def resolve_token_embedder(config: dict[str, Any] | None = None) -> TokenEmbedder:
    """Resolve a :class:'TokenEmbedder' from *config* or the environment.

    *config* keys (each falling back to the matching env var when absent):
    'url', 'model', 'api_key', 'timeout_s'.  When no URL is configured the
    returned embedder is :class:'UnconfiguredTokenEmbedder' - the honest
    sentinel: the deployment's document embedder is single-vector and is
    never used to fake token embeddings.
    """
    cfg = dict(config or {})

    def _pick(key: str, env: str) -> str:
        value = cfg.get(key)
        if value is None or str(value).strip() == "":
            value = os.environ.get(env)
        return str(value or "").strip()

    url = _pick("url", TOKEN_EMBEDDER_URL_ENV)
    if not url:
        return UnconfiguredTokenEmbedder()
    raw_timeout = _pick("timeout_s", TOKEN_EMBEDDER_TIMEOUT_ENV)
    try:
        timeout_s = float(raw_timeout or 10.0)
    except ValueError as exc:
        raise ValueError(f"{TOKEN_EMBEDDER_TIMEOUT_ENV} must be a number, got {raw_timeout!r}") from exc
    return HttpTokenEmbedder(
        url,
        model=_pick("model", TOKEN_EMBEDDER_MODEL_ENV) or None,
        api_key=_pick("api_key", TOKEN_EMBEDDER_API_KEY_ENV) or None,
        timeout_s=timeout_s,
    )


def embedder_label(embedder: TokenEmbedder) -> str:
    """Human-readable identity of *embedder* for the persisted feature block."""
    label = getattr(embedder, "label", None)
    if callable(label):
        return str(label())
    return type(embedder).__name__


# -- Query token-embedding cache (perf audit 2026-12-21, M4) -------------------
#
# Before this cache every late-interaction rerank re-embedded the query text
# synchronously: the same repeated query (agent retries, probes across turns,
# several sessions asking the same thing of one shared dataset) paid a full
# token-embedder HTTP round trip every time.  Keyed on the token-embedder
# IDENTITY (model@endpoint for HttpTokenEmbedder; class + per-instance token
# for unlabelled embedders so two distinct instances of one class can never
# collide) plus sha256(query text): a model/endpoint change cannot serve a
# stale matrix.  Matrices are packed as array("f") (+ shape) like the
# query-vector caches in embed_batcher.py / mcp_server.py: a 32 x 4096 matrix
# is ~512 KiB at rest instead of ~4 MiB as boxed Python floats.
#
# Bounded LRU via OrderedDict; RAG_LATE_QUERY_CACHE_ENTRIES (default 256; 0
# disables).  Failures are NEVER cached and propagate unchanged, so callers
# keep their existing fail-open-to-dense handling.

_QUERY_TOKEN_CACHE_LOCK = threading.Lock()
# (embedder_identity, sha256(text)) -> (rows, dim, flat array("f"))
_QUERY_TOKEN_CACHE: "OrderedDict[tuple[str, str], tuple[int, int, array]]" = OrderedDict()
# Unlabelled embedders get a stable per-instance token; WeakKeyDictionary so a
# garbage-collected instance never pins a key or a cache entry.
_EMBEDDER_INSTANCE_TOKENS: "weakref.WeakKeyDictionary[Any, int]" = weakref.WeakKeyDictionary()
_EMBEDDER_INSTANCE_COUNTER = itertools.count(1)


def query_token_cache_max() -> int:
    """Max cached query token matrices (``RAG_LATE_QUERY_CACHE_ENTRIES``).

    Default 256.  ``0`` disables the cache; a blank, unparseable or negative
    value falls back to the default rather than breaking late interaction.
    """
    raw = (os.environ.get(QUERY_TOKEN_CACHE_ENTRIES_ENV) or "").strip()
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return LATE_QUERY_CACHE_ENTRIES_DEFAULT
    return value if value >= 0 else LATE_QUERY_CACHE_ENTRIES_DEFAULT


def _embedder_cache_identity(embedder: TokenEmbedder) -> str:
    """Stable cache identity for *embedder*: model@endpoint, else class+instance.

    HttpTokenEmbedder.label() is "model@endpoint" and is identical across the
    per-query resolve_token_embedder() instances, which is what lets the cache
    hit at all in production.  An embedder without a label gets a per-instance
    token so two instances of the same class (test fakes, custom adapters)
    cannot serve each other staler matrices.
    """
    label = getattr(embedder, "label", None)
    if callable(label):
        try:
            text = str(label())
        except Exception:
            text = ""
        if text:
            return text
    try:
        with _QUERY_TOKEN_CACHE_LOCK:
            token = _EMBEDDER_INSTANCE_TOKENS.get(embedder)
            if token is None:
                token = next(_EMBEDDER_INSTANCE_COUNTER)
                _EMBEDDER_INSTANCE_TOKENS[embedder] = token
        return f"{type(embedder).__module__}.{type(embedder).__qualname__}#{token}"
    except TypeError:  # unhashable / not weak-referenceable: identity by type only
        return f"{type(embedder).__module__}.{type(embedder).__qualname__}"


def _query_token_cache_key(embedder: TokenEmbedder, text: str) -> tuple[str, str]:
    return (_embedder_cache_identity(embedder), hashlib.sha256(text.encode("utf-8")).hexdigest())


def _pack_token_matrix(matrix: list[list[float]]) -> tuple[int, int, array]:
    rows = len(matrix)
    dim = len(matrix[0]) if rows else 0
    flat = array("f")
    for row in matrix:
        flat.extend(float(v) for v in row)
    return rows, dim, flat


def _unpack_token_matrix(entry: tuple[int, int, array]) -> list[list[float]]:
    rows, dim, flat = entry
    if rows == 0:
        return []
    return [list(flat[row * dim : (row + 1) * dim]) for row in range(rows)]


def clear_query_token_cache() -> None:
    """Drop every cached query token matrix (tests / embedder hot-reload)."""
    with _QUERY_TOKEN_CACHE_LOCK:
        _QUERY_TOKEN_CACHE.clear()
        _EMBEDDER_INSTANCE_TOKENS.clear()


def embed_query_tokens(embedder: TokenEmbedder, texts: list[str]) -> list[list[list[float]]]:
    """Token matrices for QUERY *texts*, served from a bounded in-process LRU.

    Same contract as ``embedder.embed_tokens(texts)``: one matrix per input,
    in input order.  Cache HITS are answered from memory; only the MISSES reach
    the embedder, in ONE batched call.  A failure from the embedder is never
    cached and propagates unchanged (callers fail open to their dense+BM25
    result).  An empty matrix is a legal answer and is cached as such.
    """
    if not texts:
        return []
    normalized = [str(text) for text in texts]
    max_entries = query_token_cache_max()
    results: list[list[list[float]] | None] = [None] * len(normalized)
    missing_positions: list[int] = []
    missing_texts: list[str] = []
    missing_keys: list[tuple[str, str]] = []
    for index, text in enumerate(normalized):
        key = _query_token_cache_key(embedder, text)
        hit: tuple[int, int, array] | None = None
        if max_entries > 0:
            with _QUERY_TOKEN_CACHE_LOCK:
                hit = _QUERY_TOKEN_CACHE.get(key)
                if hit is not None:
                    _QUERY_TOKEN_CACHE.move_to_end(key)
        if hit is not None:
            results[index] = _unpack_token_matrix(hit)
        else:
            missing_positions.append(index)
            missing_texts.append(text)
            missing_keys.append(key)
    if missing_positions:
        fresh = list(embedder.embed_tokens(missing_texts))
        if len(fresh) != len(missing_positions):
            raise LateInteractionUnavailable(
                f"token embedder returned {len(fresh)} matrices for {len(missing_positions)} queried text(s)"
            )
        for index, key, raw_matrix in zip(missing_positions, missing_keys, fresh):
            matrix = [[float(v) for v in row] for row in raw_matrix]
            results[index] = matrix
            if max_entries > 0:
                packed = _pack_token_matrix(matrix)
                with _QUERY_TOKEN_CACHE_LOCK:
                    _QUERY_TOKEN_CACHE[key] = packed
                    _QUERY_TOKEN_CACHE.move_to_end(key)
                    while len(_QUERY_TOKEN_CACHE) > max_entries:
                        _QUERY_TOKEN_CACHE.popitem(last=False)
    return results  # type: ignore[return-value]


# -- MaxSim -------------------------------------------------------------------


def maxsim(query_tokens: list[list[float]], doc_tokens: list[list[float]]) -> float:
    """ColBERT MaxSim between one query token matrix and one document matrix.

    score = (1/|Q|) * sum_i max_j (q_i . d_j) over plain dot products, so
    callers passing unit-norm token vectors get a score in [-1, 1].  The
    score is the MEAN over query tokens; Qdrant's server-side MAX_SIM reports
    the SUM - same ordering for a fixed query, different magnitude.

    Conventions: an empty query scores 0.0 (nothing to satisfy); a document
    with no tokens scores -inf (unscoreable - ranks last, never NaN).  Raises
    ValueError when query and document token dimensions differ (a dimension
    mismatch is a configuration error, not a low score).
    """
    if not query_tokens:
        return 0.0
    if not doc_tokens:
        return float("-inf")
    q = np.asarray(query_tokens, dtype=np.float32)
    d = np.asarray(doc_tokens, dtype=np.float32)
    if q.ndim != 2 or d.ndim != 2:
        raise ValueError(f"maxsim expects 2-D token matrices, got query {q.shape} / document {d.shape}")
    if q.shape[1] != d.shape[1]:
        raise ValueError(
            f"token dimension mismatch: query tokens are {q.shape[1]}-dim, document tokens are {d.shape[1]}-dim"
        )
    # (n_query, n_doc) dot products; max per query token, mean over query.
    sims = q @ d.T
    return float(sims.max(axis=1).sum() / q.shape[0])


def score_documents(
    query_tokens: list[list[float]],
    docs_tokens: list[list[list[float]]],
) -> list[float]:
    """MaxSim of *query_tokens* against each document matrix, input order kept."""
    return [maxsim(query_tokens, doc_tokens) for doc_tokens in docs_tokens]


# -- Sidecar collection schema -------------------------------------------------


def sidecar_collection_name(main_collection: str) -> str:
    """Sidecar collection carrying the 'late' multivector for *main_collection*.

    Idempotent under repetition: a name that already ends in '__late' maps to
    itself, so sidecar-name derivation can never stack the suffix.
    """
    name = str(main_collection)
    if name.endswith("__late"):
        return name
    return name + "__late"


def build_late_vector_params(dim: int) -> Any:
    """VectorParams for the sidecar's named 'late' multivector.

    COSINE + MultiVectorConfig(comparator=MultiVectorComparator.MAX_SIM).
    Built lazily so importing this module never requires qdrant_client.
    """
    dim = int(dim)
    if dim < 1:
        raise ValueError(f"token_dim must be a positive integer, got {dim}")
    from qdrant_client.models import (
        Distance,
        MultiVectorComparator,
        MultiVectorConfig,
        VectorParams,
    )

    return VectorParams(
        size=dim,
        distance=Distance.COSINE,
        multivector_config=MultiVectorConfig(comparator=MultiVectorComparator.MAX_SIM),
    )


def _sidecar_late_params(client: Any, sidecar: str) -> tuple[Any | None, Any | None]:
    """(late vector params, raw error) for *sidecar*; (None, None) when absent."""
    try:
        collection = client.get_collection(sidecar)
    except Exception as exc:  # absent (or unreachable) - caller distinguishes
        return None, exc
    params = getattr(getattr(collection, "config", None), "params", None)
    vectors = getattr(params, "vectors", None)
    late_params = vectors.get(LATE_VECTOR_NAME) if isinstance(vectors, dict) else None
    return late_params, None


def ensure_late_sidecar(client: Any, main_collection: str, dim: int) -> str:
    """Create the '<main>__late' sidecar if absent; validate it if present.

    Idempotent.  Returns the sidecar name.  Raises
    :class:'LateInteractionUnavailable' when a sidecar exists with an
    incompatible shape (missing 'late' vector, different token dimension):
    an existing-but-wrong sidecar must never be silently reused - its stored
    matrices would mis-score every rerank.
    """
    name = sidecar_collection_name(main_collection)
    params = build_late_vector_params(dim)
    late_params, probe_error = _sidecar_late_params(client, name)
    if probe_error is not None:
        # Absent (or unreachable): create fresh.  A create racing another
        # creator surfaces as the backend's own "already exists" error.
        client.create_collection(name, vectors_config={LATE_VECTOR_NAME: params})
        return name
    if late_params is None:
        # PRESENT but without the late vector - never re-create over it
        # (that would silently destroy an existing sidecar's data shape).
        raise LateInteractionUnavailable(
            f"sidecar collection '{name}' exists but has no '{LATE_VECTOR_NAME}' "
            "named vector; delete the collection and re-enable late interaction"
        )
    stored_dim = getattr(late_params, "size", None)
    if stored_dim is not None and int(stored_dim) != int(dim):
        raise LateInteractionUnavailable(
            f"sidecar collection '{name}' was built with token dim {stored_dim}, "
            f"but token_dim={dim} was requested; the stored matrices would "
            "mis-score every rerank. Delete the sidecar collection and "
            "re-ingest the dataset."
        )
    return name


def late_sidecar_dim(client: Any, main_collection: str) -> int | None:
    """The sidecar's stored token dimension, or None when absent/unknown."""
    late_params, _probe_error = _sidecar_late_params(client, sidecar_collection_name(main_collection))
    size = getattr(late_params, "size", None)
    return int(size) if size is not None else None


def delete_late_sidecar(client: Any, main_collection: str) -> bool:
    """Delete the sidecar collection.  True when it existed, False when absent."""
    name = sidecar_collection_name(main_collection)
    try:
        client.get_collection(name)
    except Exception:
        return False
    client.delete_collection(name)
    return True


def delete_late_sidecar_points(
    client: Any,
    main_collection: str,
    point_ids: list[str],
    *,
    probe: bool = True,
) -> bool:
    """Remove *point_ids* from the sidecar (mirrors main-collection deletes).

    Best-effort by contract: an absent sidecar is a no-op; transport errors
    propagate so callers can decide whether to log or fail.

    Returns True when the sidecar existed AND the delete was issued, False when
    no sidecar was found (or *point_ids* was empty).  *probe* defaults to True
    (one ``get_collection`` check per call); a caller sweeping many batches --
    the STM reaper -- probes ONCE on its first call and passes ``probe=False``
    for the rest, so an absent sidecar is never re-probed (perf audit
    2026-12-21, M1).  With ``probe=False`` the collection is assumed to exist:
    a missing one raises, which the caller records as a soft note.
    """
    if not point_ids:
        return False
    from qdrant_client.models import PointIdsList

    name = sidecar_collection_name(main_collection)
    if probe:
        try:
            client.get_collection(name)
        except Exception:
            return False
    client.delete(name, points_selector=PointIdsList(points=list(point_ids)))
    return True


# -- Per-dataset state file ----------------------------------------------------

#: Retrieval-plane enablement marker.  The dataset meta's
#: 'features.late_interaction' block (written by the set_late_interaction
#: surfaces via DatasetManager.update_dataset) is the operator-facing record;
#: this small JSON file in the dataset directory is what the retrieval plane
#: (vector_store.py) probes per search, so the retrieval layer never has to
#: parse dataset meta.json.  The set-late-interaction surfaces keep the two in
#: sync; the file is authoritative for search.
LATE_STATE_FILENAME = ".late_interaction.json"


def late_state_path(dataset_dir: str | Path) -> Path:
    return Path(dataset_dir) / LATE_STATE_FILENAME


def read_late_state(dataset_dir: str | Path) -> dict[str, Any]:
    """Read the late-interaction state file, or {} when absent/unreadable.

    A corrupt or wrong-shaped file disables late interaction for the dataset
    (fail closed) rather than raising into the search path.
    """
    try:
        with open(late_state_path(dataset_dir), encoding="utf-8") as handle:
            payload = json.load(handle)
    except Exception:
        return {}
    if not isinstance(payload, dict):
        return {}
    return payload


def write_late_state(dataset_dir: str | Path, payload: dict[str, Any] | None) -> None:
    """Write (or, with None, remove) the late-interaction state file."""
    path = late_state_path(dataset_dir)
    if payload is None:
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


# -- Storage multiplier (COMPUTED, never asserted) ------------------------------


def storage_bytes_dense(dim: int, dtype_bytes: int = 4) -> int:
    """Bytes for the ONE pooled dense vector of a document (no quantization)."""
    return int(dim) * int(dtype_bytes)


def storage_bytes_late(tokens_per_doc: int, dim: int, dtype_bytes: int = 4) -> int:
    """Bytes for ONE document's token matrix (tokens x dim, no quantization)."""
    return int(tokens_per_doc) * int(dim) * int(dtype_bytes)


def storage_multiplier(tokens_per_doc: int, dim: int, dtype_bytes: int = 4) -> float:
    """late-bytes / dense-bytes for one document = tokens_per_doc (equal dtype)."""
    dense = storage_bytes_dense(dim, dtype_bytes)
    if dense == 0:
        raise ValueError("dim * dtype_bytes must be non-zero to form a ratio")
    return storage_bytes_late(tokens_per_doc, dim, dtype_bytes) / dense


def storage_note(tokens_per_doc: int = 512, dim: int = 4096, dtype_bytes: int = 4) -> str:
    """The storage arithmetic for one document, COMPUTED from its inputs."""
    dense = storage_bytes_dense(dim, dtype_bytes)
    late = storage_bytes_late(tokens_per_doc, dim, dtype_bytes)
    ratio = storage_multiplier(tokens_per_doc, dim, dtype_bytes)
    return (
        f"Late-interaction storage is COMPUTED, not asserted: one document "
        f"holding {tokens_per_doc} tokens at dim {dim} stores "
        f"{tokens_per_doc} x {dim} x {dtype_bytes} B = {late:,} B "
        f"({late / 1024 / 1024:.1f} MiB) of token matrix, versus "
        f"{dim} x {dtype_bytes} B = {dense:,} B ({dense / 1024:.1f} KiB) for "
        f"the single pooled dense vector - a multiplier of {tokens_per_doc} x "
        f"{dim} x {dtype_bytes} / ({dim} x {dtype_bytes}) = {ratio:.1f}x per "
        f"document. At equal dtype the multiplier equals the token count, so "
        f"it tracks the chunker: the wave contract's ~205x corresponds to "
        f"~205-token chunks, a 2048-token chunk costs 2048x. Assumptions: "
        f"float32 storage, no quantization/compression on the multivector "
        f"lane, tokens counted per stored chunk (the retrieval unit), sidecar "
        f"overhead (point ids, payload) not included."
    )


#: The contract's note - generated by :func:'storage_note' from arithmetic for
#: the representative document (512 tokens at dim 4096), not a hand-written 205x.
STORAGE_MULTIPLIER_NOTE: str = storage_note()
