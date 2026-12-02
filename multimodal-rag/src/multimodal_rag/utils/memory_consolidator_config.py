"""Runtime override for the model that consolidates memories.

Deployment-level, NOT per user: an admin pastes a URL + API key (and
optionally a model id) from the Access page, and every consolidation run in
that deployment uses it.  The point is to let an operator point consolidation
at a stronger text model WITHOUT rebuilding the image or hand-editing a
ConfigMap, while the Qwen VLM stays where it is, captioning media.

Unset is the normal state and means "use whatever the RAG system already has"
(:attr:`MultiModalRAGSystem.llm`), so the feature works out of the box and the
override is purely additive.

Storage: ``{DATA_PATH}/access/memory-consolidator.json``, 0600, written
atomically (temp + replace) under a cross-process lock — the same posture as
the D17 clients overlay next to it, because the file holds a plaintext key.

**The key is write-only over the API.**  Reads report ``has_api_key`` and never
the value, matching how the D16 store reports ``has_password`` rather than a
saved selection password.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from multimodal_rag.utils import access_store as _base

CONFIG_FILE = "memory-consolidator.json"


def _path() -> Path:
    """The override file next to the D17 clients overlay."""
    return _base._store_dir().parent / "access" / CONFIG_FILE


def store_enabled() -> bool:
    """True when the admin file layer is enabled (same gate as the overlay)."""
    try:
        from multimodal_rag.utils import admin_registry

        return bool(admin_registry.admin_file_enabled())
    except Exception:
        return False


def _read_raw() -> dict[str, Any]:
    path = _path()
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}
    return doc if isinstance(doc, dict) else {}


def normalize_base_url(url: str) -> str:
    """Canonical root for a ChatModel URL: no trailing slash, no trailing /v1.

    ChatModel builds its OpenAI base_url as ``url_remote + "/v1"``
    (pcai_model_classes.base_url), so a stored URL that already ends in /v1
    makes it request ``/v1/v1/chat/completions`` and the endpoint answers 404.
    The chart never carries /v1 in models.*.url for exactly this reason; the
    paste-in field accepted one verbatim and cost two runs, so the suffix is
    now stripped wherever it appears -- on save AND on use, because the file
    can also be hand-edited.

    The rule callers should remember: store the prefix P such that
    ``P + "/v1/chat/completions"`` is the real endpoint.
    """
    text = str(url or "").strip().rstrip("/")
    while text.endswith("/v1"):
        text = text[: -len("/v1")].rstrip("/")
    return text


def read_config() -> dict[str, Any]:
    """The override as the UI may see it — never the key itself.

    ``configured`` is True only when a URL is present: a key with no URL is
    unusable, and reporting it as configured would show a green "set" badge
    for a setting that cannot work.
    """
    doc = _read_raw()
    url = normalize_base_url(doc.get("url") or "")
    model = str(doc.get("model") or "").strip()
    api_key = str(doc.get("api_key") or "")
    return {
        "configured": bool(url),
        "url": url or None,
        "model": model or None,
        "has_api_key": bool(api_key),
        "enabled": store_enabled(),
    }


def api_key() -> str | None:
    """The stored key for the CALLER (server-side only — never serialized to a client)."""
    value = str(_read_raw().get("api_key") or "")
    return value or None


def _write(doc: dict[str, Any]) -> None:
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with _base._cross_process_lock(path.with_suffix(".lock")):
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass  # some network FS refuse chmod — the file still works
        os.replace(tmp, path)


def write_config(*, url: str | None, api_key: str | None = None, model: str | None = None) -> dict[str, Any]:
    """Set the override.  ``api_key=None`` KEEPS the stored key.

    The None-means-keep convention matters for a paste-in form: re-saving a URL
    change must not wipe the key the operator already pasted, and there is no
    way to echo the key back to them.  Pass ``""`` to clear it explicitly.
    """
    doc = _read_raw()
    cleaned_url = normalize_base_url(url)
    if not cleaned_url:
        doc.pop("url", None)
    else:
        doc["url"] = cleaned_url
    if api_key is not None:
        if str(api_key).strip():
            doc["api_key"] = str(api_key).strip()
        else:
            doc.pop("api_key", None)
    if model is not None:
        if str(model).strip():
            doc["model"] = str(model).strip()
        else:
            doc.pop("model", None)
    _write(doc)
    return read_config()


def clear_config() -> dict[str, Any]:
    """Remove the override entirely — the RAG system's own model governs again."""
    path = _path()
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    return read_config()


def build_chat_model() -> Any | None:
    """Build a chat model from the stored override, or None when unset.

    This is the "copy-paste a URL + API key" half: the operator never edits an
    env var or rebuilds an image, and the Qwen VLM keeps its own role.  Returns
    None when no URL is stored, which is how the caller knows to fall back to
    the deployment's existing model.

    Text-only modalities are declared because this model is used for prose,
    never for captioning media — declaring the VLM modality set here would let
    a caller send images to a text endpoint.
    """
    cfg = read_config()
    if not cfg["configured"]:
        return None
    try:
        from multimodal_rag.utils.pcai_model_classes import ChatModel

        return ChatModel(
            model_name=cfg["model"] or None,
            url_remote=normalize_base_url(cfg["url"] or ""),
            api_key=api_key(),
            allowable_modalities=("text",),
        )
    except Exception:
        # A stored-but-unbuildable override must not take the page down; the
        # caller falls back to the deployment model and the UI shows the
        # override as configured-but-unusable via read_config().
        return None
