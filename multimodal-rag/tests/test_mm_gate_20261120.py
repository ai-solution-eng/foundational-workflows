"""P2-34 (audit 2026-11-20): tests for the vLLM 0.31 mm_processor_kwargs gate.

The gate is COMPLETE on every wire path but shipped with zero coverage, so a
refactor that re-added the field unconditionally would 400 every multimodal call
against vLLM >= 0.31 with nothing failing in CI.  These pin the four cases the
CHANGELOG promises.
"""

from __future__ import annotations

from typing import Any

import pytest

from multimodal_rag.utils.model_adapters import (
    _CLIENT_ENFORCED_MM_KEYS,
    _MM_KWARGS_ENV,
    _mm_processor_kwargs_payload,
)

FULL_KWARGS = {
    "min_pixels": 1024,
    "max_pixels": 1003520,
    "total_pixels": 2007040,
    "fps": 2,
    "max_frames": 8,
}


def _text_only() -> list[dict[str, Any]]:
    return [{"role": "user", "content": [{"type": "text", "text": "hello"}]}]


def _tier3_image() -> list[dict[str, Any]]:
    # A data: image is tier-3 / already normalized by this process.
    return [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}
    ]


def _remote_image() -> list[dict[str, Any]]:
    # The server fetches this itself, so its full budget must travel.
    return [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.test/a.png"}}]}
    ]


def test_gate_is_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """No flag -> the key is ABSENT from the body, not empty."""
    monkeypatch.delenv(_MM_KWARGS_ENV, raising=False)
    assert _mm_processor_kwargs_payload(FULL_KWARGS, _tier3_image()) == {}


@pytest.mark.parametrize("value", ["", "0", "false", "no", "off", "maybe"])
def test_falsy_flag_values_keep_the_field_off(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv(_MM_KWARGS_ENV, value)
    assert _mm_processor_kwargs_payload(FULL_KWARGS, _remote_image()) == {}


@pytest.mark.parametrize("value", ["1", "true", "TRUE", "yes", "on", " on "])
def test_truthy_flag_values_enable_the_field(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv(_MM_KWARGS_ENV, value)
    payload = _mm_processor_kwargs_payload(FULL_KWARGS, _remote_image())
    assert "mm_processor_kwargs" in payload, "the opt-in must put the field on the wire"
    assert payload["mm_processor_kwargs"] == FULL_KWARGS


def test_text_only_request_never_carries_the_field(monkeypatch: pytest.MonkeyPatch) -> None:
    """Processor kwargs cannot affect a request with no image/video part."""
    monkeypatch.setenv(_MM_KWARGS_ENV, "1")
    assert _mm_processor_kwargs_payload(FULL_KWARGS, _text_only()) == {}


def test_tier3_image_drops_the_client_enforced_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Media this process already normalized drops the keys it enforced itself."""
    monkeypatch.setenv(_MM_KWARGS_ENV, "1")
    payload = _mm_processor_kwargs_payload(FULL_KWARGS, _tier3_image())
    sent = payload["mm_processor_kwargs"]
    assert set(sent) & _CLIENT_ENFORCED_MM_KEYS == set()
    assert "min_pixels" in sent, "min_pixels survives: the client never upscales"


def test_remote_image_keeps_the_full_set(monkeypatch: pytest.MonkeyPatch) -> None:
    """The server fetches a remote image itself, so the whole budget travels."""
    monkeypatch.setenv(_MM_KWARGS_ENV, "1")
    payload = _mm_processor_kwargs_payload(FULL_KWARGS, _remote_image())
    assert payload["mm_processor_kwargs"] == FULL_KWARGS


def test_empty_configured_kwargs_yield_no_field(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(_MM_KWARGS_ENV, "1")
    assert _mm_processor_kwargs_payload({}, _remote_image()) == {}
    assert _mm_processor_kwargs_payload(None, _remote_image()) == {}


def test_tier3_reduction_can_empty_the_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    """If every configured key is client-enforced, nothing is sent at all."""
    monkeypatch.setenv(_MM_KWARGS_ENV, "1")
    only_enforced = {k: 1 for k in _CLIENT_ENFORCED_MM_KEYS}
    assert _mm_processor_kwargs_payload(only_enforced, _tier3_image()) == {}
