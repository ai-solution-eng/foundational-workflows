"""Tests for the consolidation gates: who may run it, how often, and what the
admin-only model override stores.

These pin the properties the security review flagged as untested: the daily
cooldown must actually be stamped for a NON-admin (it used to be stamped only
at apply, which is admin-only, so it throttled nobody), admins must be exempt,
and the consolidator API key must never come back out of the config store.
"""

from __future__ import annotations

import pytest

from multimodal_rag import memory_synthesis
from multimodal_rag.utils import access_store as acc
from multimodal_rag.utils import admin_registry as reg
from multimodal_rag.utils import clients_registry as cr
from multimodal_rag.utils import memory_consolidator_config as mcfg


@pytest.fixture()
def store(tmp_path, monkeypatch):
    monkeypatch.setenv(acc.STORE_ENV, "1")
    monkeypatch.setenv("DATA_PATH", str(tmp_path))
    monkeypatch.setenv(reg.ADMIN_FILE_ENABLED_ENV, "1")
    monkeypatch.delenv(acc.CONSOLIDATION_ALLOWED_ENV, raising=False)
    monkeypatch.delenv(acc.CONSOLIDATION_COOLDOWN_ENV, raising=False)
    return tmp_path


def _client(name: str = "alice"):
    return cr.Identity(kind="client", name=name, datasets=frozenset({"mem"}))


def _admin():
    return cr.Identity(kind="admin", name="admin", datasets=frozenset({"*"}))


# ---------------------------------------------------------------------------
# Who may consolidate
# ---------------------------------------------------------------------------


def test_consolidation_is_denied_by_default(store) -> None:
    assert acc.deployment_consolidation_allowed() is False
    assert acc.identity_may_consolidate(_client()) is False


def test_admin_may_always_consolidate(store) -> None:
    assert acc.identity_may_consolidate(_admin()) is True


def test_deployment_knob_grants_everyone(store, monkeypatch) -> None:
    monkeypatch.setenv(acc.CONSOLIDATION_ALLOWED_ENV, "1")
    assert acc.identity_may_consolidate(_client()) is True


def test_per_user_override_beats_the_deployment_default(store, monkeypatch) -> None:
    monkeypatch.setenv(acc.CONSOLIDATION_ALLOWED_ENV, "1")
    reg.set_client_flags("alice", allow_consolidation=False)
    assert acc.identity_may_consolidate(_client()) is False
    reg.set_client_flags("alice", allow_consolidation=True)
    assert acc.identity_may_consolidate(_client()) is True


def test_override_round_trips_and_clears(store) -> None:
    reg.set_client_flags("alice", allow_consolidation=True)
    assert reg.allow_consolidation_override("alice") is True
    # None alone means "leave untouched"; clearing needs the explicit signal.
    reg.set_client_flags("alice", allow_consolidation=None)
    assert reg.allow_consolidation_override("alice") is True
    reg.set_client_flags("alice", clear_allow_consolidation=True)
    assert reg.allow_consolidation_override("alice") is None


# ---------------------------------------------------------------------------
# The daily cooldown
# ---------------------------------------------------------------------------


def test_default_cooldown_is_one_day(store) -> None:
    assert acc.consolidation_cooldown_seconds() == 86_400


def test_stamping_starts_the_cooldown_for_a_user(store) -> None:
    user = _client()
    assert acc.consolidation_cooldown_remaining(user) == 0.0
    acc.stamp_consolidation_run(user)
    remaining = acc.consolidation_cooldown_remaining(user)
    assert remaining > 86_000
    assert acc.consolidation_last_run(user) is not None


def test_the_cooldown_expires(store, monkeypatch) -> None:
    monkeypatch.setenv(acc.CONSOLIDATION_COOLDOWN_ENV, "0")
    user = _client()
    acc.stamp_consolidation_run(user)
    assert acc.consolidation_cooldown_remaining(user) == 0.0


def test_cooldown_is_configurable(store, monkeypatch) -> None:
    monkeypatch.setenv(acc.CONSOLIDATION_COOLDOWN_ENV, "120")
    assert acc.consolidation_cooldown_seconds() == 120
    user = _client()
    acc.stamp_consolidation_run(user)
    assert 0 < acc.consolidation_cooldown_remaining(user) <= 120


def test_a_garbage_cooldown_falls_back_to_the_default(store, monkeypatch) -> None:
    monkeypatch.setenv(acc.CONSOLIDATION_COOLDOWN_ENV, "not-a-number")
    assert acc.consolidation_cooldown_seconds() == 86_400
    monkeypatch.setenv(acc.CONSOLIDATION_COOLDOWN_ENV, "-5")
    assert acc.consolidation_cooldown_seconds() == 86_400


def test_admins_are_exempt_from_the_cooldown(store) -> None:
    admin = _admin()
    acc.stamp_consolidation_run(admin)
    assert acc.consolidation_cooldown_remaining(admin) == 0.0


def test_each_identity_has_its_own_clock(store) -> None:
    acc.stamp_consolidation_run(_client("alice"))
    assert acc.consolidation_cooldown_remaining(_client("bob")) == 0.0


# ---------------------------------------------------------------------------
# The admin-only model override
# ---------------------------------------------------------------------------


def test_unconfigured_override_reports_not_configured(store) -> None:
    cfg = mcfg.read_config()
    assert cfg["configured"] is False and cfg["url"] is None and cfg["has_api_key"] is False


def test_override_never_returns_the_api_key(store) -> None:
    mcfg.write_config(url="https://llm.example/v1", api_key="sk-secret", model="strong-1")
    cfg = mcfg.read_config()
    assert cfg["configured"] is True
    assert cfg["has_api_key"] is True
    assert cfg["model"] == "strong-1"
    assert "api_key" not in cfg
    assert "sk-secret" not in str(cfg)


def test_resaving_a_url_keeps_the_stored_key(store) -> None:
    mcfg.write_config(url="https://a/v1", api_key="sk-secret")
    mcfg.write_config(url="https://b/v1")  # api_key omitted -> keep
    # Both are stored/read as roots: /v1 is appended by ChatModel, never stored.
    assert mcfg.read_config()["url"] == "https://b"
    assert mcfg.api_key() == "sk-secret"


def test_empty_key_clears_it(store) -> None:
    mcfg.write_config(url="https://a/v1", api_key="sk-secret")
    mcfg.write_config(url="https://a/v1", api_key="")
    assert mcfg.read_config()["has_api_key"] is False


def test_clearing_the_override_restores_the_deployment_model(store) -> None:
    mcfg.write_config(url="https://a/v1", api_key="sk-secret")
    cfg = mcfg.clear_config()
    assert cfg["configured"] is False


def test_a_key_without_a_url_is_not_configured(store) -> None:
    mcfg.write_config(url="", api_key="sk-secret")
    cfg = mcfg.read_config()
    assert cfg["configured"] is False
    assert cfg["has_api_key"] is True


# ---------------------------------------------------------------------------
# Split memories: never delete part of a group
# ---------------------------------------------------------------------------


class _DM:
    def __init__(self) -> None:
        self.deleted: list[str] = []

    def add_documents(self, dataset: str, documents: list[dict]) -> list[str]:
        return ["new-1"]

    def delete_documents(self, dataset: str, ids: list[str]) -> int:
        self.deleted.extend(ids)
        return len(ids)


def _card(ids: list[str]) -> dict:
    return memory_synthesis.build_merged_record(
        text="merged",
        project="p",
        merged_from_ids=ids,
        memory_ts="2026-12-01T00:00:00+00:00",
        pass_id="pass1",
    )


def test_a_partial_split_memory_is_not_deleted(store) -> None:
    dm = _DM()
    # chunks c1/c2/c3 are one memory; the card only names c1 and c2.
    groups = {"c1": ["c1", "c2", "c3"], "c2": ["c1", "c2", "c3"], "c3": ["c1", "c2", "c3"]}
    result = memory_synthesis.apply_synthesis(
        dm,
        "mem",
        additions=[_card(["c1", "c2"])],
        deletions=["c1", "c2"],
        dry_run=False,
        chunk_groups=groups,
    )
    assert dm.deleted == []
    assert sorted(result["skipped_partial_split"]) == ["c1", "c2"]


def test_a_whole_split_memory_is_deleted(store) -> None:
    dm = _DM()
    groups = {"c1": ["c1", "c2"], "c2": ["c1", "c2"]}
    result = memory_synthesis.apply_synthesis(
        dm,
        "mem",
        additions=[_card(["c1", "c2"])],
        deletions=["c1", "c2"],
        dry_run=False,
        chunk_groups=groups,
    )
    assert sorted(dm.deleted) == ["c1", "c2"]
    assert result["skipped_partial_split"] == []


# ---------------------------------------------------------------------------
# The model URL: /v1 is appended by ChatModel, so the stored form must be a root
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("http://h", "http://h"),
        ("http://h/", "http://h"),
        ("http://h/v1", "http://h"),
        ("http://h/v1/", "http://h"),
        ("http://h/v1/v1", "http://h"),
        ("http://h/api/v1", "http://h/api"),
        ("http://h/api", "http://h/api"),
        ("  http://h/v1  ", "http://h"),
        ("", ""),
    ],
)
def test_normalize_base_url_strips_v1(store, given, expected) -> None:
    assert mcfg.normalize_base_url(given) == expected


def test_saving_a_url_with_v1_stores_the_root(store) -> None:
    mcfg.write_config(url="http://llm.svc.cluster.local/v1", api_key="sk-x", model="deepseek")
    assert mcfg.read_config()["url"] == "http://llm.svc.cluster.local"


def test_a_hand_edited_v1_url_is_normalised_on_read(store) -> None:
    path = store / "access" / "memory-consolidator.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        '{"url": "http://llm.svc.cluster.local/v1", "api_key": "sk-x", "model": "m"}',
        encoding="utf-8",
    )
    assert mcfg.read_config()["url"] == "http://llm.svc.cluster.local"


def test_build_chat_model_uses_the_normalised_root(store) -> None:
    """The 404 was a double /v1; this is the path that actually built it."""
    mcfg.write_config(url="http://llm.svc.cluster.local/v1/", api_key="sk-x", model="deepseek-v4.1-flash-1017")
    model = mcfg.build_chat_model()
    assert model is not None
    assert model.url_remote == "http://llm.svc.cluster.local"
    # ChatModel appends /v1 itself; the final base must have exactly one.
    assert model.base_url == "http://llm.svc.cluster.local/v1"


def test_admin_can_clear_a_users_slot_by_name(store) -> None:
    user = _client("alice")
    acc.stamp_consolidation_run(user)
    assert acc.consolidation_cooldown_remaining(user) > 0
    assert acc.clear_consolidation_run("alice") is True
    assert acc.consolidation_cooldown_remaining(user) == 0.0


def test_clearing_an_unset_slot_reports_false(store) -> None:
    assert acc.clear_consolidation_run("nobody") is False


def test_clear_accepts_an_identity_object(store) -> None:
    user = _client("bob")
    acc.stamp_consolidation_run(user)
    assert acc.clear_consolidation_run(user) is True
    assert acc.consolidation_cooldown_remaining(user) == 0.0
