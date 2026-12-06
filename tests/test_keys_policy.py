"""Guardrail policies on keys: validation, display, storage in both stores, resolving a Policy for a
request (failing closed), and migration 0004 on a scratch schema."""

from __future__ import annotations

import dataclasses

import pytest
from alembic import command
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from kindling import guardrails
from kindling.keys import (
    KEEP,
    MAX_REPLY_TOKENS,
    MAX_RULE_TEXT_CHARS,
    InvalidKeySettings,
    MemoryKeyStore,
    PolicyUnavailable,
    SqlKeyStore,
    clear_policy,
    create_key,
    resolve_policy,
    rotate_key,
    with_policy,
)
from kindling.store.auth_models import ApiKeyRow
from kindling.usage import SqlUsageLog, UsageEvent

from .pg import alembic_config, migrated_engine

pytestmark = pytest.mark.anyio

RULE = "You are a clinic's front desk. Never give medical advice."


async def new_key(keys=None):
    key, _ = await create_key(keys or MemoryKeyStore(), owner="clinic", name="whatsapp-dev")
    return key


async def test_a_new_key_has_no_policy():
    key = await new_key()
    assert not key.has_policy and resolve_policy(key) is None
    shown = key.public()
    assert (shown["guard_rule"], shown["guard_filter"], shown["max_reply_tokens"]) == (None, None, None)


async def test_setting_each_part():
    key = await new_key()
    full = with_policy(key, rule="clinic", filter="clinic", max_reply_tokens=400)
    assert (full.guard_rule_name, full.guard_rule_text, full.guard_filter, full.max_reply_tokens) == (
        "clinic",
        None,
        "clinic",
        400,
    )
    assert key.guard_rule_name is None  # the original is untouched
    # KEEP (the default) leaves a part alone, None clears it.
    assert with_policy(full, max_reply_tokens=None) == dataclasses.replace(full, max_reply_tokens=None)
    assert with_policy(full) == full
    # One safety rule per key: a name replaces text, text replaces a name.
    custom = with_policy(full, rule_text=f"  {RULE}\n")
    assert (custom.guard_rule_name, custom.guard_rule_text) == (None, RULE)  # stored stripped
    assert with_policy(custom, rule="clinic").guard_rule_text is None
    assert not clear_policy(full).has_policy


async def test_validation_names_what_exists():
    key = await new_key()
    with pytest.raises(InvalidKeySettings, match="unknown rule set 'medical'; Kindling ships: clinic"):
        with_policy(key, filter="medical")
    with pytest.raises(InvalidKeySettings, match="unknown safety rule 'nope'; Kindling ships: clinic"):
        with_policy(key, rule="nope")
    for bad in ("", "../rules/clinic", "CLINIC "):
        with pytest.raises(InvalidKeySettings):
            with_policy(key, filter=bad)
    with pytest.raises(InvalidKeySettings, match="not both"):
        with_policy(key, rule="clinic", rule_text=RULE)
    for bad_text in ("", "   \n", "x" * (MAX_RULE_TEXT_CHARS + 1), "a\x00b"):
        with pytest.raises(InvalidKeySettings):
            with_policy(key, rule_text=bad_text)
    assert with_policy(key, rule_text="x" * MAX_RULE_TEXT_CHARS).guard_rule_text == "x" * MAX_RULE_TEXT_CHARS
    for bad_cap in (0, -1, MAX_REPLY_TOKENS + 1, True, 1.5, "400"):
        with pytest.raises(InvalidKeySettings, match="max_reply_tokens"):
            with_policy(key, max_reply_tokens=bad_cap)
    assert with_policy(key, max_reply_tokens=MAX_REPLY_TOKENS).max_reply_tokens == MAX_REPLY_TOKENS
    assert repr(KEEP) == "KEEP"


async def test_display_never_shows_custom_text():
    key = await new_key()
    named = with_policy(key, rule="clinic", filter="clinic", max_reply_tokens=400).public()
    assert (named["guard_rule"], named["guard_filter"], named["max_reply_tokens"]) == ("clinic", "clinic", 400)
    custom = with_policy(key, rule_text="Be kind. " * 200).public()
    assert custom["guard_rule"] == "custom (1,799 characters)"
    assert "Be kind" not in str(custom) and "guard_rule_text" not in custom


async def test_resolving_a_policy():
    key = await new_key()
    policy = resolve_policy(with_policy(key, rule="clinic", filter="clinic", max_reply_tokens=400))
    assert policy is not None
    assert policy.rule_text == guardrails.load_rule("clinic") and policy.rule_text
    assert policy.filter is guardrails.load("clinic") and policy.max_reply_tokens == 400
    assert resolve_policy(with_policy(key, rule_text=RULE)) == guardrails.Policy(rule_text=RULE)
    only_cap = resolve_policy(with_policy(key, max_reply_tokens=50))
    assert only_cap == guardrails.Policy(max_reply_tokens=50)  # a policy, not None: the cap must apply


@pytest.mark.parametrize(
    "stored",
    [
        {"guard_filter": "removed-in-a-later-release"},
        {"guard_rule_name": "removed-in-a-later-release"},
        {"guard_rule_name": "clinic", "guard_rule_text": RULE},  # both: can't tell which was meant
        {"guard_rule_text": "   "},  # would silently send no rule
        {"max_reply_tokens": 0},  # would silently mean "no cap"
    ],
)
async def test_a_policy_that_cant_be_honoured_fails_closed(stored):
    key = dataclasses.replace(await new_key(), **stored)  # as if written by an older/newer release
    with pytest.raises(PolicyUnavailable):
        resolve_policy(key)


async def policy_round_trip(keys) -> None:
    key = await new_key(keys)
    named = with_policy(key, rule="clinic", filter="clinic", max_reply_tokens=400)
    await keys.save(named)
    assert await keys.get(key.id) == named
    assert (await keys.by_hash(key.hash)).guard_filter == "clinic"
    assert [k.guard_rule for k in await keys.list()] == ["clinic"]

    custom = with_policy(named, rule_text=RULE)
    await keys.save(custom)
    stored = await keys.get(key.id)
    assert (stored.guard_rule_name, stored.guard_rule_text, stored.guard_filter) == (None, RULE, "clinic")

    old, new, _ = await rotate_key(keys, stored)  # a rotated key keeps its guardrails
    assert (await keys.get(new.id)).guard_rule_text == RULE and (await keys.get(new.id)).max_reply_tokens == 400

    await keys.save(clear_policy(await keys.get(new.id)))
    assert not (await keys.get(new.id)).has_policy


async def test_policy_round_trip_in_memory():
    await policy_round_trip(MemoryKeyStore())


async def test_policy_round_trip_on_postgres(pg_schema):
    async with migrated_engine(*pg_schema) as engine:
        keys = SqlKeyStore(engine)
        await policy_round_trip(keys)
        # The database also refuses a key with both a rule name and rule text.
        key = await new_key(keys)
        with pytest.raises(IntegrityError, match="ck_api_keys_one_guard_rule"):
            await keys.save(dataclasses.replace(key, guard_rule_name="clinic", guard_rule_text=RULE))
        assert not (await keys.get(key.id)).has_policy


async def test_migration_0004_downgrades_and_upgrades_again(pg_schema):
    """On a scratch schema only: head -> downgrade -1 (0003) -> head, with a key and a usage row kept."""
    url, schema = pg_schema
    async with migrated_engine(url, schema) as engine:

        def columns(sync_connection, table: str) -> set[str]:
            rows = sync_connection.execute(
                text("SELECT column_name FROM information_schema.columns WHERE table_schema = :s AND table_name = :t"),
                {"s": schema, "t": table},
            )
            return {r[0] for r in rows}

        def migrate(sync_connection, target: str, down: bool = False) -> None:
            config = alembic_config()
            config.attributes["connection"] = sync_connection
            (command.downgrade if down else command.upgrade)(config, target)

        key = with_policy(await new_key(SqlKeyStore(engine)), rule="clinic", max_reply_tokens=400)
        await SqlKeyStore(engine).save(key)
        await SqlUsageLog(engine).add(UsageEvent("clinic", str(key.id), "whatsapp-dev", "/v1/messages", "fake", 3, 4))
        policy_columns = {"guard_rule_name", "guard_rule_text", "guard_filter", "max_reply_tokens"}

        async with engine.begin() as connection:
            assert policy_columns <= await connection.run_sync(columns, "api_keys")
            await connection.run_sync(migrate, "-1", True)
            assert await connection.run_sync(lambda c: c.scalar(text("SELECT version_num FROM alembic_version"))) == (
                "0003"
            )
            assert not policy_columns & await connection.run_sync(columns, "api_keys")
            assert "blocked_rule" not in await connection.run_sync(columns, "usage_events")
            # The rows survive the downgrade; only the new columns go.
            assert await connection.scalar(text("SELECT count(*) FROM api_keys")) == 1
            assert await connection.scalar(text("SELECT count(*) FROM usage_events")) == 1
            await connection.run_sync(migrate, "head")
            assert policy_columns <= await connection.run_sync(columns, "api_keys")
            assert "blocked_rule" in await connection.run_sync(columns, "usage_events")

        # After the round trip the old key reads back with no policy (NULL), as any existing key does.
        again = await SqlKeyStore(engine).get(key.id)
        assert again is not None and not again.has_policy
        assert ApiKeyRow.__table__.c.guard_rule_text.nullable  # spelled out, not inferred


async def test_custom_rule_text_stays_out_of_reprs():
    from kindling.api.deps import Principal

    key = with_policy(await new_key(), rule_text="SECRET-RULE-TEXT do not log", filter="clinic")
    assert "SECRET-RULE-TEXT" not in repr(key) and "guard_rule_text" not in repr(key)
    assert "guard_filter='clinic'" in repr(key)  # the rest is still there
    principal = Principal(owner="clinic", name="whatsapp-dev", policy=resolve_policy(key))
    assert "SECRET-RULE-TEXT" not in repr(principal)
