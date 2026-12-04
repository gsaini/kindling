"""Usage metering: what /api/chat records, that recording never breaks a request, and the SQL log."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from kindling.keys import service_for
from kindling.llm import FakeModel, Turn
from kindling.store import MemoryStore
from kindling.usage import MemoryUsageLog, Recorder, SqlUsageLog, UsageEvent

from .conftest import ADMIN, read_events
from .pg import migrated_engine

HELLO = {"messages": [{"role": "user", "content": "hello"}]}


def test_chat_records_usage_for_the_key(make_client):
    store = MemoryStore()
    client = make_client(FakeModel(Turn(content="hi")), store=store)
    key = client.post("/api/admin/keys", headers=ADMIN, json={"owner": "gopal", "name": "hearth"}).json()
    assert read_events(client.post("/api/chat", headers={"x-api-key": key["key"]}, json=HELLO))[-1]["type"] == "done"
    [event] = service_for(store).usage_log.events
    assert (event.owner, event.key_id, event.key_name, event.endpoint, event.model) == (
        "gopal",
        key["id"],
        "hearth",
        "/api/chat",
        "fake",
    )
    assert (event.prompt_tokens, event.output_tokens, event.status) == (10, 5, "ok") and event.wall_seconds >= 0


def test_failed_chat_is_recorded_as_an_error(make_client):
    store = MemoryStore()
    client = make_client(FakeModel(), store=store)  # no scripted turns: the model call fails
    events = read_events(client.post("/api/chat", headers=ADMIN, json=HELLO))
    assert events[-1]["type"] == "error"
    [event] = service_for(store).usage_log.events
    assert (event.key_name, event.key_id, event.status) == ("bootstrap", None, "error")


class BrokenLog(MemoryUsageLog):
    async def add(self, event: UsageEvent) -> None:
        raise ConnectionError("database went away")


@pytest.mark.anyio
async def test_recording_never_raises(caplog):
    def explode(event):
        raise RuntimeError("bug")

    await Recorder(BrokenLog(), on_record=explode).record(UsageEvent("o", None, "n", "/api/chat", "fake"))
    assert "couldn't save" in caplog.text


def test_a_broken_usage_log_does_not_break_chat(make_client):
    store = MemoryStore()
    service_for(store).recorder.log = BrokenLog()
    client = make_client(FakeModel(Turn(content="hi")), store=store)
    assert read_events(client.post("/api/chat", headers=ADMIN, json=HELLO))[-1]["type"] == "done"


@pytest.mark.anyio
async def test_sql_usage_summary(pg_schema):
    async with migrated_engine(*pg_schema) as engine:
        log = SqlUsageLog(engine)
        key_a, key_b = "11111111-1111-1111-1111-111111111111", "22222222-2222-2222-2222-222222222222"
        yesterday = datetime.now(UTC) - timedelta(days=1)
        for event in [
            UsageEvent("gopal", key_a, "hearth", "/api/chat", "nemotron", 10, 5),
            UsageEvent("gopal", key_a, "hearth", "/v1/messages", "nemotron", 20, 10, status="error"),
            UsageEvent("gopal", key_a, "hearth", "/api/chat", "big", 1, 1, created_at=yesterday),
            UsageEvent("evals", key_b, "runner", "/api/chat", "nemotron", 100, 50),
            UsageEvent("admin", None, "bootstrap", "/api/chat", "nemotron", 1, 1),
        ]:
            await log.add(event)
        [total] = await log.summary()
        assert (total["requests"], total["errors"], total["prompt_tokens"], total["output_tokens"]) == (5, 1, 132, 67)
        assert total["tokens"] == 199
        by_key = {r["key_name"]: r for r in await log.summary(group_by="key")}
        assert by_key["hearth"]["requests"] == 3 and by_key["hearth"]["key_id"] == key_a
        assert by_key["bootstrap"]["key_id"] is None
        by_model = {r["model"]: r["requests"] for r in await log.summary(group_by="model")}
        assert by_model == {"big": 1, "nemotron": 4}
        days = await log.summary(group_by="day")
        assert [d["requests"] for d in days] == [1, 4] and days[1]["day"] == datetime.now(UTC).date().isoformat()
        assert (await log.summary(owner="evals"))[0]["tokens"] == 150
        since = datetime.now(UTC) - timedelta(hours=1)
        assert (await log.summary(key_id=key_a, since=since))[0]["requests"] == 2
        assert (await log.summary(until=since))[0]["requests"] == 1


# -- blocked replies: the same answers from both logs -------------------------------------------------

CLINIC_A, CLINIC_B = "33333333-3333-3333-3333-333333333333", "44444444-4444-4444-4444-444444444444"


def blocked_events(now: datetime) -> list[UsageEvent]:
    two_days_ago = now - timedelta(days=2)
    return [
        UsageEvent("clinic", CLINIC_A, "whatsapp-dev", "/v1/messages", "nemotron", 12, 7, blocked_rule="dose"),
        UsageEvent("clinic", CLINIC_A, "whatsapp-dev", "/v1/messages", "nemotron", 14, 9, blocked_rule="dose"),
        UsageEvent("clinic", CLINIC_A, "whatsapp-dev", "/api/chat", "nemotron", 10, 5, blocked_rule="emergency"),
        UsageEvent("clinic", CLINIC_A, "whatsapp-dev", "/v1/messages", "nemotron", 8, 4),  # passed
        UsageEvent(
            "clinic",
            CLINIC_A,
            "whatsapp-dev",
            "/v1/messages",
            "nemotron",
            9,
            3,
            blocked_rule="diagnosis",
            created_at=two_days_ago,
        ),
        UsageEvent(
            "clinic",
            CLINIC_B,
            "front-desk",
            "/v1/chat/completions",
            "nemotron",
            11,
            6,
            status="error",
            blocked_rule="dose",
        ),
        UsageEvent("gopal", None, "bootstrap", "/api/chat", "nemotron", 5, 5, blocked_rule="other-patient"),
        UsageEvent("gopal", None, "bootstrap", "/api/chat", "nemotron", 1, 1),
    ]


def row(owner, key_id, name, rule, requests, prompt, output) -> dict:
    return {
        "owner": owner,
        "key_id": key_id,
        "key_name": name,
        "blocked_rule": rule,
        "requests": requests,
        "prompt_tokens": prompt,
        "output_tokens": output,
        "tokens": prompt + output,
    }


@pytest.fixture(params=["memory", "sql"])
async def any_log(request):
    if request.param == "memory":
        yield MemoryUsageLog()
        return
    async with migrated_engine(*request.getfixturevalue("pg_schema")) as engine:
        yield SqlUsageLog(engine)


@pytest.mark.anyio
async def test_blocked_summary_is_the_same_in_both_logs(any_log):
    now = datetime.now(UTC)
    for event in blocked_events(now):
        await any_log.add(event)
    day_ago = now - timedelta(days=1)

    assert await any_log.summary(since=day_ago, blocked=True) == [
        row("clinic", CLINIC_B, "front-desk", "dose", 1, 11, 6),
        row("clinic", CLINIC_A, "whatsapp-dev", "dose", 2, 26, 16),
        row("clinic", CLINIC_A, "whatsapp-dev", "emergency", 1, 10, 5),
        row("gopal", None, "bootstrap", "other-patient", 1, 5, 5),
    ]
    assert await any_log.summary(owner="clinic", key_id=CLINIC_A, blocked=True) == [
        row("clinic", CLINIC_A, "whatsapp-dev", "diagnosis", 1, 9, 3),
        row("clinic", CLINIC_A, "whatsapp-dev", "dose", 2, 26, 16),
        row("clinic", CLINIC_A, "whatsapp-dev", "emergency", 1, 10, 5),
    ]
    assert await any_log.summary(until=day_ago, blocked=True) == [
        row("clinic", CLINIC_A, "whatsapp-dev", "diagnosis", 1, 9, 3)
    ]
    assert await any_log.summary(owner="nobody", blocked=True) == []

    # Ordinary reports still count blocked requests and their tokens.
    [total] = await any_log.summary()
    assert (total["requests"], total["prompt_tokens"], total["output_tokens"]) == (8, 70, 40)
    by_key = {r["key_name"]: r for r in await any_log.summary(group_by="key", since=day_ago)}
    assert (by_key["whatsapp-dev"]["requests"], by_key["whatsapp-dev"]["tokens"]) == (4, 69)
    assert await any_log.tokens_since(CLINIC_B, day_ago) == 17

    with pytest.raises(ValueError, match="group_by"):
        await any_log.summary(blocked=True, group_by="key")
