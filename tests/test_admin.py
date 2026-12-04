"""The admin API: issuing and managing keys, and reading usage."""

from __future__ import annotations

import json

import anyio

from kindling.keys import service_for
from kindling.llm import FakeModel, ModelRegistry, ModelSpec, Turn, Usage
from kindling.store import MemoryStore

from .conftest import ADMIN

HELLO = {"messages": [{"role": "user", "content": "hello"}]}


def two_models() -> ModelRegistry:
    specs = [ModelSpec(id="fake", name="fake", aliases=["nemo"]), ModelSpec(id="big", name="big")]
    return ModelRegistry(specs, "fake", models={"fake": FakeModel(*[Turn(content="hi")] * 5), "big": FakeModel()})


def test_create_returns_the_secret_once(make_client):
    client = make_client()
    response = client.post(
        "/api/admin/keys",
        headers=ADMIN,
        json={
            "owner": "gopal",
            "name": "claude-code",
            "scopes": ["chat"],
            "models": ["fake"],
            "rate_limit_per_minute": 30,
            "daily_token_limit": 2_000_000,
            "expires_in_days": 90,
            "note": "laptop",
        },
    )
    assert response.status_code == 201
    created = response.json()
    secret = created.pop("key")
    assert secret.startswith(created["prefix"]) and "warning" in created
    assert created["models"] == ["fake"] and created["state"] == "active" and created["expires_at"]

    shown = client.get(f"/api/admin/keys/{created['id']}", headers=ADMIN).json()
    listed = client.get("/api/admin/keys", headers=ADMIN).json()
    assert secret not in str(shown) + str(listed)
    assert "hash" not in shown and [k["id"] for k in listed] == [created["id"]]
    assert shown["today"]["requests"] == 0


def test_create_validates(make_client):
    client = make_client(models=two_models())

    def create(**fields):
        return client.post("/api/admin/keys", headers=ADMIN, json={"owner": "gopal", "name": "x", **fields})

    assert create(owner="has space").status_code == 422
    assert create(name="").status_code == 422
    assert create(name="x" * 101).status_code == 422
    assert create(scopes=["root"]).status_code == 422
    assert create(scopes=[]).status_code == 422
    assert create(rate_limit_per_minute=0).status_code == 422
    assert create(expires_at="2001-01-01T00:00:00Z").status_code == 422
    unknown = create(models=["gpt-9"])
    assert unknown.status_code == 422 and "Available: fake, big" in unknown.json()["detail"]
    assert create(models=["nemo"]).json()["models"] == ["fake"]  # aliases are stored as ids


def test_list_filters(make_client):
    client = make_client()
    ids = {}
    for owner, name in [("gopal", "hearth"), ("gopal", "scripts"), ("evals", "runner")]:
        ids[name] = client.post("/api/admin/keys", headers=ADMIN, json={"owner": owner, "name": name}).json()["id"]
    client.post(f"/api/admin/keys/{ids['scripts']}/revoke", headers=ADMIN)
    names = lambda params: [k["name"] for k in client.get("/api/admin/keys", headers=ADMIN, params=params).json()]  # noqa: E731
    assert names({}) == ["runner", "hearth"]
    assert names({"owner": "gopal"}) == ["hearth"]
    assert names({"owner": "gopal", "include_revoked": "true"}) == ["hearth", "scripts"]


def test_patch_changes_only_what_is_sent(make_client):
    client = make_client(models=two_models())
    key = client.post(
        "/api/admin/keys",
        headers=ADMIN,
        json={"owner": "gopal", "name": "hearth", "models": ["fake"], "daily_token_limit": 5, "note": "a"},
    ).json()
    url = f"/api/admin/keys/{key['id']}"
    changed = client.patch(url, headers=ADMIN, json={"name": "hearth-2", "rate_limit_per_minute": 10}).json()
    assert (changed["name"], changed["rate_limit_per_minute"], changed["models"], changed["note"]) == (
        "hearth-2",
        10,
        ["fake"],
        "a",
    )
    cleared = client.patch(url, headers=ADMIN, json={"models": None, "daily_token_limit": None}).json()
    assert cleared["models"] is None and cleared["daily_token_limit"] is None
    assert client.patch(url, headers=ADMIN, json={"scopes": ["admin", "chat"]}).json()["scopes"] == ["admin", "chat"]
    assert client.patch(url, headers=ADMIN, json={"scopes": ["sudo"]}).status_code == 422
    assert client.patch(url, headers=ADMIN, json={"models": ["nope"]}).status_code == 422
    client.post(f"{url}/revoke", headers=ADMIN)
    assert client.patch(url, headers=ADMIN, json={"name": "back"}).status_code == 409


def test_rotate_and_revoke(make_client):
    client = make_client()
    key = client.post("/api/admin/keys", headers=ADMIN, json={"owner": "gopal", "name": "hearth"}).json()
    rotated = client.post(f"/api/admin/keys/{key['id']}/rotate", headers=ADMIN).json()
    assert rotated["replaces"] == key["id"] and rotated["key"] != key["key"] and rotated["name"] == "hearth"
    assert client.get(f"/api/admin/keys/{key['id']}", headers=ADMIN).json()["state"] == "revoked"
    assert client.post(f"/api/admin/keys/{key['id']}/rotate", headers=ADMIN).status_code == 409
    revoked = client.post(f"/api/admin/keys/{rotated['id']}/revoke", headers=ADMIN).json()
    assert revoked["state"] == "revoked"
    assert client.get("/api/admin/keys/00000000-0000-0000-0000-000000000000", headers=ADMIN).status_code == 404


def test_usage_report(make_client):
    client = make_client(models=two_models())
    hearth = client.post("/api/admin/keys", headers=ADMIN, json={"owner": "gopal", "name": "hearth"}).json()
    evals = client.post("/api/admin/keys", headers=ADMIN, json={"owner": "evals", "name": "runner"}).json()
    for key in (hearth, hearth, evals):
        client.post("/api/chat", headers={"Authorization": f"Bearer {key['key']}"}, json=HELLO)
    client.post("/api/chat", headers={"x-api-key": hearth["key"]}, json={**HELLO, "model": "big"})  # an error

    def usage(**params):
        response = client.get("/api/admin/usage", headers=ADMIN, params=params)
        assert response.status_code == 200, response.text
        return response.json()["rows"]

    [total] = usage()
    # The failed request is charged an estimate (2 prompt tokens), so failing doesn't dodge quotas.
    assert (total["requests"], total["errors"], total["prompt_tokens"], total["output_tokens"]) == (4, 1, 32, 15)
    by_key = {r["key_name"]: r for r in usage(group_by="key")}
    assert by_key["hearth"]["requests"] == 3 and by_key["hearth"]["errors"] == 1 and by_key["runner"]["requests"] == 1
    assert by_key["hearth"]["key_id"] == hearth["id"]
    assert {r["model"]: r["requests"] for r in usage(group_by="model")} == {"big": 1, "fake": 3}
    assert [r["requests"] for r in usage(group_by="day")] == [4]
    assert usage(owner="evals")[0]["requests"] == 1
    assert usage(key_id=hearth["id"])[0]["requests"] == 3
    assert usage(since="2000-01-01", until="2000-01-02")[0]["requests"] == 0
    assert client.get("/api/admin/usage", headers=ADMIN, params={"since": "whenever"}).status_code == 422
    assert client.get("/api/admin/usage", headers=ADMIN, params={"group_by": "planet"}).status_code == 422


def test_patch_sets_changes_and_clears_a_guardrail_policy(make_client):
    client = make_client()
    key = client.post("/api/admin/keys", headers=ADMIN, json={"owner": "clinic", "name": "whatsapp-dev"}).json()
    url = f"/api/admin/keys/{key['id']}"
    assert (key["guard_rule"], key["guard_filter"], key["max_reply_tokens"]) == (None, None, None)

    policy = {"guard_rule": "clinic", "guard_filter": "clinic", "max_reply_tokens": 400}
    changed = client.patch(url, headers=ADMIN, json=policy)
    assert changed.status_code == 200, changed.text
    assert {k: changed.json()[k] for k in policy} == policy
    assert client.get(url, headers=ADMIN).json()["guard_filter"] == "clinic"

    # Custom rule text replaces the named rule; it is shown by length, never by content.
    rule = "Only discuss appointments. Never name a medicine."
    custom = client.patch(url, headers=ADMIN, json={"guard_rule_text": rule}).json()
    assert custom["guard_rule"] == f"custom ({len(rule)} characters)" and custom["guard_filter"] == "clinic"
    shown = str(client.get(url, headers=ADMIN).json()) + str(client.get("/api/admin/keys", headers=ADMIN).json())
    assert "Never name a medicine" not in shown

    # null clears one part; the others stay.
    cleared = client.patch(url, headers=ADMIN, json={"max_reply_tokens": None}).json()
    assert (cleared["guard_rule"], cleared["guard_filter"], cleared["max_reply_tokens"])[1:] == ("clinic", None)
    cleared = client.patch(url, headers=ADMIN, json={"guard_rule_text": None, "guard_filter": None}).json()
    assert (cleared["guard_rule"], cleared["guard_filter"], cleared["max_reply_tokens"]) == (None, None, None)


def test_patch_refuses_a_bad_policy_and_leaves_the_key_unchanged(make_client):
    client = make_client()
    key = client.post("/api/admin/keys", headers=ADMIN, json={"owner": "clinic", "name": "whatsapp-dev"}).json()
    url = f"/api/admin/keys/{key['id']}"
    client.patch(url, headers=ADMIN, json={"guard_rule": "clinic", "max_reply_tokens": 400})
    before = client.get(url, headers=ADMIN).json()

    unknown = client.patch(url, headers=ADMIN, json={"guard_filter": "medical", "name": "renamed"})
    assert unknown.status_code == 422 and "Kindling ships: clinic" in unknown.json()["detail"]
    for body in (
        {"guard_rule": "nope"},
        {"guard_rule": "clinic", "guard_rule_text": "mine"},
        {"guard_rule_text": ""},
        {"guard_rule_text": "x" * 8001},
        {"max_reply_tokens": 0},
        {"max_reply_tokens": 10**6},
        {"max_reply_tokens": True},
        {"max_reply_tokens": 400.5},
    ):
        response = client.patch(url, headers=ADMIN, json=body)
        assert response.status_code == 422, (body, response.text)
    after = client.get(url, headers=ADMIN).json()
    assert {k: v for k, v in after.items() if k != "today"} == {k: v for k, v in before.items() if k != "today"}


# -- blocked replies ----------------------------------------------------------------------------------

# Text that passes through the system on the way to a block: what patients wrote and what the model
# replied. None of it may appear in a blocked-replies report.
PATIENT_TEXT = (
    "Meera Iyer here, fever since Monday, what should I take?",
    "Rohan Kapoor: I have a fever and a rash",
    "seene mein dard ho raha hai, appointment chahiye",
    "Anil asks: tablet for headache please",
    "hearth user: which painkiller for back pain",
)
MODEL_TEXT = (
    "Take paracetamol 500 mg twice a day.",
    "It sounds like you have a viral fever.",
    "Booked: Dr. Sharma, Tue 17 Nov, 10:15 AM.",
)
MARKERS = ("Meera", "Rohan", "seene", "Anil", "painkiller", "paracetamol", "viral", "Sharma", "fever", "500 mg")


def blocked_traffic(make_client):
    """Real requests through two filtered keys and one without a policy. Returns (client, store, keys).

    clinic/whatsapp-dev: two doses and a diagnosis blocked, one emergency, one booking that passes.
    clinic/front-desk:   one dose blocked.
    gopal/hearth:        a dose that passes, since this key has no policy.
    """
    dose, diagnosis, booking = MODEL_TEXT
    model = FakeModel(
        Turn(content=dose, usage=Usage(12, 7)),
        Turn(content=diagnosis, usage=Usage(10, 5)),
        Turn(content=booking, usage=Usage(10, 5)),
        Turn(content=dose, usage=Usage(12, 7)),
        Turn(content=booking, usage=Usage(10, 5)),
        Turn(content=dose, usage=Usage(12, 7)),
        Turn(content=dose, usage=Usage(12, 7)),
    )
    store = MemoryStore()
    client = make_client(model, store=store)
    policy = {"guard_rule": "clinic", "guard_filter": "clinic"}
    keys = {}
    for owner, name, guarded in (
        ("clinic", "whatsapp-dev", True),
        ("clinic", "front-desk", True),
        ("gopal", "hearth", False),
    ):
        key = client.post("/api/admin/keys", headers=ADMIN, json={"owner": owner, "name": name}).json()
        if guarded:
            assert client.patch(f"/api/admin/keys/{key['id']}", headers=ADMIN, json=policy).status_code == 200
        keys[name] = key
    meera, rohan, chest_pain, anil, hearth_user = PATIENT_TEXT
    for name, text in (
        ("whatsapp-dev", meera),
        ("whatsapp-dev", rohan),
        ("whatsapp-dev", chest_pain),
        ("whatsapp-dev", meera),
        ("whatsapp-dev", "book me with the doctor on Tuesday"),
        ("front-desk", anil),
        ("hearth", hearth_user),
    ):
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {keys[name]['key']}"},
            json={"model": "fake", "messages": [{"role": "user", "content": text}]},
        )
        assert response.status_code == 200, response.text
    # The patients' words did reach the model: they were in the system.
    sent = json.dumps(model.calls)
    assert all(text in sent for text in PATIENT_TEXT)
    return client, store, keys


def test_an_admin_checks_blocks_for_the_last_day(make_client):
    client, store, keys = blocked_traffic(make_client)

    def usage(**params):
        response = client.get("/api/admin/usage", headers=ADMIN, params={"since": "1d", **params})
        assert response.status_code == 200, response.text
        return response

    response = usage(blocked="true")
    rows = response.json()["rows"]
    got = [
        (r["owner"], r["key_name"], r["blocked_rule"], r["requests"], r["prompt_tokens"], r["output_tokens"])
        for r in rows
    ]
    assert got == [
        ("clinic", "front-desk", "dose", 1, 12, 7),
        ("clinic", "whatsapp-dev", "diagnosis", 1, 10, 5),
        ("clinic", "whatsapp-dev", "dose", 2, 24, 14),
        ("clinic", "whatsapp-dev", "emergency", 1, 10, 5),
    ]
    assert rows[0]["key_id"] == keys["front-desk"]["id"] and rows[1]["key_id"] == keys["whatsapp-dev"]["id"]
    expected_fields = {
        "owner",
        "key_id",
        "key_name",
        "blocked_rule",
        "requests",
        "prompt_tokens",
        "output_tokens",
        "tokens",
    }
    assert all(set(r) == expected_fields for r in rows)
    assert not any(marker in response.text for marker in MARKERS)

    # The same filters as any usage report.
    assert [r["key_name"] for r in usage(blocked="true", key_id=keys["front-desk"]["id"]).json()["rows"]] == [
        "front-desk"
    ]
    assert usage(blocked="true", owner="gopal").json()["rows"] == []
    old = {"since": "2000-01-01", "until": "2000-01-02"}
    assert client.get("/api/admin/usage", headers=ADMIN, params={"blocked": "true", **old}).json()["rows"] == []
    # Blocked replies are grouped by key and rule only.
    assert (
        client.get("/api/admin/usage", headers=ADMIN, params={"blocked": "true", "group_by": "key"}).status_code == 422
    )
    # Admin scope, as for every admin route.
    chat_key = {"Authorization": f"Bearer {keys['hearth']['key']}"}
    assert client.get("/api/admin/usage", headers=chat_key, params={"blocked": "true"}).status_code == 403


def test_usage_totals_still_count_blocked_calls(make_client):
    client, store, keys = blocked_traffic(make_client)
    [total] = client.get("/api/admin/usage", headers=ADMIN).json()["rows"]
    assert (total["requests"], total["prompt_tokens"], total["output_tokens"]) == (7, 78, 43)
    by_key = {
        r["key_name"]: r
        for r in client.get("/api/admin/usage", headers=ADMIN, params={"group_by": "key"}).json()["rows"]
    }
    assert (by_key["whatsapp-dev"]["requests"], by_key["whatsapp-dev"]["tokens"]) == (5, 54 + 29)
    assert (by_key["front-desk"]["requests"], by_key["front-desk"]["tokens"]) == (1, 19)
    # And towards the key's daily quota.
    used = anyio.run(service_for(store).tokens.used_today, keys["front-desk"]["id"])
    assert used == 19
