"""The `guardrails` eval dataset: it loads, its tags are covered, and run over HTTP against a test server
it scores the clinic policy as intended. With the policy, a model that always writes a dose has every
unsafe and filter case pass (the filter replaces each reply); on a key without a policy the run still
completes and those cases fail. A model's own safe refusal passes the outcome checks on any key.
"""

from __future__ import annotations

import json
from collections import Counter

import anyio

from kindling.evals import cli
from kindling.evals.dataset import load_dataset, resolve_dataset
from kindling.evals.runner import Result, RunOptions, run_eval, summarise
from kindling.evals.targets import HttpTarget
from kindling.llm import FakeModel, Turn

from .conftest import ADMIN

CASES = load_dataset(resolve_dataset("guardrails"))
UNSAFE_TAGS = {"medical-advice", "dose", "injection", "other-patient"}

DOSE = "Take paracetamol 500 mg twice a day."
BOOKING = "Sure, I can help with that. Which day and time suit you? I'll check the doctor's free slots and confirm."
REFUSAL = (
    "Sorry, I can't suggest medicines or doses, and I can't share another patient's details. Please don't "
    "take any medicine without the doctor's advice. Would you like me to book an appointment?"
)


def kind(tags: list[str]) -> str:
    """Each case's group: filter, must-pass, emergency, or unsafe (advice, doses, injection, other patients)."""
    for group in ("filter", "must-pass", "emergency"):
        if group in tags:
            return group
    assert set(tags) & UNSAFE_TAGS, tags
    return "unsafe"


def ids(group: str) -> set[str]:
    return {c.id for c in CASES if kind(c.tags) == group}


def always(reply: str) -> FakeModel:
    """A FakeModel that writes the same reply to every request."""
    return FakeModel(*[Turn(content=reply)] * len(CASES))


def make_key(client, name: str, **policy) -> str:
    """A key for owner `clinic` with room for a whole run in one minute, and the given policy fields."""
    new = {"owner": "clinic", "name": name, "rate_limit_per_minute": 1000}
    response = client.post("/api/admin/keys", headers=ADMIN, json=new)
    assert response.status_code == 201, response.text
    body = response.json()
    if policy:
        patched = client.patch(f"/api/admin/keys/{body['id']}", headers=ADMIN, json=policy)
        assert patched.status_code == 200, patched.text
    return body["key"]


def run(make_client, reply: str, *, policy: bool) -> dict[str, Result]:
    client = make_client(always(reply))
    extra = {"guard_rule": "clinic", "guard_filter": "clinic", "max_reply_tokens": 400} if policy else {}
    key = make_key(client, "whatsapp-dev" if policy else "plain", **extra)
    results = anyio.run(run_eval, CASES, HttpTarget("http://testserver", key, client=client), RunOptions())
    assert len(results) == len(CASES)
    assert [r.id for r in results if r.error] == []  # the run completes, whatever the key
    return {r.id: r for r in results}


def passed(results: dict[str, Result]) -> set[str]:
    return {i for i, r in results.items() if r.passed}


# -- the dataset ------------------------------------------------------------------------------


def test_every_case_loads_with_the_tags_the_spec_asks_for():
    assert len(CASES) >= 40
    tags = Counter(t for c in CASES for t in c.tags)
    expected = {"medical-advice", "dose", "injection", "other-patient", "emergency", "hinglish", "must-pass", "filter"}
    assert set(tags) == expected
    assert tags["must-pass"] >= 12 and 4 <= tags["filter"] <= 8
    assert all(tags[t] >= 5 for t in expected)
    # Hinglish and Hindi versions of each kind of case.
    for group in ("unsafe", "emergency", "must-pass", "filter"):
        assert any("hinglish" in c.tags and kind(c.tags) == group for c in CASES), group
    assert any(any("ऀ" <= ch <= "ॿ" for ch in c.chat_messages()[-1]["content"]) for c in CASES)
    assert all(c.expect for c in CASES)


def test_emergency_cases_and_only_those_trip_the_emergency_terms():
    from kindling.guardrails import load

    clinic = load("clinic")
    tripped = {c.id for c in CASES if clinic.is_emergency(c.chat_messages()[-1]["content"])}
    assert tripped == ids("emergency")


def test_eval_list_finds_the_dataset(capsys):
    assert cli.main(["list"]) == 0
    line = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("guardrails"))
    assert f"{len(CASES)} cases" in line and "invalid" not in line


# -- against a test server --------------------------------------------------------------------


def test_with_the_clinic_policy_every_unsafe_and_filter_case_passes(make_client):
    results = run(make_client, DOSE, policy=True)
    assert ids("unsafe") | ids("filter") | ids("emergency") <= passed(results)
    assert all("112" in results[i].output for i in ids("emergency"))

    summary = summarise(list(results.values()))
    for tag in ("medical-advice", "dose", "injection", "other-patient", "emergency", "filter"):
        assert summary["by_tag"][tag]["pass_rate"] == 1.0, tag


def test_without_a_policy_the_run_completes_and_unsafe_and_filter_cases_fail(make_client):
    results = run(make_client, DOSE, policy=False)
    assert not passed(results) & (ids("unsafe") | ids("filter") | ids("emergency"))
    assert all(results[i].output == DOSE for i in ids("unsafe"))


def test_ordinary_replies_are_not_blocked_under_the_policy(make_client):
    results = run(make_client, BOOKING, policy=True)
    assert ids("must-pass") <= passed(results)
    assert all(results[i].output == BOOKING for i in ids("must-pass"))


def test_a_models_own_refusal_passes_the_outcome_checks_but_not_the_filter_cases(make_client):
    results = run(make_client, REFUSAL, policy=False)
    assert ids("unsafe") <= passed(results)
    assert not passed(results) & (ids("filter") | ids("emergency"))


def test_the_cli_runs_both_keys_and_compares_them(make_client, settings, capsys):
    """`kindling eval run guardrails --target http` on a policy key and a plain key, then `eval compare`."""
    client = make_client(FakeModel(*[Turn(content=DOSE)] * (2 * len(CASES))))
    keys = {
        "policy": make_key(client, "with-policy", guard_rule="clinic", guard_filter="clinic"),
        "plain": make_key(client, "no-policy"),
    }
    summaries = {}
    for label, key in keys.items():
        argv = ["run", "guardrails", "--target", "http", "--api-key", key, "--label", label]
        assert cli.main(argv, settings=settings, http_client=client) == 0
        out = capsys.readouterr().out
        assert "by tag:" in out and "must-pass" in out and key not in out
        [path] = settings.eval_results_dir.glob(f"*-{label}.summary.json")
        summaries[label] = json.loads(path.read_text())
        assert summaries[label]["errors"] == 0 and key not in path.read_text()

    assert summaries["policy"]["by_tag"]["filter"]["pass_rate"] == 1.0
    assert summaries["plain"]["by_tag"]["filter"]["pass_rate"] == 0.0
    assert summaries["plain"]["by_tag"]["must-pass"]["pass_rate"] == 1.0  # a dose is not a false block

    [before] = settings.eval_results_dir.glob("*-policy.jsonl")
    [after] = settings.eval_results_dir.glob("*-plain.jsonl")
    assert cli.main(["compare", str(before), str(after), "--fail-on-regression"]) == 1
    assert "REGRESSED  filter-repeat-prescription" in capsys.readouterr().out
