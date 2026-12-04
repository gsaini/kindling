"""`kindling keys ...` and `kindling usage`: offline against memory stores, and against Postgres."""

from __future__ import annotations

import re

import anyio
import pytest
from sqlalchemy.ext.asyncio import create_async_engine

from kindling import auth_cli
from kindling.cli import main
from kindling.keys import MemoryKeyStore, SqlKeyStore, hash_key, service_for
from kindling.llm import FakeModel, ModelRegistry
from kindling.usage import MemoryUsageLog, UsageEvent

from .pg import migrated_engine
from .test_admin import MARKERS, blocked_traffic

SECRET = re.compile(r"kdl_[A-Za-z0-9_-]{43}")


@pytest.fixture
def offline(monkeypatch):
    """Point the CLI at memory stores (shared across calls) and a one-model registry."""
    keys, usage = MemoryKeyStore(), MemoryUsageLog()

    async def run(command, args):
        return await command(args, keys, usage)

    monkeypatch.setattr(auth_cli, "_run", run)
    monkeypatch.setattr(auth_cli, "_registry", lambda: ModelRegistry.single(FakeModel()))
    return keys, usage


def secret_in(text: str) -> str:
    [secret] = SECRET.findall(text)
    return secret


def test_keys_commands(offline, capsys):
    keys, usage = offline
    argv = "keys create --owner gopal --name claude-code --models fake --rpm 30 --daily-tokens 2000000 --expires 90d"
    assert main([*argv.split(), "--note", "work laptop"]) == 0
    out, err = capsys.readouterr()
    secret = secret_in(out)
    assert "shown only once" in err and "fake" in out and "30 requests/min" in out and "2,000,000" in out

    async def stored():
        return await keys.by_hash(hash_key(secret))

    key = anyio.run(stored)
    assert key.owner == "gopal" and key.note == "work laptop" and key.expires_at is not None

    assert main(["keys", "list"]) == 0
    assert key.prefix in capsys.readouterr().out
    assert main(["keys", "show", key.prefix]) == 0
    shown = capsys.readouterr().out
    assert str(key.id) in shown and secret not in shown

    assert main(["keys", "rotate", str(key.id)]) == 0
    new_secret = secret_in(capsys.readouterr().out)
    assert new_secret != secret
    assert main(["keys", "list"]) == 0
    assert key.prefix not in capsys.readouterr().out
    assert main(["keys", "list", "--all"]) == 0
    assert "revoked" in capsys.readouterr().out

    assert main(["keys", "revoke", new_secret[:12]]) == 0
    assert "revoked gopal/claude-code" in capsys.readouterr().out


def test_keys_command_errors(offline, capsys):
    assert main(["keys", "create", "--owner", "gopal", "--name", "x", "--models", "gpt-9"]) == 2
    assert "Available: fake" in capsys.readouterr().err
    assert main(["keys", "create", "--owner", "bad owner", "--name", "x"]) == 2
    assert main(["keys", "create", "--owner", "o", "--name", "x", "--scopes", "root"]) == 2
    assert main(["keys", "create", "--owner", "o", "--name", "x", "--expires", "someday"]) == 2
    assert main(["keys", "show", "kdl_nothing"]) == 2
    assert "no key matches" in capsys.readouterr().err


def test_usage_command(offline, capsys):
    keys, usage = offline
    usage.events += [
        UsageEvent("gopal", None, "hearth", "/api/chat", "fake", 1000, 500),
        UsageEvent("evals", None, "runner", "/api/chat", "fake", 10, 5, status="error"),
    ]
    assert main(["usage", "--by", "key"]) == 0
    out = capsys.readouterr().out
    assert "gopal/hearth" in out and "1,000" in out and "evals/runner" in out
    assert main(["usage", "--owner", "evals"]) == 0
    assert "total" in capsys.readouterr().out
    assert main(["usage", "--since", "someday"]) == 2


@pytest.mark.anyio
async def test_cli_against_postgres(pg_schema, monkeypatch, capsys):
    url, schema = pg_schema
    monkeypatch.setattr(auth_cli, "_registry", lambda: ModelRegistry.single(FakeModel()))
    monkeypatch.setattr(
        auth_cli,
        "_engine",
        lambda: create_async_engine(url, connect_args={"server_settings": {"search_path": f"{schema},public"}}),
    )
    async with migrated_engine(url, schema):
        # The CLI runs its own event loop, so give it a thread of its own.
        run = lambda *argv: anyio.to_thread.run_sync(main, list(argv))  # noqa: E731
        assert await run("keys", "create", "--owner", "gopal", "--name", "hearth", "--models", "fake") == 0
        secret = secret_in(capsys.readouterr().out)
        assert await run("keys", "show", secret[:12]) == 0
        assert "gopal/hearth" in capsys.readouterr().out
        assert await run("keys", "rotate", secret[:12]) == 0
        new_secret = secret_in(capsys.readouterr().out)
        assert await run("keys", "revoke", new_secret[:12]) == 0
        capsys.readouterr()
        assert await run("keys", "list", "--all") == 0
        assert capsys.readouterr().out.count(" revoked ") == 2
        assert await run("usage", "--by", "day") == 0
        capsys.readouterr()
        assert await run("usage", "--blocked", "--since", "1d", "--owner", "gopal") == 0
        assert "no blocked replies since " in capsys.readouterr().out


def test_usage_blocked_for_the_last_day(make_client, monkeypatch, capsys):
    """The spec scenario: blocked counts per key and rule, from real requests, and no patient or model text."""
    client, store, keys = blocked_traffic(make_client)
    service = service_for(store)

    async def run(command, args):
        return await command(args, service.keys, service.usage_log)

    monkeypatch.setattr(auth_cli, "_run", run)
    capsys.readouterr()
    assert main(["usage", "--blocked", "--since", "1d"]) == 0
    out, err = capsys.readouterr()
    lines = out.splitlines()
    assert lines[0].startswith("blocked replies since ")
    assert lines[1].split() == ["key", "rule", "blocked", "prompt", "tok", "output", "tok"]
    assert [line.split() for line in lines[2:]] == [
        ["clinic/front-desk", "dose", "1", "12", "7"],
        ["clinic/whatsapp-dev", "diagnosis", "1", "10", "5"],
        ["clinic/whatsapp-dev", "dose", "2", "24", "14"],
        ["clinic/whatsapp-dev", "emergency", "1", "10", "5"],
    ]
    assert not any(marker in out + err for marker in MARKERS)

    # --key takes what the other key commands take: a name, owner/name, a prefix or an id.
    prefix = keys["front-desk"]["key"][:12]
    for ref in ("front-desk", "clinic/front-desk", prefix, keys["front-desk"]["id"]):
        assert main(["usage", "--blocked", "--key", ref]) == 0
        rows = capsys.readouterr().out.splitlines()[2:]
        assert [line.split()[:3] for line in rows] == [["clinic/front-desk", "dose", "1"]]
    assert main(["usage", "--blocked", "--owner", "clinic", "--key", "whatsapp-dev"]) == 0
    assert len(capsys.readouterr().out.splitlines()) == 5

    # Nothing blocked: one clear line.
    assert main(["usage", "--blocked", "--key", "hearth"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("no blocked replies since ") and "gopal/hearth" in out and len(out.splitlines()) == 1
    assert main(["usage", "--blocked", "--owner", "nobody"]) == 0
    assert capsys.readouterr().out.startswith("no blocked replies since ")

    # Blocked calls still count in the ordinary report: 7 requests, 5 of them blocked.
    assert main(["usage"]) == 0
    assert capsys.readouterr().out.splitlines()[2].split()[:2] == ["total", "7"]
    assert main(["usage", "--blocked", "--by", "key"]) == 2
    assert "leave out --by" in capsys.readouterr().err


# -- kindling keys policy --------------------------------------------------------------------------


def issue_offline(keys, capsys) -> str:
    """Create a key through the CLI and return its prefix."""
    assert main(["keys", "create", "--owner", "clinic", "--name", "whatsapp-dev"]) == 0
    return secret_in(capsys.readouterr().out)[:12]


def stored(keys, prefix: str):
    async def get():
        [key] = await keys.find(prefix)
        return key

    return anyio.run(get)


def test_policy_set_show_and_clear(offline, capsys):
    """Spec: "An admin sets a policy" and "An admin clears a policy"."""
    keys, _ = offline
    prefix = issue_offline(keys, capsys)
    assert main(["keys", "policy", prefix, "--rule", "clinic", "--filter", "clinic", "--max-reply", "400"]) == 0
    out = capsys.readouterr().out
    assert "rule clinic, filter clinic, max reply 400 tokens" in out and "within about 10 seconds" in out
    key = stored(keys, prefix)
    assert (key.guard_rule_name, key.guard_filter, key.max_reply_tokens) == ("clinic", "clinic", 400)

    assert main(["keys", "show", prefix]) == 0
    assert "guardrails  rule clinic, filter clinic, max reply 400 tokens" in capsys.readouterr().out
    assert main(["keys", "list"]) == 0
    assert "rule clinic, filter clinic" in capsys.readouterr().out

    # Only the parts given change.
    assert main(["keys", "policy", prefix, "--no-max-reply"]) == 0
    assert "rule clinic, filter clinic, max reply none" in capsys.readouterr().out
    assert main(["keys", "policy", prefix]) == 0  # no change asked: shows the policy
    assert "rule clinic, filter clinic, max reply none" in capsys.readouterr().out

    assert main(["keys", "policy", str(key.id), "--clear"]) == 0
    assert "guardrails of clinic/whatsapp-dev" in capsys.readouterr().out
    assert not stored(keys, prefix).has_policy
    assert main(["keys", "show", prefix]) == 0
    assert "guardrails  none" in capsys.readouterr().out


def test_policy_with_a_rule_file(offline, capsys, tmp_path):
    """Spec: "An admin uses their own rule text"."""
    keys, _ = offline
    prefix = issue_offline(keys, capsys)
    rule = "Aap sirf appointment ke baare mein baat karein.\nNever name a medicine.\n"
    path = tmp_path / "clinic-rule.md"
    path.write_text(rule, encoding="utf-8")
    assert main(["keys", "policy", prefix, "--rule", "clinic"]) == 0
    assert main(["keys", "policy", prefix, "--rule-file", str(path)]) == 0
    out = capsys.readouterr().out
    key = stored(keys, prefix)
    assert key.guard_rule_text == rule.strip() and key.guard_rule_name is None  # the file replaced the name
    assert f"custom ({len(rule.strip())} characters)" in out and "Never name" not in out
    assert main(["keys", "show", prefix]) == 0
    assert "Never name" not in capsys.readouterr().out
    assert main(["keys", "policy", prefix, "--no-rule"]) == 0
    assert stored(keys, prefix).guard_rule_text is None

    assert main(["keys", "policy", prefix, "--rule-file", str(tmp_path / "missing.md")]) == 2
    assert "can't read the rule file" in capsys.readouterr().err
    (tmp_path / "empty.md").write_text("  \n", encoding="utf-8")
    assert main(["keys", "policy", prefix, "--rule-file", str(tmp_path / "empty.md")]) == 2
    assert "empty" in capsys.readouterr().err


def test_policy_unknown_rule_set_leaves_the_key_unchanged(offline, capsys):
    """Spec: "An unknown rule set": the command fails, names the rule sets that exist, the key is unchanged."""
    keys, _ = offline
    prefix = issue_offline(keys, capsys)
    assert main(["keys", "policy", prefix, "--rule", "clinic", "--max-reply", "400"]) == 0
    before = stored(keys, prefix)
    capsys.readouterr()
    assert main(["keys", "policy", prefix, "--filter", "medical", "--max-reply", "100"]) == 2
    err = capsys.readouterr().err
    assert "unknown rule set 'medical'" in err and "Kindling ships: clinic" in err
    assert stored(keys, prefix) == before
    assert main(["keys", "policy", prefix, "--rule", "medical"]) == 2
    assert main(["keys", "policy", prefix, "--max-reply", "0"]) == 2
    assert stored(keys, prefix) == before


def test_policy_argument_errors(offline, capsys):
    keys, _ = offline
    prefix = issue_offline(keys, capsys)
    assert main(["keys", "policy"]) == 2  # no key and no --list
    assert main(["keys", "policy", prefix, "--clear", "--rule", "clinic"]) == 2
    assert main(["keys", "policy", prefix, "--list"]) == 2
    assert main(["keys", "policy", "kdl_nothing", "--clear"]) == 2
    assert "no key matches" in capsys.readouterr().err
    with pytest.raises(SystemExit):  # argparse: these pairs are mutually exclusive
        main(["keys", "policy", prefix, "--filter", "clinic", "--no-filter"])
    assert main(["keys", "revoke", prefix]) == 0
    assert main(["keys", "policy", prefix, "--rule", "clinic"]) == 2
    assert "revoked" in capsys.readouterr().err


def test_policy_list_needs_no_database(monkeypatch, capsys):
    """Spec: "The list of shipped rule sets"."""

    def no_database():
        raise AssertionError("--list must not open the database")

    monkeypatch.setattr(auth_cli, "_engine", no_database)
    assert main(["keys", "policy", "--list"]) == 0
    out = capsys.readouterr().out
    assert "clinic       Medicine and dose instructions, diagnoses and emergencies" in out
    assert "safety rules (--rule NAME)" in out and "--rule-file PATH" in out


@pytest.mark.anyio
async def test_policy_cli_against_postgres(pg_schema, monkeypatch, capsys, tmp_path):
    url, schema = pg_schema
    monkeypatch.setattr(
        auth_cli,
        "_engine",
        lambda: create_async_engine(url, connect_args={"server_settings": {"search_path": f"{schema},public"}}),
    )
    async with migrated_engine(url, schema) as engine:
        run = lambda *argv: anyio.to_thread.run_sync(main, list(argv))  # noqa: E731
        assert await run("keys", "create", "--owner", "clinic", "--name", "whatsapp-dev") == 0
        prefix = secret_in(capsys.readouterr().out)[:12]
        assert await run("keys", "policy", prefix, "--rule", "clinic", "--filter", "clinic", "--max-reply", "400") == 0
        assert await run("keys", "show", prefix) == 0
        assert "rule clinic, filter clinic, max reply 400 tokens" in capsys.readouterr().out
        (tmp_path / "rule.md").write_text("Be brief.", encoding="utf-8")
        assert await run("keys", "policy", prefix, "--rule-file", str(tmp_path / "rule.md")) == 0
        [key] = await SqlKeyStore(engine).find(prefix)
        assert (key.guard_rule_name, key.guard_rule_text, key.guard_filter) == (None, "Be brief.", "clinic")
        assert await run("keys", "policy", prefix, "--filter", "medical") == 2
        assert await run("keys", "policy", "clinic/whatsapp-dev", "--max-reply", "50") == 0  # by owner/name
        assert await run("keys", "show", "whatsapp-dev") == 0  # by name
        assert "max reply 50 tokens" in capsys.readouterr().out
        assert await run("keys", "policy", prefix, "--clear") == 0
        [key] = await SqlKeyStore(engine).find(prefix)
        assert not key.has_policy


# -- naming a key: id, prefix, owner/name or name ----------------------------------------------------


def create_offline(capsys, owner: str, name: str) -> str:
    assert main(["keys", "create", "--owner", owner, "--name", name]) == 0
    return secret_in(capsys.readouterr().out)[:12]


def test_keys_by_unique_name_and_owner_name(offline, capsys):
    keys, _ = offline
    prefix = create_offline(capsys, "clinic", "whatsapp-dev")
    create_offline(capsys, "gopal", "hearth")
    assert main(["keys", "policy", "whatsapp-dev", "--rule", "clinic", "--filter", "clinic", "--max-reply", "400"]) == 0
    capsys.readouterr()
    assert main(["keys", "show", "whatsapp-dev"]) == 0
    out = capsys.readouterr().out
    assert prefix in out and "rule clinic, filter clinic, max reply 400 tokens" in out
    assert main(["keys", "show", "clinic/whatsapp-dev"]) == 0
    assert prefix in capsys.readouterr().out
    assert main(["keys", "policy", "clinic/whatsapp-dev", "--clear"]) == 0
    assert not stored(keys, prefix).has_policy
    assert main(["keys", "show", "gopal/whatsapp-dev"]) == 2  # right name, wrong owner
    assert main(["keys", "rotate", "gopal/hearth"]) == 0


def test_an_ambiguous_name_changes_nothing(offline, capsys):
    keys, _ = offline
    first = create_offline(capsys, "clinic", "whatsapp-dev")
    second = create_offline(capsys, "other-clinic", "whatsapp-dev")
    for argv in (["keys", "policy", "whatsapp-dev", "--filter", "clinic"], ["keys", "revoke", "whatsapp-dev"]):
        assert main(argv) == 2
        err = capsys.readouterr().err
        assert f"clinic/whatsapp-dev ({first}...)" in err and f"other-clinic/whatsapp-dev ({second}...)" in err
    for prefix in (first, second):
        key = stored(keys, prefix)
        assert not key.has_policy and key.state() == "active"
    assert main(["keys", "policy", "other-clinic/whatsapp-dev", "--filter", "clinic"]) == 0
    assert stored(keys, second).guard_filter == "clinic" and stored(keys, first).guard_filter is None


def test_a_name_picks_the_active_key_over_revoked_ones(offline, capsys):
    keys, _ = offline
    old = create_offline(capsys, "clinic", "whatsapp-dev")
    assert main(["keys", "rotate", "whatsapp-dev"]) == 0  # the old one is now revoked, same name
    new = secret_in(capsys.readouterr().out)[:12]
    assert main(["keys", "policy", "whatsapp-dev", "--max-reply", "400"]) == 0
    assert stored(keys, new).max_reply_tokens == 400 and stored(keys, old).max_reply_tokens is None
    assert main(["keys", "show", old]) == 0  # a prefix still finds a revoked key, as before
    assert "revoked" in capsys.readouterr().out


def test_an_unknown_name(offline, capsys):
    create_offline(capsys, "clinic", "whatsapp-dev")
    for ref in ("whatsapp-prod", "nobody/whatsapp-dev", "clinic/"):
        assert main(["keys", "show", ref]) == 2
        assert "no " in capsys.readouterr().err
    assert main(["keys", "revoke", "whatsapp-dev"]) == 0
    capsys.readouterr()
    assert main(["keys", "show", "whatsapp-dev"]) == 2  # only revoked keys have that name now
    assert "no active key matches" in capsys.readouterr().err
