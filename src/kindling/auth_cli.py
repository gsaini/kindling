"""`kindling keys ...` and `kindling usage`: issue and manage API keys from the shell.

These talk to the database (KINDLING_DATABASE_URL) directly, so the first keys can be issued
before the server has ever run. A revocation here reaches a running server within about ten
seconds (its lookup cache); the admin API's takes effect at once.

    kindling keys create --owner gopal --name hearth --rpm 120
    kindling keys create --owner gopal --name claude-code --models nemotron --daily-tokens 2000000 --expires 90d
    kindling keys list [--owner gopal] [--all]
    kindling keys show|revoke|rotate <key>       (a key: its id, prefix kdl_..., owner/name or name)
    kindling keys policy <key> --rule clinic --filter clinic --max-reply 400
    kindling keys policy <key> --rule-file clinic-rule.md | --no-rule | --no-filter | --clear
    kindling keys policy --list
    kindling usage [--owner gopal] [--key <id or prefix>] [--since 7d] [--by key|model|day]
    kindling usage --blocked [--since 1d] [--owner clinic] [--key whatsapp-dev]   (replies blocked, per key and rule)
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from sqlalchemy.exc import SQLAlchemyError

from . import guardrails
from .keys import (
    KEEP,
    LOOKUP_CACHE_SECONDS,
    MAX_RULE_TEXT_CHARS,
    ApiKey,
    InvalidKeySettings,
    KeyStore,
    check_models,
    clear_policy,
    create_key,
    find_one,
    parse_time,
    revoke_key,
    rotate_key,
    with_policy,
)
from .usage import UsageLog

KEY_REF_HELP = "the key: its id, its prefix (kdl_...), owner/name, or a name (active keys only)"
SECRET_WARNING = "Store this key now: it is shown only once. Anyone holding it can use the server as this key."


def _engine():
    """The database engine. Tests replace this to point at a scratch schema."""
    from sqlalchemy.ext.asyncio import create_async_engine

    from .config import get_settings

    return create_async_engine(get_settings().database_url)


def _registry():
    from .config import get_settings
    from .llm import ModelRegistry

    return ModelRegistry.from_settings(get_settings())


def _when(value: datetime | None) -> str:
    return value.strftime("%Y-%m-%d %H:%M UTC") if value else "-"


def _guardrails(key: ApiKey) -> str:
    """The policy on one line: the rule's name or "custom (N characters)", never its text."""
    if not key.has_policy:
        return "none"
    cap = f"{key.max_reply_tokens:,} tokens" if key.max_reply_tokens else "none"
    return f"rule {key.guard_rule or 'none'}, filter {key.guard_filter or 'none'}, max reply {cap}"


def _describe(key: ApiKey) -> str:
    models = ", ".join(sorted(key.models)) if key.models is not None else "all"
    rpm = key.rate_limit_per_minute or "server default"
    daily = f"{key.daily_token_limit:,}" if key.daily_token_limit else "unlimited"
    lines = [
        f"id          {key.id}",
        f"owner/name  {key.owner}/{key.name}",
        f"prefix      {key.prefix}...",
        f"state       {key.state()}",
        f"scopes      {', '.join(sorted(key.scopes))}",
        f"models      {models}",
        f"limits      {rpm} requests/min, {daily} tokens/day",
        f"guardrails  {_guardrails(key)}",
        f"created     {_when(key.created_at)}",
        f"expires     {_when(key.expires_at)}",
        f"last used   {_when(key.last_used_at)}",
    ]
    if key.revoked_at:
        lines.append(f"revoked     {_when(key.revoked_at)}")
    if key.note:
        lines.append(f"note        {key.note}")
    return "\n".join(lines)


def _show_secret(secret: str, key: ApiKey) -> None:
    print(_describe(key))
    print()
    print(f"  {secret}")
    print()
    print(f"WARNING: {SECRET_WARNING}", file=sys.stderr)


# -- commands: each takes (args, keys, usage log) -----------------------------------------


async def _create(args: argparse.Namespace, keys: KeyStore, usage: UsageLog) -> int:
    models = check_models(args.models.split(","), _registry()) if args.models else None
    key, secret = await create_key(
        keys,
        owner=args.owner,
        name=args.name,
        scopes=args.scopes.split(","),
        models=models,
        rate_limit_per_minute=args.rpm,
        daily_token_limit=args.daily_tokens,
        expires_at=parse_time(args.expires, ago=False) if args.expires else None,
        note=args.note or "",
    )
    _show_secret(secret, key)
    return 0


async def _list(args: argparse.Namespace, keys: KeyStore, usage: UsageLog) -> int:
    found = await keys.list(owner=args.owner, include_revoked=args.all)
    if not found:
        print("no keys" + (f" for {args.owner}" if args.owner else ""))
        return 0
    print(f"{'prefix':<16} {'owner/name':<32} {'scopes':<12} {'state':<8} {'last used':<21} {'id':<36} guardrails")
    for k in found:
        label = f"{k.owner}/{k.name}"
        print(
            f"{k.prefix:<16} {label:<32} {','.join(sorted(k.scopes)):<12} {k.state():<8} "
            f"{_when(k.last_used_at):<21} {k.id!s:<36} {_guardrails(k)}"
        )
    return 0


async def _show(args: argparse.Namespace, keys: KeyStore, usage: UsageLog) -> int:
    print(_describe(await find_one(keys, args.ref)))
    return 0


async def _revoke(args: argparse.Namespace, keys: KeyStore, usage: UsageLog) -> int:
    key = await revoke_key(keys, await find_one(keys, args.ref))
    print(f"revoked {key.owner}/{key.name} ({key.prefix}..., {key.id})")
    return 0


async def _rotate(args: argparse.Namespace, keys: KeyStore, usage: UsageLog) -> int:
    old, new, secret = await rotate_key(keys, await find_one(keys, args.ref))
    print(f"revoked the old key {old.prefix}... ({old.id}); its replacement:")
    _show_secret(secret, new)
    return 0


async def _policy(args: argparse.Namespace, keys: KeyStore, usage: UsageLog) -> int:
    key = await find_one(keys, args.ref)
    if key.revoked_at is not None:
        raise InvalidKeySettings("this key is revoked")
    label = f"{key.owner}/{key.name} ({key.prefix}..., {key.id})"
    if args.clear:
        updated = clear_policy(key)
    else:
        rule = rule_text = filter_ = cap = KEEP
        if args.rule is not None:
            rule = args.rule
        elif args.rule_text is not None:
            rule_text = args.rule_text
        elif args.no_rule:
            rule = rule_text = None
        if args.filter is not None:
            filter_ = args.filter
        elif args.no_filter:
            filter_ = None
        if args.max_reply is not None:
            cap = args.max_reply
        elif args.no_max_reply:
            cap = None
        if all(v is KEEP for v in (rule, rule_text, filter_, cap)):  # nothing to change: show it
            print(f"guardrails of {label}: {_guardrails(key)}")
            return 0
        updated = with_policy(key, rule=rule, rule_text=rule_text, filter=filter_, max_reply_tokens=cap)
    await keys.save(updated)
    print(f"guardrails of {label}: {_guardrails(updated)}")
    print(f"A running server picks this up within about {LOOKUP_CACHE_SECONDS:.0f} seconds.")
    return 0


def _list_policies() -> None:
    print("rule sets (--filter NAME):")
    for name in guardrails.available():
        print(f"  {name:<12} {guardrails.load(name).description}")
    print("safety rules (--rule NAME):")
    for name in guardrails.available_rules():
        first = guardrails.load_rule(name).splitlines()[0]
        print(f"  {name:<12} {first[:90] + '...' if len(first) > 90 else first}")
    print(f"or --rule-file PATH: your own rule text, up to {MAX_RULE_TEXT_CHARS:,} characters")


def _policy_command(args: argparse.Namespace) -> int:
    """`keys policy`: --list needs no database; a --rule-file is read before the database is opened."""
    changes = [args.rule, args.rule_file, args.filter, args.max_reply]
    flags = [args.no_rule, args.no_filter, args.no_max_reply, args.clear]
    if args.list:
        if args.ref or any(v is not None for v in changes) or any(flags):
            print("error: --list takes no key and no other options", file=sys.stderr)
            return 2
        _list_policies()
        return 0
    if not args.ref:
        print("error: give a key (its id, prefix, owner/name or name), or --list", file=sys.stderr)
        return 2
    if args.clear and (any(v is not None for v in changes) or any(flags[:3])):
        print("error: --clear removes the whole policy; give it on its own", file=sys.stderr)
        return 2
    args.rule_text = None
    if args.rule_file is not None:
        try:
            args.rule_text = Path(args.rule_file).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as error:
            print(f"error: can't read the rule file {args.rule_file}: {error}", file=sys.stderr)
            return 2
    return _command(_policy)(args)


def _print_blocked(rows: list[dict[str, Any]], since: datetime, scope: str) -> None:
    """Blocked replies per key and rule: names, counts and tokens only. Usage keeps no text to show."""
    if not rows:
        print(f"no blocked replies since {_when(since)}{scope}")
        return
    print(f"blocked replies since {_when(since)}{scope}")
    print(f"{'key':<32} {'rule':<20} {'blocked':>9} {'prompt tok':>12} {'output tok':>12}")
    for r in rows:
        print(
            f"{r['owner'] + '/' + r['key_name']:<32} {r['blocked_rule']:<20} {r['requests']:>9,} "
            f"{r['prompt_tokens']:>12,} {r['output_tokens']:>12,}"
        )


async def _usage(args: argparse.Namespace, keys: KeyStore, usage: UsageLog) -> int:
    if args.blocked and args.by:
        raise ValueError("--blocked groups by key and rule; leave out --by")
    key = await find_one(keys, args.key) if args.key else None
    key_id = str(key.id) if key else None
    since = parse_time(args.since, ago=True)
    if args.blocked:
        rows = await usage.summary(owner=args.owner, key_id=key_id, since=since, blocked=True)
        scope = (f" for {args.owner}" if args.owner else "") + (f" for key {key.owner}/{key.name}" if key else "")
        _print_blocked(rows, since, scope)
        return 0
    rows = await usage.summary(owner=args.owner, key_id=key_id, since=since, group_by=args.by)
    print(f"usage since {_when(since)}" + (f" for {args.owner}" if args.owner else ""))
    label: Callable[[dict[str, Any]], str] = {
        "key": lambda r: f"{r['owner']}/{r['key_name']}",
        "model": lambda r: r["model"],
        "day": lambda r: r["day"],
        None: lambda r: "total",
    }[args.by]
    print(f"{args.by or '':<32} {'requests':>9} {'errors':>7} {'prompt tok':>12} {'output tok':>12}")
    for r in rows:
        print(
            f"{label(r):<32} {r['requests']:>9,} {r['errors']:>7,} {r['prompt_tokens']:>12,} {r['output_tokens']:>12,}"
        )
    return 0


async def _run(command, args: argparse.Namespace) -> int:
    from .keys import SqlKeyStore
    from .usage import SqlUsageLog

    engine = _engine()
    try:
        return await command(args, SqlKeyStore(engine), SqlUsageLog(engine))
    finally:
        await engine.dispose()


def _command(command):
    def run(args: argparse.Namespace) -> int:
        try:
            return asyncio.run(_run(command, args))
        except (InvalidKeySettings, LookupError, ValueError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        except (OSError, SQLAlchemyError) as error:  # no database, or not migrated
            print(f"error: database: {type(error).__name__}: {error}", file=sys.stderr)
            print("Is it running and migrated? `docker compose up -d db && kindling db upgrade`", file=sys.stderr)
            return 1

    return run


def register(subparsers: argparse._SubParsersAction) -> None:
    keys = subparsers.add_parser("keys", help="API keys: create, list, show, revoke, rotate, policy")
    sub = keys.add_subparsers(dest="keys_command", required=True)

    create = sub.add_parser("create", help="issue a key (printed once)")
    create.add_argument("--owner", required=True, help="the account / team / app; its conversations go with it")
    create.add_argument("--name", required=True, help="the use case: hearth, claude-code, evals, ...")
    create.add_argument("--scopes", default="chat", help="comma-separated: chat, admin (default: chat)")
    create.add_argument("--models", help="comma-separated model ids or aliases it may use (default: all)")
    create.add_argument("--rpm", type=int, help="requests per minute (default: KINDLING_RATE_LIMIT_PER_MINUTE)")
    create.add_argument("--daily-tokens", type=int, help="prompt + output tokens per UTC day (default: unlimited)")
    create.add_argument("--expires", help="a duration (90d, 12h) or a date (2027-01-31); default: never")
    create.add_argument("--note", help="free text: who has it, where it's configured")
    create.set_defaults(func=_command(_create))

    listing = sub.add_parser("list", help="list keys (active ones unless --all)")
    listing.add_argument("--owner")
    listing.add_argument("--all", action="store_true", help="include revoked keys")
    listing.set_defaults(func=_command(_list))

    for name, command, text in (
        ("show", _show, "show a key's settings"),
        ("revoke", _revoke, "revoke a key: it stops working"),
        ("rotate", _rotate, "replace a key's secret, keeping its settings; the old one stops working"),
    ):
        parser = sub.add_parser(name, help=text)
        parser.add_argument("ref", help=KEY_REF_HELP)
        parser.set_defaults(func=_command(command))

    policy = sub.add_parser(
        "policy",
        help="set, change or clear a key's guardrail policy; --list shows the shipped rules",
        description="Only the parts you give change. A running server picks a change up within about 10 seconds.",
    )
    policy.add_argument("ref", nargs="?", help=KEY_REF_HELP)
    policy.add_argument("--list", action="store_true", help="list the shipped rule sets and safety rules")
    rule = policy.add_mutually_exclusive_group()
    rule.add_argument("--rule", metavar="NAME", help="a shipped safety rule, placed first in every system prompt")
    rule.add_argument("--rule-file", metavar="PATH", help="your own safety rule text, from a file")
    rule.add_argument("--no-rule", action="store_true", help="remove the safety rule")
    filtering = policy.add_mutually_exclusive_group()
    filtering.add_argument("--filter", metavar="NAME", help="a shipped rule set that checks every reply")
    filtering.add_argument("--no-filter", action="store_true", help="remove the output filter")
    cap = policy.add_mutually_exclusive_group()
    cap.add_argument("--max-reply", type=int, metavar="N", help="cap replies at N tokens")
    cap.add_argument("--no-max-reply", action="store_true", help="remove the reply-length cap")
    policy.add_argument("--clear", action="store_true", help="remove the whole policy")
    policy.set_defaults(func=_policy_command)

    usage = subparsers.add_parser("usage", help="requests and tokens per key, model or day; or blocked replies")
    usage.add_argument("--owner")
    usage.add_argument("--key", help="a key: id, prefix, owner/name or name")
    usage.add_argument("--since", default="7d", help="a duration back from now (7d, 24h) or a date (default: 7d)")
    usage.add_argument("--by", choices=["key", "model", "day"], help="group the totals")
    usage.add_argument(
        "--blocked", action="store_true", help="only replies a guardrail policy blocked, per key and rule"
    )
    usage.set_defaults(func=_command(_usage))
