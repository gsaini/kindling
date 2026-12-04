"""A key's guardrail policy and the two helpers every chat endpoint calls: `apply_policy` before the
model runs, and `ReplyGuard` before any reply text is released."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from ..llm.base import Message
from .ruleset import RuleSet

EMERGENCY = "emergency"  # the blocked_rule recorded when the emergency message replaces a reply


@dataclass(frozen=True)
class Policy:
    """Resolved from an API key once per request. Every part is optional."""

    # Placed at the very start of the system prompt. Kept out of repr: custom rule text is the key's own.
    rule_text: str | None = field(default=None, repr=False)
    filter: RuleSet | None = None  # checks each text reply before release
    max_reply_tokens: int | None = None  # caps the client's num_predict


def _text_parts(content: Any) -> str:
    """Message content as text: a string, or the text parts of a content list (images/audio skipped)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            part["text"]
            for part in content
            if isinstance(part, dict)
            and part.get("type") in ("text", "input_text")
            and isinstance(part.get("text"), str)
        )
    return ""


def newest_user_text(messages: Sequence[Message]) -> str:
    """The text of the last user message, or "" if there is none. This is what emergencies are decided from."""
    for message in reversed(messages):
        if message.get("role") == "user":
            return _text_parts(message.get("content"))
    return ""


def apply_policy(
    messages: list[Message], options: dict[str, Any] | None, policy: Policy | None
) -> tuple[list[Message], dict[str, Any] | None]:
    """Put the policy's rule at the start of the system prompt and cap the reply length.

    With no policy, the very same objects come back. Otherwise new containers are returned and the
    caller's list, messages and options are never changed.

    The rule goes into the system message at the top, merged as `rule + "\\n\\n" + existing`, because
    chat templates (Nemotron's included) expect at most one system message, first. If the first message
    is not a system message, the rule is inserted as one, so a client can never move it out of first place.
    """
    if policy is None:
        return messages, options

    out_messages: list[Message] = list(messages)
    if policy.rule_text:
        first = out_messages[0] if out_messages else None
        if first is not None and first.get("role") == "system":
            # Content parts are only expected in user messages; a system list is reduced to its text.
            existing = _text_parts(first.get("content"))
            content = f"{policy.rule_text}\n\n{existing}" if existing.strip() else policy.rule_text
            out_messages[0] = {**first, "content": content}
        else:
            out_messages.insert(0, {"role": "system", "content": policy.rule_text})

    out_options = dict(options) if options is not None else None
    if policy.max_reply_tokens:
        out_options = out_options or {}
        asked = out_options.get("num_predict")
        # Ollama reads -1 (and -2) as "no limit", so anything not positive counts as no request.
        if not isinstance(asked, int) or isinstance(asked, bool) or asked <= 0 or asked > policy.max_reply_tokens:
            out_options["num_predict"] = policy.max_reply_tokens
    return out_messages, out_options


class ReplyGuard:
    """Decides what reply text may be released for one request.

    The emergency decision is made once, here, from the newest user message only, so every text reply
    in the request (each agent step, and the call after a client's tool round-trip) gets the same answer.
    """

    def __init__(self, policy: Policy | None, newest_user_text: str) -> None:
        self.filter = policy.filter if policy else None
        self.emergency = self.filter is not None and self.filter.is_emergency(newest_user_text)
        self.blocked_rule: str | None = None  # the first rule that blocked a reply in this request, for usage

    @property
    def active(self) -> bool:
        """Whether replies must be held back and checked (a filter is set)."""
        return self.filter is not None

    def release(self, text: str) -> tuple[str, str | None]:
        """(text to send, rule that blocked it or None). Empty text stays empty: a step that only calls
        a tool has no reply to replace, so the caller decides what an empty final reply means."""
        if self.filter is None or not text.strip():
            return text, None
        if self.emergency:
            rule: str | None = EMERGENCY
        else:
            rule = self.filter.check(text)
        if rule is None:
            return text, None
        self.blocked_rule = self.blocked_rule or rule
        return (self.filter.emergency_message if rule == EMERGENCY else self.filter.fallback), rule
