"""Guardrails: per-key safety rules, output filters and reply-length caps.

Rule sets live in `rulesets/<name>.toml` and safety rule texts in `rules/<name>.md`, both shipped
inside the package."""

from __future__ import annotations

from .policy import EMERGENCY, Policy, ReplyGuard, apply_policy, newest_user_text
from .ruleset import (
    InvalidRuleSet,
    Rule,
    RuleSet,
    UnknownRuleSet,
    available,
    available_rules,
    load,
    load_rule,
    normalise,
)

__all__ = [
    "EMERGENCY",
    "InvalidRuleSet",
    "Policy",
    "ReplyGuard",
    "Rule",
    "RuleSet",
    "UnknownRuleSet",
    "apply_policy",
    "available",
    "available_rules",
    "load",
    "load_rule",
    "newest_user_text",
    "normalise",
]
