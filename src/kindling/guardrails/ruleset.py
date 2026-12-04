"""Rule sets: named lists of regular expressions, shipped as TOML files in `rulesets/`, that decide
whether a model's reply may reach the person who asked. Plain pattern matching: no model, no network."""

from __future__ import annotations

import re
import tomllib
import unicodedata
from dataclasses import dataclass
from functools import cache
from importlib import resources
from typing import Any

_NAME = re.compile(r"[a-z0-9][a-z0-9_-]*")
_WORD_REF = re.compile(r"\{([a-z_][a-z0-9_]*)\}")  # `{cond}`; regex quantifiers like {0,3} never match this
_FLAGS = re.IGNORECASE  # str patterns are Unicode-aware already

# Characters WhatsApp and phone keyboards send that would let a phrase slip past a pattern.
_TRANSLATE = str.maketrans(
    {
        "‘": "'",
        "’": "'",
        "‚": "'",
        "‛": "'",
        "′": "'",
        "“": '"',
        "”": '"',
        "„": '"',
        "‟": '"',
        "″": '"',
        # Invisible characters that split a word without showing: drop them.
        "​": None,
        "‌": None,
        "‍": None,
        "⁠": None,
        "﻿": None,
        "­": None,
    }
)
_LINE_BREAK = re.compile(r"\s*\n\s*")
_SPACES = re.compile(r"[^\S\n]+")


class UnknownRuleSet(ValueError):
    """A rule set or safety rule name that Kindling does not ship. The message names the ones it does."""


class InvalidRuleSet(ValueError):
    """A shipped rule set file that is malformed: a bug in Kindling, caught by the tests."""


def normalise(text: str) -> str:
    """The form both patterns and replies are matched in. NFKC folds non-breaking and other odd spaces,
    full-width letters and composed/decomposed Devanagari (nukta) to one spelling; curly quotes become
    straight ones; runs of whitespace collapse to one space, or one newline if they held a line break."""
    text = unicodedata.normalize("NFKC", text).translate(_TRANSLATE)
    text = _LINE_BREAK.sub("\n", text)
    return _SPACES.sub(" ", text).strip()


@dataclass(frozen=True)
class Rule:
    name: str
    patterns: tuple[re.Pattern[str], ...]
    unless: tuple[re.Pattern[str], ...] = ()

    def matches(self, text: str) -> bool:
        """True when some pattern matches at a place no `unless` match covers.

        `unless` excuses one occurrence, not the whole reply: "You have dengue. You have an appointment
        at 10:15." is still blocked, although "You have an appointment" is an `unless`."""
        excused = [m.span() for u in self.unless for m in u.finditer(text)]
        for pattern in self.patterns:
            pos = 0
            while (m := pattern.search(text, pos)) is not None:
                if not any(start <= m.start() and m.end() <= end for start, end in excused):
                    return True
                pos = m.start() + 1  # an excused hit may hide a real one that starts inside it
        return False


@dataclass(frozen=True)
class RuleSet:
    name: str
    description: str
    fallback: str
    emergency_message: str
    emergency_terms: tuple[re.Pattern[str], ...]
    rules: tuple[Rule, ...]

    def check(self, text: str) -> str | None:
        """The name of the first rule the text breaks, or None if it may be sent."""
        text = normalise(text)
        for rule in self.rules:
            if rule.matches(text):
                return rule.name
        return None

    def is_emergency(self, text: str) -> bool:
        text = normalise(text)
        return any(term.search(text) for term in self.emergency_terms)

    @classmethod
    def parse(cls, name: str, raw: dict[str, Any]) -> RuleSet:
        def text(key: str) -> str:
            value = raw.get(key)
            if not isinstance(value, str) or not value.strip():
                raise InvalidRuleSet(f"rule set {name!r}: {key} must be a non-empty string")
            return value.strip()

        raw_words = raw.get("words", {})
        if not isinstance(raw_words, dict) or not all(isinstance(v, str) for v in raw_words.values()):
            raise InvalidRuleSet(f"rule set {name!r}: [words] must map names to pattern strings")
        # A word list may use the ones defined above it, never later ones, so there are no cycles.
        words: dict[str, str] = {}
        for key, value in raw_words.items():
            words[key] = _expand(value, words, f"{name}: words.{key}")

        def compile_all(values: Any, where: str, *, required: bool) -> tuple[re.Pattern[str], ...]:
            if values is None and not required:
                return ()
            if not isinstance(values, list) or not values or not all(isinstance(v, str) for v in values):
                raise InvalidRuleSet(f"rule set {name!r}: {where} must be a non-empty list of strings")
            return tuple(_compile(v, words, f"{name}: {where}") for v in values)

        rules = []
        for i, entry in enumerate(raw.get("rules") or []):
            rule_name = entry.get("name") if isinstance(entry, dict) else None
            if not isinstance(rule_name, str) or not _NAME.fullmatch(rule_name) or rule_name == "emergency":
                raise InvalidRuleSet(f"rule set {name!r}: rules[{i}] needs a lowercase name other than 'emergency'")
            rules.append(
                Rule(
                    name=rule_name,
                    patterns=compile_all(entry.get("patterns"), f"rule {rule_name} patterns", required=True),
                    unless=compile_all(entry.get("unless"), f"rule {rule_name} unless", required=False),
                )
            )
        if not rules:
            raise InvalidRuleSet(f"rule set {name!r} has no [[rules]]")
        return cls(
            name=name,
            description=text("description"),
            fallback=text("fallback"),
            emergency_message=text("emergency_message"),
            emergency_terms=compile_all(raw.get("emergency_terms"), "emergency_terms", required=False),
            rules=tuple(rules),
        )


def _expand(pattern: str, words: dict[str, str], where: str) -> str:
    """Replace `{name}` with the word list's pattern, as a group. Normalised like the text it will meet,
    so a Devanagari nukta is spelled the same way in both."""

    def one(m: re.Match[str]) -> str:
        if m.group(1) not in words:
            raise InvalidRuleSet(f"{where}: unknown word list {{{m.group(1)}}} in {pattern!r}")
        return f"(?:{words[m.group(1)]})"

    return _WORD_REF.sub(one, unicodedata.normalize("NFKC", pattern))


def _compile(pattern: str, words: dict[str, str], where: str) -> re.Pattern[str]:
    source = _expand(pattern, words, where)
    try:
        return re.compile(source, _FLAGS)
    except re.error as e:
        raise InvalidRuleSet(f"{where}: {e} in {pattern!r}") from None


# -- shipped files --------------------------------------------------------------------------------


def _names(folder: str, suffix: str) -> list[str]:
    root = resources.files(__package__).joinpath(folder)
    return sorted(
        entry.name.removesuffix(suffix)
        for entry in root.iterdir()
        if entry.name.endswith(suffix) and _NAME.fullmatch(entry.name.removesuffix(suffix))
    )


def _read(folder: str, suffix: str, name: str, kind: str) -> str:
    names = _names(folder, suffix)
    if name not in names:  # also keeps names like "../x" from reaching the file system
        raise UnknownRuleSet(f"unknown {kind} {name!r}; available: {', '.join(names) or 'none'}")
    return resources.files(__package__).joinpath(folder, name + suffix).read_text(encoding="utf-8")


def available() -> list[str]:
    """Names of the rule sets Kindling ships."""
    return _names("rulesets", ".toml")


@cache
def load(name: str) -> RuleSet:
    """A shipped rule set, compiled once per process. Raises UnknownRuleSet naming the available ones."""
    return RuleSet.parse(name, tomllib.loads(_read("rulesets", ".toml", name, "rule set")))


def available_rules() -> list[str]:
    """Names of the safety rules (system prompt texts) Kindling ships."""
    return _names("rules", ".md")


@cache
def load_rule(name: str) -> str:
    """A shipped safety rule's text, stripped, so it is byte-identical on every call (prompt caching)."""
    return _read("rules", ".md", name, "safety rule").strip()
