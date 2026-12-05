"""Label generated test evidence using only the issue and current public sources."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

if __package__:
    from .kernel_testmaker_domain import domain_label
    from .kernel_testmaker_exec import (
        INTERFACE_EXCEPTIONS,
        ExecResult,
        TestOutcome,
        Verdict,
    )
else:
    from kernel_testmaker_domain import domain_label
    from kernel_testmaker_exec import (
        INTERFACE_EXCEPTIONS,
        ExecResult,
        TestOutcome,
        Verdict,
    )

_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_WORD_SEPARATOR = re.compile(r"[\s_-]+")


def _spellings(text: str) -> tuple[str, str]:
    return text.casefold(), _CAMEL_BOUNDARY.sub("_", text).casefold()


@dataclass(frozen=True)
class InterfaceSources:
    """Public names and text that can ground a missing interface."""

    issue_text: str
    visible_text: str
    repo_names: set[str]
    clause_text: str | None = None

    @cached_property
    def _text_spellings(self) -> tuple[tuple[str, tuple[str, str]], ...]:
        return (
            ("issue", _spellings(self.issue_text)),
            ("visible", _spellings(self.visible_text)),
        )

    @cached_property
    def _repo_spellings(self) -> frozenset[str]:
        return frozenset(
            spelling
            for name in self.repo_names
            for literal, words in (_spellings(name),)
            for spelling in (literal, _WORD_SEPARATOR.sub("_", words))
        )

    def sources_for(self, name: str) -> tuple[str, ...]:
        """Find a whole name with case, separator, and CamelCase normalization."""
        literal, words = _spellings(name)
        if not literal.strip():
            return ()
        phrase = r"[\s_-]+".join(map(re.escape, _WORD_SEPARATOR.split(words)))
        pattern = re.compile(rf"(?<!\w)(?:{re.escape(literal)}|{phrase})(?!\w)")
        matches = [
            source
            for source, spellings in self._text_spellings
            if any(map(pattern.search, spellings))
        ]
        if (
            literal in self._repo_spellings
            or _WORD_SEPARATOR.sub("_", words) in self._repo_spellings
        ):
            matches.append("repo")
        return tuple(matches)


@dataclass(frozen=True)
class LabeledTest:
    """A function verdict with its filter labels and admission decision."""

    gen: str
    name: str
    obligation: int | None
    verdict: Verdict
    exc_type: str
    f_iface: str
    iface_src: str
    f_agree: str
    f_visible: str
    kept: bool
    f_domain_err: str = "UNKNOWN"


def _interface(test: TestOutcome, sources: InterfaceSources) -> tuple[str, str]:
    if test.verdict != "RED" or test.exc_type not in INTERFACE_EXCEPTIONS:
        return "N", ""
    if not test.iface_name:
        return "UNKNOWN", ""
    matches = sources.sources_for(test.iface_name)
    return ("named", ";".join(matches)) if matches else ("invented", "")


def _agreement(test: TestOutcome, peers: ExecResult | None) -> str:
    if test.verdict != "RED":
        return "N"
    if (
        not test.single_node
        or test.obligation is None
        or peers is None
        or not peers.complete
    ):
        return "UNKNOWN"
    if any(
        peer.obligation == test.obligation
        and peer.verdict == "RED"
        and peer.single_node
        and peer.exc_type not in INTERFACE_EXCEPTIONS
        for peer in peers.tests
    ):
        return "Y"
    return "UNKNOWN" if any(peer.obligation is None for peer in peers.tests) else "N"


def label(
    results: dict[str, ExecResult],
    contradicts: set[str] | None,
    sources: InterfaceSources,
) -> list[LabeledTest]:
    """Label every function in generation and name order, then apply the selected filter."""
    mode = (
        os.environ.get("STATEFRAME_TESTMAKER_FILTER", "").strip().lower() or "lenient"
    )
    if mode not in {"lenient", "strict"}:
        raise ValueError("STATEFRAME_TESTMAKER_FILTER must be lenient or strict")

    labeled = []
    for gen, other in (("a", "b"), ("b", "a")):
        result = results.get(gen)
        if result is None:
            continue
        peers = results.get(other)
        for test in sorted(result.tests, key=lambda row: row.name):
            f_iface, iface_src = _interface(test, sources)
            f_agree = _agreement(test, peers)
            f_visible = "UNKNOWN"
            if test.verdict == "RED" and contradicts is not None:
                if test.name in contradicts:
                    f_visible = "Y"
                elif sources.visible_text.strip():
                    f_visible = "N"
            if mode == "strict":
                accepted = f_iface in {"N", "named"} and f_agree == "Y"
            else:
                accepted = not (f_agree == "N" and f_iface == "named")
            f_domain_err = (
                domain_label(
                    test.domain_inputs,
                    sources.issue_text
                    if sources.clause_text is None
                    else sources.clause_text,
                )
                if test.verdict == "RED"
                else "N"
            )
            if mode == "lenient" and f_domain_err == "Y":
                accepted = False
            kept = test.verdict == "RED" and f_visible != "Y" and accepted
            labeled.append(
                LabeledTest(
                    gen,
                    test.name,
                    test.obligation,
                    test.verdict,
                    test.exc_type,
                    f_iface,
                    iface_src,
                    f_agree,
                    f_visible,
                    kept,
                    f_domain_err,
                )
            )
    return labeled


def precision_refusal(
    candidate: Mapping[str, object], workspace: Path, issue_text: str
) -> str | None:
    """Check an otherwise kept atom against the snapshot on which it ran."""
    validity = candidate.get("validity")
    if not isinstance(validity, Mapping) or validity.get("kept") is not True:
        return None
    if (
        os.environ.get("STATEFRAME_TESTMAKER_CONSTRUCTION_CHECK", "on").strip().lower()
        or "on"
    ) != "on":
        return None
    if __package__:
        from .kernel_testmaker_construction import construction_refusal
    else:
        from kernel_testmaker_construction import construction_refusal
    return construction_refusal(candidate, workspace, issue_text)
