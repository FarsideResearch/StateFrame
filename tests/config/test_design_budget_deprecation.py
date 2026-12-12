"""The retired design reasoning budget is still accepted but warns once on stderr when set."""
from __future__ import annotations

import pytest

from stateframe.config import resolver

KEY = "design_reasoning_budget_tokens"


@pytest.fixture(autouse=True)
def _fresh_warning(monkeypatch):
    monkeypatch.setattr(resolver, "_no_effect_warned", False)


def _resolve(**kwargs):
    ambient = kwargs.pop("ambient", {})
    return resolver.resolve_reasoning_budget(kwargs.pop("flag", None), ambient, {}, {}, key=KEY)


def test_unset_budget_is_silent(capsys):
    assert _resolve()["source"] == "default"
    assert capsys.readouterr().err == ""


def test_set_budget_warns_once_and_keeps_its_value(capsys):
    env, _ = resolver.REASONING_BUDGET_SETTINGS[KEY]
    first = _resolve(ambient={env: "512"})
    second = _resolve(flag=256)
    err = capsys.readouterr().err
    assert (first["value"], second["value"]) == (512, 256)
    assert err.count("deprecated") == 1 and KEY in err and env in err


def test_other_budgets_never_warn(capsys):
    env, _ = resolver.REASONING_BUDGET_SETTINGS["spec_reasoning_budget_tokens"]
    resolver.resolve_reasoning_budget(None, {env: "512"}, {}, {}, key="spec_reasoning_budget_tokens")
    assert capsys.readouterr().err == ""
