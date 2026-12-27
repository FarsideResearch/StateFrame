"""Explicit module bindings can make a joined behavior target ambiguous."""

import pytest
from test_green_partial_done_joined_authority import FIRST, OWNER, _assert_submission
from test_green_partial_done_joined_authority import bind_joined as _joined_fixture

bind_joined = _joined_fixture


@pytest.mark.parametrize(
    "source",
    [
        pytest.param("from tomllib import loads as parse_config\n", id="from-alias"),
        pytest.param("from compat import parse_config\n", id="from-direct"),
        pytest.param("import vendor.parsers as parse_config\n", id="import-alias"),
        pytest.param("import parse_config.adapters\n", id="import-top-level"),
        pytest.param("from tomllib import loads\nparse_config = loads\n", id="assignment"),
        pytest.param("alias = parse_config = chosen\n", id="chained-assignment"),
        pytest.param("default, *parse_config = choices\n", id="destructured-assignment"),
        pytest.param("parse_config: Parser = chosen\n", id="annotated-assignment"),
        pytest.param("parse_config += extension\n", id="augmented-assignment"),
        pytest.param("if LEGACY:\n    from compat import parse_config\n", id="conditional-import"),
        pytest.param("try:\n    start()\nexcept ImportError:\n    parse_config = fallback\n", id="conditional-assignment"),
    ],
)
def test_module_binding_competes_with_explicit_definition(bind_joined, source):
    runtime = bind_joined(FIRST, "preserve input order", extra_sources={FIRST: source})
    _assert_submission(runtime, [])


@pytest.mark.parametrize(
    "source",
    [
        pytest.param("from tomllib import loads\n", id="unrelated-import"),
        pytest.param("from compat import parse_config as fallback\n", id="different-local-name"),
        pytest.param("import vendor.parse_config\n", id="different-top-level-name"),
        pytest.param("parse_config: Parser\n", id="annotation-without-value"),
        pytest.param("settings.parse_config = chosen\n", id="attribute-store"),
        pytest.param("table[parse_config] = chosen\n", id="subscript-store"),
        pytest.param("def load():\n    from compat import parse_config\n", id="function-local"),
        pytest.param("class Settings:\n    parse_config = chosen\n", id="class-local"),
    ],
)
def test_nonmodule_binding_preserves_independent_edit(bind_joined, source):
    runtime = bind_joined(FIRST, "preserve input order", extra_sources={FIRST: source})
    _assert_submission(runtime, [FIRST])


def test_rebinding_an_explicit_owner_withholds_inference(bind_joined):
    source = "def parse_config(rows):\n    return rows\n\nparse_config = legacy_parser\n"
    runtime = bind_joined(FIRST, "preserve input order", extra_sources={OWNER: source})
    _assert_submission(runtime, [])


@pytest.mark.parametrize("source", ["from compat import parse_config\n", "parse_config = chosen\n"])
def test_nondeclaration_cannot_establish_independence(bind_joined, source):
    runtime = bind_joined(FIRST, "preserve input order", extra_sources={OWNER: source})
    _assert_submission(runtime, [])
