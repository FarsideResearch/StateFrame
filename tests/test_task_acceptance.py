"""Deterministic acceptance extraction and host verification for no-check tasks."""
from __future__ import annotations

from pathlib import Path

from stateframe.engine.kernel_task_acceptance import (
    AcceptanceItem, extract_acceptance, summarize, verify_host)


def _kinds(items, kind):
    return [i for i in items if i.kind == kind]


def test_create_readme_yields_exists_and_parses():
    items = extract_acceptance("Create README.md with two paragraphs", [])
    assert any(i.path == "README.md" for i in _kinds(items, "file_exists"))
    assert any(i.path == "README.md" for i in _kinds(items, "parses"))
    assert all(isinstance(i, AcceptanceItem) for i in items)
    assert all(i.verify in {"host", "attested"} for i in items)


def test_quoted_literal_becomes_contains():
    brief = 'notes.md must say "ship on Friday"'
    items = extract_acceptance(brief, ["notes.md"])
    hits = [i for i in _kinds(items, "contains") if i.path == "notes.md"]
    assert hits and hits[0].literal == "ship on Friday" and hits[0].verify == "host"


def test_replace_port_yields_absent_and_contains():
    brief = "replace the stale port `8010` with `8012` in docs/deploy.md"
    items = extract_acceptance(brief, ["docs/deploy.md"])
    assert any(i.literal == "8010" and i.path == "docs/deploy.md" for i in _kinds(items, "absent"))
    assert any(i.literal == "8012" and i.path == "docs/deploy.md" for i in _kinds(items, "contains"))


def test_command_only_when_literally_in_backticks_and_must_pass():
    items = extract_acceptance("the command `python -m pytest -q` must pass", [])
    cmds = _kinds(items, "command_ok")
    assert [c.command for c in cmds] == ["python -m pytest -q"]
    assert cmds[0].verify == "host"


def test_command_never_invented():
    for brief in ("make it nicer", "make sure the tests run", "run `ls` once for me"):
        assert not _kinds(extract_acceptance(brief, ["a.py"]), "command_ok"), brief


def test_vague_brief_is_attested_with_no_host_items_beyond_parses():
    items = extract_acceptance("organize this folder", [])
    assert any(i.verify == "attested" and i.kind == "attested" for i in items)
    assert all(i.kind == "parses" for i in items if i.verify == "host")


def test_span_slices_equal_source_text():
    brief = 'Create README.md and notes.md must say "ship on Friday"'
    for item in extract_acceptance(brief, []):
        start, end = item.span
        assert 0 <= start <= end <= len(brief.encode("utf-8"))
        assert brief.encode("utf-8")[start:end].decode("utf-8")
        assert item.text


def test_span_is_byte_offsets_with_non_ascii():
    brief = 'Écrire "café" dans notes.md; notes.md must say "ship on Friday"'
    raw = brief.encode("utf-8")
    items = _kinds(extract_acceptance(brief, []), "contains")
    assert items
    for item in items:
        assert item.literal.encode("utf-8") in raw[item.span[0]:item.span[1]]


def test_deterministic():
    brief = "Create README.md; replace `8010` with `8012` in docs/deploy.md"
    assert extract_acceptance(brief, ["docs/deploy.md"]) == extract_acceptance(brief, ["docs/deploy.md"])


def test_ids_unique():
    items = extract_acceptance('Create a.md and b.md; a.md must say "x"', [])
    ids = [i.id for i in items]
    assert len(ids) == len(set(ids))


def _parse_item(path):
    return AcceptanceItem(id="p1", text="parses", verify="host", kind="parses", path=path,
                          literal=None, command=None, span=(0, 0))


def test_parses_json_toml_yaml_py_sh(tmp_path):
    good = {"a.json": '{"a": 1}', "a.toml": 'a = 1\n', "a.yaml": "a: 1\n",
            "a.py": "x = 1\n", "a.sh": "echo hi\n"}
    bad = {"b.json": '{"a": ', "b.toml": "a = = 1\n", "b.yaml": "a: [1\n",
           "b.py": "def (:\n", "b.sh": "if then\n"}
    for name, text in {**good, **bad}.items():
        (tmp_path / name).write_text(text)
    for name in good:
        res = verify_host([_parse_item(name)], tmp_path, [name])
        assert res[0]["passed"] is True, name
    for name in bad:
        res = verify_host([_parse_item(name)], tmp_path, [name])
        assert res[0]["passed"] is False, name


def test_parses_applies_to_every_changed_file_even_if_unnamed(tmp_path):
    (tmp_path / "stray.json").write_text("{broken")
    items = extract_acceptance("organize this folder", [])
    results = verify_host(items, tmp_path, ["stray.json"])
    assert any(r["passed"] is False for r in results)
    assert summarize(results)["host_passed"] < summarize(results)["host_total"]


def test_verify_host_contains_absent_exists(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/deploy.md").write_text("port 8012\n")
    brief = "replace the stale port `8010` with `8012` in docs/deploy.md"
    items = extract_acceptance(brief, ["docs/deploy.md"])
    results = verify_host(items, tmp_path, ["docs/deploy.md"])
    by_id = {r["id"]: r for r in results}
    for item in items:
        if item.verify == "host":
            assert by_id[item.id]["passed"] is True, item
    (tmp_path / "docs/deploy.md").write_text("port 8010\n")
    results = verify_host(items, tmp_path, ["docs/deploy.md"])
    assert any(r["passed"] is False for r in results)


def test_attested_items_have_no_host_result(tmp_path):
    items = extract_acceptance("organize this folder", [])
    results = verify_host(items, tmp_path, [])
    attested = {i.id for i in items if i.verify == "attested"}
    assert attested
    assert all(r["passed"] is None for r in results if r["id"] in attested)
    summary = summarize(results)
    assert summary["attested"] == len(attested)
    assert set(summary) >= {"host_total", "host_passed", "attested"}


def test_summarize_counts():
    results = [{"id": "a", "passed": True, "detail": ""}, {"id": "b", "passed": False, "detail": ""},
               {"id": "c", "passed": None, "detail": ""}]
    assert summarize(results) == {"host_total": 2, "host_passed": 1, "attested": 1}
