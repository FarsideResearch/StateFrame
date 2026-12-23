"""Definition edits must preserve matching text outside the selected node."""

import pytest

from stateframe.engine.probes import react_repair


@pytest.fixture()
def apply(tmp_path, monkeypatch):
    for key, mode in {
        "STATEFRAME_TOKENLAB_EDIT_HARDENING": "on",
        "STATEFRAME_EMPIRICAL_FIXES": "on",
        "STATEFRAME_BOUNDARY_CHECKS": "on",
        "STATEFRAME_JQ_CLASS_EDIT": "on",
        "STATEFRAME_INFLIGHT_FIXES": "on",
        "STATEFRAME_JQ_FINISH": "off",
        "STATEFRAME_FRAME_EDIT_INTEGRITY": "off",
        "STATEFRAME_EDIT_NORMALIZATION": "off",
    }.items():
        monkeypatch.setenv(key, mode)
    path = tmp_path / "convert.py"
    outputs = []

    def capture(target, candidate, **_kwargs):
        assert target == path
        outputs.append(candidate)
        return False, "captured"

    monkeypatch.setattr(react_repair, "_effect_write", capture)

    def invoke(source, payload, *, name="size", seen=None):
        from kernel_model_read_revisions import ModelReadRevisionLedger, revision_of

        with path.open("xb") as stream:
            stream.write(source.encode())
        ledger = ModelReadRevisionLedger()
        ledger.observe_read(tmp_path, path, revision_of((source if seen is None else seen).encode()))
        note = react_repair.replace_fn(
            path, name, payload, root=tmp_path, multi_file=True, model_read_revisions=ledger
        )
        assert path.read_bytes() == source.encode()
        assert len(outputs) == int(note == "captured")
        return (outputs[0] if outputs else None), note

    return invoke


OLD = "def size(x): return x"
NEW = "def size(x): return len(x)"


@pytest.mark.parametrize(
    "before,after",
    [
        (f'guide = """\n{OLD}\n"""\n', ""),
        (f"def earlier():\n    {OLD}\n    return size\n", ""),
        (f"# {OLD}\n", f"# {OLD}\n"),
        (f"class Proxy:\n    {OLD} * 3\n", ""),
        ("", f"# {OLD}\n"),
        ("", ""),
    ],
)
def test_edit_changes_only_selected_top_level_function(apply, before, after):
    candidate, _ = apply(before + OLD + "\n" + after, NEW)
    assert candidate == before + NEW + "\n" + after


@pytest.mark.parametrize("ending", ["\n", "\r", "\r\n"])
@pytest.mark.parametrize("integrity", ["on", "off"])
def test_preserve_end_of_line_and_utf8_suffix(apply, ending, monkeypatch, integrity):
    monkeypatch.setenv("STATEFRAME_FRAME_EDIT_INTEGRITY", integrity)
    name = "async def size(x): return '€'"
    prefix = f"# {name}{ending}note = 'a\u2028b'{ending}"
    suffix = "  # keep" + ending
    payload = "async def size(x): return x"
    candidate, _ = apply(prefix + name + suffix, payload)
    assert candidate == prefix + payload + suffix


def test_qualified_sibling_method(apply):
    first = f"class First:\n    {OLD}\n"
    second = f"class Second:\n    {OLD}\n"
    payload = "def size(x):\n    return len(x)"
    candidate, _ = apply(first + second, payload, name="Second.size")
    assert candidate == first + "class Second:\n    def size(x):\n        return len(x)\n"


@pytest.mark.parametrize("integrity", ["on", "off"])
def test_decorator_ownership_does_not_change(apply, monkeypatch, integrity):
    monkeypatch.setenv("STATEFRAME_FRAME_EDIT_INTEGRITY", integrity)
    prefix = 'example = """\n@memo\n' + OLD + '\n"""\n'
    source = prefix + "@memo\n" + OLD + "\n"
    payload = ("@memo\n" if integrity == "on" else "") + NEW
    candidate, _ = apply(source, payload)
    assert candidate == prefix + "@memo\n" + NEW + "\n"


@pytest.mark.parametrize("ending", ["\n", "\r", "\r\n"])
def test_parenthesized_decorator_uses_actual_at_token(apply, monkeypatch, ending):
    monkeypatch.setenv("STATEFRAME_FRAME_EDIT_INTEGRITY", "on")
    prefix = "# @memo\nprevious = 'é'\n".replace("\n", ending)
    decorated = ending.join(["@(", "    # comment with @", "    memo", ")", OLD])
    candidate, _ = apply(prefix + decorated + ending, "@memo\n" + NEW)
    assert candidate == prefix + "@memo" + ending + NEW + ending


@pytest.mark.parametrize(
    "payload,seen,reason",
    [
        (OLD, None, "NO-OP"),
        (NEW, OLD + "\n", "changed since your last read"),
        ("def size(", None, "REJECTED"),
        ("def absent(x): return x", None, "absent"),
    ],
)
def test_unchanged_refusals(apply, payload, seen, reason):
    candidate, note = apply(f"# {OLD}\n{OLD}\n", payload, seen=seen)
    assert candidate is None and reason in note
