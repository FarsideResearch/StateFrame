"""Which reasons a replaced request recording may give. Reads a header row and compares no request."""
import re
import subprocess

import _off_wire_pin
import pytest


@pytest.mark.parametrize(("row", "accepted"), [
    ({"release": "NEWEST", "change": "a notice changed"}, True),
    ({"release": "PINNED", "change": "a notice changed"}, False),
    ({"release": "9.9.9", "change": "a notice changed"}, False),
    ({"release": "NEWEST", "change": " "}, False),
    ({"release": "NEWEST"}, False),
    ({"commit": "0000000000", "change": "a notice changed"}, False),
], ids=["this-release", "pinned-release", "unknown-release", "no-reason", "no-change", "unknown-commit"])
def test_a_recapture_names_its_release_or_a_known_commit(monkeypatch, row, accepted):
    commit, version = _off_wire_pin.release_pin()
    if "commit" in row:  # a copy without history cannot look the commit up and accepts the row's shape
        known = subprocess.run(["git", "-C", str(_off_wire_pin.ROOT), "cat-file", "-e", f"{commit}^{{commit}}"],
                               capture_output=True, check=False).returncode == 0
        accepted = not known
    newest = re.search(r"^## (\S+)", (_off_wire_pin.ROOT / "CHANGELOG.md").read_text(encoding="utf-8"), re.M)[1]
    row = {key: {"NEWEST": newest, "PINNED": version}.get(value, value) for key, value in row.items()}
    monkeypatch.setattr(_off_wire_pin, "header", lambda: {
        "release_commit": commit, "release_version": version, "recaptures": [row]})
    if accepted:
        assert _off_wire_pin.check_header() == (commit, version)
    else:
        with pytest.raises(AssertionError):
            _off_wire_pin.check_header()
