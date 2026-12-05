"""Private, opt-in candidate snapshots for predeclared budget curves."""
from __future__ import annotations

import base64
import difflib
import hashlib
import json
import os
import re
from collections.abc import Mapping
from pathlib import Path

from kernel_information_policy import text_hash

_PROPOSAL_BOUNDARY = re.compile(r"([0-9]{4,16})(?:\.final-import)?\.json")


def delivery_record(capture: Path) -> Path:
    return capture.parent.parent / f".last-green-delivery-{capture.stem}.json"


def _retained_green_record(capture: Path) -> Path:
    return capture.with_name(f".retained-green-{capture.stem}.json")


def _green_receipt(capture: Path, receipt_id: str, retained: str) -> dict[str, str]:
    with capture.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"capture": capture.name, "capture_sha256": checksum,
            "receipt_id": receipt_id, "retained_capture": retained}


def retained_green_receipt(capture: Path) -> str | None:
    """Read the receipt persisted when a capture first passed the full public check."""
    from kernel_workspace_candidate import read_mirror

    try:
        record = json.loads(read_mirror(_retained_green_record(capture), limit=4096))
    except FileNotFoundError:
        return None
    receipt_id = record.get("receipt_id") if isinstance(record, dict) else None
    if not isinstance(receipt_id, str) or not receipt_id or record != _green_receipt(capture, receipt_id, capture.name):
        raise ValueError("retained public check receipt does not match its capture")
    return receipt_id


class CandidateDelivery:
    """Retain passing proposals and publish the selected tree at the normal final index."""

    def __init__(self, destination: str, row: dict, *, runtime: object = None):
        self.destination = destination
        self.row = row
        self.runtime = runtime
        self.next_index = 0
        self.green: tuple[int, tuple[str, ...], int] | None = None
        self.fields: dict[str, object] = {}

    def capture(self, root: Path, minimum_index: int) -> int:
        index = max(self.next_index, minimum_index)
        options = {}
        if getattr(self.runtime, "_blind_witness_state", None):
            from kernel_blind_witness import witness_product_ownership

            if owned := witness_product_ownership(self.runtime):
                options["private_witnesses"] = owned
        capture_candidate(self.destination, root, self.row, index, **options)
        self.next_index = index + 1
        return index

    def remember(self, root: Path, receipts: tuple[str, ...], changed: int) -> None:
        if self.green is not None and self.green[1] == receipts:
            return
        from kernel_workspace_candidate import canonical, write_mirror

        index = self.capture(root, 0)
        capture = Path(self.destination) / f"{index:04d}.json"
        write_mirror(_retained_green_record(capture), canonical(_green_receipt(capture, receipts[-1], capture.name)))
        self.green = (index, receipts, changed)

    def snapshot(self) -> dict[str, object]:
        return {"next_index": self.next_index, "green": self.green}

    @staticmethod
    def decode_snapshot(state: object) -> tuple[int, tuple[int, tuple[str, ...], int]]:
        if not isinstance(state, Mapping):
            raise TypeError("candidate delivery snapshot must be a mapping")
        index, green = state.get("next_index"), state.get("green")
        if type(index) is not int or index < 1:
            raise ValueError("invalid candidate delivery index")
        if (not isinstance(green, (list, tuple)) or len(green) != 3
                or type(green[0]) is not int or not 0 <= green[0] < index
                or not isinstance(green[1], (list, tuple)) or not green[1]
                or not all(isinstance(item, str) and item for item in green[1])
                or type(green[2]) is not int or green[2] < 0):
            raise ValueError("invalid retained public green capture")
        return index, (green[0], tuple(green[1]), green[2])

    def restore(self, state: object) -> None:
        self.next_index, self.green = self.decode_snapshot(state)

    def capture_latest(self, root: Path, minimum_index: int) -> int:
        index = self.capture(root, minimum_index)
        self.fields = {"delivered": "latest", "receipt_id": None, "capture_index": index}
        return index

    def publish(self, root: Path, minimum_index: int, *, accepted: bool) -> int:
        if accepted or self.green is None:
            return self.capture_latest(root, minimum_index)
        from kernel_workspace_candidate import canonical, write_mirror

        folder = Path(self.destination).resolve()
        # Terminal import can reserve and write a boundary after the last loop capture.
        last_index = max((int(match[1]) for entry in folder.iterdir()
                          if (match := _PROPOSAL_BOUNDARY.fullmatch(entry.name))), default=-1)
        index = max(self.next_index, minimum_index, last_index + 1)
        path = folder / f"{index:04d}.json"
        green_index, receipts, changed = self.green
        source = folder / f"{green_index:04d}.json"
        if os.environ.get("STATEFRAME_WORKSPACE_OBJECTS") == "on":
            from kernel_workspace_candidate import promote_candidate

            promote_candidate(folder.parent.parent, source, path)
        else:
            record = json.loads(source.read_text(encoding="utf-8"))
            record["proposals"] = index
            write_mirror(path, canonical(record))

        write_mirror(delivery_record(path), canonical(_green_receipt(path, receipts[-1], source.name)))
        self.next_index = index + 1
        self.fields = {
            "delivered": "last_green", "receipt_id": receipts[-1], "capture_index": index,
            "product_files_changed": changed,
        }
        return index


def capture_candidate(destination: str, root: Path, row: dict, proposals: int, *,
                      private_witnesses: Mapping[str, str | None] | None = None) -> None:
    if not destination:
        return
    folder = Path(destination).resolve()
    if os.environ.get("STATEFRAME_WORKSPACE_OBJECTS") == "on":
        from kernel_workspace_candidate import ProposalCapture

        run = folder.parent.parent
        ProposalCapture(run, run / "parent", compact=False)(
            destination, root, row, proposals, private_witnesses=private_witnesses)
        return
    poc = Path(__file__).parent.resolve()
    if folder.is_relative_to(root.resolve()) or any(
            folder.is_relative_to((poc / name).resolve())
            for name in ("results", "results.SNAPSHOT-20260920")):
        raise ValueError("candidate evidence must remain outside worker and protected trees")
    folder.mkdir(parents=True, exist_ok=True)
    files = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if any(part in {"__pycache__", ".pytest_cache", ".test-tmp"} for part in relative.parts):
            continue
        if path.is_symlink():
            raise ValueError("candidate evidence cannot replay symlinks")
        if path.is_file():
            name = relative.as_posix()
            data = path.read_bytes()
            expected = private_witnesses.get(name) if private_witnesses else None
            if expected is None or hashlib.sha256(data).hexdigest() != expected:
                files[name] = data
    sources = {name: data.decode("utf-8", errors="replace")
               for name, data in files.items() if name.endswith(".py")}
    if row.get("files") is not None:
        from build_tasks.multifile_row import normalize_repo_path
        target = normalize_repo_path(row["path"], field="candidate multi-file target")
        if target not in row["files"]:
            raise ValueError("candidate target must be a declared multi-file source")
    else:
        target = "app/" + row["rel"]
    candidate = sources.get(target)
    record = {"proposals": proposals, "sources": sources, "target": target,
              "files_base64": {name: base64.b64encode(data).decode("ascii") for name, data in files.items()},
              "file_hashes": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
              "target_missing": candidate is None,
              "source_hashes": {key: text_hash(value) for key, value in sources.items()},
              "patch": "".join(difflib.unified_diff(
                  row["parent_src"].splitlines(keepends=True),
                  (candidate or "").splitlines(keepends=True),
                  fromfile=target + ".parent", tofile=target))}
    path = folder / f"{proposals:04d}.json"
    # One snapshot at each proposal boundary. Repeated boundary writes must agree.
    encoded = json.dumps(record, sort_keys=True, indent=2) + "\n"
    if path.exists():
        if path.read_text() != encoded:
            raise ValueError("candidate boundary was captured twice with different contents")
        return
    with path.open("x") as handle:
        handle.write(encoded)


def final_capture_index(loop_step: int, reported_steps: int) -> int:
    """Index for the final/exception candidate capture: strictly past every in-loop capture (keyed by loop step).

    In budget-unit=response mode the reported step count is a different quantity and could reuse an already
    captured index with different contents (earlier run: 'candidate boundary was captured twice with different contents').
    """
    return max(int(loop_step) + 1, int(reported_steps))
