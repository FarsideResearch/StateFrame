"""Deterministic comparison of complete host-observed pytest runs."""
from __future__ import annotations

import ast
import configparser
import hashlib
import json
import posixpath
import re
import shlex
import shutil
import tempfile
import tomllib
from functools import lru_cache
from io import BytesIO
from pathlib import Path


SCHEMA = "stateframe-required-tests/1"
MAX_PYTEST_REPORT_BYTES = 1536 * 1024
_OUTCOMES = frozenset({"passed", "failed", "skipped"})
PYTEST_REPORT_NOT_PRODUCED = "pytest report was not produced"
_PYTEST_REPORT_REASON_MESSAGES = {
    "pytest_import_failed": "pytest could not be imported",
    "session_incomplete": "pytest session evidence was incomplete",
    "collection_only": "pytest was run in collection-only mode",
    "no_collected_test_set": "pytest did not report a collected test set",
    "tests_unfinished": "pytest did not finish every collected test",
    "unsupported_exit_status": "pytest returned an unsupported exit status",
    "invalid_test_identity": "pytest test identity was outside the checked repository or duplicated",
    "report_too_large": "pytest report exceeded its size bound",
    "report_write_failed": "pytest report was not produced",
}


class RequiredTests:
    """Compare baseline passes with the latest complete current check."""

    def __init__(self) -> None:
        self._baseline: frozenset[str] | None = None
        self._current: dict[str, str] | None = None

    def observe(self, kind: str, complete: bool, outcomes: dict[str, str]) -> None:
        if kind not in {"baseline", "current"}:
            raise ValueError("kind must be 'baseline' or 'current'")
        if not isinstance(complete, bool):
            raise ValueError("complete must be a bool")
        if not complete:
            return

        normalized = _validated_outcomes(outcomes)
        if kind == "baseline":
            self._baseline = frozenset(
                test_id for test_id, outcome in normalized.items() if outcome == "passed")
        else:
            self._current = normalized

    def has_observation(self, kind: str) -> bool:
        if kind == "baseline":
            return self._baseline is not None
        if kind == "current":
            return self._current is not None
        raise ValueError("kind must be 'baseline' or 'current'")

    def report(self) -> dict[str, object]:
        if self._baseline is None or self._current is None:
            return {"missing": [], "failed": [], "passed": [], "state": "unknown"}

        missing: list[str] = []
        failed: list[str] = []
        passed: list[str] = []
        for test_id in sorted(self._baseline):
            outcome = self._current.get(test_id)
            if outcome == "passed":
                passed.append(test_id)
            elif outcome == "failed":
                failed.append(test_id)
            else:
                # Skips and absent ids are not evidence of a passing current check.
                missing.append(test_id)
        state = "regressed" if missing or failed else "ok"
        return {"missing": missing, "failed": failed, "passed": passed, "state": state}

    def to_json(self) -> str:
        document = {
            "schema": SCHEMA,
            "baseline": None if self._baseline is None else sorted(self._baseline),
            "current": None if self._current is None else {
                test_id: self._current[test_id] for test_id in sorted(self._current)
            },
        }
        return json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    @classmethod
    def from_json(cls, value: str) -> RequiredTests:
        try:
            document = json.loads(value)
        except (TypeError, ValueError) as error:
            raise ValueError("required-test state must be valid JSON") from error
        if not isinstance(document, dict) or set(document) != {"schema", "baseline", "current"}:
            raise ValueError("required-test state has an invalid shape")
        if document.get("schema") != SCHEMA:
            raise ValueError("required-test state has an unsupported schema")

        baseline = document.get("baseline")
        if baseline is not None and (
                not isinstance(baseline, list)
                or any(not isinstance(test_id, str) or not test_id for test_id in baseline)
                or len(set(baseline)) != len(baseline)):
            raise ValueError("required-test baseline ids are invalid")
        current = document.get("current")
        if current is not None:
            current = _validated_outcomes(current)

        restored = cls()
        restored._baseline = None if baseline is None else frozenset(baseline)
        restored._current = current
        return restored


def _validated_outcomes(outcomes: object) -> dict[str, str]:
    if not isinstance(outcomes, dict):
        raise ValueError("outcomes must be a dict of test ids to statuses")
    normalized: dict[str, str] = {}
    for test_id, outcome in outcomes.items():
        if not isinstance(test_id, str) or not test_id:
            raise ValueError("test ids must be non-empty strings")
        if not isinstance(outcome, str) or outcome not in _OUTCOMES:
            raise ValueError(f"unsupported test outcome for {test_id!r}")
        normalized[test_id] = outcome
    return normalized


def _incomplete_report() -> dict[str, object]:
    return {"complete": False, "outcomes": {}}


def parse_pytest_report_with_reason(
        report: bytes, exit_code: int | None, *, visible: bool = False,
) -> tuple[dict[str, object], str | None]:
    """Accept complete reports or a known bounded reason for an incomplete one."""
    if not isinstance(report, bytes) or len(report) > MAX_PYTEST_REPORT_BYTES:
        return _incomplete_report(), PYTEST_REPORT_NOT_PRODUCED
    try:
        document = json.loads(report)
    except (TypeError, ValueError, RecursionError):
        return _incomplete_report(), PYTEST_REPORT_NOT_PRODUCED
    if isinstance(document, dict) and set(document) == {"incomplete_reason"}:
        code = document.get("incomplete_reason")
        message = (_PYTEST_REPORT_REASON_MESSAGES.get(code, PYTEST_REPORT_NOT_PRODUCED)
                   if isinstance(code, str) else PYTEST_REPORT_NOT_PRODUCED)
        return _incomplete_report(), message
    if not isinstance(document, dict):
        return _incomplete_report(), PYTEST_REPORT_NOT_PRODUCED
    partial = document.pop("partial", False) if visible else False
    failures = document.pop("failures", {}) if visible else {}
    if set(document) != {"exit_code", "outcomes"} or type(partial) is not bool:
        return _incomplete_report(), PYTEST_REPORT_NOT_PRODUCED
    try:
        if type(document["exit_code"]) is not int or document["exit_code"] != exit_code:
            return _incomplete_report(), PYTEST_REPORT_NOT_PRODUCED
        outcomes = _validated_outcomes(document["outcomes"])
    except (ValueError, RecursionError):
        return _incomplete_report(), PYTEST_REPORT_NOT_PRODUCED
    expected_exit = (int("failed" in outcomes.values()) if outcomes else 5)
    if exit_code != expected_exit or (partial and exit_code != 1):
        return _incomplete_report(), PYTEST_REPORT_NOT_PRODUCED
    result: dict[str, object] = {"complete": not partial, "outcomes": outcomes}
    if partial:
        result["partial"] = True
    if isinstance(failures, dict) and failures:
        result["failures"] = {
            node: detail for node, detail in failures.items()
            if outcomes.get(node) == "failed" and isinstance(detail, list) and len(detail) == 3
            and isinstance(detail[0], str) and isinstance(detail[1], str) and type(detail[2]) is int
        }
    return result, None


def parse_pytest_report(report: bytes, exit_code: int | None) -> dict[str, object]:
    """Accept only a complete session whose outcome agrees with the process."""
    return parse_pytest_report_with_reason(report, exit_code)[0]


# Invoked by the existing sandbox with the selected pytest interpreter. The host
# passes launch details as Python literals, keeping the declared pytest argv intact.
PYTEST_LEDGER_SOURCE = r'''
import json
import os
import sys

REASON_CODES = frozenset({
    "pytest_import_failed", "session_incomplete", "collection_only",
    "no_collected_test_set", "tests_unfinished", "unsupported_exit_status",
    "invalid_test_identity", "report_too_large", "report_write_failed",
})

def write_bytes(data):
    try:
        with open(report_path, "wb") as stream:
            if stream.write(data) != len(data):
                return False
        return True
    except Exception:
        return False

def write_incomplete(reason):
    if reason not in REASON_CODES:
        reason = "session_incomplete"
    try:
        encoded = json.dumps({"incomplete_reason": reason},
                             separators=(",", ":")).encode()
        if len(encoded) > 128:
            return False
    except Exception:
        return False
    return write_bytes(encoded)

if sys.path[:1] == [""]:
    sys.path[0] = os.path.dirname(os.path.realpath(console_script)) if console_script else repo
try:
    import pytest
    main, hookimpl = pytest.main, pytest.hookimpl
    sys.argv[0] = console_script or os.path.join(os.path.dirname(pytest.__file__), "__main__.py")
except Exception:
    write_incomplete("pytest_import_failed")
    os.execv(sys.executable, [sys.executable, *original_args, *sys.argv[1:]])


class Ledger:
    def __init__(self):
        self.selected = None
        self.outcomes = {}
        self.finished = set()
        self.incomplete = False
        self.report_bytes = None
        self.report_reason = "session_incomplete"

    def collect(self, nodeids):
        try:
            selected = set(nodeids)
            if len(selected) != len(nodeids) or self.selected not in (None, selected):
                self.incomplete = True
            self.selected = selected
        except Exception:
            self.incomplete = True

    def pytest_collection_finish(self, session):
        try:
            self.collect([item.nodeid for item in session.items])
        except Exception:
            self.incomplete = True

    @hookimpl(optionalhook=True)
    def pytest_xdist_node_collection_finished(self, node, ids):
        try:
            self.collect(ids)
        except Exception:
            self.incomplete = True

    def pytest_collectreport(self, report):
        try:
            if report.failed:
                self.incomplete = True
        except Exception:
            self.incomplete = True

    def pytest_runtest_logreport(self, report):
        try:
            nodeid = report.nodeid
            if nodeid in self.finished or report.outcome == "rerun":
                self.incomplete = True
            if report.failed:
                self.outcomes[nodeid] = "failed"
            elif report.skipped:
                self.outcomes.setdefault(nodeid, "skipped")
            elif report.when == "call" and report.passed:
                self.outcomes.setdefault(nodeid, "passed")
            if report.when == "teardown":
                self.finished.add(nodeid)
        except Exception:
            self.incomplete = True

    @hookimpl(trylast=True)
    def pytest_sessionfinish(self, session, exitstatus):
        try:
            if self.incomplete:
                self.report_reason = "session_incomplete"
                return
            if session.config.option.collectonly:
                self.report_reason = "collection_only"
                return
            if self.selected is None:
                self.report_reason = "no_collected_test_set"
                return
            if self.selected != self.finished or self.selected != self.outcomes.keys():
                self.report_reason = "tests_unfinished"
                return
            if exitstatus not in (0, 1, 5):
                self.report_reason = "unsupported_exit_status"
                return

            outcomes = {}
            for nodeid, outcome in self.outcomes.items():
                path, separator, suffix = nodeid.partition("::")
                relative = os.path.relpath(session.config.rootpath / path, repo)
                identity = relative + separator + suffix
                if relative == ".." or relative.startswith("../") or identity in outcomes:
                    self.report_reason = "invalid_test_identity"
                    return
                outcomes[identity] = outcome
            encoded = json.dumps({"exit_code": int(exitstatus), "outcomes": outcomes},
                                 separators=(",", ":")).encode()
            if len(encoded) > report_limit:
                self.report_reason = "report_too_large"
            else:
                self.report_bytes = encoded
                self.report_reason = None
        except Exception:
            self.report_reason = "session_incomplete"

    def write_report(self):
        try:
            if self.report_reason is not None:
                write_incomplete(self.report_reason)
            elif not isinstance(self.report_bytes, bytes) or not write_bytes(self.report_bytes):
                write_incomplete("report_write_failed")
        except Exception:
            write_incomplete("session_incomplete")


def run_with_ledger(args=None):
    ledger = Ledger()
    try:
        return main(args, plugins=[ledger])
    except BaseException:
        ledger.report_bytes = None
        ledger.report_reason = "session_incomplete"
        raise
    finally:
        ledger.write_report()


if console_script:
    import runpy

    pytest.console_main = lambda: run_with_ledger()
    runpy.run_path(console_script, run_name="__main__")
else:
    sys.exit(run_with_ledger(sys.argv[1:]))
'''


# Injected only for VISIBLE_NO_BREAK. Ordinary required-test and prediction
# ledgers retain their exact command and continue to require a complete suite.
PYTEST_VISIBLE_LEDGER_SOURCE = r'''
class VisibleLedger(Ledger):
    def __init__(self):
        super().__init__()
        self.failures = {}

    def pytest_runtest_logreport(self, report):
        super().pytest_runtest_logreport(report)
        try:
            if report.failed and report.nodeid not in self.failures:
                crash = getattr(report.longrepr, "reprcrash", None)
                if crash is not None:
                    self.failures[report.nodeid] = (crash.message[:1000], str(crash.path), crash.lineno)
                elif isinstance(report.longrepr, str) and report.longrepr:
                    self.failures[report.nodeid] = (report.longrepr[:1000], "", 0)
        except Exception:
            pass  # Optional failure detail must not interrupt pytest.

    @hookimpl(trylast=True)
    def pytest_sessionfinish(self, session, exitstatus):
        partial = (
            exitstatus == 1 and session.shouldfail and not self.incomplete
            and self.selected is not None and self.finished < self.selected
            and self.finished <= self.outcomes.keys()
        )
        if partial:
            self.selected = self.finished
            self.outcomes = {node: self.outcomes[node] for node in self.finished}
        super().pytest_sessionfinish(session, exitstatus)
        if self.report_bytes is None:
            return
        document = json.loads(self.report_bytes)
        if partial:
            document["partial"] = True
        fallback = json.dumps(document, separators=(",", ":")).encode()
        if len(fallback) > report_limit:
            self.report_reason = "report_too_large"
            return
        self.report_bytes = fallback
        failures = {}
        for node, (message, path, line) in self.failures.items():
            test_path, separator, suffix = node.partition("::")
            identity = os.path.relpath(session.config.rootpath / test_path, repo) + separator + suffix
            if document["outcomes"].get(identity) == "failed":
                location = os.path.relpath(path, repo) if path else ""
                if location == ".." or location.startswith("../"):
                    location, line = "", 0
                failures[identity] = [message, location, line]
        if failures:
            document["failures"] = failures
        encoded = json.dumps(document, separators=(",", ":")).encode()
        self.report_bytes = encoded if len(encoded) <= report_limit else fallback


Ledger = VisibleLedger
'''


# A separate pytest invocation owns the selection and receipt. In particular the
# ordinary baseline-pass ledger and model-provided shell output cannot certify it.
_VISIBLE_INPUT_AUDIT = r"""
accesses = {}
active_node = [None]
collection_accesses = {"read": [], "write": []}
workspace_root = os.path.realpath(os.getcwd())

def record_open(event, args):
    if event != "open" or not args:
        return
    value = args[0]
    if not isinstance(value, (str, bytes, os.PathLike)):
        return
    try:
        raw = os.fsdecode(value)
        absolute = os.path.realpath(raw if os.path.isabs(raw) else os.path.join(os.getcwd(), raw))
        relative = os.path.relpath(absolute, workspace_root).replace(os.sep, "/")
        if relative == ".." or relative.startswith("../"):
            return
        mode = str(args[1] or "") if len(args) > 1 else ""
        flags = args[2] if len(args) > 2 and isinstance(args[2], int) else 0
        writing = (any(flag in mode for flag in "wax+")
                   or bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)))
        bucket = (accesses.setdefault(active_node[0], {"read": [], "write": []})
                  if active_node[0] is not None else collection_accesses)
        direction = "write" if writing else "read"
        if relative not in bucket[direction]:
            bucket[direction].append(relative)
    except (OSError, TypeError, ValueError):
        return
"""


_VISIBLE_PLUGIN = r"""
import dis, errno, json, linecache, os, posixpath, re, sys
import pytest

with open(sys.argv[1], encoding="utf-8") as stream:
    args, pinned, api_sites, report_path = json.load(stream)
if pinned is not None:
    pinned = frozenset(pinned)
sys.path.insert(0, os.getcwd())

""" + _VISIBLE_INPUT_AUDIT + r"""
def selector_matches(node, selector):
    node_path, _, node_suffix = node.partition("::")
    selected_path, selected_sep, selected_suffix = selector.partition("::")
    node_path = posixpath.normpath(node_path)
    selected_path = posixpath.normpath(selected_path)
    if selected_sep:
        return node_path == selected_path and (
            node_suffix == selected_suffix or node_suffix.startswith(
                (selected_suffix + "[", selected_suffix + "::")))
    return selected_path == "." or node_path == selected_path or node_path.startswith(selected_path + "/")

sys.addaudithook(record_open)

def product_call_error(error, traceback=()):
    if isinstance(error, (ImportError, MemoryError)):
        return False
    if not isinstance(error, OSError):
        return True
    if isinstance(error, FileNotFoundError):
        for entry in traceback:
            path = str(getattr(entry, "path", ""))
            frame = getattr(entry, "frame", None)
            code = getattr(frame, "code", None)
            name = str(getattr(code, "co_name", getattr(entry, "name", "")))
            if os.path.basename(path) == "subprocess.py" and name == "_execute_child":
                return False
    if error.errno in {errno.EACCES, errno.EPERM, errno.ENOSPC, errno.EMFILE,
                       errno.ENFILE, errno.EROFS, errno.EIO}:
        return False
    filename = error.filename
    if not filename:
        return False
    raw = os.fsdecode(filename)
    absolute = os.path.realpath(raw if os.path.isabs(raw) else os.path.join(os.getcwd(), raw))
    relative = os.path.relpath(absolute, os.getcwd())
    return relative != ".." and not relative.startswith("../")

def product_error_text(detail):
    if re.search(r"\b(?:ImportError|ModuleNotFoundError|MemoryError|PermissionError|"
                 r"BlockingIOError)\b|No space left on device|Too many open files|Read-only file system",
                 detail):
        return False
    if "FileNotFoundError" in detail:
        match = re.search(r"['\"]([^'\"]+)['\"]", detail)
        if match:
            raw = match.group(1)
            absolute = os.path.realpath(raw if os.path.isabs(raw) else os.path.join(os.getcwd(), raw))
            relative = os.path.relpath(absolute, os.getcwd())
            return relative != ".." and not relative.startswith("../")
        return False
    return True

class Report:
    nodes = []
    phases = {}
    calls = {}
    fixtures = {}
    accesses = accesses
    reason = ""
    config = None

    def pytest_sessionstart(self, session):
        self.config = session.config

    def pytest_runtest_setup(self, item):
        active_node[0] = self.identity(item.nodeid, item.config)

    def pytest_runtest_teardown(self, item, nextitem):
        active_node[0] = None

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, config, items):
        if pinned is not None:
            items[:] = [item for item in items if any(
                selector_matches(self.identity(item.nodeid, config), selector)
                for selector in pinned)]

    def pytest_collection_finish(self, session):
        for item in session.items:
            node = self.identity(item.nodeid, session.config)
            self.nodes.append(node)
            paths = set()
            info = getattr(item, "_fixtureinfo", None)
            for definitions in getattr(info, "name2fixturedefs", {}).values():
                for fixture in definitions or ():
                    code = getattr(fixture.func, "__code__", None)
                    if code:
                        file = os.path.relpath(code.co_filename)
                        if not file.startswith("../") and (os.path.basename(file) == "conftest.py"
                                                          or "tests" in file.split(os.sep)):
                            paths.add(file)
            self.fixtures[node] = sorted(paths)

    def identity(self, nodeid, config):
        path, sep, suffix = nodeid.partition("::")
        return os.path.relpath(config.rootpath / path, os.getcwd()) + sep + suffix

    def pytest_collectreport(self, report):
        if report.failed:
            self.reason = str(report.longrepr).strip().splitlines()[-1][:300]

    @pytest.hookimpl(optionalhook=True)
    def pytest_testnodedown(self, node, error):
        output = getattr(node, "workeroutput", {})
        self.accesses.update(output.get("visible_accesses", {}))
        worker_collection = output.get("visible_collection_accesses", {})
        for direction in ("read", "write"):
            collection_accesses[direction] = sorted(set(collection_accesses[direction])
                                                    | set(worker_collection.get(direction, ())))

    def pytest_runtest_logreport(self, report):
        # xdist sends worker reports to the controller; the plugin instance that
        # receives them did not execute pytest_runtest_makereport in the worker.
        if self.config is None:
            return
        node = self.identity(report.nodeid, self.config)
        if node not in self.nodes:
            self.nodes.append(node)
        for name, value in getattr(report, "user_properties", ()) or ():
            if (name == "_stateframe_visible_api_call" and isinstance(value, str)
                    and value and len(value) <= 160):
                self.calls[node] = value
        phases = self.phases.setdefault(node, {})
        if report.when in phases:
            return
        status, site, detail = report.outcome, "", ""
        if report.failed or report.skipped:
            status = "unverified"
            crash = getattr(report.longrepr, "reprcrash", None)
            detail = (str(getattr(crash, "message", "")) or
                      str(report.longrepr).strip().splitlines()[-1])[:300]
            traceback = getattr(report.longrepr, "reprtraceback", None)
            for entry in reversed(getattr(traceback, "reprentries", ()) or ()):
                fileloc = getattr(entry, "reprfileloc", None)
                filename = str(getattr(fileloc, "path", ""))
                if not filename or os.path.basename(filename) != node.partition("::")[0].split("/")[-1]:
                    continue
                line = getattr(fileloc, "lineno", None)
                if isinstance(line, int):
                    site = linecache.getline(os.path.join(os.getcwd(), filename), line).strip()[:200]
                break
            traceback_paths = [str(getattr(getattr(entry, "reprfileloc", None), "path", ""))
                               for entry in getattr(traceback, "reprentries", ()) or ()]
            missing_executable = ("FileNotFoundError" in detail
                                  and any(os.path.basename(path) == "subprocess.py"
                                          for path in traceback_paths))
            if (report.when == "call" and report.failed and site and product_error_text(detail)
                    and not missing_executable):
                status = "failed"
            if report.when == "call" and report.failed:
                base_node = node.split("[", 1)[0]
                for _line, _column, _end, method, owners, _variable, literal in api_sites.get(base_node, ()):
                    if (literal and site and literal in site
                            and any(owner.startswith("function:") for owner in owners)):
                        self.calls[node] = literal
                    elif (site and method in site and method in detail and "AttributeError" in detail
                          and self.calls.get(node) == literal):
                        self.calls[node] = literal
        phases[report.when] = [status, site, detail]

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_call(self, item):
        node = self.identity(item.nodeid, item.config)
        sites = api_sites.get(node.split("[", 1)[0], ())
        if not sites:
            yield
            return

        # Observe attribute loads in the original test bytecode. Do not call
        # getattr here: a descriptor or delegating receiver may have effects.
        code = item.obj.__code__
        lookups, invocations = {}, {}
        for ins in dis.get_instructions(code, show_caches=True):
            if ins.opname == "CACHE":
                if previous_offset in invocations:
                    invocations[ins.offset] = invocations[previous_offset]
                continue
            previous_offset = ins.offset
            pos = ins.positions
            for line, column, end, method, owners, variable, literal in sites:
                if (pos.lineno, pos.col_offset) != (line, column):
                    continue
                if ins.opname in {"LOAD_METHOD", "LOAD_ATTR"} and ins.argval == method:
                    lookups[ins.offset] = (method, owners, variable, literal)
                elif ins.opname.startswith("CALL") and (pos.end_lineno, pos.end_col_offset) == tuple(end):
                    invocations[ins.offset] = (method, owners, variable, literal)

        def observe(value, site):
            method, required, variable, literal = site
            cls = value if isinstance(value, type) else type(value)
            owners = [(base.__name__, base.__module__ + "." + base.__qualname__, sys.modules.get(base.__module__))
                      for base in cls.__mro__]
            if isinstance(value, type(sys)):
                owners.append((value.__name__.split(".")[-1], value.__name__, value))
                for required_owner in required:
                    if (required_owner.startswith("function:")
                            and value.__name__ + "." + method == required_owner[len("function:"):]):
                        self.calls[node] = literal
            for name, qualified, module in owners:
                file = getattr(module, "__file__", None)
                matching = any(
                    not owner.startswith("function:")
                    and ((qualified == owner or qualified.endswith("." + owner))
                         if "." in owner else name == owner)
                    for owner in required)
                if not file or (required and not matching):
                    continue
                path = os.path.relpath(os.path.realpath(file)).split(os.sep)
                if (path[0] != ".." and not {"tests", "test"}.intersection(path[:-1])
                        and not path[-1].startswith("test_") and not path[-1].endswith("_test.py")
                        and path[-1] != "conftest.py" and os.path.realpath(file) != os.path.realpath(item.path)):
                    self.calls[node] = literal
                    break

        def trace(frame, event, arg):
            if frame.f_code is not code:
                # A temporary receiver may have no name in the test's locals.
                # Observe the invoked method or attribute hook's bound self.
                caller = frame.f_back
                if event == "call" and caller and caller.f_code is code:
                    offset = caller.f_lasti
                    site = lookups.get(offset) or invocations.get(offset)
                    if site:
                        function = frame.f_globals.get("__name__", "") + "." + frame.f_code.co_name
                        if any(owner == "function:" + function for owner in site[1]):
                            self.calls[node] = site[3]
                        elif (frame.f_code.co_argcount
                              and frame.f_code.co_name in {site[0], "__getattr__", "__getattribute__"}):
                            observe(frame.f_locals.get(frame.f_code.co_varnames[0]), site)
                return None
            frame.f_trace_opcodes = True
            site = lookups.get(frame.f_lasti) or invocations.get(frame.f_lasti)
            if site and event == "opcode" and site[2]:
                observe(frame.f_locals.get(site[2], frame.f_globals.get(site[2])), site)
            if site and event == "opcode" and not site[2]:
                required_functions = [owner[len("function:"):]
                                      for owner in site[1] if owner.startswith("function:")]
                called = frame.f_locals.get(site[0], frame.f_globals.get(site[0]))
                qualified = (getattr(called, "__module__", "") + "."
                             + getattr(called, "__qualname__", ""))
                if qualified in required_functions:
                    self.calls[node] = site[3]
            if site and event == "exception":
                error = arg[1]
                if isinstance(error, AttributeError) and error.name == site[0]:
                    observe(error.obj, site)
            return trace

        previous = sys.gettrace()
        sys.settrace(trace)
        try:
            yield
        finally:
            sys.settrace(previous)

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_makereport(self, item, call):
        report = (yield).get_result()
        node = self.identity(item.nodeid, item.config)
        if call.when == "call" and report.failed and node in self.calls:
            report.user_properties.append(("_stateframe_visible_api_call", self.calls[node]))
        phases = self.phases.setdefault(node, {})
        status, site, detail = report.outcome, "", ""
        if report.failed or report.skipped:
            status = "unverified"
            detail = str(report.longrepr).strip().splitlines()[-1][:300]
            if call.excinfo:
                error = call.excinfo.value
                detail = (type(error).__name__ + ": " + str(error)).splitlines()[0][:300]
                frames = call.excinfo.traceback
                for entry in reversed(frames):
                    if os.path.realpath(entry.path) == os.path.realpath(item.path):
                        site = linecache.getline(str(item.path), entry.lineno + 1).strip()[:200]
                        break
                if call.when == "call" and report.failed and site and product_call_error(error, frames):
                    status = "failed"
        phases[call.when] = [status, site, detail]

ledger = Report()
code = pytest.main(args, plugins=[ledger])
if collection_accesses["read"] or collection_accesses["write"]:
    ledger.accesses["__collection__"] = collection_accesses
with open(report_path, "w", encoding="utf-8") as output:
    json.dump([int(code), ledger.nodes, ledger.phases, ledger.calls, ledger.fixtures,
               ledger.reason, ledger.accesses], output)
sys.exit(code)
"""


_VISIBLE_WORKER_PLUGIN = r"""
import dis, json, os, sys
import pytest

with open(os.path.join(os.path.dirname(__file__), ".test-tmp", "selection.json"),
          encoding="utf-8") as stream:
    _args, _pinned, api_sites, _report_path = json.load(stream)

""" + _VISIBLE_INPUT_AUDIT + r"""
class WorkerApiRecorder:
    def __init__(self):
        self.calls = {}

    def identity(self, nodeid, config):
        path, sep, suffix = nodeid.partition("::")
        return os.path.relpath(config.rootpath / path, os.getcwd()) + sep + suffix

    def pytest_sessionstart(self, session):
        sys.addaudithook(record_open)

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_protocol(self, item, nextitem):
        active_node[0] = self.identity(item.nodeid, item.config)
        try:
            yield
        finally:
            active_node[0] = None

    def pytest_sessionfinish(self, session):
        session.config.workeroutput["visible_accesses"] = accesses
        session.config.workeroutput["visible_collection_accesses"] = collection_accesses

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_call(self, item):
        node = self.identity(item.nodeid, item.config)
        sites = api_sites.get(node.split("[", 1)[0], ())
        code = getattr(item.obj, "__code__", None)
        if not sites or code is None:
            yield
            return

        lookups, invocations = {}, {}
        previous_offset = -1
        for ins in dis.get_instructions(code, show_caches=True):
            if ins.opname == "CACHE":
                if previous_offset in invocations:
                    invocations[ins.offset] = invocations[previous_offset]
                continue
            previous_offset = ins.offset
            pos = ins.positions
            for line, column, end, method, owners, variable, literal in sites:
                if (pos.lineno, pos.col_offset) != (line, column):
                    continue
                if ins.opname in {"LOAD_METHOD", "LOAD_ATTR"} and ins.argval == method:
                    lookups[ins.offset] = (method, owners, variable, literal)
                elif ins.opname.startswith("CALL") and (pos.end_lineno, pos.end_col_offset) == tuple(end):
                    invocations[ins.offset] = (method, owners, variable, literal)

        def observe(value, site):
            method, required, _variable, literal = site
            cls = value if isinstance(value, type) else type(value)
            owners = [(base.__name__, base.__module__ + "." + base.__qualname__,
                       sys.modules.get(base.__module__)) for base in cls.__mro__]
            if isinstance(value, type(sys)):
                owners.append((value.__name__.split(".")[-1], value.__name__, value))
                for required_owner in required:
                    if (required_owner.startswith("function:")
                            and value.__name__ + "." + method == required_owner[len("function:"):]):
                        self.calls[node] = literal
            for name, qualified, module in owners:
                file = getattr(module, "__file__", None)
                matching = any(
                    not owner.startswith("function:")
                    and ((qualified == owner or qualified.endswith("." + owner))
                         if "." in owner else name == owner)
                    for owner in required)
                if not file or (required and not matching):
                    continue
                path = os.path.relpath(os.path.realpath(file)).split(os.sep)
                if (path[0] != ".." and not {"tests", "test"}.intersection(path[:-1])
                        and not path[-1].startswith("test_") and not path[-1].endswith("_test.py")
                        and path[-1] != "conftest.py"
                        and os.path.realpath(file) != os.path.realpath(item.path)):
                    self.calls[node] = literal
                    break

        def trace(frame, event, arg):
            if frame.f_code is not code:
                caller = frame.f_back
                if event == "call" and caller and caller.f_code is code:
                    site = lookups.get(caller.f_lasti) or invocations.get(caller.f_lasti)
                    if site:
                        function = frame.f_globals.get("__name__", "") + "." + frame.f_code.co_name
                        if any(owner == "function:" + function for owner in site[1]):
                            self.calls[node] = site[3]
                        elif (frame.f_code.co_argcount
                              and frame.f_code.co_name in {site[0], "__getattr__", "__getattribute__"}):
                            observe(frame.f_locals.get(frame.f_code.co_varnames[0]), site)
                return None
            frame.f_trace_opcodes = True
            site = lookups.get(frame.f_lasti) or invocations.get(frame.f_lasti)
            if site and event == "opcode" and site[2]:
                observe(frame.f_locals.get(site[2], frame.f_globals.get(site[2])), site)
            if site and event == "opcode" and not site[2]:
                required_functions = [owner[len("function:"):]
                                      for owner in site[1] if owner.startswith("function:")]
                called = frame.f_locals.get(site[0], frame.f_globals.get(site[0]))
                qualified = (getattr(called, "__module__", "") + "."
                             + getattr(called, "__qualname__", ""))
                if qualified in required_functions:
                    self.calls[node] = site[3]
            if site and event == "exception":
                error = arg[1]
                if isinstance(error, AttributeError) and error.name == site[0]:
                    observe(error.obj, site)
            return trace

        previous = sys.gettrace()
        sys.settrace(trace)
        try:
            yield
        finally:
            sys.settrace(previous)

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_makereport(self, item, call):
        report = (yield).get_result()
        node = self.identity(item.nodeid, item.config)
        if call.when == "call" and report.failed and node in self.calls:
            report.user_properties.append(("_stateframe_visible_api_call", self.calls[node]))

recorder = WorkerApiRecorder()

def pytest_configure(config):
    if hasattr(config, "workerinput"):
        config.pluginmanager.register(recorder)
"""


# Independent API checks name their own targets. Clear pytest's effective
# filters after it has merged the command line, config addopts and overrides.
_VISIBLE_API_SELECTION = r"""
def pytest_sessionstart(session):
    session.config.option.keyword = ""
    session.config.option.markexpr = ""
    session.config.option.deselect = []
"""


def nearest_pytest_config_args(root, targets) -> list[str]:
    """Return ["-c", cfg, "--rootdir", dir] for the nearest project pytest config of the targets.

    Real repositories keep pytest config in a subproject (e.g. backend/pytest.ini sets
    pythonpath); running from the repo root without it makes conftest imports fail
    (pytest exit 4). 10-03: every sample project bug-replay check died this way. This mirrors
    `cd backend && pytest`: walk up from each target to `root`, first config wins.
    Returns [] when the repo root already has a config, targets disagree, or none found.
    """
    root = Path(root).resolve()

    def _has_pytest_config(directory: Path) -> Path | None:
        ini = directory / "pytest.ini"
        if ini.is_file():
            return ini
        pyproject = directory / "pyproject.toml"
        try:
            if pyproject.is_file() and "[tool.pytest.ini_options]" in pyproject.read_text(
                    encoding="utf-8", errors="replace"):
                return pyproject
        except OSError:
            return None
        return None

    if _has_pytest_config(root) is not None:
        return []
    found: set[Path] = set()
    for target in targets or ():
        rel = str(target).split("::", 1)[0]
        if not rel:
            continue
        current = (root / rel).resolve().parent
        try:
            current.relative_to(root)
        except ValueError:
            continue
        while current != root:
            config = _has_pytest_config(current)
            if config is not None:
                found.add(config)
                break
            current = current.parent
    if len(found) != 1:
        return []
    config = found.pop()
    return ["-c", str(config), "--rootdir", str(config.parent)]


def run_visible_pytest(workspace, manifest, selectors, *, collect=False, pinned=None,
                       api_sites=None, overlays=None, collection_args=None, pytest_args=(),
                       ignore_selection_filters=False, original_tests=None):
    """Run against frozen bytes in a disposable sandbox. Never import project code here."""
    from kernel_check_watchdog import check_watchdog_config
    from kernel_execution_policy import ExecutionPolicyError, run_sandboxed
    from kernel_original_tests import original_test_integrity, overlay_original_tests, write_check_source
    from kernel_test_python import selected_test_python

    with tempfile.TemporaryDirectory(prefix="visible-cases-", dir=workspace.parent) as tmp:
        root = Path(tmp) / "repo"
        shutil.copytree(workspace, root, symlinks=True, ignore=lambda directory, names: [
            name for name in names if _ignored_input(name)])
        if _visible_manifest(root) != manifest:
            raise ValueError("candidate changed while copying visible check inputs")
        for path, raw in (overlays or {}).items():
            candidate = root / path
            if raw is None:
                candidate.unlink(missing_ok=True)
            else:
                write_check_source(root, path, raw)
        original_row = {"original_test_hashes": original_tests}
        if original_tests:
            overlay_original_tests(root, original_tests)
        scratch = root / ".test-tmp"
        scratch.mkdir()
        report = scratch / "receipt.json"
        settings = scratch / "selection.json"
        config_args = nearest_pytest_config_args(root, selectors)
        if ignore_selection_filters:
            config_args = _without_pytest_selection_filters(config_args)
            pytest_args = _without_pytest_selection_filters(pytest_args)
            collection_args = _without_pytest_selection_filters(collection_args)
        worker_module = "_stateframe_visible_worker_" + hashlib.sha256(
            str(root).encode("utf-8")).hexdigest()[:12]
        args = ["-q", "-p", "no:cacheprovider", "-p", worker_module, *config_args, *pytest_args]
        if collect:
            args.append("--collect-only")
        if collection_args is None:
            args.extend(("--", *selectors))
        else:
            args.extend(collection_args)
            if selectors:
                args.extend(("--", *selectors))
        settings.write_text(json.dumps([args, pinned, api_sites or {}, str(report)]))
        plugin = _VISIBLE_WORKER_PLUGIN
        if ignore_selection_filters:
            plugin += _VISIBLE_API_SELECTION
        (root / (worker_module + ".py")).write_text(plugin, encoding="utf-8")
        try:
            # Import the installed runner first, then put the project on its
            # import path as python -m pytest would. Large selections stay off argv.
            command = [selected_test_python(), "-I", "-B", "-c", _VISIBLE_PLUGIN, str(settings)]
            result = run_sandboxed(command, root, timeout=None,
                                   check_watchdog=check_watchdog_config())
        except ExecutionPolicyError as error:
            raise ValueError(str(error)) from error
        proc = result.completed
        if refusal := original_test_integrity(root, original_row):
            raise ValueError(refusal)
        stop = result.execution_stop
        if isinstance(stop, dict) and stop.get("cause") == "check_bound":
            # The bound's own words: which selection, the CPU it used and its limit (did not complete).
            from kernel_check_watchdog import incomplete_label
            shown = " ".join(selectors[:3]) + (" ..." if len(selectors) > 3 else "") if selectors else None
            raise ValueError(incomplete_label(stop, selector=shown).splitlines()[0])
        if (result.execution_stop or result.timed_out or result.cleanup_finding
                or report.is_symlink() or not report.is_file()
                or report.stat().st_size > MAX_PYTEST_REPORT_BYTES):
            raise ValueError("pytest stopped before it produced a complete receipt")
        try:
            code, nodes, phases, calls, fixtures, reason, accesses = json.loads(report.read_bytes())
        except (TypeError, ValueError) as error:
            raise ValueError(_pytest_stderr_reason(proc.stderr, root, "pytest report unavailable")) from error
        if code != proc.returncode or reason:
            raise ValueError(_stable_visible_detail(reason, root) if reason
                             else _pytest_stderr_reason(proc.stderr, root, f"pytest exit {proc.returncode}"))
        if code == 5:
            if nodes or phases or calls or fixtures:
                raise ValueError("empty pytest selection reported case evidence")
        elif code not in (0, 1):
            raise ValueError(_pytest_stderr_reason(proc.stderr, root, f"pytest exit {proc.returncode}"))
        if not isinstance(nodes, list) or any(not isinstance(n, str) for n in nodes) or len(set(nodes)) != len(nodes):
            raise ValueError("invalid pytest collection identities")
        if not all(isinstance(result, dict) for result in (calls, phases, fixtures, accesses)):
            raise ValueError("incomplete pytest receipt")
        if not collect and not nodes:
            raise ValueError("no tests were selected to run (deselected or missing)")
        if not collect and code == 1 and not any(
                state[0] != "passed" for outcomes in phases.values() for state in outcomes.values()):
            raise ValueError("pytest failed without an observed case failure")
        for outcomes in phases.values():
            for state in outcomes.values():
                if isinstance(state, list) and len(state) >= 3:
                    state[2] = _stable_visible_detail(state[2], root)
        return nodes, phases, calls, fixtures, accesses


def _case_calls(path, source, required, designated):
    """Find candidate call sites. Only an executed call on the receiver admits a case."""
    try:
        tree = ast.parse(source)
    except (ValueError, SyntaxError):
        return {}
    scopes = [("", tree.body)]
    scopes.extend((cls.name + "::", cls.body) for cls in tree.body if isinstance(cls, ast.ClassDef))
    imported_functions = {}
    imported_modules = {}
    for statement in ast.walk(tree):
        if isinstance(statement, ast.ImportFrom) and statement.module:
            for item in statement.names:
                if item.name != "*":
                    imported_functions[item.asname or item.name] = statement.module + "." + item.name
        elif isinstance(statement, ast.Import):
            for item in statement.names:
                binding = item.asname or item.name.split(".", 1)[0]
                imported_modules[binding] = item.name if item.asname else binding

    def imported_target(expression):
        if isinstance(expression, ast.Name):
            return imported_functions.get(expression.id, imported_modules.get(expression.id, ""))
        if isinstance(expression, ast.Attribute):
            prefix = imported_target(expression.value) or ast.unparse(expression.value)
            return prefix + "." + expression.attr
        if isinstance(expression, ast.Call):
            return imported_target(expression.func)
        return ""

    sites = {}
    for prefix, body in scopes:
        for fn in body:
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) or not fn.name.startswith("test"):
                continue
            nodeid = f"{path}::{prefix}{fn.name}"
            explicit = any(_case_matches(nodeid, selector) or selector.startswith(nodeid + "[")
                           for selector in designated)
            for call in ast.walk(fn):
                if not isinstance(call, ast.Call):
                    continue
                if isinstance(call.func, ast.Attribute):
                    attr = call.func
                    receiver = attr.value
                    variable = receiver.id if isinstance(receiver, ast.Name) else ""
                    owners = tuple(sorted(owner for owner, method in required if attr.attr == method))
                    if isinstance(receiver, ast.Attribute):
                        module_name = ast.unparse(receiver)
                        if any(module_name == owner and attr.attr == method
                               for owner, method in required):
                            owners = ("function:" + module_name + "." + attr.attr,)
                    elif isinstance(receiver, ast.Name):
                        module_name = imported_modules.get(receiver.id)
                        if module_name and any(module_name == owner and attr.attr == method
                                               for owner, method in required):
                            owners = ("function:" + module_name + "." + attr.attr,)
                    target = imported_target(receiver.func if isinstance(receiver, ast.Call) else receiver)
                    if target:
                        owners = tuple(owner for owner in owners
                                       if owner == target
                                       or owner == "function:" + target + "." + attr.attr
                                       or ("." not in owner and owner == target.rsplit(".", 1)[-1]))
                elif isinstance(call.func, ast.Name):
                    attr = call.func
                    receiver = None
                    variable = ""
                    qualified = imported_functions.get(attr.id)
                    owners = (("function:" + qualified,) if qualified and any(
                        qualified == owner + "." + method for owner, method in required) else ())
                else:
                    continue
                if owners or explicit:
                    sites.setdefault(nodeid, []).append((
                        attr.lineno, attr.col_offset, (call.end_lineno, call.end_col_offset),
                        attr.attr if isinstance(attr, ast.Attribute) else attr.id,
                        owners, variable, ast.unparse(call)[:160]))
    return sites


def _visible_selection(root, row, original_test_paths):
    from stateframe.workcopy import frame_source_path_allowed
    from kernel_public_evidence import _public_test_source

    public = set(row.get("public_check_paths") or ())
    public_test_path = row.get("public_test_path", row.get("test_path"))
    if isinstance(public_test_path, str) and public_test_path.endswith(".py"):
        if _public_test_source(row, public_test_path) is not None:
            public.add(public_test_path)
    for key in ("public_tests", "public_test_files"):
        material = row.get(key) or {}
        if isinstance(material, dict):
            public.update(material)
        else:
            public.update(item["path"] for item in material if isinstance(item, dict) and "path" in item)
    if row.get("tier") == "USER-REPO":
        # --check can name just the legacy suite. The user's other original
        # tests stay visible in the worker even on a scoped product edit.
        public.update(row.get("test_file_paths", ()))
        public.update(original_test_paths)
    brief = row.get("_bridge_ordinary_brief", row.get("msg", ""))
    designated = set(row.get("visible_acceptance_cases", ()))
    if isinstance(public_test_path, str) and public_test_path.endswith(".py"):
        if row.get("tier") != "USER-REPO" and _public_test_source(row, public_test_path) is not None:
            designated.add(public_test_path)
    if "visible_acceptance_cases" not in row and row.get("tier") != "USER-REPO":
        designated.update(row.get("public_check_paths", ()))
    all_clauses = [clause for clause in re.split(r"(?<=[.!?])\s+|[;\n]", brief) if clause.strip()]
    # Negative behavior clauses can still name a required API. Keep them in
    # requirement extraction while preventing them from designating a test path.
    requirement_clauses = []
    for clause in all_clauses:
        if re.search(r"\b(?:for example|e\.g\.|optional(?:ly)?)\b", clause, re.I):
            continue
        for part in re.split(r"\s*,?\s+\b(?:but|and|however|except)\b\s+", clause, flags=re.I):
            if re.search(r"\b(?:do not|must not|never)\s+"
                         r"(?:implement|add|provide|support|required?)\b", part, re.I):
                continue
            requirement_clauses.append(part)
    designation_clauses = [clause for clause in all_clauses
                           if not re.search(r"\b(?:for example|e\.g\.|optional(?:ly)?|do not|must not|never)\b",
                                            clause, re.I)]
    qualified = r"([A-Za-z_]\w*(?:\.\w+)*)\.([a-zA-Z_]\w*)"
    brief = "\n".join(requirement_clauses)
    required = set(re.findall(r"(?i:\b(?:implement|add|provide|support|required?)\s+(?:the\s+)?)`?"
                              + qualified, brief))
    required.update(re.findall(qualified + r"(?:\([^)]*\))?`?\s+(?i:must|shall|should)\b", brief))
    api = {}
    private = {"grader", "graders", "grading", "gold", "oracle", "private", "hidden", "hidden_tests"}
    for path in sorted(public):
        if not path.endswith(".py") or private.intersection(Path(path).parts) or not frame_source_path_allowed(path):
            continue
        for clause in designation_clauses:
            if not re.search(r"\b(?:pass(?:es|ing)?|run|pytest|verify|acceptance|checks?|cases?)\b", clause, re.I):
                continue
            for match in re.finditer(r"(?<![\w./-])" + re.escape(path)
                                     + r"((?:::[\w-]+)*(?:\[[^\]\s`]+\])?)(?![\w/-])", clause):
                designated.add(path + match[1])
        file_selectors = {s for s in designated if s.partition("::")[0] == path}
        if required or file_selectors:
            source = _public_test_source(row, path)
            if source is None and row.get("tier") == "USER-REPO":
                file = root / path
                if file.resolve().is_relative_to(root.resolve()) and file.is_file():
                    try:
                        source = file.read_bytes()
                    except OSError:
                        continue
            if source is not None:
                api.update(_case_calls(path, source, required, file_selectors))
    nominees = {node for node, sites in api.items() if any(
        bool(site[4]) for site in sites)}
    selectors = {s for s in designated | nominees if isinstance(s, str)
                 and not private.intersection(Path(s.partition("::")[0]).parts)
                 and frame_source_path_allowed(s.partition("::")[0])
                 and not s.startswith("-") and s.partition("::")[0].endswith(".py")}
    # Pytest can collect overlapping file and node operands twice.
    files = {s for s in selectors if "::" not in s}
    targets = sorted(s for s in selectors if s in files or s.partition("::")[0] not in files)
    return targets, api, designated.intersection(selectors)


def _ignored_input(path):
    return Path(path).name in {".git", "__pycache__", ".pytest_cache", ".test-tmp", ".venv", "venv"}


def _undelivered_inputs(accesses, nodes):
    """Files a case read but did not write that will not be delivered, such as a helper put into ``build``.

    Only files in build folders are named: the project's own setup brings installed packages back, and the
    name of a private file is not for the model.
    """
    from kernel_secret_paths import is_secret_rel

    def in_build_folder(path):
        folders = Path(path).parts[:-1]
        return (not {"build", "dist"}.isdisjoint(folders) and not is_secret_rel(path)
                and not any(part.startswith(".") or part in {"node_modules", "site-packages", "env", "venv"}
                            for part in folders))

    rows = [accesses.get(name) or {} for name in ("__collection__", *nodes)]
    written = {path for row in rows for path in row.get("write", ())}
    return {path for row in rows for path in row.get("read", ())
            if path not in written and in_build_folder(path)}


def _visible_manifest(root):
    from kernel_effects import EffectError, scan

    try:
        manifest = scan(root, exclude=_ignored_input)
    except EffectError as error:
        raise ValueError(str(error)) from error
    for path, entry in manifest.items():
        if entry.kind == "other" or (entry.kind == "symlink" and
                not (root / path).resolve().is_relative_to(root.resolve())):
            raise ValueError(f"visible check cannot snapshot {path}")
    return manifest


def _hashes(manifest):
    return {path: entry.digest for path, entry in manifest.items() if entry.kind != "dir"}


def _case_matches(node, selector):
    node_path, _, node_suffix = node.partition("::")
    selected_path, selected_sep, selected_suffix = selector.partition("::")
    node_path = posixpath.normpath(node_path)
    selected_path = posixpath.normpath(selected_path)
    if selected_sep:
        return node_path == selected_path and (
            node_suffix == selected_suffix or node_suffix.startswith(
                (selected_suffix + "[", selected_suffix + "::")))
    return selected_path == "." or node_path == selected_path or node_path.startswith(selected_path + "/")


def _unsubmitted_scratch_test(path):
    candidate = Path(path)
    return candidate.suffix == ".py" and (
        candidate.name.startswith("test_") or candidate.name.endswith("_test.py"))


def _stable_visible_detail(value, root):
    text = str(value or "")
    try:
        text = text.replace(str(Path(root).resolve()), "<visible-candidate>")
    except (OSError, RuntimeError, ValueError):
        pass
    return text


def _pytest_stderr_reason(stderr, root, fallback, limit=300):
    """Short, stable reason from pytest stderr: path-normalised first, then cut on whole lines.

    A raw tail slice cut words mid-way once paths were long (a remote host turned "unrecognized arguments"
    into "nrecognized arguments"). Prefer pytest's own last "error:" line; otherwise keep whole trailing lines."""
    text = _stable_visible_detail(str(stderr or "").strip(), root)
    if not text:
        return fallback
    lines = [line.rstrip() for line in text.splitlines() if line.strip()]
    errors = [line for line in lines if "error:" in line.lower()]
    if errors:
        idx = max(i for i, line in enumerate(lines) if line in errors)
        kept = lines[idx:]
    else:
        kept = lines[-1:]
        for line in reversed(lines[:-1]):
            if len("\n".join([line, *kept])) > limit:
                break
            kept.insert(0, line)
    out = "\n".join(kept)
    return out if len(out) <= limit else out[:limit - 1] + "…"


_PYTEST_VALUE_OPTIONS = {
    "-o", "--override-ini", "-k", "--keyword", "-m", "--markexpr", "-c", "--config-file", "-p",
    "--confcutdir", "--rootdir", "--import-mode", "--maxfail", "--ignore",
    "--ignore-glob", "--deselect", "--basetemp", "--tb", "--capture", "--color",
    "--junitxml", "--junit-xml", "--html", "-n", "--numprocesses", "-W",
    "--pythonwarnings", "--log-level",
    "--log-file", "--assert",
}


# Options that never take the next argument, so a bare word after one is a target such as ``tests``.
_PYTEST_FLAG_OPTIONS = {
    "--quiet", "--verbose", "--exitfirst", "--showlocals", "--no-showlocals", "--no-header", "--no-summary",
    "--lf", "--last-failed", "--ff", "--failed-first", "--nf", "--new-first", "--sw", "--stepwise",
    "--sw-skip", "--stepwise-skip", "--strict", "--strict-markers", "--strict-config", "--runxfail",
    "--full-trace", "--disable-warnings", "--disable-pytest-warnings", "--cache-clear", "--pyargs",
    "--noconftest", "--keep-duplicates", "--continue-on-collection-errors", "--collect-in-virtualenv",
    "--doctest-modules", "--doctest-ignore-import-errors", "--doctest-continue-on-failure",
    "--setup-show", "--setup-only", "--setup-plan", "--co", "--collect-only", "--pdb", "--trace",
    "--trace-config", "--fixtures", "--fixtures-per-test", "--markers", "--stepwise-reset", "--sw-reset",
    "--no-fold-skipped", "--force-short-summary", "--xfail-tb", "--disable-plugin-autoload",
    "--no-cov", "--no-cov-on-fail", "--cov-branch", "--cov-append", "--cov-reset",
    "--forked", "--looponfail", "--benchmark-only", "--benchmark-skip", "--benchmark-disable",
}
_PYTEST_SHORT_FLAGS = frozenset("qvxslhVfd")
_PYTEST_SHORT_VALUES = frozenset("kmcpnWor")
# Every case the declared command collects, used when it names no target.
_WHOLE_SELECTION = "."


def _looks_like_pytest_target(value):
    return ("::" in value or "/" in value or "\\" in value
            or value.endswith((".py", ".pyc")))


def _pytest_option_complete(token):
    """Whether ``token`` already holds everything it takes; None when the option is unknown.

    Short options can be joined (``-qrA``) and can carry their value (``-n4``, ``-pno:x``).
    """
    if "=" in token or token in _PYTEST_FLAG_OPTIONS:
        return True
    if token in _PYTEST_VALUE_OPTIONS:
        return False
    if token.startswith("--"):
        return None
    for position, letter in enumerate(token[1:], 2):
        if letter in _PYTEST_SHORT_VALUES:
            return position < len(token)
        if letter not in _PYTEST_SHORT_FLAGS:
            return None
    return True


def _pytest_command_parts(raw, *, require_runner=True):
    if isinstance(raw, str):
        try:
            tokens = shlex.split(raw)
        except ValueError:
            return (), ()
    elif isinstance(raw, (list, tuple)) and all(isinstance(item, str) for item in raw):
        tokens = list(raw)
    else:
        return (), ()
    if require_runner:
        runner = next((index for index, token in enumerate(tokens)
                       if Path(token).name in {"pytest", "py.test"}), None)
        if runner is None:
            return (), ()
        args = tokens[runner + 1:]
    else:
        args = tokens
    options, targets = [], []
    index = 0
    while index < len(args):
        token = args[index]
        if token == "--":
            targets.extend(args[index + 1:])
            break
        if not token.startswith("-"):
            targets.append(token)
            index += 1
            continue
        options.append(token)
        complete = _pytest_option_complete(token)
        if complete or index + 1 >= len(args):
            index += 1
            continue
        following = args[index + 1]
        takes_value = (complete is False
                       or (not following.startswith("-") and not _looks_like_pytest_target(following)))
        if takes_value and not following.startswith("-"):
            options.append(following)
            index += 2
        else:
            index += 1
    return tuple(options), tuple(targets)


def _without_pytest_selection_filters(arguments):
    """Remove user selection filters from an independent required-API run."""
    if arguments is None:
        return None
    result = []
    index = 0
    while index < len(arguments):
        token = arguments[index]
        if token in {"-k", "--keyword", "-m", "--markexpr"}:
            index += 2 if index + 1 < len(arguments) else 1
        elif token.startswith(("-k=", "--keyword=", "-m=", "--markexpr=")):
            index += 1
        elif ((token.startswith("-k") and token != "-k")
              or (token.startswith("-m") and token != "-m" and not token.startswith("--"))):
            index += 1
        else:
            result.append(token)
            index += 1
    return tuple(result)


def _declared_pytest_options(row):
    """Keep pytest execution options from the host-declared command, not its targets."""
    options, _ = _pytest_command_parts(row.get("test_command"))
    return options


def _declared_pytest_targets(row, selection_args=None):
    if selection_args is not None:
        _, targets = _pytest_command_parts(selection_args, require_runner=False)
        if targets:
            return targets
    _, targets = _pytest_command_parts(row.get("test_command"))
    return targets


def _pytest_selection_options(arguments):
    """Keep pytest options while replacing command-line file targets with pinned node ids."""
    if arguments is None:
        return None
    return _declared_pytest_options({"test_command": ["pytest", *arguments]})


@lru_cache(maxsize=64)
def _literal_reads(source):
    """Literal paths one test file or fixture file reads.

    Keyed on the text itself, so a changed file is always read anew. Without this, a file was
    parsed once for every test in it, and a large test file kept a run from ever starting.
    """
    found = set()
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, TypeError):
        return frozenset()
    for call in (item for item in ast.walk(tree) if isinstance(item, ast.Call)):
        function = call.func
        name = function.id if isinstance(function, ast.Name) else (
            function.attr if isinstance(function, ast.Attribute) else "")
        if name not in {"open", "read_csv", "read_excel", "read_json", "read_text", "read_bytes", "read"}:
            continue
        if name == "open":
            mode_index = (0 if isinstance(function, ast.Attribute)
                          and isinstance(function.value, ast.Call) else 1)
            mode = call.args[mode_index] if len(call.args) > mode_index else next(
                (keyword.value for keyword in call.keywords if keyword.arg == "mode"), None)
            if isinstance(mode, ast.Constant) and isinstance(mode.value, str) \
                    and any(flag in mode.value for flag in "wax+"):
                continue
        argument = call.args[0] if call.args else None
        if isinstance(function, ast.Attribute) and isinstance(function.value, ast.Call):
            constructor = function.value
            argument = constructor.args[0] if constructor.args else argument
        if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
            found.add(argument.value)
    return frozenset(found)


def _case_literal_inputs(root, nodes, sources, fixtures, *, source_cache=None):
    """Resolve literal read paths in tests/fixtures to task-start workspace files."""
    candidates = set()
    cache = {} if source_cache is None else source_cache
    for node in nodes:
        paths = (node.partition("::")[0], *fixtures.get(node, ()))
        for relative in paths:
            source = sources.get(relative)
            if source is None:
                if relative not in cache:
                    try:
                        cache[relative] = (root / relative).read_text(encoding="utf-8")
                    except (OSError, UnicodeError):
                        cache[relative] = None
                source = cache[relative]
                if source is None:
                    continue
            candidates |= _literal_reads(source)
    result = set()
    root = Path(root).resolve()
    for raw in candidates:
        candidate = (root / raw).resolve()
        try:
            relative = candidate.relative_to(root).as_posix()
        except ValueError:
            continue
        if candidate.is_file() and not relative.endswith(".py") and not _ignored_input(relative):
            result.add(relative)
    return result


def _case_fixture_paths(root, node, discovered):
    """Include applicable conftests even when xdist keeps collection on workers."""
    root = Path(root).resolve()
    paths = set(discovered)
    test_path = Path(node.partition("::")[0])
    directory = (root / test_path).resolve().parent
    while directory == root or directory.is_relative_to(root):
        conftest = directory / "conftest.py"
        if conftest.is_file():
            paths.add(conftest.relative_to(root).as_posix())
        if directory == root:
            break
        directory = directory.parent
    return tuple(sorted(paths))


def _collection_input_paths(accesses):
    bucket = accesses.get("__collection__", {}) if isinstance(accesses, dict) else {}
    return {path for path in bucket.get("read", ())
            if isinstance(path, str) and not path.endswith((".py", ".pyc", ".pyo"))
            and Path(path).name not in {"pytest.ini", "pyproject.toml", "setup.cfg", "tox.ini"}
            and not _ignored_input(path)}


_PYTEST_CONFIG_FILES = {
    "pytest.ini", ".pytest.ini", "pytest.toml", ".pytest.toml",
    "pyproject.toml", "setup.cfg", "tox.ini",
}


def _collection_control(path):
    name = Path(path).name
    return name == "conftest.py" or name in _PYTEST_CONFIG_FILES


def _pytest_discovery_options(path, raw):
    """Separate pytest's import paths from its other discovery options."""
    if raw is None:
        return None, {}, None
    name = Path(path).name
    source = raw.decode("utf-8")
    if name.endswith(".toml"):
        document = tomllib.loads(source)
        if name == "pyproject.toml":
            options = document.get("tool", {}).get("pytest", {})
            if "ini_options" in options:
                if set(options) != {"ini_options"}:
                    raise ValueError("mixed pytest configuration modes")
                mode, options = "ini", options["ini_options"]
            else:
                mode = "toml"
                if not options:
                    return None, {}, None
        else:
            mode, options = "toml", document.get("pytest", {})
    else:
        parser = configparser.ConfigParser(interpolation=None)
        parser.optionxform = str
        parser.read_string(source)
        section = "tool:pytest" if name == "setup.cfg" else "pytest"
        if not parser.has_section(section) and name not in {"pytest.ini", ".pytest.ini"}:
            return None, {}, None
        mode, options = "ini", dict(parser.items(section)) if parser.has_section(section) else {}
    return mode, {key: value for key, value in options.items() if key != "pythonpath"}, options.get("pythonpath")


def _declared_product_paths(row):
    from stateframe.workcopy import frame_source_path_allowed

    files = row.get("files")
    if isinstance(files, dict):
        paths = set(files)
    elif isinstance(files, (list, tuple)):
        paths = {item.get("path") for item in files if isinstance(item, dict)}
    else:
        paths = set()
    public = set(row.get("public_check_paths") or ())
    for key in ("public_tests", "public_test_files"):
        material = row.get(key)
        if isinstance(material, dict):
            public.update(material)
        elif isinstance(material, (list, tuple)):
            public.update(item.get("path") for item in material if isinstance(item, dict))
    declared_targets = set()
    target_keys = ["visible_target_path", "target", "target_path", "target_paths",
                   "edit_paths", "output_path", "output_paths"]
    # A CLI entry is a starting-file hint. An explicit edit scope identifies
    # every file chosen with --edit, including the second and later operands.
    if row.get("scope_source") == "explicit" and row.get("scoped_edits"):
        declared_targets.update(paths)
    if row.get("tier") != "USER-REPO" and not row.get("scope_source"):
        target_keys.append("entry")
    for key in target_keys:
        value = row.get(key)
        if isinstance(value, str):
            declared_targets.add(posixpath.normpath(value))
        elif key == "entry" and isinstance(value, dict):
            path = value.get("path")
            if isinstance(path, str):
                declared_targets.add(posixpath.normpath(path))
        elif isinstance(value, (list, tuple, set)):
            declared_targets.update(posixpath.normpath(item) for item in value if isinstance(item, str))
            if key == "entry":
                declared_targets.update(posixpath.normpath(item["path"]) for item in value
                                        if isinstance(item, dict) and isinstance(item.get("path"), str))
    paths.update(declared_targets)
    brief = row.get("_bridge_ordinary_brief", row.get("msg", ""))
    if not isinstance(brief, str):
        brief = ""
    result = set()
    for path in paths:
        if not isinstance(path, str) or path in public or not frame_source_path_allowed(path):
            continue
        mentioned_at = brief.find(path)
        mentioned_as_output = False
        if mentioned_at >= 0:
            before = brief[:mentioned_at].casefold()
            input_terms = list(re.finditer(
                r"\b(?:use|using|from|read|load|input|source|consume|based on)\b", before))
            output_terms = list(re.finditer(r"\b(?:build|create|write|produce|save|generate|add|correct|update)\b", before))
            last_input = input_terms[-1].start() if input_terms else -1
            last_output = output_terms[-1].start() if output_terms else -1
            after = brief[mentioned_at + len(path):]
            output_role = re.match(r"[`'\"]?\s+as\s+(?:(?:the|an?)\s+)?(?:output|destination)\b",
                                   after, re.I)
            mentioned_as_output = last_input <= last_output or bool(output_role)
        if path not in declared_targets and not mentioned_as_output:
            continue
        parts = Path(path).parts
        if (any(part in {"test", "tests", "__tests__"} for part in parts)
                or Path(path).name.startswith("test_") or Path(path).name.endswith("_test.py")
                or Path(path).name == "conftest.py"):
            continue
        result.add(path)
    return result


class VisibleCases:
    """Original case identities and host receipts, retained with the runtime checkpoint."""

    def __init__(self, root, nodes, inputs, api, designated, pin_error="", fixtures=None,
                 pytest_args=(), selection_args=None, case_inputs=None, product_paths=()):
        from stateframe.workcopy import frame_source_path_allowed

        self.root = root
        self.nodes = nodes
        # What the working copy leaves out is no input of the submission: no candidate can hold or restore it.
        self.inputs = {path: digest for path, digest in inputs.items() if frame_source_path_allowed(path)}
        self.api = api
        self.designated = designated
        self.pin_error = pin_error
        self.fixtures = fixtures or {}
        self.pytest_args = tuple(pytest_args)
        self.selection_args = (None if selection_args is None else tuple(selection_args))
        self.case_inputs = case_inputs or {}
        self.product_paths = frozenset(product_paths)
        self.pinned_paths = {node.partition("::")[0] for node in nodes if ".py" in node}
        self.pinned_paths.update(path for paths in self.fixtures.values() for path in paths)
        self.pinned_paths.update(path for paths in self.case_inputs.values() for path in paths)
        self.receipts = {}
        self.undelivered = set()  # files outside the change that the last evaluation read
        self.told = set()
        self.retry_sources = None
        self.implicit_selection = False

    def _binding(self, runtime):
        from kernel_done_is_submit_authority import artifact_digest

        manifest = _visible_manifest(self.root)
        snapshot = getattr(runtime, "_visible_submission_sources", None)
        sources = snapshot() if snapshot is not None else None
        candidate = artifact_digest(sources) if sources is not None else ""
        environment = getattr(getattr(runtime, "journal", None), "manifest", {}).get("environment_revision", "")
        hashes = _hashes(manifest)
        relevant = set(self.inputs) | (set(sources) if sources is not None else set())
        relevant.update(path for path in hashes if not _unsubmitted_scratch_test(path))
        binding = {path: hashes.get(path) for path in sorted(relevant)}
        workspace = hashlib.sha256(json.dumps(
            binding, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()
        return (workspace, candidate, environment), manifest, sources

    def verify(self, runtime):
        key, manifest, sources = self._binding(runtime)
        if key not in self.receipts:
            hashes = _hashes(manifest)
            # The coverage authority can preserve the parent's original CRLF
            # bytes for public files normalized during worker setup.
            overlays = {}
            if sources is not None:
                for path, value in sources.items():
                    if value is None:
                        if path in hashes:
                            overlays[path] = None
                        continue
                    raw = value.encode() if isinstance(value, str) else value
                    if hashlib.sha256(raw).hexdigest() != hashes.get(path):
                        overlays[path] = raw
            for path, raw in overlays.items():
                if raw is None:
                    hashes.pop(path, None)
                else:
                    hashes[path] = hashlib.sha256(raw).hexdigest()
            from kernel_original_tests import record_contested
            row = getattr(getattr(runtime, "owner", None), "task_row", {})
            originals = row.get("original_test_hashes") if row.get("protect_tests") in {"off", "task"} else None
            edited = {path for path, digest in (originals or {}).items() if hashes.get(path) != digest}
            evaluation_hashes = hashes
            if edited:
                evaluation_hashes = {**hashes, **{path: originals[path] for path in edited}}
            contested = {}
            if originals:
                detail, observed_inputs = self._evaluate(
                    manifest, evaluation_hashes, overlays, edited=edited, contested=contested,
                    original_tests=originals)
                notes = record_contested(runtime, edited, contested,
                                         passed=(edited & {node.partition("::")[0] for node in self.nodes}
                                                 if not detail else ()))
            else:
                detail, observed_inputs = self._evaluate(manifest, hashes, overlays)
                notes = ()
            if not detail and sources is not None:
                if not self._matches_submission(hashes, sources, self.pinned_paths | observed_inputs):
                    detail = f"unverified — {self.nodes[0]}: checked inputs differ from the submitted candidate"
            news = self.undelivered - self.told
            if not detail and news:
                # Said once. The next done passes, and the user's result names the files again.
                self.told |= news
                shown = ", ".join(sorted(news)[:5]) + (f" and {len(news) - 5} more" if len(news) > 5 else "")
                return (f"not submitted yet: the tests read {shown}, which will not be part of the delivered change, "
                        "because a run leaves files with that folder or file name out. If the project needs them, "
                        "put them elsewhere. Call done again to submit as it is.")
            self.receipts[key] = detail
            journal = getattr(runtime, "journal", None)
            if journal is not None:
                journal.emit("visible_case_receipt", workspace_digest=key[0], artifact_digest=key[1],
                             cases=list(self.nodes), detail=detail, dispatch=False,
                             **({"contested_originals": list(notes)} if notes else {}))
        return self.receipts[key]

    def _resolve_designation(self, manifest, hashes, overlays, **integrity):
        # Discover the original cases with the repaired product and import path.
        # Keep selection controls pinned so discovery cannot lose a required case.
        original = self.retry_sources
        discovery = dict(overlays)
        changed = {path: raw for path, raw in original.items() if hashes.get(path) != self.inputs[path]}
        changed.update({path: None for path in hashes.keys() - self.inputs.keys()
                        if _collection_control(path) or _unsubmitted_scratch_test(path)})
        repaired_configs = set()
        for path, raw in changed.items():
            if Path(path).name in _PYTEST_CONFIG_FILES and self._preserves_discovery_options(
                    path, raw, manifest, overlays):
                repaired_configs.add(path)
                continue
            discovery[path] = raw
        targets = [s for s in self.designated if not any(
            s != parent and _case_matches(s, parent) for parent in self.designated)]
        # Without a target the command's own arguments and configuration choose the cases.
        nodes, _, _, fixtures, accesses = run_visible_pytest(
            self.root, manifest, () if getattr(self, "implicit_selection", False) else targets,
            collect=True, overlays=discovery,
            pytest_args=self.pytest_args, collection_args=_pytest_selection_options(self.selection_args),
            **integrity)
        for selector in self.designated:
            if not any(_case_matches(node, selector) for node in nodes):
                raise ValueError(f"original selection did not collect {selector}")
        if not nodes:
            raise ValueError("original visible selection did not collect a required case")
        collection_inputs = _collection_input_paths(accesses) - repaired_configs
        for node in nodes:
            self.fixtures[node] = _case_fixture_paths(self.root, node, fixtures.get(node, ()))
            inputs = _case_literal_inputs(self.root, (node,), original, self.fixtures)
            self.case_inputs[node] = sorted(inputs | collection_inputs)
            self.pinned_paths.update((node.partition("::")[0], *self.fixtures[node], *self.case_inputs[node]))
        api_only = set(self.nodes) - set(self.designated)
        self.nodes = tuple(sorted(set(nodes) | api_only))
        self.designated = tuple(sorted(nodes))
        self.retry_sources = None
        self.pin_error = ""

    def _preserves_discovery_options(self, path, original, manifest, overlays):
        from kernel_effects import EffectError, _capture_source, _stream_source

        try:
            candidate = overlays.get(path)
            if path not in overlays and path in manifest:
                entry = manifest[path]
                output = BytesIO()
                with _capture_source(self.root, path, entry) as fd:
                    _stream_source(fd, path, entry, output)
                candidate = output.getvalue()
            before_mode, before_options, before_pythonpath = _pytest_discovery_options(path, original)
            after_mode, after_options, after_pythonpath = _pytest_discovery_options(path, candidate)
            if before_pythonpath == after_pythonpath or before_options != after_options:
                return False
            if before_mode == after_mode:
                return True
            # A config file can shadow a different config. Permit changes to
            # config discovery only when no original options can affect selection.
            return not any(_pytest_discovery_options(config, raw)[1]
                           for config, raw in self.retry_sources.items()
                           if Path(config).name in _PYTEST_CONFIG_FILES)
        except (OSError, ValueError, configparser.Error, AttributeError, TypeError, EffectError, RecursionError):
            return False

    def _changed_pinned_input(self, hashes, paths_to_check=None):
        for node in self.nodes:
            case_inputs = self.case_inputs.get(node, ())
            paths = (node.partition("::")[0], *self.fixtures.get(node, ()), *case_inputs)
            for path in paths:
                if paths_to_check is not None and path not in paths_to_check:
                    continue
                if path in self.product_paths and path in case_inputs:
                    continue
                if path in self.inputs and hashes.get(path) != self.inputs[path]:
                    return node, path
        return None

    def _run_cases(self, manifest, overlays, **integrity):
        # Use the original collection scope. A changed -k, plugin or
        # parameter list must not turn an empty selection into green.
        api_only = [node for node in self.nodes
                    if any(_case_matches(node, api_node) and any(site[4] for site in sites)
                           for api_node, sites in self.api.items())
                    and not any(_case_matches(node, selector) for selector in self.designated)]
        ordinary = [node for node in self.nodes if node not in api_only]
        collected, phases, calls, accesses = [], {}, {}, {}
        collection_inputs = set()
        for targets, ignore_filters in ((ordinary, False), (api_only, True)):
            if not targets:
                continue
            observed, current_phases, current_calls, _, current_accesses = run_visible_pytest(
                self.root, manifest, sorted(set(targets)), pinned=targets,
                api_sites=self.api, overlays=overlays, pytest_args=self.pytest_args,
                collection_args=_pytest_selection_options(self.selection_args),
                ignore_selection_filters=ignore_filters, **integrity)
            collected.extend(observed)
            phases.update(current_phases)
            calls.update(current_calls)
            accesses.update(current_accesses)
            writes = current_accesses.get("__collection__", {}).get("write", ())
            collection_inputs.update(_collection_input_paths(current_accesses).difference(writes))
        return sorted(set(collected)), phases, calls, accesses, collection_inputs

    def _observed_case_inputs(self, nodes, accesses):
        for node in nodes:
            access = accesses.get(node, {})
            for path in sorted(set(access.get("read", ())) - set(access.get("write", ()))):
                if path in self.inputs and path not in self.product_paths and not path.endswith(".py"):
                    yield node, path

    @staticmethod
    def _pinned_input_detail(node, path, hashes):
        change = "edited" if path in hashes else "deleted"
        return (f"{node}: pinned input {path} was {change}. "
                "Restore the original input and rerun the test before submitting.")

    def _evaluate(self, manifest, hashes, overlays, *, edited=(), contested=None, original_tests=None):
        integrity = {"original_tests": original_tests} if original_tests else {}
        if self.pin_error and not self.inputs:
            return f"unverified — {self.nodes[0]}: {self.pin_error}", set()
        if getattr(self, "retry_sources", None) is not None:
            try:
                self._resolve_designation(manifest, hashes, overlays, **integrity)
            except (OSError, ValueError) as error:
                return f"unverified — {self.nodes[0]}: {_stable_visible_detail(error, self.root)}", set()
        if conflict := self._changed_pinned_input(hashes):
            return self._pinned_input_detail(*conflict, hashes), set()
        try:
            collected, phases, calls, accesses, _ = self._run_cases(manifest, overlays, **integrity)
        except (OSError, ValueError) as error:
            return f"unverified — {self.nodes[0]}: {_stable_visible_detail(error, self.root)}", set()
        observed_inputs = set()
        self.undelivered = {path for path in _undelivered_inputs(accesses, collected) if path in hashes}
        by_node = {}
        for selector in self.nodes:
            actual = [node for node in collected if _case_matches(node, selector)]
            if not actual:
                return (f"{selector} was deselected. Restore its selection and rerun it before submitting.",
                        observed_inputs)
            by_node[selector] = actual
        for actual_nodes in by_node.values():
            for node, path in self._observed_case_inputs(actual_nodes, accesses):
                observed_inputs.add(path)
                if hashes.get(path) != self.inputs[path]:
                    return self._pinned_input_detail(node, path, hashes), observed_inputs
        unverified = ""
        failed_nodes = set()
        refusal = ""
        for selector, actual_nodes in by_node.items():
            for node in actual_nodes:
                outcomes = phases.get(node, {})
                for phase in ("setup", "call", "teardown"):
                    status, site, detail = outcomes.get(phase, ("unverified", "", "pytest did not finish the case"))
                    if status == "passed":
                        continue
                    if status != "failed":
                        unverified = unverified or f"unverified — {node}: {detail}"
                        continue
                    if node not in calls and selector not in self.designated and not any(
                            _case_matches(node, item) for item in self.designated):
                        # An incidental failure before the required lookup is not an API witness.
                        continue
                    path = node.partition("::")[0]
                    if path in edited:
                        if node not in failed_nodes:
                            failed_nodes.add(node)
                            contested[path] = contested.get(path, 0) + 1
                        continue
                    call = calls.get(node)
                    location = f"calling `{call}` at `{site}`" if call and call not in site else f"`{site}`"
                    refusal = refusal or (f"{node} failed at {location}. Observed {detail}. "
                                          "Repair this call and rerun the test before submitting.")
        return refusal or unverified, observed_inputs

    def checked(self, runtime, sources=None):
        from kernel_done_is_submit_authority import artifact_digest

        key, manifest, _ = self._binding(runtime)
        if self.receipts.get(key) != "":
            return False
        if sources is None:
            return True
        if key[1]:
            return key[1] == artifact_digest(sources)
        return self._matches_submission(_hashes(manifest), sources, self.pinned_paths)

    def _matches_submission(self, hashes, sources, pinned_paths):
        # Compare task-start files and the sealed candidate, while ignoring only
        # newly created scratch test modules that are outside the artifact, and
        # what the working copy leaves out: no candidate can hold it.
        from stateframe.workcopy import frame_source_path_allowed

        checked_paths = set(self.inputs) | set(sources)
        checked_paths.update(path for path in hashes
                             if path not in self.inputs and path not in sources
                             and not _unsubmitted_scratch_test(path) and frame_source_path_allowed(path))
        checked_paths.update(pinned_paths)
        submitted = dict(self.inputs)
        for path, value in sources.items():
            if value is None:
                submitted.pop(path, None)
            else:
                raw = value.encode() if isinstance(value, str) else value
                submitted[path] = hashlib.sha256(raw).hexdigest()
        return all(hashes.get(path) == submitted.get(path) for path in checked_paths)


def pin_visible_cases(runtime, root, row, *, original_test_paths=()):
    if row.get("runner_kind", "pytest") != "pytest":
        return
    original_test_paths = tuple(original_test_paths)
    pytest_args = _declared_pytest_options(row)
    selection_args = row.get("visible_collection_args")
    if selection_args is not None and (
            not isinstance(selection_args, (list, tuple))
            or any(not isinstance(item, str) for item in selection_args)):
        selection_error = "declared pytest selection arguments are invalid"
        selection_args = None
    else:
        selection_error = str(row.get("visible_selection_error") or "")
    collection_inputs = set()
    implicit_selection = False
    if selection_args is not None:
        try:
            inventory, _, _, _, inventory_accesses = run_visible_pytest(
                root, _visible_manifest(root), (), collect=True, collection_args=selection_args,
                pytest_args=pytest_args)
            collection_inputs.update(_collection_input_paths(inventory_accesses))
            row = {**row, "visible_acceptance_cases": sorted(set(inventory) | set(row.get("visible_acceptance_cases", ())))}
        except (ValueError, OSError) as error:
            selection_error = selection_error or str(error)
    selectors, api, designated = _visible_selection(root, row, original_test_paths)
    api_nodes = {node for node, sites in api.items()
                 if any(bool(site[4]) for site in sites)}
    if selection_error:
        declared_targets = _declared_pytest_targets(row, selection_args)
        if declared_targets:
            designated.update(declared_targets)
            selectors = sorted(set(selectors) | designated)
        elif not selectors:
            # Collection failed before any case was known. Collect the declared selection
            # again once the code imports, instead of refusing every later done.
            designated.add(_WHOLE_SELECTION)
            selectors = [_WHOLE_SELECTION]
            implicit_selection = True
    if not selectors:
        return
    nodes = list(selectors)
    hashes = {}
    fixtures = {}
    reason = selection_error
    retry_sources = None
    try:
        manifest = _visible_manifest(root)
        hashes = _hashes(manifest)
        collected, _, _, fixtures, collection_accesses = run_visible_pytest(
            root, manifest, () if implicit_selection else selectors, collect=True, pytest_args=pytest_args,
            collection_args=_pytest_selection_options(selection_args))
        collection_inputs.update(_collection_input_paths(collection_accesses))
        ordinary_nodes = {n for n in collected if any(_case_matches(n, s) for s in designated)}
        if api_nodes:
            api_collected, _, _, api_fixtures, api_accesses = run_visible_pytest(
                root, manifest, sorted(api_nodes), collect=True, pytest_args=pytest_args,
                collection_args=_pytest_selection_options(selection_args),
                ignore_selection_filters=True)
            collected = sorted(set(collected) | set(api_collected))
            fixtures.update(api_fixtures)
            collection_inputs.update(_collection_input_paths(api_accesses))
        missing = next((s for s in sorted(designated) if not any(_case_matches(n, s) for n in collected)), None)
        if missing:
            raise ValueError(f"original selection did not collect {missing}")
        nodes = [n for n in collected
                 if any(_case_matches(n, s) for s in designated | api_nodes)]
        if not nodes:
            if not (designated or api_nodes or selection_error):
                return
            raise ValueError("original visible selection did not collect a required case")
        # A designated file can contain additional API cases outside the
        # command's -k/-m selection. Run those under the independent API policy.
        designated = ordinary_nodes
    except (OSError, ValueError) as error:
        if not (designated or api_nodes or selection_error):
            return  # No executable public API witness or designated obligation.
        nodes = sorted(set(designated) | api_nodes) or [_WHOLE_SELECTION]
        reason = _stable_visible_detail(error, root)
        if designated and hashes:
            target_paths = {s.partition("::")[0] for s in designated}
            # A custom python_files pattern gives test files any name, so take the runner's own lists too.
            public_paths = (set(original_test_paths) | target_paths | set(row.get("test_file_paths") or ())
                            | set(row.get("original_test_hashes") or ()))
            if isinstance(row.get("public_tests"), dict):
                public_paths.update(row["public_tests"])
            try:
                retry_sources = {
                    path: (root / path).read_bytes() for path in hashes
                    if _collection_control(path) or (
                        (path in public_paths or _unsubmitted_scratch_test(path))
                        and any(_case_matches(path, target) for target in target_paths))
                }
            except OSError as snapshot_error:
                hashes = {}
                reason = _stable_visible_detail(snapshot_error, root)
    source_map = {}
    try:
        from kernel_public_evidence import _public_test_source
        for node in nodes:
            path = node.partition("::")[0]
            source = _public_test_source(row, path)
            if isinstance(source, str):
                source_map[path] = source
    except (ImportError, TypeError, ValueError):
        source_map = {}
    fixture_map = {node: _case_fixture_paths(root, node, fixtures.get(node, ()))
                   for node in nodes}
    product_paths = _declared_product_paths(row)
    source_cache = {}
    case_inputs = {node: sorted(_case_literal_inputs(root, (node,), source_map, fixture_map, source_cache=source_cache)
                                | collection_inputs)
                   for node in nodes}
    gate = VisibleCases(root, tuple(sorted(nodes)), hashes, api, tuple(sorted(designated)), reason,
                        fixture_map, pytest_args,
                        selection_args, case_inputs, product_paths)
    gate.retry_sources = retry_sources
    gate.implicit_selection = implicit_selection
    runtime._visible_cases = gate
    journal = getattr(runtime, "journal", None)
    if journal is not None:
        pins = {node: {p: hashes.get(p) for p in (
                    node.partition("::")[0], *gate.fixtures.get(node, ()),
                    *gate.case_inputs.get(node, ()))}
                for node in gate.nodes}
        journal.emit("visible_cases_pinned", cases=pins, dispatch=False)


def changed_delivery_input(parent, candidate, row, changed_paths):
    """Find a changed task-start input without relying on a model calling done."""
    from types import SimpleNamespace

    runtime = SimpleNamespace()
    pin_visible_cases(runtime, parent, row, original_test_paths=row.get("test_file_paths", ()))
    cases = getattr(runtime, "_visible_cases", None)
    if cases is None:
        return None
    if cases.pin_error and not cases.inputs:
        raise ValueError("could not establish the original visible check inputs")
    cases.root = candidate
    manifest = _visible_manifest(candidate)
    hashes = _hashes(manifest)
    paths_to_check = set(changed_paths)
    original_selection_ready = not cases.pin_error
    if cases.retry_sources is not None:
        cases._resolve_designation(manifest, hashes, {})
    if conflict := cases._changed_pinned_input(hashes, paths_to_check):
        return conflict[1]
    # Python modules can be pinned as tests or fixtures, above. Other inputs
    # can also become known only when a visible case actually opens a file.
    paths_to_check = {path for path in paths_to_check
                      if path in cases.inputs and path not in cases.product_paths
                      and not path.endswith(".py")}
    if not paths_to_check:
        return None
    # An edit can change which input is selected. Preserve an input read
    # only by the task-start cases as well as one read by the candidate.
    roots = (candidate, parent) if original_selection_ready else (candidate,)
    for root in roots:
        cases.root = root
        checked_manifest = manifest if root == candidate else _visible_manifest(root)
        collected, _, _, accesses, collection_inputs = cases._run_cases(checked_manifest, {})
        if any(not any(_case_matches(node, selector) for node in collected) for selector in cases.nodes):
            raise ValueError("could not establish the original visible check selection")
        if changed_collection_inputs := paths_to_check & collection_inputs:
            return min(changed_collection_inputs)
        for _, path in cases._observed_case_inputs(collected, accesses):
            if path in paths_to_check:
                return path
    return None
