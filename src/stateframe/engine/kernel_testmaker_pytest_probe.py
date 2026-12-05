"""Attach call-phase exception provenance to TESTMAKER's scratch JUnit report."""

import builtins
import inspect
import json
from itertools import islice
from pathlib import Path

import pytest


def _origin(error: BaseException, root: Path) -> list[str] | bool | None:
    cls = type(error)
    if not isinstance(error, Exception) or vars(builtins).get(cls.__name__) is cls:
        return False
    try:
        path = Path(inspect.getfile(cls)).resolve()
        return [path.relative_to(root).as_posix(), cls.__qualname__]
    except ValueError:
        return False
    except (OSError, RuntimeError, TypeError):
        return None


def _position(error: BaseException, target: Path) -> tuple[int | None, int | None]:
    line = column = None
    traceback = error.__traceback__
    while traceback is not None:
        code = traceback.tb_frame.f_code
        if Path(code.co_filename) == target:
            line, column = traceback.tb_lineno, None
            if traceback.tb_lasti >= 0:
                position = next(
                    islice(code.co_positions(), traceback.tb_lasti // 2, None), None
                )
                if position is not None and position[0] == line:
                    column = position[2]
        traceback = traceback.tb_next
    return line, column


def _product_location(error: BaseException, root: Path, target: Path) -> str:
    location = ""
    traceback = error.__traceback__
    while traceback is not None:
        code, line = traceback.tb_frame.f_code, traceback.tb_lineno
        traceback = traceback.tb_next
        path = (root / code.co_filename).resolve()
        if path == target or not path.is_relative_to(root):
            continue
        relative = path.relative_to(root)
        if (relative.suffix == ".py" and relative.name not in {"test.py", "conftest.py"}
                and not relative.name.startswith("test_") and not relative.name.endswith("_test.py")
                and not {"test", "tests"}.intersection(relative.parts[:-1])
                and not any(part.startswith(".") for part in relative.parts)):
            location = f"{relative}:{line} in {code.co_qualname}"
    return location


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo):
    """Record the failure from the original traceback, before JUnit flattens it."""
    result = yield
    report = result.get_result()
    if report.when == "call" and report.failed and call.excinfo is not None:
        error = call.excinfo.value
        line, column = _position(error, item.path)
        root = Path(__file__).resolve().parent
        evidence = {
            "exception_origin": _origin(error, root),
            "failure_line": line,
            "failure_column": column,
            "failure_location": _product_location(error, root, item.path),
        }
        item.user_properties.append(
            ("stateframe_testmaker_failure", json.dumps(evidence))
        )
