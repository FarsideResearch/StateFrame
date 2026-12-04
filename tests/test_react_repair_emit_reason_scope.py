"""emit_reason must resolve to the module-level import in every react_repair scope.

A function-local ``from kernel_reason_log import emit_reason`` makes the name
local to the whole enclosing function, so earlier calls (the world-cache
fail-open path hit by the selectors fallback) raise UnboundLocalError.
"""
from __future__ import annotations

import pathlib
import symtable

from stateframe.engine.probes import react_repair

_NAME = "emit_reason"


def _local_scopes(table: symtable.SymbolTable, path: str = ""):
    here = f"{path}/{table.get_name()}"
    if table.get_type() == "function":
        try:
            sym = table.lookup(_NAME)
        except KeyError:
            sym = None
        if sym is not None and sym.is_local():
            yield here
    for child in table.get_children():
        yield from _local_scopes(child, here)


def test_emit_reason_is_never_function_local():
    source = pathlib.Path(react_repair.__file__).read_text(encoding="utf-8")
    table = symtable.symtable(source, react_repair.__file__, "exec")
    assert table.lookup(_NAME).is_imported()
    assert list(_local_scopes(table)) == []
