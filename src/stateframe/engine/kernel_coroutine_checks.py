"""Run a generated check that is a coroutine when the project has no pytest plugin for it.

``coroutine_checks`` is copied by source into the pytest child, so it uses only the standard
library and pytest. It touches the named generated check files alone. The project's own tests, and
every coroutine test another plugin runs, behave as they do under the project's own command.
"""
from __future__ import annotations

import inspect


# Marks the test in a junit report.
COROUTINE_PROPERTY = "stateframe_coroutine_check"
COROUTINE_NOTE = ("A model wrote this async check from the task text, and the check itself may be wrong. "
                  "Compare it with the task before you change code for it. It does not hold up done.")


def coroutine_checks(files):
    """A pytest plugin for the generated check ``files``. ``ran`` holds the node IDs it ran."""
    import asyncio
    import contextvars
    import inspect
    import sys
    import unittest
    from pathlib import Path

    import pytest

    owned = {Path(file).resolve() for file in files}
    missing = object()

    coroutine_function = inspect.iscoroutinefunction

    def asynchronous(function):
        return coroutine_function(function) or inspect.isasyncgenfunction(function)

    async def alone(awaitable):
        """Await, then cancel the tasks it left running, as asyncio.run does."""
        before = asyncio.all_tasks()
        try:
            return await awaitable
        finally:
            left = asyncio.all_tasks() - before
            for task in left:
                task.cancel()
            await asyncio.gather(*left, return_exceptions=True)

    class CoroutineChecks:
        def __init__(self):
            self.ran = set()
            self.runner = None

        def run(self, coroutine):
            """Fixtures and test share one loop, and the test sees context variables a fixture set."""
            if self.runner is None:
                self.runner = asyncio.Runner()
            context = contextvars.copy_context()
            try:
                return self.runner.run(coroutine, context=context)
            finally:
                for variable, value in context.items():
                    if variable.get(missing) is not value:
                        variable.set(value)

        def claims(self, item):
            # A trio project needs its own runner. An asyncio loop would report a false failure.
            path = Path(getattr(item, "path", None) or item.fspath).resolve()
            return path in owned and hasattr(asyncio, "Runner") and "trio" not in sys.modules

        def another_runner(self, config):
            """Another plugin may run this test, on a loop our fixtures would not share."""
            for hook in config.hook.pytest_pyfunc_call.get_hookimpls():
                name = getattr(hook.plugin, "__name__", type(hook.plugin).__module__)
                if hook.plugin is not self and name.partition(".")[0] != "_pytest":
                    return True
            return False

        def synchronous(self, item):
            original = item.obj

            def check(*args, **kwargs):
                item.obj = original  # pytest trims the traceback to the function the check defines
                self.ran.add(item.nodeid)
                item.user_properties.append(("stateframe_coroutine_check", "1"))
                try:
                    return self.run(alone(original(*args, **kwargs)))
                finally:
                    if "trio" in sys.modules:
                        self.ran.discard(item.nodeid)
                        pytest.fail("this async check needs a pytest plugin for trio", pytrace=False)

            return check

        def pytest_configure(self, config):
            # Without its plugin a marker is unknown, which strict projects turn into an error.
            for name in ("asyncio", "anyio"):
                config.addinivalue_line("markers", f"{name}: run a coroutine test")

        def pytest_fixture_setup(self, fixturedef, request):
            function, item = fixturedef.func, request._pyfuncitem
            if (not asynchronous(function) or not coroutine_function(getattr(item, "obj", None))
                    or not self.claims(item) or self.another_runner(request.config)):
                return
            instance = request.instance
            if inspect.ismethod(function) and type(function.__self__) is type(instance):
                function = function.__func__.__get__(instance)
            if coroutine_function(function):
                def fixture(**kwargs):
                    return self.run(function(**kwargs))
            else:
                def fixture(**kwargs):
                    stream = function(**kwargs)

                    async def advance():
                        return await anext(stream, missing)

                    yield self.run(advance())
                    if self.run(advance()) is not missing:
                        yield  # pytest reports a fixture that yields twice
            fixturedef.func = fixture

        def pytest_pyfunc_call(self, pyfuncitem):
            """Only reached when no plugin ran the test. Pytest's own hook then calls the result."""
            if not coroutine_function(pyfuncitem.obj) or not self.claims(pyfuncitem):
                return
            fixtures = pyfuncitem._fixtureinfo.name2fixturedefs
            if any(asynchronous(inspect.unwrap(fixture.func)) for name in pyfuncitem.fixturenames
                   for fixture in fixtures.get(name, ())[-1:]):
                return  # Its value was not made on our loop, or was not made at all.
            pyfuncitem.obj = self.synchronous(pyfuncitem)

        @pytest.hookimpl(tryfirst=True)
        def pytest_runtest_call(self, item):
            """A plain TestCase never awaits a coroutine method and calls that a pass."""
            owner = getattr(item, "cls", None)
            if (isinstance(owner, type) and issubclass(owner, unittest.TestCase)
                    and not issubclass(owner, unittest.IsolatedAsyncioTestCase)
                    and coroutine_function(item.obj) and self.claims(item)):
                item.obj = self.synchronous(item)

        def pytest_unconfigure(self, config):
            if self.runner is not None:
                self.runner.close()

    return CoroutineChecks()


def plugin_source() -> str:
    """The plugin factory as source for the pytest child."""
    return inspect.getsource(coroutine_checks)
