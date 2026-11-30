"""Configuration metadata for StateFrame."""

from contextlib import contextmanager
from threading import Condition, get_ident


class _ConfigurationLock:
    """Isolate temporary environment writes from runs that only read it."""

    def __init__(self):
        self._condition = Condition()
        self._readers: dict[int, int] = {}
        self._waiting = 0
        self._writer: int | None = None
        self._write_depth = 0
        self._suspended_reads = 0

    def __enter__(self):
        owner = get_ident()
        with self._condition:
            if self._writer != owner:
                # A synchronous nested run can need write access while its caller
                # is paused in a shared scope. Suspend those reads until it returns.
                reads = self._readers.pop(owner, 0)
                self._waiting += 1
                self._condition.notify_all()
                try:
                    self._condition.wait_for(lambda: self._writer is None and not self._readers)
                except BaseException:
                    if reads:
                        self._condition.wait_for(lambda: self._writer is None)
                        self._readers[owner] = reads
                    raise
                finally:
                    self._waiting -= 1
                    self._condition.notify_all()
                self._writer = owner
                self._suspended_reads = reads
            self._write_depth += 1

    def __exit__(self, *_):
        with self._condition:
            self._write_depth -= 1
            if not self._write_depth:
                if self._suspended_reads:
                    self._readers[get_ident()] = self._suspended_reads
                self._suspended_reads = 0
                self._writer = None
                self._condition.notify_all()

    @contextmanager
    def shared(self):
        owner = get_ident()
        with self._condition:
            self._condition.wait_for(lambda: self._writer == owner or (
                self._writer is None and (not self._waiting or owner in self._readers)))
            self._readers[owner] = self._readers.get(owner, 0) + 1
        try:
            yield
        finally:
            with self._condition:
                depth = self._readers[owner] - 1
                if depth:
                    self._readers[owner] = depth
                else:
                    del self._readers[owner]
                    self._condition.notify_all()


configuration_lock = _ConfigurationLock()
