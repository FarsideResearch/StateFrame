"""A model server that answers a number of requests and is then down (HTTP 503).

503 on purpose: after a 400 the run ends as HARNESS_CONTRACT and resume refuses it, so a resume
test built on 400 would pass without replaying anything.
"""
from __future__ import annotations

import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import enginecheck

from stateframe.scripted_endpoint import make_handler


def outage_after(answers: int):
    """A handler factory for the scripted endpoint."""
    def factory(script):
        left = [answers]

        class Outage(make_handler(script)):
            def do_POST(self) -> None:
                if self.path.endswith("/chat/completions") and not left[0]:
                    self._send(503, {"error": {"message": "scripted outage"}})
                else:
                    super().do_POST()

            def _send(self, status, payload) -> None:
                if status == 200 and "choices" in payload:
                    left[0] -= 1
                super()._send(503 if status == 400 else status, payload)

        return Outage

    return factory


def run_until_outage(tmp_path: Path, monkeypatch, *, files: dict, task: str,
                     steps: list[dict]) -> enginecheck.Trace:
    """An unlimited run that takes these steps and then loses its server."""
    def serve(script) -> ThreadingHTTPServer:
        server = ThreadingHTTPServer(("127.0.0.1", 0), outage_after(len(steps))(script))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server

    monkeypatch.setattr(enginecheck, "serve", serve)
    return enginecheck.run(enginecheck.Scenario(files=files, task=task, steps=steps, max_turns=0), tmp_path)
