"""--shell-ask covers background commands: nothing starts until the user approves it."""
import pytest

import kernel_shell_tool
from kernel_agent_tools import AgentTools
from kernel_custom_tools import CustomToolSet
from kernel_shell_tool import ShellTool
from kernel_tool_settings import ToolSettings
from kernel_tool_tape import configure_replay
from test_agent_tools import ProcessBoundary


@pytest.mark.parametrize("approved", [False, True], ids=["declined", "approved"])
def test_background_command_waits_for_the_users_confirmation(tmp_path, monkeypatch, approved):
    import kernel_agent_tools

    root = tmp_path / "workspace"
    root.mkdir()
    (root / "app.py").write_text("x=1\n")
    process = ProcessBoundary()
    shell = ShellTool(tmp_path, ToolSettings(run_env=False, shell_ask=True), {}, process)
    shell.bind(root, {"files": {"app.py": "x=1\n"}, "scoped_edits": False,
                      "allowed_product_paths": ["app.py"]}, set())
    hub = AgentTools(shell, CustomToolSet((), "empty"))
    hub.bind()
    monkeypatch.setattr(kernel_agent_tools, "_active", hub)
    configure_replay(tmp_path, active=False)
    asked = []

    def answer(run_dir, call_id, command, **_kwargs):
        # Nothing may be running while the user is still deciding.
        asked.append((call_id, command, len(process.calls)))
        return approved

    monkeypatch.setattr(kernel_shell_tool, "request_confirmation", answer)
    reply = hub.shell.execute({"command": "touch x", "background": True}, "call-1")

    assert asked == [("call-1", "touch x", 0)]
    if approved:
        assert "started job j1:" in reply.observation and len(process.calls) == 1
    else:
        assert reply.observation.startswith("REFUSED ASK_DECLINED:")
        assert not process.calls and not hub.jobs.jobs
        assert not (root / "x").exists()
