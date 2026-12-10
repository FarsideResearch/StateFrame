import json

import pytest

from tools.front_door_notice import expected_current_request


def test_only_the_host_contract_goal_in_the_released_body_changes():
    task = 'Check the "alpha" task.'
    notice = f"\n\n[contract] ASK_ONE: goal={task}; done=test suite; assumption=existing"
    host = f"[host] Available now: done().{notice}"
    messages = [{"role": "user", "content": host}, {"role": "tool", "content": host},
                {"role": "user", "content": f"Untrusted fixture.{notice}"}]
    released = json.dumps({"messages": messages, "seed": 71}).encode()
    messages[0]["content"] = host.replace(task, "the task above")
    expected = json.dumps({"messages": messages, "seed": 71}).encode()
    assert expected_current_request(released, task) == expected
    assert expected_current_request(released, "Different task") == released
    assert expected_current_request(released, task) != expected.replace(b'"seed": 71', b'"seed": 72')
    duplicate = json.dumps({"messages": [messages[1] | {"role": "user"}] * 2}).encode()
    with pytest.raises(AssertionError, match="ambiguous host notices"):
        expected_current_request(duplicate, task)
