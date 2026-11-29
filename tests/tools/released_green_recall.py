"""Project the reviewed green-menu addition onto an authentic released HTTP body."""
from __future__ import annotations

import json


def released_green_request_with_recall(raw: bytes, recall_tool: dict) -> bytes:
    body = json.loads(raw)
    assert json.dumps(body).encode() == raw
    names = [tool["function"]["name"] for tool in body["tools"]]
    tail = body["messages"][-1]
    if tail.get("name") == "stateframe_final_cache_1":
        carrier = tail
        marker = "[StateFrame authority]\n"
        assert carrier["content"].count(marker) == 1
        overlay, _ = json.JSONDecoder().raw_decode(carrier["content"].split(marker, 1)[1])
        assert overlay["schema"] == "stateframe-authority-overlay/1"
        assert overlay["layout"] == "stateframe_final_cache_1"
        path = ["state", "framefit5", "owner_protocol", "admitted_actions"]
        field, = (row for row in overlay["fields"] if row["path"] == path)
        actions = field["value"]
        prefix = '"path":' + json.dumps(path, separators=(",", ":")) + ',"value":'
    else:
        carrier, = (row for row in body["messages"] if row.get("role") == "user"
                    and row.get("content", "").startswith("[StateFrame]\n"))
        state = json.loads(carrier["content"].split("\n", 1)[1])["state"]["framefit5"]
        actions = state["owner_protocol"]["admitted_actions"]
        prefix = '"admitted_actions":'
    assert actions == names
    recall = recall_tool["function"]["name"]
    assert recall == "recall_generated_artifact"
    after_done = actions.index("done") + 1
    if recall in actions:
        assert actions.count(recall) == 1 and actions[after_done] == recall
        assert body["tools"][after_done] == recall_tool
        return raw
    assert actions[after_done] == "grep"
    before = prefix + json.dumps(actions, separators=(",", ":"))
    actions_after = actions[:after_done] + [recall] + actions[after_done:]
    after = prefix + json.dumps(actions_after, separators=(",", ":"))
    assert carrier["content"].count(before) == 1
    carrier["content"] = carrier["content"].replace(before, after)
    body["tools"].insert(after_done, recall_tool)
    return json.dumps(body).encode()
