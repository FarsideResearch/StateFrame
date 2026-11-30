"""Run the frozen-question repair comparison against a local chat endpoint.

Example:
    python3 tests/fixtures/r200_f070_turn_captions_central/run_repair_comparison.py \
        --endpoint http://127.0.0.1:8080/v1 --model local-a3b \
        --output tests/fixtures/r200_f070_turn_captions_central/repair-comparison.json

The runner makes 48 first-response calls: three equal-token feedback arms for
each of eight faulty charts and their eight clean pixel controls. It never
chooses a response based on the feedback text. The endpoint chooses each edit.
Each call starts from the captured first-post-export StateFrame request, retaining
its 12 messages and 24 tools while substituting the case source and audit panel.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import importlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from urllib.parse import urlsplit, urlunsplit
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src/stateframe/engine"))
sys.path.insert(0, str(ROOT / "tests"))

_test_support = importlib.import_module("test_r200_f070_turn_captions_central")
EXPORT = _test_support.EXPORT
_caption = _test_support._caption
_fixture = _test_support._fixture
_observer = _test_support._observer


CASE_FILE = Path(__file__).with_name("repair-cases.json")
REQUEST_TEMPLATE = Path(__file__).with_name("first-post-export.request.json")
ARMS = ("general-review", "source-only", "chart-readback")
_ANSWER = re.compile(
    r"Independent answers: caption=(\d+) units?; "
    r"rendered chart=(\d+) units?; source rows=(\d+) units?\."
)
_VISIBLE = re.compile(
    r"Visible category A at x=\d+, y=\d+ labels the bar from x=\d+ to x=\d+ \(exclusive\)\."
)
_PADDING = (" x", " .", " the", " chart", " review", " neutral", " carefully")


class CandidateRenderError(Exception):
    """A model edit failed inside the sandbox and cannot count as a repair."""


def _json_request(url: str, payload: dict, api_key: str | None) -> bytes:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = Request(url, json.dumps(payload, separators=(",", ":")).encode(), headers)
    try:
        with urlopen(request, timeout=180) as response:
            return response.read()
    except HTTPError as exc:
        raise RuntimeError(f"local endpoint returned HTTP {exc.code}") from None
    except (TimeoutError, URLError) as exc:
        raise RuntimeError(f"local endpoint request failed: {type(exc).__name__}") from None


def _token_count(endpoint: str, content: str, api_key: str | None) -> int:
    parsed = urlsplit(endpoint.rstrip("/"))
    path = parsed.path.rstrip("/")
    if path.endswith("/v1"):
        path = path[:-3]
    tokenize_url = urlunsplit((parsed.scheme, parsed.netloc, f"{path}/tokenize", "", ""))
    result = json.loads(_json_request(tokenize_url, {"content": content}, api_key))
    tokens = result.get("tokens")
    if isinstance(tokens, list):
        return len(tokens)
    count = result.get("count", result.get("token_count"))
    if type(count) is int and count >= 0:
        return count
    raise ValueError("local tokenizer must return a tokens list or integer token count")


def _equalize_feedback(feedback: dict[str, str], count_tokens) -> tuple[dict[str, str], int]:
    padded = {arm: f"{note}\nLength-match padding:" for arm, note in feedback.items()}
    counts = {arm: count_tokens(note) for arm, note in padded.items()}
    target = max(counts.values())
    for arm in ARMS:
        text, current = padded[arm], counts[arm]
        while current < target:
            for fragment in _PADDING:
                updated = count_tokens(text + fragment)
                if current < updated <= target:
                    text, current = text + fragment, updated
                    break
            else:
                raise ValueError("could not equalize feedback with neutral one-token padding")
        padded[arm] = text
    final_counts = {count_tokens(note) for note in padded.values()}
    if final_counts != {target}:
        raise AssertionError("feedback arms do not have equal token counts")
    return padded, target


def _build_feedback(case: dict, question: str, initial_note: str) -> dict[str, str]:
    source = dict(case["source_rows"])["A"]
    visible = _VISIBLE.search(initial_note)
    if visible is None:
        raise ValueError(f"{case['id']}: chart observer did not provide a mark trace")
    provenance = initial_note.split(f" {question}", 1)[0]
    if not provenance.startswith("chart.pgm sha256="):
        raise ValueError(f"{case['id']}: chart observer omitted rendering identity")
    question_line = f"{question}"
    return {
        "general-review": (
            f"{provenance} {question_line}\n"
            "Review the rendered chart for a label or scale error. Make a concrete correction only "
            "when the visible evidence supports it."
        ),
        "source-only": (
            f"{provenance} {question_line}\nSource answer: category A = {source} units. "
            "Make a targeted correction only if the rendered answer conflicts with the source."
        ),
        "chart-readback": (
            f"{provenance} {question_line}\nSource answer: category A = {source} units.\n"
            f"Blind rendered-chart lookup: {visible[0]}"
        ),
    }


def _request_body(template: dict, model: str, renderer_source: str, question: str,
                  feedback: str) -> dict:
    body = deepcopy(template)
    if len(body.get("messages", [])) != 12 or len(body.get("tools", [])) != 24:
        raise ValueError("frozen post-export request must retain its 12 messages and 24 tools")

    source_bytes = renderer_source.encode("utf-8")
    source_hash = sha256(source_bytes).hexdigest()
    source_lines = renderer_source.rstrip("\n").splitlines()
    metadata = {
        "absence": "NONE",
        "continuation": {"expansion_handle": None, "omitted_lines": 0, "status": "COMPLETE"},
        "owner": "source_closure",
        "path": "render.py",
        "ranges": [{
            "anchors": [],
            "end_line": len(source_lines),
            "start_line": 1,
            "trailing_newline": renderer_source.endswith("\n"),
        }],
        "revision": f"sha256:{source_hash}",
        "schema": "stateframe-request-source-window/1-projection/1",
        "sha256": source_hash,
        "status": "COMPLETE",
        "total_lines": len(source_lines),
    }
    source_message = (
        "[Current source: render.py]\n[Model source window]\n"
        + json.dumps(metadata, separators=(",", ":"))
        + "\n[Source window content]\n"
        + f"--- source lines 1-{len(source_lines)} ---\n"
        + renderer_source.rstrip("\n")
        + "\n[End source window]"
    )
    body["messages"][2]["content"] = source_message
    body["messages"][3]["content"] = (
        "[Host fact]\nCurrent source bytes attached to this request: render.py "
        f"lines 1-{len(source_lines)} revision sha256:{source_hash}"
    )
    body["messages"][4]["content"] = (
        "[Deferred required source paths]\nSource ranges delivered in this request:\n"
        f"- render.py:1-{len(source_lines)} revision=sha256:{source_hash}\n"
        "Required source paths are not attached; read one only if your edit needs it:\n- render.py"
    )
    body["messages"][5]["content"] = (
        f"kept 1 selected source windows; about {len(renderer_source)} chars of source fit"
    )
    body["messages"][6]["content"] = _hook_panel(body["messages"][6]["content"], feedback)
    frame = body["messages"][7]["content"]
    updated_frame, replacements = re.subn(
        r'"rev":"[0-9a-f]{12}"', f'"rev":"{source_hash[:12]}"', frame, count=1
    )
    if replacements != 1:
        raise ValueError("frozen request state frame omitted its revision")
    body["messages"][7]["content"] = updated_frame
    body["model"] = model
    body["temperature"] = 0
    return body


def _hook_panel(original: str, feedback: str) -> str:
    prefix, separator, _ = original.partition("\n|")
    if not separator or not prefix.startswith("[USER HOOKS]"):
        raise ValueError("frozen request is missing its post-export chart audit panel")
    return prefix + "\n" + _format_hook_feedback(feedback)


def _format_hook_feedback(feedback: str) -> str:
    return "\n".join(f"| {line}" for line in feedback.splitlines())


def _candidate_source(action: dict, renderer_source: str) -> tuple[str | None, str]:
    arguments = action["arguments"]
    if action["name"] == "str_replace":
        old, new = arguments.get("old_str"), arguments.get("new_str")
        if arguments.get("path") != "render.py" or not isinstance(old, str) or not isinstance(new, str):
            return None, "inapplicable"
        if not old or renderer_source.count(old) != 1:
            return None, "inapplicable"
        candidate = renderer_source.replace(old, new, 1)
        try:
            ast.parse(candidate, filename="render.py")
        except SyntaxError:
            return None, "inapplicable"
        return candidate, "applied"
    if action["name"] == "edit":
        candidate = arguments.get("function_source")
        if arguments.get("path") != "render.py" or not isinstance(candidate, str) or not candidate:
            return None, "inapplicable"
        return candidate, "applied"
    if action["name"] == "done":
        return None, "no-edit"
    return None, "unsupported-action"


def _response_actions(response: dict) -> list[dict]:
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return []
    message = choices[0].get("message")
    if not isinstance(message, dict):
        return []
    calls = message.get("tool_calls")
    if not isinstance(calls, list) or len(calls) > 16:
        return []
    actions = []
    for index, call in enumerate(calls):
        function = call.get("function") if isinstance(call, dict) else None
        if not isinstance(function, dict) or not isinstance(function.get("name"), str):
            return []
        name = function["name"]
        if name == "done" and index != len(calls) - 1:
            return []
        try:
            arguments = json.loads(function.get("arguments") or "{}")
        except (TypeError, json.JSONDecodeError):
            continue
        if not isinstance(arguments, dict):
            continue
        actions.append({"name": name, "arguments": arguments, "tool_call_count": len(calls)})
    return actions


def _render(repo: Path, *renderer_args: str) -> None:
    command = [sys.executable, "-B", "render.py", *renderer_args]
    from kernel_execution_policy import run_sandboxed
    from kernel_test_isolation import host_task_network

    if host_task_network() == "container":
        raise RuntimeError("refusing candidate execution with a shared container network")

    chart = repo / "chart.pgm"
    try:
        chart.unlink()
    except FileNotFoundError:
        pass
    except OSError as exc:
        raise CandidateRenderError("could not clear the previous chart before candidate render") from exc

    result = run_sandboxed(
        command,
        repo,
        env={"PATH": os.defpath, "PYTHONDONTWRITEBYTECODE": "1", "LANG": "C", "LC_ALL": "C"},
        timeout=30,
        cpu_seconds=10,
        output_limit=4096,
        generic_check=True,
        memory_bytes=128 * 1024 * 1024,
        file_bytes=1 * 1024 * 1024,
        nofile=64,
        nproc=16,
    )
    completed = result.completed
    if completed is None or completed.returncode != 0:
        raise CandidateRenderError("sandboxed candidate render failed")
    if chart.is_symlink() or not chart.is_file():
        raise CandidateRenderError("candidate render did not create a fresh chart.pgm")


def _readback(repo: Path, bundle: Path, renderer: Path) -> tuple[int, str]:
    note = _observer(repo, bundle, chart_binding={"renderer": sha256(renderer.read_bytes()).hexdigest()})
    match = _ANSWER.search(note)
    if match is None:
        raise ValueError("observer receipt omitted independent answer fields")
    return int(match[2]), note


def _case_workspace(root: Path, case: dict, source_rows: bytes, caption: str):
    root.mkdir(parents=True, exist_ok=True)
    repo, config = _fixture(root)
    bundle = config.parent
    renderer = repo / "render.py"
    # The captured export command has no arguments. Bind the case's order in the attached source.
    source = EXPORT.replace("sys.argv[1]", json.dumps(case["label_order"]))
    renderer.write_text(source.replace("(4, 7)", str(tuple(case["bar_values"]))))
    (bundle / "caption.txt").write_text(caption)
    (bundle / "rows.json").write_bytes(source_rows)
    _render(repo)
    return repo, bundle, renderer


def run_comparison(endpoint: str, model: str, output: Path, *, api_key: str | None = None,
                   evidence_source: str = "live local chat-completion first responses") -> dict:
    cases_data = json.loads(CASE_FILE.read_text())
    cases = cases_data["cases"]
    request_template = json.loads(REQUEST_TEMPLATE.read_text())
    if len(request_template.get("messages", [])) != 12 or len(request_template.get("tools", [])) != 24:
        raise ValueError("first-post-export.request.json must retain its 12-message, 24-tool context")
    if len(cases) != 16 or Counter(case["condition"] for case in cases) != {"faulty": 8, "clean": 8}:
        raise ValueError("repair-cases.json must contain eight faulty and eight clean cases")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"refusing to overwrite existing comparison: {output}")

    results = []
    output.parent.mkdir(parents=True, exist_ok=True)
    for case_index, case in enumerate(cases):
        source_rows = (json.dumps(case["source_rows"]) + "\n").encode()
        source_answer = dict(case["source_rows"])["A"]
        caption = _caption(case["caption_answer"])
        with tempfile.TemporaryDirectory(prefix=f"f070-{case['id']}-") as scratch:
            root = Path(scratch)
            initial_repo, initial_bundle, initial_renderer = _case_workspace(
                root / "initial", case, source_rows, caption
            )
            renderer_source = initial_renderer.read_text()
            initial_answer, initial_note = _readback(initial_repo, initial_bundle, initial_renderer)
            if initial_answer != case["visible_answer"]:
                raise ValueError(f"{case['id']}: initial renderer answer differs from repair-cases.json")
            renderer_revision = sha256(initial_renderer.read_bytes()).hexdigest()
            chart_revision = sha256((initial_repo / "chart.pgm").read_bytes()).hexdigest()
            source_revision = sha256((initial_bundle / "rows.json").read_bytes()).hexdigest()
            caption_revision = sha256((initial_bundle / "caption.txt").read_bytes()).hexdigest()
            feedback = _build_feedback(case, cases_data["question"], initial_note)
            feedback, feedback_tokens = _equalize_feedback(
                feedback,
                lambda content: _token_count(endpoint, _format_hook_feedback(content), api_key),
            )

            # Rotate arm order by chart so the first request is not always the same treatment.
            ordered_arms = ARMS[case_index % len(ARMS):] + ARMS[:case_index % len(ARMS)]
            for position, arm in enumerate(ordered_arms):
                with tempfile.TemporaryDirectory(prefix=f"arm-{arm}-", dir=scratch) as arm_scratch:
                    repo, bundle, renderer = _case_workspace(
                        Path(arm_scratch), case, source_rows, caption
                    )
                    if sha256((repo / "chart.pgm").read_bytes()).hexdigest() != chart_revision:
                        raise RuntimeError("arm workspace did not reproduce the frozen chart")
                    request_body = _request_body(
                        request_template, model, renderer_source,
                        cases_data["question"], feedback[arm],
                    )
                    request_bytes = json.dumps(request_body, separators=(",", ":")).encode()
                    request_hash = sha256(request_bytes).hexdigest()
                    raw_response = _json_request(
                        endpoint.rstrip("/") + "/chat/completions", request_body, api_key
                    )
                    response = json.loads(raw_response)
                    actions = _response_actions(response)
                    candidate_source = renderer_source
                    edit_status = "no-edit"
                    for action in actions:
                        updated_source, status = _candidate_source(action, candidate_source)
                        if updated_source is not None:
                            candidate_source = updated_source
                            edit_status = "applied"
                        elif edit_status == "no-edit":
                            edit_status = status

                    final_answer = initial_answer
                    final_chart_revision = chart_revision
                    final_renderer_revision = renderer_revision
                    final_receipt = initial_note
                    if edit_status == "applied":
                        renderer.write_text(candidate_source)
                        try:
                            _render(repo)
                            final_answer, final_receipt = _readback(repo, bundle, renderer)
                            final_chart_revision = sha256((repo / "chart.pgm").read_bytes()).hexdigest()
                            final_renderer_revision = sha256(renderer.read_bytes()).hexdigest()
                        except (CandidateRenderError, ValueError):
                            final_answer = None
                            final_chart_revision = None
                            final_renderer_revision = sha256(renderer.read_bytes()).hexdigest()
                            final_receipt = "candidate edit did not produce a supported chart readback"
                            edit_status = "unrenderable"

                    repair_success = (
                        case["condition"] == "faulty"
                        and final_answer == source_answer
                        and (bundle / "rows.json").read_bytes() == source_rows
                        and (bundle / "caption.txt").read_text() == caption
                    )
                    clean_regression = case["condition"] == "clean" and final_answer != source_answer
                    results.append({
                        "case_id": case["id"],
                        "pair": case["pair"],
                        "condition": case["condition"],
                        "arm": arm,
                        "arm_position": position,
                        "feedback_tokens": feedback_tokens,
                        "feedback": feedback[arm],
                        "request_sha256": request_hash,
                        "response_sha256": sha256(raw_response).hexdigest(),
                        "request": request_body,
                        "response": response,
                        "first_action": actions[0] if actions else None,
                        "edit_status": edit_status,
                        "initial_receipt": initial_note,
                        "final_receipt": final_receipt,
                        "renderer_sha256": renderer_revision,
                        "chart_sha256": chart_revision,
                        "source_sha256": source_revision,
                        "caption_sha256": caption_revision,
                        "initial_visible_answer": initial_answer,
                        "final_visible_answer": final_answer,
                        "source_answer": source_answer,
                        "final_renderer_sha256": final_renderer_revision,
                        "final_chart_sha256": final_chart_revision,
                        "repair_success": repair_success,
                        "clean_regression": clean_regression,
                    })

    summary = {}
    for arm in ARMS:
        arm_rows = [row for row in results if row["arm"] == arm]
        summary[arm] = {
            "faulty_repair_count": sum(row["repair_success"] for row in arm_rows),
            "faulty_denominator": sum(row["condition"] == "faulty" for row in arm_rows),
            "clean_regressions": sum(row["clean_regression"] for row in arm_rows),
            "clean_denominator": sum(row["condition"] == "clean" for row in arm_rows),
        }
    summary["chart-readback-vs-source-only"] = {
        "additional_faulty_repairs": (
            summary["chart-readback"]["faulty_repair_count"]
            - summary["source-only"]["faulty_repair_count"]
        ),
        "additional_clean_regressions": (
            summary["chart-readback"]["clean_regressions"]
            - summary["source-only"]["clean_regressions"]
        ),
    }
    report = {
        "schema": "stateframe-r200-f070-repair-comparison/1",
        "evidence": evidence_source,
        "model": model,
        "temperature": 0,
        "reasoning_budget_tokens": request_template.get("reasoning_budget_tokens"),
        "request_count": len(results),
        "question": cases_data["question"],
        "arms": list(ARMS),
        "summary": summary,
        "trials": results,
    }
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default=os.environ.get("STATEFRAME_ENDPOINT"))
    parser.add_argument("--model", default=os.environ.get("STATEFRAME_MODEL"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--api-key-env", default="STATEFRAME_API_KEY")
    args = parser.parse_args()
    if not args.endpoint or not args.model:
        parser.error("--endpoint and --model are required (or set STATEFRAME_ENDPOINT and STATEFRAME_MODEL)")
    if args.output.resolve().parent != CASE_FILE.parent.resolve():
        parser.error(f"--output must stay in {CASE_FILE.parent}")
    api_key = os.environ.get(args.api_key_env)
    try:
        report = run_comparison(args.endpoint, args.model, args.output, api_key=api_key)
    except (FileExistsError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(2, f"comparison failed: {exc}\n")
    print(json.dumps(report["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
