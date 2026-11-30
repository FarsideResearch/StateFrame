"""Score a masked sheet after collecting answers at native size.

Pass a JSON file containing one reading per assigned chart. Use null for
"cannot tell" and set mark to upper, lower, axis, or cannot tell. Include a
brief mark trace or an abstention reason:

```json
[
  {"chart": 1, "answer": 8, "mark": "lower", "trace": "A is the lower bar ending at x=44."}
]
```

Keep the receipts and this scoring key away from the reader.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re


FINDINGS = {
    (False, False, True): "Caption, rendered chart, and source agree.",
    (True, False, False): "Caption answer conflicts with the rendered chart and source.",
    (False, True, False): "Rendered-chart answer conflicts with the caption and source.",
    (True, True, True): "Caption and rendered chart agree, but conflict with the source.",
    (True, True, False): "Caption, rendered chart, and source answers all differ.",
}


def score_reader(cases, receipts, readings):
    if len(cases) != len(receipts) or len(readings) != len(cases):
        raise ValueError("each assigned chart needs one receipt and one reading")
    by_chart = {row["chart"]: row for row in readings if type(row["chart"]) is int}
    if set(by_chart) != set(range(1, len(cases) + 1)):
        raise ValueError("missing or duplicate chart number")
    scores = dict(assigned=len(cases), abstentions=0, answer_matches=0,
                  mark_matches=0, attribution_matches=0, correct_source_answers=0)
    for i, (case, note) in enumerate(zip(cases, receipts), 1):
        reading = by_chart[i]
        answer = reading["answer"]
        if not isinstance(reading["trace"], str) or not reading["trace"].strip():
            raise ValueError("each reading needs a mark trace or an abstention reason")
        mark = reading.get("mark")
        if mark not in {"upper", "lower", "axis", "cannot tell"}:
            raise ValueError("each reading needs a mark position or an explicit uncertainty")
        if answer is not None and type(answer) is not int:
            raise ValueError("expected an integer answer or null")
        if not note.startswith(f"chart.pgm sha256={case['raster_sha256']} at 64x32px;"):
            raise ValueError("receipt belongs to another rendering")
        source_sha = sha256((json.dumps(case["source_rows"]) + "\n").encode()).hexdigest()
        if (f"renderer render.py sha256={case['renderer_sha256']}" not in note
                or f"rows.json sha256={source_sha}" not in note):
            raise ValueError("receipt belongs to a different renderer or source revision")
        if "What value does category A show, in units?" not in note:
            raise ValueError("receipt changed the frozen question")
        claim = case["caption_answer"]
        source = dict(case["source_rows"])["A"]
        values = re.search(r"Independent answers: caption=(\d+) units?; "
                           r"rendered chart=(\d+) units?; source rows=(\d+) units?\.", note)
        if not values or (int(values[1]), int(values[3])) != (claim, source):
            raise ValueError("receipt disagrees with the frozen caption or source key")
        visible_mark = re.search(
            r"Visible category A at x=\d+, y=(\d+) labels the bar from x=\d+ to x=\d+",
            note,
        )
        if visible_mark is None:
            raise ValueError("receipt has no visible mark trace")
        expected_mark = "upper" if int(visible_mark[1]) < 6 else "lower"
        scores["mark_matches"] += int(mark == expected_mark)
        if answer is None:
            scores["abstentions"] += 1
            continue
        scores["answer_matches"] += int(values[2]) == answer
        scores["correct_source_answers"] += source == answer
        finding = FINDINGS[claim != source, answer != source, claim == answer]
        scores["attribution_matches"] += finding in note
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("readings", type=Path)
    parser.add_argument("--receipts", type=Path, default=Path(__file__).with_name("blind-receipts.json"))
    args = parser.parse_args()
    cases = json.loads(Path(__file__).with_name("readback_cases.json").read_text())["blind_cases"]
    print(json.dumps(score_reader(cases, json.loads(args.receipts.read_text()),
                                  json.loads(args.readings.read_text())), indent=2))
