"""Rebuild `recorded_calls.json` from whatever runs are in `data/runs/`.

Run this when a new tool run has produced calls worth testing against:

    uv run python tests/refresh_corpus.py
    uv run python tests/regenerate_golden.py

Both, in that order — the corpus is the tools' input and the golden file is their output, so
adding inputs without re-recording outputs leaves the two out of step (a test says so).

Extraction lives here rather than in `conftest.py` on purpose. The suite used to glob the run
directory at collection time, which made its meaning a function of what happened to be on disk:
generating a run silently added ~130 unrecorded calls and turned the golden lookup into a
KeyError. Refreshing is now a deliberate act with a reviewable diff, and `data/runs/` is free to
be pruned without the tests noticing.

Only the checking calls are kept, each carrying `index` — its position in the run's full call
list, so a golden key still points at a real row in a real trace. `get_critical_line` returns its
closed-over line verbatim (`prompt._critical_line_tool`), so recording that reply is what lets a
position be rebuilt exactly as it stood during the run; positions whose trace lacks it are
skipped rather than guessed at.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "data" / "runs"
CHECKERS = ("check_board", "check_motif")


def _positions() -> list[dict]:
    out: list[dict] = []
    for results in sorted(RUNS.glob("*/results.jsonl")):
        for raw in results.read_text().splitlines():
            if not raw.strip():
                continue
            row = json.loads(raw)
            calls = (row.get("meta") or {}).get("tool_calls") or []
            checkers = [
                {
                    "index": index,
                    "name": str(call["name"]),
                    "args": {k: str(v) for k, v in (call.get("args") or {}).items()},
                }
                for index, call in enumerate(calls)
                if call.get("name") in CHECKERS
            ]
            line = next(
                (
                    str(call.get("response", ""))
                    for call in calls
                    if call.get("name") == "get_critical_line"
                ),
                None,
            )
            if not checkers or line is None:
                continue
            out.append(
                {
                    "run": results.parent.name,
                    "id": str(row["position_id"]),
                    "fen": str(row["fen"]),
                    "line": line,
                    "calls": checkers,
                }
            )
    return out


if __name__ == "__main__":
    positions = _positions()
    path = Path(__file__).parent / "recorded_calls.json"
    path.write_text(json.dumps(positions, indent=1, ensure_ascii=False) + "\n")
    calls = sum(len(p["calls"]) for p in positions)
    print(f"wrote {len(positions)} positions and {calls} calls to {path}")
