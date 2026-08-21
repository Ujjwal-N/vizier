"""Rewrite `golden_replies.json` from the current `verify.py`.

Run this after a deliberate change to what the tools reply. The resulting diff is the record
of that change — every recorded call whose answer moved, and how. Do not run it to make a
failing test pass without reading that diff.

    uv run python tests/regenerate_golden.py

The input is `recorded_calls.json`, so a reply only moves when `verify.py` moves. Adding calls
is the other script's job (`refresh_corpus.py`), and doing that leaves this file to catch up.
"""
import json
from pathlib import Path

from conftest import POSITIONS, checkers, key, replay_args

golden: dict[str, str] = {}
for position in POSITIONS:
    impl = checkers(position)
    for call in position["calls"]:
        tool = impl[call["name"]]
        golden[key(position, call)] = tool(**replay_args(tool, call["args"]))

path = Path(__file__).parent / "golden_replies.json"
path.write_text(json.dumps(golden, indent=1, ensure_ascii=False, sort_keys=True) + "\n")
print(f"wrote {len(golden)} replies to {path}")
