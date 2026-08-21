"""The recorded tool calls, and the positions they were made about.

The committed runs are the only record of what real models actually sent these tools. Their
arguments are not test cases anyone invented — they are what `gemini-3.5-flash` chose to ask,
including the malformed things it asked, which is exactly the input a hand-written suite does
not think of.

They are read from `recorded_calls.json`, a frozen extract, never from `data/runs/` directly;
`refresh_corpus.py` is what moves the two into step, and says why.

The runs recorded only the rendered prose of a line, never the move lists behind it, so the
mainlines are recovered here with `verify._line_moves`. Production no longer does that —
`playout.line_moves` hands the moves over as data — but a historical trace is all prose, so
replaying one has to parse it. That is why `_line_moves` is still tested even though nothing in
the pipeline calls it, and why the prose is frozen rather than the moves: freezing the moves
would retire the only real-data check that parser has.
"""
import inspect
import json
import sys
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import verify

POSITIONS: list[dict] = json.loads(
    (Path(__file__).parent / "recorded_calls.json").read_text()
)
for _position in POSITIONS:
    _position["mainlines"] = [
        moves
        for moves in (
            verify._line_moves(block) for block in _position["line"].split("\n\n")
        )
        if moves
    ]


def key(position: dict, call: dict) -> str:
    """A call's name in the golden file: the run and row it came from, and its call index."""
    return f"{position['run']}/{position['id']}#{call['index']}"


def replay_args(tool: "Callable[..., str]", args: dict) -> dict:
    """A recorded call's arguments, minus any the tool no longer takes.

    The corpus is what real models sent when the checking tools took a `fen`, and they no longer
    do — the position is closed over, the argument was never computed from, and asking for it
    cost more than it caught (`verify.tools` has the accounting). Replaying history against a
    changed interface therefore has to adapt it, and doing that here rather than by rewriting
    `recorded_calls.json` keeps the file what it claims to be: what was actually sent.

    Only ever *drops*, never substitutes, and only what the signature cannot accept — so a
    genuine argument mismatch still fails loudly instead of being quietly cleaned up.
    """
    taken = inspect.signature(tool).parameters
    return {k: v for k, v in args.items() if k in taken}


def checkers(position: dict) -> dict:
    """Every checker bound to one recorded position, by name.

    `all_checkers`, not `tools`: the corpus holds 275 `check_board` calls and the model is no
    longer offered that tool, so replaying real recorded arguments needs the adjudicator whether
    or not it is on the menu. Keyed by name for the same reason it always was — the golden
    replay looks a call up by the name the model used."""
    return verify.all_checkers(position["fen"], position["mainlines"])
