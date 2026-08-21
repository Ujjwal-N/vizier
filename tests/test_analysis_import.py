"""A pasted FEN or PGN becomes the analysis board's move tree.

`viewer._import_game` is the one place the board's tree comes from something other than a
move played on it, and everything downstream addresses that tree by *path* — a list of child
indices. So the shape is the contract: mainline first at every node, one node per move, the
fen after each move, and the move number of the position before it (which the fen no longer
knows). A variation that arrived second and came back first would silently relabel every
path the browser holds.

Offline: python-chess parses, and nothing here reaches an engine.
"""

import sys
from pathlib import Path
from typing import cast

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import viewer

START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


def sans(nodes: object, depth: int = 0) -> list[str]:
    """The tree as indented `<number><dots> <san>` lines, mainline-first."""
    out: list[str] = []
    for node in cast("list[dict[str, object]]", nodes):
        dots = "." if node["white"] else "..."
        out.append(f"{'  ' * depth}{node['number']}{dots} {node['san']}")
        out += sans(node["children"], depth + 1)
    return out


def test_bare_fen_is_a_position_with_no_moves() -> None:
    got = viewer._import_game(" " + START + " ")
    assert got == {"fen": START, "headers": {}, "moves": []}


def test_pgn_keeps_variations_mainline_first() -> None:
    got = viewer._import_game("1. e4 e5 2. Nf3 (2. Bc4 Nf6) 2... Nc6")
    assert got["fen"] == START
    assert sans(got["moves"]) == [
        "1. e4",
        "  1... e5",
        "    2. Nf3",
        "      2... Nc6",
        "    2. Bc4",
        "      2... Nf6",
    ]


def test_every_node_carries_the_position_after_its_move() -> None:
    """The browser jumps to a node by its fen rather than replaying to it.

    Note the "-" after 1. e4: python-chess writes an en-passant square only when the capture
    is actually available. chess.js, which renders the fen for every move played on the
    board, writes it the same way — so a node made on one side and a node made on the other
    are the same string, which is what the graft and the Explain cache are keyed on."""
    e4 = cast("list[dict[str, object]]", viewer._import_game("1. e4")["moves"])[0]
    assert e4["uci"] == "e2e4"
    assert e4["fen"] == "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"


def test_setup_position_is_the_root_and_numbering_starts_there() -> None:
    fen = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR b KQkq - 5 4"
    got = viewer._import_game(f'[SetUp "1"]\n[FEN "{fen}"]\n\n4... Nd4 5. Qd1')
    assert got["fen"] == fen
    assert sans(got["moves"]) == ["4... Nd4", "  5. Qd1"]


def test_unset_seven_tag_values_are_dropped() -> None:
    """"?" and "????.??.??" are how PGN writes "unknown" into a mandatory tag."""
    got = viewer._import_game(
        '[Event "?"]\n[Date "????.??.??"]\n[White "Real Name"]\n\n1. e4'
    )
    assert got["headers"] == {"White": "Real Name"}


def test_an_unreadable_move_truncates_that_line_and_is_reported() -> None:
    """python-chess stops the line and returns what it had — silently, without this."""
    got = viewer._import_game("1. e4 e5 2. Qq9 Nc6")
    assert sans(got["moves"]) == ["1. e4", "  1... e5"]
    assert got["errors"], "a cut-short game must say it was cut short"


@pytest.mark.parametrize(
    "text",
    ["", "   ", "hello world", "not a game at all"],
)
def test_neither_a_fen_nor_a_pgn_is_refused(text: str) -> None:
    with pytest.raises(ValueError):
        viewer._import_game(text)


def test_illegal_position_is_refused_before_it_reaches_stockfish() -> None:
    """Two kings a square apart parses fine and crashes the engine — see _validate_fen."""
    with pytest.raises(ValueError):
        viewer._import_game("8/4P3/8/8/8/8/5k2/4K3 w - - 0 1")


def test_deep_game_does_not_recurse() -> None:
    """The walker is iterative because nesting depth here is the game's *length*."""
    moves = " ".join(
        f"{n}. Nf3 Nf6 {n + 1}. Ng1 Ng8" for n in range(1, 600, 2)
    )
    kids = cast("list[dict[str, object]]", viewer._import_game(moves)["moves"])
    plies = 0
    while kids:
        kids = cast("list[dict[str, object]]", kids[0]["children"])
        plies += 1
    assert plies > 500
