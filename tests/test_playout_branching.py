"""The line follows best play, and every parenthesised alternative is a mistake.

`playout._reply` picks the opponent's move at each ply. It used to follow maia's — what a human
would really play — and parenthesise Stockfish's. That put an opponent blunder in the main line
and handed the model the evaluation of a position best play refutes, so it was asked to justify
a win that was not there. It now follows best play and parenthesises the human moves.

Driven with stubbed engines: `_reply` calls `engines.maia_moves` and `playout.evaluate`, and
both are replaced here, so the suite stays offline and the test pins the *ordering rule* rather
than any particular engine's opinion.
"""

from typing import cast

import chess
import pytest

import engines
import playout

# White to move. Qc3 is best; Rxe4 is what the human plays and it is far worse for White.
FEN = "5r2/ppp3bk/3pBqpp/3P4/4pr2/3Q3P/PPP1RPP1/5RK1 w - - 0 23"
BEST, HUMAN, WEAK = "d3c3", "f1e1", "d3d2"
# search_win is White's. The mover here is White, so higher is better for the side replying.
WIN = {BEST: 46.0, HUMAN: 20.0, WEAK: 33.0}


@pytest.fixture
def stubbed(monkeypatch: pytest.MonkeyPatch) -> None:
    def maia(fen: str, elo: int = 0) -> list[dict[str, object]]:
        return [{"uci": HUMAN if elo != 1500 else WEAK}]

    def evaluate(fen: str, cache: object = None) -> dict[str, object]:
        board = chess.Board(fen)
        # the move that reached `fen`, recovered from the stub table
        for uci, win in WIN.items():
            probe = chess.Board(FEN)
            probe.push(chess.Move.from_uci(uci))
            if probe.board_fen() == board.board_fen():
                return {"search_win": win}
        return {"search_win": 50.0}

    monkeypatch.setattr(engines, "maia_moves", maia)
    monkeypatch.setattr(playout, "evaluate", evaluate)


def test_the_line_follows_best_play(stubbed: None) -> None:
    got = playout._reply(chess.Board(FEN), {"best_move": BEST}, (2600, 1500), {})
    assert got["uci"] == BEST, got
    assert "sf" in cast("list[str]", got["agents"]), got


def test_every_alternative_is_a_human_move_and_none_is_better(stubbed: None) -> None:
    """The invariant the inversion buys: a parenthesised move is never better than the line.

    Priced as distance from the followed move, so `cost` is how much the mistake gives away."""
    got = playout._reply(chess.Board(FEN), {"best_move": BEST}, (2600, 1500), {})
    alts = cast("list[dict[str, object]]", got["alts"])
    assert [a["uci"] for a in alts] == [HUMAN, WEAK], alts
    assert all(str(a["by"]).startswith("maia") for a in alts), alts
    for a in alts:
        assert WIN[str(a["uci"])] <= WIN[BEST], a
        assert a["cost"] == round(WIN[BEST] - WIN[str(a["uci"])], 1), a


def test_a_human_move_that_agrees_is_not_repeated_as_an_alternative(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nothing to fork on when the human would have played the engine's move anyway."""
    monkeypatch.setattr(engines, "maia_moves", lambda fen, elo=0: [{"uci": BEST}])
    monkeypatch.setattr(
        playout, "evaluate", lambda fen, cache=None: {"search_win": 46.0}
    )
    got = playout._reply(chess.Board(FEN), {"best_move": BEST}, (2600,), {})
    assert got["uci"] == BEST and got["alts"] == [], got
    assert got["agents"] == ["sf", "maia"], got


def test_no_engine_move_falls_back_to_the_human_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A position Stockfish could not answer for still gets a reply rather than a dead line."""
    monkeypatch.setattr(engines, "maia_moves", lambda fen, elo=0: [{"uci": HUMAN}])
    monkeypatch.setattr(
        playout, "evaluate", lambda fen, cache=None: {"search_win": 20.0}
    )
    got = playout._reply(chess.Board(FEN), {"best_move": None}, (2600,), {})
    assert got["uci"] == HUMAN and got["agents"] == ["maia"], got
