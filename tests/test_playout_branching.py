"""Which reply the line follows, ply by ply.

`playout._reply` picks the opponent's move at each ply. It first followed maia's unconditionally
— what a human would really play — which put an opponent blunder in the main line and handed the
model the evaluation of a position best play refutes, so it was asked to justify a win that was
not there. It then followed Stockfish unconditionally, which fixed that and cost the other
thing: a line that no human would ever produce.

It now follows the human reply *while that costs nothing* and switches to best play the moment
it does, measured against BRANCH_WIN_GAP — the same threshold that decides whether an
alternative is worth a separate line, because it is the same question. **The decision is taken
fresh at every ply**: switching to Stockfish at one ply says nothing about the next, and if the
two agree again there the human move leads again.

Driven with stubbed engines: `_reply` calls `engines.maia_moves` and `playout.evaluate`, and
both are replaced here, so the suite stays offline and the test pins the *ordering rule* rather
than any particular engine's opinion.
"""

from collections.abc import Callable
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


def _stub_eval(wins: "dict[str, float]") -> "Callable[..., dict[str, object]]":
    """An `evaluate` that reads a win table keyed by the move that reached the position."""

    def evaluate(fen: str, cache: object = None) -> dict[str, object]:
        board = chess.Board(fen)
        for uci, win in wins.items():
            probe = chess.Board(FEN)
            probe.push(chess.Move.from_uci(uci))
            if probe.board_fen() == board.board_fen():
                return {"search_win": win}
        return {"search_win": 50.0}

    return evaluate


@pytest.fixture
def stubbed(monkeypatch: pytest.MonkeyPatch) -> None:
    def maia(fen: str, elo: int = 0) -> list[dict[str, object]]:
        return [{"uci": HUMAN if elo != 1500 else WEAK}]

    monkeypatch.setattr(engines, "maia_moves", maia)
    monkeypatch.setattr(playout, "evaluate", _stub_eval(WIN))


def test_best_play_takes_over_when_the_human_move_gives_too_much_away(stubbed: None) -> None:
    """26 win points apart, so far past BRANCH_WIN_GAP that following the human would hand the
    model an evaluation of a position best play refutes."""
    got = playout._reply(chess.Board(FEN), {"best_move": BEST}, (2600, 1500), {})
    assert got["uci"] == BEST, got
    assert cast("list[str]", got["agents"]) == ["sf"], got


def test_the_human_move_leads_while_it_costs_almost_nothing(
    monkeypatch: pytest.MonkeyPatch, stubbed: None
) -> None:
    """Inside BRANCH_WIN_GAP the human reply is followed, and best play becomes the sideline.

    This is what keeps a line looking like a game: over 20 measured positions the median
    divergence between the two costs 1.9 win points, and stepping around it buys nothing."""
    close = dict(WIN, **{HUMAN: WIN[BEST] - (playout.BRANCH_WIN_GAP - 1)})
    monkeypatch.setattr(playout, "evaluate", _stub_eval(close))
    got = playout._reply(chess.Board(FEN), {"best_move": BEST}, (2600, 1500), {})
    assert got["uci"] == HUMAN, got
    assert cast("list[str]", got["agents"]) == ["maia"], got
    # Best play is still named, as the alternative it now is.
    assert any(a["by"] == "best play" and a["uci"] == BEST
               for a in cast("list[dict]", got["alts"])), got


def test_the_choice_is_taken_fresh_at_every_ply(
    monkeypatch: pytest.MonkeyPatch, stubbed: None
) -> None:
    """Switching to best play at one ply must not stick to the next.

    `_reply` holds no state between plies — it is called once per opponent move and decides from
    that ply's numbers alone. Asserted by flipping only the numbers: the same position, the same
    moves, and the follow flips with them."""
    expensive = playout._reply(chess.Board(FEN), {"best_move": BEST}, (2600, 1500), {})
    monkeypatch.setattr(playout, "evaluate",
                        _stub_eval(dict(WIN, **{HUMAN: WIN[BEST] - 1.0})))
    cheap = playout._reply(chess.Board(FEN), {"best_move": BEST}, (2600, 1500), {})
    assert expensive["uci"] == BEST and cheap["uci"] == HUMAN, (expensive, cheap)


def test_when_best_play_leads_every_alternative_is_a_human_move_and_none_is_better(
    stubbed: None,
) -> None:
    """Priced as distance from the followed move, so `cost` is what the mistake gives away.

    Scoped to the best-play case on purpose. It reads like a general invariant and is not one:
    when the human move leads, best play is itself an alternative and is *better* — see the test
    below, which pins how much better it is allowed to be."""
    got = playout._reply(chess.Board(FEN), {"best_move": BEST}, (2600, 1500), {})
    alts = cast("list[dict[str, object]]", got["alts"])
    assert [a["uci"] for a in alts] == [HUMAN, WEAK], alts
    assert all(str(a["by"]).startswith("maia") for a in alts), alts
    for a in alts:
        assert WIN[str(a["uci"])] <= WIN[BEST], a
        assert a["cost"] == round(WIN[BEST] - WIN[str(a["uci"])], 1), a


def test_when_the_human_move_leads_best_play_is_a_better_alternative_but_only_just(
    monkeypatch: pytest.MonkeyPatch, stubbed: None
) -> None:
    """The one case where a parenthesised move beats the line — bounded by construction.

    The line only follows the human move when it is inside BRANCH_WIN_GAP of best play, so best
    play can be better by at most that much. Anything larger and the follow would have switched,
    which is what makes "no alternative is materially better" true even here."""
    gap = playout.BRANCH_WIN_GAP - 1
    monkeypatch.setattr(playout, "evaluate", _stub_eval(dict(WIN, **{HUMAN: WIN[BEST] - gap})))
    got = playout._reply(chess.Board(FEN), {"best_move": BEST}, (2600, 1500), {})
    assert got["uci"] == HUMAN, got
    best = next(a for a in cast("list[dict]", got["alts"]) if a["uci"] == BEST)
    assert best["by"] == "best play", best
    assert best["cost"] == round(gap, 1) < playout.BRANCH_WIN_GAP, best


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
