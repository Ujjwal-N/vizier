"""Objective move metrics over the engine sidecar blocks — pure functions, no I/O.

Every move's Stockfish grade lives in the shared grade column `sf["moves"]`
({uci: {cp, mate}}, White POV); these helpers read it by uci. Three families:

  - centipawn loss: how much worse a move is
    than Stockfish's #1, from the side-to-move's perspective.
  - lichess win% + mistake flag: convert an eval to a win probability and flag a move
    as a mistake when it sheds enough win% vs Stockfish's best.
  - puzzle scoring: first-move solve checks and a Glicko-2 puzzle rating (each puzzle
    is one opponent at its rating/RD; solved = win) over a single rating period.
"""

import math
from collections.abc import Mapping, Sequence

# Evals are clamped to +/- this before differencing (standard average-centipawn-loss
# convention): swings inside an already-won/lost position aren't real move mistakes, and
# it keeps mates from dominating the mean. 1000 cp = 10 pawns.
CAP_CP = 1000
MATE_CP = 100_000  # mate scores as a large magnitude before clamping

# The lichess ladder, on the normalized 0..1 win% drop (win_drop divides by 100): a move
# shedding this much win chance is an inaccuracy, a mistake, a blunder. Only MISTAKE is read
# by code (`candidate_is_mistake`, the bar for counting a candidate against a model).
# INACCURACY is kept as the published ladder's other rung and as the reference `playout.py`
# points at — its own bar for a playable second move, CHOICE_MARGIN, is in win-percentage
# points and was arrived at independently.
INACCURACY = 0.1
MISTAKE = 0.2


def to_cp(ev: Mapping[str, object] | None) -> int | None:
    """A {cp, mate} eval as a single centipawn number (White POV)."""
    if not ev:
        return None
    mate = ev.get("mate")
    if mate is not None:
        m = int(mate)  # type: ignore[arg-type]
        return (MATE_CP - abs(m)) * (1 if m > 0 else -1)
    cp = ev.get("cp")
    return int(cp) if cp is not None else None  # type: ignore[arg-type]


def _signed_cp(ev: Mapping[str, object] | None, white_to_move: bool) -> int | None:
    """A {cp, mate} eval from the side-to-move's perspective, UNclamped (mate-encoded).
    Used for win% conversion, where the sigmoid handles large magnitudes itself."""
    cp = to_cp(ev)
    return None if cp is None else (cp if white_to_move else -cp)


def mover_cp(ev: Mapping[str, object] | None, white_to_move: bool) -> int | None:
    """A {cp, mate} eval from the side-to-move's perspective, clamped to +/- CAP_CP."""
    cp = _signed_cp(ev, white_to_move)
    return None if cp is None else max(-CAP_CP, min(CAP_CP, cp))


def _best_mover_cp(fen: str, sf: Mapping[str, object]) -> int | None:
    """Side-to-move eval of Stockfish's #1 move, read from the grade column by its uci."""
    top = sf.get("top") or []
    if not top:
        return None
    white_to_move = fen.split()[1] == "w"
    moves = sf.get("moves") or {}
    return mover_cp(moves.get(top[0]["uci"]), white_to_move)  # type: ignore[union-attr]


def loss(
    fen: str, sf: Mapping[str, object], move_eval: Mapping[str, object] | None
) -> int | None:
    """Centipawn loss of `move_eval` vs Stockfish's #1 move, side-to-move POV (>= 0)."""
    best = _best_mover_cp(fen, sf)
    white_to_move = fen.split()[1] == "w"
    got = mover_cp(move_eval, white_to_move)
    if best is None or got is None:
        return None
    return max(0, best - got)


def expected_score(player_rating: float, opp_rating: float) -> float:
    """Logistic expected score (Elo/Glicko, ignoring RD): P(player of `player_rating`
    beats an opponent of `opp_rating`). Used to estimate a human's puzzle-solve chance."""
    return 1.0 / (1.0 + 10.0 ** ((opp_rating - player_rating) / 400.0))


def win_percent(cp: float) -> float:
    """lichess expected-score curve: an eval (mover POV) as a win chance in 0..100."""
    return 50.0 + 50.0 * (2.0 / (1.0 + math.exp(-0.00368208 * cp)) - 1.0)


def win_drop(best_mover_cp: int | None, got_mover_cp: int | None) -> float | None:
    """Normalized (0..1) win% shed by playing `got` instead of `best`, mover POV (>= 0)."""
    if best_mover_cp is None or got_mover_cp is None:
        return None
    return max(0.0, (win_percent(best_mover_cp) - win_percent(got_mover_cp)) / 100.0)


def candidate_is_mistake(fen: str, sf: Mapping[str, object], cand_uci: str) -> bool:
    """True if `cand_uci` sheds >= MISTAKE (0.2) win% vs Stockfish's #1 (a mistake+).

    win% (and hence the threshold) is computed from the UNclamped eval, matching lichess —
    the +/- CAP_CP clamp is an average-centipawn-loss convention, not a win% one, so a big
    win% drop from an already-winning position still registers as a mistake."""
    top = sf.get("top") or []
    if not top:
        return False
    white_to_move = fen.split()[1] == "w"
    moves = sf.get("moves") or {}
    best = _signed_cp(moves.get(top[0]["uci"]), white_to_move)  # type: ignore[union-attr,index]
    got = _signed_cp(moves.get(cand_uci), white_to_move)  # type: ignore[union-attr]
    d = win_drop(best, got)
    return d is not None and d >= MISTAKE


def llm_first_uci(candidates: Sequence[Mapping[str, object]]) -> str | None:
    """The LLM's first candidate's uci (its top move), if present."""
    if not candidates:
        return None
    uci = candidates[0].get("move_uci")
    return str(uci) if uci else None


def engine_first_uci(block: Mapping[str, object]) -> str | None:
    """An engine block's first-ranked move uci.

    Policy for maia/lc0, search order for the sf10/sf5/sf3 blocks the viewer also passes."""
    moves = block.get("moves") or []
    return str(moves[0]["uci"]) if moves else None  # type: ignore[index]


def sf_first_uci(sf: Mapping[str, object]) -> str | None:
    """Stockfish's best move uci (best_move, else the top ranking's first entry)."""
    if sf.get("best_move"):
        return str(sf["best_move"])
    top = sf.get("top") or []
    return str(top[0]["uci"]) if top else None  # type: ignore[index]


def _evals_equal(
    a: Mapping[str, object] | None, b: Mapping[str, object] | None
) -> bool:
    """Two {cp, mate} evals name the same position value (both must be graded)."""
    if a is None or b is None:
        return False
    return (a.get("cp"), a.get("mate")) == (b.get("cp"), b.get("mate"))


def solved(first_uci: str | None, solution_uci: str, sf: Mapping[str, object]) -> bool:
    """Whether a model's first move solves the puzzle: it matches the solution move, or is an
    equally-good alternative (same Stockfish eval) — some Lichess puzzles accept more than
    one correct first move."""
    if first_uci is None:
        return False
    if first_uci == solution_uci:
        return True
    moves = sf.get("moves") or {}
    return _evals_equal(moves.get(first_uci), moves.get(solution_uci))  # type: ignore[union-attr]


def puzzle_rating(
    outcomes: Sequence[tuple[bool, float, float]],
    start_rating: float = 1500.0,
    start_rd: float = 350.0,
) -> float | None:
    """Estimate a solver's rating from puzzle outcomes via Glicko-2, single rating period.

    Each puzzle is one opponent at its (rating, rating_deviation); solved = win, else loss.
    A single rating period (all outcomes in one `update_player` call) is order-independent
    and deterministic. `outcomes` = [(solved, opp_rating, opp_rd), ...]; None if empty.
    """
    if not outcomes:
        return None
    from glicko2 import Player

    player = Player(int(start_rating), int(start_rd))
    ratings = [r for _, r, _ in outcomes]
    rds = [rd for _, _, rd in outcomes]
    scores = [1.0 if won else 0.0 for won, _, _ in outcomes]
    player.update_player(ratings, rds, scores)
    return round(player.rating)
