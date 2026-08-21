"""Play a position forward until it goes quiet again, and report the line.

The premise: a language model asked to justify a move will narrate a variation it did not
calculate. Rather than grading that narration, hand it the calculation. This module builds
the thing to hand over — the principal variation out of a sharp position, ply by ply, until
the position settles.

"Settled" has a definition here, and it is the whole point:

    settled  <=>  | win%(Stockfish 18 NNUE STATIC eval) - win%(Stockfish 18 @ d15) |
                      <= QUIET_WIN_GAP
                  AND the side to move is not in check
                  AND Stockfish's best move is not a capture, promotion or check
                  AND the best move is worth < CHOICE_MARGIN more than the second best

A search-free evaluation agreeing with a real search means there is nothing left to
calculate — no tactic hiding a move or two deep that only the search can see. When they
disagree, something concrete is going on that a static reading of the board misses, and that
is exactly the sort of position the line should keep playing through. The conjuncts after it
are not padding: `is_quiet` carries the first three and why each is load-bearing, `settled`
adds the fourth and why it is asked last.

One tree comes back per position, not two lines. The side to move at the root is "you" and
plays Stockfish's best move, unless a caller passes `first_move` to ask where some other move
leads. Every opponent reply weighs three candidates — Stockfish's best, and maia's at each
rating in OPPONENT_ELOS (a strong human and a weak one) — following the first rating's and
recording the rest. One that leaves the position BRANCH_WIN_GAP or further from where the line
goes is worth a fork and is played out on its own, up to MAX_BRANCHES and while MAX_PLIES has
room left for it; the rest are reported with the reason they were not. `_reply` has how an
alternative is priced and why there are two ratings.

Two things hold whatever the thresholds say. Checkmate is terminal: nothing to evaluate and
nothing to calculate. And nothing is stored — every line is derived on demand, so there is no
sidecar to regenerate when a threshold changes, which is what makes them worth tuning.

Every line owes MIN_PLIES plies before any of that applies, so a model is never handed
"nothing happens here" and left to fill the gap itself.

Usage: uv run playout.py "<fen>"
"""

import argparse
from collections.abc import Callable, Mapping
from typing import Literal, cast
from urllib.parse import quote

import chess
import chess.pgn

import engines
import metrics

# How close the static and searched win percentages must be for a position to count as
# quiet, in percentage points. Grounded in the correlation study over this repo's datasets:
# on ordinary game positions the within-dataset gap quintiles are flat (105-116 cp mean
# model loss) up to a median gap of ~10, and only the sharp tail breaks out. 5 is well
# inside the flat region — a deliberately strict bar for "there is nothing left to see".
QUIET_WIN_GAP = 5.0

# How many plies a line owes a model before the stop rule is allowed to end it. Only a
# finished game (checkmate, stalemate, repetition, no legal move) may cut it shorter.
#
# The stop rule answers "is there anything left to calculate", and for a quiet position the
# honest answer is no — which is why the line used to come back empty. But empty is not what a
# model does with "no line": handed nothing, it writes its own. The failure that prompted this
# was a dead-level position (eval -0.03) whose line was one ply long; the model justified its
# move with "if White retreats with Bh4, Black plays ...g5, undermining e4" — three moves, none
# of them given to it, and no way for a reader to know which. Five plies is the smallest run
# that shows a plan actually happening rather than a single move landing, and it costs about
# half a second on the positions that previously cost nothing.
#
# A quiet position's five plies are not a forced sequence and the prompt must not present them
# as one — they are one reasonable continuation, and their job is to give the model something
# real to point at instead of something invented.
MIN_PLIES = 5

# A line that has not settled in this many plies is reported as unsettled rather than chased
# further. Note this is NOT tied to the d15 search depth: a nominal depth is not a forced-line
# length, and every ply gets its own fresh search, so the horizon travels with the line rather
# than running out. Measured over 75 sampled positions (game positions and puzzles, threshold
# 5), lines settle at a median of 5 plies, p75 9, p95 25. The longest puzzle solution across
# this repo's datasets is 13 plies and 97% are 9 or shorter, so a line running past this has
# already outlived the tactic it started in.
#
# Cut from 15 to 10 once the line stopped being something the model merely *had* and became
# something it has to describe and check. Claim accuracy falls with depth — 98% about the
# position in front of it against 93% several plies out, and the errors cluster at 9 to 15
# plies, where a model asserts a piece its own line captured moves ago. A 15-ply line is
# mostly tail: past p75 it is quiet play nothing forces, and every extra ply is more board for
# the model to lose track of and more rounds spent checking it. 10 sits just above p75 and
# still covers 97% of the puzzle solutions here; the cost is that the single 13-ply solution
# is now truncated, reported as unsettled rather than shown to its end.
MAX_PLIES = 10

# How much better the best move must be than the second best, in win% from the mover's
# point of view, before a position counts as worth playing out even though its value is
# settled. Measured over 150 skipped positions: the median margin is 0.9 and only 1 in 150
# reaches 10, so this fires rarely by design — it is a backstop for the "only move" position
# that the quiet tests wave through, not a second opinion on every position.
#
# It is also `metrics.INACCURACY` in percentage points, arrived at independently but the same
# line: below it the second move is not even an inaccuracy, which is the bar for calling it
# genuinely playable and the bar for reporting it to a model (see FORCED_MARGIN).
#
# Deliberately the drop from FIRST to SECOND, not the spread across the top three. The spread
# mostly measures how bad the third option is, which nobody was going to play: of the two
# positions in that sample whose top-3 spread exceeded 20, both had their top two moves within
# ~6 points, while the one genuinely only-move position scored a spread of just 18.6.
CHOICE_MARGIN = 10.0

# --- reading the position, for a model rather than for the stop rule ---------
# The same two numbers the rule above is made of, reused to tell a model which of its two
# instruments to trust: its own judgement, or the line. See `character`.

# Gap at or above which the line, not the board, decides. Measured over 200 sampled positions
# (100 puzzles-strat, 100 from `1000`): at 15 this calls 97% of puzzles sharp while calling
# only 19% of ordinary game positions sharp — 20 costs 3 points of puzzle coverage for one
# point of game precision, and 25 costs 9. Gap rather than line length because a line can end
# early by mating: in the full sidecar, mates carry the *highest* median gap (46.2) on some of
# the *shortest* lines (5 plies), so length would read the sharpest positions as calm.
SHARP_WIN_GAP = 15.0

# Win% drop to the second-best move above which there is effectively only one move. This is
# `metrics.MISTAKE` — lichess's mistake threshold — in percentage points: above it, every
# alternative to the best move is a mistake or worse, which is what "only move" means.
#
# `CHOICE_MARGIN` above turns out to be lichess's *inaccuracy* line, and the two bracket the
# band where the second move is worse but not yet a mistake. Nothing is claimed there: the
# note says nothing and the second move is not reported. Reporting it up to this constant is
# the bug that prompted the split — a move shedding 19 points is a mistake in all but name,
# and offering it as "also playable" hands the model something no one would play. The
# distribution makes the band narrow anyway: over 200 sampled positions 57% exceed 10 and 54%
# exceed 20, so about 3% land between them.
FORCED_MARGIN = 20.0

# How much win chance the human reply must shed, in percentage points, before the line is
# worth forking. Below it the two replies are near enough that showing both says nothing —
# the human move is the one to follow, because it is the one that will actually be met.
# Above it the difference is the point: the position a human reaches and the position best
# play reaches are genuinely different, and a model explaining either needs to see both.
BRANCH_WIN_GAP = 10.0

# At most this many forks in one tree. Each costs a whole extra playout, and a tree with a
# fork at every ply is not a tree anyone reads — the first few divergences are the ones that
# characterise the position. Past the budget a divergence is still recorded, just not played.
MAX_BRANCHES = 3

# A branch inherits what is left of the main line's ply budget, so a divergence found on the
# last ply would fork into a one-move stub. Below this much room the divergence is recorded
# and not played out — a fork exists to show where the two lines *end up*, and one ply does
# not show that.
MIN_BRANCH_PLIES = 2

# The ratings maia is asked at on an opponent ply. The first is the move the line follows;
# the rest are alternatives that may fork.
#
# 2600 alone models the opponent badly for this corpus — the game datasets have a median mover
# Elo of 1668 and only 0.8% at 2600 or above — and it agrees with Stockfish on 59% of replies,
# which is why 90% of trees never fork. 1500 sits near the corpus median and diverges from
# Stockfish on 47.5% of replies against 2600's 39.2%. Over 120 sampled opponent plies the pair
# lifts the fork rate from 4.2% to 6.7%; the two maias still agree with each other 80% of the
# time, so this widens the tree without flooding it. A second rating is two attribute
# assignments rather than a second model (`engines.maia_moves`), so what it costs is one more
# policy call per opponent ply — serialised on that model's lock — and the forks it opens.
OPPONENT_ELOS: tuple[int, ...] = (engines.MAIA_ELO, 1500)

Agent = Literal["sf", "maia"]


def terminal_win(board: chess.Board) -> "float | None":
    """White's win chance for a finished game, or None if the game is still on.

    A decided position needs no evaluation and must not be given one: checkmate is 100% for
    the side that delivered it and a draw is 50%, whatever a static eval would have said."""
    outcome = board.outcome(claim_draw=False)
    if outcome is None:
        return None
    if outcome.winner is None:
        return 50.0
    return 100.0 if outcome.winner == chess.WHITE else 0.0


def static_win(pawns: object) -> "float | None":
    """White's win chance for a White-POV static eval in pawns, on lichess's curve.

    None when the evaluator declined — Stockfish returns no static eval for a side to move
    in check, which is not a gap in the tooling but a property of static evaluation: the
    score is only defined for a position a search would stand still in."""
    if not isinstance(pawns, (int, float)):
        return None
    return round(metrics.win_percent(float(pawns) * 100.0), 1)


def search_win(ev: object) -> "float | None":
    """White's win chance for a searched {cp, mate} eval; mate saturates the curve."""
    if not isinstance(ev, dict):
        return None
    cp = metrics.to_cp(ev)
    return None if cp is None else round(metrics.win_percent(cp), 1)


def win_gap(static: "float | None", search: "float | None") -> "float | None":
    """How far apart the two readings of a position are, in percentage points.

    None when either side has no opinion. Point of view does not enter into it: reading
    both from Black's side negates each term and leaves the absolute difference alone."""
    if static is None or search is None:
        return None
    return round(abs(static - search), 1)


def _is_forcing(board: chess.Board, uci: object) -> bool:
    """Whether `uci` is a capture, promotion or check — Stockfish's own qsearch move set,
    minus the SEE pruning it applies to decide which are worth searching."""
    if not isinstance(uci, str):
        return False
    try:
        move = chess.Move.from_uci(uci)
    except ValueError:
        return False
    if move not in board.legal_moves:
        return False
    return bool(move.promotion or board.is_capture(move) or board.gives_check(move))


def is_quiet(info: Mapping[str, object], threshold: float) -> bool:
    """Whether a position has settled. Three conditions, and all three are load-bearing.

    **The evals agree.** The numeric half: |static - searched| within `threshold`.

    **The side to move is not in check.** Stockfish refuses a static eval there, so the gap is
    undefined and this is already implied — stated outright because the rule must not quietly
    depend on which evaluator is wired in, and because a line that stops mid-check is the one
    thing it must never do.

    **The best move is not forcing.** The numeric half alone is not enough: in a decided
    position both evals saturate near the same extreme and agree on *that* a side is winning
    while saying nothing about *how*. `3r2k1/5p2/7p/3p4/3Pn3/1P2q1PP/6P1/2QR3K b - - 4 32`
    scores a gap of 2.7, well inside the threshold, and would stop dead with Nf2+ forking king
    and rook still on the board — exactly the calculation a model gets wrong. Stockfish's
    qsearch stops on move availability rather than on a number for this reason; this is the
    cheap form of that test, the search having already returned a best move.

    Weaker than a real qsearch, deliberately: it inspects one move rather than enumerating
    every forcing reply. Measured against the alternatives on 30 sampled positions it was the
    least costly rule that still opens the position above (median 4 plies vs 3 for the
    numeric rule alone; enumerating every capture instead ran 17/30 lines to the ply cap)."""
    if info.get("in_check"):
        return False
    if info.get("best_forcing"):
        return False
    gap = info.get("gap")
    return isinstance(gap, (int, float)) and float(gap) <= threshold


def top_moves(fen: str, n: int = 2) -> list[dict[str, object]]:
    """The top `n` moves with the mover's own win chance attached: [{uci, san, win}].

    The multi-PV search only *nominates* the moves; what each one is worth comes from
    `engines.grade_moves`, a separate single-PV search of the position it leads to. A multi-PV
    score is not the move's value — the search splits its effort across the PVs, and the
    top move's score is dragged toward the others. On
    `6k1/4p1bp/6p1/1p1pP3/qPpPp3/2P1P3/Q2B1KPP/8 w - - 3 24` Stockfish scores Qxa4 at +1.95 with
    MultiPV=2, +5.41 with MultiPV=5 and about +8 on a deep single-PV search, so the margin over
    the second move measured 18.5 points rather than a decisive one — enough, under the single
    threshold of the time, to offer a losing move as playable. FORCED_MARGIN is the other half
    of that fix. Grading each move on its own is what `engines.grade_moves` exists for, and it
    is the same column every move eval in this repo is read from.

    Order is left as the multi-PV search returned it rather than re-sorted by the grades:
    re-sorting could put a move first that is not the one the line opens with (`sf_position`'s
    best), leaving `get_best_moves` naming one move while the line plays another. A guard
    rather than a guarantee — these are two separate searches, and on 15 sampled positions
    they picked different moves once. A regrade that would reorder shows up as a margin of 0.

    Everything in `engines` is White's point of view. Comparing two candidate moves only means
    anything from the point of view of the side choosing between them, so the flip happens
    here, once, rather than at each call site."""
    white = fen.split()[1] == "w"
    tops = engines.sf_top_evals(fen, n)
    grades = engines.grade_moves(fen, [str(t["uci"]) for t in tops])
    out: list[dict[str, object]] = []
    for top in tops:
        cp = metrics.to_cp(grades.get(str(top["uci"])))
        out.append(
            {
                "uci": top["uci"],
                "san": top["san"],
                "win": None
                if cp is None
                else metrics.win_percent(cp if white else -cp),
            }
        )
    return out


def margin_of(tops: "list[dict[str, object]]") -> "float | None":
    """Win% the mover gives up by taking the second move instead of the first.

    None rather than 0.0 when there is no second move: "the alternatives are just as good" and
    "there are no alternatives" are opposite facts about a position, and a caller deciding
    what to tell a model about it needs to tell them apart."""
    wins = [w for w in (t.get("win") for t in tops) if isinstance(w, (int, float))]
    if len(wins) < 2:
        return None
    return round(max(0.0, float(wins[0]) - float(wins[1])), 1)


def tops_of(
    info: Mapping[str, object], cache: "dict[str, dict[str, object]] | None" = None
) -> list[dict[str, object]]:
    """The position's top two moves, memoised onto the (fen-keyed) info dict.

    `top_moves` is two engine searches, and at the root two callers want the same answer: the
    stop rule, to ask whether the choice of move matters, and the prompt, to name the moves.
    Reading through here means the root pays once per tree rather than once per caller.

    `cache` is belt and braces: every caller today passes an `evaluate(fen, cache)` result,
    which is the cache's own dict, so the line above has already stored the memo. Writing the
    same object rather than a copy is what keeps it that way — a copy would leave the caller
    holding a dict the cache no longer has."""
    got = info.get("tops")
    if isinstance(got, list):
        return got
    tops = top_moves(str(info["fen"]), 2)
    info["tops"] = tops  # type: ignore[index]
    if cache is not None:
        cache[str(info["fen"])] = cast("dict[str, object]", info)
    return tops


def choice_margin(
    info: Mapping[str, object], cache: "dict[str, dict[str, object]] | None" = None
) -> float:
    """Win% the mover gives up by playing the second-best move instead of the best.

    Answers "does the choice of move matter here", which is a different question from "is
    this position's value settled" — a position can be worth the same to both evaluators and
    still have exactly one move that keeps it that way.

    One extra multi-PV search, so it is computed lazily and memoised onto the (fen-keyed)
    info dict: only positions that have already passed every cheaper test ever pay for it.
    0.0 when there is no second move to compare against — for the stop rule a position with
    one legal move is one whose choice cannot matter."""
    got = info.get("choice_margin")
    if isinstance(got, (int, float)):
        return float(got)
    margin = margin_of(tops_of(info, cache)) or 0.0
    info["choice_margin"] = margin  # type: ignore[index]
    if cache is not None:
        cache[str(info["fen"])] = dict(info)
    return margin


def character(root: Mapping[str, object], margin: "float | None") -> dict[str, str]:
    """How the position reads: which instrument a model should trust, and whether it has a
    choice to make. Two independent dials, both from numbers already to hand.

    `calculation` — how much is hiding that a look at the board will not find.
      calm   `is_quiet` passes, all three conditions, reused whole rather than re-derived as
             something looser: over 200 sampled positions, going on gap alone would have
             called 14 more positions calm, 7 of them with longer lines and one running to
             the ply cap. A claim about the root, not about the line it gets — MIN_PLIES
             means a calm root is still played five plies, and stops the moment it may.
      sharp  no gap to read (in check, where there is no static eval) or gap at or above
             SHARP_WIN_GAP.
      mixed  in between. Roughly 36% of ordinary game positions land here, so it is a real
             answer about a real population, not a fallback.

    `choice` — how much the move matters, from the margin between the top two: `forced` at
    FORCED_MARGIN or above, `open` below CHOICE_MARGIN, `clear` in the narrow band between
    (the comment on that branch says why nothing is claimed there), and `unknown` when the
    margin was never measured, which is not the same as the moves being equal."""
    if is_quiet(root, QUIET_WIN_GAP):
        calculation = "calm"
    else:
        gap = root.get("gap")
        sharp = (
            gap is None
            or not isinstance(gap, (int, float))
            or float(gap) >= SHARP_WIN_GAP
        )
        calculation = "sharp" if sharp else "mixed"

    if margin is None:
        choice = "unknown"
    elif margin >= FORCED_MARGIN:
        choice = "forced"
    elif margin < CHOICE_MARGIN:
        choice = "open"
    else:
        # Worse than an inaccuracy, not yet a mistake: ~3% of positions. Real, but too close
        # to either pole to say anything honest about, so nothing is said and the second move
        # is not offered. `open` is exactly the band where a second move gets reported.
        choice = "clear"
    return {"calculation": calculation, "choice": choice}


def settled(
    info: Mapping[str, object],
    threshold: float = QUIET_WIN_GAP,
    margin: float = CHOICE_MARGIN,
    cache: "dict[str, dict[str, object]] | None" = None,
) -> bool:
    """The full stop test: quiet *and* the move choice does not matter.

    Ordered so the extra search happens last and rarely — `is_quiet` is free, and only the
    ~43% of ordinary game positions that pass it (and the ~1% of puzzles) go on to ask what
    the second-best move is worth."""
    if not is_quiet(info, threshold):
        return False
    return choice_margin(info, cache) < margin


def evaluate(
    fen: str, cache: "dict[str, dict[str, object]] | None" = None
) -> dict[str, object]:
    """Everything this module needs to know about one position, in one round trip.

    One `sf_position` call answers everything: the NNUE static eval, the searched eval, and
    the best move all come back together, so a position costs exactly one engine round trip.
    A term-by-term breakdown would need its own engine and is not read here, so the one
    number the search already produced is the whole of what this needs.

    A finished game is answered from the result alone — no engine is asked, because there is
    nothing to ask about and the win chance is not a matter of opinion."""
    if cache is not None and fen in cache:
        return cache[fen]
    board = chess.Board(fen)
    final = terminal_win(board)
    if final is not None:
        outcome = board.outcome(claim_draw=False)
        info: dict[str, object] = {
            "fen": fen,
            "in_check": board.is_check(),
            "terminal": "checkmate"
            if outcome and outcome.winner is not None
            else "draw",
            "static_eval": None,
            "eval": None,
            "static_win": final,
            "search_win": final,
            "gap": 0.0,
            "best_move": None,
            "best_san": None,
            "best_forcing": False,
        }
    else:
        # wdl=False: the win/draw/loss stats cost a second full search at the same depth and
        # nothing here reads them. Walking a line pays this per ply, so it is the difference
        # between ~270 ms and ~113 ms a position.
        block = engines.sf_position(fen, wdl=False)
        pawns = block.get("static_eval")
        best = block.get("best_move")
        top = block.get("top") or []
        static, search = static_win(pawns), search_win(block.get("eval"))
        info = {
            "fen": fen,
            "in_check": board.is_check(),
            "terminal": None,
            "static_eval": pawns,
            "eval": block.get("eval"),
            "static_win": static,
            "search_win": search,
            "gap": win_gap(static, search),
            "best_move": str(best) if best else None,
            "best_san": str(top[0]["san"]) if top else None,  # type: ignore[index]
            # Decided here rather than in is_quiet: evaluate() is cached per fen, so the
            # board parse and legality check happen once per position instead of on every
            # quietness test.
            "best_forcing": _is_forcing(board, best),
        }
    if cache is not None:
        cache[fen] = info
    return info


def _pick(
    board: chess.Board,
    info: Mapping[str, object],
    mine: bool,
    opponent: Agent,
    elo: int,
) -> "str | None":
    """The move to play: Stockfish's best when it is your turn or the opponent is Stockfish,
    otherwise maia's most likely human move at `elo`.

    Validated against the board rather than trusted — a move that does not parse or is not
    legal ends the line honestly instead of raising from inside a push."""
    uci: object = info.get("best_move")
    if not mine and opponent == "maia":
        moves = engines.maia_moves(board.fen(), elo)
        uci = moves[0]["uci"] if moves else None
    if not isinstance(uci, str):
        return None
    try:
        move = chess.Move.from_uci(uci)
    except ValueError:
        return None
    return uci if move in board.legal_moves else None


def play(
    fen: str,
    *,
    opponent: Agent = "sf",
    elo: int = engines.MAIA_ELO,
    threshold: float = QUIET_WIN_GAP,
    choice_margin_pct: float = CHOICE_MARGIN,
    max_plies: int = MAX_PLIES,
    min_plies: int = 0,
    cache: "dict[str, dict[str, object]] | None" = None,
) -> dict[str, object]:
    """Play `fen` forward until it goes quiet, and return the line with an eval per ply.

    Stops at the *first* settled position, so at most one ply is ever quiet and it is the
    last. A root that is already quiet yields an empty line: an answer, not a failure.

    `min_plies` defaults to 0 rather than MIN_PLIES — the unmodified rule — because the one
    caller is a fork, and a fork exists to show where a divergence *goes*: padding it past
    the point where the two lines have converged shows nothing.

    `cache` is a {fen: info} map threaded in by that caller, and is what makes a branch free
    from the ply where it rejoins ground the main line already walked."""
    board = chess.Board(fen)
    mover = board.turn
    info = evaluate(fen, cache)
    root = dict(info)
    plies: list[dict[str, object]] = []
    seen = {board.epd()}
    stopped = "max_plies"
    while True:
        if info["terminal"] is not None:
            stopped = str(info["terminal"])
            break
        if len(plies) >= min_plies and settled(
            info, threshold, choice_margin_pct, cache
        ):
            stopped = "quiet"
            break
        if len(plies) >= max_plies:
            stopped = "max_plies"
            break
        mine = board.turn == mover
        uci = _pick(board, info, mine, opponent, elo)
        if uci is None:
            stopped = "no_move"
            break
        move = chess.Move.from_uci(uci)
        san = board.san(move)
        board.push(move)
        info = evaluate(board.fen(), cache)
        plies.append(
            {
                "ply": len(plies) + 1,
                "uci": uci,
                "san": san,
                "by": "you" if mine else "opponent",
                "agent": "sf" if mine else opponent,
                "fen_after": board.fen(),
                "in_check": info["in_check"],
                "terminal": info["terminal"],
                "static_eval": info["static_eval"],
                "eval": info["eval"],
                "static_win": info["static_win"],
                "search_win": info["search_win"],
                "gap": info["gap"],
                "quiet": settled(info, threshold, choice_margin_pct, cache),
            }
        )
        if board.epd() in seen:
            stopped = "repetition"
            break
        seen.add(board.epd())
    return {
        "agent": opponent,
        "root": root,
        "plies": plies,
        "stopped": stopped,
        "quiet": stopped == "quiet",
        "n_plies": len(plies),
        "final": dict(info),
    }


def _mover_win(info: Mapping[str, object], mover: chess.Color) -> "float | None":
    """A position's searched win chance from `mover`'s point of view.

    The stored figure is White's, and comparing two replies by the replier's own prospects is
    the only comparison that means anything — Black's best reply is White's worst."""
    white = info.get("search_win")
    if not isinstance(white, (int, float)):
        return None
    return float(white) if mover == chess.WHITE else 100.0 - float(white)


def _legal(board: chess.Board, uci: object) -> "str | None":
    """`uci` if it parses and is legal here, else None — a bad move ends a line honestly
    rather than raising from inside a push."""
    if not isinstance(uci, str):
        return None
    try:
        move = chess.Move.from_uci(uci)
    except ValueError:
        return None
    return uci if move in board.legal_moves else None


def _reply(
    board: chess.Board,
    info: Mapping[str, object],
    elos: "tuple[int, ...]",
    cache: "dict[str, dict[str, object]]",
) -> dict[str, object]:
    """The opponent's reply, and every other reply worth naming.

    **The line follows the human reply while that costs nothing, and best play the moment it
    does.** maia at the strongest rating in OPPONENT_ELOS leads; when its move gives away
    BRANCH_WIN_GAP or more against Stockfish's, Stockfish takes over the line for that ply and
    the human move drops to a sideline. Every other reply — Stockfish's when it is not followed,
    maia's at the weaker rating — is recorded as an alternative.

    The threshold is BRANCH_WIN_GAP rather than a number of its own, and deliberately: it
    already means "far enough away to be worth showing as a separate line". A human move inside
    it lands somewhere materially the same as best play, so following it costs the reader
    nothing and buys a continuation a real opponent would actually play; a human move outside it
    would have been forked anyway, which is the definition of a mistake worth stepping around
    rather than narrating. One number, and the two questions it answers are the same question.

    This is the second inversion. It first followed maia unconditionally, which was wrong for the
    reason the whole trailer exists: the model is handed the final position with an evaluation,
    and when the line follows a human blunder that evaluation describes a position best play
    refutes — the model is then scored on justifying a win that is not there. Measured over 20
    positions, best play differed at 30 of 74 opponent plies, giving away a median 1.9 win% but
    as much as 40.8, and only 4 of the 30 crossed BRANCH_WIN_GAP. So 26 of those 30 were
    harmless and are exactly what this now keeps: the median divergence costs almost nothing,
    and following it is what makes the line look like a game rather than an engine printout.

    Each alternative is priced by how far its win chance sits from **the move the line follows**
    — the two positions a fork would show side by side. An alternative is no longer guaranteed
    to be the worse move: when the line follows maia, Stockfish's reply is an alternative that
    is very slightly better, by less than BRANCH_WIN_GAP by construction. `None` when a position
    could not be evaluated."""
    mover = board.turn
    sf_uci = _legal(board, info.get("best_move"))

    picks: list[
        tuple[str, str]
    ] = []  # (label, uci) — the human replies, strongest rating first
    for elo in elos:
        moves = engines.maia_moves(board.fen(), elo)
        uci = _legal(board, moves[0]["uci"]) if moves else None
        if uci is not None:
            picks.append((f"maia {elo}", uci))
    if sf_uci is None:
        # No engine move to follow: fall back to the strongest human reply rather than nothing.
        if not picks:
            return {"uci": None, "agents": [], "alts": []}
        return {"uci": picks[0][1], "agents": ["maia"], "alts": []}

    def win(uci: str) -> "float | None":
        probe = board.copy(stack=False)
        probe.push(chess.Move.from_uci(uci))
        return _mover_win(evaluate(probe.fen(), cache), mover)

    # The human reply leads unless it gives too much away. Directional, not absolute: maia
    # landing *better* than Stockfish is no reason to abandon it, and rounding can put it there.
    follow = sf_uci
    human = picks[0][1] if picks else None
    if human is not None and human != sf_uci:
        best_w, human_w = win(sf_uci), win(human)
        if (
            best_w is not None
            and human_w is not None
            and best_w - human_w < BRANCH_WIN_GAP
        ):
            follow = human

    if follow != sf_uci:
        agents = ["maia"]
    elif human == sf_uci:
        agents = [
            "sf",
            "maia",
        ]  # they chose the same move; both are right about this ply
    else:
        agents = ["sf"]

    base = win(follow)

    def priced(label: str, uci: str) -> dict[str, object]:
        probe = board.copy(stack=False)
        probe.push(chess.Move.from_uci(uci))
        w = win(uci)
        cost = None if base is None or w is None else round(abs(base - w), 1)
        return {
            "uci": uci,
            "san": board.san(chess.Move.from_uci(uci)),
            "fen_after": probe.fen(),
            "by": label,
            "cost": cost,
        }

    # Best play first when it is not the line, then the human replies by descending rating: a
    # reader wants to know what the engine would have done before what a weaker player might,
    # and MAX_BRANCHES is spent in that order.
    alts: list[dict[str, object]] = []
    seen = {follow}
    for label, uci in [("best play", sf_uci), *picks]:
        if uci in seen:
            continue
        seen.add(uci)
        alts.append(priced(label, uci))
    return {"uci": follow, "agents": agents, "alts": alts}


def play_tree(
    fen: str,
    *,
    first_move: "str | None" = None,
    elos: "tuple[int, ...]" = OPPONENT_ELOS,
    threshold: float = QUIET_WIN_GAP,
    branch_gap: float = BRANCH_WIN_GAP,
    choice_margin_pct: float = CHOICE_MARGIN,
    max_plies: int = MAX_PLIES,
    min_plies: int = MIN_PLIES,
    max_branches: int = MAX_BRANCHES,
    cache: "dict[str, dict[str, object]] | None" = None,
) -> dict[str, object]:
    """The line out of `fen` as a tree: you play Stockfish, the opponent plays the human move
    at the first rating in `elos`, and wherever another candidate reply differs enough to
    matter — and the budget allows — the tree forks and plays that out too.

    The candidates at an opponent ply are Stockfish's best move and maia's at each rating. One
    cache serves the whole tree, so a branch that rejoins ground the main line already covered
    costs nothing, and the replies compared at a fork are the same evaluations the line then
    goes on to use.

    `first_move` plays a given move at the root instead of Stockfish's, which is how a named
    move gets a line of its own — `bundle` forces both of its trees this way, and says why. It
    also suspends the stop rule for that one ply: a root offering two playable moves has a
    small choice margin by definition, so it usually counts as settled and the line would be
    empty before it began. The question is "what happens if you play this", and that has to be
    allowed to happen once.

    `min_plies` is the floor every line owes (see MIN_PLIES) and subsumes that suspension at
    its default of five — nothing can stop at zero plies. Both survive because the floor is
    the caller's to change and the suspension is the contract of `first_move`.

    `cache` lets a caller thread one {fen: info} map through several trees: two out of the same
    root share that root and usually much more, so passing one stops the second re-searching
    what the first already covered (see `bundle`)."""
    if cache is None:
        cache = {}
    # What this tree cost, not how full the cache is: with a shared cache the entries a
    # previous tree left behind are exactly the ones this one did *not* have to search for.
    already = len(cache)
    board = chess.Board(fen)
    mover = board.turn
    info = evaluate(fen, cache)
    root = dict(info)
    plies: list[dict[str, object]] = []
    seen = {board.epd()}
    branches = 0
    stopped = "max_plies"
    while True:
        forcing_root = bool(first_move) and not plies
        if info["terminal"] is not None:
            stopped = str(info["terminal"])
            break
        if (
            not forcing_root
            and len(plies) >= min_plies
            and settled(info, threshold, choice_margin_pct, cache)
        ):
            stopped = "quiet"
            break
        if len(plies) >= max_plies:
            stopped = "max_plies"
            break

        mine = board.turn == mover
        if mine:
            uci = _legal(board, first_move if forcing_root else info.get("best_move"))
            choice: dict[str, object] = {"uci": uci, "agents": ["sf"], "alts": []}
        else:
            choice = _reply(board, info, elos, cache)
        uci = choice["uci"]  # type: ignore[assignment]
        if not isinstance(uci, str):
            stopped = "no_move"
            break

        # A divergence is worth playing out only when it actually costs something; below
        # the gap the alternative is still reported, just not explored. The branch has
        # already spent the plies the main line spent getting here, so what is left of the
        # budget is what it gets.
        room = max_plies - len(plies) - 1
        alts: list[dict[str, object]] = []
        for alt in cast("list[dict[str, object]]", choice["alts"]):
            cost = alt.get("cost")
            if (
                isinstance(cost, (int, float))
                and cost >= branch_gap
                and branches < max_branches
                and room >= MIN_BRANCH_PLIES
            ):
                branches += 1
                line = play(
                    str(alt["fen_after"]),
                    opponent="sf",
                    elo=elos[0],
                    threshold=threshold,
                    choice_margin_pct=choice_margin_pct,
                    max_plies=room,
                    cache=cache,
                )
                alts.append(
                    {
                        **alt,
                        "branched": True,
                        "reason": None,
                        "plies": line["plies"],
                        "stopped": line["stopped"],
                        "n_plies": line["n_plies"],
                    }
                )
                continue
            # Why a divergence was not played out. Reported rather than left to be
            # inferred: "these two moves are near enough to be the same" and "the ply
            # budget ran out here" are opposite conclusions about the same row.
            reason = (
                "unevaluated"
                if not isinstance(cost, (int, float))
                else "cheap"
                if cost < branch_gap
                else "budget"
                if branches >= max_branches
                else "no_room"
            )
            alts.append(
                {
                    **alt,
                    "branched": False,
                    "reason": reason,
                    "plies": [],
                    "stopped": None,
                    "n_plies": 0,
                }
            )

        move = chess.Move.from_uci(uci)
        san = board.san(move)
        board.push(move)
        info = evaluate(board.fen(), cache)
        plies.append(
            {
                "ply": len(plies) + 1,
                "uci": uci,
                "san": san,
                "by": "you" if mine else "opponent",
                "agents": choice["agents"],
                "alts": alts,
                "fen_after": board.fen(),
                "in_check": info["in_check"],
                "terminal": info["terminal"],
                "static_eval": info["static_eval"],
                "eval": info["eval"],
                "static_win": info["static_win"],
                "search_win": info["search_win"],
                "gap": info["gap"],
                "quiet": settled(info, threshold, choice_margin_pct, cache),
            }
        )
        if board.epd() in seen:
            stopped = "repetition"
            break
        seen.add(board.epd())

    return {
        "fen": fen,
        "depth": engines.STOCKFISH_DEPTH,
        "threshold": threshold,
        "choice_margin": choice_margin_pct,
        "branch_gap": branch_gap,
        "max_plies": max_plies,
        "min_plies": min_plies,
        "elos": list(elos),
        "model": engines.MAIA_MODEL,
        "root": root,
        "plies": plies,
        "stopped": stopped,
        "quiet": stopped == "quiet",
        "n_plies": len(plies),
        "n_branches": branches,
        "final": dict(info),
        "n_evaluated": len(cache) - already,
    }


# Why a divergence was recorded but not played out.
_UNBRANCHED = {
    "cheap": "too close to be worth its own line",
    "budget": "fork budget spent",
    "no_room": "no plies left to play it out",
    "unevaluated": "could not be evaluated",
}

_STOPPED = {
    "quiet": "settled — static and searched evals agree",
    "checkmate": "checkmate",
    "draw": "drawn",
    "max_plies": "still sharp after the ply limit",
    "repetition": "repetition",
    "no_move": "no legal move",
}


def _fmt(v: object, suffix: str = "") -> str:
    return "—" if not isinstance(v, (int, float)) else f"{float(v):.1f}{suffix}"


# --- the line, for a reader that is not this repo ---------------------------
# Two renderings of the same walk. `pgn` is what a model gets: movetext, nothing else. `rows`
# is what the playground's table gets, which needs the evals and a fen per row to put on a
# board. The viewer's own table and the CLI's show static vs searched vs gap, because there
# the question is whether the quietness rule fired where it should; a model being handed the
# line is not being asked to audit the rule, so none of that reaches the prompt.


def _whose(alt: Mapping[str, object]) -> str:
    """How to introduce an alternative reply in prose, by who would have played it.

    Two shapes reach this now, because the line no longer always follows the same engine. When
    Stockfish leads, every alternative is a human reply labelled by rating ("maia 1500") and
    this returns "a maia 1500 opponent would have played". When the human reply leads, which it
    does while it costs less than BRANCH_WIN_GAP, Stockfish's move is the alternative and
    carries `best play`.

    The untyped fallback is older than both and answers for a tree still in memory from before
    `by` was written at all; nothing stores one, so it cannot come off disk."""
    by = alt.get("by")
    if by == "best play" or not isinstance(by, str):
        return "best play was"
    return f"a {by} opponent would have played"


def alts_of(ply: Mapping[str, object]) -> list[Mapping[str, object]]:
    """A ply's alternative replies."""
    got = ply.get("alts")
    if isinstance(got, list):
        return [a for a in got if isinstance(a, Mapping)]
    return []


def numbering(board: chess.Board) -> Callable[[int], str]:
    """Ply offset (1-based, from the root) -> its move number, e.g. 32. or 32…

    The line is read by a model that has the FEN, so the numbers have to be the position's
    real ones rather than 1..n — otherwise the line and the FEN disagree about what move it
    is, which is exactly the kind of detail these models then reason from.

    Public because verify.py echoes a model's own sequence back to it and has to number it the
    same way the line it was given is numbered."""
    start, white_first = board.fullmove_number, board.turn == chess.WHITE

    def label(i: int) -> str:
        white = white_first == (i % 2 == 1)
        move_no = start + ((i - 1) // 2 if white_first else i // 2)
        return f"{move_no}." if white else f"{move_no}..."

    return label


def eval_text(info: Mapping[str, object]) -> str:
    """One position's searched eval in the units a model reads best: pawns, White's POV.

    Not win% — the percentage is a fitted curve over this number, so it carries nothing
    extra, and pawns are the unit every chess text a model has ever seen is written in."""
    terminal = info.get("terminal")
    if terminal in ("checkmate", "draw"):
        return str(terminal)
    ev = info.get("eval")
    if not isinstance(ev, Mapping):
        return "?"
    mate = ev.get("mate")
    if isinstance(mate, int):
        return f"mate in {abs(mate)} for {'White' if mate > 0 else 'Black'}"
    cp = ev.get("cp")
    return f"{cp / 100:+.2f}" if isinstance(cp, (int, float)) else "?"


def _row(
    p: Mapping[str, object],
    n: int,
    number: Callable[[int], str],
    depth: int,
    settled: bool,
) -> dict[str, object]:
    # A mating move is already a "#" in the SAN and "checkmate" in the eval column; noting
    # that it also gives check reads as a third, weaker claim about the same move.
    check = bool(p.get("in_check")) and p.get("terminal") != "checkmate"
    notes = (["check"] if check else []) + (
        ["the position has settled here"] if settled else []
    )
    return {
        "kind": "ply",
        "n": n,
        "depth": depth,
        "number": number(n),
        "san": str(p["san"]),
        "by": str(p["by"]),
        "eval": eval_text(p),
        "fen": str(p["fen_after"]),
        # `note` is the prose the prompt reads; the flags are the same two facts for a UI,
        # which needs to style them differently rather than match on the words.
        "check": check,
        "settled": settled,
        "note": ", ".join(notes),
    }


def rows(
    result: Mapping[str, object], *, forks: bool = True
) -> list[dict[str, object]]:
    """The line flattened to one entry per position, root first.

    The prose below and the playground's clickable table are the same walk: the ordering,
    the numbering and the fork wording are decided once here, so the line a model was given
    and the line you step through on a board cannot come out different.

    Every row carries the `fen` it leaves behind, which is what makes a row clickable.

    `forks` keeps the "your opponent's strongest reply was X instead" branches. They are the
    more informative half of a tree — the position a human reaches and the one best play
    reaches are different positions — but they are also the half that makes it long, so a
    prompt experimenting with length can drop them.

    Only forks that were actually played out appear. A recorded-but-unexplored one is a
    diagnostic about the fork rule (the viewer's own table shows them, and should), but here
    it is a move named and then abandoned — the one thing a model handed a calculation
    should not be given."""
    board = chess.Board(str(result["fen"]))
    number = numbering(board)
    root = result["root"]
    assert isinstance(root, Mapping)
    out: list[dict[str, object]] = [
        {
            "kind": "root",
            "n": 0,
            "depth": 0,
            "number": "",
            "san": "start",
            "by": "",
            "eval": eval_text(root),
            "fen": str(result["fen"]),
            "note": "",
        }
    ]
    plies = list(result["plies"])  # type: ignore[arg-type]
    quiet_end = result["stopped"] == "quiet"
    for i, p in enumerate(plies, start=1):
        out.append(_row(p, i, number, 0, p is plies[-1] and quiet_end))
        if not forks:
            continue
        for alt in alts_of(p):
            if not alt.get("branched"):
                continue
            cost = alt.get("cost")
            priced = (
                f" (costing {cost:.1f}% win chance)"
                if isinstance(cost, (int, float))
                else ""
            )
            out.append(
                {
                    "kind": "fork",
                    "n": i,
                    "depth": 1,
                    "number": number(i),
                    "san": str(alt["san"]),
                    "by": "",
                    "eval": "",
                    "fen": str(alt["fen_after"]),
                    # Forks only ever happen on an opponent reply (see _reply), so the alternative
                    # is always theirs — said outright, because a bare "best play is X" under a
                    # line labelled you / opponent leaves the reader to work out whose move it is.
                    "note": f"instead of {p['san']}, {_whose(alt)} was "
                    f"{alt['san']}{priced}, which goes:",
                }
            )
            sub = list(alt["plies"])  # type: ignore[arg-type]
            for j, q in enumerate(sub, start=1):
                out.append(
                    _row(
                        q, i + j, number, 1, q is sub[-1] and alt["stopped"] == "quiet"
                    )
                )
    return out


def lichess_pgn(result: Mapping[str, object], *, forks: bool = True) -> str:
    """The line as a standalone PGN, headers included — what you paste into a board.

    `finals=False` because the "Final position:" lines `pgn` appends are prose, not movetext,
    and a parser stops dead on them. The FEN/SetUp headers are not optional: the line starts
    mid-game, and without them every move is read against the initial position and rejected."""
    return (
        f'[FEN "{result["fen"]}"]\n[SetUp "1"]\n\n'
        f"{pgn(result, forks=forks, finals=False)}"
    )


def lichess_url(result: Mapping[str, object], *, forks: bool = True) -> str:
    """An analysis-board URL with the whole line loaded, variations and all.

    Lichess's /analysis/pgn route does parse variations — verified against a real branched
    line, which comes back as an indented sub-line in its move tree rather than being dropped
    or flattened. So a fork survives the trip and the board is steppable through both."""
    return "https://lichess.org/analysis/pgn/" + quote(lichess_pgn(result, forks=forks))


# One label for every line. Naming the ending instead was tried three ways and reverted; the
# README says why, under "Every line ends the same way".
#
# **The FEN it used to carry is gone.** It was the last board this arm handed a model in an
# encoding a model reads badly, and it was read badly: one position spent 7,938 generated tokens
# in a single round expanding `1P2q1PP` rank by rank, out loud, and got it wrong. Nothing is lost
# — the moves are above it and `get_piece_positions` answers for any point along them, spelled
# out. The evaluation stays, because that is the part the line cannot show on its own.
_POSITION = "Position after"


def terminals(result: Mapping[str, object]) -> list[dict[str, object]]:
    """The position each line ends in: [{line, fen, eval}], main line first.

    The settled position is the payoff of the whole exercise — it is quieter than the one the
    model was given, which is exactly why it can judge it and could not judge the start. So
    it is handed over as a position in its own right, not left to be reconstructed by
    replaying the moves."""
    plies = list(result["plies"])  # type: ignore[arg-type]
    root = result["root"]

    def entry(
        name: str, last: "Mapping | None", fen: str, stopped: str
    ) -> dict[str, object]:
        return {
            "line": name,
            "fen": fen,
            # A branch that settled immediately has no ply of its own to read an eval from,
            # and its parent only ever stored what the divergence cost. 14 of 218 stored
            # branches; they get the position without a number rather than a wrong number.
            "eval": eval_text(last) if last is not None else "",
        }

    out = [
        entry(
            "main",
            plies[-1] if plies else (root if isinstance(root, Mapping) else None),
            str(plies[-1]["fen_after"]) if plies else str(result["fen"]),
            str(result["stopped"]),
        )
    ]
    for p in plies:
        for alt in alts_of(p):
            if not alt.get("branched"):
                continue
            sub = list(alt["plies"])  # type: ignore[arg-type]
            out.append(
                entry(
                    str(alt["san"]),
                    sub[-1] if sub else None,
                    str(sub[-1]["fen_after"]) if sub else str(alt["fen_after"]),
                    str(alt["stopped"]),
                )
            )
    return out


def pgn(
    result: Mapping[str, object], *, forks: bool = True, finals: bool = True
) -> str:
    """The line as PGN movetext, forks as variations.

    Movetext only — no evals, no comments, no NAGs. PGN is the one notation for a chess line
    that every model has read millions of, and a variation in parentheses is how the format
    already says "here is the other move" — so a branch needs no explaining, which is the
    whole reason to render it this way rather than as a table with a legend.

    Move numbers are the position's real ones: `game.setup` seeds the board, so a line out of
    a black-to-move position at move 32 opens `32...`, exactly as the FEN in the prompt says
    it should.

    `finals` appends the FEN each line ends in, with its eval (see `terminals`). It is the
    only thing here that is not movetext, and it earns it: the settled position is the one
    the model is actually able to judge, and the eval is the answer it can check its judgement
    against — one number, at the one position where a number means something definite."""
    game = chess.pgn.Game()
    game.setup(chess.Board(str(result["fen"])))
    node: chess.pgn.GameNode = game
    for p in result["plies"]:  # type: ignore[union-attr]
        main = node.add_variation(chess.Move.from_uci(str(p["uci"])))
        if forks:
            for alt in alts_of(p):
                if not alt.get("branched"):
                    continue
                # Added after the main move, so python-chess exports each one parenthesised
                # rather than promoting it to the mainline.
                var = node.add_variation(chess.Move.from_uci(str(alt["uci"])))
                for q in alt["plies"]:  # type: ignore[union-attr]
                    var = var.add_variation(chess.Move.from_uci(str(q["uci"])))
        node = main
    exporter = chess.pgn.StringExporter(headers=False, variations=forks, comments=False)
    text = game.accept(exporter)
    if not finals:
        return text
    ends = terminals(result) if forks else terminals(result)[:1]
    lines = []
    for t in ends:
        # Without the FEN, a line whose evaluation is absent has nothing left to say — the moves
        # above already ended it, and a decided position is given no evaluation on purpose (see
        # `evaluate`). Printing the label alone would be a heading over nothing.
        if not t["eval"]:
            continue
        where = "the line" if t["line"] == "main" else f"the {t['line']} line"
        lines.append(f"{_POSITION} {where} — evaluation {t['eval']}")
    return "\n\n".join([text, "\n".join(lines)]) if lines else text


# --- the whole engine-derived answer for one position ------------------------


def best_moves_text(tops: "list[dict[str, object]]") -> "tuple[str, dict | None]":
    """What to tell a model about its options, and the playable alternative if there is one.

    Three bands, on lichess's own ladder. A second move is only named when it sheds less than
    CHOICE_MARGIN win chance — lichess's inaccuracy line — because "playable" has to mean
    playable. Between there and FORCED_MARGIN (the mistake line) the alternative is real but
    worse, and it is described rather than named: naming it would put a move in front of the
    model that it should not play, and the name alone says nothing about how much worse it is.

    The second return value is that alternative, so the caller can play it out too — a move
    worth offering is a move worth showing the consequences of."""
    if not tops:
        return "No legal move — the position is already over.", None
    margin = margin_of(tops)
    best = str(tops[0]["san"])
    if margin is None:
        return f"Best move: {best}. It is the only legal move.", None
    if margin >= FORCED_MARGIN:
        return f"Best move: {best}. No other move comes close.", None
    if margin >= CHOICE_MARGIN:
        return f"Best move: {best}. Every alternative gives something away.", None
    return f"Best move: {best}\nAlso playable: {tops[1]['san']}", tops[1]


def line_text(
    fen: str,
    tree: Mapping[str, object],
    second: "dict | None",
    second_tree: "Mapping[str, object] | None",
) -> str:
    """The PGN a model is handed: one line, or both when there are two moves to choose between.

    Labelled by move only in the two-line case. A single line needs no heading, and adding one
    to every position would be noise on the ~95% of puzzles that have only one move.

    Both fallbacks are for a position that is already over — since MIN_PLIES, a finished game is
    the only thing that yields no plies. They are kept because a mated position reaches here
    through the pasted-FEN box, and returning an empty string to a model that was told to call
    the tool is worse than saying so."""
    best = (
        pgn(tree)
        if tree.get("n_plies")
        else (
            f"The game is already over in this position — there is nothing to play. Position: {fen}"
        )
    )
    if second is None or second_tree is None:
        return best
    other = (
        pgn(second_tree)
        if second_tree.get("n_plies")
        else (f"After {second['san']} the game is over; there is nothing to play.")
    )
    # Labelled with the move the line actually opens with, not with `root["best_move"]`. Those
    # are two different things once `bundle` forces the root: the root's own search may prefer
    # another move by a hair, and heading a line `After Bd6` when it plays 8... h6 is worse
    # than not labelling it at all.
    plies = cast("list[Mapping[str, object]]", tree.get("plies") or [])
    best_san = str(plies[0]["san"]) if plies else "the engine's move"
    return (
        f"After {best_san}:\n{best}\n\n"
        f"After {second['san']}, the other playable move:\n{other}"
    )


def line_moves(
    tree: Mapping[str, object], second_tree: "Mapping[str, object] | None"
) -> list[list[str]]:
    """The lines `line_text` renders, as move lists — the same content, not re-derived from it.

    `line_text` writes for a model: a heading per line, a `_POSITION` trailer, sidelines in
    parentheses. `verify` used to recover the moves back out of that prose with a regex, and got
    them wrong twice at once — the heading parsed as two moves and shifted every line, and five
    of the ending labels went unstripped and became lines of English words. Between them
    they refused 36 of 45 sequences that were on the line.

    Nothing needs recovering: `plies` is what `line_text` renders *from*. Handing that over
    keeps the model's copy free to be reworded without a parser somewhere else agreeing to it.
    """
    out: list[list[str]] = []
    for node in (tree, second_tree):
        if node is None:
            continue
        plies = cast("list[Mapping[str, object]]", node.get("plies") or [])
        if plies:
            out.append([str(ply["san"]) for ply in plies])
    return out


def bundle(fen: str) -> dict[str, object]:
    """Every engine-derived fact a prompt needs for one position, in one pass.

    One `cache` is threaded through everything: the root's multi-PV question, the main tree and
    the alternative's. That matters because all three overlap heavily — every one of them opens
    on the same `evaluate(fen)`, and the two trees then share much of what follows. Computing
    them separately, which is what the viewer used to do, pays for the same searches two and
    three times over.

    Callers get the raw engine output, not rendered prompt text beyond the two strings a model
    is actually handed, so prompt wording can change without any of this being recomputed."""
    cache: dict[str, dict[str, object]] = {}
    # The move list is settled *before* the line, and the line is then forced to start with it.
    # These used to be two independent searches — `play_tree` asked Stockfish for a root move
    # and `top_moves` asked again for the ranked pair — and on a position where the top two are
    # a coin flip the two answers disagreed. On `UMBlXuHl_15` the tools then contradicted each
    # other outright: `get_best_moves` said "Best move: h6, Also playable: Bd6" while
    # `get_critical_line` handed back a line starting 8... Bd6, with the model told to answer
    # with the engine's move. It also printed the same line twice, once under each heading,
    # because the tree's move and the offered alternative had converged on Bd6.
    #
    # Forcing the root costs nothing: `forcing_root` only suspends the quiet-stop check, and at
    # ply 0 that check is already gated off by `min_plies` — which is also why the stop rule
    # never asks the root's tops, leaving this line to ask once and memoise for both trees.
    tops = tops_of(evaluate(fen, cache), cache)
    text, second = best_moves_text(tops)
    tree = play_tree(fen, first_move=str(tops[0]["uci"]) if tops else None, cache=cache)
    second_tree = (
        play_tree(fen, first_move=str(second["uci"]), cache=cache) if second else None
    )
    return {
        "fen": fen,
        "tree": tree,
        "second_tree": second_tree,
        "moves": {"text": text, "margin": margin_of(tops), "second": second},
        "character": character(
            cast(Mapping[str, object], tree["root"]), margin_of(tops)
        ),
        "line": line_text(fen, tree, second, second_tree),
        # The same lines the model is handed, in the form a checker can compare against.
        "mainlines": line_moves(tree, second_tree),
    }


def _print_ply(p: Mapping[str, object], indent: str, settled: bool) -> None:
    mark = (
        " <<" if settled else (" *" if p["quiet"] else ("  +" if p["in_check"] else ""))
    )
    agents = p.get("agents")
    # "sm" = both engines chose it, "s" = Stockfish's (yours), "m" = the human move.
    who = "".join(str(a)[0] for a in agents) if isinstance(agents, list) else ""
    print(
        f"  {indent}{str(p['ply']) + '.':<4} {p['san']:<8} {who:<3} "
        f"{_fmt(p['static_win'], '%'):>8} {_fmt(p['search_win'], '%'):>8} "
        f"{_fmt(p['gap']):>7}{mark}"
    )


def _print_tree(result: Mapping[str, object]) -> None:
    plies = list(result["plies"])  # type: ignore[arg-type]
    print(f"  {'':<4} {'move':<8} {'by':<3} {'static':>8} {'search':>8} {'gap':>7}")
    for p in plies:
        # A line stops at the first quiet position, so the only ply that can be quiet
        # without being the settle point is a terminal one (a mate scores a zero gap).
        _print_ply(p, "", p is plies[-1] and result["stopped"] == "quiet")
        for alt in alts_of(p):
            who = str(alt.get("by") or "best play")
            cost = _fmt(alt.get("cost"), "%")
            # `cost` is an absolute distance from the followed move, so the word in front of it
            # has to say which way. A human alternative is worse and costs; `best play` as the
            # alternative is better, and calling that a cost reads as the opposite of the truth.
            gap = "better by" if who == "best play" else "costs"
            if not alt.get("branched"):
                why = _UNBRANCHED.get(str(alt.get("reason")), "not played out")
                print(f"      └─ {who} preferred {alt['san']} ({gap} {cost}) — {why}")
                continue
            sub = list(alt["plies"])  # type: ignore[arg-type]
            print(
                f"      └─ {who} preferred {alt['san']} (costs {cost}) — playing it out:"
            )
            for q in sub:
                _print_ply(q, "   ", q is sub[-1] and alt["stopped"] == "quiet")
            print(
                f"         ({alt['n_plies']} plies, "
                f"{_STOPPED.get(str(alt['stopped']), alt['stopped'])})"
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("fen")
    args = parser.parse_args()

    try:
        result = play_tree(args.fen)
        root = result["root"]
        print(
            f"root  static {_fmt(root['static_win'], '%')}  "  # type: ignore[index]
            f"search {_fmt(root['search_win'], '%')}  "  # type: ignore[index]
            f"gap {_fmt(root['gap'])}  "  # type: ignore[index]
            f"(quiet at <= {QUIET_WIN_GAP}; "
            f"forks when the human reply costs >= {BRANCH_WIN_GAP}%)"
        )
        print(
            f"\nYou play Stockfish d{result['depth']}; the opponent plays "
            f"{result['model']} {' '.join(str(e) for e in OPPONENT_ELOS)}  "
            f"({result['n_plies']} plies, "
            f"{_STOPPED.get(str(result['stopped']), result['stopped'])}, "
            f"{result['n_branches']} fork(s))"
        )
        _print_tree(result)
        print(
            f"\n{result['n_evaluated']} position(s) evaluated "
            f"(by: s = Stockfish, m = maia, sm = both chose it; "
            f"<< settled here, * quiet, "
            f"+ side to move in check — no static eval)"
        )
    finally:
        engines.close_all()


if __name__ == "__main__":
    main()
