"""Chess-engine annotations for dataset positions and model runs.

Two distinct roles, kept separate:

  1. Move generation (independent) — each engine proposes its own moves for a FEN:
       - sf_position:  Stockfish's search — position eval, NNUE static eval, WDL, and its
                       single best move. Per-move evals come from the grade column, not here.
       - maia_moves:   maia3-79m human policy at a given Elo (MAIA_ELO by default), no search.
       - lc0_moves:    lc0 BT4 raw policy, no search.
       - sf_multipv_moves:  Stockfish's top-N moves at a shallow fixed depth (sf10/sf5/sf3),
                       a weak-search move ranking in the same class as maia/lc0 — a
                       generator, NOT a grader.
       - sf_analysis:  the viewer's analysis board — top-N lines with their continuations
                       and evals at ANALYSIS_DEPTH. Read live, never stored.
  2. Grading (one Stockfish pass) — grade_moves evaluates the position *after* each
     given move (White's perspective) and attaches that {cp, mate} to the move. It
     grades the maia/lc0/sf10/sf5/sf3 moves in the dataset pass, and a run's candidate
     moves afterwards (via ensure_candidate_grades, called by run/batch/generate/rescore once
     the loop is done — `evaluate.build_result` deliberately does not grade).

Stockfish handles are thread-local (`_sf_local`), so a worker pool and the viewer's threaded
server each get their own and need no lock. maia is one shared model behind a lock; lc0 is one
shared subprocess with *no* lock, safe only while its single caller stays serial — see
`lc0_moves`.

Dataset annotation is written to `data/positions/<name>/engines.jsonl` (one row per
position); registry.py runs it automatically when a dataset is created. This module's
CLI re-runs / backfills it for existing datasets.

Usage:
  uv run engines.py                      # all datasets (resumable)
  uv run engines.py --dataset smoke      # one dataset
  uv run engines.py --engines maia,lc0   # subset of generators
  uv run engines.py --engines sf3        # backfill only a shallow-SF generator:
                                         #   reuses maia/lc0/sf/played untouched, generates
                                         #   sf3 top-5, grades ONLY those new moves into the
                                         #   existing depth-15 column (a smart regrade).
  uv run engines.py --limit 50 --force   # cap positions; overwrite existing sidecar
"""

import argparse
import contextlib
import fcntl
import json
import os
import re
import shutil
import threading
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, cast

import chess
import chess.engine

import config
import prepare

if TYPE_CHECKING:
    from maia3.uci import Maia3UCIEngine
    from stockfish import Stockfish

SIDECAR_NAME = "engines.jsonl"
ALL_ENGINES = ("maia", "lc0", "sf", "sf10", "sf5", "sf3")


def _resolve_binary(name: str, env_var: str) -> str:
    """Locate an external engine binary on PATH (or via `env_var` for a non-standard
    install), failing loud with an install hint instead of a raw exec error surfacing
    later from inside the engine driver."""
    path = os.environ.get(env_var) or shutil.which(name)
    if not path:
        raise FileNotFoundError(
            f"{name} not found on PATH — install it (e.g. `brew install {name}`) "
            f"or set {env_var} to its path"
        )
    return path


# --- Maia (maia3): human-move policy at a fixed Elo, no search ---------------
MAIA_MODEL = "maia3-79m"
MAIA_ELO = 2600
MAIA_MULTIPV = 5

_maia_engine: "Maia3UCIEngine | None" = None
# The one engine still shared between threads, so the one that still needs a lock. It guards the
# model *and* the per-call state written onto it: `maia_moves` assigns `board`, the Elo fields
# (the playout asks at more than one rating) and resets the history before reading the policy
# back. Those assignments are the arguments, and they are global — interleave two callers and
# one reads a policy computed for the other's position at the other's rating. Measured: with the
# lock removed, 46 of 48 concurrent calls came back wrong or raised.
#
# Shared rather than per-thread like Stockfish, and not because it is slow to load (~1.0 s): it
# does not parallelize. MPS is one command queue per process, separate processes still share one
# GPU, and measured speedup peaks at 1.12x across threads / 1.32x across processes before going
# negative, while each copy costs 301 MB. maia is ~14% of playout work (48% on puzzles, 11% on
# game positions), so serializing it caps a playout-only pass near 7 workers — a bound that does
# not carry to `generate.py`, where the API dominates (see `generate.USEFUL_WORKERS`).
_MAIA_LOCK = threading.Lock()


def _maia_get_engine() -> "Maia3UCIEngine":
    global _maia_engine
    if _maia_engine is None:
        import torch
        from maia3.uci import Maia3UCIEngine, parse_args

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        cfg = parse_args(
            [
                "--model",
                MAIA_MODEL,
                "--elo",
                str(MAIA_ELO),
                "--device",
                device,
                "--multipv",
                str(MAIA_MULTIPV),
            ]
        )
        engine = Maia3UCIEngine(cfg)
        engine.ensure_model_loaded()
        _maia_engine = engine
    return _maia_engine


def maia_moves(fen: str, elo: int = MAIA_ELO) -> list[dict[str, object]]:
    """maia3's top moves for `fen` at `elo` by policy, most-human-likely first.

    The rating is a pair of plain attributes on a shared loaded model (the engine's own
    `setoption name Elo` does no more than assign them), so asking at a second rating costs
    two assignments rather than another model — which is what makes a playout against a
    weaker opponent as cheap as one against a stronger one."""
    board = chess.Board(fen)
    with _MAIA_LOCK:
        engine = _maia_get_engine()
        engine.self_elo = elo
        engine.oppo_elo = elo
        engine.board = board
        engine._reset_history()
        _, top_moves = engine.score_moves()
    return [
        {
            "rank": rank,
            "san": board.san(item["move"]),
            "uci": item["move"].uci(),
            "policy": item["policy"],
        }
        for rank, item in enumerate(top_moves, start=1)
    ]


def maia_close() -> None:
    global _maia_engine
    _maia_engine = None


# --- lc0: strong-net raw policy, no search ----------------------------------
LC0_NET = config.LC0_DIR / "BT4-1024x15x32h-swa-6147500-policytune-332.pb.gz"
LC0_LABEL = "lc0 BT4 (no search)"
LC0_TOP_N = 5
# lc0's VerboseMoveStats emits one `info string <move> ... (P: xx.xx%)` line per move;
# python-chess strips the "info string " prefix, handing us the rest as info["string"].
_LC0_POLICY_RE = re.compile(r"^(\S+)\b.*\(P:\s*([0-9.]+)%\)")

_lc0_engine: "chess.engine.SimpleEngine | None" = None


def _lc0_get_engine() -> "chess.engine.SimpleEngine":
    global _lc0_engine
    if _lc0_engine is None:
        lc0_bin = _resolve_binary("lc0", "VIZIER_LC0_BIN")
        if not LC0_NET.is_file():
            raise FileNotFoundError(
                f"lc0 net not found: {LC0_NET} — run: uv run download.py lc0-net"
            )
        engine = chess.engine.SimpleEngine.popen_uci([lc0_bin, f"--weights={LC0_NET}"])
        engine.configure({"VerboseMoveStats": True})
        _lc0_engine = engine
    return _lc0_engine


def lc0_moves(fen: str) -> list[dict[str, object]]:
    """lc0's top moves for `fen` by raw policy (no search), most-likely first.

    Single-threaded callers only. `_lc0_engine` is one shared subprocess with no lock, which is
    safe today because the annotation pass is the only caller and it is serial. Calling this
    from `generate.py`'s pool would interleave two conversations on one pipe — give lc0 the
    per-thread treatment Stockfish has before doing that."""
    board = chess.Board(fen)
    scored: list[tuple[float, chess.Move]] = []
    engine = _lc0_get_engine()
    # nodes=1 = a single NN pass (no tree search); the policy priors ride in on
    # VerboseMoveStats `info string` lines, which the analysis stream yields.
    with engine.analysis(board, chess.engine.Limit(nodes=1)) as analysis:
        for info in analysis:
            m = _LC0_POLICY_RE.match(cast(str, info.get("string") or ""))
            if m is None:
                continue
            try:
                # parse_uci (not from_uci) normalizes lc0's king-takes-rook castling
                # notation (e1h1 -> e1g1) to standard UCI and enforces legality, so the
                # stored uci matches maia/model/played and the grade column stays single-keyed.
                move = board.parse_uci(m.group(1))
            except ValueError:
                continue
            scored.append((float(m.group(2)) / 100.0, move))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [
        {"rank": rank, "san": board.san(move), "uci": move.uci(), "policy": policy}
        for rank, (policy, move) in enumerate(scored[:LC0_TOP_N], start=1)
    ]


def lc0_close() -> None:
    global _lc0_engine
    if _lc0_engine is not None:
        _lc0_engine.quit()
        _lc0_engine = None


# --- Stockfish: search (generator) + grading --------------------------------
# get_evaluation/get_top_moves/get_static_eval report White's perspective via
# set_turn_perspective(False); WDL stays side-to-move.
STOCKFISH_DEPTH = 15

# One engine per thread, not one per process. A Stockfish is a subprocess speaking UCI over a
# single stdin/stdout pair, so two threads sharing one do not merely race on a number — one
# reads the other's `bestmove`, the pipe is off by one from then on, and a reader can block
# forever on output another thread already consumed. Giving each thread its own removes the
# question instead of guarding it, and it is cheap: 194 ms to spawn against ~103 ms a search,
# so ~4% of a tree. `Stockfish.__del__` sends `quit`, so a finished thread's engine does not
# outlive it even if `sf_close` is missed.
_sf_local = threading.local()


def _sf_get_engine() -> "Stockfish":
    engine = getattr(_sf_local, "engine", None)
    if engine is None:
        from stockfish import Stockfish

        path = _resolve_binary("stockfish", "VIZIER_STOCKFISH_BIN")
        engine = Stockfish(path=path, depth=STOCKFISH_DEPTH)
        engine.set_turn_perspective(False)  # report evals from White's perspective
        _sf_local.engine = engine
    return engine


def _read_eval(engine: "Stockfish") -> dict[str, object]:
    """{cp, mate} (White POV) for the engine's currently-set position."""
    ev = engine.get_evaluation()
    value = int(ev["value"])
    return (
        {"cp": value, "mate": None}
        if ev["type"] == "cp"
        else {"cp": None, "mate": value}
    )


def _sf_eval_at(engine: "Stockfish", fen: str) -> dict[str, object]:
    """Deterministic {cp, mate} (White POV) for `fen`. Clears the transposition table
    first — without this the persistent engine carries hash entries between positions
    and the same fixed-depth eval varies by tens of centipawns."""
    engine.send_ucinewgame_command()
    engine.set_fen_position(fen)
    return _read_eval(engine)


def sf_white_eval(board: chess.Board) -> dict[str, object]:
    """Stockfish eval of `board` from White's perspective: {cp, mate} (deterministic)."""
    if board.is_checkmate():
        return {"cp": None, "mate": -1 if board.turn == chess.WHITE else 1}
    if board.is_game_over():
        return {"cp": 0, "mate": None}
    return _sf_eval_at(_sf_get_engine(), board.fen())


def sf_position(fen: str, *, wdl: bool = True) -> dict[str, object]:
    """Stockfish's own analysis of `fen`: position eval, NNUE static eval, WDL, and its
    single best move (as `top`, a one-entry rank/san/uci list). Unlike maia/lc0 — the
    candidate *generators* that emit a top-5 policy ranking — Stockfish is the grader and
    best-move oracle, so it runs single-PV: one MultiPV=1 search yields both the best move
    and the position eval (the top-5 multi-PV search cost ~5x more and was never used —
    ACPL reads only the #1 move). Per-move evals are NOT here — every move's eval lives in
    the position's grade column (`moves`, see annotate_position). All White's perspective.

    `wdl=False` drops the win/draw/loss stats, and with them **about half the cost of this
    call**: `get_wdl_stats` runs its own complete search at the same depth, measured at 585 ms
    against 295 ms per position. The annotation pass wants the numbers (they are stored in the
    sidecar), so the default keeps them; a caller that reads only the eval — playout.py walks a
    whole line of these — should pass False and halve its engine time."""
    board = chess.Board(fen)
    engine = _sf_get_engine()
    engine.send_ucinewgame_command()  # cleared hash → reproducible sequence
    engine.set_fen_position(fen)
    static_eval = engine.get_static_eval()
    wdl_stm = None
    if wdl:
        try:
            wdl_stm = engine.get_wdl_stats()
        except Exception:
            wdl_stm = None
    tops = engine.get_top_moves(1)  # single-PV: best move + its eval in one search
    if tops:
        t0 = tops[0]
        best_move = str(t0["Move"])
        evaluation = {"cp": t0["Centipawn"], "mate": t0["Mate"]}
        move = chess.Move.from_uci(best_move)
        top = [{"rank": 1, "san": board.san(move), "uci": move.uci()}]
    else:  # terminal position (no legal moves)
        best_move = None
        evaluation = _read_eval(engine)
        top = []
    return {
        "depth": STOCKFISH_DEPTH,
        "eval": evaluation,
        "static_eval": static_eval,
        "wdl_stm": wdl_stm,
        "best_move": best_move,
        "top": top,
    }


def sf_top_evals(fen: str, n: int) -> list[dict[str, object]]:
    """The top `n` moves for `fen` with their evals, best first: [{uci, san, eval}].

    One multi-PV search at the grading depth, against sf_multipv_moves' shallow-depth ranking.
    Its only caller, `playout.top_moves`, wants the *ordering* and re-grades the moves itself: a
    multi-PV eval is not comparable to a single-PV one (that docstring works through Qxa4 at
    +1.95 under MultiPV=2 against ~+8 single-PV), so the `eval` returned here is read by nobody
    and must not be used for a margin. n>1 costs more than the single-PV sf_position, so ask only when the answer will
    be used."""
    board = chess.Board(fen)
    engine = _sf_get_engine()
    engine.send_ucinewgame_command()  # cleared hash → reproducible sequence
    engine.set_fen_position(fen)
    tops = engine.get_top_moves(n)
    out: list[dict[str, object]] = []
    for t in tops:
        if not t.get("Move"):
            continue
        move = chess.Move.from_uci(str(t["Move"]))
        out.append(
            {
                "uci": move.uci(),
                "san": board.san(move),
                "eval": {"cp": t["Centipawn"], "mate": t["Mate"]},
            }
        )
    return out


def grade_moves(fen: str, ucis: Iterable[str]) -> dict[str, dict[str, object]]:
    """The grading run: Stockfish eval (White POV) of the position after each move.

    Returns {uci: {cp, mate}} for the legal, parseable moves among `ucis` (deduped).
    """
    board = chess.Board(fen)
    grades: dict[str, dict[str, object]] = {}
    for uci in dict.fromkeys(ucis):  # dedupe, preserve order
        try:
            move = chess.Move.from_uci(uci)
        except ValueError:
            continue
        if move not in board.legal_moves:
            continue
        after = board.copy(stack=False)
        after.push(move)
        grades[uci] = sf_white_eval(after)
    return grades


def ensure_graded(
    fen: str, column: dict[str, dict], ucis: Iterable[str]
) -> dict[str, dict]:
    """Ensure the grade column for `fen` contains every legal move in `ucis`, grading
    (once) any that are missing. Mutates and returns `column`. This is the single source
    of truth for move evals — maia/lc0/model moves all just get ensured here and read
    back from the same column, so one move never has two different evals."""
    missing = [str(u) for u in ucis if str(u) not in column]
    column.update(grade_moves(fen, missing))
    return column


def sf_close() -> None:
    """Close the **calling thread's** engines. A worker should call this on the way out; the
    engines belonging to other threads are not this thread's to quit."""
    engine = getattr(_sf_local, "engine", None)
    if engine is not None:
        try:
            engine.send_quit_command()
        except Exception:
            pass
        _sf_local.engine = None
    for multipv in getattr(_sf_local, "multipv", {}).values():
        try:
            multipv.send_quit_command()
        except Exception:
            pass
    _sf_local.multipv = {}


# --- Stockfish shallow-search multi-PV generators (same class as maia/lc0) ----
# A shallow fixed-depth Stockfish search, used purely as a candidate *generator*: its
# top-N moves are a move ranking that sits alongside maia/lc0, NOT a grader. Per-move
# evals still come from the depth-STOCKFISH_DEPTH grader (the moves get graded into the
# same sf column as everything else), so a weak-Stockfish move and a maia/lc0/model move
# proposing it read back one shared eval. Each depth gets its own engine, per thread.
SF_MULTIPV_DEPTHS = (10, 5, 3)
SF_MULTIPV_TOP_N = 5

def sf_multipv_key(depth: int) -> str:
    """The sidecar *column* name for a depth — not an engine key; engines are keyed by int."""
    return f"sf{depth}"


def _sf_multipv_engine(depth: int) -> "Stockfish":
    # Per-thread for the same reason as the grader above, and keyed by depth within a thread.
    engines: "dict[int, Stockfish]" = getattr(_sf_local, "multipv", None) or {}
    _sf_local.multipv = engines
    engine = engines.get(depth)
    if engine is None:
        from stockfish import Stockfish

        path = _resolve_binary("stockfish", "VIZIER_STOCKFISH_BIN")
        engine = Stockfish(path=path, depth=depth)
        engine.set_turn_perspective(False)  # report evals from White's perspective
        engines[depth] = engine
    return engine


def sf_multipv_moves(fen: str, depth: int) -> list[dict[str, object]]:
    """Stockfish's top moves for `fen` at `depth` (multi-PV), strongest first. A candidate
    generator like maia/lc0: ranking only — per-move evals come from the grade column."""
    board = chess.Board(fen)
    out: list[dict[str, object]] = []
    engine = _sf_multipv_engine(depth)
    engine.send_ucinewgame_command()  # cleared hash → reproducible sequence
    engine.set_fen_position(fen)
    tops = engine.get_top_moves(SF_MULTIPV_TOP_N)
    for rank, top in enumerate(tops, start=1):
        move = chess.Move.from_uci(str(top["Move"]))
        out.append({"rank": rank, "san": board.san(move), "uci": move.uci()})
    return out


# --- Stockfish analysis-board search -----------------------------------------
# The multi-PV search behind the viewer's analysis board. It is neither of the two roles
# above: not a generator (its evals are read, not just its ordering) and not the grader
# (those numbers go in the sidecar and these never do). What separates it from both is that
# it returns each line's *continuation* — an analysis board shows lines, not moves — and it
# searches deeper than the shallow generators because the #1 line's eval is the number on
# the bar. Nothing here is written anywhere; it is recomputed per position, per request.
ANALYSIS_DEPTH = 18
ANALYSIS_MULTIPV = 3


def _pv_moves(board: chess.Board, pv: str) -> list[dict[str, str]]:
    """A UCI principal variation as [{san, uci}], stopping at the first move that will not
    play. Stockfish's PV is legal by construction, but it is also a *string* parsed here —
    a truncated or mid-search-garbled one must shorten the line rather than raise."""
    out: list[dict[str, str]] = []
    walk = board.copy(stack=False)
    for token in pv.split():
        try:
            move = chess.Move.from_uci(token)
        except ValueError:
            break
        if move not in walk.legal_moves:
            break
        out.append({"san": walk.san(move), "uci": move.uci()})
        walk.push(move)
    return out


def sf_analysis(
    fen: str, *, depth: int = ANALYSIS_DEPTH, multipv: int = ANALYSIS_MULTIPV
) -> dict[str, object]:
    """The top `multipv` lines for `fen` at `depth`, best first: [{rank, san, uci, eval, pv}].

    `eval` is {cp, mate} from White's perspective and `pv` is that line's continuation in
    SAN, its first entry being the move itself. A multi-PV eval is not comparable to a
    single-PV one (see `sf_top_evals`), so these belong on the board beside the line that
    produced them and nowhere near a grade column.

    A terminal position yields no lines at all; `eval` then reports the result.
    """
    board = chess.Board(fen)
    if board.is_game_over():
        return {"depth": depth, "lines": [], "eval": sf_white_eval(board)}
    engine = _sf_multipv_engine(depth)
    engine.send_ucinewgame_command()  # cleared hash → reproducible sequence
    engine.set_fen_position(fen)
    lines: list[dict[str, object]] = []
    for rank, top in enumerate(engine.get_top_moves(multipv, verbose=True), start=1):
        if not top.get("Move"):
            continue
        pv = _pv_moves(board, str(top.get("PVMoves") or top["Move"]))
        if not pv:
            continue
        lines.append(
            {
                "rank": rank,
                "san": pv[0]["san"],
                "uci": pv[0]["uci"],
                "eval": {"cp": top["Centipawn"], "mate": top["Mate"]},
                "pv": pv,
            }
        )
    return {
        "depth": depth,
        "lines": lines,
        "eval": lines[0]["eval"] if lines else sf_white_eval(board),
    }


def close_all() -> None:
    """Shut everything this thread owns, plus the process-wide maia and lc0. For a process
    shutting down — the CLIs, generate.py, viewer.py — never a worker, which wants `sf_close`
    so it does not close the models its siblings share. (run.py calls neither.)"""
    maia_close()
    lc0_close()
    sf_close()


# --- Dataset annotation ------------------------------------------------------
def _mover_elo(row: Mapping[str, object]) -> object:
    return (
        row.get("white_elo")
        if row.get("side_to_move") == "white"
        else row.get("black_elo")
    )


def annotate_position(
    row: Mapping[str, object], engine_names: Iterable[str], prev: dict | None = None
) -> dict[str, object]:
    """Annotate one position: each engine's proposed moves (rank/san/uci/policy — no
    evals), the human baseline (played move + Elo), and Stockfish's own analysis whose
    `moves` field is the *grade column*: {uci: {cp, mate}} covering every maia/lc0/
    sf10/sf5/sf3/top/played move. Every eval lives only there; readers look moves up in it. Fields already
    in `prev` are reused (idempotent), and the column carries over so grades aren't
    recomputed."""
    engine_names = list(engine_names)
    prev = prev or {}
    fen = str(row["fen"])
    # Carry over annotations from other engine sets already on this row; a partial run
    # (e.g. --engines maia over a row that already has sf/played) must not drop them.
    carry = (
        "maia",
        "lc0",
        "sf",
        "played",
        *(sf_multipv_key(d) for d in SF_MULTIPV_DEPTHS),
    )
    out: dict[str, object] = {k: prev[k] for k in carry if k in prev}
    to_grade: list[str] = []

    if "maia" in engine_names:
        maia = cast(
            dict,
            prev.get("maia")
            or {"model": MAIA_MODEL, "elo": MAIA_ELO, "moves": maia_moves(fen)},
        )
        out["maia"] = maia
        to_grade += [str(m["uci"]) for m in maia["moves"]]
    if "lc0" in engine_names:
        lc0 = cast(
            dict, prev.get("lc0") or {"model": LC0_LABEL, "moves": lc0_moves(fen)}
        )
        out["lc0"] = lc0
        to_grade += [str(m["uci"]) for m in lc0["moves"]]

    for depth in SF_MULTIPV_DEPTHS:
        key = sf_multipv_key(depth)
        if key in engine_names:
            block = cast(
                dict,
                prev.get(key)
                or {
                    "model": f"Stockfish d{depth}",
                    "depth": depth,
                    "moves": sf_multipv_moves(fen, depth),
                },
            )
            out[key] = block
            to_grade += [str(m["uci"]) for m in block["moves"]]

    if "sf" in engine_names:
        sf = cast(dict, prev.get("sf") or sf_position(fen))
        to_grade += [str(t["uci"]) for t in sf["top"]]
        played_uci = str(row["move_played_uci"]) if row.get("move_played_uci") else None
        if played_uci:
            to_grade.append(played_uci)
        out["sf"] = sf
        out["played"] = prev.get("played") or {
            "uci": played_uci,
            "san": row.get("move_played_san"),
            "elo": _mover_elo(row),
        }

    # Grade every collected move into the sf column, even on a partial backfill (e.g.
    # --engines maia over a row that already has sf): the sf block above may be skipped,
    # but the newly generated maia/lc0 moves must still be graded so they don't stay
    # missing from the single-source column. Needs an sf column (from prev or just built).
    sf_out = cast("dict | None", out.get("sf"))
    if sf_out is not None and to_grade:
        sf_out["moves"] = ensure_graded(
            fen, dict(cast(dict, sf_out.get("moves") or {})), to_grade
        )

    return out


def _complete(prev: dict | None, engine_names: list[str]) -> bool:
    """True if `prev` already has every field this engine set would produce."""
    if prev is None:
        return False
    if any(e not in prev for e in engine_names):
        return False
    return "sf" not in engine_names or "played" in prev


def _load_sidecar(path: Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                rows[r["position_id"]] = r
    return rows


@contextlib.contextmanager
def _sidecar_lock(sidecar: Path) -> Iterator[None]:
    """Hold an exclusive lock on a dataset's sidecar for a read-modify-write.

    Every writer of `engines.jsonl` (this CLI's annotate pass and each run's end-of-run
    grading) rewrites the whole file from a snapshot it read earlier. Without the lock the
    later writer's snapshot predates the earlier writer's rename, so its own rename silently
    drops the other's work — and both would race on the same temp filename.

    Both writers hold this across their engine pass, so an annotate run (potentially hours)
    blocks a concurrent run's grading step for its duration. That is deliberate: results
    are already written and flushed by then, so waiting is recoverable where a lost grade
    column is not.
    """
    lock_path = sidecar.parent / (SIDECAR_NAME + ".lock")
    with lock_path.open("w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def annotate_dataset(
    name: str, engine_names: Iterable[str], *, limit: int | None, force: bool
) -> int:
    """Upsert `engines.jsonl` for one dataset. Rows already carrying every requested
    field are reused untouched (never recomputed / overwritten); only missing pieces are
    computed. Written atomically via a temp file that also resumes a crashed run."""
    engine_names = list(engine_names)
    dataset_dir = config.POSITIONS_DIR / name
    if not dataset_dir.is_dir():
        raise ValueError(f"unknown dataset: {name}")
    sidecar = dataset_dir / SIDECAR_NAME
    # Fixed temp name (not pid-suffixed like ensure_dataset_graded's): it doubles as the
    # crash-resume file read back below, so it has to be findable by the next invocation.
    tmp = sidecar.parent / (SIDECAR_NAME + ".tmp")

    sidecar.parent.mkdir(parents=True, exist_ok=True)
    with _sidecar_lock(sidecar):
        existing: dict[str, dict] = {}
        if not force:
            existing = _load_sidecar(sidecar)
            existing.update(
                _load_sidecar(tmp)
            )  # recover partial progress from a prior crash

        all_rows = list(prepare.read_positions(str(dataset_dir)))
        process_ids = {
            r["position_id"] for r in (all_rows if limit is None else all_rows[:limit])
        }
        reused = sum(
            1
            for r in all_rows
            if _complete(existing.get(r["position_id"]), engine_names)
        )
        print(f"[{name}] {len(all_rows)} positions, {reused} already complete")

        computed = 0
        with tmp.open("w") as out:
            for row in all_rows:
                pid = row["position_id"]
                prev = existing.get(pid)
                if pid in process_ids and not _complete(prev, engine_names):
                    out_row = {
                        "position_id": pid,
                        "fen": row["fen"],
                        **annotate_position(row, engine_names, prev=prev),
                    }
                    computed += 1
                    if computed % 25 == 0:
                        print(f"  [{name}] computed {computed}")
                elif prev is not None:
                    out_row = prev
                else:
                    continue  # outside the --limit window and not previously computed
                out.write(json.dumps(out_row) + "\n")
                out.flush()
        tmp.replace(sidecar)
    print(f"  [{name}] {computed} computed/updated, {reused} reused")
    return computed


def ensure_dataset_graded(name: str, fen_to_ucis: dict[str, Iterable[str]]) -> int:
    """Fold moves into a dataset's grade columns: for each fen, ensure its sf.moves
    column contains `ucis` (grading + storing any missing). Used by run/batch/generate/
    rescore so model-candidate moves land in the same column the tabs read — never a
    separate, independently-graded copy. Returns the number of new grades added."""
    sidecar = config.POSITIONS_DIR / name / SIDECAR_NAME
    if not sidecar.is_file():
        return 0
    with _sidecar_lock(sidecar):
        rows = [json.loads(x) for x in sidecar.read_text().splitlines() if x.strip()]
        by_fen = {r["fen"]: r for r in rows}
        added = 0
        for fen, ucis in fen_to_ucis.items():
            r = by_fen.get(fen)
            if r is None or "sf" not in r:
                continue
            column = r["sf"].setdefault("moves", {})
            before = len(column)
            ensure_graded(fen, column, ucis)
            added += len(column) - before
        if added:
            # Temp name carries the pid: a shared one would let two writers interleave into
            # the same file and rename a corrupt sidecar into place.
            tmp = sidecar.parent / f"{SIDECAR_NAME}.{os.getpid()}.tmp"
            with tmp.open("w") as out:
                for r in rows:
                    out.write(json.dumps(r) + "\n")
            tmp.replace(sidecar)
    return added


def ensure_candidate_grades(dataset: str, results: list[dict]) -> int:
    """Ensure every legal candidate move across a run's `results` is graded in the
    dataset's Stockfish column. Called by run/batch/generate/rescore after a run."""
    fen_to_ucis: dict[str, list[str]] = {}
    for r in results:
        fen = r.get("fen")
        if not fen:
            continue
        ucis = [
            c["move_uci"]
            for c in r.get("candidates", [])
            if c.get("legal") and c.get("move_uci")
        ]
        if ucis:
            fen_to_ucis.setdefault(fen, []).extend(ucis)
    return ensure_dataset_graded(dataset, cast(dict, fen_to_ucis)) if fen_to_ucis else 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--dataset", default=None, help="one dataset (default: all registered)"
    )
    parser.add_argument(
        "--engines",
        default=",".join(ALL_ENGINES),
        help=f"comma-separated subset of {ALL_ENGINES}",
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="cap positions per dataset"
    )
    parser.add_argument(
        "--force", action="store_true", help="ignore + overwrite existing sidecar"
    )
    args = parser.parse_args()

    engine_names = [e.strip() for e in args.engines.split(",") if e.strip()]
    unknown = [e for e in engine_names if e not in ALL_ENGINES]
    if unknown:
        parser.error(f"unknown engine(s): {unknown}; choose from {ALL_ENGINES}")

    if args.dataset:
        names = [args.dataset]
    elif config.REGISTRY_FILE.exists():
        names = [r["name"] for r in json.loads(config.REGISTRY_FILE.read_text())]
    else:
        names = []
    if not names:
        raise SystemExit("no datasets to annotate")

    print(f"Annotating {len(names)} dataset(s) with engines={engine_names}")
    total = 0
    try:
        for name in names:
            total += annotate_dataset(
                name, engine_names, limit=args.limit, force=args.force
            )
    finally:
        close_all()
    print(f"Done. Annotated {total} position(s) across {len(names)} dataset(s).")


if __name__ == "__main__":
    main()
