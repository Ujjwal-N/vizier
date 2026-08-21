"""Local web server for inspecting eval results, organized by dataset TYPE.

The viewer consolidates everything into two deduped collections — all puzzle positions
and all game positions — rather than per-run. Each collection is built once at startup:

  - base rows come from the registered datasets of that type (deduped by FEN),
  - the precomputed engine annotation (maia/lc0 policy, the sf10/sf5/sf3 rankings, and the
    `sf` block, whose `moves`
    grade column {uci: {cp, mate}} is the single source of truth for every move's eval)
    is attached inline from the `engines.py` sidecars, keyed by FEN,
  - every model run on those datasets contributes its per-position generation (newest run
    per name wins), gathered under `generations` keyed by `config.run_label` — the model
    alias, plus `+tool` where the run gave the model engines to call, since that is a
    different experiment on the same model and both arms have to be visible at once,
  - objective metrics (puzzle solve rate + Glicko-2 rating; average centipawn loss + legal
    rate) and the per-model outcome flags the browse filters key off are precomputed.

The JSON API:
  - GET /                         -> static/index.html
  - GET /static/<file>           -> a static asset
  - GET /api/sources             -> {puzzle_datasets, position_datasets, n_puzzles,
                                      n_positions, prompt_template}
  - GET /api/metrics?type=<t>    -> per-model metrics table for puzzles|positions
  - GET /api/positions?type=<t>  -> the deduped rows (with generations + engine blocks)
  - GET /api/playout?fen=<fen>   -> the position's quiet line, computed per request
  - GET /api/analysis            -> the analysis board's models, and what Explain runs
  - POST /api/analysis/import    -> {text} -> a pasted FEN or PGN as a move tree
  - GET /api/analysis/eval?fen=<fen> -> Stockfish's top lines for one position
  - POST /api/analysis/explain   -> {fen, model} -> one model answer, streamed (see below)

`/api/playout`, `/api/analysis/eval` and `explain` all drive the engines live. Everything
else is built once at startup and served from memory.

The analysis board is a board and nothing more: no dataset, no run, no grading — you paste
a FEN or a PGN, walk it (variations and all), and read Stockfish beside it. Its move tree
lives in the browser; this side only parses the paste, evaluates a position, and answers
the Explain button.

That button is the exception to "the viewer only reads": `/api/analysis/explain` calls the
Gemini API with the current prompt and the current tools, on whatever position is on the
board. It runs the tool arm at the workers' own thinking budget and offers no dial for
either — the answer is meant to be the harness's answer for this position, not a variant of
it (see EXPLAIN_MODE). It answers as an NDJSON stream, a line per event, because the ~40 s a
tool position takes is a dozen round-trips and watching them is better than a spinner. The
prompt is composed here (prompt.playout_prompt) rather than sent
from the browser, because it depends on how the position reads, and the exact text is
returned alongside the answer so what is reviewed is never a reconstruction. Nothing is
graded and nothing is written to disk.

Usage: uv run viewer.py [--port P]
"""

import argparse
import io
import json
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import cast
from urllib.parse import parse_qs, quote, urlparse

import chess
import chess.pgn

import config
import engines
import inference
import metrics
import playout
import prompt
import registry

_STATIC_DIR = (config.PROJECT_ROOT / "static").resolve()

# Precomputed engine annotations (engines.py sidecars), keyed by FEN. Engine output is a
# pure function of the position, so one FEN map serves every dataset.
_store: dict[str, dict[str, object]] = {}

# The two consolidated collections and their metrics, built once in main().
_collections: dict[str, list[dict[str, object]]] = {}
_metrics: dict[str, dict[str, object]] = {}

_DEFAULT_RD = 60.0  # fallback puzzle rating deviation when a puzzle lacks one

# Reference human strength for the estimated human puzzle-solve rate: the (approximate)
# average Lichess puzzle rating (median ~1410; ~1500 commonly cited as the average). A
# solver at this Elo has P(solve) = expected score vs each puzzle's rating; edit to taste.
_HUMAN_PUZZLE_RATING = 1500.0

# Display labels for the non-LLM models; shared by the metrics tables and the per-row
# outcome flags so a clicked metric maps straight to its subset by name.
_LBL = {
    "human": "human (played)",
    "maia": engines.MAIA_MODEL,
    "lc0": "lc0 BT4",
    "stockfish": "Stockfish",
    "sf10": "Stockfish d10",
    "sf5": "Stockfish d5",
    "sf3": "Stockfish d3",
}


def _read_json(path: Path) -> dict[str, object] | None:
    """Parse a single JSON file, returning None if it's missing or torn — a run killed
    mid-write can leave a partial summary.json, and one bad file must not abort the whole
    viewer at startup; callers skip that run instead."""
    try:
        return json.loads(path.read_text())
    except OSError, json.JSONDecodeError:
        return None


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    """Parse a .jsonl file, skipping blank/torn lines (a sidecar may be mid-write)."""
    rows: list[dict[str, object]] = []
    if not path.is_file():
        return rows
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _load_store() -> int:
    """Load precomputed dataset annotations into the FEN->annotation map. Each row is
    {fen, maia, lc0, sf, sf10, sf5, sf3, played}; evals live in sf.moves (the grade column)."""
    _store.clear()
    if config.POSITIONS_DIR.exists():
        for sidecar in config.POSITIONS_DIR.glob(f"*/{engines.SIDECAR_NAME}"):
            for row in _read_jsonl(sidecar):
                _store.setdefault(str(row["fen"]), row)
    return len(_store)


def _with_lichess(tree: dict[str, object]) -> dict[str, object]:
    """Attach the analysis-board link and the pasteable PGN. Presentation, so it happens
    here rather than inside `play_tree` — nothing that writes a sidecar wants these."""
    if tree.get("n_plies"):
        tree["lichess_url"] = playout.lichess_url(tree)
        tree["lichess_pgn"] = playout.lichess_pgn(tree)
    return tree


# --- the Explain button ------------------------------------------------------
# Loaded engines, kept between requests: a genai.Client sets up a connection pool, and the
# button fires one request per press. Only gemini aliases are allowed through — an mlx alias
# would pull a multi-GB local model into the viewer process on a button press.
_explain_engines: dict[str, inference.Engine] = {}
_explain_lock = threading.Lock()

EXPLAIN_MODEL = "gemini-flash"

# The button runs the tool arm and only the tool arm, at the workers' own thinking budget —
# `generate.py --mode tool --thinking <config.DEFAULT_THINKING_BUDGET>`, which is what every
# committed tool run was produced with. There is deliberately no dial for either.
#
# Both used to be selectors here, from when this page was a place to compare arms. That is
# `generate.py`'s job — it runs them over a dataset and scores the result, which is the only
# way a comparison means anything. What is wanted from a button on a board is the answer the
# harness would give for this position, and a dial that can silently make it a different
# answer is the one thing that stops it being that.
EXPLAIN_MODE = "tool"


def _explain_engine(alias: str) -> inference.Engine:
    """The loaded engine for an alias, built the way a worker builds one.

    Same thinking budget and same position-wide token ceiling as `generate.py`, because the
    point of the button is that the answer is the harness's answer. Cached per alias: the
    thinking settings are fixed, so there is nothing else for the key to carry."""
    with _explain_lock:
        if alias not in _explain_engines:
            engine = inference.load_engine(
                alias, thinking_budget=config.DEFAULT_THINKING_BUDGET
            )
            engine.max_tokens_per_position = config.MAX_TOKENS_PER_POSITION  # type: ignore[attr-defined]
            _explain_engines[alias] = engine
        return _explain_engines[alias]


def _explain_models() -> list[str]:
    """The aliases the Explain button will run: the API-backed ones."""
    return sorted(a for a, s in config.MODELS.items() if s["provider"] == "gemini")


def _validate_fen(fen: str) -> None:
    """Raise ValueError unless `fen` is a position Stockfish can safely be given.

    Parsing is not enough. A FEN can be syntactically perfect and describe a position that
    cannot occur — the side not to move already in check, two kings of a colour — and
    Stockfish does not reject those, it *crashes*, taking the shared engine process down with
    it and failing every request after. python-chess's `is_valid` catches the whole family,
    so the check happens here, before anything reaches the engine. Only relevant since the
    analysis board began accepting pasted positions; a dataset FEN came from a real game."""
    board = chess.Board(fen)  # ValueError on unparseable
    if not board.is_valid():
        raise ValueError(f"not a legal position ({board.status()!r})")


# --- pasted FEN / PGN --------------------------------------------------------
# What the analysis board is handed, turned into the tree it walks. A *tree*, not a move
# list, because a PGN's variations are half the reason to open one — python-chess keeps them
# (`node.variations`, mainline first) and dropping them here would make the board's own
# branching the only branching it can show.
#
# Depth caps and the like are not this side's business: the browser owns the tree once it has
# it. The two things that are — that Stockfish is never handed a position that crashes it,
# and that a 40 MB paste is not parsed — are enforced here and only here.
_MAX_IMPORT_BYTES = 4_000_000

# Headers worth showing above the board. The full set is noise (every PGN carries seven tags,
# most of them "?"), and the file is not being catalogued here — it is being read.
_PGN_HEADERS = ("Event", "Site", "Date", "Round", "White", "Black", "Result", "WhiteElo",
                "BlackElo", "Opening", "TimeControl")


def _move_tree(game: chess.pgn.Game) -> list[dict[str, object]]:
    """A parsed game's variations as nested {san, uci, fen, number, white, comment, children}.

    Iterative rather than recursive: nesting depth here is the *game's* length, and a
    correspondence game or a deeply annotated study would recurse past the interpreter's limit
    and answer a paste with a 500. Each node carries the fen after its move, so the browser
    can jump to any node without replaying to it, and the move number of the move itself,
    which is the position *before* — the one thing the child's fen no longer knows."""
    children: list[dict[str, object]] = []
    # Each frame is a parsed node, the board after it, and the list its children belong in.
    stack: list[tuple[chess.pgn.GameNode, chess.Board, list[dict[str, object]]]] = [
        (game, game.board(), children)
    ]
    while stack:
        node, board, out = stack.pop()
        for child in node.variations:
            move = child.move
            if move is None or move not in board.legal_moves:
                continue  # a torn PGN loses its tail, not the whole paste
            after = board.copy(stack=False)
            entry: dict[str, object] = {
                "san": board.san(move),
                "uci": move.uci(),
                "number": board.fullmove_number,
                "white": board.turn == chess.WHITE,
                "comment": child.comment.strip(),
                "nags": sorted(child.nags),
                "children": [],
            }
            after.push(move)
            entry["fen"] = after.fen()
            out.append(entry)
            stack.append((child, after, cast(list, entry["children"])))
    return children


def _import_game(text: str) -> dict[str, object]:
    """A pasted FEN or PGN as {fen, headers, moves} — the root position and its move tree.

    A FEN first, because `read_game` accepts one as a headerless game with no moves and would
    swallow the "is this even a game?" question along with it. Anything that is neither parses
    as a game with no moves and no setup, which is what the ValueError reports."""
    text = text.strip()
    if not text:
        raise ValueError("nothing to import")
    try:
        board = chess.Board(text)
    except ValueError:
        pass
    else:
        _validate_fen(board.fen())
        return {"fen": board.fen(), "headers": {}, "moves": []}
    game = chess.pgn.read_game(io.StringIO(text))
    if game is None:
        raise ValueError("not a FEN or a PGN")
    try:
        board = game.board()
    except ValueError as e:
        raise ValueError(f"unplayable PGN setup: {e}") from e
    moves = _move_tree(game)
    if not moves and "FEN" not in game.headers:
        raise ValueError("not a FEN or a PGN")
    _validate_fen(board.fen())
    return {
        "fen": board.fen(),
        # An unreadable move does not fail the paste — python-chess stops that line and
        # returns what it had, which is usually most of a game and worth reading. But it
        # stops *silently*, and a game that ends twelve moves early looks like a game that
        # ended, so what it could not read is reported alongside what it could.
        "errors": [str(e) for e in game.errors],
        # A PGN's seven-tag roster is mandatory, so an unknown value is written rather than
        # omitted — "?" for a name, "????.??.??" for a date. Those are absences, and showing
        # them above the board would be showing nothing in a way that looks like something.
        "headers": {
            k: v
            for k in _PGN_HEADERS
            if (v := game.headers.get(k, "").strip()) and v.strip("?.-*")
        },
        "moves": moves,
    }


def _attach_engines(row: dict[str, object]) -> dict[str, object]:
    """Attach a row's precomputed engine annotation (maia/lc0/sf/sf10/sf5/sf3/played) from the
    store, keyed by fen. Every dataset is annotated at creation, so the blocks exist; a fen
    missing from the store just gets empty blocks."""
    ann = cast(dict, _store.get(str(row.get("fen", "")), {}))
    row["maia"] = ann.get(
        "maia", {"model": engines.MAIA_MODEL, "elo": engines.MAIA_ELO, "moves": []}
    )
    row["lc0"] = ann.get("lc0", {"model": engines.LC0_LABEL, "moves": []})
    for depth in engines.SF_MULTIPV_DEPTHS:
        key = engines.sf_multipv_key(depth)
        row[key] = ann.get(key, {"model": f"Stockfish d{depth}", "moves": []})
    row["sf"] = ann.get("sf", {})
    row["played"] = ann.get("played", {})
    return row


_CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
}


def _model_alias(summary: dict[str, object]) -> str:
    """What to call a run: its model alias, plus its arm when that differs.

    The arm is part of the name because generations are keyed by it and the newest run of a
    given name wins — so without it a tool run and a baseline run of the same model on the
    same dataset cannot both be displayed (see config.run_label). Older runs carry no
    playout_mode and keep the bare alias."""
    model = summary.get("model")
    mode = summary.get("playout_mode")
    if model in config.MODELS:
        return config.run_label(str(model), mode)
    for alias, spec in config.MODELS.items():
        if spec["model_id"] == model:
            return config.run_label(alias, mode)
    return config.run_label(str(model), mode) if model else "?"


def _runs_by_dataset() -> dict[str, list[Path]]:
    """dataset name -> its run dirs, newest first (a run's dataset is in its summary)."""
    out: dict[str, list[Path]] = {}
    if not config.DATA_ROOT.exists():
        return out
    for d in sorted(config.DATA_ROOT.iterdir(), reverse=True):
        summary = d / "summary.json"
        if (d / "results.jsonl").is_file() and summary.is_file():
            meta = _read_json(summary)
            if meta is None:
                continue
            ds = str(meta.get("dataset", "?"))
            out.setdefault(ds, []).append(d)
    return out


def _lichess_line_url(fen: str, solution: list[str]) -> str | None:
    """A Lichess analysis URL that opens `fen` with the whole solution line loaded, so
    the moves are steppable on the board. The /analysis/pgn route needs SAN (it silently
    ignores UCI), so convert the UCI solution to SAN here. None if the line doesn't parse."""
    try:
        board = chess.Board(fen)
        sans: list[str] = []
        for uci in solution:
            move = chess.Move.from_uci(str(uci))
            if move not in board.legal_moves:
                return None
            sans.append(board.san(move))
            board.push(move)
    except ValueError:
        return None
    if not sans:
        return None
    movetext = " ".join(
        f"{i // 2 + 1}. {s}" if i % 2 == 0 else s for i, s in enumerate(sans)
    )
    pgn = f'[FEN "{fen}"]\n[SetUp "1"]\n\n{movetext}'
    return "https://lichess.org/analysis/pgn/" + quote(pgn)


def _consolidate(names: list[str], *, is_puzzles: bool) -> list[dict[str, object]]:
    """Dedup positions across `names` by FEN, attach engine blocks + puzzle meta, gather
    every model's per-position generation, and precompute the filter flags."""
    runs_by_ds = _runs_by_dataset()
    out: dict[str, dict[str, object]] = {}

    for name in names:
        puzzle_meta = registry.puzzle_meta(name) if is_puzzles else {}
        for prow in registry.iter_dataset(name):
            fen = str(prow["fen"])
            if fen not in out:
                base: dict[str, object] = {
                    "position_id": prow["position_id"],
                    "fen": fen,
                    "side_to_move": prow["side_to_move"],
                    "move_played_uci": prow["move_played_uci"],
                    "move_played_san": prow["move_played_san"],
                    "white_elo": prow["white_elo"],
                    "black_elo": prow["black_elo"],
                    "datasets": [name],
                    "puzzle": puzzle_meta.get(str(prow["position_id"]))
                    if is_puzzles
                    else None,
                    "generations": {},
                }
                out[fen] = _attach_engines(base)
            else:
                datasets = cast(list, out[fen]["datasets"])
                if name not in datasets:
                    datasets.append(name)
                if is_puzzles and not out[fen].get("puzzle"):
                    out[fen]["puzzle"] = puzzle_meta.get(str(prow["position_id"]))

        for run_dir in runs_by_ds.get(name, []):  # newest first
            summary = _read_json(run_dir / "summary.json")
            if summary is None:
                continue
            alias = _model_alias(summary)
            for res in _read_jsonl(run_dir / "results.jsonl"):
                fen = str(res.get("fen", ""))
                row = out.get(fen)
                if row is None:
                    continue
                gens = cast(dict, row["generations"])
                if alias in gens:  # a newer run already claimed this model
                    continue
                gens[alias] = {
                    "run": run_dir.name,
                    "prompt_style": config.as_prompt_style(summary.get("prompt_style")),
                    "playout_mode": summary.get("playout_mode"),
                    "model_raw": res.get("model_raw", ""),
                    "candidates": res.get("candidates") or [],
                    "n_candidates": res.get("n_candidates", 0),
                    "n_legal_candidates": res.get("n_legal_candidates", 0),
                    "played_move_matched": res.get("played_move_matched", False),
                    "position_analysis": res.get("position_analysis", ""),
                    "ideas": res.get("ideas") or [],
                    "meta": res.get("meta") or {},
                    # Only for the arms whose prompt is composed per position. Every baseline
                    # run's prompt is the one template with the FEN in it, and carrying ~1.5 KB
                    # of it per generation would grow this payload by megabytes to hand back
                    # text the sources tab already shows once.
                    **(
                        {"prompt": res.get("prompt", "")}
                        if summary.get("playout_mode")
                        else {}
                    ),
                }

    for row in out.values():
        _flag_row(row)
        _attach_outcomes(row, is_puzzles=is_puzzles)
        if is_puzzles:
            pz = cast("dict | None", row.get("puzzle"))
            solution = cast(list, pz.get("solution")) if pz else None
            if solution:
                row["lichess_line_url"] = _lichess_line_url(str(row["fen"]), solution)
    return list(out.values())


def _flag_row(row: dict[str, object]) -> None:
    """Annotate each candidate with is_mistake: an illegal move counts as a mistake, as do
    legal moves that shed >= a mistake's worth of win% vs Stockfish's best. Downstream
    outcomes/metrics read this flag rather than recomputing it."""
    fen = str(row["fen"])
    sf = cast(dict, row["sf"])
    for gen in cast(dict, row["generations"]).values():
        for cand in gen["candidates"]:
            uci = cand.get("move_uci")
            legal = bool(cand.get("legal") and uci)
            cand["is_mistake"] = (not legal) or metrics.candidate_is_mistake(
                fen, sf, str(uci)
            )


def _engine_firsts(
    row: dict[str, object], *, is_puzzles: bool
) -> list[tuple[str, str, str | None]]:
    """Each non-LLM model's first move for a row: (display label, kind, first-move uci).
    Puzzles are scored against Stockfish; positions against the human's played move; both
    include maia and lc0. Defined once so the outcome/metric builders don't re-list them."""
    maia = ("maia", metrics.engine_first_uci(cast(dict, row["maia"])))
    lc0 = ("lc0", metrics.engine_first_uci(cast(dict, row["lc0"])))
    shallow_sf = [
        (
            engines.sf_multipv_key(d),
            metrics.engine_first_uci(cast(dict, row[engines.sf_multipv_key(d)])),
        )
        for d in engines.SF_MULTIPV_DEPTHS
    ]
    if is_puzzles:
        specs = [
            maia,
            ("stockfish", metrics.sf_first_uci(cast(dict, row["sf"]))),
            lc0,
            *shallow_sf,
        ]
    else:
        played = cast(dict, row["played"]).get("uci")
        specs = [("human", str(played) if played else None), maia, lc0, *shallow_sf]
    return [(_LBL[kind], kind, uci) for kind, uci in specs]


def _attach_outcomes(row: dict[str, object], *, is_puzzles: bool) -> None:
    """Per-model outcome flags keyed by the same display name the metrics tables use, so a
    clicked metric number becomes a browse filter: solved (puzzles); legal/mistake first
    move (positions). Only models that attempted the position appear."""
    fen = str(row["fen"])
    sf = cast(dict, row["sf"])
    outcomes: dict[str, dict[str, bool]] = {}

    if is_puzzles:
        sol = str(row["move_played_uci"])
        for name, _, first in _engine_firsts(row, is_puzzles=True):
            outcomes[name] = {"solved": metrics.solved(first, sol, sf)}
        for alias, gen in cast(dict, row["generations"]).items():
            first = metrics.llm_first_uci(gen["candidates"])
            outcomes[alias] = {"solved": metrics.solved(first, sol, sf)}
    else:
        for name, _, first in _engine_firsts(row, is_puzzles=False):
            outcomes[name] = {
                "legal": first is not None,
                "mistake": bool(first and metrics.candidate_is_mistake(fen, sf, first)),
            }
        for alias, gen in cast(dict, row["generations"]).items():
            cands = gen["candidates"]
            top = cands[0] if cands else None
            outcomes[alias] = {
                "legal": bool(top and top.get("legal") and top.get("move_uci")),
                # first-move + any-candidate mistake: reuse the flag _flag_row stored on the
                # candidates (an illegal move already counts as a mistake there)
                "mistake": top is None or bool(top.get("is_mistake")),
                "any_mistake": any(c.get("is_mistake") for c in cands),
            }

    row["outcomes"] = outcomes


def _mean(xs: list[int]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _spend(rows: list[dict[str, object]], alias: str) -> "dict[str, object] | None":
    """What one model's answers cost, at `config.PRICE_PER_MTOK`, per position.

    Summed from each row's stored `meta` rather than from a run's `usage` block, for the same
    reason every other number here is: the viewer shows the newest run per name, and the rows
    on screen are what the figure has to describe.

    None when no row carries an input count — the mlx models are local and free, and the oldest
    gemini rows predate the field. A `$0.00` would read as a measurement rather than an absence,
    and the two are worth telling apart when the question is what a run costs.

    Priced per position rather than in total because the totals are not comparable: a model
    that answered 800 positions and one that answered 20 are both in this table.
    """
    sent = cached = generated = 0
    counted = 0
    for row in rows:
        gen = cast(dict, row["generations"]).get(alias)
        meta = (gen or {}).get("meta") or {}
        if not meta.get("input_tokens"):
            continue
        counted += 1
        sent += int(meta.get("input_tokens") or 0)
        cached += int(meta.get("cached_tokens") or 0)
        generated += int(meta.get("generated_tokens") or 0) or (
            int(meta.get("thinking_tokens") or 0) + int(meta.get("output_tokens") or 0))
    if not counted:
        return None
    price = config.PRICE_PER_MTOK
    cost = ((sent - cached) * price["input"] + cached * price["cached"]
            + generated * price["output"]) / 1_000_000
    return {
        "n": counted,
        "usd_per_position": round(cost / counted, 4),
        "usd_per_1000": round(cost / counted * 1000, 2),
        "input_per_position": round(sent / counted),
        "generated_per_position": round(generated / counted),
        "cached_pct": round(100 * cached / sent, 1) if sent else 0.0,
    }


def _puzzle_metrics(rows: list[dict[str, object]]) -> dict[str, object]:
    """Per-model first-move solve rate + Glicko-2 puzzle rating.

    Rows without puzzle rating metadata are skipped. Engines are scored on every rated
    puzzle; each LLM only on the puzzles it has a generation for.
    """
    rated = [
        r
        for r in rows
        if r.get("puzzle") and cast(dict, r["puzzle"]).get("rating") is not None
    ]
    aliases = sorted({a for r in rows for a in cast(dict, r["generations"])})
    models: list[dict[str, object]] = []

    def score(
        outcomes: list[tuple[bool, float, float]],
    ) -> tuple[int, int, float | None]:
        n = len(outcomes)
        n_solved = sum(1 for won, _, _ in outcomes if won)
        return n, n_solved, metrics.puzzle_rating(outcomes)

    def opp(row: dict[str, object]) -> tuple[float, float]:
        pz = cast(dict, row["puzzle"])
        return float(pz["rating"]), float(pz.get("rating_deviation") or _DEFAULT_RD)

    def add(name: str, kind: str, outcomes: list[tuple[bool, float, float]],
            spend: "dict[str, object] | None" = None) -> None:
        n, n_solved, rating = score(outcomes)
        models.append(
            {
                "name": name,
                "kind": kind,
                "n": n,
                "n_solved": n_solved,
                "solve_rate": round(n_solved / n, 4) if n else 0.0,
                "rating": rating,
                "spend": spend,
            }
        )

    for alias in aliases:
        outcomes: list[tuple[bool, float, float]] = []
        for row in rated:
            gen = cast(dict, row["generations"]).get(alias)
            if gen is None:
                continue
            first = metrics.llm_first_uci(gen["candidates"])
            sf = cast(dict, row["sf"])
            outcomes.append(
                (metrics.solved(first, str(row["move_played_uci"]), sf), *opp(row))
            )
        add(alias, "llm", outcomes, _spend(rows, alias))

    eng_outcomes: dict[str, list[tuple[bool, float, float]]] = {}
    eng_kind: dict[str, str] = {}
    for row in rated:
        sf = cast(dict, row["sf"])
        for name, kind, first in _engine_firsts(row, is_puzzles=True):
            eng_kind[name] = kind
            eng_outcomes.setdefault(name, []).append(
                (metrics.solved(first, str(row["move_played_uci"]), sf), *opp(row))
            )
    for name, outs in eng_outcomes.items():
        add(name, eng_kind[name], outs)

    # Human baseline: a reference solver at the average Lichess puzzle rating. Per puzzle,
    # P(solve) is the logistic expected score vs the puzzle's rating; report the average.
    if rated:
        probs = [
            metrics.expected_score(
                _HUMAN_PUZZLE_RATING, float(cast(dict, r["puzzle"])["rating"])
            )
            for r in rated
        ]
        models.append(
            {
                "name": "human (est.)",
                "kind": "human",
                "est": True,  # a derived reference, not a real run — no positions to browse
                "n": len(rated),
                "n_solved": round(sum(probs)),
                "solve_rate": round(sum(probs) / len(probs), 4),
                "rating": round(_HUMAN_PUZZLE_RATING),
            }
        )

    return {"type": "puzzles", "n_positions": len(rated), "models": models}


def _position_metrics(rows: list[dict[str, object]]) -> dict[str, object]:
    """Per-model average centipawn loss (human/maia/lc0 + each LLM) and, for LLMs, the
    first-candidate legal rate. All losses are first-move-only, side-to-move POV."""
    aliases = sorted({a for r in rows for a in cast(dict, r["generations"])})
    models: list[dict[str, object]] = []

    def move_loss(row: dict[str, object], uci: str | None) -> int | None:
        if not uci:
            return None
        sf = cast(dict, row["sf"])
        return metrics.loss(str(row["fen"]), sf, (sf.get("moves") or {}).get(uci))

    # Engines/human: accumulate cp loss and (already-computed) mistakes over gradable first
    # moves. Insertion order of the first row's _engine_firsts fixes the display order.
    eng: dict[str, dict[str, object]] = {}
    for row in rows:
        oc = cast(dict, row["outcomes"])
        for name, kind, uci in _engine_firsts(row, is_puzzles=False):
            e = eng.setdefault(name, {"kind": kind, "losses": [], "mistakes": 0})
            lo = move_loss(row, uci)
            if lo is None:
                continue
            cast(list, e["losses"]).append(lo)
            e["mistakes"] = cast(int, e["mistakes"]) + bool(oc[name]["mistake"])
    for name, e in eng.items():
        losses = cast(list, e["losses"])
        models.append(
            {
                "name": name,
                "kind": e["kind"],
                "n": len(losses),
                "avg_cp_loss": round(_mean(losses), 1),
                "legal_rate": 1.0,  # engines/human are legal by construction
                "mistake_rate": round(cast(int, e["mistakes"]) / len(losses), 4)
                if losses
                else 0.0,
            }
        )

    for alias in aliases:
        losses = []
        first_mistakes = 0  # first move illegal OR a legal SF-mistake
        any_mistakes = 0
        legal_top = 0
        n_top = 0
        for row in rows:
            gen = cast(dict, row["generations"]).get(alias)
            if gen is None:
                continue
            n_top += 1
            cands = gen["candidates"]
            top = cands[0] if cands else None
            top_uci = (
                str(top["move_uci"])
                if top and top.get("legal") and top.get("move_uci")
                else None
            )
            if top_uci is not None:
                legal_top += 1
                if (lo := move_loss(row, top_uci)) is not None:
                    losses.append(lo)
            # illegal / missing first move counts as a mistake, as does a legal SF-mistake
            if top_uci is None or (top is not None and top.get("is_mistake")):
                first_mistakes += 1
            if any(c.get("is_mistake") for c in cands):
                any_mistakes += 1
        models.append(
            {
                "name": alias,
                "kind": "llm",
                "n": len(losses),
                "avg_cp_loss": round(_mean(losses), 1),
                "legal_top": legal_top,
                "n_top": n_top,
                "legal_rate": round(legal_top / n_top, 4) if n_top else 0.0,
                # first-move mistakes (illegal or SF-mistake), over all attempted positions
                "mistake_positions": first_mistakes,
                "mistake_rate": round(first_mistakes / n_top, 4) if n_top else 0.0,
                # positions where ANY candidate (not just the first) is a mistake
                "any_mistake_positions": any_mistakes,
                "any_mistake_rate": round(any_mistakes / n_top, 4) if n_top else 0.0,
                "spend": _spend(rows, alias),
            }
        )

    return {"type": "positions", "n_positions": len(rows), "models": models}


def _build() -> None:
    """Build both consolidated collections and their metrics once, at startup."""
    puzzle_names, position_names = registry.datasets_by_type()
    _collections["puzzles"] = _consolidate(puzzle_names, is_puzzles=True)
    _collections["positions"] = _consolidate(position_names, is_puzzles=False)
    _metrics["puzzles"] = _puzzle_metrics(_collections["puzzles"])
    _metrics["positions"] = _position_metrics(_collections["positions"])


def _make_handler() -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj: object) -> None:
            self._send(200, json.dumps(obj).encode(), "application/json")

        def _static(self, filename: str) -> None:
            path = (_STATIC_DIR / filename).resolve()
            if _STATIC_DIR not in path.parents or not path.is_file():
                self._send(404, b"not found", "text/plain")
                return
            ctype = _CONTENT_TYPES.get(path.suffix, "application/octet-stream")
            self._send(200, path.read_bytes(), ctype)

        def _playout(self, query: dict[str, list[str]]) -> None:
            """Play the requested position forward until it goes quiet (playout.play_tree).

            Seconds of engine work. Nothing is stored or read back, so a line always
            reflects the code that is running now.

            A missing engine binary or maia checkpoint answers 200 with an `error` field
            rather than a 5xx: this is one tab, and the rest of the viewer neither needs
            those engines nor should stop working when they are absent."""

            # Bounded because these are engine work, not display settings: `max_plies=1e9` is
            # hours of Stockfish, and `inf`/`nan` parse as floats but raise OverflowError and
            # ValueError at the int() below — one an uncaught 500, the other a "bad fen" that
            # is not what went wrong. The UI's own limits are client-side and prove nothing.
            def number(name: str, default: float, cap: float) -> float:
                try:
                    got = float(query.get(name, [""])[0])
                except ValueError:
                    return default
                if got != got or got in (float("inf"), float("-inf")):  # nan / inf
                    return default
                return min(max(got, 0.0), cap)

            fen = query.get("fen", [""])[0]
            try:
                _validate_fen(
                    fen
                )  # an illegal-but-parseable position crashes Stockfish
                self._json(
                    _with_lichess(
                        playout.play_tree(
                            fen,
                            threshold=number("threshold", playout.QUIET_WIN_GAP, 100.0),
                            choice_margin_pct=number(
                                "choice_margin", playout.CHOICE_MARGIN, 100.0
                            ),
                            branch_gap=number(
                                "branch_gap", playout.BRANCH_WIN_GAP, 100.0
                            ),
                            max_plies=int(
                                number("max_plies", playout.MAX_PLIES, 40)
                            ),
                            max_branches=int(
                                number("max_branches", playout.MAX_BRANCHES, 8)
                            ),
                        )
                    )
                )
            except ValueError as e:  # an unparseable fen is a client error, not a 500
                self._send(400, f"bad fen: {e}".encode(), "text/plain")
            except (FileNotFoundError, SystemExit) as e:
                self._json({"error": str(e)})

        def _import(self, body: dict[str, object]) -> None:
            """A pasted FEN or PGN as the board's move tree. A bad paste is a 400 carrying
            the reason: it is a typed field, and "not a FEN or a PGN" is the answer to it."""
            try:
                self._json(_import_game(str(body.get("text", ""))))
            except ValueError as e:
                self._send(400, str(e).encode(), "text/plain")

        def _analysis_eval(self, query: dict[str, list[str]]) -> None:
            """Stockfish's top lines for one position — the analysis board's engine pane.

            Recomputed per request and never stored: the board's positions are pasted, so
            there is nothing to have precomputed them against. Depth and multi-PV are clamped
            for the same reason `_playout` clamps its numbers — they are engine work, and a
            depth of 90 from a hand-edited URL is not a display setting but an hour of it."""
            fen = query.get("fen", [""])[0]

            def number(name: str, default: int, lo: int, hi: int) -> int:
                try:
                    return min(max(int(query.get(name, [""])[0]), lo), hi)
                except ValueError:
                    return default

            depth = number("depth", engines.ANALYSIS_DEPTH, 1, 24)
            multipv = number("multipv", engines.ANALYSIS_MULTIPV, 1, 5)
            try:
                _validate_fen(fen)  # an illegal-but-parseable position crashes Stockfish
                got = engines.sf_analysis(fen, depth=depth, multipv=multipv)
            except ValueError as e:
                self._send(400, f"bad fen: {e}".encode(), "text/plain")
                return
            except (FileNotFoundError, SystemExit) as e:
                self._json({"error": str(e)})
                return
            # The eval bar reads a win chance, not centipawns, and it is this side's curve
            # (metrics.win_percent, via playout) rather than a second one written in JS —
            # two curves over the same eval would disagree in the middle of the board.
            got["win"] = playout.search_win(got["eval"])
            for line in cast(list, got["lines"]):
                line["win"] = playout.search_win(line["eval"])
            self._json(got)

        def _open_stream(self) -> None:
            """Begin an NDJSON stream: one JSON object per line, flushed as it is produced.

            No Content-Length, so the body runs to connection close — which is what the
            server's HTTP/1.0 gives us without hand-rolling chunked encoding, and is all a
            `fetch` reader needs. `X-Accel-Buffering` is for the proxy nobody is running yet;
            it costs a header and saves finding out the hard way."""
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()

        def _event(self, obj: dict[str, object]) -> None:
            """One line of the stream. Flushed immediately: buffering a progress event until
            the response ends is the same as not sending it."""
            self.wfile.write(json.dumps(obj).encode() + b"\n")
            self.wfile.flush()

        def _explain(self, body: dict[str, object]) -> None:
            """One position through one model, on a prompt composed from that position.

            Streamed rather than returned, because a tool position is a dozen sequential
            round-trips over ~40 s and the rounds are the interesting part of the wait. The
            events are `start` (the prompt and the line, ready before the model is even
            called), `round` (each completed tool round, cumulative), then exactly one of
            `done` or `error`.

            The prompt is built here rather than sent from the browser: it depends on facts
            only this side has, and `prompt_sent` is then the authoritative record of what
            the model was given rather than a reconstruction that could disagree with it.

            The arm and the thinking budget are not read from the body at all — see
            EXPLAIN_MODE. The model is, because which model answers is the question a person
            standing at a board actually has."""
            fen = str(body.get("fen", ""))
            alias = str(body.get("model") or EXPLAIN_MODEL)
            spec = config.MODELS.get(alias)
            if spec is None or spec["provider"] != "gemini":
                self._json({"error": f"{alias!r} is not an API-backed model alias"})
                return
            try:
                # Seconds of engine work against the ~40 s the model then spends.
                _validate_fen(fen)
                got = playout.bundle(fen)
            except ValueError as e:
                self._send(400, f"bad fen: {e}".encode(), "text/plain")
                return
            except (FileNotFoundError, SystemExit) as e:
                self._json({"error": str(e)})
                return
            except Exception as e:  # noqa: BLE001 - an engine fault is one card, not the run
                self._json({"error": f"{type(e).__name__}: {e}"})
                return
            moves_text = str(cast(dict, got["moves"])["text"])
            text = str(got["line"])
            reading = cast(dict, got["character"])
            sent = prompt.playout_prompt(fen, reading)
            tree = cast(dict, got["tree"])
            second_tree = cast("dict | None", got["second_tree"])
            second = cast("dict | None", cast(dict, got["moves"])["second"])
            line = {
                "pgn": text,
                "rows": playout.rows(tree),
                "lichess_url": playout.lichess_url(tree)
                if tree.get("n_plies")
                else None,
                "lichess_pgn": playout.lichess_pgn(tree)
                if tree.get("n_plies")
                else None,
                "second_rows": playout.rows(second_tree) if second_tree else None,
                "second_san": second["san"] if second else None,
                "second_lichess_url": (
                    playout.lichess_url(second_tree)
                    if second_tree and second_tree.get("n_plies")
                    else None
                ),
                # The alternative's line as a graftable PGN, not just a link out. Both moves
                # are named to the model and both lines are handed to it, so both have to
                # reach the board it is read against — the second one arrives as a sibling of
                # the first move, which is what it is.
                "second_lichess_pgn": (
                    playout.lichess_pgn(second_tree)
                    if second_tree and second_tree.get("n_plies")
                    else None
                ),
                "second_n_plies": second_tree.get("n_plies") if second_tree else None,
                "second_stopped": second_tree.get("stopped") if second_tree else None,
                "n_plies": tree.get("n_plies"),
                "stopped": tree.get("stopped"),
                "best_moves": moves_text,
            }
            tools = prompt.playout_tools(
                fen, moves_text, text, playout.line_moves(tree, second_tree)
            )
            started = time.perf_counter()
            # Everything the page can show before the model has said anything — the line, the
            # reading, the exact prompt. It is ~1.5 s of engine work against the model's ~40 s,
            # so sending it now is most of the wait spent looking at something.
            self._open_stream()
            self._event(
                {
                    "event": "start",
                    "fen": fen,
                    "prompt_sent": sent,
                    "playout": line,
                    "character": reading,
                }
            )

            def round_done(n: int, got: dict[str, object]) -> None:
                # The round's prose as well as its calls: what is worth watching during a
                # 40-second wait is the model working the position out, not a list of tool
                # names. `thoughts` is its reasoning for that round, `text` anything it wrote
                # in the open.
                self._event(
                    {
                        "event": "round",
                        "n": n,
                        "secs": round(time.perf_counter() - started, 1),
                        **got,
                    }
                )

            try:
                gen = _explain_engine(alias).generate(
                    [{"role": "user", "content": sent}], tools, on_round=round_done
                )
            except Exception as e:  # noqa: BLE001 - a rate limit or a bad key is one answer
                self._event({"event": "error", "error": f"{type(e).__name__}: {e}"})
                return
            self._event(
                {
                    "event": "done",
                    "text": gen["text"],
                    "meta": gen["meta"],
                    "secs": round(time.perf_counter() - started, 1),
                }
            )

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            route = {
                "/api/analysis/import": self._import,
                "/api/analysis/explain": self._explain,
            }.get(path)
            if route is None:
                self._send(404, b"not found", "text/plain")
                return
            length = int(self.headers.get("Content-Length") or 0)
            # A pasted PGN is the only body that is ever large, and there is a size past
            # which it is not a game but a mistake. Refused before the read, so a bad
            # Content-Length cannot make the server buffer it.
            if length > _MAX_IMPORT_BYTES:
                self._send(413, b"too large", "text/plain")
                return
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                self._send(400, b"bad json", "text/plain")
                return
            route(body if isinstance(body, dict) else {})

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            query = parse_qs(parsed.query)
            kind = query.get("type", [""])[0]
            if parsed.path == "/":
                self._static("index.html")
            elif parsed.path.startswith("/static/"):
                self._static(parsed.path[len("/static/") :])
            elif parsed.path == "/api/sources":
                puzzle_names, position_names = registry.datasets_by_type()
                self._json(
                    {
                        "puzzle_datasets": puzzle_names,
                        "position_datasets": position_names,
                        "n_puzzles": len(_collections.get("puzzles", [])),
                        "n_positions": len(_collections.get("positions", [])),
                        "prompt_template": prompt.template(),
                        # Sent rather than written into the page, so the trace lists the
                        # tools that exist now. Naming them in a third place would be a
                        # third place to forget when one is renamed. `required_tools` is the
                        # subset the trace shows a row for whether or not it was called —
                        # the checking tools are optional and repeatable, so for them the
                        # calls are the record and an absence is not a fault.
                        "tool_names": prompt.tool_names(),
                        "required_tools": list(prompt.ENGINE_TOOLS),
                    }
                )
            elif parsed.path == "/api/playout":
                self._playout(query)
            elif parsed.path == "/api/analysis":
                self._json(
                    {
                        "models": _explain_models(),
                        "default_model": EXPLAIN_MODEL,
                        # Reported so the page can *say* what the button runs, not so it can
                        # change it: there is no route that accepts either back.
                        "mode": EXPLAIN_MODE,
                        "thinking_budget": config.DEFAULT_THINKING_BUDGET,
                        "depth": engines.ANALYSIS_DEPTH,
                        "multipv": engines.ANALYSIS_MULTIPV,
                    }
                )
            elif parsed.path == "/api/analysis/eval":
                self._analysis_eval(query)
            elif parsed.path == "/api/metrics":
                if kind not in _metrics:
                    self._send(404, b"unknown type", "text/plain")
                else:
                    self._json(_metrics[kind])
            elif parsed.path == "/api/positions":
                if kind not in _collections:
                    self._send(404, b"unknown type", "text/plain")
                else:
                    rows = _collections[kind]
                    self._json({"type": kind, "n": len(rows), "rows": rows})
            else:
                self._send(404, b"not found", "text/plain")

        def log_message(self, format: str, *args: object) -> None:
            pass  # silence per-request logging

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    n_precomputed = _load_store()
    _build()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), _make_handler())
    url = f"http://127.0.0.1:{args.port}/"
    print(
        f"Serving viewer at {url} "
        f"({len(_collections['puzzles'])} puzzle position(s), "
        f"{len(_collections['positions'])} game position(s), "
        f"{n_precomputed} precomputed position(s)) — Ctrl-C to stop"
    )
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        engines.close_all()


if __name__ == "__main__":
    main()
