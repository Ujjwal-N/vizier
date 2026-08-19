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
  - GET /api/playground          -> the playground's datasets, models and modes
  - GET /api/playground/positions?dataset=<d>&limit=<n> -> that dataset's positions
  - POST /api/playground/run     -> {fen, model, mode} -> one model answer (see below)

`/api/playout` and the playground's `run` both drive the engines live, and
`/api/playground/positions` reads a dataset off disk per request. Everything else is built
once at startup and served from memory.

The playground is the exception to "the viewer only reads": `/api/playground/run` calls the
Gemini API. It runs the playout prompt over a dataset a few positions at a time — the prompt
is composed here per position (prompt.playout_prompt) rather than sent from the browser,
because it depends on how the position reads, and the exact text is returned alongside the
answer so what is reviewed is never a reconstruction. Nothing is graded and nothing is
written to disk; a prompt worth keeping graduates to a real run.py run.

Usage: uv run viewer.py [--port P]
"""

import argparse
import json
import random
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import cast
from urllib.parse import parse_qs, quote, urlparse

import chess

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


# --- prompt playground -----------------------------------------------------
# Loaded engines, kept between requests: a genai.Client sets up a connection pool, and the
# playground fires one request per position. Only gemini aliases are allowed through — an
# mlx alias would pull a multi-GB local model into the viewer process on a button press.
_pg_engines: dict[tuple[str, str], inference.Engine] = {}
_pg_lock = threading.Lock()

PLAYGROUND_MODEL = "gemini-flash"

# How hard the model may think, on top of the prompt. "auto" is the harness default (the
# dynamic budget, uncapped); the rest are the API's own levels, offered because a shorter
# chain of thought is one of the few levers on a model that reasons its way past the line it
# was given and invents moves. Lowercase here and uppercased at the API — this is UI.
PLAYGROUND_THINKING = ("auto", *(lvl.lower() for lvl in inference.THINKING_LEVELS))

# The experiment, and its control.
#   tool - the note, the two engine callables it must call, and the two checkers it may
#   off  - the harness's own prompt: no note, no line, no tools, and the number every
#          committed run was produced with, so it is what `tool` has to beat
# Two arms between these were removed on 2026-08-11 — `inline`, which pasted the line into
# the prompt, and `hint`, the note with no line.
PLAYGROUND_MODES = ("tool", "off")


def _pg_engine(alias: str, thinking: str) -> inference.Engine:
    """The loaded engine for an alias at a thinking level, cached on both.

    Keyed on the level as well as the alias because the level is baked into the engine at
    construction; sharing one engine across levels would silently run every card at whichever
    level happened to be selected first."""
    key = (alias, thinking)
    with _pg_lock:
        if key not in _pg_engines:
            level = cast(
                "inference.ThinkingLevel | None",
                thinking.upper() if thinking != "auto" else None,
            )
            _pg_engines[key] = inference.load_engine(alias, level)
        return _pg_engines[key]


def _pg_models() -> list[str]:
    """The aliases the playground will run: the API-backed ones."""
    return sorted(a for a, s in config.MODELS.items() if s["provider"] == "gemini")


def _validate_fen(fen: str) -> None:
    """Raise ValueError unless `fen` is a position Stockfish can safely be given.

    Parsing is not enough. A FEN can be syntactically perfect and describe a position that
    cannot occur — the side not to move already in check, two kings of a colour — and
    Stockfish does not reject those, it *crashes*, taking the shared engine process down with
    it and failing every request after. python-chess's `is_valid` catches the whole family,
    so the check happens here, before anything reaches the engine. Only relevant since the
    playground began accepting pasted positions; a dataset FEN came from a real game."""
    board = chess.Board(fen)  # ValueError on unparseable
    if not board.is_valid():
        raise ValueError(f"not a legal position ({board.status()!r})")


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

        def _pg_positions(self, query: dict[str, list[str]]) -> None:
            """The first `limit` positions of one dataset, as the playground lists them.

            Read straight from the dataset rather than the consolidated collections: the
            playground runs a *dataset*, and those are deduped across datasets by fen."""
            name = query.get("dataset", [""])[0]
            try:
                limit = int(query.get("limit", ["10"])[0])
            except ValueError:
                limit = 10
            limit = max(1, limit)
            # `random` reads the dataset whole and samples, unseeded: the point of it is that
            # two runs see different positions, so the prompt is judged on the dataset rather
            # than on the handful at the top of it.
            pick = query.get("pick", ["first"])[0]
            try:
                rows = list(
                    registry.iter_dataset(name, None if pick == "random" else limit)
                )
            except ValueError as e:
                self._send(404, str(e).encode(), "text/plain")
                return
            if pick == "random" and len(rows) > limit:
                rows = random.sample(rows, limit)
            self._json(
                {
                    "dataset": name,
                    "rows": [
                        {
                            "position_id": r["position_id"],
                            "fen": r["fen"],
                            "side_to_move": r["side_to_move"],
                            # For a puzzle this is the solution's first move; for a game position
                            # the move actually played. Shown so an answer can be eyeballed
                            # without opening the position anywhere else.
                            "expected_san": r["move_played_san"],
                            "expected_uci": r["move_played_uci"],
                        }
                        for r in rows
                    ],
                }
            )

        def _pg_run(self, body: dict[str, object]) -> None:
            """One position through one model, on a prompt composed from that position.

            The prompt is built here rather than sent from the browser: it depends on facts
            only this side has, and `prompt_sent` is then the authoritative record of what
            the model was given rather than a reconstruction that could disagree with it."""
            fen = str(body.get("fen", ""))
            alias = str(body.get("model") or PLAYGROUND_MODEL)
            mode = str(body.get("mode") or "tool")
            thinking = str(body.get("thinking") or "auto")
            spec = config.MODELS.get(alias)
            if spec is None or spec["provider"] != "gemini":
                self._json({"error": f"{alias!r} is not an API-backed model alias"})
                return
            if mode not in PLAYGROUND_MODES:
                self._json({"error": f"unknown mode {mode!r}"})
                return
            if thinking not in PLAYGROUND_THINKING:
                self._json({"error": f"unknown thinking level {thinking!r}"})
                return
            try:
                # Built in every mode including `off`, so the card's reading of the position
                # is comparable across arms. Seconds of engine work against the ~40 s the
                # model then spends in `tool`.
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
            # Built in every mode too — the playout tab is how you read the answer against the
            # line the model was *not* given.
            moves_text = str(cast(dict, got["moves"])["text"])
            text = str(got["line"])
            reading = cast(dict, got["character"])
            if mode == "off":
                # Through build_messages, the same call run.py makes, so the baseline arm is
                # byte-identical to a real run by construction rather than by inspection.
                sent = str(prompt.build_messages(fen)[0]["content"])
            else:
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
                "n_plies": tree.get("n_plies"),
                "stopped": tree.get("stopped"),
                "mode": mode,
                "best_moves": moves_text,
            }
            tools = (
                prompt.playout_tools(fen, moves_text, text,
                                     playout.line_moves(tree, second_tree))
                if mode == "tool" else None
            )
            started = time.perf_counter()
            try:
                gen = _pg_engine(alias, thinking).generate(
                    [{"role": "user", "content": sent}], tools
                )
            except Exception as e:  # noqa: BLE001 - a rate limit or a bad key is one card
                self._json(
                    {
                        "error": f"{type(e).__name__}: {e}",
                        "prompt_sent": sent,
                        "playout": line,
                        "character": reading,
                    }
                )
                return
            self._json(
                {
                    "prompt_sent": sent,
                    "playout": line,
                    "character": reading,
                    "thinking": thinking,
                    "text": gen["text"],
                    "meta": gen["meta"],
                    "secs": round(time.perf_counter() - started, 1),
                }
            )

        def do_POST(self) -> None:
            if urlparse(self.path).path != "/api/playground/run":
                self._send(404, b"not found", "text/plain")
                return
            length = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                self._send(400, b"bad json", "text/plain")
                return
            self._pg_run(body if isinstance(body, dict) else {})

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
            elif parsed.path == "/api/playground":
                puzzle_names, position_names = registry.datasets_by_type()
                self._json(
                    {
                        "datasets": sorted(puzzle_names + position_names),
                        "puzzle_datasets": puzzle_names,
                        "models": _pg_models(),
                        "default_model": PLAYGROUND_MODEL,
                        "modes": list(PLAYGROUND_MODES),
                        "thinking_levels": list(PLAYGROUND_THINKING),
                    }
                )
            elif parsed.path == "/api/playground/positions":
                self._pg_positions(query)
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
