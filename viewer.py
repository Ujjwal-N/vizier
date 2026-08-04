"""Local web server for inspecting eval results, organized by dataset TYPE.

The viewer consolidates everything into two deduped collections — all puzzle positions
and all game positions — rather than per-run. Each collection is built once at startup:

  - base rows come from the registered datasets of that type (deduped by FEN),
  - the precomputed engine annotation (maia/lc0 policy + the `sf` block, whose `moves`
    grade column {uci: {cp, mate}} is the single source of truth for every move's eval)
    is attached inline from the `engines.py` sidecars, keyed by FEN,
  - every model run on those datasets contributes its per-position generation (newest run
    per model wins), gathered under `generations` keyed by model alias,
  - objective metrics (puzzle solve rate + Glicko-2 rating; average centipawn loss + legal
    rate) and the per-model outcome flags the browse filters key off are precomputed.

The JSON API:
  - GET /                         -> static/index.html
  - GET /static/<file>           -> a static asset
  - GET /api/sources             -> {puzzle_datasets, position_datasets, counts, prompt}
  - GET /api/metrics?type=<t>    -> per-model metrics table for puzzles|positions
  - GET /api/positions?type=<t>  -> the deduped rows (with generations + engine blocks)

Usage: uv run viewer.py [--port P]
"""

import argparse
import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import cast
from urllib.parse import parse_qs, quote, urlparse

import chess

import config
import engines
import metrics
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
    except (OSError, json.JSONDecodeError):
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
    {fen, maia, lc0, sf, played}; move evals live in sf.moves (the grade column)."""
    _store.clear()
    if config.POSITIONS_DIR.exists():
        for sidecar in config.POSITIONS_DIR.glob(f"*/{engines.SIDECAR_NAME}"):
            for row in _read_jsonl(sidecar):
                _store.setdefault(str(row["fen"]), row)
    return len(_store)


def _attach_engines(row: dict[str, object]) -> dict[str, object]:
    """Attach a row's precomputed engine annotation (maia/lc0/sf/played blocks) from the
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


def _registry() -> list[dict[str, object]]:
    if not config.REGISTRY_FILE.exists():
        return []
    return json.loads(config.REGISTRY_FILE.read_text())


def _is_puzzle_dataset(rec: dict[str, object]) -> bool:
    tags = cast(list, rec.get("tags") or [])
    if "puzzles" in tags:
        return True
    return (config.POSITIONS_DIR / str(rec["name"]) / "puzzles.jsonl").is_file()


def _datasets_by_type() -> tuple[list[str], list[str]]:
    """(puzzle_dataset_names, position_dataset_names) from the registry."""
    puzzles: list[str] = []
    positions: list[str] = []
    for rec in _registry():
        (puzzles if _is_puzzle_dataset(rec) else positions).append(str(rec["name"]))
    return puzzles, positions


def _model_alias(summary: dict[str, object]) -> str:
    """The model alias for a run; reverse-maps older runs that stored a full id."""
    model = summary.get("model")
    if model in config.MODELS:
        return str(model)
    for alias, spec in config.MODELS.items():
        if spec["model_id"] == model:
            return alias
    return str(model) if model else "?"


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


def _load_puzzle_meta(name: str) -> dict[str, dict[str, object]]:
    """position_id -> puzzles.jsonl row for one puzzle dataset."""
    path = config.POSITIONS_DIR / name / "puzzles.jsonl"
    return {str(r["position_id"]): r for r in _read_jsonl(path)}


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
        puzzle_meta = _load_puzzle_meta(name) if is_puzzles else {}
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
                    "model_raw": res.get("model_raw", ""),
                    "candidates": res.get("candidates") or [],
                    "n_candidates": res.get("n_candidates", 0),
                    "n_legal_candidates": res.get("n_legal_candidates", 0),
                    "played_move_matched": res.get("played_move_matched", False),
                    "position_analysis": res.get("position_analysis", ""),
                    "ideas": res.get("ideas") or [],
                    "meta": res.get("meta") or {},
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
        (engines.sf_multipv_key(d), metrics.engine_first_uci(cast(dict, row[engines.sf_multipv_key(d)])))
        for d in engines.SF_MULTIPV_DEPTHS
    ]
    if is_puzzles:
        specs = [maia, ("stockfish", metrics.sf_first_uci(cast(dict, row["sf"]))), lc0, *shallow_sf]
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

    def add(name: str, kind: str, outcomes: list[tuple[bool, float, float]]) -> None:
        n, n_solved, rating = score(outcomes)
        models.append(
            {
                "name": name,
                "kind": kind,
                "n": n,
                "n_solved": n_solved,
                "solve_rate": round(n_solved / n, 4) if n else 0.0,
                "rating": rating,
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
        add(alias, "llm", outcomes)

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
            }
        )

    return {"type": "positions", "n_positions": len(rows), "models": models}


def _build() -> None:
    """Build both consolidated collections and their metrics once, at startup."""
    puzzle_names, position_names = _datasets_by_type()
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

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            kind = parse_qs(parsed.query).get("type", [""])[0]
            if parsed.path == "/":
                self._static("index.html")
            elif parsed.path.startswith("/static/"):
                self._static(parsed.path[len("/static/") :])
            elif parsed.path == "/api/sources":
                puzzle_names, position_names = _datasets_by_type()
                self._json(
                    {
                        "puzzle_datasets": puzzle_names,
                        "position_datasets": position_names,
                        "n_puzzles": len(_collections.get("puzzles", [])),
                        "n_positions": len(_collections.get("positions", [])),
                        "prompt_template": prompt.template(),
                    }
                )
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
