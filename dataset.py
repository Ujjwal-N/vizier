"""Parse chess positions from local Lichess data — game shards (PGN -> one position per
mainline ply) and puzzles (FEN + solution line -> the position the solver faces). The
chess/PGN parsing layer that `prepare.py` assembles dataset rows on top of."""

import io
import random
from collections.abc import Iterator
from typing import TypedDict

import chess
import chess.pgn
import pyarrow.parquet as pq

import config


class GameMeta(TypedDict):
    game_id: str
    has_eval: bool
    white_elo: int | None
    black_elo: int | None
    result: str | None
    eco: str | None
    opening: str | None
    time_control: str | None
    termination: str | None
    utc_date: str | None


class Position(TypedDict):
    """The core of a position — what the eval pipeline consumes, shared by games and
    puzzles. Provenance (game metadata / puzzle rating) is added around it by prepare.py."""

    fen: str
    side_to_move: str
    move_played_san: str
    move_played_uci: str


class Ply(Position):
    ply: int  # mainline index; used to sample game positions and form the position_id

_NEEDED_COLS = [
    "Site",
    "WhiteElo",
    "BlackElo",
    "Result",
    "ECO",
    "Opening",
    "TimeControl",
    "Termination",
    "UTCDate",
    "movetext",
]


def _shard_files() -> list[str]:
    files = sorted(str(p) for p in config.GAMES_DIR.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(
            f"No parquet shards under {config.GAMES_DIR}. Run: uv run download.py"
        )
    return files


def _game_id(site: str | None) -> str | None:
    """Lichess game id is the last path segment of the Site URL."""
    if not site:
        return None
    return site.rstrip("/").rsplit("/", 1)[-1] or None


def _game_meta(row: dict, game_id: str) -> GameMeta:
    utc_date = row.get("UTCDate")
    movetext = row.get("movetext") or ""
    return {
        "game_id": game_id,
        "has_eval": "%eval" in movetext,
        "white_elo": row.get("WhiteElo"),
        "black_elo": row.get("BlackElo"),
        "result": row.get("Result"),
        "eco": row.get("ECO"),
        "opening": row.get("Opening"),
        "time_control": row.get("TimeControl"),
        "termination": row.get("Termination"),
        "utc_date": str(utc_date) if utc_date is not None else None,
    }


def _extract_plies(movetext: str) -> list[Ply]:
    """Walk the mainline, recording the position before each move played."""
    game = chess.pgn.read_game(io.StringIO(movetext))
    if game is None:
        return []
    board = game.board()
    plies: list[Ply] = []
    for move in game.mainline_moves():
        plies.append(
            {
                "ply": len(plies),
                "fen": board.fen(),
                "side_to_move": "white" if board.turn == chess.WHITE else "black",
                "move_played_san": board.san(move),
                "move_played_uci": move.uci(),
            }
        )
        board.push(move)
    return plies


def parse_puzzle(fen: str, moves: list[str]) -> Position | None:
    """The solver's position for a Lichess puzzle: `fen` advanced past the opponent's
    setup move (`moves[0]`), with the solution's first move (`moves[1]`) as the reference
    SAN/UCI. None if the moves don't parse or aren't legal. Puzzles carry no ply (that's a
    game-sampling notion), so this returns the core Position, not a Ply."""
    if len(moves) < 2:
        return None
    try:
        board = chess.Board(fen)
        setup = chess.Move.from_uci(moves[0])
        if setup not in board.legal_moves:
            return None
        board.push(setup)
        solution = chess.Move.from_uci(moves[1])
        if solution not in board.legal_moves:
            return None
        san = board.san(solution)
    except ValueError:
        return None
    return {
        "fen": board.fen(),
        "side_to_move": "white" if board.turn == chess.WHITE else "black",
        "move_played_san": san,
        "move_played_uci": moves[1],
    }


def _iter_random_rows(rng: random.Random, *, per_group: int = 3) -> Iterator[dict]:
    """Yield game rows sampled uniformly across the *whole* corpus, seeded by `rng`.

    Shuffles every parquet row group (~1000 games each) across all shards and takes a
    few random games from each, lazily — so a dataset draws from the full 7M-game span,
    not just a low-diversity prefix of shard order. The caller consumes until it has
    enough positions and then stops, so this reads only as many row groups as needed —
    however many games get dropped by filters or ply requirements — rather than a fixed
    oversampled budget.
    """
    pfs = [pq.ParquetFile(p) for p in _shard_files()]
    row_groups = [
        (fi, rgi)
        for fi, pf in enumerate(pfs)
        for rgi in range(pf.metadata.num_row_groups)
    ]
    rng.shuffle(row_groups)
    for fi, rgi in row_groups:
        table = pfs[fi].read_row_group(rgi, columns=_NEEDED_COLS)
        offsets = rng.sample(range(table.num_rows), min(per_group, table.num_rows))
        yield from table.take(offsets).to_pylist()
