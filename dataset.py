"""Read local Lichess parquet shards and extract one random middlegame position per game."""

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


class Ply(TypedDict):
    ply: int
    fen: str
    side_to_move: str
    move_played_san: str
    move_played_uci: str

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
