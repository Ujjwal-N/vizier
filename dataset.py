"""Read local Lichess parquet shards and extract one random middlegame position per game."""

import io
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
_BATCH_SIZE = 50_000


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


def _iter_rows() -> Iterator[dict]:
    """Stream game rows off the local parquet shards, in a stable order."""
    for path in _shard_files():
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=_BATCH_SIZE, columns=_NEEDED_COLS):
            yield from batch.to_pylist()
