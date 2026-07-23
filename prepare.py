"""Materialize position datasets from the raw game shards.

Library used by `registry.py`: `materialize()` expands games in `data/games/` into a
denormalized, sharded parquet dataset (one row per sampled position, game metadata
inlined for filtering). Reuses the game-reading and PGN helpers in `dataset.py`.
"""

import json
import random
from collections.abc import Iterator
from pathlib import Path
from typing import TypedDict, cast

import pyarrow as pa
import pyarrow.parquet as pq

import dataset


class Filters(TypedDict):
    min_elo: int | None
    max_elo: int | None
    time_control: str | None
    has_eval: bool


class Sampling(TypedDict):
    per_game: int
    ply_min: int


_SCHEMA = pa.schema(
    [
        ("position_id", pa.string()),
        ("game_id", pa.string()),
        ("ply", pa.int32()),
        ("fen", pa.string()),
        ("side_to_move", pa.string()),
        ("move_played_san", pa.string()),
        ("move_played_uci", pa.string()),
        ("white_elo", pa.int32()),
        ("black_elo", pa.int32()),
        ("result", pa.string()),
        ("eco", pa.string()),
        ("opening", pa.string()),
        ("time_control", pa.string()),
        ("termination", pa.string()),
        ("utc_date", pa.string()),
        ("has_eval", pa.bool_()),
    ]
)


class PositionRow(TypedDict):
    """One materialized position row. Keep in sync with `_SCHEMA` above."""

    position_id: str
    game_id: str
    ply: int | None  # mainline index for game positions; None for puzzles (no sampling ply)
    fen: str
    side_to_move: str
    move_played_san: str
    move_played_uci: str
    white_elo: int | None
    black_elo: int | None
    result: str | None
    eco: str | None
    opening: str | None
    time_control: str | None
    termination: str | None
    utc_date: str | None
    has_eval: bool


class _ShardWriter:
    """Buffers rows and flushes them to sequential zstd parquet shards."""

    def __init__(self, out_dir: Path, shard_size: int) -> None:
        self.out_dir = out_dir
        self.shard_size = shard_size
        self.buffer: list[PositionRow] = []
        self.n_shards = 0
        out_dir.mkdir(parents=True, exist_ok=True)

    def add(self, row: PositionRow) -> None:
        self.buffer.append(row)
        if len(self.buffer) >= self.shard_size:
            self.flush()

    def flush(self) -> None:
        if not self.buffer:
            return
        path = self.out_dir / f"positions-{self.n_shards:05d}.parquet"
        pq.write_table(
            pa.Table.from_pylist(self.buffer, schema=_SCHEMA), path, compression="zstd"
        )
        self.buffer = []
        self.n_shards += 1


def _passes(meta: dataset.GameMeta, filters: Filters) -> bool:
    """Game-level filters: both players' Elo in range, time control, eval presence."""
    white_elo, black_elo = meta["white_elo"], meta["black_elo"]
    min_elo, max_elo = filters["min_elo"], filters["max_elo"]
    if min_elo is not None:
        if white_elo is None or black_elo is None:
            return False
        if white_elo < min_elo or black_elo < min_elo:
            return False
    if max_elo is not None:
        if white_elo is None or black_elo is None:
            return False
        if white_elo > max_elo or black_elo > max_elo:
            return False
    if filters["time_control"] and meta["time_control"] != filters["time_control"]:
        return False
    if filters["has_eval"] and not meta["has_eval"]:
        return False
    return True


def _select_plies(n_plies: int, sampling: Sampling, rng: random.Random) -> list[int]:
    """Randomly pick up to per_game ply indices from [ply_min, second-to-last]."""
    ply_min = sampling["ply_min"]
    hi = n_plies - 2  # exclude the last ply: the game-ending move is played from it
    candidates = list(range(ply_min, hi + 1))
    return sorted(rng.sample(candidates, min(sampling["per_game"], len(candidates))))


def _position_row(meta: dataset.GameMeta, ply: dataset.Ply) -> PositionRow:
    return {
        "position_id": f"{meta['game_id']}_{ply['ply']}",
        "game_id": meta["game_id"],
        "ply": ply["ply"],
        "fen": ply["fen"],
        "side_to_move": ply["side_to_move"],
        "move_played_san": ply["move_played_san"],
        "move_played_uci": ply["move_played_uci"],
        "white_elo": meta["white_elo"],
        "black_elo": meta["black_elo"],
        "result": meta["result"],
        "eco": meta["eco"],
        "opening": meta["opening"],
        "time_control": meta["time_control"],
        "termination": meta["termination"],
        "utc_date": meta["utc_date"],
        "has_eval": meta["has_eval"],
    }


def materialize(
    out_dir: Path,
    *,
    filters: Filters,
    sampling: Sampling,
    seed: int,
    max_positions: int,
    max_games: int | None = None,
    shard_size: int = 500_000,
) -> dict:
    """Expand raw games into a positions dataset under `out_dir`; return stats."""
    rng = random.Random(seed)
    writer = _ShardWriter(out_dir, shard_size)
    ply_min = sampling["ply_min"]
    n_games = 0
    n_positions = 0
    n_skipped = 0

    # Draw games randomly from across the whole corpus, consuming only as many as needed.
    for row in dataset._iter_random_rows(rng):
        if max_games is not None and n_games >= max_games:
            break
        if n_positions >= max_positions:
            break
        game_id = dataset._game_id(row.get("Site"))
        movetext = row.get("movetext")
        if not game_id or not movetext:
            continue
        meta = dataset._game_meta(row, game_id)
        if not _passes(meta, filters):
            continue
        try:
            plies = dataset._extract_plies(movetext)
        except Exception as exc:
            n_skipped += 1
            if n_skipped <= 5:  # surface the first few to diagnose systematic failures
                print(f"  skipped {game_id}: {type(exc).__name__}: {exc}")
            continue
        if len(plies) <= ply_min + 1:  # need a ply in [ply_min, last-1]
            continue
        n_games += 1
        for idx in _select_plies(len(plies), sampling, rng):
            if n_positions >= max_positions:
                break
            writer.add(_position_row(meta, plies[idx]))
            n_positions += 1
        if n_games % 20_000 == 0:
            print(f"  processed {n_games:,} games -> {n_positions:,} positions")

    writer.flush()
    if n_skipped:
        print(f"  skipped {n_skipped:,} game(s) with unparseable movetext")
    return {
        "n_games": n_games,
        "n_positions": n_positions,
        "n_shards": writer.n_shards,
        "n_skipped": n_skipped,
    }


# --- Lichess puzzles ---------------------------------------------------------------
# A puzzle maps to a PositionRow like a game position does, with two differences: the
# FEN is advanced past the opponent's setup move (`Moves[0]`), and `move_played` holds
# the *solution's* first move (`Moves[1]`) — optimal by construction, not a human
# choice. Puzzle-only fields (rating, themes, full solution) go to a `puzzles.jsonl`
# sidecar keyed by position_id, mirroring the engines sidecar.


class _PuzzleRaw(TypedDict):
    """One row of the Lichess puzzle parquet, typed as pyarrow -> Python maps it."""

    PuzzleId: str
    GameId: str | None
    FEN: str
    Moves: str
    Rating: int
    RatingDeviation: int
    Popularity: int
    NbPlays: int
    Themes: list[str] | None
    OpeningTags: list[str] | None


def _stream_puzzle_rows(db_path: Path) -> Iterator[_PuzzleRaw]:
    """Yield puzzle rows from the HF parquet shard. iter_batches reads row groups lazily,
    so a caller that stops early (sample filled) only touches the first few. The one cast
    is the boundary where pyarrow's untyped rows gain the _PuzzleRaw shape."""
    pf = pq.ParquetFile(str(db_path))
    cols = list(_PuzzleRaw.__annotations__)
    for batch in pf.iter_batches(batch_size=50_000, columns=cols):
        for row in batch.to_pylist():
            yield cast(_PuzzleRaw, row)


def _puzzle_row(row: _PuzzleRaw) -> tuple[PositionRow, dict[str, object]] | None:
    """Map one puzzle parquet row to (PositionRow, sidecar_meta); None if unparseable.
    The chess work (advance past the setup move, derive SAN) lives in dataset.parse_puzzle;
    here we only assemble the row + sidecar."""
    moves = row["Moves"].split()
    core = dataset.parse_puzzle(row["FEN"], moves)
    if core is None:
        return None

    pid = row["PuzzleId"]
    opening_list = row["OpeningTags"] or []
    opening = " ".join(opening_list) or None
    pos: PositionRow = {
        "position_id": pid,
        "game_id": pid,
        "ply": None,
        "fen": core["fen"],
        "side_to_move": core["side_to_move"],
        "move_played_san": core["move_played_san"],
        "move_played_uci": core["move_played_uci"],
        "white_elo": None,
        "black_elo": None,
        "result": None,
        "eco": None,
        "opening": opening,
        "time_control": None,
        "termination": None,
        "utc_date": None,
        "has_eval": False,
    }
    meta: dict[str, object] = {
        "position_id": pid,
        "puzzle_id": pid,
        "rating": row["Rating"],
        "rating_deviation": row["RatingDeviation"],
        "popularity": row["Popularity"],
        "nb_plays": row["NbPlays"],
        "themes": row["Themes"] or [],
        "setup_move": moves[0],
        "solution": moves[1:],
        "game_id": row["GameId"] or None,
        "opening_tags": opening_list,
    }
    return pos, meta


def materialize_puzzles(
    out_dir: Path,
    *,
    db_path: Path,
    min_rating: int,
    max_rating: int | None,
    max_positions: int,
    max_rd: int,
    shard_size: int = 10_000,
) -> dict:
    """Sample up to `max_positions` puzzles whose rating is in [min_rating, max_rating]
    (and RatingDeviation <= max_rd), writing a positions dataset plus a `puzzles.jsonl`
    sidecar under `out_dir`; return stats. Mirrors `materialize`'s rating-range +
    max-positions interface; stratify by band at analysis time via the sidecar rating."""
    writer = _ShardWriter(out_dir, shard_size)
    ratings: list[int] = []
    with (out_dir / "puzzles.jsonl").open("w") as sidecar:
        for row in _stream_puzzle_rows(db_path):
            if len(ratings) >= max_positions:
                break
            rating, rd = row["Rating"], row["RatingDeviation"]
            if rd > max_rd or rating < min_rating:
                continue
            if max_rating is not None and rating > max_rating:
                continue
            rec = _puzzle_row(row)
            if rec is None:
                continue
            pos, meta = rec
            writer.add(pos)
            sidecar.write(json.dumps(meta) + "\n")
            ratings.append(rating)
    writer.flush()
    return {
        "n_positions": len(ratings),
        "n_shards": writer.n_shards,
        "rating_min": min(ratings) if ratings else None,
        "rating_max": max(ratings) if ratings else None,
        "rating_mean": round(sum(ratings) / len(ratings)) if ratings else None,
    }


def read_positions(src_dir: str, limit: int | None = None) -> Iterator[PositionRow]:
    """Yield position rows from a materialized dataset's parquet shards."""
    count = 0
    for path in sorted(Path(src_dir).glob("*.parquet")):
        for batch in pq.ParquetFile(str(path)).iter_batches(batch_size=50_000):
            for row in batch.to_pylist():
                if limit is not None and count >= limit:
                    return
                count += 1
                yield cast(PositionRow, row)  # parquet was written from _SCHEMA
