"""Local registry for derived position datasets.

Game datasets are materialized from the immutable game dump by a reproducible spec
(filters + sampling + seed) and recorded in `registry.json` with tags and a note of the
source games dump (partitions + shard count). Puzzle datasets come from the Lichess puzzle
DB instead: rating/RD filters, no sampling spec and no seed, and a `puzzle_db` source.
Both can be listed, shown, and deleted.

Usage:
  registry.py create <name> --max-positions N [--min-elo N] [--max-elo N]
      [--time-control 300+0] [--has-eval] [--per-game N] [--ply-min N]
      [--max-games N] [--seed N] [--tags a,b]
  registry.py create-puzzles <name> --max-positions N [--min-rating N]
      [--max-rating N] [--max-rd N] [--tags a,b]
  registry.py list [--tag T]
  registry.py show <name>
  registry.py delete <name>
"""

import argparse
import json
import shutil
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

import config
import engines
import prepare

_REGISTRY = config.REGISTRY_FILE


def _load() -> list[dict]:
    return json.loads(_REGISTRY.read_text()) if _REGISTRY.exists() else []


def _save(registry: list[dict]) -> None:
    _REGISTRY.write_text(json.dumps(registry, indent=2))


def _find(registry: list[dict], name: str) -> dict | None:
    return next((r for r in registry if r["name"] == name), None)


def _dataset_dir(name: str) -> Path:
    return config.POSITIONS_DIR / name


def get(name: str) -> dict | None:
    """Public lookup used by the harness."""
    return _find(_load(), name)


def iter_dataset(name: str, limit: int | None = None) -> Iterator[prepare.PositionRow]:
    """Yield the position rows of a registered dataset (dicts with metadata inlined)."""
    if get(name) is None:
        raise ValueError(f"unknown dataset: {name}")
    yield from prepare.read_positions(str(_dataset_dir(name)), limit)


def is_puzzle_dataset(rec: dict) -> bool:
    """Whether a registry record is a puzzle dataset. Falls back to the presence of a
    `puzzles.jsonl` so datasets predating the `puzzles` tag still classify correctly."""
    if "puzzles" in (rec.get("tags") or []):
        return True
    return (_dataset_dir(str(rec["name"])) / "puzzles.jsonl").is_file()


def datasets_by_type() -> tuple[list[str], list[str]]:
    """(puzzle_dataset_names, position_dataset_names) from the registry."""
    puzzles: list[str] = []
    positions: list[str] = []
    for rec in _load():
        (puzzles if is_puzzle_dataset(rec) else positions).append(str(rec["name"]))
    return puzzles, positions


def puzzle_meta(name: str) -> dict[str, dict]:
    """position_id -> `puzzles.jsonl` row (rating, themes, solution line) for a dataset."""
    path = _dataset_dir(name) / "puzzles.jsonl"
    if not path.is_file():
        return {}
    rows = (json.loads(line) for line in path.read_text().splitlines() if line.strip())
    return {str(r["position_id"]): r for r in rows}


def _parse_tags(tags: str | None) -> list[str]:
    return [t.strip() for t in tags.split(",") if t.strip()] if tags else []


def _source() -> dict:
    """Lightweight note of which games dump the dataset was built from."""
    manifest = config.GAMES_DIR / "manifest.json"
    if not manifest.exists():
        return {"partitions": [], "n_files": 0}
    m = json.loads(manifest.read_text())
    return {"partitions": m.get("partitions", []), "n_files": m.get("n_files", 0)}


def _annotate(name: str) -> None:
    """Run the full engine annotation pass (engines.ALL_ENGINES) on a fresh dataset."""
    print(f"Annotating engines ({'/'.join(engines.ALL_ENGINES)}) for '{name}' ...")
    engines.annotate_dataset(name, engines.ALL_ENGINES, limit=None, force=False)


def cmd_create(args: argparse.Namespace) -> None:
    registry = _load()
    if _find(registry, args.name):
        raise SystemExit(
            f"dataset '{args.name}' already exists (delete it or pick another name)"
        )
    filters: prepare.Filters = {
        "min_elo": args.min_elo,
        "max_elo": args.max_elo,
        "time_control": args.time_control,
        "has_eval": args.has_eval,
    }
    sampling: prepare.Sampling = {
        "per_game": args.per_game,
        "ply_min": args.ply_min,
    }
    out_dir = _dataset_dir(args.name)
    print(f"Materializing '{args.name}' ...")
    stats = prepare.materialize(
        out_dir,
        filters=filters,
        sampling=sampling,
        seed=args.seed,
        max_games=args.max_games,
        max_positions=args.max_positions,
    )
    record = {
        "name": args.name,
        "tags": _parse_tags(args.tags),
        "spec": {
            "filters": filters,
            "sampling": sampling,
            "seed": args.seed,
            "max_games": args.max_games,
            "max_positions": args.max_positions,
        },
        "source": _source(),
        "stats": stats,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    # Annotate before registering: if engine setup fails we must not leave a registered
    # but unannotated dataset (which would then block re-running create as a duplicate).
    _annotate(args.name)
    registry.append(record)
    _save(registry)
    print(
        f"Created '{args.name}': {stats['n_positions']:,} positions from "
        f"{stats['n_games']:,} games in {stats['n_shards']} shard(s)."
    )


def cmd_create_puzzles(args: argparse.Namespace) -> None:
    registry = _load()
    if _find(registry, args.name):
        raise SystemExit(
            f"dataset '{args.name}' already exists (delete it or pick another name)"
        )
    db_path = config.PUZZLE_DIR / "puzzles.parquet"
    if not db_path.exists():
        raise SystemExit("puzzle DB not found — run: uv run download.py puzzles")
    out_dir = _dataset_dir(args.name)
    print(f"Materializing puzzles '{args.name}' from {db_path.name} ...")
    stats = prepare.materialize_puzzles(
        out_dir,
        db_path=db_path,
        min_rating=args.min_rating,
        max_rating=args.max_rating,
        max_positions=args.max_positions,
        max_rd=args.max_rd,
    )
    record = {
        "name": args.name,
        "tags": _parse_tags(args.tags) or ["puzzles", "lichess"],
        "spec": {
            "source": "lichess_puzzles",
            "min_rating": args.min_rating,
            "max_rating": args.max_rating,
            "max_positions": args.max_positions,
            "max_rd": args.max_rd,
        },
        "source": {"puzzle_db": config.PUZZLE_DATASET, "license": "CC0"},
        "stats": stats,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    # Annotate before registering: if engine setup fails we must not leave a registered
    # but unannotated dataset (which would then block re-running create as a duplicate).
    _annotate(args.name)
    registry.append(record)
    _save(registry)
    print(
        f"Created '{args.name}': {stats['n_positions']:,} puzzles "
        f"(rating {stats['rating_min']}–{stats['rating_max']}, "
        f"mean {stats['rating_mean']}) in {stats['n_shards']} shard(s)."
    )


def cmd_list(args: argparse.Namespace) -> None:
    registry = _load()
    if args.tag:
        registry = [r for r in registry if args.tag in r["tags"]]
    if not registry:
        print("(no datasets)")
        return
    print(f"{'name':<24} {'positions':>12}  {'tags':<24} created")
    for r in registry:
        print(
            f"{r['name']:<24} {r['stats']['n_positions']:>12,}  "
            f"{','.join(r['tags']):<24} {r['created_at']}"
        )


def cmd_show(args: argparse.Namespace) -> None:
    record = _find(_load(), args.name)
    if not record:
        raise SystemExit(f"unknown dataset: {args.name}")
    print(json.dumps(record, indent=2))


def cmd_delete(args: argparse.Namespace) -> None:
    registry = _load()
    record = _find(registry, args.name)
    if not record:
        raise SystemExit(f"unknown dataset: {args.name}")
    dataset_path = _dataset_dir(args.name)
    shutil.rmtree(dataset_path, ignore_errors=True)
    registry.remove(record)
    _save(registry)
    print(f"Deleted '{args.name}' (removed {dataset_path}).")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    create = sub.add_parser("create", help="materialize + register a dataset")
    create.add_argument("name")
    create.add_argument("--min-elo", type=int, default=None)
    create.add_argument("--max-elo", type=int, default=None)
    create.add_argument("--time-control", default=None)
    create.add_argument(
        "--has-eval",
        action="store_true",
        help="keep only games that carry Stockfish evals in movetext",
    )
    create.add_argument("--per-game", type=int, default=1)
    create.add_argument("--ply-min", type=int, default=config.PLY_MIN)
    create.add_argument("--max-games", type=int, default=None)
    create.add_argument("--max-positions", type=int, required=True)
    create.add_argument("--seed", type=int, default=config.SEED)
    create.add_argument("--tags", default=None, help="comma-separated")
    create.set_defaults(func=cmd_create)

    puzzles = sub.add_parser(
        "create-puzzles", help="import Lichess puzzles as a rating-stratified dataset"
    )
    puzzles.add_argument("name")
    puzzles.add_argument("--min-rating", type=int, default=0)
    puzzles.add_argument("--max-rating", type=int, default=None)
    puzzles.add_argument("--max-positions", type=int, required=True)
    puzzles.add_argument("--max-rd", type=int, default=85,
                         help="drop puzzles whose RatingDeviation exceeds this")
    puzzles.add_argument("--tags", default=None, help="comma-separated")
    puzzles.set_defaults(func=cmd_create_puzzles)

    ls = sub.add_parser("list", help="list datasets")
    ls.add_argument("--tag", default=None)
    ls.set_defaults(func=cmd_list)

    show = sub.add_parser("show", help="print a dataset's full record")
    show.add_argument("name")
    show.set_defaults(func=cmd_show)

    delete = sub.add_parser("delete", help="delete a dataset and its files")
    delete.add_argument("name")
    delete.set_defaults(func=cmd_delete)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
