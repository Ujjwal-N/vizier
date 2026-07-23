"""Download source data into `data/` (and the lc0 net into `.lc0/`).

Usage:
  download.py games [--target-gb N]   Lichess game shards into data/games/ (default 5 GB)
  download.py puzzles                 one shard of the Lichess puzzle DB into data/puzzles/
  download.py lc0-net                 the lc0 BT4 policy net into .lc0/

Games: the source dataset is hive-partitioned by year/month; `games` walks partitions
newest first, downloading shards until the stored size crosses `--target-gb`. What's on
disk is tracked in `manifest.json`, so a rerun with a larger target continues from the
next un-downloaded shard. Shards are stored verbatim; movetext keeps its inline eval/clock
annotations, which downstream PGN parsing ignores.
"""

import argparse
import json
import shutil
import urllib.request
from typing import cast

from huggingface_hub import HfFileSystem, hf_hub_download

import config

_STAGING_DIR = config.GAMES_DIR.parent / "games_staging"
_MANIFEST = config.GAMES_DIR / "manifest.json"
_MOVETEXT = "raw (eval and clock annotations intact)"

# lc0 BT4 policy net (the no-search policy tab). ~365 MB, from the official lczero net
# storage (a plain HTTPS file, not an HF dataset like the games/puzzle dumps).
_LC0_NET_NAME = "BT4-1024x15x32h-swa-6147500-policytune-332.pb.gz"
_LC0_NET_URL = f"https://storage.lczero.org/files/networks-contrib/{_LC0_NET_NAME}"


def _download_lc0_net(args: argparse.Namespace) -> None:
    """Fetch the lc0 BT4 policy net (~365 MB) to `.lc0/`. The lc0 analogue of the
    games/puzzle downloads; staged to a `.part` file then moved so a torn download never
    looks complete. Kept out of git (see .gitignore)."""
    config.LC0_DIR.mkdir(parents=True, exist_ok=True)
    dest = config.LC0_DIR / _LC0_NET_NAME
    if dest.exists():
        print(f"lc0 net present: {dest} ({dest.stat().st_size / 1e6:.0f} MB)")
        return
    print(f"Downloading lc0 net {_LC0_NET_NAME} (~365 MB) from storage.lczero.org ...")
    staged = dest.with_name(dest.name + ".part")
    # storage.lczero.org 403s the default Python-urllib UA; any other UA is fine.
    req = urllib.request.Request(_LC0_NET_URL, headers={"User-Agent": "vizier (lc0 net fetch)"})
    with urllib.request.urlopen(req) as resp, staged.open("wb") as out:
        shutil.copyfileobj(resp, out)
    staged.replace(dest)
    print(f"  -> {dest} ({dest.stat().st_size / 1e6:.0f} MB)")


def _download_puzzles(args: argparse.Namespace) -> None:
    """Fetch one shard (~2M puzzles, plenty to sample from) of the Lichess puzzle DB to
    `data/puzzles/puzzles.parquet`. The puzzle analogue of the games download below."""
    config.PUZZLE_DIR.mkdir(parents=True, exist_ok=True)
    fs = HfFileSystem()
    base = f"datasets/{config.PUZZLE_DATASET}/data"
    shard = sorted(
        f["name"] for f in cast(list[dict], fs.ls(base, detail=True))
        if f["name"].endswith(".parquet")
    )[0]
    filename = shard.split(f"{config.PUZZLE_DATASET}/", 1)[1]
    print(f"Downloading puzzle DB shard {filename} from {config.PUZZLE_DATASET} ...")
    staged = config.PUZZLE_DIR / "_staging"
    downloaded = hf_hub_download(
        repo_id=config.PUZZLE_DATASET, repo_type="dataset",
        filename=filename, local_dir=str(staged),
    )
    dest = config.PUZZLE_DIR / "puzzles.parquet"
    shutil.move(downloaded, dest)
    shutil.rmtree(staged, ignore_errors=True)
    print(f"  -> {dest} ({dest.stat().st_size / 1e6:.0f} MB)")


def _empty_manifest() -> dict:
    return {"movetext": _MOVETEXT, "shards": [], "total_bytes": 0}


def _load_manifest() -> dict:
    """Return the shard ledger, migrating the old single-partition manifest if present."""
    if not _MANIFEST.exists():
        return _empty_manifest()
    m = json.loads(_MANIFEST.read_text())
    if "shards" in m:
        return m
    shards: list[dict] = []
    for i, src in enumerate(m.get("source_files", [])):
        path = config.GAMES_DIR / f"games-{i:05d}.parquet"
        shards.append(
            {
                "file": path.name,
                "source": src,
                "year": src.split("year=")[1].split("/")[0],
                "month": src.split("month=")[1].split("/")[0],
                "bytes": path.stat().st_size if path.exists() else 0,
            }
        )
    return {
        **_empty_manifest(),
        "shards": shards,
        "total_bytes": sum(s["bytes"] for s in shards),
    }


def _write_manifest(manifest: dict) -> None:
    shards = manifest["shards"]
    manifest["n_files"] = len(shards)
    manifest["total_bytes"] = sum(s["bytes"] for s in shards)
    manifest["partitions"] = sorted(
        {f"{s['year']}/{s['month']}" for s in shards}, reverse=True
    )
    _MANIFEST.write_text(json.dumps(manifest, indent=2))


def _list_partitions(fs: HfFileSystem) -> list[tuple[str, str]]:
    """All (year, month) partitions, newest first."""
    base = f"datasets/{config.DATASET}/data"
    parts: list[tuple[str, str]] = []
    for y in cast(list[dict], fs.ls(base, detail=True)):
        year = y["name"].split("year=")[1]
        for m in cast(list[dict], fs.ls(y["name"], detail=True)):
            parts.append((year, m["name"].split("month=")[1]))
    return sorted(parts, reverse=True)


def _list_shards(fs: HfFileSystem, year: str, month: str) -> list[dict]:
    partition = f"datasets/{config.DATASET}/data/year={year}/month={month}"
    listing = cast(list[dict], fs.ls(partition, detail=True))
    return sorted(listing, key=lambda f: f["name"])


def _rel(name: str) -> str:
    return name.split(f"{config.DATASET}/", 1)[1]


def _download_games(args: argparse.Namespace) -> None:
    """Download Lichess game shards (newest partition first) until the stored size crosses
    `--target-gb`, resuming from the manifest ledger."""
    fs = HfFileSystem()
    manifest = _load_manifest()
    shards = manifest["shards"]
    have = {s["source"] for s in shards}
    total_bytes = manifest["total_bytes"]
    target = args.target_gb * 1e9

    config.GAMES_DIR.mkdir(parents=True, exist_ok=True)
    _STAGING_DIR.mkdir(parents=True, exist_ok=True)
    print(
        f"Target: cross {args.target_gb:.1f} GB. "
        f"Have {total_bytes / 1e9:.2f} GB in {len(shards)} shard(s)."
    )

    for year, month in _list_partitions(fs):
        if total_bytes >= target:
            break
        files = _list_shards(fs, year, month)
        pending = [f for f in files if _rel(f["name"]) not in have]
        if not pending:
            continue
        print(
            f"Partition {year}/{month}: {len(pending)}/{len(files)} shards not yet downloaded"
        )
        for f in files:
            if total_bytes >= target:
                break
            rel = _rel(f["name"])
            if rel in have:
                continue
            print(f"  {rel} ({f['size'] / 1e9:.2f} GB) ...")
            downloaded = hf_hub_download(
                repo_id=config.DATASET,
                repo_type="dataset",
                filename=rel,
                local_dir=str(_STAGING_DIR),
            )
            shard_path = config.GAMES_DIR / f"games-{len(shards):05d}.parquet"
            shutil.move(downloaded, shard_path)
            shards.append(
                {
                    "file": shard_path.name,
                    "source": rel,
                    "year": year,
                    "month": month,
                    "bytes": shard_path.stat().st_size,
                }
            )
            have.add(rel)
            total_bytes += shards[-1]["bytes"]
            _write_manifest(manifest)  # checkpoint each shard for resumability
            print(f"    -> {total_bytes / 1e9:.2f} GB total")

    shutil.rmtree(_STAGING_DIR, ignore_errors=True)
    _write_manifest(manifest)
    print(
        f"Done. {len(shards)} shard(s), {total_bytes / 1e9:.2f} GB, "
        f"partitions: {', '.join(manifest['partitions'])}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    games = sub.add_parser("games", help="download Lichess game shards into data/games/")
    games.add_argument(
        "--target-gb",
        type=float,
        default=5.0,
        help="download shards (newest partition first) until stored size crosses this",
    )
    games.set_defaults(func=_download_games)

    puzzles = sub.add_parser("puzzles", help="download one shard of the Lichess puzzle DB")
    puzzles.set_defaults(func=_download_puzzles)

    lc0 = sub.add_parser("lc0-net", help="download the lc0 BT4 policy net into .lc0/")
    lc0.set_defaults(func=_download_lc0_net)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
