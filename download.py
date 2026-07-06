"""Download Lichess game shards into `data/games/`.

The source dataset is hive-partitioned by year/month. This walks partitions newest
first (then older and older), downloading shards until the stored size crosses
`--target-gb`. What's already on disk is tracked in `manifest.json`, so a rerun with a
larger target continues from the next un-downloaded shard instead of re-fetching.
Shards are stored verbatim; movetext keeps its inline eval/clock annotations, which
downstream PGN parsing ignores.
"""

import argparse
import json
import shutil
from typing import cast

from huggingface_hub import HfFileSystem, hf_hub_download

import config

_STAGING_DIR = config.GAMES_DIR.parent / "games_staging"
_MANIFEST = config.GAMES_DIR / "manifest.json"
_MOVETEXT = "raw (eval and clock annotations intact)"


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target-gb",
        type=float,
        default=5.0,
        help="download shards (newest partition first) until stored size crosses this",
    )
    args = parser.parse_args()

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


if __name__ == "__main__":
    main()
