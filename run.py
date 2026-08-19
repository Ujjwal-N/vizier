"""Run a model over a registered position dataset; persist moves, explanations, metrics."""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import mlx.core as mx

import config
import engines
import evaluate
import inference
import prompt
import registry
from parse import Candidate


def _format_candidates(candidates: list[Candidate]) -> str:
    return "; ".join(
        f"{c['move']}({'legal' if c['legal'] else 'ILLEGAL'})" for c in candidates
    )


def _load_results(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", required=True, help="registered position dataset name"
    )
    parser.add_argument(
        "--model",
        choices=sorted(config.MODELS),
        default=config.DEFAULT_MODEL,
        help="model alias to evaluate",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="cap positions to run (default: the whole dataset)",
    )
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument(
        "--resume",
        metavar="RUN_DIR",
        default=None,
        help="continue a previous run directory, skipping the positions already in its "
        "results.jsonl (durable — survives across sessions/reboots)",
    )
    args = parser.parse_args()

    ds = registry.get(args.dataset)
    if ds is None:
        raise SystemExit(f"unknown dataset '{args.dataset}' (see: registry.py list)")
    total = ds["stats"]["n_positions"]
    denom = min(total, args.limit) if args.limit else total

    spec = config.MODELS[args.model]
    style = config.style_of(spec)

    mx.random.seed(args.seed)
    if args.resume:
        run_dir = Path(args.resume)
        if not (run_dir / "results.jsonl").is_file():
            raise SystemExit(f"--resume: no results.jsonl in {run_dir}")
        # If the run already has a summary (a completed run being extended), reject
        # resuming it under a different dataset/model — otherwise new results append to
        # the old file and the rewritten summary would misreport the run's provenance.
        prior = run_dir / "summary.json"
        if prior.is_file():
            meta = json.loads(prior.read_text())
            for field, want in (
                ("dataset", args.dataset),
                ("model", args.model),
                ("prompt_style", style),
            ):
                got = meta.get(field)
                if got is not None and got != want:
                    raise SystemExit(
                        f"--resume: {run_dir} is a '{field}={got}' run but you passed "
                        f"'{field}={want}' — resume with the original arguments"
                    )
        results = _load_results(run_dir / "results.jsonl")
        done_ids = {r["position_id"] for r in results}
        print(f"Resuming {run_dir}: {len(results)} positions already done")
    else:
        run_dir = config.DATA_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir.mkdir(parents=True, exist_ok=True)
        results = []
        done_ids = set()
        print(f"Run directory: {run_dir}")
    print(f"Dataset: {args.dataset} ({denom:,} positions)")
    print(
        f"Loading model {args.model} ({spec['provider']}: {spec['model_id']}, "
        f"prompt_style={style}) ..."
    )
    engine = inference.load_engine(args.model)

    # Append on resume so earlier positions are preserved; the file is flushed per
    # position, so a killed run always leaves complete lines to pick back up from.
    results_f = (run_dir / "results.jsonl").open("a" if args.resume else "w")
    try:
        for row in registry.iter_dataset(args.dataset, args.limit):
            if row["position_id"] in done_ids:
                continue
            messages = prompt.build_messages(row["fen"], style)
            started = time.perf_counter()
            try:
                gen = engine.generate(messages)
            except Exception as e:  # noqa: BLE001 - a bad position shouldn't kill the run
                print(f"  [{row['position_id']}] generate failed: {type(e).__name__}")
                gen = {"text": "", "meta": {"error": f"{type(e).__name__}: {e}"}}
            # Recorded here as well as in generate.py so the two arms are comparable on time,
            # not only on tokens. Timed around the failure path too: a position that errored
            # still spent the wall clock, and dropping it would flatter the run's mean. There
            # is no per-request breakdown to record — a baseline position is one request, which
            # is the difference `generate.py`'s `round_secs` exists to show.
            gen["meta"]["secs"] = round(time.perf_counter() - started, 1)
            result = evaluate.build_result(
                row,
                gen["text"],
                gen["meta"],
                prompt_text=messages[0]["content"],
                style=style,
            )
            results.append(result)
            results_f.write(json.dumps(result) + "\n")
            results_f.flush()

            match_mark = " MATCH" if result["played_move_matched"] else ""
            trunc_mark = " TRUNC" if gen["meta"].get("truncated") else ""
            print(
                f"[{len(results)}/{denom}] {row['position_id']} "
                f"played={row['move_played_san']} "
                f"moves=[{_format_candidates(result['candidates'])}]"
                f"{match_mark}{trunc_mark} {gen['meta']['secs']}s"
            )
    finally:
        results_f.close()

    engines.ensure_candidate_grades(args.dataset, results)

    summary = evaluate.summarize(
        dataset=args.dataset,
        results=results,
        model_alias=args.model,
        model_id=engine.model_id,
        provider=engine.provider,
        gen_config=engine.gen_config,
        seed=args.seed,
        prompt_style=style,
    )
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(
        f"\nDone. candidate_legal_pct={summary['candidate_legal_pct']}% "
        f"({summary['legal_candidate_moves']}/{summary['total_candidate_moves']} moves), "
        f"all_candidates_legal_pct={summary['all_candidates_legal_pct']}%, "
        f"played_move_matched_pct={summary['played_move_matched_pct']}% "
        f"({summary['positions_played_move_matched']}/{summary['n_positions']}), "
        f"parse_fail={summary['n_parse_fail']}. Outputs in {run_dir}"
    )


if __name__ == "__main__":
    main()
