"""Run a model over a registered position dataset; persist moves, explanations, metrics."""

import argparse
import json
from datetime import datetime

import mlx.core as mx

import config
import evaluate
import inference
import prompt
import registry
from parse import Candidate


def _format_candidates(candidates: list[Candidate]) -> str:
    return "; ".join(
        f"{c['move']}({'legal' if c['legal'] else 'ILLEGAL'})" for c in candidates
    )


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
    args = parser.parse_args()

    ds = registry.get(args.dataset)
    if ds is None:
        raise SystemExit(f"unknown dataset '{args.dataset}' (see: registry.py list)")
    total = ds["stats"]["n_positions"]
    denom = min(total, args.limit) if args.limit else total

    mx.random.seed(args.seed)
    run_dir = config.DATA_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Run directory: {run_dir}")
    print(f"Dataset: {args.dataset} ({denom:,} positions)")
    spec = config.MODELS[args.model]
    print(f"Loading model {args.model} ({spec['provider']}: {spec['model_id']}) ...")
    engine = inference.load_engine(args.model)

    results: list[dict] = []
    results_f = (run_dir / "results.jsonl").open("w")
    try:
        for row in registry.iter_dataset(args.dataset, args.limit):
            messages = prompt.build_messages(row["fen"])
            try:
                gen = engine.generate(messages)
            except Exception as e:  # noqa: BLE001 - a bad position shouldn't kill the run
                print(f"  [{row['position_id']}] generate failed: {type(e).__name__}")
                gen = {"text": "", "meta": {"error": f"{type(e).__name__}: {e}"}}
            result = evaluate.build_result(
                row, gen["text"], gen["meta"], prompt_text=messages[0]["content"]
            )
            results.append(result)
            results_f.write(json.dumps(result) + "\n")
            results_f.flush()

            match_mark = " MATCH" if result["played_move_matched"] else ""
            print(
                f"[{len(results)}/{denom}] {row['position_id']} "
                f"played={row['move_played_san']} "
                f"moves=[{_format_candidates(result['candidates'])}]{match_mark}"
            )
    finally:
        results_f.close()

    summary = evaluate.summarize(
        dataset=args.dataset,
        results=results,
        model_alias=args.model,
        model_id=engine.model_id,
        provider=engine.provider,
        gen_config=engine.gen_config,
        seed=args.seed,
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
