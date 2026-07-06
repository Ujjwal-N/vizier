"""Run Gemma over a registered position dataset; persist moves, explanations, metrics."""

import argparse
import json
from datetime import datetime

import mlx.core as mx

import config
import inference
import prompt
import registry
from parse import Candidate, annotate_candidates, parse_response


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
    print(f"Loading model {config.MODEL} ...")
    model, tokenizer, sampler = inference.load_model()

    n_positions = 0
    n_parse_fail = 0
    total_candidates = 0
    legal_candidates = 0
    positions_all_legal = 0
    positions_played_matched = 0

    results_f = (run_dir / "results.jsonl").open("w")

    try:
        for row in registry.iter_dataset(args.dataset, args.limit):
            fen = row["fen"]
            messages = prompt.build_messages(fen)
            raw = inference.run(model, tokenizer, sampler, messages)
            parsed = parse_response(raw)
            candidates = annotate_candidates(fen, parsed["candidates"])

            n_legal = sum(c["legal"] for c in candidates)
            all_legal = bool(candidates) and n_legal == len(candidates)
            played_matched = any(
                c["move_uci"] == row["move_played_uci"] for c in candidates
            )

            result = {
                **row,
                "model_raw": raw,
                "position_analysis": parsed["position_analysis"],
                "ideas": parsed["ideas"],
                "candidates": candidates,
                "n_candidates": len(candidates),
                "n_legal_candidates": n_legal,
                "all_candidates_legal": all_legal,
                "played_move_matched": played_matched,
                "parse_ok": parsed["parse_ok"],
            }

            results_f.write(json.dumps(result) + "\n")
            results_f.flush()

            n_positions += 1
            total_candidates += len(candidates)
            legal_candidates += n_legal
            positions_all_legal += int(all_legal)
            positions_played_matched += int(played_matched)
            n_parse_fail += int(not parsed["parse_ok"])
            match_mark = " MATCH" if played_matched else ""
            print(
                f"[{n_positions}/{denom}] {row['position_id']} "
                f"played={row['move_played_san']} "
                f"moves=[{_format_candidates(candidates)}]{match_mark}"
            )
    finally:
        results_f.close()

    candidate_legal_pct = (
        round(100 * legal_candidates / total_candidates, 1) if total_candidates else 0.0
    )
    all_legal_pct = (
        round(100 * positions_all_legal / n_positions, 1) if n_positions else 0.0
    )
    played_matched_pct = (
        round(100 * positions_played_matched / n_positions, 1) if n_positions else 0.0
    )
    summary = {
        "dataset": args.dataset,
        "n_positions": n_positions,
        "n_parse_fail": n_parse_fail,
        "total_candidate_moves": total_candidates,
        "legal_candidate_moves": legal_candidates,
        "candidate_legal_pct": candidate_legal_pct,
        "positions_all_candidates_legal": positions_all_legal,
        "all_candidates_legal_pct": all_legal_pct,
        "positions_played_move_matched": positions_played_matched,
        "played_move_matched_pct": played_matched_pct,
        "avg_candidates_per_position": (
            round(total_candidates / n_positions, 2) if n_positions else 0.0
        ),
        "model": config.MODEL,
        "generation": {
            "max_tokens": config.MAX_TOKENS,
            "temp": config.TEMP,
            "top_p": config.TOP_P,
        },
        "seed": args.seed,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(
        f"\nDone. candidate_legal_pct={candidate_legal_pct}% "
        f"({legal_candidates}/{total_candidates} moves), "
        f"all_candidates_legal_pct={all_legal_pct}%, "
        f"played_move_matched_pct={played_matched_pct}% "
        f"({positions_played_matched}/{n_positions}), parse_fail={n_parse_fail}. "
        f"Outputs in {run_dir}"
    )


if __name__ == "__main__":
    main()
