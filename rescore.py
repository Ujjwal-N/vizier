"""Re-score existing runs in place from their stored `model_raw` (no API calls).

Run this after a parser/legality fix to recompute per-position legality and the
run summary without re-invoking any model. The raw model output is the source of
truth and is left untouched; only the derived fields are rebuilt.

Usage:
  uv run rescore.py                # every run under data/runs/
  uv run rescore.py <run_dir> ...  # specific runs
"""

import argparse
import json
from pathlib import Path

import config
import engines
import evaluate


def rescore_dir(run_dir: Path) -> tuple[dict, dict] | None:
    """Rebuild results.jsonl + summary.json for one run; return (old, new) summary."""
    results_f = run_dir / "results.jsonl"
    summary_f = run_dir / "summary.json"
    if not results_f.is_file() or not summary_f.is_file():
        return None

    old = json.loads(summary_f.read_text())
    rows = [json.loads(x) for x in results_f.read_text().splitlines() if x.strip()]

    alias = str(old.get("model", "?"))
    spec = config.MODELS.get(alias)
    provider = old.get("provider") or (spec["provider"] if spec else None)
    # The *style* is only ever what the run itself recorded — never the alias's current
    # config, which may have been re-pointed since. (`provider` above does fall back to the
    # spec, since a run that failed to record one has nothing else to go on.) An untagged run
    # predates prompt styles and so was necessarily "xml", which is what as_prompt_style
    # resolves it to.
    style = config.as_prompt_style(old.get("prompt_style"))
    # Preserve a verbatim prompt if the row already has one; otherwise backfill it
    # from the current template (build_result reconstructs when prompt_text is None).
    results = [
        evaluate.build_result(
            r,
            r.get("model_raw", ""),
            r.get("meta", {}),
            prompt_text=r.get("prompt"),
            style=style,
        )
        for r in rows
    ]

    # Make sure each legal candidate move is graded in the dataset's Stockfish column.
    dataset = str(old.get("dataset", "?"))
    engines.ensure_candidate_grades(dataset, results)

    new = evaluate.summarize(
        dataset=str(old.get("dataset", "?")),
        results=results,
        model_alias=alias,
        model_id=str(old.get("model_id", "?")),
        provider=str(provider or "?"),
        gen_config=old.get("generation", {}),
        seed=int(old.get("seed", 0)),
        prompt_style=style,
    )
    # Everything `summarize` does not recompute is carried across verbatim: recomputed keys
    # win, and any other field the old summary carried survives untouched.
    #
    # Not an allowlist of names: that drops any field nobody thought to add, silently and
    # across every run at once, since rescore defaults to all of them. `20260730_000900` lost
    # `partial`, `cancelled_after` and `dataset_total` that way, reading as a complete run
    # rather than one cancelled 29 positions into a hundred. It carries all three again today
    # — this rule is what restored them — and nothing writes them any more, which is why no
    # allowlist could have covered them.
    for key, value in old.items():
        new.setdefault(key, value)

    with results_f.open("w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    summary_f.write_text(json.dumps(new, indent=2))
    return old, new


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run_dirs", nargs="*", help="run dirs (default: all under data/runs)"
    )
    args = parser.parse_args()

    dirs = (
        [Path(d) for d in args.run_dirs]
        if args.run_dirs
        else sorted(p for p in config.DATA_ROOT.iterdir() if p.is_dir())
    )
    for run_dir in dirs:
        out = rescore_dir(run_dir)
        if out is None:
            continue
        old, new = out
        ol, nl = old.get("all_candidates_legal_pct"), new["all_candidates_legal_pct"]
        om, nm = old.get("played_move_matched_pct"), new["played_move_matched_pct"]
        tag = "  (changed)" if (ol, om) != (nl, nm) else ""
        print(
            f"{run_dir.name} [{new['model']}]: "
            f"all_legal {ol}->{nl}%  matched {om}->{nm}%{tag}"
        )


if __name__ == "__main__":
    main()
