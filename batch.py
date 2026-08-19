"""Submit and retrieve Gemini Batch API jobs: half the price, async up to 24h.

A fit for offline evals, where latency is free. Only the `gemini` provider supports it, and
only the `thinking_budget` dial — a spec setting `thinking_level` would batch with different
thinking config than the sync path, which no spec does today.

Usage:
  uv run batch.py submit --dataset 100 --model gemini-flash   # queue a job
  uv run batch.py fetch                                        # poll + finalize pending
  uv run batch.py fetch <run_dir> [--wait]                     # a specific job
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import config
import engines
import evaluate
import inference
import prompt
import registry

if TYPE_CHECKING:
    from google import genai

_PENDING = "pending.json"
_TERMINAL = {
    "JOB_STATE_SUCCEEDED",
    "JOB_STATE_FAILED",
    "JOB_STATE_CANCELLED",
    "JOB_STATE_EXPIRED",
}


def _inline_request(
    fen: str,
    thinking_budget: int | None,
    max_output_tokens: int | None,
    style: config.PromptStyle,
) -> dict:
    text = prompt.build_messages(fen, style)[0]["content"]
    # Mirror the sync path (inference.GeminiEngine): always request the thought summary,
    # send thinking_budget only when set (None omits it for models that reject the field).
    thinking_config: dict[str, object] = {
        "include_thoughts": inference.THINKING_CONFIG["include_thoughts"]
    }
    if thinking_budget is not None:
        thinking_config["thinking_budget"] = thinking_budget
    cfg: dict[str, object] = {
        "temperature": config.TEMP,
        "top_p": config.TOP_P,
        "thinking_config": thinking_config,
    }
    if max_output_tokens is not None:
        cfg["max_output_tokens"] = max_output_tokens
    return {"contents": [{"role": "user", "parts": [{"text": text}]}], "config": cfg}


def submit(args: argparse.Namespace) -> None:
    spec = config.MODELS[args.model]
    if spec["provider"] != "gemini":
        raise SystemExit(f"batch is gemini-only; '{args.model}' is {spec['provider']}")
    ds = registry.get(args.dataset)
    if ds is None:
        raise SystemExit(f"unknown dataset '{args.dataset}' (see: registry.py list)")

    thinking_budget = spec.get(
        "thinking_budget", inference.THINKING_CONFIG["thinking_budget"]
    )
    max_output_tokens = spec.get("max_output_tokens")
    style = config.style_of(spec)
    rows = list(registry.iter_dataset(args.dataset, args.limit))
    prompts = [prompt.build_messages(r["fen"], style)[0]["content"] for r in rows]
    src = [
        _inline_request(r["fen"], thinking_budget, max_output_tokens, style)
        for r in rows
    ]

    client = inference.gemini_client()
    # src is our list of hand-built request dicts; the SDK types it as list[InlinedRequestDict]
    # (a TypedDict), which a plain dict isn't structurally — so the arg type can't be verified.
    job = client.batches.create(model=spec["model_id"], src=src)  # pyright: ignore[reportArgumentType]

    run_dir = config.DATA_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / _PENDING).write_text(
        json.dumps(
            {
                "job_name": job.name,
                "dataset": args.dataset,
                "model": args.model,
                "model_id": spec["model_id"],
                "provider": "gemini",
                "prompt_style": style,
                "seed": args.seed,
                "gen_config": {
                    "max_tokens": max_output_tokens,
                    "temp": config.TEMP,
                    "top_p": config.TOP_P,
                },
                "rows": rows,
                "prompts": prompts,
            },
            indent=2,
        )
    )
    print(f"Submitted batch: {job.name}")
    print(f"  dataset={args.dataset} model={args.model} positions={len(rows)}")
    print(f"  run_dir={run_dir}")
    print(f"Finalize later with:  uv run batch.py fetch {run_dir}")


def _get_job(client: "genai.Client", job_name: str) -> object:
    """Poll a batch job.

    This used to retry by hand, on a bare `except Exception` with `2**attempt` sleeps. The
    client now carries `HttpRetryOptions`, which covers the same transient failures with jitter
    and — unlike the bare catch — declines to retry a 400 or an auth error. Stacking the two
    would have multiplied their attempts rather than adding them.
    """
    return client.batches.get(name=job_name)


def _pending_dirs() -> list[Path]:
    if not config.DATA_ROOT.exists():
        return []
    return sorted(
        d
        for d in config.DATA_ROOT.iterdir()
        if (d / _PENDING).is_file() and not (d / "summary.json").is_file()
    )


def _finalize(run_dir: Path, job: object, pending: dict) -> None:
    dest = getattr(job, "dest", None)
    responses = getattr(dest, "inlined_responses", None) if dest else None
    rows = pending["rows"]
    if not responses or len(responses) != len(rows):
        raise SystemExit(
            f"response count {len(responses) if responses else 0} != "
            f"{len(rows)} positions; cannot map results"
        )

    prompts = pending.get("prompts") or [None] * len(rows)
    # Coerced, not indexed: a job submitted before prompt styles existed has no tag and must
    # still finalize (as "xml", which is what it was submitted as).
    style = config.as_prompt_style(pending.get("prompt_style"))
    results: list[dict] = []
    with (run_dir / "results.jsonl").open("w") as f:
        for row, item, prompt_text in zip(rows, responses, prompts):
            resp = getattr(item, "response", None)
            if resp is None:
                gen: inference.Generation = {
                    "text": "",
                    "meta": {"error": str(getattr(item, "error", "no response"))},
                }
            else:
                gen = inference.gemini_generation(resp)
            result = evaluate.build_result(
                row, gen["text"], gen["meta"], prompt_text=prompt_text, style=style
            )
            results.append(result)
            f.write(json.dumps(result) + "\n")

    engines.ensure_candidate_grades(pending["dataset"], results)

    summary = evaluate.summarize(
        dataset=pending["dataset"],
        results=results,
        model_alias=pending["model"],
        model_id=pending["model_id"],
        provider=pending["provider"],
        gen_config=pending["gen_config"],
        seed=pending["seed"],
        prompt_style=style,
        extra={"batch_job": pending["job_name"], "batch": True},
    )
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (run_dir / _PENDING).unlink()
    print(
        f"Finalized {run_dir.name}: "
        f"all_legal={summary['all_candidates_legal_pct']}% "
        f"matched={summary['played_move_matched_pct']}% "
        f"parse_fail={summary['n_parse_fail']}"
    )


def fetch(args: argparse.Namespace) -> None:
    dirs = [Path(args.run_dir)] if args.run_dir else _pending_dirs()
    if not dirs:
        print("No pending batch jobs.")
        return
    client = inference.gemini_client()
    for run_dir in dirs:
        pending = json.loads((run_dir / _PENDING).read_text())
        while True:
            job = _get_job(client, pending["job_name"])
            state = str(getattr(job, "state", ""))
            done = any(t in state for t in _TERMINAL)
            print(f"{run_dir.name}: {state}")
            if done or not args.wait:
                break
            time.sleep(args.poll)
        if "JOB_STATE_SUCCEEDED" in state:
            _finalize(run_dir, job, pending)
        elif done:
            print(f"  job did not succeed ({state}); leaving {_PENDING} in place")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    s = sub.add_parser("submit", help="queue a batch job")
    s.add_argument("--dataset", required=True)
    s.add_argument(
        "--model", choices=sorted(config.MODELS), default=config.DEFAULT_MODEL
    )
    s.add_argument("--limit", type=int, default=None)
    s.add_argument("--seed", type=int, default=config.SEED)
    s.set_defaults(func=submit)

    f = sub.add_parser("fetch", help="poll and finalize pending job(s)")
    f.add_argument(
        "run_dir",
        nargs="?",
        default=None,
        help="specific run dir (default: all pending)",
    )
    f.add_argument(
        "--wait", action="store_true", help="block until the job is terminal"
    )
    f.add_argument(
        "--poll", type=int, default=30, help="poll interval seconds when --wait"
    )
    f.set_defaults(func=fetch)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
