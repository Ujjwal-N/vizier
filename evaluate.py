"""Shared scoring: turn a raw model output into a result row, and aggregate rows
into run-summary metrics. Used by both the sync runner (run.py) and batch (batch.py).
"""

from collections.abc import Mapping

import config
import prompt as prompt_mod
from parse import annotate_candidates, parse_response


def build_result(
    row: Mapping[str, object],
    text: str,
    meta: dict[str, object],
    prompt_text: str | None = None,
    style: config.PromptStyle = config.DEFAULT_PROMPT_STYLE,
) -> dict:
    """Parse a model completion for one position and score its candidate moves.

    `prompt_text` is the exact prompt sent, stored verbatim for later reuse (e.g.
    distillation). When None it is reconstructed from the current template — used to
    backfill older runs that predate prompt storage.

    `style` picks the prompt template and the answer parser together (a finetune with its
    own format is prompted and read in it). It is deliberately not stored per row: the run's
    summary.json carries it and rescore.py resolves it from there, which keeps results.jsonl
    byte-stable across re-scores.

    Candidate moves aren't graded here — Stockfish evals live in the dataset's grade
    column (engines.ensure_dataset_graded), which run.py/rescore.py populate and the
    viewer/report read by move uci.
    """
    if prompt_text is None:
        prompt_text = prompt_mod.build_messages(str(row["fen"]), style)[0]["content"]
    parsed = parse_response(text, style)
    candidates = annotate_candidates(str(row["fen"]), parsed["candidates"])
    n_legal = sum(c["legal"] for c in candidates)
    return {
        **row,
        "prompt": prompt_text,
        "model_raw": text,
        "position_analysis": parsed["position_analysis"],
        "ideas": parsed["ideas"],
        "candidates": candidates,
        "n_candidates": len(candidates),
        "n_legal_candidates": n_legal,
        "all_candidates_legal": bool(candidates) and n_legal == len(candidates),
        "played_move_matched": any(
            c["move_uci"] == str(row["move_played_uci"]) for c in candidates
        ),
        "parse_ok": parsed["parse_ok"],
        "meta": meta,
    }


def aggregate_usage(results: list[dict]) -> dict[str, int]:
    """Sum every ``*_tokens`` field found across the per-position metadata."""
    usage: dict[str, int] = {}
    for r in results:
        for k, v in r["meta"].items():
            if isinstance(v, int) and k.endswith("_tokens"):
                usage[k] = usage.get(k, 0) + v
    return usage


def summarize(
    *,
    dataset: str,
    results: list[dict],
    model_alias: str,
    model_id: str,
    provider: str,
    gen_config: dict[str, object],
    seed: int,
    prompt_style: config.PromptStyle = config.DEFAULT_PROMPT_STYLE,
    extra: dict[str, object] | None = None,
) -> dict:
    """Roll up scored results into the summary.json payload (metrics + usage)."""
    n = len(results)
    total_c = sum(r["n_candidates"] for r in results)
    legal_c = sum(r["n_legal_candidates"] for r in results)
    all_legal = sum(int(r["all_candidates_legal"]) for r in results)
    matched = sum(int(r["played_move_matched"]) for r in results)
    parse_fail = sum(int(not r["parse_ok"]) for r in results)
    usage = aggregate_usage(results)

    def pct(num: int, den: int) -> float:
        return round(100 * num / den, 1) if den else 0.0

    summary: dict[str, object] = {
        "dataset": dataset,
        "n_positions": n,
        "n_parse_fail": parse_fail,
        "total_candidate_moves": total_c,
        "legal_candidate_moves": legal_c,
        "candidate_legal_pct": pct(legal_c, total_c),
        "positions_all_candidates_legal": all_legal,
        "all_candidates_legal_pct": pct(all_legal, n),
        "positions_played_move_matched": matched,
        "played_move_matched_pct": pct(matched, n),
        "avg_candidates_per_position": round(total_c / n, 2) if n else 0.0,
        "model": model_alias,
        "model_id": model_id,
        "provider": provider,
        "prompt_style": prompt_style,
        "generation": gen_config,
        "usage": usage,
        "seed": seed,
    }
    if extra:
        summary.update(extra)
    return summary
