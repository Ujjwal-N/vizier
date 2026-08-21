"""Run a whole dataset through the playout pipeline: N workers, per-thread Stockfish, tools.

An orchestrator hands positions to N worker threads. Each worker computes its own playout and
builds its own prompt, and nothing is cached between runs — a playout that is never stored can
never be stale, which is a stronger guarantee than detecting staleness after the fact.

**What each worker owns, and why.** Stockfish is per-thread (`engines._sf_local`): it is a
subprocess speaking UCI over one pipe, so sharing one means two threads reading each other's
`bestmove` and a stream that never resynchronises — and a private one costs 194 ms to spawn
against ~103 ms a search, so roughly 4% of a tree. maia is the one thing still shared, behind
`engines._MAIA_LOCK`, because it does not parallelize at all: MPS is one command queue per
process, measured speedup peaks at 1.12x across threads before going negative, and each copy
costs 301 MB. There is no lock in this file.

**How many workers.** More than the playout benchmark suggests, because most of a position is
now spent waiting on the API rather than on an engine. See `USEFUL_WORKERS` for the measured
curve, measured before the tool arm existed. It is a floor on what is useful now, not a
ceiling: a tool position is ~9 sequential round-trips and runs 40.0 s at the median, so the
engine is ~17% of it and the API is what a worker mostly waits on. The default is 12.

**How `tool` mode works here, and why it needs nothing stored.** The worker computes the
position's facts, then hands the model four closures (`prompt.playout_tools`). AFC is off, so
`inference._tool_loop` invokes them itself, in-process on the very thread that made the
request — verified: the caller and the tool report the same `threading.get_ident()`, and
concurrent workers each see their own closure — so answering the call is a variable lookup on a
stack frame that is still live. There is no database, no cache and no lookup by FEN, because
the thread that computed the playout is the thread the model calls back into, without ever
having let go.

Two of the four answer out of the precomputed facts; the other two (`verify.tools`) compute
when called, because what they are asked is a position the model picks. They stay free anyway
by being pure python-chess: no engine, no subprocess, no lock, so a worker sitting inside a
model call is still doing nothing that another worker is waiting on.

That is also why this pipeline is sync only, with no batch path. The Batch API is one request
in, one response out, with no loop (see `inference.GeminiEngine.generate`): a function call
would come back unanswered because there is no client left to answer it. The one arm here that
could be batched is `off`, which has no engine facts in it at all — and that is precisely what
`batch.py submit` already does, so it is not duplicated here.

Usage:
  uv run generate.py --dataset <name> --model <alias> [--workers 6]
  uv run generate.py --dataset <name> --model <alias> --mode off   # the baseline arm
"""

import argparse
import json
import signal
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from types import FrameType
from typing import cast

import config
import engines
import evaluate
import inference
import playout
import prepare
import prompt
import registry

# The experiment and its control, and the only place either can be selected: the viewer's
# Explain button used to offer the pair and now runs `tool` alone, because a comparison means
# something scored over a dataset and nothing at all on one position. `off` is the harness's
# own prompt with no note, no line and no tools — the number every committed run was produced
# with, and what `tool` has to beat. Two arms between them, `inline` and `hint`, were removed
# on 2026-08-11.
MODES = ("tool", "off")

# One engine for the whole run, not one per position: a GeminiEngine builds a genai.Client,
# and a fresh client per position throws away the connection pool between calls. Its
# generate() holds no per-request state, and the underlying httpx client is thread-safe, so
# every worker shares this one.
_engine_lock = threading.Lock()
_engine: "inference.Engine | None" = None

# Where the measured curve flattened, on 12 game positions in the era when one position meant
# one request: 19.56 s/position at 1 worker, 6.00 at 4 (3.26x), 4.15 at 8 (4.72x), 3.19 at 16
# (6.13x), against a ~2.5 s/position Stockfish floor (7.16 s of engine work at its measured
# 2.9x ceiling). An earlier figure of 7 came from timing playouts alone, where maia is ~14% of
# the work and Amdahl caps you there; a worker inside an API call holds no engine and no lock,
# so that bound never applied here.
#
# A tool position is ~9 sequential round-trips and runs 40.0 s at the median across the
# committed runs, which leaves the engine at ~17% of it — so 16 is conservative rather than a
# ceiling, and this constant only drives a note. Watch the API instead: 16 workers is ~208
# requests/min, not the ~19 this said when a position was one request. 128 concurrent sync
# requests returned no errors, and Google publishes no concurrency limit for the sync API.
USEFUL_WORKERS = 16

# Set by the SIGINT handler. A run is half an hour of engine time on top of a ~40 s median
# API cost per position, so Ctrl-C has to mean something promptly. Cancelling the
# executor's queue is not enough on its own: its threads are non-daemon, so interpreter
# shutdown joins them anyway, and a task already inside a model call cannot be interrupted.
# Checking a flag at the two points a worker can cheaply abandon its position turns a queue of
# two thousand into a few seconds of drain.
_stop = threading.Event()


def _shared_engine(
    alias: str, thinking: str = "auto", max_tokens: "int | None" = None
) -> inference.Engine:
    """The run's one engine, built on first use, at the run's thinking setting.

    `thinking` is one string covering both of the API's mutually exclusive dials: `auto` or a
    level name picks the level, and a bare number is a token budget."""
    global _engine
    with _engine_lock:
        if _engine is None:
            level = budget = None
            if thinking.isdigit():
                budget = int(thinking)
            elif thinking != "auto":
                level = cast("inference.ThinkingLevel", thinking.upper())
            _engine = inference.load_engine(alias, level, budget)
            _engine.max_tokens_per_position = max_tokens  # type: ignore[attr-defined]
        return _engine


def build_prompt(fen: str, mode: str) -> "tuple[str, dict[str, object] | None]":
    """The prompt for one position, and the engine facts behind it (None in `off`).

    `off` is routed through `prompt.build_messages` — the same call `run.py` makes — so the
    baseline arm is byte-identical to an ordinary run by construction rather than by
    inspection. It runs no engine at all, which is what makes it a fair control."""
    if mode == "off":
        return str(prompt.build_messages(fen)[0]["content"]), None
    got = playout.bundle(fen)
    return prompt.playout_prompt(fen, cast("Mapping[str, str]", got["character"])), got


def _thinking_arg(text: str) -> str:
    """`auto`, a level name, or a token budget as a bare number.

    One flag for both of the API's dials because they are mutually exclusive there anyway, and
    two flags would invite setting both and getting a 400 back at the end of a run."""
    if text == "auto" or text.lower() in {
        lvl.lower() for lvl in inference.THINKING_LEVELS
    }:
        return text.lower()
    if text.isdigit() and int(text) > 0:
        return text
    raise argparse.ArgumentTypeError(
        f"{text!r}: expected auto, a level "
        f"({', '.join(lvl.lower() for lvl in inference.THINKING_LEVELS)}), or a token budget"
    )


def _secs(out: dict) -> float:
    """One position's wall clock, or 0 for the ones that never ran."""
    got = out.get("secs")
    return float(got) if isinstance(got, (int, float)) else 0.0


def _work(
    row: prepare.PositionRow, mode: str, alias: str, thinking: str, max_tokens: int
) -> dict:
    """One position, start to finish, on a worker thread.

    Engine faults are returned as an `error` field rather than raised: one unplayable position
    must not take down a run that is most of the way through half an hour of engine time."""
    if _stop.is_set():
        return {"row": row, "cancelled": True}
    try:
        text, got = build_prompt(str(row["fen"]), mode)
    except Exception as e:  # noqa: BLE001 - one bad position, not the run
        return {"row": row, "error": f"{type(e).__name__}: {e}"}
    out: dict = {"row": row, "prompt": text, "bundle": got}
    # Checked again: the playout above is seconds, and paying for a model call on a run the
    # user has already stopped is the one cost worth avoiding.
    if _stop.is_set():
        return {"row": row, "cancelled": True}
    # The tools close over the facts computed a few lines up and are answered out of this very
    # frame; see the module docstring for why that needs no storage.
    tools = None
    if got is not None:
        moves = cast("Mapping[str, object]", got["moves"])
        tools = prompt.playout_tools(
            str(row["fen"]),
            str(moves["text"]),
            str(got["line"]),
            cast("list[list[str]]", got.get("mainlines")),
        )
    # Timed because a tool run's cost is not in the token count. Each call the model makes is
    # a separate sequential round-trip inside generate() — the positions run in parallel but
    # the loop inside one does not — so wall clock scales with how much checking the model
    # chose to do, and nothing else recorded here shows that.
    started = time.perf_counter()
    engine = _shared_engine(alias, thinking, max_tokens)
    msgs = [{"role": "user", "content": text}]
    try:
        out["gen"] = engine.generate(msgs, tools)
        # Spending the whole position budget is a failure, not a result: the answer that comes
        # back was cut off mid-reasoning, and the row should say so rather than quietly scoring
        # a truncated answer alongside the good ones. The margin is thinner than it looks — at
        # the 16k default, committed positions run median 4,904 and reach 14,111 — so this
        # fires on ordinary positions too, not only on spirals.
        #
        # `budget_capped` covers thinking and output together, which is what makes it a runaway
        # detector rather than only an over-thinking one: the worst position seen (in an
        # uncapped session, so not in `data/runs/`) spent 65,715 tokens on a malformed function
        # call while thinking 344.
        #
        # **A parse failure is deliberately not retried**, though `_tool_loop` only checks that
        # *some* text came back, so prose with no `<move>` exits as a success. The cap is our
        # artifact — we chose the ceiling and stopped the model — so retrying restores a
        # measurement we interrupted; `parse_ok` is a property of the model this harness exists
        # to report, and retrying until it parses would inflate it. Where the two overlap — junk
        # written *because* it ran out — `budget_capped` already covers it by folding in
        # `MAX_TOKENS`, which is what the one recorded parse failure (`N7XFOnPO_59`, 7,996 of
        # 8,000) finished with. Running out of *time* is not retried at all: a retry costs a
        # whole position, slowness is likely the position rather than a coin flip, and unlike a
        # truncated answer there is no evidence the output is bad.
        if out["gen"]["meta"].get("budget_capped") and not out["gen"]["meta"].get(
            "deadline_hit"
        ):
            out["capped"] = True
            # The *same* budget, not half. Halving assumed temperature 0 makes an identical
            # request pointless, but these answers are not reproducible — five attempts at one
            # position ran 4,164 to 5,654 tokens with different call counts — and less budget is
            # backwards for a failure that fires on running out of it.
            # Rebuilt, not reused. The closures carry no per-position state now, so this is
            # cheap rather than load-bearing — but it keeps the retry a genuinely independent
            # trajectory, which is the whole reason it is worth sampling a second time.
            retry = engine.generate(
                msgs,
                prompt.playout_tools(
                    str(row["fen"]),
                    str(cast("Mapping[str, object]", got["moves"])["text"]),
                    str(got["line"]),
                    cast("list[list[str]]", got.get("mainlines")),
                )
                if got is not None
                else None,
                max_tokens_per_position=max_tokens,
            )
            out["retried"] = True
            # Keep the retry if it came back inside budget, or if the first attempt left no
            # text to keep. A retry that caps again is not obviously better than the original,
            # so the original stands and the position stays flagged.
            if not retry["meta"].get("budget_capped") or not out["gen"]["text"].strip():
                out["gen"] = retry
    except Exception as e:  # noqa: BLE001 - a rate limit is one position
        out["gen"] = {"text": "", "meta": {"error": f"{type(e).__name__}: {e}"}}
    out["secs"] = round(time.perf_counter() - started, 1)
    # Into the metadata too, not just the progress line: a run's cost in time is only
    # comparable across thinking settings if it survives into results.jsonl.
    meta = out["gen"].get("meta")
    if isinstance(meta, dict):
        meta["secs"] = out["secs"]
    return out


def _run_pool(
    rows: "Sequence[prepare.PositionRow]",
    mode: str,
    alias: str,
    workers: int,
    thinking: str,
    max_tokens: int,
) -> Iterator[dict]:
    """Map the positions across `workers` threads, yielding as they land.

    `cancel_futures` is the whole reason this is not a plain `with` block. The default shutdown
    waits for every queued task, so Ctrl-C on a two-thousand-position run would appear to hang
    for the rest of the run before exiting. Cancelling drops what has not started and waits
    only for the handful already in flight. That is not instant — `_stop` is checked before the
    model call and a worker already inside one cannot abandon it, so the wait is a whole
    position: ~40 s at the median, 404 s at the worst recorded. A thread cannot be killed, and
    `wait=False` would only move the join to interpreter shutdown, since these are not daemons.

    Nothing closes the workers' Stockfish processes here, deliberately. They are per-thread and
    a thread cannot be made to run cleanup on demand, but they do not leak: each dies when its
    thread does (`Stockfish.__del__` sends `quit`), and any still open at process exit see EOF
    on stdin and exit with it. Verified both ways."""
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        yield from pool.map(
            lambda row: _work(row, mode, alias, thinking, max_tokens), rows
        )
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def _usage_summary(usage: dict[str, int], positions: int) -> str:
    """The run's token cost, per position as well as in total.

    Input is reported first and on its own because it is the larger half of a tool run and the
    one nothing else here shows: every round re-sends the whole conversation, so a position
    billed ~58k input against ~6k generated in the runs this was written from. A summary that
    named only what the model produced would describe the smaller number.

    `cached` is what the API served from its own prefix cache and billed at a discount. No
    cross-position prefix ever qualifies — implicit caching needs 4,096 tokens and the invariant
    part of ours is 2,031 — so what hits is the conversation a position grows within itself,
    which every round re-sends. That is a real share of the bill: the `20260819_*` runs read
    9.7-19.5% of input from cache, against 2.0-5.7% for the `20260814_*` runs, which predate
    `inference`'s cached-token accounting fix and counted only one round of it.
    """
    if not usage or not positions:
        return "tokens: none recorded"
    sent = usage.get("input_tokens", 0)
    generated = usage.get("generated_tokens") or (
        usage.get("thinking_tokens", 0) + usage.get("output_tokens", 0)
    )
    cached = usage.get("cached_tokens", 0)
    share = f", {100 * cached / sent:.1f}% cached" if sent else ""
    price = config.PRICE_PER_MTOK
    cost = (
        (sent - cached) * price["input"]
        + cached * price["cached"]
        + generated * price["output"]
    ) / 1_000_000
    return (
        f"tokens: {sent:,} in ({sent / positions:,.0f}/position{share}) · "
        f"{generated:,} generated ({generated / positions:,.0f}/position: "
        f"{usage.get('thinking_tokens', 0):,} thinking + {usage.get('output_tokens', 0):,} "
        f"answer) · {usage.get('total_tokens', 0):,} total\n"
        f"cost: ${cost:,.2f} at gemini-3.5-flash sync rates, ${cost / positions:.4f}/position "
        f"— about ${cost / positions * 1000:,.0f} for 1,000 (see config.PRICE_PER_MTOK; the "
        f"tool arm has no batch path, so the batch discount is not available to it)"
    )


def _tool_summary(results: list[dict]) -> str:
    """`evaluate.tool_stats` as the lines worth reading at the end of a run."""
    s = evaluate.tool_stats(results)
    calls = cast("dict[str, int]", s["calls_by_tool"])
    per = cast("dict", s["calls_per_position"])
    checks = cast("dict[str, int]", s["checks"])
    claims = cast("dict[str, int]", s["claims"])
    by_tool = ", ".join(f"{k} ×{v}" for k, v in calls.items()) or "none"
    call_line = (
        f"calls: {by_tool} — {per['mean']}/position "
        f"(median {per['median']}, max {per['max']})"
    )
    check_line = (
        f"checks: {checks['confirmed']} confirmed, {checks['refuted']} refuted, "
        f"{checks['error']} not adjudicated; "
        f"{cast('dict', s['checks_per_position'])['mean']}/position — "
        f"{s['checks_on_line']} on the given line, {s['checks_off_line']} off it "
        f"({s['checks_refused']} refused)"
    )
    claim_line = (
        f"claims: {claims['right']} right, {claims['wrong']} wrong "
        f"({s['claims_right_pct']}%); {claims['unreadable']} unreadable"
    )
    by = cast("dict[str, dict]", s["claims_by_horizon"])
    plies = cast("dict", s["future_plies"])
    horizon_line = (
        f"  this position: {by['root']['right']}/"
        f"{by['root']['right'] + by['root']['wrong']} ({by['root']['right_pct']}%)"
        f" · future: {by['future']['right']}/"
        f"{by['future']['right'] + by['future']['wrong']} ({by['future']['right_pct']}%)"
        f" at {plies['mean']} plies out (max {plies['max']})"
    )
    gap = cast("dict[str, int]", s["motifs_unchecked_by_kind"])
    motif_line = (
        f"motifs: {s['motifs_named']} named, {s['motifs_unchecked']} never checked"
        + (f" ({', '.join(f'{k} ×{v}' for k, v in gap.items())})" if gap else "")
        + f"; on {s['positions_with_unchecked_motif']} position(s)"
    )
    iface = cast("dict[str, int]", s["interface_faults"])
    chessf = cast("dict[str, int]", s["chess_faults"])
    fault_line = (
        f"faults: {s['interface_faults_total']} interface"
        + (f" ({', '.join(f'{k} ×{v}' for k, v in iface.items())})" if iface else "")
        + f", {s['chess_faults_total']} chess"
        + (f" ({', '.join(f'{k} ×{v}' for k, v in chessf.items())})" if chessf else "")
    )
    pos_line = (
        f"positions: {s['positions_verified']} verified, "
        f"{s['positions_unverified']} checked nothing; "
        f"refuted on {s['positions_refuted']}, "
        f"wrong FEN on {s['positions_fen_mismatch']}, "
        f"bad call on {s['positions_tool_error']}; "
        f"{s['positions_forced_answer']} answered only when forced"
    )
    h = cast("dict", s["health"])
    lo, hi = h["calls_band"]
    health_line = (
        f"health: {h['checks_clean_pct']}% of checks ran clean (no format failure); "
        f"{h['positions_below_calls_band']} position(s) under {lo} calls, "
        f"{h['positions_above_calls_band']} over {hi}; "
        f"{h['positions_over_tokens']} over {h['token_band']:,} generated tokens "
        f"(max {h['max_generated_tokens']:,}); "
        f"{h['positions_budget_capped']} hit the budget and were retried"
    )
    lines = [
        call_line,
        check_line,
        claim_line,
        horizon_line,
        motif_line,
        fault_line,
        health_line,
        pos_line,
    ]
    if s["positions_lost"]:
        # Deliberately does not name a cause. It fires on any empty completion that made tool
        # calls, and there are several routes there — `001u3` arrived via
        # MALFORMED_FUNCTION_CALL after three rounds, while this message named a 12-round cap
        # it had not come close to.
        lines.append(
            f"WARNING: {s['positions_lost']} position(s) returned no answer despite "
            f"calling tools — check finish_reason on those rows"
        )
    if s["positions_capped"]:
        lines.append(
            f"{s['positions_capped']} position(s) hit MAX_TOOL_ROUNDS "
            f"({config.MAX_TOOL_ROUNDS}) and answered mid-checking"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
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
        "--mode",
        choices=MODES,
        default="tool",
        help="the tool arm, or the no-engine baseline (default: tool)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=12,
        help=f"worker threads (default 12; the speedup curve was measured out to "
        f"{USEFUL_WORKERS} and the API, not Stockfish, is the limit here)",
    )
    # The strongest lever on a tool run's cost. Every round re-sends the whole conversation,
    # and with include_thoughts on it carries the model's own reasoning back too — so thinking
    # is the term that compounds rather than the one merely repeated. On one 11-call position,
    # accumulated model turns were ~9,700 of the final round's 13,308 input tokens, against
    # ~2,500 for the prompt and the tool descriptions together.
    #
    # A budget rather than a level, because a level does not bound anything. Across 46 `medium`
    # positions, thinking per position was bimodal: median 2,068, p90 5,553, then a cliff to
    # 62,913-62,915 — four positions within two tokens of each other, so the API's own internal
    # ceiling rather than ours. Those four are every slow position seen (288/242/237/201 s),
    # and one span until it produced no answer at all: it had mistyped the FEN, been told so,
    # and looped re-reading it. A level scales with how hard the model finds the task, and a
    # runaway finds it infinitely hard.
    #
    # 8,000 is ~8x below that runaway, which is the comparison that holds: this bounds one
    # *request*, and a position spends it many times over — at this default the committed runs
    # show per-position thinking at median 3,498, p90 6,045, max 13,461. What bounds the
    # position is `--max-tokens`, which covers output too (see `inference._tool_loop`). The two
    # answer different questions: how deeply the model may reason on one turn, against how much
    # a whole position may cost.
    #
    # For the arms either side of it, measured on `smoke`, one run per arm, three positions:
    #
    #   setting     secs/position   checks/pos   claims   right%   thinking/pos
    #   low         11/21/24        1             3       33.3%       721
    #   medium      36/50/40        4.33         72       91.7%     2,719
    #   auto        288/86/52       6.67         48       81.2%    22,715
    #
    # Uncapped is both slower and less accurate than a bounded setting; `low` barely checks
    # anything. The useful range is narrow and it is where this default sits.
    parser.add_argument(
        "--thinking",
        type=_thinking_arg,
        default=str(config.DEFAULT_THINKING_BUDGET),
        metavar="{auto,minimal,low,medium,high,N}",
        help="how far the model may reason on one request: a level, or a "
        f"thinking-token budget as a bare number (default "
        f"{config.DEFAULT_THINKING_BUDGET}, which "
        "binds only on a runaway; `auto` is uncapped)",
    )
    # The position-wide ceiling on generated tokens (config.MAX_TOKENS_PER_POSITION). Exposed
    # because it is the main cost dial now, and because comparing a capped run against an
    # uncapped one is the only way to see what a setting does when left alone. Distinct from
    # `--thinking`, which is one request's reasoning allowance: this one bounds the position.
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=config.MAX_TOKENS_PER_POSITION,
        help=f"generated tokens (thinking + output) for a whole position "
        f"across every tool round; a position that spends them all is "
        f"marked capped and retried once at the same budget "
        f"(default {config.MAX_TOKENS_PER_POSITION:,})",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="run only the first N positions of the dataset",
    )
    parser.add_argument(
        "--position",
        default="",
        help="run only these position ids, comma separated. Applied after --limit, and the "
             "right flag for checking one position: --limit is a prefix, so reaching the "
             "fourth otherwise means paying for the three in front of it.",
    )
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument(
        "--note",
        default="",
        help="what this run is testing, stored in summary.json. Say what changed since the "
             "last run and what you expect it to move; the code drifts faster than runs "
             "accumulate and a directory with no experiment attached is unreadable later.",
    )
    args = parser.parse_args()

    spec = config.MODELS[args.model]
    if args.mode == "tool" and spec["provider"] != "gemini":
        # Refused rather than downgraded: MLXEngine raises on tools for the same reason,
        # since an answer to a prompt that told the model to call one is a model failure.
        raise SystemExit(
            f"--mode tool needs a tool-calling provider; '{args.model}' is "
            f"{spec['provider']} (use --mode off)"
        )
    if registry.get(args.dataset) is None:
        raise SystemExit(f"unknown dataset '{args.dataset}' (see: registry.py list)")
    if args.workers > USEFUL_WORKERS:
        print(
            f"note: {args.workers} workers is past the range the speedup curve was measured "
            f"over ({USEFUL_WORKERS}); the API rather than Stockfish is the limit here"
        )

    def on_sigint(_sig: int, _frame: "FrameType | None") -> None:
        # This press asks the workers to stop, lets the positions in flight be written out,
        # and hands SIGINT back to the default handler — so an impatient second press, which
        # the OS acts on directly, still kills the process outright.
        print(
            "\nstopping — letting the positions in flight finish (Ctrl-C again to force)"
        )
        _stop.set()
        signal.signal(signal.SIGINT, signal.SIG_DFL)

    signal.signal(signal.SIGINT, on_sigint)

    rows = list(registry.iter_dataset(args.dataset, args.limit))
    if args.position:
        # Named rather than sliced. `--limit N` is a prefix, so reaching the fourth position
        # means paying for the three in front of it — which is exactly what happened once, for
        # nothing. A position is what you actually want when you are checking one.
        wanted = {p.strip() for p in args.position.split(",") if p.strip()}
        rows = [r for r in rows if str(r["position_id"]) in wanted]
        missing = wanted - {str(r["position_id"]) for r in rows}
        if missing:
            raise SystemExit(
                f"not in {args.dataset}: {', '.join(sorted(missing))}. "
                f"--position names positions, --limit takes the first N."
            )
    style = config.style_of(spec)
    run_dir = config.DATA_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Run directory: {run_dir}")
    print(
        f"Dataset: {args.dataset} ({len(rows):,} positions), mode={args.mode}, "
        f"model={args.model}, workers={args.workers}, thinking={args.thinking}"
    )

    results: list[dict] = []
    errors = cancelled = capped = api_errors = deadlines = 0
    # Flushed per position, following run.py: a killed run always leaves complete lines.
    results_f = (run_dir / "results.jsonl").open("w")
    try:
        for i, out in enumerate(
            _run_pool(
                rows,
                args.mode,
                args.model,
                args.workers,
                args.thinking,
                args.max_tokens,
            ),
            start=1,
        ):
            row = out["row"]
            if out.get("cancelled"):
                cancelled += 1
                continue
            if "error" in out:
                errors += 1
                print(
                    f"[{i}/{len(rows)}] {row['position_id']} playout failed: {out['error']}"
                )
                continue
            gen = out["gen"]
            # An API fault becomes a row with no text, which scores exactly like a model that
            # failed to answer. Counted apart so a rate-limit spell cannot be read as the model
            # getting worse — the cause is in `meta.error`, but nothing downstream reads it.
            if gen["meta"].get("error"):
                api_errors += 1
            if gen["meta"].get("deadline_hit"):
                deadlines += 1
            result = evaluate.build_result(
                row,
                gen["text"],
                gen["meta"],
                prompt_text=out["prompt"],
                style=style,
            )
            results.append(result)
            results_f.write(json.dumps(result) + "\n")
            results_f.flush()
            mark = " MATCH" if result["played_move_matched"] else ""
            if out.get("capped"):
                capped += 1
                mark += " CAPPED" + (" retried" if out.get("retried") else "")
            # Calls and seconds per line, because in `tool` mode they are the same story: each
            # call the model makes is another sequential round-trip, so a position that took
            # a minute took it by checking a dozen things, and that is worth seeing while the
            # run is happening rather than inferring afterwards.
            n_calls = len(cast("list", result["meta"].get("tool_calls") or []))
            cost = f" {_secs(out):.0f}s" + (f" {n_calls} calls" if n_calls else "")
            print(
                f"[{i}/{len(rows)}] {row['position_id']} "
                f"played={row['move_played_san']}{mark}{cost}"
            )
    finally:
        results_f.close()
        engines.close_all()  # the main thread's engines, plus the shared maia

    if errors:
        print(f"\n{errors} position(s) failed in the playout stage and were skipped")
    if capped:
        print(
            f"{capped} position(s) hit the {args.max_tokens:,}-token budget and were "
            f"retried at the same budget — treat those rows as suspect"
        )
    if api_errors:
        print(
            f"{api_errors} position(s) returned an API error and were written with no text; "
            f"they score as parse failures but are not the model's doing (see meta.error)"
        )
    if cancelled:
        print(
            f"{cancelled} position(s) not started — stopped early. "
            f"{len(results)} result(s) written."
        )
    if deadlines:
        print(
            f"{deadlines} position(s) ran past the "
            f"{config.POSITION_DEADLINE_S:.0f}s deadline and answered early — not retried, "
            f"and not evidence the answer is wrong"
        )
    # The only retries this harness does not initiate. Reported because a timeout retry is the
    # one that may have been paid for — see `inference._RetryCounter`.
    if inference.RETRY_COUNTER.retries:
        print(
            f"{inference.RETRY_COUNTER.retries} transport retr(y/ies) inside the SDK, "
            f"{inference.RETRY_COUNTER.timeouts} of them client timeouts — a timeout retry "
            f"may have paid for a generation that was abandoned and never recorded"
        )

    engines.ensure_candidate_grades(args.dataset, results)
    summary = evaluate.summarize(
        dataset=args.dataset,
        results=results,
        model_alias=args.model,
        model_id=spec["model_id"],
        provider=spec["provider"],
        gen_config={
            "max_tokens": spec.get("max_output_tokens"),
            "temp": config.TEMP,
            "top_p": config.TOP_P,
        },
        seed=args.seed,
        prompt_style=style,
        extra={
            # What the run was for, in the words of whoever ran it. The code drifts faster than
            # runs accumulate, and a directory with no experiment attached is a number nobody
            # can read later — `--note` is how that gets written down while it is still known.
            "note": args.note,
            "playout_mode": args.mode,
            "workers": args.workers,
            "thinking": args.thinking,
            # Named for what it bounds, and distinct from gen_config's `max_tokens`, which
            # is the model spec's per-request ceiling.
            "max_tokens_per_position": args.max_tokens,
            # Not the harness's own retries (`positions_budget_capped` is those). These are
            # the SDK's transport retries; `timeouts` is the subset that may have been
            # billed without appearing in any position's token count.
            "sdk_retries": {
                "total": inference.RETRY_COUNTER.retries,
                "timeouts": inference.RETRY_COUNTER.timeouts,
            },
        },
    )
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(
        f"\nDone. candidate_legal_pct={summary['candidate_legal_pct']}%, "
        f"played_move_matched_pct={summary['played_move_matched_pct']}%, "
        f"parse_fail={summary['n_parse_fail']}. Outputs in {run_dir}"
    )
    print(
        _usage_summary(cast("dict[str, int]", summary.get("usage") or {}), len(results))
    )
    if args.mode == "tool":
        print(_tool_summary(results))


if __name__ == "__main__":
    main()
