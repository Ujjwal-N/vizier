"""Shared scoring: turn a raw model output into a result row, and aggregate rows
into run-summary metrics. Used by both the sync runner (run.py) and batch (batch.py).
"""

import re
import statistics
from collections.abc import Mapping
from typing import cast

import config
import prompt as prompt_mod
import verify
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
    viewer reads by move uci.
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


# The words an answer names a motif with, mapped to the motif that would settle the claim.
# Counting these is the only way to see the failure that matters most: a claim the model never
# put through a tool is invisible to every other number here, because those score what was
# checked and this is about what was not. Found by reading a run — on `000h0` the answer opened
# "White's rook on e6 ... pinning the d6-bishop", there is no pin in that position, and no pin
# was ever checked.
#
# `pins down` is excluded because the prompt itself uses the phrase ("only where it pins down
# what you mean") and a model echoing it is not claiming a pin. `loose` and
# `en prise` map to `hanging`, which is the claim they are making.
_MOTIF_WORDS: Mapping[str, str] = {
    r"pinn?(?:ed|ing|s)?\b(?!\s+down)": "pin",
    r"fork(?:ed|ing|s)?\b": "fork",
    r"skewer(?:ed|ing|s)?\b": "skewer",
    r"batter(?:y|ies)\b": "battery",
    r"discovered\s+check": "discovered_check",
    r"double\s+check": "double_check",
    r"hanging\b|undefended\b|en\s+prise\b|\bloose\b": "hanging",
}


def answer_text(r: Mapping[str, object]) -> str:
    """Everything the model asserted: the analysis, the ideas, and every justification."""
    parts = [str(r.get("position_analysis") or "")]
    parts += [str(i) for i in cast("list", r.get("ideas") or [])]
    parts += [
        str(c.get("justification") or "")
        for c in cast("list[dict]", r.get("candidates") or [])
    ]
    return " ".join(parts)


def motifs_named(text: str) -> set[str]:
    """Which motifs an answer names, whether or not it checked them."""
    return {
        motif
        for pattern, motif in _MOTIF_WORDS.items()
        if re.search(pattern, text, re.IGNORECASE)
    }


def line_mainlines(calls: list[dict]) -> list[list[str]]:
    """The moves of the line the model was given, from `get_critical_line`'s own reply.

    Recoverable after the fact because the reply is stored in the trace — the line never
    appears in the prompt text, so this is the only copy. Parenthesised branches are dropped
    by the tokeniser, which is what we want: a branch is an alternative the model was given,
    and `line_text` emits a second block for it when there is one.
    """
    out: list[list[str]] = []
    for call in calls:
        if call.get("name") != "get_critical_line":
            continue
        for block in str(call.get("response") or "").split("\n\n"):
            # Everything past "Final position" is a FEN and an evaluation, not moves.
            moves = verify.move_tokens(block.split("Final position")[0])
            if moves:
                out.append(moves)
    return out


def _on_line(moves: str, mainlines: list[list[str]]) -> bool:
    """Whether a checked sequence stays on the line the model was given.

    A prefix is on-line; anything else is the model calculating. Measured because it is the
    difference between the two things a checking tool can be used for. On `000h0` the line
    played 25. Ke2 and the model fed the tool 25. Kg1 followed by eight plies of its own,
    then asserted the mate it found that way — the line is the calculation, and a tool used to
    search past it is doing the one job this design says the model cannot do.
    """
    played = verify.move_tokens(moves)
    if not played:
        return True  # the root position is always on-line
    return any(played == main[: len(played)] for main in mainlines)


def tool_stats(results: list[dict]) -> dict[str, object]:
    """What the run's tool calls say about the model's checking, read off the stored traces.

    Derived from `meta.tool_calls` rather than accumulated as the run happens, so `rescore.py`
    recomputes it from `results.jsonl` with no API call. A figure stashed in `summarize`'s
    `extra` would instead be carried across verbatim and quietly go stale.

    Most field names say what they hold; four do not. `positions_unverified` is the finding the
    arm turns on: a position the model asserted its way through without checking anything reads
    exactly like one where every claim held. `positions_refuted` is the board-drift rate,
    measured on claims the model volunteered rather than on a benchmark's, which is what makes
    it the number this change exists to move. `positions_capped` counts `rounds_exhausted`
    (`config.MAX_TOOL_ROUNDS`): those still answer, since `_tool_loop` always follows with a
    forced answer turn, but they answer mid-checking — so a rate climbing here means the cap is
    cutting work short rather than catching a loop, and `checks_per_position` is what to read
    beside it. `positions_lost` should be zero: an answer turn empty on both attempts, or a
    call the harness never answered.

    Three grains, because they answer different questions: **per position** is how much
    checking the model chose to do, **per call** how often a check came back against it, **per
    claim** the honest accuracy figure — one `check_board` adjudicates as many claims as the
    model cared to make, so counting calls would score a model that checks fifteen pieces at
    once the same as one that checks one.

    Two contracts with `verify.py`; rewording either without changing this silently zeroes the
    counts built on it. Replies open with CONFIRMED, REFUTED or ERROR, FEN-MISMATCH on the line
    before. Per-claim lines are two spaces, the claim as the model wrote it, a colon, and what
    the tool found — and it is the claim on the left, never the tool's answer on the right,
    that says whether a line is a refuted assertion or an answered question (`_claim_counts`
    has the failure that taught us so).
    """
    # The bands a healthy tool run is expected to sit in. Stated here rather than eyeballed
    # per run: a position that made two calls did not really check, and one that made thirty
    # was thrashing. Reported as counts of positions outside each band.
    #
    # `TOKEN_BAND` is this metric's own tripwire, not a copy of the cap the loop enforces
    # (`config.MAX_TOKENS_PER_POSITION`, 16,000). It sits at half of it so a position can be
    # flagged as expensive while still legally inside the cap — 3 of the 60 committed positions
    # at the 16k default are over it. Not imported, because a band that tracked the cap would
    # only ever fire on a position that escaped the loop's accounting, which is a rarer and
    # less useful thing to watch for.
    CALLS_BAND = (5, 20)
    TOKEN_BAND = 8_000
    per_tool: dict[str, int] = {}
    calls_per: list[int] = []
    generated: list[int] = []
    checks_per: list[int] = []
    verdicts = {"confirmed": 0, "refuted": 0, "error": 0}
    claims = {"right": 0, "wrong": 0, "unreadable": 0}
    horizon = {"root": dict.fromkeys(claims, 0), "future": dict.fromkeys(claims, 0)}
    plies: list[int] = []
    verified = refuted = errored = drifted = capped = lost = forced = 0
    named_total = unchecked_total = 0
    on_line = off_line = refused = 0
    iface_faults: dict[str, int] = {}
    chess_faults: dict[str, int] = {}
    unchecked_by_motif: dict[str, int] = {}
    positions_unchecked_motif = 0
    for r in results:
        meta = r.get("meta") or {}
        calls = meta.get("tool_calls") or []
        checks = 0
        seen = {"refuted": False, "error": False, "mismatch": False}
        # What the answer named against what it checked. Every other count here scores claims
        # the model volunteered for scoring; this is the one that sees the claims it did not.
        mainlines = line_mainlines(list(calls))
        named = motifs_named(answer_text(r))
        asked = {
            str((c.get("args") or {}).get("motif"))
            for c in calls
            if c.get("name") == "check_motif"
        }
        gap = named - asked
        named_total += len(named)
        unchecked_total += len(gap)
        positions_unchecked_motif += bool(gap)
        for motif in gap:
            unchecked_by_motif[motif] = unchecked_by_motif.get(motif, 0) + 1
        for call in calls:
            name = str(call.get("name"))
            per_tool[name] = per_tool.get(name, 0) + 1
            if name in prompt_mod.FACT_TOOLS:
                continue
            checks += 1
            reply = str(call.get("response") or "")
            seen["mismatch"] = seen["mismatch"] or reply.startswith("FEN-MISMATCH")
            iface, chess_ = _faults(reply, bool(call.get("failed")))
            for name in iface:
                iface_faults[name] = iface_faults.get(name, 0) + 1
            for name in chess_:
                chess_faults[name] = chess_faults.get(name, 0) + 1
            verdict = _verdict(reply)
            if verdict:
                verdicts[verdict] += 1
                seen["refuted"] = seen["refuted"] or verdict == "refuted"
                seen["error"] = seen["error"] or verdict == "error"
            # How far ahead the claim reached.
            seq = str((call.get("args") or {}).get("moves") or "")
            depth = verify.ply_count(seq)
            if depth:
                plies.append(depth)
            if _on_line(seq, mainlines):
                on_line += 1
            else:
                off_line += 1
            # Line-initial, not string-initial: a drifted call carries FEN-MISMATCH on the
            # line above, which hid 3 of the 56 refusals on record. Same masking `_verdict`
            # already steps around.
            refused += any(ln.startswith("OVERCALCULATING") for ln in reply.splitlines())
            where = horizon["future" if depth else "root"]
            for kind, n in _claim_counts(
                reply, verdict, call.get("args") or {}
            ).items():
                claims[kind] += n
                where[kind] += n
        calls_per.append(len(calls))
        checks_per.append(checks)
        generated.append(int(meta.get("generated_tokens") or 0))
        verified += checks > 0
        refuted += seen["refuted"]
        errored += seen["error"]
        drifted += seen["mismatch"]
        capped += bool(meta.get("rounds_exhausted"))
        forced += bool(meta.get("forced_answer"))
        lost += (
            bool(meta.get("answer_turn_empty"))
            or int(meta.get("tool_calls_unanswered") or 0) > 0
        )
    return {
        "calls_by_tool": dict(sorted(per_tool.items())),
        "calls_per_position": _spread(calls_per),
        "checks_per_position": _spread(checks_per),
        "checks": verdicts,
        "claims": claims,
        "claims_right_pct": _right_pct(claims),
        # The split the whole arm is built for: a claim about the board in front of the model
        # against one about a board several plies out, where it cannot see and cannot tell.
        "claims_by_horizon": {
            "root": {**horizon["root"], "right_pct": _right_pct(horizon["root"])},
            "future": {**horizon["future"], "right_pct": _right_pct(horizon["future"])},
        },
        "future_plies": _spread(plies),
        "health": {
            "calls_band": list(CALLS_BAND),
            "positions_below_calls_band": sum(c < CALLS_BAND[0] for c in calls_per),
            "positions_above_calls_band": sum(c > CALLS_BAND[1] for c in calls_per),
            "token_band": TOKEN_BAND,
            "positions_over_tokens": sum(g >= TOKEN_BAND for g in generated if g),
            "max_generated_tokens": max(generated, default=0),
            # The runaway count, as the loop itself reports it. Distinct from
            # `positions_over_tokens`, which is this metric's own band and would also flag a
            # position that merely came close: this one is the budget actually running out
            # mid-position, which is what `generate.py` retries on.
            "positions_budget_capped": sum(
                bool((r.get("meta") or {}).get("budget_capped")) for r in results
            ),
            # A check that failed on form never tested any chess, so this is the share of
            # checking that actually did its job.
            "checks_clean_pct": (
                round(100 * (1 - sum(iface_faults.values()) / total), 1)
                if (total := sum(checks_per))
                else 0.0
            ),
        },
        "checks_on_line": on_line,
        "checks_off_line": off_line,
        "checks_refused": refused,
        # Split deliberately: a call the model could not phrase is a different
        # defect from a call whose chess was wrong (see _faults).
        "interface_faults": dict(sorted(iface_faults.items())),
        "interface_faults_total": sum(iface_faults.values()),
        "chess_faults": dict(sorted(chess_faults.items())),
        "chess_faults_total": sum(chess_faults.values()),
        # The gap: motifs the answer names against motifs it put through the tool. A claim
        # never checked cannot be counted right or wrong anywhere above, so without this the
        # accuracy figures score only the model's diligence, not its silence.
        "motifs_named": named_total,
        "motifs_unchecked": unchecked_total,
        "motifs_unchecked_by_kind": dict(sorted(unchecked_by_motif.items())),
        "positions_with_unchecked_motif": positions_unchecked_motif,
        "positions_verified": verified,
        "positions_unverified": len(results) - verified,
        "positions_refuted": refuted,
        "positions_tool_error": errored,
        "positions_fen_mismatch": drifted,
        "positions_capped": capped,
        # Whether the answer came from the model choosing to stop calling tools or from the
        # turn `_tool_loop` forces after it. `inference` has recorded this per position all
        # along and nothing asked: a rate near zero means the forced turn is the rare backstop
        # it was built as, and a rate near one means every position depends on it.
        "positions_forced_answer": forced,
        "positions_lost": lost,
    }


def _right_pct(claims: dict[str, int]) -> float:
    """Right as a share of claims that were actually about the board (see `_claim_counts`)."""
    total = claims["right"] + claims["wrong"]
    return round(100 * claims["right"] / total, 1) if total else 0.0


# How a call failed, split by whether the model got the *interface* wrong or the *chess*
# wrong. They are different defects with different fixes and must not share a number: a
# malformed `squares` argument says the tool is hard to call, while an illegal move in a
# sequence says the model has lost the board.
#
# The split is what tells you which end to work on. When it was first measured the interface
# faults outnumbered the chess ones four to one, which is why the parsing was widened rather
# than the prompt tightened. Across the 8 committed tool runs (80 positions) it still reads that
# way and harder: 9 adjudicated failures, every one an interface fault and every one
# `unreadable_claim`, no chess fault of any kind. Four of the nine are one shape — a plural
# header where a piece letter belongs ("pawns a2, b3") — and the rest are one-offs: a capture
# SAN (`Bxh7`), a pasted FEN fragment, a motif word (`pin`), and the model writing its own
# deliberation into the `claims` string ("Pc7? No, let's just check the main pieces"). None of
# them is a parsing gap, so the next move on all of them is a prompt one.
_INTERFACE_FAULTS: Mapping[str, str] = {
    "not a claim": "unreadable_claim",
    "is not a piece letter": "unreadable_claim",
    "is not one I can check": "unknown_motif",
    "no motif given": "unknown_motif",
    "I cannot read": "malformed_squares",
    "is not a square": "malformed_squares",
    "no claim given": "empty_call",
    "is ambiguous at ply": "ambiguous_san",
}
# A claim naming a square and no piece — a question about what stands there, which `verify`
# answers and scores as neither right nor wrong.
_BARE_SQUARE = re.compile(r"^[a-h][1-8]$")

_CHESS_FAULTS: Mapping[str, str] = {
    "is not legal at ply": "illegal_move",
    "nothing is captured there": "phantom_capture",
    "it does not give check": "false_check_suffix",
    "it is not mate": "false_mate_suffix",
}


def _faults(reply: str, failed: bool) -> "tuple[list[str], list[str]]":
    """(interface faults, chess faults) named in one reply."""
    iface = [name for marker, name in _INTERFACE_FAULTS.items() if marker in reply]
    if failed:  # the SDK rejected the arguments before the tool ever ran
        iface.append("sdk_rejected")
    chess_ = [
        name
        for marker, name in _CHESS_FAULTS.items()
        if marker in reply and reply.startswith("ERROR")
    ]
    return iface, chess_


def _verdict(reply: str) -> str:
    """The verdict token a `verify.py` reply opens with, ignoring a FEN-MISMATCH line above it."""
    for line in reply.splitlines():
        for token in ("CONFIRMED", "REFUTED", "ERROR"):
            if line.startswith(token):
                return token.lower()
    return ""


def _claim_counts(reply: str, verdict: str, args: dict) -> dict[str, int]:
    """Individual claims settled by one reply, by kind.

    `check_board` lists only its failures — a line per confirmed claim would be re-sent on
    every later round of the request to say nothing — so the total comes from the call's own
    `claims` argument and `right` is what is left after the failures are counted off.
    `check_motif` settles exactly one claim, so its verdict is its claim — except on ERROR,
    where the sequence never ran and nothing about the claim was decided either way.
    """
    out = {"right": 0, "wrong": 0, "unreadable": 0}
    # No verdict means nothing was adjudicated — a refused sequence (OVERCALCULATING) or an
    # unplayable one. Counting a refusal's claims as right would score the model for a check
    # that never happened, and refusals are exactly the calls it should not have made.
    if not verdict:
        return out
    # `hanging` is a question, not an assertion. Naming one square asks "can this be taken?",
    # and a "no" is the tool working, not the model being wrong — on one run four of eight
    # so-called wrong claims were `hanging` probes that came back negative and were then
    # correctly left out of the answer. Counting those as errors measured the model as worse
    # behaved than it was, which is no basis for tuning a prompt. Every other motif names the
    # squares of a specific relation, which reads as a claim.
    if str(args.get("motif") or "") == "hanging":
        return out
    # A repeat settles nothing new. `verify.repeat_guard` hands the original answer back in full, so
    # its verdict line and its per-claim lines are still in the reply and would be counted a
    # second time — the same claims scored once per time the model asked. Measured on `001aK`
    # before the guard came back: nineteen refutations from three distinct questions.
    if reply.startswith("ALREADY ANSWERED"):
        return out
    # Split the same way `verify` splits it, so the two cannot disagree about what counts as a
    # claim. A bare square is a question only when it was written outside a White:/Black: group;
    # inside one it is a pawn, which is what algebraic notation means by a square with no letter
    # (see `verify._piece_claim`). That cannot be read off the reply — `f2: empty` looks the same
    # either way — so the grouping is recovered from the arguments, exactly as `verify` had it.
    grouped = verify.grouped_claims(str(args.get("claims") or ""))
    questions = {
        text.strip()
        for text, colour in grouped
        if colour is None and _BARE_SQUARE.match(text.strip())
    }
    claimed = [text for text, _ in grouped]
    if not claimed:  # check_motif: one claim, and its verdict is the claim's
        if verdict in ("confirmed", "refuted"):
            out["right" if verdict == "confirmed" else "wrong"] += 1
        return out
    asked = 0
    for line in reply.splitlines():
        if not line.startswith("  ") or ": " not in line:
            continue
        head, said = line[2:].split(": ", 1)
        # Which claim it was, not what the tool answered. `verify` replies to a bare square
        # (`e4`) and to a refuted piece claim (`Rd3`) in the same words — "a White queen",
        # "empty" — because both are just the square's contents. Reading the answer therefore
        # cannot tell a question from a refutation, and scoring off it counted every wrong
        # piece placement as a square the model had merely asked about: on `000h0` the tool
        # said "16 claims, 1 wrong" and this scored 0 wrong. That is the one failure the arm
        # exists to measure, so it silently zeroed the headline number. The claim's head is
        # the only thing that distinguishes them, exactly as `verify._piece_claim` decides it.
        if head in questions:
            asked += 1  # an ungrouped bare square: answered, never scored
            continue
        out[
            "unreadable"
            if "not a claim" in said or "is not a piece letter" in said
            else "wrong"
        ] += 1
    out["right"] = max(0, len(claimed) - asked - out["wrong"] - out["unreadable"])
    return out


def _spread(counts: list[int]) -> dict[str, float]:
    """mean/median/max over per-position counts — one number hides a bimodal run."""
    if not counts:
        return {"mean": 0.0, "median": 0.0, "max": 0}
    return {
        "mean": round(statistics.mean(counts), 2),
        "median": statistics.median(counts),
        "max": max(counts),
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
    # Only for runs that had tools, so a run.py or batch.py summary keeps the shape it has
    # always had rather than gaining a block of zeroes describing something it never did.
    if any(r.get("meta", {}).get("tool_calls") for r in results):
        summary["tools"] = tool_stats(results)
    if extra:
        summary.update(extra)
    return summary
