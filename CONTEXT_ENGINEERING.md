# Context engineering: the arc

What it took to get a language model to describe a chess position correctly, in order, with
the numbers that survived checking.

## What counts as a number here

Every figure below is reproducible from what is committed to this repository — `data/runs/`,
the source, or a documented experiment whose script is given. Each carries the command that
regenerates it. Figures that exist only in code comments, with no surviving artifact, are
listed separately at the end under **Recorded but unreproducible** and are *not* cited in the
argument. That distinction is the point: the harness accumulated a lot of remembered numbers,
and a meaningful fraction of them do not survive being checked.

One worked example of why. `inference._spent` and `generate._work` both describe position
`001u3` as *"65,715 output tokens against 344 thinking ones"*. The committed rows for `001u3`
say `thinking=62,914, output=2,618` — the same order of magnitude with the two halves
transposed. The comment describes a tool-arm run whose trace is not in the repository; the
occurrence that *is* committed is a baseline run. Both may be true. Only one is checkable, and
only that one appears below.

---

## Stage 0 — the baseline, and what it could not do

A single request per position: FEN in, an XML answer out with two to four candidate moves and
a justification for each.

    median 319 input tokens, ~2,800 generated, ~3,100 total per position

```
python - <<'PY'
import json, glob, statistics as st
for f in sorted(glob.glob('data/runs/*/summary.json')):
    d = json.load(open(f))
    if d.get("model") != "gemini-flash" or (d.get("extra") or {}).get("playout_mode"): continue
    rows = [json.loads(l) for l in open(f.replace("summary.json","results.jsonl")) if l.strip()]
    tot = [r["meta"].get("total_tokens") or 0 for r in rows if r.get("meta")]
    if any(tot): print(f.split('/')[-2], st.median(tot))
PY
```

The failure this arm could not fix is **runaway reasoning**, and it is bimodal rather than
continuous. Over 5,182 committed baseline positions:

| generated tokens | positions | parsed |
|---|---|---|
| < 8k | 5,001 | 100% |
| 8–12k | 85 | 100% |
| 12–20k | 43 | 100% |
| 20–40k | 10 | 100% |
| **40–60k** | **0** | — |
| 60k+ | 43 | **79%** |

Two populations with an empty band between them, and **every parse failure lives in the upper
one**. This is the measurement that set `MAX_TOKENS_PER_POSITION`: a cap has to land inside the
gap. At 8,000 it would truncate 138 positions to catch 43; the gap is where it costs least.

```
# reproduce: the script in this repo's review log, or filter data/runs/*/results.jsonl
# by meta.generated_tokens with playout_mode unset
```

---

## Stage 1 — playout: give the model the calculation

The first intervention was not about the prompt. It was about *what the model is asked to do*.
A language model asked to find the best move must calculate; a language model handed a
calculated line only has to explain it. So `playout.py` plays each position forward with
Stockfish until it goes quiet, and the model is given that line.

This moved the failure rather than removing it. The content became right — the model was
describing the engine's actual continuation — but it still described **boards** wrongly:
a knight on the square next to where it stood, a fork against a piece that had moved, a mate
the king walks out of.

The external result that framed the next stage (**not our measurement**, cited as literature):
ChessQA (arXiv 2510.23948) reports that supplying piece arrangements in the prompt lifts
Claude 3.5 Haiku 14.5% → 23.5% and Gemini 2.5 Flash 24.1% → 31.0%, i.e. that the loss is
perception rather than reasoning.

---

## Stage 2 — tools: let the model check its own claims

Four zero-to-few-argument callables, closed over one position: `get_best_moves` and
`get_critical_line` (the engine facts, mandatory), `check_board` and `check_motif` (claim
adjudication, optional and repeatable).

The design decision that matters: **the tools adjudicate claims, they never volunteer facts.**
The model states what it believes; the tool returns `CONFIRMED` / `REFUTED` / `ERROR`. It can
never read the analysis off the tool, so the reasoning stays the model's own.

Corpus: 40 recorded positions (20 distinct, run twice), 338 tool calls of which 258 are
checking calls.

```
python -c "
import json,glob
n=c=0
for f in glob.glob('data/runs/20260814_*/results.jsonl'):
    for l in open(f):
        if l.strip():
            calls=(json.loads(l)['meta'] or {}).get('tool_calls') or []
            n+=1; c+=len(calls)
print(n,'positions,',c,'calls')"
```

---

## Stage 3 — the interface fought back

Three classes of problem, all of them about the *call* rather than the chess.

**Type annotations that break the SDK.** Declaring `motif` as a `Literal[...]` compiles to a
proper schema enum — the better contract — but `google-genai` then invokes through
`isinstance(value, annotation)` (`_extra_utils.py:275`), where a subscripted generic raises.
Every call returns a Python `TypeError` string where the answer should be, the SDK swallows it,
and the first signal is a paid run. Still present in 2.10.0. The vocabulary is enforced at
runtime instead, and documented in the docstring the model reads.

**Spelling is not chess.** `normalise_motif` maps `"Fork"`, `"pins"`, `"discovered check"`,
`"double-check"`, `"en prise"`, `"undefended"`, `"loose"` onto the seven canonical names.
Rejecting them "tells a model its chess is wrong when only its spelling was."

**The tool descriptions are the whole channel.** `FunctionDeclaration.from_callable_with_api_option`
sends the *entire* docstring as the tool description and gives every parameter a bare `STRING`
type with `description=None`. There is no `Args:` section the SDK will split out — argument
semantics have to live in prose, and every character ships on every round.

    tool declarations: 5,139 bytes / 1,329 tokens, byte-identical across positions

```
python -c "
import chess, prompt
from google.genai import types
d=[types.FunctionDeclaration.from_callable_with_api_option(callable=f).model_dump_json(exclude_none=True)
   for f in prompt.playout_tools(chess.STARTING_FEN,'e4','1. e4 *')]
print(sum(len(x) for x in d),'bytes')"
```

---

## Stage 4 — refusing to answer, on purpose

Giving a model checking tools makes it check. It also makes it *calculate*, which is the thing
the engine line exists to prevent. Three refusals were added, each answering an observed
failure:

**`OVERCALCULATING`** — a check about a position more than `OFF_LINE_BUFFER = 2` plies off the
given line is refused rather than answered. Verifying a line the model invented would make the
tool an oracle for its own calculation.

Of 45 off-line refusals in the recorded runs, **39 name no divergence** — they are sequences
that matched the line at no ply at all.

```
python -c "
import json,glob
t=n=0
for f in glob.glob('data/runs/20260814_*/results.jsonl'):
    for l in open(f):
        if not l.strip(): continue
        for c in (json.loads(l)['meta'] or {}).get('tool_calls') or []:
            r=str(c.get('response',''))
            if r.startswith('OVERCALCULATING'): t+=1; n+= 'which plays' in r
print(t,'refusals,',t-n,'name no divergence')"
```

**`ALREADY ANSWERED`** — an identical repeated call returns the first answer and says the
question is settled. The tools are pure functions of (position, claim), so the second answer is
provably the first; answering again is how an agent loop starts. The reply still carries the
original verdict, so a model that batches a duplicate is not left with nothing.

**`FunctionCallingConfigMode.NONE` on the final turn** — the model is forced to answer with
function calling *forbidden* rather than *absent*. Withdrawing the tools (`tools=None`) after a
tool conversation is a documented google-genai failure (googleapis/python-genai#1818): the model
keeps emitting calls with no declarations to match them against, and the turn returns no text.

A finding worth recording: **#1818's own suggested workaround is wrong.** It advises setting
`automatic_function_calling = None`; the SDK treats unset as *enabled* with ten remote calls
(`should_disable_afc`: "Default to enable AFC if not specified"), which is the condition the
issue is about. The correct form is `AutomaticFunctionCallingConfig(disable=True)`.

The forced answer turn is not a rare backstop: **8 of 40 positions** take it.

---

## Stage 5 — instruction calibration

Where to be strict and where to leave room turned out to be per-rule, not global.

**Strict, because the failure is silent.** Claims must be checked before assertion; a refuted
claim is dropped, not repaired into something adjacent and asserted unchecked.

**Loose, because strictness costs a round and teaches nothing.** Move arguments are accepted as
bare SAN, with move numbers, comma-separated, with annotations (`h6!?`), with PGN comments, as
UCI, or with ragged whitespace. Claim strings are accepted grouped (`White: Kg1, Qb3; Black:
Ke8`), ungrouped, lower-cased, or as a bare square (which asks rather than claims).

**Qualified deliberately.** The notation-length rule sits alone, not in a paragraph with a
grounding rule, because a length limit sharing space with a grounding rule reads as one to
trade off against the other.

**Position-dependent.** The same PGN means different things out of a calm position and a sharp
one, so `_LINE_IS_CALM` / `_LINE_IS_SHARP` say which — without ever naming a move.

---

## Stage 6 — cost, and the fight to get it down

Tools made the harness **~15× more expensive per position**, and the increase is almost
entirely re-sent context rather than model work.

| | baseline | tool arm | multiple |
|---|---|---|---|
| median generated tokens (thinking + visible) | 2,805 | 4,985 | **1.8×** |
| median input tokens | 319 | 42,012 | **131.7×** |
| median total tokens | 3,130 | 48,294 | 15.4× |
| **input as a share of the bill** | **10%** | **87%** | |

*(n = 2,140 baseline and 40 tool positions, `gemini-flash`, medians. Group by `summary.json`'s
top-level `playout_mode`. Note `generated_tokens` exists only on tool rows — computing it as
`thinking_tokens + output_tokens` is what makes the two arms comparable, and falling back to
`output_tokens` silently drops ~2,400 thinking tokens per baseline position.)*

That table is the central result of the cost work. **The model does not do much more work with
tools than without** — generation rises 1.8×, from roughly 2,800 tokens to roughly 5,000. What
explodes is input, 131.7×, and input is not new content: it is the same conversation re-sent
once per round. The composition of the bill inverts, from 10% input to 87%.

**131× is not "the prompt grows 131×".** Two things are happening, and both matter. This is
the measured per-request input for one real 12-round position — the raw sequence, because it is
the thing everything else in this section is derived from:

    per-request input, one real position:
    [2296, 2754, 3449, 3792, 4169, 4475, 5124, 5475, 5973, 6357, 6730, 7328]

    mean growth per round    457 tokens
    end-to-end growth        3.2× (2,296 → 7,328)
    sum billed              57,922
    if it never grew        27,552  (12 × 2,296)
    ⇒ growth is             52% of billed input

**The context does grow substantially** — it more than triples across the position, and that
growth accounts for **over half** of everything billed. The remaining 48% is the flat prefix
being re-sent regardless. So the cost is not "a big prompt sent repeatedly" *or* "a conversation
that balloons"; it is both, compounding: you are billed the area under that curve, and the curve
slopes up.

It factors as:

| factor | | |
|---|---|---|
| **A** — the prompt itself got bigger | 319 → 2,296 | **7.2×** (playout note + 1,329 tokens of tool declarations) |
| **B** — re-sent, accumulating | 2,296 → 57,922 summed | **25.2×** at 12 rounds |
| product | | **182×** at 12 rounds, **131×** at the median 8 |

The two have different fixes, which is why round count is the lever: halving rounds roughly
halves **B**, while shrinking the prompt only touches **A**.

### Most of what is generated is not the answer

Of the ~5,000 tokens a tool position generates, only the final XML block is a deliverable.
The rest is hidden reasoning and the function calls emitted mid-loop, both billed as generation.
So the useful fraction is small on both arms and smaller with tools — a position pays roughly
48,000 tokens to produce an answer of a few hundred.

This is the trade the harness exists to measure: not whether tools make the model think harder
(they barely do), but whether the protocol overhead buys a better answer.

### What did not work: prefix caching

The obvious lever was implicit caching. It does not apply, for a reason that is arithmetic
rather than tuning.

Gemini 3.5 Flash requires a **4,096-token minimum prefix** for an implicit cache hit. The
invariant content of this harness — every static prompt block plus all four tool declarations,
with no FEN and no position note — is **2,031 tokens**. Half the threshold. No reordering of
the prompt can create a shared prefix across positions, because there is not enough invariant
material to reach the floor.

Measured directly: six identical requests at exactly that size, **0 cached every time**, against
a 6,510-token control in the same session that cached from request 4 onward.

```
# scripts: see the review log. Six identical generate_content calls with contents =
# _OPENING + _DECIDE + _TOOL_FLOW + _ANSWER + _CLAIM_RULES and the four tools attached.
```

Within a position, caching does fire once the *conversation* crosses 4,096 — one 12-request
position cached 12,962 of 57,922 input tokens (**22.4%**). Two further findings:

- **Warm-up lag.** Two byte-identical requests both return 0 cached; hits begin on the third or
  fourth repeat. A single cache miss therefore proves nothing about what changed.
- **`tool_config` does not invalidate.** Flipping to `NONE` and back across five requests gave
  `0 / 0 / 0 / 2557 / 4062` — the flips did not reset anything, and the largest hit came after
  two flips.

**A measurement bug that inverted the conclusion.** `cached_tokens` was recorded as the *last
round's* value against the *position's* input. That reads as 4% where the summed figure is 22%.
Every committed run predates the fix and carries the understated number; it is not recoverable
from those files. Any caching figure must come from a fresh run.

### What did work: fewer round-trips

Input is superlinear in rounds:

| rounds | mean input tokens |
|---|---|
| 3 | 12,381 |
| 6 | 30,301 |
| 9 | 48,954 |
| 12 | 75,915 |

And the model almost never batches its checks — **1.04 calls per round** across 40 positions
(338 calls, 325 rounds), with 28 of 40 positions at exactly 1.0. The loop already bills several
calls in one model turn as one round, so this is pure headroom.

A controlled experiment (3 positions, two arms differing only in one sentence of `_TOOL_FLOW`,
sharing the same precomputed engine bundle):

| | baseline | batched | change |
|---|---|---|---|
| input tokens | 113,938 | 88,830 | **−22%** |
| rounds | 22 | 15 | −32% |
| calls/round | 1.14 | 1.47 | +29% |

**But the saving was not free, and the per-position detail is the finding:**

| position | distinct checks | rounds | input |
|---|---|---|---|
| `000h0` | 7 → **8** | 8 → 5 | −22% |
| `000jr` | 7 → 6 | 8 → 7 | −2% |
| `000qP` | 5 → **2** | 6 → 3 | −55% |

`000h0` verified *more* while costing less — batching working as intended. `000qP` collapsed to
two checks, and its 55% saving **is** that collapse, not an efficiency gain. The instruction
under test contained a cost argument (*"going one at a time only makes the position longer"*),
and the model economised on checking. The shipped version states the capability with an example
and makes no efficiency claim. n=3; this is a hypothesis about `000qP`, not a verified fix.

### Bounding rather than optimising

Since caching was unavailable, the remaining levers were bounds:

- `MAX_TOKENS_PER_POSITION` (16,000) — spent down across rounds, counting thinking and output
  together. Nothing is reserved and nothing is divided.
- `_ROUND_CEILING` (8,192) — no single round may take the whole position budget.
- `POSITION_DEADLINE_S` (600) — the only handle on *time*; a timed-out request generates nothing,
  so transport retries can burn hours without moving the token count. Sized against a measured
  p50 of 41.7s and worst-ever 257.4s over 40 positions.
- `REQUEST_TIMEOUT_MS` (300,000) — against 366 recorded requests: p50 3.3s, p99 32.7s, max 145.1s,
  none over 300s.

---

## Failure taxonomy, as measured

49 parse failures across all committed runs:

| cause | count |
|---|---|
| empty response after an API error | 37 |
| `MAX_TOKENS` truncation with text | 10 |
| text present, no answer found | 2 |

```
python -c "
import json,glob,collections
c=collections.Counter()
for f in glob.glob('data/runs/*/results.jsonl'):
    for l in open(f):
        if not l.strip(): continue
        r=json.loads(l)
        if r.get('parse_ok'): continue
        m=r.get('meta') or {}
        c[(bool((r.get('model_raw') or '').strip()), str(m.get('finish_reason')), bool(m.get('error')))]+=1
print(c)"
```

The distinction drives policy: a `MAX_TOKENS` cut-off is **our** artifact — we chose the ceiling
— so the position is retried. A parse failure is a property of the model, which this harness
exists to report, so it is recorded and never retried. Retrying until it parses would inflate
the number.

---

## Recorded but unreproducible

Present in code comments, with no surviving artifact in this repository. Listed for honesty; not
cited above.

- `001u3` as *"65,715 output tokens against 344 thinking ones"* — the committed rows for that
  position read `thinking=62,914, output=2,618`, the same magnitude transposed.
- *"36 of 45 sequences that were on the line"* refused by the pre-fix off-line check.
- *"86 of 613 claims came back inverted"*; *"a run still put 3 of 16 checks off it"*.
- `N7XFOnPO_59`'s *"a ninth that thought 5,445 tokens"* — the position's totals and its
  nine-entry `round_secs` (with a 19.77s outlier against ~3s) are committed and consistent, but
  the per-round split is not stored.
- ChessQA battery-detector agreement *"against all 100 released battery items"* — the corpus is
  not vendored and no test covers `batteries`.
- Engine micro-benchmarks: maia load time, thread/process scaling ratios, Stockfish spawn cost.

Only the four `20260814_*` runs store `meta.tool_calls` at all; every earlier run's `meta` holds
token and finish fields only. Any claim about tool-calling behaviour before that date is
unverifiable by construction.
