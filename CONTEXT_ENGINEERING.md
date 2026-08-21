# Context engineering: the arc

What it took to get a language model to describe a chess position correctly, in order, with
the numbers that survived checking.

## What counts as a number here

Figures here fall into three kinds, and each is labelled.

**Reproducible** — derivable from what is committed (`data/runs/`, the source), and carrying the
command that regenerates it. Anything not marked otherwise is this, and every such command in
this document has been run against the current contents of `data/runs/`.

**Remembered** — from a live API session or an experimental run whose artifacts are not in this
repository. These are cited where the argument needs them, always with an explicit note saying so
and saying what the committed data does and does not corroborate. They are not load-bearing on
their own: where a remembered figure supports a conclusion, the conclusion is stated so that it
survives the figure being somewhat wrong. The caching subsection, the per-request input sequence,
and the batching experiment are the three places this happens.

**Recorded but unreproducible** — figures that exist only in code comments, with no surviving
artifact and no way to check them. Listed at the end and *not* cited in the argument.

That taxonomy is the point: the harness accumulated a lot of remembered numbers, and a meaningful
fraction of them do not survive being checked. What follows is what survived, plus an honest
label on what did not.

One worked example of why. `inference.py`'s `_ThinkingConfig`, `_tool_loop` docstring and `done`,
together with `generate._work`, describe position `001u3` as *"65,715 output tokens against 344
thinking ones"*. The committed rows for `001u3`
say `thinking=62,914, output=2,618` — the same order of magnitude with the two halves
transposed. The comment describes a tool-arm run whose trace is not in the repository; the
occurrence that *is* committed is a baseline run. Both may be true. Only one is checkable, and
only that one appears below.

---

## Stage 0 — the baseline, and what it could not do

A single request per position: FEN in, an XML answer out with two to four candidate moves and
a justification for each.

    median 319 input tokens, 2,805 generated, 3,129.5 total per position   (n = 2,140)

```
python - <<'PY'
import json, glob, statistics as st
inp, gen, tot = [], [], []
for f in sorted(glob.glob('data/runs/*/summary.json')):
    d = json.load(open(f))
    # `playout_mode` is top-level in summary.json, and unset on every baseline run.
    if d.get("model") != "gemini-flash" or d.get("playout_mode"): continue
    for l in open(f.replace("summary.json", "results.jsonl")):
        if not l.strip(): continue
        m = json.loads(l).get("meta") or {}
        if m.get("input_tokens") is None: continue
        inp.append(m["input_tokens"])
        gen.append((m.get("output_tokens") or 0) + (m.get("thinking_tokens") or 0))
        tot.append(m.get("total_tokens") or 0)
print(len(inp), st.median(inp), st.median(gen), st.median(tot))
PY
```

The failure this arm could not fix is **runaway reasoning**, and it is bimodal rather than
continuous. Scope: the 5,142 committed **baseline** positions (`playout_mode` unset in
`summary.json`) that carry a token count — which excludes the 37 rows whose request errored out
and generated nothing, and 120 rows from three early runs that recorded no usage at all. Tool-arm
positions are not in this table.

| generated tokens | positions | parsed |
|---|---|---|
| < 8k | 4,963 | 99.96% (2 fail) |
| 8–12k | 84 | 100% |
| 12–20k | 42 | 100% |
| 20–40k | 10 | 100% |
| **40–60k** | **0** | — |
| 60k+ | 43 | **79%** (9 fail) |

Two populations with an empty band between them. **Nine of the eleven parse failures in this
scope live in the upper one, and the other two are not runaways at all**: both are `gemma2b`
stopping dead on its own 4,096-token ceiling, a different model against a different limit. On the
gemini models this dial is actually sized for, the split is clean — 9 failures in the 179
positions at 8k or above, 0 in the 2,713 below it.

That is the measurement behind `MAX_TOKENS_PER_POSITION`, though not quite in the form "put the
cap in the gap": the gap sits at 40–60k and the shipped value is **16,000**. What the empty band
establishes is that the runaways are a *separate population* parked at the API's own ~65k ceiling
rather than the tail of a continuum, so a cap is aimed at a group with a floor rather than at a
smooth distribution — and everything below that floor is a truncation the cap did not need to
make. The choice is then purely how much collateral to accept, and the counts are one-sided
(gemini baseline positions, n = 2,892):

| cap | positions truncated | of which are the 43 runaways | positions broken that would have answered |
|---|---|---|---|
| 8,000 | 179 | 43 | 136 |
| 16,000 | 69 | 43 | 26 |

Both catch every runaway, because every runaway is above 60k. 16,000 catches them for 26
casualties instead of 136, and that is the whole argument for the shipped number.

```
python - <<'PY'
import json, glob, collections
band = lambda g: ("<8k" if g < 8000 else "8-12k" if g < 12000 else "12-20k" if g < 20000
                  else "20-40k" if g < 40000 else "40-60k" if g < 60000 else "60k+")
n, ok = collections.Counter(), collections.Counter()
for f in sorted(glob.glob('data/runs/*/summary.json')):
    d = json.load(open(f))
    if d.get("playout_mode"): continue          # baseline only; tool runs set this
    for l in open(f.replace("summary.json", "results.jsonl")):
        if not l.strip(): continue
        r = json.loads(l); m = r.get("meta") or {}
        if m.get("output_tokens") is None: continue   # drops the 37 errored + 120 usage-less rows
        b = band(m["output_tokens"] + (m.get("thinking_tokens") or 0))
        n[b] += 1; ok[b] += bool(r.get("parse_ok"))
for b in ("<8k", "8-12k", "12-20k", "20-40k", "40-60k", "60k+"):
    print(f"{b:8s} {n[b]:5d} {ok[b]:5d} parsed, {n[b]-ok[b]} fail")
print("total", sum(n.values()))
PY
```

*(For the gemini-only counts in the cap table, add `d.get("provider") != "gemini"` to the skip
condition; `config.py`'s `MAX_TOKENS_PER_POSITION` comment records the same figures on that
scope. Above 8k the two scopes coincide — no non-gemini baseline position has ever generated
8,000 tokens — so only the `< 8k` row moves, from 4,963 to 2,713.)*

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

> **Superseded 2026-08-21, and the arc is the point.** `check_board` is no longer offered to
> the model and no tool takes a `fen` any more; the board is *given* — in the prompt beside the
> FEN, and by `get_piece_positions` for any position the line reaches. Measured on 20 positions:
> input per position 36,672 -> 21,470 median, no round anywhere over 2,000 generated tokens
> against a 7,938 worst case, $0.106 -> $0.072 a position. What that bought is the failure this
> whole document is about; what it cost is the board-accuracy metric, since the model no longer
> asserts the board and so cannot be scored on it. The numbers below all predate the change and
> describe the four-tool design as it stood.

The design decision that matters: **the tools adjudicate claims, they never volunteer facts.**
The model states what it believes; the tool returns `CONFIRMED` / `REFUTED` / `ERROR`. It can
never read the analysis off the tool, so the reasoning stays the model's own.

Corpus: 80 recorded positions (20 distinct, run four times), 651 tool calls of which 491 are
checking calls. The tool-behaviour figures further down are stated over the first two run-pairs
(`20260814_*`, 40 positions), which is where that analysis was done; where a figure says 40, that
is the scope, and it is named each time.

```
python -c "
import json,glob
n=c=k=0
for f in glob.glob('data/runs/*/results.jsonl'):
    for l in open(f):
        if not l.strip(): continue
        calls=(json.loads(l)['meta'] or {}).get('tool_calls')
        if calls is None: continue
        n+=1; c+=len(calls)
        k+=sum(1 for x in calls if x.get('name') in ('check_board','check_motif'))
print(n,'positions,',c,'calls,',k,'checking')"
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

    tool declarations: 5,139 bytes, byte-identical across positions
                       (1,329 tokens — remembered, see below)

The byte count reproduces from the script below. **The token count does not**: nothing in
`data/runs/` records the size of the declaration block on its own, and converting bytes to tokens
needs a `count_tokens` call against the API. 1,329 is a remembered figure from that call; the
bytes-per-token ratio it implies (3.87) is unremarkable, but it has not been re-checked here and
is cited only for scale.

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

Of 45 off-line refusals in the 40 `20260814_*` positions, **39 name no divergence** — they are sequences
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

**`ALREADY ANSWERED` — built, then removed.** An identical repeated call used to be refused
with the first answer quoted back and the question declared settled: the tools are pure functions
of (position, claim), so the second answer is provably the first. It was removed on 2026-08-21
after watching what it caused. A model told its question is closed does not move on, it works
around the check — recorded reasoning: *"the tool thinks this is a duplicate request, even though
the FEN is different ... My initial thought is to either tweak the claims I'm making, add a dummy
move to force a re-evaluation."* A dummy ply changes which position is checked, so the answer
stops describing the claim. The key made it worse: `fen` was excluded from it, so two calls about
genuinely different positions collided. Loops are bounded by `MAX_TOOL_ROUNDS` and the token
budget, which cost nothing when things go well; this cost a model its way forward.

**`FunctionCallingConfigMode.NONE` on the final turn** — the model is forced to answer with
function calling *forbidden* rather than *absent*. Withdrawing the tools (`tools=None`) after a
tool conversation is a documented google-genai failure (googleapis/python-genai#1818): the model
keeps emitting calls with no declarations to match them against, and the turn returns no text.

A finding worth recording: **#1818's own suggested workaround is wrong.** It advises setting
`automatic_function_calling = None`; the SDK treats unset as *enabled* with ten remote calls
(`should_disable_afc`: "Default to enable AFC if not specified"), which is the condition the
issue is about. The correct form is `AutomaticFunctionCallingConfig(disable=True)`.

The forced answer turn is not a rare backstop: **8 of the 40 `20260814_*` positions** take it
(10 of all 80 committed tool positions).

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
| **input ÷ total, at the median position** | **10%** | **87%** | |

*(n = 2,140 baseline and the 40 `20260814_*` tool positions, `gemini-flash`, medians. Group by
`summary.json`'s top-level `playout_mode`. Over all 80 committed tool positions the tool column
reads 4,765.5 / 37,840.5 / 42,798.5 — lower, because the later runs ran shorter, and the shape of the
comparison is unchanged. Note `generated_tokens` exists only on tool rows — computing it as
`thinking_tokens + output_tokens` is what makes the two arms comparable, and falling back to
`output_tokens` silently drops ~2,400 thinking tokens per baseline position.)*

*(The last row is a ratio of the two medians above it, not a measured share of aggregate spend;
the medians are taken independently, so input and generated do not sum to total. Summing actual
tokens over the same two scopes gives **6.9%** and **89.4%**. Both say the same thing — the
composition inverts — and the aggregate figures are the ones to quote for cost.)*

That table is the central result of the cost work. **The model does not do much more work with
tools than without** — generation rises 1.8×, from roughly 2,800 tokens to roughly 5,000. What
explodes is input, 131.7×, and input is not new content: it is the same conversation re-sent
once per round. The composition of the bill inverts, from 7% input to 89%.

**131× is not "the prompt grows 131×".** Two things are happening, and both matter. The sequence
below is the per-request input for one real 12-round position, kept verbatim because it is the
thing everything else in this section is derived from — but it is a **remembered figure, from a
run that is not in this repository**, and by the rule at the top of this document it should be
read as such.

Nothing committed matches it. No row in `data/runs/` has `input_tokens == 57,922`, and the nine
committed 12-round positions run 70,019 to 86,786 — the shape is right and the level is low,
consistent with a shorter prompt or a smaller playout note at the time it was taken. Nor could a
committed row reproduce it even in principle: only the position *total* is stored, never the
per-round split, so the sequence is unrecoverable from these files regardless of which run it came
from. Everything derived from it below — the 3.2× growth, the 52% share, factors **A** and **B** —
inherits that status. The one figure in this block that *is* checkable is the round count's
relationship to input, and the table under "fewer round-trips" gives it on committed data.

    per-request input, one real position (remembered; run not in data/runs/):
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

**Everything in this subsection is a remembered figure.** The 4,096 threshold is the provider's
published number; the 2,031-token measurement, the six-request probe, the 6,510-token control,
the warm-up lag and the `tool_config` sequence below all come from a live API session whose
transcript is not in this repository. No script for them survives — the block that used to sit
here described one in prose rather than giving it, which is the failure mode this document's
opening rule exists to catch. They are stated because the conclusion they support (the invariant
prefix is too small, by roughly 2×, for cross-position caching to be reachable at all) does not
depend on any of them being precise, and re-deriving them costs paid API calls. They are not
reproducible from what is committed.

Within a position, caching does fire once the *conversation* crosses 4,096. Two further findings,
also from that session:

- **Warm-up lag.** Two byte-identical requests both return 0 cached; hits begin on the third or
  fourth repeat. A single cache miss therefore proves nothing about what changed.
- **`tool_config` does not invalidate.** Flipping to `NONE` and back across five requests gave
  `0 / 0 / 0 / 2557 / 4062` — the flips did not reset anything, and the largest hit came after
  two flips.

**A measurement bug that inverted the conclusion.** `cached_tokens` was recorded as the *last
round's* value against the *position's* input, so it reported a slice as if it were the whole.

The fix — summing `cached` across rounds like every other usage field — has since landed, and
**the four `20260819_*` runs postdate it**. They are the first committed evidence on this
question, and they say the effect is real:

| run | cached | input | share |
|---|---|---|---|
| `20260814_164150_puzzles-hard10` | 7,848 | 391,802 | 2.0% |
| `20260814_164150_smoke` | 26,956 | 469,503 | 5.7% |
| `20260814_170743_puzzles-hard10` | 21,169 | 444,955 | 4.8% |
| `20260814_170743_smoke` | 22,026 | 535,726 | 4.1% |
| `20260819_104604` | 52,976 | 358,880 | **14.8%** |
| `20260819_104933` | 28,554 | 295,220 | **9.7%** |
| `20260819_133159` | 77,633 | 416,132 | **18.7%** |
| `20260819_133333` | 84,218 | 431,295 | **19.5%** |

The four `20260814_*` runs predate the fix and read 2–6%; the four that postdate it read 10–20%,
pooling to **16.2%** of 1,501,527 input tokens. So within-position caching recovers something on
the order of a sixth of input, not the 4% the old field implied. The pre-fix runs remain
unrecoverable — the per-round values were never stored, only the last one — so their rows should
be read as a lower bound and never pooled with the rest.

```
python -c "
import json,glob
for f in sorted(glob.glob('data/runs/*/results.jsonl')):
    rs=[json.loads(l) for l in open(f) if l.strip()]
    ms=[r['meta'] for r in rs if (r.get('meta') or {}).get('tool_calls') is not None]
    if not ms: continue
    c=sum(m.get('cached_tokens') or 0 for m in ms); i=sum(m.get('input_tokens') or 0 for m in ms)
    print(f.split('/')[-2], c, i, '%.1f%%'%(100*c/i))"
```

`meta.input_tokens_first_round` is present on exactly the post-fix rows and absent on the rest,
which is the cheapest way to tell the two vintages apart without reading dates.

### What did work: fewer round-trips

Input is superlinear in rounds:

| rounds | mean input tokens |
|---|---|
| 3 | 12,381 |
| 6 | 30,301 |
| 9 | 48,954 |
| 12 | 75,915 |

```
python -c "
import json,glob,statistics as st,collections
by=collections.defaultdict(list)
for f in glob.glob('data/runs/20260814_*/results.jsonl'):
    for l in open(f):
        if not l.strip(): continue
        m=json.loads(l)['meta'] or {}
        if m.get('tool_rounds'): by[m['tool_rounds']].append(m['input_tokens'])
for k in (3,6,9,12): print(k, round(st.mean(by[k])))"
```

*(The 40 `20260814_*` positions. The same table over all 80 committed tool positions gives 12,832
/ 29,028 / 52,522 / 75,692 — the same curve, and the superlinearity does not depend on the
scope.)*

And the model almost never batches its checks — **1.04 calls per round** across those 40
positions (338 calls, 325 rounds), with 28 of 40 at exactly 1.0. The loop already bills several
calls in one model turn as one round, so this is pure headroom.

A controlled experiment (3 positions, two arms differing only in one sentence of `_TOOL_FLOW`,
sharing the same precomputed engine bundle). **These figures are remembered: the experiment's
runs are not in `data/runs/`** — no committed run has 113,938 or 88,830 summed input over these
three positions, and the four committed runs that contain all three give 84,776 / 74,518 / 74,392
/ 113,010 at 17 / 15 / 16 / 20 rounds, none of them either arm. The positions are committed under
other configurations; the paired arms are not.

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
  p50 of **40.0s** and p90 of 72.0s over all **80** committed tool positions — but the worst is
  **403.6s** (`001aK`), so the real headroom is 1.5×, not the 2.3× the earlier 257.4s worst case
  suggested. That 257.4s was the maximum over the first 40 positions only; the next 40 found a
  position 1.6× slower without the median moving at all, which is the argument for keeping the
  deadline well clear of the tail rather than snug against it. `config.py` records the same
  figures.
- `REQUEST_TIMEOUT_MS` (300,000) — against the 366 requests in the 40 `20260814_*` positions:
  p50 3.3s, p99 32.8s, max 145.1s, none over 300s. Over all 675 requests in the 80 committed tool
  positions the median is unchanged at 3.4s and the max is still 145.1s, but the p99 moves to
  78.9s: the tail thickened where the middle did not.

```
python -c "
import json,glob,statistics as st
s=[];rq=[]
for f in glob.glob('data/runs/*/results.jsonl'):
    for l in open(f):
        if not l.strip(): continue
        m=json.loads(l)['meta'] or {}
        if m.get('secs') is not None: s.append(m['secs'])
        rq+=m.get('round_secs') or []
print('positions',len(s),'p50 %.1f p90 %.1f max %.1f'%(st.median(s),st.quantiles(s,n=10)[8],max(s)))
print('requests',len(rq),'p50 %.1f p99 %.1f max %.1f'%(st.median(rq),st.quantiles(rq,n=100)[98],max(rq)))"
```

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

Eight runs store `meta.tool_calls` — the four `20260814_*` and the four `20260819_*`, 80 positions
between them, and they are exactly the runs with `playout_mode` set. Every earlier run's `meta`
holds token and finish fields only, and three of the earliest hold nothing at all. Any claim about
tool-calling behaviour before `20260814` is unverifiable by construction.
