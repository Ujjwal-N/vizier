# The removed prompt arms — `inline` and `hint`, and how to rebuild them

> **Read against a changed `prompt.py`.** The rebuild instructions below describe the prompt
> as it stood on 2026-08-11. On 2026-08-13 the commit-then-check discipline was removed and
> `_LINE_RULES` — referenced throughout this file — was replaced by `_CLAIM_RULES`, a rule
> that requires a claim to be *checked* rather than forbidding it outright (see README, "the
> checking tools"). The hunks here still name the right places; the surrounding text is not
> what is in the file now. `hint`'s caveat is unaffected and still holds.

Both removed on 2026-08-11, the day `mode="tool"` was wired into `generate.py`. Neither was
**ever committed** — they existed only in the working tree and the index — so git has nothing
to `revert` to and this file is the only record. Prompt text is reproduced verbatim, because
that text was tuned against model failures over many runs and paraphrasing it would lose
exactly the part that was hard to get right.

**What the four arms were.** Four ways the engine's facts could reach the model, selected by
`prompt.playout_prompt(..., mode=...)`:

| mode | position note | the line | status |
|---|---|---|---|
| `tool` | yes | two callables; it must commit before it may call | **kept** (now four, no ordering) |
| `inline` | yes | pasted into the prompt, visible from the first token | removed, §2–§6 |
| `hint` | yes | none at all | removed, §7 |
| `off` | no | none — `prompt.build_messages(fen)`, the harness's own prompt | **kept** |

What survives is the experiment and its control, and nothing in between.

**Why `inline` went.** It and `tool` gave the model *identical information*; the only
difference was when it arrived, and whether the model had committed first. That was the point
of it — it isolated the commit-then-check discipline from the content of the line. But `tool`
is the arm the prompt is written around, and `inline` cannot express that design: the line is
in context from the first token, so "decide before you look" is unenforceable. The Batch API
argument that used to justify keeping it (a batch cannot run a tool loop, so `inline` was the
only batchable way to deliver a line) stopped being a reason once tool mode was accepted as
sync-only.

**Why `hint` went.** It was the ablation between `tool` and `off`: the position note with no
line, which is the only way to ask what the note alone is worth. Removing it is a real loss of
attribution — a `tool`-over-`off` gap can now be caused by the note, by the line, or by the
commit-then-check flow, and there is no arm that separates them. It went because it is a
diagnostic rather than a deliverable, and the note is cheap enough (one or two sentences,
often empty) that it was never the suspected variable. Rebuilding it is §7 and is small.

---

## 1. What to restore, and where

Four files. Nothing else referenced either arm.

| File | Hunk |
|---|---|
| `prompt.py` | `_INLINE_FLOW`, the `elif mode == "inline"` branch, the `best_moves`/`line` parameters, the `mode` parameter itself, two `("tool", "inline")` membership tests |
| `viewer.py` | `"inline"` in `PLAYGROUND_MODES` and its comment line |
| `generate.py` | `"inline"` in `MODES`, and its default |
| `static/index.html` | one clause of the playground help text |

The playground's mode buttons are rendered from whatever `/api/playground/spec` returns
(`s.modes` → `pgModes` in `static/app.js`), so the UI needs no change beyond the help text —
putting `"inline"` back in `PLAYGROUND_MODES` makes the button reappear.

## 2. `prompt.py` — the prompt text, verbatim

```python
_INLINE_FLOW = """Read that against what you decided. Where your reasoning does not match it, \
change your thinking rather than defending your move."""
```

Two sentences, and both are load-bearing. "Read that against what you decided" is the only
thing in the arm that asks for a prior decision at all — without it the model treats the
pasted line as the premise and never forms its own view, which makes the arm a
line-summarisation task rather than a chess task. "Change your thinking rather than defending
your move" is the counterpart to `_TOOL_FLOW`'s *"If the engine's move is not the one you
picked, work out what you missed and answer with theirs"*: a model shown a disagreeing line
argues with it by default.

## 3. `prompt.py` — the composition, verbatim

`playout_prompt`'s signature, with the two parameters that only `inline` used:

```python
def playout_prompt(
    fen: str,
    character: Mapping[str, str],
    *,
    mode: str = "tool",
    best_moves: str = "",
    line: str = "",
) -> str:
    """The composed prompt for one position.

    `mode` decides how the line reaches the model, and is the experiment:
      tool    it must call for it, so the first pass is made without it
      inline  `best_moves` and `line` are pasted in, visible from the first token
      hint    the note only, no line at all — what the hint alone is worth
    The fourth arm, no note and no line, is `template()` above: the harness's own prompt,
    used unchanged so the baseline is the real baseline rather than a restatement of it."""
```

and the branch itself, in place among the blocks:

```python
    blocks = [_OPENING, f"FEN: {fen}"]
    if (note := position_note(character)):
        blocks.append(note)
    blocks.append(_DECIDE)
    # What the line is worth here is said in both arms and in the same words, because it is a
    # fact about the position rather than about how the line arrived.
    framing = {"calm": _LINE_IS_CALM, "sharp": _LINE_IS_SHARP}.get(
        character.get("calculation", ""), "")
    if mode == "tool":
        blocks.append(_TOOL_FLOW)
        if framing:
            blocks.append(framing)
    elif mode == "inline":
        if best_moves:
            blocks.append(f"The engine plays:\n{best_moves}")
        if line:
            blocks.append(f"And this is how it continues:\n{line}")
        blocks.append(_INLINE_FLOW)
        if framing:
            blocks.append(framing)
    blocks.append(_ANSWER)
    if mode in ("tool", "inline"):
        blocks.append(_LINE_RULES)
    return "\n\n".join(blocks)
```

Three details worth keeping if this is rebuilt:

- **The two headings are prose, not labels.** `The engine plays:` and `And this is how it
  continues:` — not `BEST MOVES:` / `LINE:`. The prompt is written as a coach speaking, and a
  shouted field name in the middle of it reads as machine output the model then quotes back.
- **`framing` is shared with `tool`, deliberately.** `_LINE_IS_CALM` / `_LINE_IS_SHARP` say
  what the line *is worth* in this position, which is a fact about the position and not about
  how the line arrived, so both arms get the same words. If they diverged, an `inline`-vs-`tool`
  difference could be an artefact of the framing rather than of the arm.
- **`_LINE_RULES` applies to both arms** for the same reason: a line in the context is a line
  the model will extend, however it got there. The membership test `mode in ("tool", "inline")`
  is what excludes `hint` and `off`, where there is nothing to ground against and the rule would
  forbid naming the very move being recommended.

## 4. `viewer.py` — the playground

```python
# How the model gets the line, and the whole experiment in four settings.
#   tool   - it must call for it; its first pass is made without the line
#   inline - the moves and the line are pasted in, visible from the first token
#   hint   - the position note only, no line at all: what the hint alone is worth
#   off    - neither, on the harness's own prompt: the baseline the others must beat
PLAYGROUND_MODES = ("tool", "inline", "hint", "off")
```

`_pg_run` needs no branch of its own — it already computes `moves_text` and `text` in every
mode for the playout tab, and passes both to `playout_prompt` unconditionally:

```python
sent = prompt.playout_prompt(
    fen, reading, mode=mode, best_moves=moves_text, line=text,
)
```

## 5. `generate.py`

```python
MODES = ("tool", "inline", "hint", "off")
```

and in `build_prompt`, the same unconditional pass-through:

```python
text = prompt.playout_prompt(
    fen,
    cast("Mapping[str, str]", got["character"]),
    mode=mode,
    best_moves=str(moves["text"]),
    line=str(got["line"]),
)
```

## 6. `static/index.html`

The clause removed from the playground help paragraph:

```html
<b>inline</b> puts both in the prompt, visible from the first token;
```

and `hint`'s, which also named the mode in the playout tab's disclaimer:

```html
<b>hint</b> gives the note and no line, which is how you ask what the note alone is worth;
...
<div class="hint" x-show="r.playout?.mode === 'off' || r.playout?.mode === 'hint'">
```

---

## 7. `hint`, specifically

`hint` needed no code of its own anywhere. It was the *absence* of the two `mode == "tool"`
tests in `playout_prompt` — the note is emitted before them and the answer block after them,
so a mode that matched neither branch produced exactly "the note and nothing else". To restore
it: put `"hint"` back in `MODES` and `PLAYGROUND_MODES`, restore the `mode` parameter on
`playout_prompt`, and gate `_TOOL_FLOW` + `framing` + `_LINE_RULES` on `mode == "tool"` as
shown in §3. Nothing else. In `generate.py` a `hint` position still calls `playout.bundle`,
because `character` comes out of the tree — the note is not free, it just does not reach the
prompt as a line.

The one thing to be careful of when rebuilding: **`hint` must not get `_LINE_RULES`.** The
rule is *"only moves you were explicitly given may appear anywhere in your answer"*, and a
`hint` position is given no moves at all, so applying it forbids naming the very move being
recommended. That is why the membership test existed rather than a simple "if there is a line".

## 8. The batch path, removed with them

`generate.py` had `--submit {interactive,batch}`; the batch half went at the same time,
because with `inline` and `hint` gone the only arm it could serve was `off`, and
`batch.py submit --dataset <name> --model <alias>` is already exactly that. `_submit_batch`
mirrored `batch.py`'s payload, wrote the same `pending.json`, and was finalized with the same
`batch.py fetch <run_dir>`.

Its one piece of knowledge worth keeping is the pre-flight. It summed `client.models
.count_tokens(...)` over every prompt and printed the total before calling `batches.create`,
because the tier-1 **enqueued-token** cap is per model and is the limit a full-corpus
submission actually hits: 10 M for `flash-lite`, 5 M for `pro`, **3 M for
`gemini-3.5-flash`**. An `inline` prompt measured ~1,057 tokens, so the 1,995-position corpus
was ~2.24 M — 1.3x headroom on flash, which is close enough that a slightly longer prompt
crosses it. `count_tokens` is free and non-generative, so checking costs nothing.

(The published concurrency figure, for the batch API only, is 100 concurrent batch *jobs*.
The sync path has no documented concurrency limit at all — it is RPM/TPM/RPD and spend.)

## 9. What was never measured

Both arms were built and run in the playground, but **no full-corpus comparison of any pair
was ever completed** — there is no result here saying which won. If `inline` is rebuilt, that
comparison is the reason to do it, and it is worth running before further prompt tuning:
`tool`'s extra round trip is only worth its cost if commit-then-check actually beats
same-information-up-front. The `hint` arm is what would tell you whether any gap is the note
or the line.
