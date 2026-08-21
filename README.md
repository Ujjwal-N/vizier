# vizier

A local harness for evaluating small language models on real chess positions. It samples
positions from a Lichess game dump (or imports rated Lichess puzzles), asks a model for
candidate moves + human-style analysis in a fixed XML format, then scores each move
against ground truth. Two kinds of scoring: cheap structural checks (move **legality**;
whether the pick matches the **move actually played** / puzzle solution) and **objective
engine metrics** — every candidate is graded by Stockfish, yielding average centipawn
loss, mistake rate, and a Glicko-2 puzzle rating. Model output is set against three
non-LLM baselines annotated onto every position: the **human** move, **maia3** (a
human-move policy net), and **lc0** (a strong raw policy net). Runs local models (via MLX
on Apple Silicon) and the Gemini API through one interface, and ships a web viewer to
compare everything position-by-position.

## Pipeline

Each stage has a CLI entry point and reads the previous stage's output:

```
1. download.py     shards / puzzles / lc0 net ─────────►  data/games/, data/puzzles/, .lc0/
2. registry.py     sample + materialize positions ─────────►  data/positions/  (per-dataset parquet)
3. engines.py      annotate maia/lc0/sf moves + SF grades ─►  data/positions/<name>/engines.jsonl
4. run.py / batch  run a model over a dataset ─────────────►  data/runs/<ts>/  (results.jsonl + summary.json)
5. generate.py     same, but with playouts, N workers ──────►  data/runs/<ts>/
6. rescore.py      re-score existing runs in place          (optional; after a parser/legality fix)
7. viewer.py       browse positions, baselines + metrics    (local web UI)
   playout.py      play one position out until it goes quiet (library + CLI)
```

Datasets and runs are reproducible and join-able: every position carries its game/puzzle
metadata inline, and its engine annotations live in a FEN-keyed sidecar. `registry.py`
runs the engine annotation (step 3) automatically when a dataset is created; `engines.py`
is the standalone way to backfill or re-run it.

## Setup

- **Requirements:** `uv`, Python ≥ 3.14, Apple Silicon (for the local MLX + maia models).
- **Install:** `uv sync` (deps are declared in `pyproject.toml`; `maia3` is pulled from
  git). `maia3` weights download on first use.
- **Engine binaries (for `engines.py` annotation):** `stockfish` and `lc0` on `PATH`
  (`brew install stockfish lc0`), or point `VIZIER_STOCKFISH_BIN` / `VIZIER_LC0_BIN` at a
  non-standard install. The lc0 **net** is fetched separately: `uv run download.py lc0-net`.
- **Gemini API:** put `GEMINI_API_KEY=...` in a `.env` file at the repo root (loaded
  automatically by `config.py`). Only needed for the `gemini-*` models; the local
  `gemma*` models need no key. Get a key at <https://aistudio.google.com/apikey>.

## Models

Registered in `config.MODELS` (referenced by short alias on the CLI):

| alias | provider | model id | prompt style | notes |
|---|---|---|---|---|
| `gemma2b` | mlx (local) | `mlx-community/gemma-4-e2b-it-qat-OptiQ-4bit` | `xml` | free, runs on-device |
| `gemma4b` | mlx (local) | `mlx-community/gemma-4-e4b-it-qat-OptiQ-4bit` | `xml` | free, runs on-device |
| `gemini-flash` | gemini API | `gemini-3.5-flash` | `xml` | reasoning model |
| `gemini-pro` | gemini API | `gemini-3.1-pro-preview` | `xml` | reasoning model |
| `gemini-flash-lite` | gemini API | `gemini-3.5-flash-lite` | `xml` | reasoning model; same generation as `gemini-flash`, so the pair differs only in tier |
| `gemma-31b` | gemini API | `gemma-4-31b-it` | `xml` | rejects `thinking_budget`; capped at 16k total tokens |
| `gemma-31b-c1` | gemini API | `gemma-4-31b-it` | `c1` | same model as `gemma-31b`, C1's prompt — isolates what the prompt alone buys |
| `c1-4b` | mlx (local) | `UofTCSSLab/C1-4B` | `c1` | chess finetune, prompted in its own format |

Two aliases may share a `model_id` and differ only in `prompt_style` (`gemma-31b` vs
`gemma-31b-c1`) — that is the intended way to A/B a prompt, because the viewer keys
generations by alias and keeps only the newest run per alias. A per-run style override would
make the second run *replace* the first in the comparison view instead of sitting beside it.

All are reasoning models: the `gemma*` models reason inline in their visible output; the
gemini models reason in a hidden channel that the harness requests and records.

### Prompt styles

A model's `prompt_style` (`config.PromptStyle`) picks its prompt template *and* its answer
parser together — the two are one choice. Omitted means `xml`.

- **`xml`** — this harness's own format. Analysis, ideas, and two to four
  `<move>`/`<justification>` pairs in SAN, from a FEN alone.
- **`c1`** — [C1-4B](https://huggingface.co/UofTCSSLab/C1-4B)'s format, reproduced
  byte-for-byte from the builder it was trained against ([CSSLab/C1](https://github.com/CSSLab/C1),
  `code/utils.py`): FEN + piece list + **the enumerated legal moves** in, step-by-step
  reasoning then one `FINAL_ANSWER: <uci>` line out. A finetune prompted in any other
  format measures format transfer rather than chess, which is why the bytes are load-bearing:
  do not reflow or reword `prompt._C1_TEMPLATE`.

**Reading `c1` numbers against `xml` numbers.** The two prompts ask for different things, so
some summary metrics aren't comparable across styles:

- `avg_candidates_per_position` is exactly `1.0` for `c1` (one move is requested), so
  `candidate_legal_pct`, `all_candidates_legal_pct` and the viewer's `legal_rate` all
  collapse onto the same per-position bit, and `any_mistake_rate` collapses onto
  `mistake_rate`. `ideas` is always empty and `position_analysis` holds the full
  chain-of-thought rather than a distilled assessment.
- Legality is heavily *aided* — the legal moves are in the prompt — so a `c1` legal rate is
  not evidence of unaided move generation. It is not automatic, though: C1-4B still returns
  moves absent from the list it was given (9/10 on `smoke`), so the metric is not degenerate,
  just measuring something easier.
- `played_move_matched_pct` gives a `c1` model one shot where an `xml` model gets two to
  four, so its value is structurally lower. Use the viewer's first-move metrics
  (`avg_cp_loss`, `mistake_rate`) for a fair comparison — `metrics.py` already computes
  those from the top candidate only, so the one-move format costs nothing there.
- `n_parse_fail` means a missing or truncated `FINAL_ANSWER` line, not malformed XML, and is
  correlated with the token cap rather than with format-following ability.
- `usage.input_tokens` is much higher per position (the piece list plus every legal move).

## CLI quick reference

```bash
uv run download.py games --target-gb 5                   # fetch game shards
uv run download.py puzzles                               # fetch the Lichess puzzle DB
uv run download.py lc0-net                               # fetch the lc0 policy net (~365 MB)
uv run registry.py create mini --max-positions 100       # build a 100-position game dataset
uv run registry.py create-puzzles hard --min-rating 2001 --max-positions 100   # a puzzle dataset
uv run registry.py list                                  # list datasets
uv run engines.py --dataset mini                         # (re)annotate engine baselines + grades
uv run run.py --dataset mini --model gemma2b             # run a model (sync)
uv run run.py --dataset mini --model gemma2b --resume data/runs/<ts>   # continue a killed run
uv run batch.py submit --dataset mini --model gemini-flash   # queue a gemini batch (50% cheaper)
uv run batch.py fetch                                    # poll + finalize pending batches
uv run generate.py --dataset mini --model gemini-flash --workers 6   # with playouts, in parallel
uv run rescore.py                                        # re-score all runs from stored output
uv run viewer.py                                         # open the comparison viewer
uv run playout.py "<fen>"                                # play one position out until it goes quiet
```

---

# File reference

## Entry points (run with `uv run <file>.py`)

### `download.py` — fetch source data
Fetches the raw inputs into `data/` (and the lc0 net into `.lc0/`), via three subcommands:
- `games [--target-gb FLOAT]` — Lichess shards from the HF `Lichess/standard-chess-games`
  dataset into `data/games/`, newest partition first, until the stored size crosses
  `--target-gb` (default 5). Resumable: a `manifest.json` ledger tracks what's on disk, so
  a rerun with a larger target continues instead of re-fetching. Shards are stored verbatim
  (inline eval/clock annotations intact; downstream PGN parsing ignores them).
- `puzzles` — one shard (~2M puzzles) of the CC0 `Lichess/chess-puzzles` DB into
  `data/puzzles/puzzles.parquet`.
- `lc0-net` — the lc0 BT4 policy net (~365 MB) into `.lc0/` (git-ignored; fetched from
  `storage.lczero.org`, staged to a `.part` file so a torn download never looks complete).
- Helpers: `_load_manifest`/`_write_manifest` (shard ledger), `_list_partitions`,
  `_list_shards` (walk HF partitions).

### `registry.py` — build & catalog datasets
Materializes a named dataset via a reproducible spec into `data/positions/<name>/`, records
it in `registry.json`, then runs the engine-annotation pass (`engines.py`) so the dataset
lands fully annotated. Handles both game and puzzle datasets.
- **Subcommands:** `create <name> --max-positions N [--min-elo] [--max-elo]
  [--time-control] [--has-eval] [--per-game] [--ply-min] [--max-games] [--seed] [--tags]`
  (games) · `create-puzzles <name> --max-positions N [--min-rating] [--max-rating]
  [--max-rd] [--tags]` (Lichess puzzles, rating-filtered) · `list [--tag]` · `show <name>`
  · `delete <name>`.
- `--max-positions` is **required** on both `create` commands (guards against accidentally
  expanding the whole ~7M-game / ~2M-puzzle corpus).
- **Library API (used by the harness):** `get(name)` — dataset record lookup;
  `iter_dataset(name, limit)` — yield the dataset's position rows.

### `engines.py` — chess-engine annotations
Annotates dataset positions with engine baselines and Stockfish grades, written to a
`data/positions/<name>/engines.jsonl` sidecar (git-ignored; a pure function of the
positions, regenerable). Two distinct roles kept separate:
- **Move generation** (independent per engine, no search unless noted): `maia` (maia3-79m
  human-move policy at a fixed Elo), `lc0` (BT4 raw policy), `sf` (Stockfish's own search:
  eval, NNUE static eval, WDL, best move), `sf10` (shallow fixed-depth Stockfish top-N — a
  weak-search move ranking in the same class as maia/lc0, a generator not a grader).
- **Grading** (one Stockfish pass): the position eval *after* each proposed move (White
  POV), stored in the single shared grade column `sf["moves"]` (`{uci: {cp, mate}}`). Every
  eval a reader needs — maia/lc0/sf10/played *and* the model's own candidates — lives only
  here, so one move never carries two different evals. `ensure_candidate_grades` folds a
  run's model moves into this column (called by `run.py`/`batch.py`/`rescore.py`).
- **What `playout.py` adds on top**, none of it stored: `sf_top_evals(fen, n)` — one
  multi-PV search at the grading depth, used only to *nominate* candidates in best-first
  order. Its evals are read by nobody and must not be used for a margin: a multi-PV score is
  split across the PVs and is not comparable to a single-PV one, so its only caller
  (`playout.top_moves`) re-grades every candidate through `engines.grade_moves`.
  `sf_position(fen, wdl=False)` skips `get_wdl_stats`, which runs its own
  complete search at the same depth — 158 ms against 110 ms for the eval and best move, so
  more than half the call. `maia_moves(fen, elo)` asks at a second rating for the cost of
  two attribute assignments, since the rating is plain state on a shared loaded model.
- **Stockfish is per-thread, maia is shared.** A Stockfish is a subprocess speaking UCI over
  one pipe, so two threads on one engine read each other's `bestmove` and desynchronise the
  stream permanently — but a private one costs only 194 ms to spawn against ~103 ms a search,
  so `_sf_get_engine` hands each thread its own and there is no Stockfish lock at all. maia
  goes the other way: it is one shared model behind `_MAIA_LOCK`, which guards the per-call
  state written onto it (board, history, Elo fields) as well as the model itself. Not because
  it is slow to load (~1.0 s) but because it does not parallelize — MPS is one command queue
  per process, measured speedup peaks at 1.12x across threads and 1.32x across processes before
  going negative, and each copy costs 301 MB. maia is ~14% of playout work (48% on puzzles,
  11% on game positions), so serializing it caps a parallel run near 7 workers.
- **Closing:** `sf_close()` quits the *calling thread's* engines only — a worker cannot quit an
  engine a sibling is mid-search on. Engines still open when a thread ends die with it
  (`Stockfish.__del__` sends `quit`), and any left at process exit see EOF on stdin and go.
- **CLI:** `uv run engines.py [--dataset NAME] [--engines maia,lc0,sf,sf10,sf5,sf3] [--limit N]
  [--force]` — resumable and idempotent; already-complete rows are reused untouched.

### `metrics.py` — objective move metrics
Pure functions (no I/O) over the engine sidecar's shared grade column. Three families:
centipawn loss (how much worse a move is than Stockfish's #1), lichess win% + a mistake
flag (a move sheds ≥20% win probability vs best), and puzzle scoring (first-move solve
checks + a Glicko-2 puzzle rating, each puzzle treated as one rated opponent).

### `run.py` — synchronous runner (any model)
Runs a model over a registered dataset, one position at a time, with live per-position
output. Works for **both** local (mlx) and gemini models through the `Engine`
abstraction. Resilient: a failed position is recorded with an error and the run
continues. Writes `results.jsonl` + `summary.json` to a timestamped `data/runs/<ts>/`.
- Args: `--dataset NAME` (required), `--model ALIAS` (default `gemma2b`),
  `--limit N`, `--seed N`, `--resume RUN_DIR`.
- `--resume` continues a previous run dir, skipping positions already in its
  `results.jsonl` (durable — survives across sessions/reboots; refuses a
  dataset/model/prompt-style mismatch against the existing summary, so one `results.jsonl`
  can never mix two prompt formats).
- Best for local runs and quick/interactive gemini smokes.

### `batch.py` — Gemini Batch API runner (async, ~50% cheaper)
Runs a **gemini** model over a dataset via the Batch API — identical output to `run.py`,
half the price, but asynchronous. Two-phase:
- `submit --dataset NAME --model ALIAS [--limit] [--seed]` — queues one batch job,
  creates the run dir with a `pending.json` handoff file, returns immediately.
- `fetch [run_dir] [--wait] [--poll SECS]` — polls the job; on success writes
  `results.jsonl` + `summary.json` and deletes `pending.json`. With no run dir, finalizes
  **all** pending jobs.
- Produces run artifacts structurally identical to `run.py` (marked `"batch": true`).
- Key internals: `_inline_request` (per-position request dict), `_finalize` (map
  responses → scored rows), `_get_job` (poll with backoff).

### `generate.py` — a dataset through the playout pipeline, in parallel
`run.py` with playouts, tool calls and N workers. An orchestrator hands positions to a thread
pool; each worker builds its own playout (`playout.bundle`), its own prompt, and its own four
tools closed over that playout, then calls the model itself. **There is no lock in the worker
path** — Stockfish is per-thread and maia is the only shared engine (see `engines.py` above).
- **Nothing is cached between runs, by design.** A playout that is never stored can never be
  stale, which is a stronger guarantee than detecting staleness. The one-time cost is paid
  inside each run.
- **Measured end to end** (playout + API), on game positions: 19.56 s/position at 1 worker,
  6.00 at 4 (3.26x), 4.15 at 8 (4.72x), 3.19 at 16 (6.13x). Output at 6 workers is
  byte-identical to serial.
  - **Measured before the tool arm, when one position was one request.** A playout-only
    benchmark (8.31 s → 2.87 s at 6, 2.89x) put the cap near 7, because maia is ~14% of engine
    work and is serialized; that never described this pipeline, since a worker inside an API
    call holds no engine and no lock. The Stockfish floor is ~2.5 s/position (7.16 s of engine
    work at its measured 2.9x ceiling), which 16 workers is within ~29% of. A `tool` position
    is ~9 sequential round-trips and runs 41.5 s at the median, leaving the engine at ~17% of
    it — so the figures above are a floor on what parallelism buys now, not a ceiling.
  - **Concurrency is not a constraint and there is no published number to hit.** Google
    documents no concurrency limit for the sync API — only RPM/TPM/RPD, plus a batch-only
    "Concurrent batch requests: 100". Measured on this key: 128 concurrent sync requests, zero
    failures, p50 latency 2.9 s → 3.8 s. At 16 workers a `tool` run issues ~208 requests/min
    (~19 when a position was a single request).
- **Tool calls need nothing stored.** The worker computes the position's facts, then hands the
  model four closures (`prompt.playout_tools`). AFC is off, so `inference._tool_loop` invokes
  a called tool itself, on the thread that made the request — verified: caller and tool report the same
  `threading.get_ident()`, and concurrent workers each see their own closure — so answering the
  call is a lookup on a stack frame that is still live. No database, no cache, no lookup by FEN:
  the process that computed the playout is the process the model calls back into. The two
  checking tools compute when called rather than answering from precomputed facts, since the
  model picks the position — but they are pure python-chess, so a worker inside a model call
  still holds no engine and no lock.
- **The tool-round cap costs checking, not the answer** (`config.MAX_TOOL_ROUNDS`, 20). Rounds
  are counted, not calls — several calls in one model turn cost one round, though the model
  rarely batches, at 1.10 calls per round. Under the SDK's own loop, exhausting the cap
  destroyed the answer: it exited still holding unanswered calls, the returned turn had no text
  part, and the run scored a parse failure with nothing pointing at the cause. `_tool_loop`
  runs the loop instead and always follows with a forced answer turn, so a position that
  exhausts the cap answers mid-checking and flags `rounds_exhausted`. 9 of the 80 committed
  tool positions ended there — but every one of those runs was made at 12, before the cap was
  raised and before `get_piece_positions` existed, so that rate is the reason for the raise
  rather than a measurement of it. `tool_calls_unanswered` still records a call the harness never
  answered, which should now be zero.
- **Sync only, and no batch path.** The Batch API is one request in, one response out with no
  loop, so a function call comes back unanswered. The one arm that could be batched is `off`,
  which has no engine facts in it — and that is exactly `batch.py submit`, so it is not
  duplicated here. (Removed with it: an enqueued-token pre-flight.)
- **`--mode {tool,off}`** — the experiment and its control. Two arms between them, `inline` and
  `hint`, were removed on 2026-08-11.
- Args: `--dataset NAME` (required), `--model ALIAS` (default `gemma2b`), `--mode` (default
  `tool`), `--workers N` (default 12), `--thinking {auto,minimal,low,medium,high,N}` (default
  `8000`), `--max-tokens N` (generated tokens for a whole position across every round, default
  `config.MAX_TOKENS_PER_POSITION` = 16,000), `--limit N`, `--seed N` (default `config.SEED`).
- **The run reports what the model actually called** (`_tool_summary`, from
  `evaluate.tool_stats`), counted at three grains because they answer different questions.
  - **Per position** — how much checking the model chose to do: `calls_per_position` and
    `checks_per_position` as mean/median/max (one number hides a bimodal run), plus
    `positions_unverified`, which is the finding the arm turns on: a position asserted
    straight through reads exactly like one where every claim held.
  - **Per call** — `checks: {confirmed, refuted, error}`, how often a check came back against
    the model.
  - **Per claim** — the honest accuracy figure, and the headline. One `check_board` call
    adjudicates as many claims as the model cared to make, so counting calls would score a
    model that checks fifteen pieces at once the same as one that checks a single square.
    `claims: {right, wrong, unreadable}` and `claims_right_pct`. **This is the
    ChessQA board-hallucination rate measured on-distribution** — on claims the model actually
    tried to make, in the course of the task, rather than on a benchmark's — which is what
    makes it the number this change exists to move. `puzzles-hard10` on `gemini-flash`, all four
    committed runs: **288 right / 13 wrong — 95.7%**, **414 / 15 — 96.5%**, **382 / 20 —
    95.0%** and **187 / 17 — 91.7%**, over 5.5, 6.5, 6.8 and 5.2 checks per position. An
    earlier and much smaller `medium` run read 114 / 16 — 87.7%.
  - **Split by horizon** (`claims_by_horizon`, `future_plies`) — the number the arm actually
    exists for. A claim about the board in front of the model and a claim about a board four
    plies out are different tasks, and lumping them hides exactly the failure these tools were
    built to catch: a model that reads the position correctly and loses it three moves later
    scores the same as one that never loses it. Recovered from the stored `args`, so it needs
    nothing recorded at request time. On `puzzles-hard10` the split is the clearest result
    this arm has produced. Pooled over the four committed runs: **root 217/220 = 98.6%,
    future 1054/1116 = 94.4%**, at a mean of 6.2 plies out and a maximum of 15. Every run
    splits the same way — root 97.8–100%, future 91.1–96.1%. The model reads the board in
    front of it almost perfectly and errs **four times as often** a few moves out — three
    errors at the root against 62 ahead of it, on the same positions in the same answers.
    - What the future errors are, and they are not subtle: pawns claimed on `g2 h2 f5 g4`
      five plies out when all four squares are empty; a fork claimed on `f8` where the Black
      **king** stands; a bishop claimed on a square holding a Black knight; and, eleven plies
      out, *the wrong side to move*. Several are the model losing track of its own line — it
      played the moves and then forgot them. That is ChessQA's board-state hallucination
      reproduced on-distribution, and every one was caught before it reached the answer.
    - Two caveats belong with this number. The model checks what it *chooses* to check, so
      these are not a random sample of its beliefs, and a claim it never made cannot be counted
      wrong. And accuracy is not comparable across runs at different depths: root sits at
      97.8% or better in every measurement so far, and the future figure moves with how far out
      the model reaches.
  - **A notation the model gets wrong scores as a hallucination it did not have.** An early run
    read as 51 right / 17 wrong / 75.0%, which said the model was hallucinating the board once
    every four claims. It was not: most of those failures were the right piece on the right
    square with the colour-*case* slipped, in calls where the model had just written `Kh1` and
    `Qc1` correctly. Case was carrying colour, and models cannot carry it — 86 of 613 claims
    came back inverted, and in half the affected calls *every* claim was, so whole calls went
    out under the wrong convention rather than slipping on a piece. Colour is now stated with a
    `White:` / `Black:` heading (`verify._COLOUR_GROUP`), which fixes salience rather than
    notation: which list a piece goes in is not a choice inattention can get wrong. Clearer
    notation also bought search depth — with rounds no longer spent on corrections, the model
    settled more claims in fewer calls and reached more than twice as far ahead.
  - Plus `positions_fen_mismatch` (board drift); `positions_capped`, how many hit
    `MAX_TOOL_ROUNDS` and so answered mid-checking; and `positions_lost`, which should be zero.
  - All of it is derived from `meta.tool_calls` rather than accumulated during the run, so any
    of it can be recomputed from a stored `results.jsonl` with no API call, rather than being
    carried across verbatim by `rescore.py` and quietly going stale the way a figure stashed in
    `summarize`'s `extra` would. It is stored as `summary["tools"]` on any run that made tool
    calls, and printed at the end of a run; `rescore.py` recomputes it from the stored rows.
    Two output formats in `verify.py` are therefore contracts: the verdict token a reply opens
    with, and the `  claim: what the tool found there` per-item lines. Reword either without
    updating `evaluate.tool_stats` and the counts silently go to zero.
- **Every call's inputs and outputs are stored** (`inference._tool_calls` → `meta.tool_calls`
  in `results.jsonl`): name, args and returned string per call, in call order, so which claims
  the model checked, about which positions, and which came back refuted is all recoverable
  after the fact. Nothing else records it — in `tool` mode the tool replies never appear in
  the prompt text.
- **Ctrl-C stops within seconds**, not at the end of the queue. Cancelling the executor's
  futures is not enough on its own — its threads are non-daemon and a task inside a model call
  cannot be interrupted — so workers check a stop flag before the playout and again before the
  paid call. Results already written survive.

### `rescore.py` — recompute scores without re-running the model
Re-parses and re-checks legality for existing runs **in place**, from each row's stored
`model_raw` — no API calls. Run it after a `parse.py`/legality fix to update
`results.jsonl` + `summary.json`. Preserves the verbatim stored prompt (backfills it for
older runs).
- `uv run rescore.py` (all runs) or `uv run rescore.py <run_dir> ...`.

### `viewer.py` — local web viewer
Serves an Alpine.js + cm-chessboard frontend plus a small JSON API. Rather than showing one
run at a time, it consolidates everything by dataset **type** into two deduped collections —
all puzzle positions and all game positions — built once at startup. Each position carries
its engine annotations (maia/lc0 policy + the shared `sf` grade column) and every model's
generation (newest run per model wins), so you can compare the model, the human move, and
the maia/lc0/Stockfish baselines side-by-side, with legal/illegal marks, per-move centipawn
loss, thinking summary, token usage, and the exact prompt. Per-model metric tables (puzzle
solve rate + Glicko-2 rating; average centipawn loss + legal rate) are precomputed and
clickable to filter the browse list.
- The **Playout** tab shows the position played forward until a search-free eval agrees with
  a real search again, and lets you click through the plies on the board. See `playout.py`
  below for what "quiet" means and why. Every line is played out live — seconds of engine
  work — and held in a per-session client cache so reopening a position is instant;
  **recompute** drops that entry and plays it again. A playout needs the maia checkpoint;
  without it the tab shows the reason and the rest of the viewer is unaffected.
- Forks are navigable rather than inlined. A branch is a marker in the main line; clicking it
  renders **that branch as a complete line from the root**, renumbered so the plies read
  continuously, and pins the arrows to it until you go back. Interleaving the two made both
  unreadable — the branch restarted its numbering at 1, and stepping walked in and out of it
  so the board jumped between two different games.
- The **FEN** tab, beside Puzzles and Positions, plays out any position, dataset or not. It
  hosts the *same* panel as the browse tab: the markup is defined once as
  `<template id="playout-panel">` and cloned into both hosts, because Alpine has no template
  include and does not initialise `x-html` content.
- The **Analysis** tab is an analysis board over pasted input only — no dataset, no run, no
  grading. Paste a FEN or a PGN, walk it, read Stockfish beside it, and press **Explain** to
  put the position in front of the current prompt and the current tools. The board sits on the
  left and a two-tab panel beside it: **Moves & engine** is the game you pasted, **Explanation**
  is the answer.
  - **One board, two sessions.** The Explanation tab is its own analysis board, rooted at the
    position that was explained and seeded with the line the model was given — so the line is
    walkable, you can branch off it and wander, and the pasted game is exactly where you left
    it, mid-variation and all, when you come back. Neither tab saves or restores anything on
    the way in or out, because neither is ever written to by the other: `anSess` picks which
    session the tab is looking at and `anRoot`/`anPath` are getter/setter pairs onto it, so
    navigation, move input, promote, delete and the PGN writer are one copy of the code
    serving both boards rather than two with a flag threaded through.
  - **The paste is parsed server-side** (`viewer._import_game`, `POST /api/analysis/import`)
    because a PGN's variations are half the reason to open one and python-chess keeps them.
    It answers with a *tree* — `{san, uci, fen, number, white, comment, nags, children}`,
    mainline first at every node — and the browser owns it from there. A move that will not
    play does not fail the paste: python-chess stops that line and returns the rest, and the
    `errors` it reports come back with the tree so a game cut twelve moves early does not
    read as a game that ended.
  - **The tree is the browser's**, addressed by `anPath` — a list of child indices from the
    root, not a node reference, because Alpine proxies its data and a reference held outside
    the tree is a different object from the one the renderer walks. Moves are made on the
    board (cm-chessboard's move input, chess.js for legality/SAN/FEN); a move that leaves the
    line you are on becomes a variation rather than overwriting it, and one that is already a
    child is *followed* instead of duplicated, so walking a line you have been down does not
    fork the tree every time. **promote** and **delete** replace a node's child list in one
    assignment rather than splicing it — Alpine renders on mutation, and a splice-then-unshift
    is observable halfway through.
  - **Nodes are matched by fen** across the two libraries that write them: python-chess for an
    imported line, chess.js for a move played here. They agree, including on the awkward part
    — both write the en-passant square only when the capture is actually available.
  - **Stockfish runs on whatever position is showing** (`engines.sf_analysis`, depth 18,
    3 lines by default): the eval bar, the score, and each line's full continuation, every
    move of which is clickable and plays that far into the tree. It is neither of `engines.py`'s
    two roles — not a generator (its evals are read, not just its ordering) and not the grader
    (nothing here is ever written to a sidecar). Debounced, because holding an arrow key walks
    a line faster than a depth-18 search finishes, and cached by fen, because stepping back up
    a line revisits every position it just came down.
  - **Explain** is the one control in the viewer that spends money, so it never fires on
    navigation. It runs the tool arm at `config.DEFAULT_THINKING_BUDGET`, which is
    `generate.py`'s own default and what every committed tool run was produced with — the
    engine is built the same way a worker builds one, `max_tokens_per_position` included.
    Neither is a dial. Both used to be selectors here, from when the page was a place to
    compare arms; that is `generate.py`'s job, since a comparison only means something scored
    over a dataset. What is wanted from a button on a board is the answer the harness would
    give for this position, and a control that can quietly make it a different answer is the
    one thing that stops it being that. The bar prints the arm and the budget so the page
    still says what it ran. Answers are kept keyed by fen — walk away from a position and
    back and the answer is still there.
  - **It streams.** A tool position is a dozen sequential round-trips over ~40 s, so
    `/api/analysis/explain` answers as NDJSON, a line per event: `start` carries the line, the
    reading and the exact prompt before the model is called at all (~1.5 s of engine work
    against the model's ~40), each `round` carries the calls made so far *and the prose that
    round produced*, then `done` carries the answer. The tab shows the model working the
    position out as it goes — its own reasoning, round by round — rather than a spinner. Round
    granularity is the floor: one round is one non-streamed request, and going finer would
    mean `generate_content_stream` and reassembling a response object `_tool_loop` depends on
    the exact shape of. `inference.OnRound` is the hook, a per-call argument rather than the
    module-global `ROUND_HOOK`, which cannot be used by anything concurrent — the viewer
    serves on a thread pool and two positions would overwrite each other's.
  - **Everything the model was given, not half of it.** `get_best_moves` names a second move
    whenever one is playable and `get_critical_line` hands over its line as well, so the tab
    shows both moves and both playouts — and both are merged onto the Explanation board, the
    alternative arriving as a sibling of the first move, which is what it is. Showing one of
    them would be showing half the question the answer was written to.
  - **The raw trace is kept**, not just shown while it runs: every round in order, the
    reasoning it wrote, and the calls *that round* made with what came back, inline where they
    were made. It is stored on the answer, so it survives the answer landing and is there when
    you walk back to the position. It is not reconstructible afterwards — "the model revised
    after reading the line" and "the model never asked" produce answers that look alike.
    Nothing is graded: read the answers.
  - Keys: `←`/`→` walk, `↑`/`↓` move between the variations answering one move, `Home`/`End`
    jump to either end of the line you are in, `F` flips the board.
  - **The prompt is composed per position, in code** (`prompt.playout_prompt`), from how that
    position reads — there is no textarea. The thesis is that a model confabulates least
    around reasoning it produced itself, so it works the position out alone with as little
    outside context as possible; what it cannot do is calculate, and what it is very good at
    is summarising something put in front of it. The line is therefore a prosthesis for the
    missing search, not an answer. It used to arrive only after the model had committed to a
    move; that ordering was removed on 2026-08-13 along with the rest of the commit-then-check
    discipline (see **checking tools** below).
  - **The note says which instrument to trust**, never what to play — no moves and no numbers
    in it. `playout.character` reads the position on two dials and `prompt.position_note`
    turns them into a sentence or two: *calm* → back your own judgement, a line has little to
    add here; *sharp* → the board will mislead you, lean on the line; *mixed* → reason it out,
    then check. Where a dial has no clear reading it says nothing, which is what keeps this a
    hint rather than an instruction.
  - **line via** is the experiment, and it is now two arms. `tool` offers four calls
    (`prompt.playout_tools`, shared with `generate.py` so the Analysis tab and a real run send
    the identical thing): `get_best_moves()` and `get_critical_line()` for the calculation,
    called **both, every time**; `get_piece_positions(moves)` for where the pieces stand after
    any sequence; and `check_motif(moves, motif, squares)` for a tactical claim. The last two
    are called as often as the model likes. **None of the four takes a FEN** — the position is
    closed over, and the argument cost more than it caught (`verify.tools` has the accounting).
    `off` is `prompt.build_messages(fen)` — the identical call `run.py` makes, so the baseline
    is byte-identical to a real run by construction.
    - Two arms in between were removed on 2026-08-11: `inline`, which pasted both facts into
      the prompt, and `hint`, the note with no line. Their prompt text is not recorded
      anywhere, so rebuilding either means rewriting it. The loss worth knowing about is
      `hint`'s: with it gone, a `tool`-over-`off` gap cannot be attributed to the note rather
      than to the line.
    - Fetching the line used to be conditional — only when `get_best_moves` disagreed, with an
      override on sharp positions — and the override became the rule once the ply floor gave
      every position a line. The old flow left a calm position with nothing fetched and nothing
      given, and a model with no line does not stay silent about what follows.
  - `get_best_moves` is deliberately the thinnest thing that answers "was I right": a move, a
    credible alternative when there is one, no evals and no explanation. Whether the second
    move is reported runs on **lichess's own ladder** (`metrics.INACCURACY` / `MISTAKE`): named
    only when it sheds under 10 win% and so is not even an inaccuracy; between 10 and 20 the
    answer is "every alternative gives something away" without naming one, because a move that
    is worse but not yet a mistake cannot be judged from its name; at 20 and above — lichess's
    mistake line — "no other move comes close". Reporting up to 20 was a bug: a move shedding
    19 points is a mistake in all but name, and calling it "also playable" hands the model
    something no one would play.
  - Both tools are named in chess vocabulary, not this repo's. With the second one called
    `get_playout`, models wrote sentences like *"the playout reveals a forced sequence"* —
    echoing a word from our plumbing that means nothing as chess prose. The note is
    strictly descriptive for a related reason: it says what the position *is* and never what
    is available to consult. That rule outlived the arm it was written for (`hint`, which
    offered nothing to consult) and still holds, because a quiet position's line can be empty
    even where a tool is offered.
  - The playout prompt asks for **at most two moves, strongest first** — the third and fourth
    candidates were never read. The `<idea>` slots stay, as in `prompt._TEMPLATE`, which is
    itself untouched so existing runs stay comparable; the cost is that the playout arm and the
    `off` arm differ in output format as well as in the line.
  - The card header carries the position's reading (`sharp · one move`) and which tools were
    actually called — an answer that never asked and one that revised after reading look
    alike and mean the opposite.
  - **Source** is a dataset or a single pasted FEN — same composed prompt, same card, the
    only difference being where the position came from. A dataset run takes the **first** N
    positions or a **random** N, resampled on every run so a prompt is judged on the dataset
    rather than on the handful at the top of it. A pasted FEN is validated first
    (`_validate_fen`): a position can parse perfectly and still be impossible — the side not
    to move already in check — and Stockfish does not reject those, it crashes, taking the
    shared engine process down with it.
  - **When a second move is playable it gets its own line.** `get_critical_line` then returns
    both, labelled by move. `play_tree(fen, first_move=...)` plays the alternative at the root
    and suspends the stop rule for that one ply — a position with two playable moves has a
    small choice margin by definition, so it usually counts as settled and the line would be
    empty before it began.
  - **The checking tools** (`verify.py`, added 2026-08-13) are what the answer rules now rest
    on. `check_motif(moves, motif, squares)` takes a move sequence played from the position
    under analysis, so a claim about the board four plies out is as checkable as one about the
    board today — which is where the failures actually are. **It adjudicates; it never
    describes.**

    `check_board(fen, moves, claims)` is implemented and **no longer offered to the model**
    (2026-08-21). Every claim it ever adjudicated — 602 of 604 across the recorded runs — is
    answered by `get_piece_positions`, which returns the same squares plus the side to move and
    the check state; the two were the same information through opposite doors, and the door that
    made the model assert the board first was the expensive one. It stays in the code for the
    recorded corpus, for `rescore.py`, and for anything that wants to score an answer after the
    fact without handing the model a probe: `verify.all_checkers` is that entry point. What it
    cost is the board-accuracy metric — a board error in the model's prose is now neither
    corrected nor counted. The model says what it believes
    (`claims="Nf5, qh4, checkmate"`, or `motif="fork", squares="f5>e7-g7"`) and gets back
    CONFIRMED, or REFUTED with what is true of the squares it named and nothing further. A
    tool that volunteered would be answering the question the model was asked, and a model
    handed a list of the real forks writes its next answer about those — chosen by a detector
    rather than by anything that read the position.
    - The motif vocabulary is ChessQA's six geometric detectors (pin, skewer, fork, battery,
      discovered check, double check) plus `hanging`, ported from the benchmark's released
      generator code rather than its paper, which describes a pin rule the shipped code
      contradicts. **Geometry, not legality**: a pinned piece still attacks, a fork of two
      defended pawns is a fork, an unplayable skewer is a skewer. The docstring says so
      outright, because ChessQA's own worked failure D.4 is a model refusing to call a skewer
      a skewer on the grounds that it could not be played.
    - **The motif vocabulary is enforced at runtime, not in the schema, and that is not a
      choice.** google-genai compiles a `Literal` parameter into a schema enum — which is the
      better contract, and it was written that way — but its *invocation* path then runs
      `isinstance(value, annotation)` on the same annotation, and isinstance against a
      subscripted generic raises `TypeError: Subscripted generics cannot be used with class
      and instance checks`. So every call fails, the SDK swallows it into `{"error": …}`, and
      the model gets a Python error string where its answer should be. The schema path
      supports `Literal`; the call path does not. Caught on the first paid run — the parameter
      is a plain `str` now, the seven words are named in the description, and an unknown one
      gets an ERROR listing them.
    - **The FEN argument is taken and then ignored.** Both tools compute from the root they
      were built with whatever the model sends, and use the argument only to report a
      mismatch. That keeps the objection in `_critical_line_tool`'s docstring intact — a model
      that cannot hold a position is not one you want retyping a position into a lookup —
      while turning the retyping risk into a reading of it. `FEN-MISMATCH` is board drift,
      counted per run.
    - Replaying the sequence is itself a check. An illegal move, an ambiguous SAN, and two
      silent ones python-chess accepts without complaint: a **phantom capture** (`Nxg5` onto
      an empty g5, which `parse_san` reads as an ordinary move) and a **false check suffix**
      (`Qh5+` where nothing is in check). Each refuses the call and says what is wrong.
    - **`check_motif` was barely called, and the prompt was the reason.** Across the two
      measured runs it was called twice and then not at all, against 24 `check_board` calls.
      Part of that is the corpus — `smoke` is ten ordinary game positions and there is not
      much tactics in them — but not all of it: on `N7XFOnPO_59` the answer called a piece
      *undefended* in both runs without ever checking it, and `hanging` is exactly that claim.
      The cause was in `_CLAIM_RULES`, which enumerated what counts as a concrete claim — a
      move, a capture, a check, the square a piece stands on — and **never named a pin, fork,
      skewer or a piece hanging**, so the rule did not tell the model those were claims at all.
      Both blocks now split the work explicitly: where the pieces are is given rather than
      asked, and `check_motif` covers what they are doing to each other — the kind of claim
      that slips through because it reads as judgement and is not. It worked: over the four
      committed `smoke` runs `check_motif` is called 22–33 times against 29–47 `check_board`
      calls, and on `puzzles-hard10` 24–36 against 27–37, a comparable rate rather than a
      rounding error. Once `check_board` stopped being offered it rose again, to 30 and 31 over
      the same two datasets.
    - Verified against the released benchmark: **600/600** on every motif item, **300/300**
      exact-FEN on the state-tracking family (the hardest structural one, and the shape of
      this whole problem), 100/100 on check detection and capture squares. 13,950 adversarial
      calls raise nothing; all six detectors over 500 positions cost 0.22 s, which is what
      lets a worker answer these inside a model request without an engine or a lock.
  - **Four rules on the answer** (`prompt._CLAIM_RULES` and `_ANSWER`), applying to
    `<position_analysis>` as much as to the justifications — the one leak left in the last
    sweep was a rejected guess narrated in the analysis, and it went away when the rules said
    so outright.
    1. **Be concrete, and check what you write.** Name the square, name the piece, say what is
       won. The tools settle facts, so specificity is what they are for rather than a risk.
    2. **Name a motif only after `check_motif` confirmed it** — pin, fork, skewer, battery,
       discovered or double check, hanging — and drop it if the check comes back against you
       rather than repairing it into something adjacent. The analysis is not exempt; it is
       where an unchecked claim is likeliest to sit.
    3. **Judgement stays yours.** Plans, structure, weak squares, where a piece belongs,
       whether a motif is worth playing for — no tool has a view on those. They settle what is
       on the board; what to make of it is the job.
    4. **Notation you were given or checked may run as long as it is useful** — quoting the
       line is the point. **Invented notation is two or three plies at most**, and only where
       it pins down what you mean.
    - What these replaced, and why the replacement inverts rather than loosens: the old rules
      were **only moves you were given** (nothing invented, nothing extended), **no
      conditional futures of your own**, and **no account of the revision**. All three rested
      on one premise — that a claim outside the given line could not be told from a true one —
      and the checking tools remove it. The comment above what was then `_LINE_RULES` had already
      named this fix ("a tool that plays out a candidate on demand, so a line the model wants
      is a line it can have checked"); `verify.py` is it.
    - Loosening was tried before and failed. When a length limit and a grounding rule shared
      one paragraph the model obeyed the length limit, because it is the easier of the two: on
      `000jr` it quoted the given line correctly and then wrote thirteen plies of its own for a
      defence the line never covered. So rule 1 is a single sharp line with nothing to trade
      off against it, and rule 3 is stated separately — a long correctly-quoted line is a bad
      answer whether or not invention is banned.
  - Measured under the **old** rules, on `low` thinking, counting piece moves in the answer
    that appear nowhere in what the model was given: **8/8 clean on ordinary game positions**
    (`1000`, the population where the failure was reported, and which contained three of the
    formerly empty lines) and **8/8 on sharp puzzles** (`puzzles-hard10`, against 7/8 before).
    That is the number the verify-then-assert arm has to beat, and it has not been re-measured
    since the change — the metric itself no longer means the same thing, because a move the
    model was not given is now allowed provided it checked it.
  - **Uncapped thinking stopped being sane once the model had tools.** `generate.py --thinking`
    now takes a level or a bare-number token budget, and **defaults to `8000`** — a budget
    rather than a level, because a level bounds nothing. Measured on `smoke` at the levels
    either side of it, one run per arm, three positions:

    | thinking | secs/position | checks/pos | claims settled | right% | thinking/pos |
    |---|---|---|---|---|---|
    | low | 11/21/24 | 1 | 3 | 33.3% | 721 |
    | **medium** | **36/50/40** | **4.33** | **72** | **91.7%** | **2,719** |
    | budget 5k | 46/51/50 | 6 | 48 | 83.3% | 1,536 |
    | auto | 288/86/52 | 6.67 | 48 | 81.2% | **22,715** |

    `auto` spends **22,715 thinking tokens a position** — against ~2,194 measured before the
    checking tools existed. Giving the model tools did not just add call latency; it gave it
    something to deliberate *about*, and uncapped deliberation ran away, to 288 s on one
    position and to 5–11 calls on identical positions run to run. It buys nothing: `medium`
    settles half again as many claims at ten points better accuracy on an eighth of the
    thinking. **Uncapped is not "more careful" here, it is worse.** `low` fails the other way —
    one check a position, one position in three checking nothing at all. An explicit 5,000
    budget never bound (the model used ~1,536), so the level is the dial that changes
    deliberation and a budget is only a backstop.
  - **thinking** sets how far the model may reason before it answers: `auto` is
    (`thinking_budget=-1`, uncapped) and the rest are the API's own levels. It is a
    lever on freestyling as much as on cost — a long chain of thought is a long chance to
    re-derive the position and quote a line nobody calculated. **The table below predates the
    checking tools** and is kept for the shape of the trade rather than its numbers: it was
    measured against two zero-argument tools, and its "clean" column counts moves the model
    was not given, which verify-then-assert now permits when they are checked. The current
    measurement is the one above. Measured over the 8 sharp
    puzzles of `puzzles-hard10` in `tool` mode on gemini-flash, counting piece moves in the
    answer that appear nowhere in what the model was given:

    | thinking | median thinking tokens | median secs | positions clean | invented moves |
    |---|---|---|---|---|
    | auto | 2194 | 39.7 | 7/8 | 2 |
    | low | 322 | 11.3 | 7/8 | 1 |
    | minimal | 0 | 4.1 | 6/8 | 2 |

    All three picked the engine's move on all 8. **The speed difference is real and the
    invention difference is not measurable at n=8** — 2 events against 1. What the transcripts
    do show is a change in kind: at `auto` on `000jr` the model won the queen by an invented
    `Bxc7+ Kxc7` when the line plays `Qd6+ Ke8 Qxc7`, while `low` retold the given line move
    for move. **The level is a depth setting, not a token cap** — it still scales with how hard
    the task is. On these positions `low` sat at 314–1569 thinking tokens over nine repeats of
    one position, but on a deliberately hard arithmetic proof the same `low` spent 5201 against
    `high`'s 14060. Do not treat it as a bound on anything. Only counting piece moves and
    captures matters — a bare `e4` in prose is
    usually the name of a square, and counting those buries the signal entirely (it reported
    26–49 "inventions" per arm and no difference between them).
  - The level is not a property of the model, so it is a `load_engine` argument rather than a
    field on the spec. The two dials are mutually exclusive at the API (400: *"You can only
    set only one of thinking budget and thinking level"*), and the gemma models reject the
    level exactly as they reject the budget, so a spec with `thinking_budget: None` refuses one
    up front with a reason. The viewer no longer exposes either: it runs
    `config.DEFAULT_THINKING_BUDGET`, so `_explain_engines` is keyed on the alias alone.
  - Only the API-backed aliases are offered — an mlx alias would pull a multi-GB local model
    into the viewer on a button press. One press is one request, and it is refused while one
    is out. Nothing is read from a sidecar: the line and the margin are computed fresh on
    every request (~1 s and ~0.4 s), because a paid call must not be shaped by a cached number
    written by an older version of this code.
  - Tool calling is easy on this path and unavailable on the other one: `client.batches` is
    request-in/response-out with no server-side loop, so an agentic run over a whole dataset
    means one batch per turn.
- Args: `--port N` (default 8000); it binds `127.0.0.1` only.
- API: `GET /` (frontend), `GET /api/sources`, `GET /api/metrics?type=<puzzles|positions>`,
  `GET /api/positions?type=<puzzles|positions>`,
  `GET /api/playout?fen=<fen>[&threshold=&choice_margin=&branch_gap=&max_plies=&max_branches=]`,
  `GET /api/analysis`, `POST /api/analysis/import` `{text}`,
  `GET /api/analysis/eval?fen=<fen>[&depth=&multipv=]`,
  `POST /api/analysis/explain` `{fen, model}` (NDJSON stream). The last is the only route that
  leaves the machine.

### `playout.py` — play a position out until it goes quiet
Both a library (imported by `viewer.py`'s Playout tab) and a CLI. Given a position, it
plays the principal variation forward and stops when the position has settled:

```
quiet  <=>  | win%(SF18 NNUE STATIC eval) - win%(SF18 @ d15) |  <=  QUIET_WIN_GAP
        AND the side to move is not in check
        AND Stockfish's best move is not a capture, promotion or check
        AND the best move is worth < CHOICE_MARGIN more than the second best
```

The premise is that a search-free evaluation agreeing with a real search means there is
nothing left to calculate — no tactic a move or two deep that only the search can see. When
they disagree, something concrete is going on that a static reading of the board misses, and
that is what the line should keep playing through. The output is the *calculation itself*,
to be handed to a model rather than demanded from it.
- **One tree per position, not two lines.** The side to move at the root is "you" and always
  plays Stockfish's best move. At every opponent reply three candidates are collected —
  Stockfish's best move and maia's at each rating in `OPPONENT_ELOS` — and **the line follows
  the human reply while that costs nothing, handing the ply to Stockfish the moment it does**.
  Cheap means within `BRANCH_WIN_GAP` = 10 percentage points of best play, measured by
  searching *both* resulting positions; past that the human move is a mistake and drops to a
  sideline. **The choice is taken fresh at every ply** — switching to Stockfish at one says
  nothing about the next, and if they agree again there the human move leads again.

  The threshold is `BRANCH_WIN_GAP` rather than a number of its own because it already means
  "far enough away to be worth a separate line", which is the same question. Note it equals
  `metrics.INACCURACY`, not `metrics.MISTAKE` (20) — the switch happens at the inaccuracy line,
  deliberately, so the trailer's evaluation never drifts far from best play.

  The human move is shown either way. Same move: play on. Different but cheap: it leads, and
  best play is recorded beside it. Different and far apart: Stockfish leads, and the human move
  forks — played out beneath the line. That last case is the one worth the work. `MAX_BRANCHES` caps the forks; past it a divergence is
  still recorded, just not explored.
  - **Two inversions got here.** It first followed maia unconditionally, which put an opponent
    blunder in the main line and handed the model the evaluation of a position best play
    refutes — it was then scored on justifying a win that was not there. It then followed
    Stockfish unconditionally, which fixed that and cost the other thing: a line no human would
    play. Measured over 20 positions, best play differed at **30 of 74 opponent plies**, giving
    away a median 1.9 win% but as much as 40.8, and only **4 of the 30** crossed
    `BRANCH_WIN_GAP`. The current rule keeps the other 26.
  - **Two opponent ratings, 2600 and 1500.** 2600 alone models this corpus badly — the game
    datasets have a median mover Elo of **1668** and only 0.8% at 2600 or above — and it
    agrees with Stockfish on 59% of replies, which is why 90% of trees never forked. 1500
    sits near the median and diverges on 47.5% of replies. Over 60 real trees the pair lifts
    forks from 6 to 9 and trees-with-a-fork from 10% to 13.3%; the two maias still agree with
    each other 80% of the time, so this widens the tree without flooding it. A second rating
    is two attribute assignments on the already-loaded model, so the only cost is the fork it
    opens. The branches it adds are the human ones — a 1500 promoting into `Rh1#`, or walking
    into `Qxe6#` where the 2600 line survives three more moves.
  - **An alternative is priced against the move the line follows**, not against Stockfish's.
    Pricing against Stockfish reads naturally and is wrong: its own alternative would be
    compared with itself, score zero, and the "best play would have replied X" fork could
    never fire.
  - **Lowering the fork bar is the stronger lever, and was declined.** Measured per opponent
    ply: `gap>=10` gives 6.7%, `gap>=5` gives 17.5%, `gap>=2` gives 29.2%. Below 10 the two
    replies land in materially similar places, so the branch costs a playout and a
    parenthesised variation to say nothing.
  - **The price cannot be read off a static eval.** Tried: 1.3 ms against 232 ms, but the
    correlation with the searched cost is 0.14 (Spearman 0.28), and of six genuine forks it
    misses five — including static 0.0 where the search says 26.7 — while inventing five of
    its own. It is blind in exactly the tactical positions a fork exists to expose, and it
    returns nothing at all when the side to move is in check.
- **The comparison is free.** Both candidate replies must be evaluated to be compared, and
  whichever the line then follows is already evaluated, so the branch rule costs no extra
  searches beyond the road not taken.
- **A check is never quiet.** Stated outright in `is_quiet`, though it is also implied:
  Stockfish gives no static eval for a side to move in check, so the gap is undefined
  there and undefined is treated as *not* quiet. Both routes reach the same place, which is the point — a line must
  never stop mid-forcing-sequence, and that must not depend on which static evaluator happens
  to be wired in. Small models are also bad at noticing they are in check, so these are the
  positions most worth playing out.
- **The best move must not be forcing.** The numeric test alone is not enough, because the
  win% curve saturates: in a decided position both evals sit near the same extreme and agree
  on *that* a side is winning while saying nothing about *how*. `3r2k1/5p2/7p/3p4/3Pn3/
  1P2q1PP/6P1/2QR3K b - - 4 32` scores a gap of 1.7 and used to stop at zero plies with a
  knight fork winning a rook still on the board — the exact position where gemini found the
  right move (`Nf2+`) and then narrated taking the queen before the rook, "capturing" on an
  empty square. With this condition the line runs `Nf2+ Kh2 Nxd1 Qxd1` and stops.
  This is Stockfish's own stopping rule in cheap form: a qsearch stops when no forcing move
  remains, not when a number stabilises. Weaker than a real qsearch — it inspects one move
  rather than enumerating every forcing reply — but the search already returned it, so it is
  free. Measured over 30 sampled positions it was the cheapest rule that opens that position:
  median 4 plies against 3 for the numeric rule alone, where enumerating every capture
  instead ran 17/30 lines to the ply cap and a `MIN_PLIES` floor forced every line to 10.
- **Checkmate is terminal** and is answered from the result, not from an engine: 100/0, with
  no search run at all.
- **Every line owes five plies** (`MIN_PLIES`), and only a finished game may cut it shorter.
  The stop rule answers *is there anything left to calculate*, and for a quiet position the
  honest answer is no — which is why a line used to come back empty. But empty is not what a
  model does with "no line": handed nothing, it writes its own. The failure that forced this
  was a dead-level position (eval −0.03) whose line was one ply long, justified with *"if White
  retreats with Bh4, Black plays …g5, undermining e4"* — three moves, none of them given, and
  no way for a reader to tell. With the floor, that same line reads
  `10…h6 11.Bxf6 Qxf6 12.d5 Nd4 13.Nxd4 Bxd4 14.Nc3`, and the answer quotes it instead.
  - Measured over 20 positions (10 game, 10 puzzles): without the floor **10 of 20 came back
    under five plies and three came back empty**; with it, exactly one is short — a puzzle that
    mates in three, which is the intended exception. Median build time goes 1.16 s → 1.67 s.
  - Forcing play past the settle point can walk into a *new* sharp phase, so the floor is not
    simply "five more plies": one sampled position went from 1 ply to the cap, another from 2
    to 11 (measured when the cap was 15). Over 30 game positions the calm roots — the ones the
    floor is for — land at a median of exactly 5 plies (max 8) and all stop `quiet`, so the
    wandering is the tail rather than the rule.
  - Branches keep the unmodified rule (`play(min_plies=0)`). A fork exists to show where a
    divergence *goes*; padding one past the point where the two lines have converged shows
    nothing, and every fork already sits deep inside a line that met the floor.
  - **A quiet position's five plies are not a forced sequence**, and the prompt says so —
    `prompt._LINE_IS_CALM`. They are one reasonable continuation. Presented as proof, they
    would buy grounded notation at the price of a confident claim about a position that
    forces nothing.
- **One search per position.** A single `engines.sf_position` call yields both the searched
  eval and the best move, so the quietness test and "what would Stockfish play" share one
  d15 search (~340 ms). The whole tree shares one fen-keyed
  cache, so a branch that rejoins ground the main line already covered costs nothing.
- **The move choice must not matter either.** A position can be worth the same to both
  evaluators and still have exactly one move that keeps it that way — settled *value*, but
  not a settled *decision*. So a position that passes everything above is asked one more
  question: how much win% does the second-best move give up? At or over `CHOICE_MARGIN` the
  line plays on. Deliberately the drop from **first to second**, not the spread across the
  top three: measured over 150 skipped positions, the spread mostly reflects how bad the
  third option is (both positions whose top-3 spread exceeded 20 had their top two within ~6
  points, while the one genuine only-move position scored a spread of just 18.6). It is a
  rare backstop — median margin 0.9, and 1 in 150 reaches 10 — and it costs one extra
  multi-PV search, taken lazily so only positions that already passed every cheaper test
  ever pay for it.
- **Two renderings, one walk.** `pgn()` is what a model gets: movetext, forks as parenthesised
  variations, no annotations along the way, then the FEN each line ends in and *that*
  position's eval. PGN needs no legend — a model has read millions of them, and `(...)`
  already means "the other move". The one number is at the one place it means something
  definite: judging a quiet position is what the model *can* do, and the eval is what it can
  check its judgement against. `rows()` is the same walk for a UI, carrying an eval and a fen
  per row so the line can be stepped on a board. Move numbers are the position's real ones
  in both.
- **The same two numbers also read the position for a model.** `character(root, margin)`
  returns two dials driving the Explain prompt's hint (see `viewer.py` above). `calculation` is
  `calm` when the full `is_quiet` test passes, `sharp` when the side to move is in check or
  the gap is at least `SHARP_WIN_GAP` (15), `mixed` between. Gap rather than line length,
  because a line can end early by mating: mates carry the *highest* median gap in the sidecar
  (46.2) on some of the *shortest* lines (5 plies), so length reads the sharpest positions as
  calm. Measured over 200 sampled positions, 15 calls 97% of puzzles sharp and only 19% of
  ordinary game positions; game positions split calm 45% / mixed 36% / sharp 19%.
  Reusing `is_quiet` whole rather than going on gap alone is load-bearing — gap-only would
  have called 14 more of those 200 calm, 7 with lines longer than 2 plies and one running to
  the ply cap, all of them positions whose best move is forcing. As it stands, **no** position
  it calls calm has a line longer than 2 plies. `choice` is `forced` at or above
  `FORCED_MARGIN` (20) and `open` below `CHOICE_MARGIN` (10) — lichess's mistake and
  inaccuracy lines, the latter a threshold `CHOICE_MARGIN` had already landed on
  independently. The margin distribution is strongly bimodal, so barely 3% of positions land
  between the two, and that band claims nothing.
- **A multi-PV score is not a move's value.** `top_moves` uses the multi-PV search only to
  *nominate* candidates and takes each one's worth from `engines.grade_moves`, a separate
  single-PV search of the position it leads to. The search splits its effort across the PVs,
  so the top move's score is dragged toward the others: on
  `6k1/4p1bp/6p1/1p1pP3/qPpPp3/2P1P3/Q2B1KPP/8 w - - 3 24`, Qxa4 scores +1.95 at MultiPV=2,
  +5.41 at MultiPV=5 and +5.69 graded on its own — enough to collapse the margin over the
  second move from decisive (41.8) to 18.5, so the only-move rule never fired and a losing
  move was offered as playable. Order is left as multi-PV returned it, since that is the order
  the line itself follows. `choice_margin` carried this bug harmlessly for a long time because
  it only ever runs on positions that already passed `is_quiet`, where the distortion is
  small: sampling 80 stored lines that stopped `quiet`, none would change.
- **A line opens on a real board in one click.** `lichess_url` builds an
  `/analysis/pgn/<pgn>` URL and `lichess_pgn` the same PGN for the clipboard. Verified against
  a branched line: lichess **does** parse variations from that route, so a fork arrives as an
  indented sub-line in its move tree rather than being dropped or flattened. Two details are
  load-bearing — `finals=False`, because the trailer lines are prose and a parser stops dead
  on them, and the `[FEN]`/`[SetUp]` headers, without which every move is read
  against the initial position and rejected. Typical URL is ~400 characters.
- **Every line ends the same way, whatever stopped it.** The trailer is one line —
  `Position: <fen> — evaluation <x>` — and the code has no branch on how the playout
  finished. The position is handed over rather than left to be reconstructed by replaying the
  moves, which is the point of the whole exercise: a played-out position is easier to read
  than the one the model started from.
  - **This took four attempts, and the first three were all the same mistake.** The trailer
    used to name the ending: `Final position` where a line settled, and for the 11% that run
    out of `MAX_PLIES`, in turn, `Position where the line was cut off, still sharp`, then
    `Position where the line was cut off`, then `Last position reached`. Every one of them
    told the model the line was unfinished, and a model told that reads it as licence to
    finish it — which is the freestyling the checking tools and `_CLAIM_RULES` exist to stop.
    There is no neutral wording for it, because how far our ply budget happened to stretch is
    not a fact about the chess. So it is not said at all.
  - The line's own name still appears when a fork means there is more than one
    (`Position of the Bxf7+ line: …`). That says *which* position is being given, not how it
    was arrived at.
- **Nothing is stored.** Every line is derived on demand, so it always reflects the code that
  is running now — there is no sidecar to invalidate when a threshold moves, and no way for a
  stale line to reach a model. Parallelising across positions is the only speedup available:
  a single search is already as fast as it gets, and Stockfish `Threads=1` beats every larger
  value at this depth (112 ms/pos vs 131 at 4 threads, 199 at 8 — the searches are too short to
  amortise thread synchronisation), besides not being deterministic. `generate.py` is what does
  that parallelising.
- **`bundle(fen)` is the whole engine-derived answer for one position** — the main tree, the
  root's top two moves, the alternative's tree, and the `character` reading — with one cache
  threaded through all of it. The cache earns its keep inside a single tree, not across runs:
  ~30% of `evaluate` calls hit it, so without it the position costs 1.4x the engine work. The
  biggest source is structural — `_reply` prices each candidate reply by evaluating where it
  leads, and the line then pushes the one it follows, which is already evaluated. That is why
  "the comparison is free of extra searches" is true.
- **A line stops at the first quiet position**, so at most one ply of it is ever quiet and
  it is the last one. Depth comes from the position, not from a floor: a sharp position plays
  until the tactic resolves, and a position that is already quiet yields an empty line.
- Defaults: `QUIET_WIN_GAP = 5.0` percentage points, `MIN_PLIES = 5`, `MAX_PLIES = 10`. The cap is not tied to
  the search depth: `d15` is a nominal depth, not a forced-line length, and each ply gets its
  own fresh search, so the horizon travels with the line rather than running out. Over 75
  sampled positions lines settle at a median of 5 plies (p75 9, p95 25), and the longest puzzle
  solution in this repo's datasets is 13 plies with 97% at 9 or shorter. **Cut from 15 to 10**
  once the line stopped being something the model merely had and became something it has to
  describe and check: claim accuracy falls with depth (98% about the position in front of it
  against 93% several plies out, errors clustering at 9–15 plies), and past p75 a line is quiet
  play nothing forces — more board to lose track of and more rounds spent checking it. 10 sits
  just above p75 and still covers 97% of the puzzle solutions here; the cost is that the single
  13-ply solution is now truncated, reported as unsettled rather than shown to its end.
- Args: `<fen>`, and nothing else — it prints the diagnostic table. The thresholds are
  constants, not flags: a line built with off-contract settings is not one anything else
  here would produce.
- Needs `stockfish` on PATH and the maia checkpoint.

## Libraries (imported, not run directly)

### `config.py` — central configuration
Loads `.env`, then defines everything the pipeline shares: `MODELS` (alias → provider +
id) and `ModelSpec`, `DEFAULT_MODEL`, generation settings (`TEMP=0.0`, `TOP_P=1.0`,
`MAX_TOKENS` — the default generated-token cap, which a spec's `max_output_tokens`
overrides per model), the prompt-style vocabulary (`PromptStyle`, `PROMPT_STYLES`,
`DEFAULT_PROMPT_STYLE`, plus `style_of(spec)` and `as_prompt_style(value)` — the latter
coerces a style tag persisted in `summary.json`/`pending.json`, resolving anything missing
or unknown to `xml`, since every run predating prompt styles was `xml`),
`REQUEST_TIMEOUT_MS`, the tool-arm budgets (`MAX_TOKENS_PER_POSITION` for a whole position,
`MAX_TOOL_ROUNDS` and `POSITION_DEADLINE_S` as its round and wall-clock backstops),
`PRICE_PER_MTOK` (the gemini rate card that turns a run's token counts into a cost — it will
drift, so check the page before quoting a figure), the run
naming suffix (`TOOL_SUFFIX`, `run_label`), sampling defaults (`PLY_MIN`, `SEED`), and all data
paths (`GAMES_DIR`, `PUZZLE_DIR`, `POSITIONS_DIR`, `LC0_DIR`, `DATA_ROOT`,
`REGISTRY_FILE`) plus the source dataset ids (`DATASET`,
`PUZZLE_DATASET`).

### `dataset.py` — parse positions from games & puzzles
Low-level chess/PGN parsing layer that `prepare.py` builds rows on top of.
- `_iter_random_rows(rng, per_group)` — yield games sampled uniformly across the **whole**
  corpus (shuffles all row groups, takes a few games from each, lazily) — the diversity
  engine behind every game dataset.
- `_extract_plies(movetext)` — walk a game's mainline, recording the FEN before each move
  and the move played (SAN + UCI).
- `parse_puzzle(fen, moves)` — the solver's position for a Lichess puzzle: the FEN advanced
  past the opponent's setup move, with the solution's first move as the reference SAN/UCI.
- `_game_meta`, `_game_id` — pull per-game metadata.
- Types: `Position` (the FEN + move core shared by games and puzzles), `Ply` (a `Position`
  plus its mainline index), `GameMeta`.

### `prepare.py` — materialize positions into parquet
Expands games or puzzles into a denormalized, sharded positions dataset (one row per
position, provenance inlined for later filtering).
- `materialize(out_dir, *, filters, sampling, seed, max_positions, ...)` — the game builder
  (called by `registry.py create`). Draws games via `dataset._iter_random_rows`, applies
  filters, samples plies, stops at `max_positions`.
- `materialize_puzzles(out_dir, *, db_path, min_rating, max_rating, max_positions, max_rd)`
  — the puzzle builder (called by `registry.py create-puzzles`). Writes the positions plus
  a `puzzles.jsonl` sidecar of puzzle-only fields (rating, themes, full solution) keyed by
  `position_id`.
- `read_positions(src_dir, limit)` — stream a materialized dataset back.
- Types: `PositionRow` (the row schema, `ply` nullable for puzzles), `Filters`, `Sampling`.

### `prompt.py` — the prompt templates
- `build_messages(fen, style="xml")` — the single source of truth for the prompt; returns
  one user-role message (neither style uses a system prompt). `xml` instructs the model to
  reason like a human and reply with the fixed
  `<position_analysis>/<idea>/<move>/<justification>` XML; `c1` reproduces C1-4B's own
  prompt byte-for-byte (see [Prompt styles](#prompt-styles)). Every run and both paths
  (sync + batch) go through here.
- `template(style="xml")` — the raw template (for the viewer's prompt preview). `xml` has a
  single `{fen}` slot a caller can fill itself; `c1` also has `{pieces}` and `{legal_moves}`,
  which are derived from the FEN at build time, so it is a preview only.

### `parse.py` — parse model output + check legality
- `parse_response(raw, style="xml")` — dispatches to the parser for the model's answer
  format; both return a `ParseResult`, so everything downstream is format-agnostic.
  - `xml` — lenient (BeautifulSoup) extraction of analysis, ideas, and
    `(move, justification)` candidates; isolates the final answer from any preceding
    chain-of-thought by slicing from the **last** `<position_analysis>`.
  - `c1` — the `FINAL_ANSWER: <uci>` regex from C1's own reward function, verbatim: the
    **first** match wins, lowercased. The reasoning preceding the answer line becomes
    `position_analysis`; `ideas` is empty and the single candidate carries no
    justification, since the reasoning is not per-move. No answer line (usually a
    generation truncated at the token cap) means `parse_ok: False` with the raw output kept
    as the analysis so the row stays inspectable.
- `check_legal(fen, move)` — `(is_legal, uci)` via python-chess, trying SAN then UCI;
  strips move-number prefixes (`8...Nf3` → `Nf3`) and `!`/`?` decorations first.
- `annotate_candidates(fen, candidates)` — attach `legal` + `move_uci` to each.
- Types: `Candidate`, `ParseResult`.

### `evaluate.py` — shared scoring
Turns raw model output into scored result rows and aggregates them; used by **both**
`run.py` and `batch.py` so all runs are scored identically.
- `build_result(row, text, meta, prompt_text, style)` — parse one completion, score its
  moves, and assemble the full result row (position + prompt + raw output + per-move legality
  + match flags + usage `meta`). `style` selects the template and parser together. Candidate
  moves aren't graded here — Stockfish evals live in the dataset's shared grade column
  (`engines.py`), which the runners populate after a run and the viewer/metrics read back by
  uci. The style is deliberately **not** stored per row: `summary.json` carries it once, which
  keeps `results.jsonl` byte-stable across re-scores.
- `summarize(...)` — roll rows up into the `summary.json` metrics (legal %, all-legal %,
  match %, parse fails, token usage) plus provenance, including `prompt_style`.
- `aggregate_usage(results)` — sum the `*_tokens` fields across positions.

### `inference.py` — model engines
The provider-agnostic inference layer. `load_engine(alias)` returns an `Engine` (an
object with `.generate(messages) -> Generation`) for any registered model.
- `MLXEngine` — local mlx-lm inference (lazy-imports `mlx_lm`). Generates via
  `stream_generate` so the run records exact token counts plus `finish_reason` and a
  `truncated` flag; `generate()` discards all three. Honors the spec's `max_output_tokens`,
  falling back to `config.MAX_TOKENS`.
- `GeminiEngine` — sync Gemini API calls (lazy-imports `google.genai`).
- `gemini_client()` — shared authenticated client (used by `GeminiEngine` **and**
  `batch.py`).
- `THINKING_CONFIG` — the single-sourced thinking settings (dynamic budget, capture
  thought summary) shared by the sync and batch paths.
- `gemini_generation` / `_gemini_text` / `_gemini_meta` / `_split_parts` — decode a
  Gemini response into visible text + metadata (also reused by `batch.py`).

### `static/` — the viewer frontend
- `app.js` / `index.html` / `style.css` — `viewer.py`: Alpine.js component (data loading,
  board sync, navigation, model-switch with position memory, metric-table filters,
  engine-baseline comparison, the playout panel and its fen-keyed cache), markup,
  and the shared styling.

## Data & config files (not code)

- `registry.json` — the dataset catalog (recipes + stats + tags). Version-controlled so
  the set of datasets is known even though the raw games aren't committed.
- `data/games/` — raw game dump from `download.py games`. **Git-ignored** (large; regenerable).
- `data/puzzles/` — Lichess puzzle DB shard from `download.py puzzles`. **Git-ignored.**
- `.lc0/` — lc0 net weights from `download.py lc0-net`. **Git-ignored** (large; downloadable).
- `data/positions/<name>/` — materialized position datasets. Committed (small). Each holds:
  - `positions-*.parquet` — the position rows.
  - `puzzles.jsonl` — puzzle-only sidecar (rating, themes, solution), puzzle datasets only.
  - `engines.jsonl` — engine annotations + the Stockfish grade column, keyed by
    `position_id`. **Git-ignored** (derived; regenerate with `engines.py`).
- `data/runs/<ts>/` — model generations. Committed. Each holds:
  - `results.jsonl` — one self-contained row per position (see below).
  - `summary.json` — run-level metrics + token usage, plus provenance (`model`, `model_id`,
    `provider`, `prompt_style`, `generation`, `seed`). A run written before prompt styles
    existed has no `prompt_style`; readers resolve that to `xml` via `config.as_prompt_style`.
  - `pending.json` — transient in-flight batch state (git-ignored; deleted on finalize).

### A `results.jsonl` row (self-contained)
Each row carries the position, ground truth, model output, and scoring — enough to
reproduce and inspect a run with nothing else:
`fen`, `move_played_san/uci`, game metadata (`white_elo`, `eco`, `opening`, …),
`prompt` (verbatim), `model_raw`, `position_analysis`, `ideas`, `candidates`
(each with `move`, `legal`, `move_uci`, `justification`), `n_candidates`,
`n_legal_candidates`, `all_candidates_legal`, `played_move_matched`, `parse_ok`,
and `meta` (token usage, thought summary, finish reason, provenance; mlx runs also carry
`truncated`). The row's format is not tagged — the run's `summary.json` holds `prompt_style`
for all of its rows.

#### Cost and timing fields, and what they actually mean

Worth reading before quoting any of these in a write-up — several are easy to misread.

| field | meaning |
|---|---|
| `input_tokens` | **summed over every round.** Each round re-sends the whole conversation, so the median tool position over the 80 committed ones reads ~37.8k (per-run medians 26.9k–49.4k). This is what the position cost, not how big the prompt was. |
| `input_tokens_first_round` | the prompt plus tool declarations — the actual prompt size. Tool arm only. |
| `thinking_tokens` / `output_tokens` | hidden reasoning and visible answer, summed over rounds. **Gemini only**: mlx models (`gemma2b/4b`, `c1-4b`) reason inside `output_tokens` and report no split, so the two are not comparable across providers. |
| `generated_tokens` | `thinking + output` — what `MAX_TOKENS_PER_POSITION` bounds. |
| `total_tokens` | `input + thinking + output`. |
| `cached_tokens` | summed over rounds. **Runs before 2026-08-18 recorded only the last round's**, understating the rate roughly 5x (4% where the true figure is ~22%); it is not recoverable from those files. |
| `secs` | wall clock for the position, both arms, including a failed generate. |
| `round_secs` | per-request wall clock, tool arm only. One entry per logical round *including the answering round*, so it is one longer than `tool_rounds`. Includes any SDK transport retry, whose tokens are invisible here — see `sdk_retries` in `summary.json`. |
| `tool_secs` | time inside the local checking tools. Pure python-chess, and measured in milliseconds, which is what makes the round count rather than the checking the thing that costs. |

## Tests

`uv run pytest`. Fully offline — no API key, no network, no cost. Most of it covers `verify.py`
— the checking tools — and half of that replays tool calls real models made, because the
malformed things `gemini-3.5-flash` actually sent are inputs no hand-written suite thinks of.
`tests/test_tool_loop.py` covers `inference._tool_loop` against a fake client, asserting the
invariants that keep a request cacheable and a thought signature intact: every request extends
the previous one verbatim, tools are identical on all of them, and the model's turn is echoed
back as the very object it arrived in.

Those calls are frozen in `tests/recorded_calls.json`, not read from `data/runs/`. Two scripts
maintain the pair, and generating a run does **not** invoke either — the suite's meaning does
not change under it, and `data/runs/` stays free to prune:

- `tests/refresh_corpus.py` — re-extract the recorded calls from `data/runs/`. Deliberate;
  run it when a new run holds calls worth testing against.
- `tests/regenerate_golden.py` — rewrite `tests/golden_replies.json`, the reply each recorded
  call gets. Run after a deliberate change to what the tools say; **the diff is the record of
  that change**, so read it rather than running this to make a test pass.

Refreshing the corpus without regenerating the golden file leaves the two out of step;
`test_golden_file_covers_the_corpus_exactly` runs first and says so.

## Tooling

- Lint: `uvx ruff check --select F,E4,E7,E9`
- Type-check: `uvx basedpyright`
