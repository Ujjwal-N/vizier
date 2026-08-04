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
1. download.py     HF Lichess shards / puzzles / lc0 net ─►  data/games/, data/puzzles/, .lc0/
2. registry.py     sample + materialize positions ─────────►  data/positions/  (per-dataset parquet)
3. engines.py      annotate maia/lc0/sf moves + SF grades ─►  data/positions/<name>/engines.jsonl
4. run.py / batch  run a model over a dataset ─────────────►  data/runs/<ts>/  (results.jsonl + summary.json)
5. rescore.py      re-score existing runs in place          (optional; after a parser/legality fix)
6. viewer.py       browse positions, baselines + metrics    (local web UI)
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
uv run rescore.py                                        # re-score all runs from stored output
uv run viewer.py                                         # open the web viewer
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
- **CLI:** `uv run engines.py [--dataset NAME] [--engines maia,lc0,sf,sf10] [--limit N]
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
- Args: `--port` (default 8000).
- API: `GET /` (frontend), `GET /api/sources`, `GET /api/metrics?type=<puzzles|positions>`,
  `GET /api/positions?type=<puzzles|positions>`.

## Libraries (imported, not run directly)

### `config.py` — central configuration
Loads `.env`, then defines everything the pipeline shares: `MODELS` (alias → provider +
id) and `ModelSpec`, `DEFAULT_MODEL`, generation settings (`TEMP=0.0`, `TOP_P=1.0`,
`MAX_TOKENS` — the default generated-token cap, which a spec's `max_output_tokens`
overrides per model), the prompt-style vocabulary (`PromptStyle`, `PROMPT_STYLES`,
`DEFAULT_PROMPT_STYLE`, plus `style_of(spec)` and `as_prompt_style(value)` — the latter
coerces a style tag persisted in `summary.json`/`pending.json`, resolving anything missing
or unknown to `xml`, since every run predating prompt styles was `xml`),
`REQUEST_TIMEOUT_MS`, sampling defaults (`PLY_MIN`, `SEED`), and all data
paths (`GAMES_DIR`, `PUZZLE_DIR`, `POSITIONS_DIR`, `LC0_DIR`, `DATA_ROOT`,
`REGISTRY_FILE`) plus the source dataset ids (`DATASET`, `PUZZLE_DATASET`).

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
- `app.js` — Alpine.js component (data loading, board sync, navigation, model-switch with
  position memory, metric-table filters, engine-baseline comparison).
- `index.html` — markup/layout.
- `style.css` — styling.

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

## Tooling

- Lint: `uvx ruff check --select F,E4,E7,E9`
- Type-check: `uvx basedpyright`
