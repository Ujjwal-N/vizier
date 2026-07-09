# vizier

A local harness for evaluating small language models on real chess positions. It
samples positions from a Lichess game dump, asks a model for candidate moves + human-
style analysis in a fixed XML format, then checks each move's **legality** against the
board and how often the model's pick matches the **move actually played**. Runs local
models (via MLX on Apple Silicon) and the Gemini API through one interface, and ships a
web viewer to inspect results position-by-position.

## Pipeline

The project is a five-stage pipeline; each stage has a CLI entry point:

```
1. download.py     HF Lichess shards ─────────────►  data/games/      (raw game dump, ~GBs)
2. registry.py     sample + materialize positions ─►  data/positions/  (per-dataset parquet)
3. run.py / batch  run a model over a dataset ──────►  data/runs/<ts>/  (results.jsonl + summary.json)
4. rescore.py      re-score existing runs in place   (optional; after a parser/legality fix)
5. viewer.py       browse positions + model output   (local web UI)
```

Each stage reads the previous stage's output, so datasets and runs are reproducible and
join-able (every position carries its game metadata inline).

## Setup

- **Requirements:** `uv`, Python ≥ 3.14, Apple Silicon (for the local MLX model).
- **Install:** `uv sync` (deps are declared in `pyproject.toml`).
- **Gemini API:** put `GEMINI_API_KEY=...` in a `.env` file at the repo root (loaded
  automatically by `config.py`). Only needed for the `gemini-*` models; the local
  `gemma2b` model needs no key. Get a key at <https://aistudio.google.com/apikey>.

## Models

Registered in `config.MODELS` (referenced by short alias on the CLI):

| alias | provider | model id | notes |
|---|---|---|---|
| `gemma2b` | mlx (local) | `mlx-community/gemma-4-e2b-it-qat-OptiQ-4bit` | free, runs on-device |
| `gemini-flash` | gemini API | `gemini-3.5-flash` | reasoning model |
| `gemini-pro` | gemini API | `gemini-3.1-pro-preview` | reasoning model |

All are reasoning models: gemma2b reasons inline in its visible output; the gemini
models reason in a hidden channel that the harness requests and records.

## CLI quick reference

```bash
uv run download.py --target-gb 5                         # fetch game shards
uv run registry.py create mini --max-positions 100       # build a 100-position dataset
uv run registry.py list                                  # list datasets
uv run run.py --dataset mini --model gemma2b             # run a model (sync)
uv run batch.py submit --dataset mini --model gemini-flash   # queue a gemini batch (50% cheaper)
uv run batch.py fetch                                    # poll + finalize pending batches
uv run rescore.py                                        # re-score all runs from stored output
uv run viewer.py                                         # open the web viewer
```

---

# File reference

## Entry points (run with `uv run <file>.py`)

### `download.py` — fetch the raw game dump
Downloads Lichess shards from the HF `Lichess/standard-chess-games` dataset into
`data/games/`, newest partition first, until the stored size crosses `--target-gb`
(default 5). Resumable: a `manifest.json` ledger tracks what's on disk, so a rerun with
a larger target continues instead of re-fetching. Shards are stored verbatim (inline
eval/clock annotations intact; downstream PGN parsing ignores them).
- `main()` — arg: `--target-gb FLOAT`.
- Helpers: `_load_manifest`/`_write_manifest` (shard ledger), `_list_partitions`,
  `_list_shards` (walk HF partitions).

### `registry.py` — build & catalog position datasets
Materializes a named dataset from the game dump via a reproducible spec (filters +
sampling + seed) into `data/positions/<name>/`, and records it in `registry.json`.
- **Subcommands:** `create <name> --max-positions N [--min-elo] [--max-elo]
  [--time-control] [--has-eval] [--per-game] [--ply-min] [--max-games] [--seed]
  [--tags]` · `list [--tag]` · `show <name>` · `delete <name>`.
- `--max-positions` is **required** (guards against accidentally expanding the whole
  ~7M-game corpus).
- **Library API (used by the harness):** `get(name)` — dataset record lookup;
  `iter_dataset(name, limit)` — yield the dataset's position rows.

### `run.py` — synchronous runner (any model)
Runs a model over a registered dataset, one position at a time, with live per-position
output. Works for **both** local (mlx) and gemini models through the `Engine`
abstraction. Resilient: a failed position is recorded with an error and the run
continues. Writes `results.jsonl` + `summary.json` to a timestamped `data/runs/<ts>/`.
- Args: `--dataset NAME` (required), `--model ALIAS` (default `gemma2b`),
  `--limit N`, `--seed N`.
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
Serves an Alpine.js + cm-chessboard frontend plus a small JSON API to browse a run
position-by-position: the board, the model's analysis/ideas/candidates (with legal/
illegal marks), thinking summary, token usage, and the exact prompt. Auto-selects the
most recent run; switch models to compare responses on the same position; filter to
positions with ≥1 illegal move.
- Args: `--port` (default 8000), `--limit` (max dataset rows to load).
- API: `/api/sources`, `/api/run?name=<ts>`, `/api/dataset?name=<n>`.

## Libraries (imported, not run directly)

### `config.py` — central configuration
Loads `.env`, then defines everything the pipeline shares: `MODELS` (alias → provider +
id) and `ModelSpec`, `DEFAULT_MODEL`, generation settings (`TEMP=0.0`, `TOP_P=1.0`,
`MAX_TOKENS`), `REQUEST_TIMEOUT_MS`, sampling defaults (`PLY_MIN`, `SEED`), and all data
paths (`GAMES_DIR`, `POSITIONS_DIR`, `DATA_ROOT`, `REGISTRY_FILE`).

### `dataset.py` — read games, extract positions
Low-level reader over the parquet game shards.
- `_iter_random_rows(rng, per_group)` — yield games sampled uniformly across the **whole**
  corpus (shuffles all row groups, takes a few games from each, lazily) — the diversity
  engine behind every dataset.
- `_extract_plies(movetext)` — walk a game's mainline, recording the FEN before each move
  and the move played (SAN + UCI).
- `_game_meta`, `_game_id` — pull per-game metadata.

### `prepare.py` — materialize positions into parquet
Expands games into a denormalized, sharded positions dataset (one row per sampled
position, game metadata inlined for later filtering).
- `materialize(out_dir, *, filters, sampling, seed, max_positions, ...)` — the core
  builder (called by `registry.py create`). Draws games via `dataset._iter_random_rows`,
  applies filters, samples plies, stops at `max_positions`.
- `read_positions(src_dir, limit)` — stream a materialized dataset back.
- Types: `PositionRow` (the row schema), `Filters`, `Sampling`.

### `prompt.py` — the prompt template
- `build_messages(fen)` — the single source of truth for the prompt; returns one
  user-role message instructing the model to reason like a human and reply with the
  fixed `<position_analysis>/<idea>/<move>/<justification>` XML. Every model + run + path
  uses this identical prompt.
- `template()` — the raw template (for the viewer's prompt preview).

### `parse.py` — parse XML output + check legality
- `parse_response(raw)` — lenient (BeautifulSoup) extraction of analysis, ideas, and
  `(move, justification)` candidates; isolates the final answer from any preceding
  chain-of-thought. Returns `ParseResult`.
- `check_legal(fen, move)` — `(is_legal, uci)` via python-chess, trying SAN then UCI;
  strips move-number prefixes (`8...Nf3` → `Nf3`) and `!`/`?` decorations first.
- `annotate_candidates(fen, candidates)` — attach `legal` + `move_uci` to each.
- Types: `Candidate`, `ParseResult`.

### `evaluate.py` — shared scoring
Turns raw model output into scored result rows and aggregates them; used by **both**
`run.py` and `batch.py` so all runs are scored identically.
- `build_result(row, text, meta, prompt_text)` — parse one completion, score its moves,
  and assemble the full result row (position + prompt + raw output + per-move legality +
  match flags + usage `meta`).
- `summarize(...)` — roll rows up into the `summary.json` metrics (legal %, all-legal %,
  match %, parse fails, token usage).
- `aggregate_usage(results)` — sum the `*_tokens` fields across positions.

### `inference.py` — model engines
The provider-agnostic inference layer. `load_engine(alias)` returns an `Engine` (an
object with `.generate(messages) -> Generation`) for any registered model.
- `MLXEngine` — local mlx-lm inference (lazy-imports `mlx_lm`).
- `GeminiEngine` — sync Gemini API calls (lazy-imports `google.genai`).
- `gemini_client()` — shared authenticated client (used by `GeminiEngine` **and**
  `batch.py`).
- `THINKING_CONFIG` — the single-sourced thinking settings (dynamic budget, capture
  thought summary) shared by the sync and batch paths.
- `gemini_generation` / `_gemini_text` / `_gemini_meta` / `_split_parts` — decode a
  Gemini response into visible text + metadata (also reused by `batch.py`).

### `static/` — the viewer frontend
- `app.js` — Alpine.js component (data loading, board sync, navigation, model-switch
  with position memory, illegal-only filter).
- `index.html` — markup/layout.
- `style.css` — styling.

## Data & config files (not code)

- `registry.json` — the dataset catalog (recipes + stats + tags). Version-controlled so
  the set of datasets is known even though the raw games aren't committed.
- `data/games/` — raw game dump from `download.py`. **Git-ignored** (large; regenerable).
- `data/positions/<name>/` — materialized position datasets. Committed (small).
- `data/runs/<ts>/` — model generations. Committed. Each holds:
  - `results.jsonl` — one self-contained row per position (see below).
  - `summary.json` — run-level metrics + token usage.
  - `pending.json` — transient in-flight batch state (git-ignored; deleted on finalize).

### A `results.jsonl` row (self-contained)
Each row carries the position, ground truth, model output, and scoring — enough to
reproduce and inspect a run with nothing else:
`fen`, `move_played_san/uci`, game metadata (`white_elo`, `eco`, `opening`, …),
`prompt` (verbatim), `model_raw`, `position_analysis`, `ideas`, `candidates`
(each with `move`, `legal`, `move_uci`, `justification`), `n_candidates`,
`n_legal_candidates`, `all_candidates_legal`, `played_move_matched`, `parse_ok`,
and `meta` (token usage, thought summary, finish reason, provenance).

## Tooling

- Lint: `uvx ruff check --select F,E4,E7,E9`
- Type-check: `uvx basedpyright`
