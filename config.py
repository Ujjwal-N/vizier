"""Shared configuration for the Gemma chess-position inference harness."""

from pathlib import Path
from typing import Literal, NotRequired, TypedDict

from dotenv import load_dotenv

PROJECT_ROOT: Path = Path(__file__).parent

# Load .env so provider credentials (e.g. GEMINI_API_KEY) are available to every
# entry point that imports config, without needing to export them in the shell.
load_dotenv(PROJECT_ROOT / ".env")


# Which prompt template a model is given and which parser reads its answer — the two are
# one choice, so they travel together. "xml" is this harness's own format (prompt._TEMPLATE
# + parse._parse_xml): analysis, ideas, and two to four <move>/<justification> pairs. "c1"
# reproduces C1-4B's training format verbatim (FEN + piece list + legal moves in, one
# `FINAL_ANSWER: <uci>` line out) — a finetune prompted in any other format measures format
# transfer, not chess.
PromptStyle = Literal["xml", "c1"]
PROMPT_STYLES: tuple[PromptStyle, ...] = ("xml", "c1")
DEFAULT_PROMPT_STYLE: PromptStyle = "xml"


class ModelSpec(TypedDict):
    # "mlx" runs locally via mlx-lm; "gemini" calls the Google Gen AI API. Every gemini
    # model we run is a reasoning model, so GeminiEngine always requests its hidden
    # thinking channel; mlx models (gemma2b) reason inline in their visible output.
    provider: Literal["mlx", "gemini"]
    # The provider's own model identifier (HF repo for mlx, API model name for gemini).
    model_id: str
    # Prompt/answer format (see PromptStyle). Omitted defaults to "xml".
    prompt_style: NotRequired[PromptStyle]
    # thinking_budget value sent in the ThinkingConfig (gemini only). Omitted defaults to
    # -1 (dynamic: think as much as needed). None omits the field entirely — the Gemma
    # models reason internally and return a thought summary, but reject any thinking_budget
    # (400 "Thinking budget is not supported"), so they must set this None.
    thinking_budget: NotRequired[int | None]
    # Optional cap on generated tokens. For gemini this is the *total* budget, spent on
    # thinking first, so for a model with no thinking-budget knob it is the only lever on
    # runaway reasoning — but it must clear typical thinking + answer or the answer is
    # starved. For mlx it is max new tokens; omitted falls back to MAX_TOKENS.
    max_output_tokens: NotRequired[int]


# Model / inference
# Aliases (the `run.py --model` choices) map a short name to a provider + model id.
MODELS: dict[str, ModelSpec] = {
    "gemma2b": {
        "provider": "mlx",
        "model_id": "mlx-community/gemma-4-e2b-it-qat-OptiQ-4bit",
    },
    "gemma4b": {
        "provider": "mlx",
        "model_id": "mlx-community/gemma-4-e4b-it-qat-OptiQ-4bit",
    },
    "gemini-flash": {
        "provider": "gemini",
        "model_id": "gemini-3.5-flash",
    },
    "gemini-pro": {
        "provider": "gemini",
        "model_id": "gemini-3.1-pro-preview",
    },
    "gemini-flash-lite": {
        # Same generation as gemini-flash (3.5), so the two differ only in tier.
        "provider": "gemini",
        "model_id": "gemini-3.5-flash-lite",
    },
    "gemma-31b": {
        "provider": "gemini",
        "model_id": "gemma-4-31b-it",
        # Reasons internally (thought summary captured) but rejects any thinking_budget,
        # so the only lever on its runaway reasoning is a total-token cap. Easy positions
        # use ~3k (2.7k thinking + answer); 16k clears that and only bites the runaway tail.
        "thinking_budget": None,
        "max_output_tokens": 16384,
    },
    "gemma-31b-c1": {
        # Same model as "gemma-31b", prompted in C1's format instead of ours: an ablation
        # isolating what the prompt alone buys (piece list + enumerated legal moves, one UCI
        # answer) on a model that was never finetuned for it. A separate alias rather than a
        # run.py flag because the viewer keys generations by alias and keeps only the newest
        # run per alias — an override would hide the xml run instead of sitting beside it.
        "provider": "gemini",
        "model_id": "gemma-4-31b-it",
        "prompt_style": "c1",
        "thinking_budget": None,
        "max_output_tokens": 16384,
    },
    "c1-4b": {
        "provider": "mlx",
        # Qwen3-4B-Instruct-2507 finetuned for chess (SFT on Stockfish-grounded CoT, then
        # DAPO RL). Plain bf16 safetensors with model_type "qwen3", which mlx-lm loads
        # directly — no MLX-converted mirror needed.
        "model_id": "UofTCSSLab/C1-4B",
        "prompt_style": "c1",
        # The cap C1's own eval uses (code/full_eval.py --max_tokens); its responses average
        # ~169 tokens, so this only bites a non-terminating generation.
        "max_output_tokens": 1024,
    },
}
DEFAULT_MODEL: str = "gemma2b"

# USD per million tokens for the sync API, read off ai.google.dev/gemini-api/docs/pricing on
# 2026-08-19. Only `gemini-3.5-flash` is priced here because it is the only model this harness
# pays for; the local mlx models cost nothing and the rest have never been run at size.
#
# `OUTPUT` covers thinking as well as the answer — Google's own table says "Output price
# (including thinking tokens)" — which is why a run's cost tracks `generated_tokens` rather
# than the visible answer. `CACHED` is the discounted rate for the part of a prompt served from
# the implicit cache, ~10x cheaper than fresh input.
#
# A rate card is not a fact about this repo and will drift. It is here to turn a run's token
# counts into a number worth deciding on, not to be authoritative: check the page before
# quoting a figure anywhere it matters.
PRICE_PER_MTOK: dict[str, float] = {"input": 1.50, "output": 9.00, "cached": 0.15}


def style_of(spec: ModelSpec) -> PromptStyle:
    """The prompt/answer style a model spec is evaluated with."""
    return spec.get("prompt_style", DEFAULT_PROMPT_STYLE)


def as_prompt_style(value: object) -> PromptStyle:
    """Coerce a persisted style tag (summary.json, pending.json) to a known style.

    Runs that predate prompt styles carry no tag, and every one of them was "xml" — so a
    missing or unrecognized value resolves to the default rather than raising.
    """
    for style in PROMPT_STYLES:
        if value == style:
            return style
    return DEFAULT_PROMPT_STYLE


# What a run is called wherever runs are compared. `generate.py`'s tool arm gets its own name
# because it is a different experiment on the same model, not another sample of the same one:
# it is prompted differently, it can call engines mid-answer, and it is asked for at most two
# moves where the baseline is asked for two to four. Left under one name the viewer's
# newest-run-wins rule silently hides one arm behind the other, which is the comparison the
# whole pipeline exists to make.
TOOL_SUFFIX = "+tool"


def run_label(alias: str, playout_mode: object = None) -> str:
    """The display name for a run of `alias` under `playout_mode`.

    A suffix rather than a prefix so a model's two arms sort adjacent — `gemini-flash` next
    to `gemini-flash+tool` — instead of every tool run collecting at one end of the table.

    Only the tool arm is renamed. A run with no mode is a plain `run.py`/`batch.py` run, and
    `generate.py --mode off` sends the identical prompt with no tools, so both are the same
    experiment and must keep the bare alias — which also leaves every run made before this
    existed labelled exactly as it was."""
    return f"{alias}{TOOL_SUFFIX}" if playout_mode == "tool" else alias

# Per-request HTTP timeout (ms) for the Gemini API — one attempt of up to five (see
# `inference.gemini_client`), so a round's worst case is ~25 minutes rather than the ~50 the
# old 600s allowed once retries were enabled. This bounds one request; `POSITION_DEADLINE_S`
# is what bounds the position those requests add up to.
#
# Generous against measurement rather than guessed: across 675 recorded per-request times the
# slowest was 145s and p99 was 78s by nearest rank, none over 300s. Still well clear of the
# SDK's ~60s default, which a thinking model blows through on a hard position (ReadTimeout).
REQUEST_TIMEOUT_MS: int = 300_000

# The hard ceiling on everything one position generates — hidden reasoning and visible output
# together, across every round of the tool loop. The API offers no such dial (`thinking_budget`
# and `max_output_tokens` are both per request); `inference._tool_loop` enforces it by spending
# the budget down request by request, failing and retrying a position that exhausts it rather
# than rationing it. That docstring records the mechanism and the failures that shaped it.
#
# 16,000, chosen off the baseline's own distribution rather than off a healthy position's cost.
# Across 2,892 gemini no-tool positions the spend is bimodal, with an empty gap between the two
# halves. Recounted as runs accumulate; every band has grown and the shape has not moved:
#
#    8,000-12,000:  84 positions, 84 parsed (100%)
#   12,000-20,000:  42 positions, 42 parsed (100%)
#   20,000-40,000:  10 positions, 10 parsed (100%)
#   40,000-60,000:   0
#   60,000+      :  43 positions, 34 parsed  (79%)   <- every parse failure is here
#
# Positions from 8k to 40k are merely hard and *all* of them answer. The pathology is a separate
# population parked at the API's own ~65k ceiling, and it is the only place a gemini baseline
# parse failure has ever occurred: 9 of 9, against 0 in the 2,713 positions under 8k. (The two
# sub-8k failures on record are `gemma2b` stopping dead on its own 4,096 cap — a different
# model against a different ceiling, and not what this dial is sized for.)
#
# So a cap has to land in the gap. At 8,000 it would truncate 179 positions to catch those 9,
# breaking 170 that would have answered — which is how a cap meant to stop runaways became the
# largest single source of parse failures in the tool arm. At 16,000 it truncates 69.
MAX_TOKENS_PER_POSITION: int = 16_000

# How far the model may reason on *one* request — the other half of the pair above, and the
# setting every committed tool run was produced with. A budget rather than a level because a
# level does not bound anything: it scales with how hard the model finds the task, and a
# runaway finds it infinitely hard. `generate.py --thinking` records the measurements this
# number comes from — the bimodal per-request spend, the runaways parked two tokens apart at
# the API's own ceiling, and the arms either side of it, where uncapped is both slower and
# less accurate. It lives here rather than in that argparse call because the viewer's Explain
# button runs the same arm and has to build the same engine; two defaults for one question is
# how the button and the workers drift apart without anyone noticing.
DEFAULT_THINKING_BUDGET: int = 8_000

# Wall clock a position may spend before the loop stops starting tool rounds — the only handle
# on time, since MAX_TOKENS_PER_POSITION bounds what a position *generates* and a request that
# times out generates nothing, so transport retries can burn hours without moving that count.
#
# Checked between rounds, never mid-request, so nothing in flight is interrupted: a round
# already running may overrun it and the answer turn is always allowed, which makes the real
# bound this plus one round plus one answer turn. 600s against a measured p50 of 40.0s and a
# p90 of 72.2s across 80 tool positions — but the worst is 403.6s, so the headroom is 1.49x,
# not the 2.3x an earlier 257.4s worst case suggested. That position (`001aK`) spent every one
# of those seconds waiting: 4,795 tokens over 13 requests, four of them 60-92s each, and zero
# SDK retries. Nothing we send explains it, which is exactly why the bound is wall clock and
# not tokens — and why 600 should be treated as one bad position away from firing.
POSITION_DEADLINE_S: float = 600.0

# How many tool-calling rounds one position may take. Rounds, not calls: several calls in one
# model turn cost one round between them — though the model rarely takes that offer, at 1.10
# calls per round across the recorded runs.
#
# A backstop, not the real bound — `MAX_TOKENS_PER_POSITION` is. It survives because each round
# re-sends the whole conversation, so input cost grows quadratically in a way the token budget
# does not see: across the recorded runs a 3-round position averages 12,832 input tokens, a
# 6-round one 29,028, a 9-round one 52,522 and a 12-round one 75,692.
#
# **Raised 12 -> 20 on 2026-08-21**, with `get_piece_positions`. The cap was binding on 9 of 80
# recorded positions (11%), and those nine are already 20% of all input spend — so this is the
# expensive end of the distribution and the raise is paid for by the positions that reach it,
# not by the median, which is 7 and unmoved. What makes it worth doing now is that the new tool
# removes the commonest reason a position ran long: rounds spent working out where a piece
# stands, one square at a time. If the median climbs toward this number the answer is a prompt
# fix, not a bigger number here.
#
# 40 was tried once and is the counter-example — raised together with the request timeout, it
# made the slow tail worse rather than better. 20 moves one dial, and `POSITION_DEADLINE_S`
# still bounds the wall clock either way.
#
# Exhausting it costs the checking, not the answer: `_tool_loop` always follows with a forced
# answer turn, so the position answers mid-checking and flags `rounds_exhausted`.
MAX_TOOL_ROUNDS: int = 20

# The gemma2b variant emits a long chain-of-thought before the answer XML.
# Measured response lengths are ~900-1100 generated tokens, so 4096 is comfortable
# headroom that also caps any degenerate non-terminating generation.
MAX_TOKENS: int = 4096
# Greedy decoding (temp=0) for a deterministic, reproducible eval baseline: we want
# the model's single most-likely answer, not a random sample. The model's own default
# is temp=1.0/top_k=64/top_p=0.95 (for open-ended chat) — switch to that if we later
# want output diversity across runs.
TEMP: float = 0.0
TOP_P: float = 1.0

# Dataset
DATASET: str = "Lichess/standard-chess-games"

# Position sampling: pick one random ply per game, from PLY_MIN up to (but excluding)
# the game's final ply — the last position is the one the game-ending move is played
# from (often a forced mate/stalemate), which has no plan to analyze. PLY_MIN skips
# amateur level book openings; there is no numeric upper cap, so late-middlegame and endgame
# positions are included.
PLY_MIN: int = 10
SEED: int = 0

# Output
DATA_ROOT: Path = PROJECT_ROOT / "data" / "runs"

# Bulk game dump: native parquet shards downloaded from the HF dataset (see
# download.py). The immutable source of truth that positions are read from.
GAMES_DIR: Path = PROJECT_ROOT / "data" / "games"

# Lichess puzzle DB: the CC0 puzzle dump as a HF dataset of parquet shards (auto-converted
# from Lichess's csv.zst), the source of truth for puzzle datasets (see download.py /
# prepare.materialize_puzzles). Cached under data/ (ignored), same as the games dump.
PUZZLE_DATASET: str = "Lichess/chess-puzzles"
PUZZLE_DIR: Path = PROJECT_ROOT / "data" / "puzzles"

# Derived positions dataset: denormalized, sharded parquet materialized from the
# game dump by prepare.py (one row per sampled position).
POSITIONS_DIR: Path = PROJECT_ROOT / "data" / "positions"

# lc0 network weights (the BT4 policy net used for no-search policy). Large (~365 MB),
# gitignored, fetched by `download.py lc0-net` (engines.py fails loud if it's absent).
LC0_DIR: Path = PROJECT_ROOT / ".lc0"

# Dataset registry ledger. Lives outside data/ (which is gitignored) so the catalog
# of dataset recipes is version-controlled; the datasets themselves stay ignored.
REGISTRY_FILE: Path = PROJECT_ROOT / "registry.json"
