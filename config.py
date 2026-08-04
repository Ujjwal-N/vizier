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

# Per-request HTTP timeout (ms) for the Gemini API. Large because thinking models can
# reason for a while on a hard position and exceed the SDK's ~60s default (ReadTimeout).
REQUEST_TIMEOUT_MS: int = 300_000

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
