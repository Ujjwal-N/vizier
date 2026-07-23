"""Shared configuration for the Gemma chess-position inference harness."""

from pathlib import Path
from typing import Literal, TypedDict

from dotenv import load_dotenv

PROJECT_ROOT: Path = Path(__file__).parent

# Load .env so provider credentials (e.g. GEMINI_API_KEY) are available to every
# entry point that imports config, without needing to export them in the shell.
load_dotenv(PROJECT_ROOT / ".env")


class ModelSpec(TypedDict):
    # "mlx" runs locally via mlx-lm; "gemini" calls the Google Gen AI API. Every gemini
    # model we run is a reasoning model, so GeminiEngine always requests its hidden
    # thinking channel; mlx models (gemma2b) reason inline in their visible output.
    provider: Literal["mlx", "gemini"]
    # The provider's own model identifier (HF repo for mlx, API model name for gemini).
    model_id: str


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
}
DEFAULT_MODEL: str = "gemma2b"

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
