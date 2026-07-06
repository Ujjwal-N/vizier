"""Shared configuration for the Gemma chess-position inference harness."""

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).parent

# Model / inference
MODEL: str = "mlx-community/gemma-4-e2b-it-qat-OptiQ-4bit"
# This Gemma-4 variant emits a long chain-of-thought before the answer XML.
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

# Derived positions dataset: denormalized, sharded parquet materialized from the
# game dump by prepare.py (one row per sampled position).
POSITIONS_DIR: Path = PROJECT_ROOT / "data" / "positions"

# Dataset registry ledger. Lives outside data/ (which is gitignored) so the catalog
# of dataset recipes is version-controlled; the datasets themselves stay ignored.
REGISTRY_FILE: Path = PROJECT_ROOT / "registry.json"
