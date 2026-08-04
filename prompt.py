"""Prompt construction for chess-position inference, one template per prompt style.

"xml" is the harness's own FEN-only baseline; "c1" is C1-4B's training format. See
config.PromptStyle — the style also selects the answer parser (parse.parse_response).
"""

import chess

import config

_TEMPLATE = """You are a strong chess coach analyzing a position. Think like a human \
player, not an engine: reason about plans, pawn structure, king safety, piece \
activity, and the concrete ideas behind the moves. Do not produce numeric \
evaluations, centipawn scores, or engine-style "best line" calculations.

FEN: {fen}

Weigh the candidate moves a thoughtful human would seriously consider, then recommend \
the ones you would actually play. Most positions offer a few reasonable candidates — \
give two to four. If the position has a single clearly best move, giving just one is fine.

Respond with ONLY this XML and nothing else:
<position_analysis>your assessment of the position</position_analysis>
<idea>a strategic plan or theme in the position</idea>
<idea>another plan worth weighing</idea>
<move>a candidate move in standard algebraic notation</move>
<justification>why this move fits the plans</justification>
<move>another candidate move</move>
<justification>why this move is worth considering</justification>

Include exactly one <position_analysis>, one or more <idea> elements, and one or \
more <move>/<justification> pairs (each <move> immediately followed by its \
<justification>), ordered from strongest to weakest."""

# C1-4B's prompt, byte-identical to the builder it was trained and evaluated with (the C1
# repo's code/utils.py get_minimal_prompt). Do not reword or reflow it: the model was
# optimized against exactly these bytes, so any edit — whitespace included — is a
# distribution shift, and the run stops measuring what C1 reports.
_C1_TEMPLATE = (
    "You are given a chess position in FEN: {fen}.\n"
    "Piece positions: {pieces}\n"
    "Legal moves: {legal_moves}\n"
    "Find the best move for the side to play.\n"
    "Analyze step by step and explain your reasoning.\n"
    "Finish with a single line formatted EXACTLY as:\n"
    "FINAL_ANSWER: <answer>\n"
    "Use UCI notation (e.g., e2e4, c2b1q) for the final answer."
)

# get_piece_arrangement's emission order: both colors, each piece type strongest-first.
_C1_COLORS: tuple[str, ...] = ("White", "Black")
_C1_PIECE_ORDER: tuple[str, ...] = ("King", "Queen", "Rook", "Bishop", "Knight", "Pawn")


def _c1_piece_arrangement(board: chess.Board) -> str:
    """The occupied squares per piece kind, as C1's get_piece_arrangement formats them."""
    groups: dict[str, list[str]] = {}
    for square in chess.SQUARES:
        piece = board.piece_at(square)
        if piece is None:
            continue
        color = "White" if piece.color == chess.WHITE else "Black"
        name = chess.piece_name(piece.piece_type).capitalize()
        groups.setdefault(f"{color} {name}", []).append(chess.square_name(square))
    parts: list[str] = []
    for color in _C1_COLORS:
        for name in _C1_PIECE_ORDER:
            key = f"{color} {name}"
            squares = groups.get(key)
            if squares is not None:
                # Interpolating the list itself is deliberate: the reference builds this with
                # an f-string over a Python list, so the prompt really does carry the repr —
                # "White King: ['e1']", brackets and quotes included.
                parts.append(f"{key}: {sorted(squares)}")
    return ", ".join(parts)


def _c1_prompt(fen: str) -> str:
    board = chess.Board(fen)
    return _C1_TEMPLATE.format(
        fen=fen,
        pieces=_c1_piece_arrangement(board),
        legal_moves=", ".join(move.uci() for move in board.legal_moves),
    )


def build_messages(
    fen: str, style: config.PromptStyle = config.DEFAULT_PROMPT_STYLE
) -> list[dict]:
    """The prompt for one position, as a single user message (neither style has a system
    prompt — C1's own eval sends none either)."""
    content = _c1_prompt(fen) if style == "c1" else _TEMPLATE.format(fen=fen)
    return [{"role": "user", "content": content}]


def template(style: config.PromptStyle = config.DEFAULT_PROMPT_STYLE) -> str:
    """The raw template for a style (for tooling/preview).

    "xml" has a single `{fen}` placeholder a caller can fill itself; "c1" also has
    `{pieces}` and `{legal_moves}`, which are derived from the FEN at build time, so it is
    a preview only — use build_messages to get a usable prompt.
    """
    return _C1_TEMPLATE if style == "c1" else _TEMPLATE
