"""Prompt construction for chess-position inference (FEN-only baseline)."""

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


def build_messages(fen: str) -> list[dict]:
    return [{"role": "user", "content": _TEMPLATE.format(fen=fen)}]


def template() -> str:
    """The raw prompt template with a `{fen}` placeholder (for tooling/preview)."""
    return _TEMPLATE
