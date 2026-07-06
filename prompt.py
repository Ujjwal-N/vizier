"""Prompt construction for chess-position inference (FEN-only baseline)."""

_TEMPLATE = """Analyze this chess position and recommend the strongest candidate moves.

FEN: {fen}

Respond with ONLY this XML and nothing else:
<position_analysis>one sentence assessing the position</position_analysis>
<idea>a strategic plan</idea>
<move>a candidate move in standard algebraic notation</move>
<justification>why this move fits the plans</justification>

Include exactly one <position_analysis>, one or more <idea> elements, and one or \
more <move>/<justification> pairs (each <move> immediately followed by its \
<justification>)."""


def build_messages(fen: str) -> list[dict]:
    return [{"role": "user", "content": _TEMPLATE.format(fen=fen)}]
