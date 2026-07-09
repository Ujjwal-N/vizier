"""Parse the model's XML response and check move legality."""

import re
from typing import TypedDict

import chess
from bs4 import BeautifulSoup

# Leading move-number notation the model often prepends to a SAN move, e.g.
# "8.Nf3", "8... h6", "12...Qb6". python-chess can't parse these, so strip them.
_MOVE_NUMBER = re.compile(r"^\s*\d*\.{1,3}\s*")


class Candidate(TypedDict):
    move: str
    justification: str | None
    legal: bool
    move_uci: str | None


class ParseResult(TypedDict):
    position_analysis: str | None
    ideas: list[str]
    candidates: list[Candidate]
    parse_ok: bool


def parse_response(raw: str) -> ParseResult:
    """Extract analysis, ideas, and (move, justification) candidates from raw output.

    Uses a lenient HTML parser (tolerates unescaped chars, missing root, and junk
    text around the tags). The final answer is isolated from any preceding
    chain-of-thought by slicing from the last <position_analysis> tag. `parse_ok`
    is True when at least one move is found.
    """
    start = raw.rfind("<position_analysis>")
    segment = raw[start:] if start != -1 else raw
    soup = BeautifulSoup(segment, "html.parser")

    analysis_tag = soup.find("position_analysis")
    analysis = analysis_tag.get_text(" ", strip=True) if analysis_tag else None
    ideas = [t.get_text(" ", strip=True) for t in soup.find_all("idea")]

    candidates: list[Candidate] = []
    for tag in soup.find_all(["move", "justification"]):
        if tag.name == "move":
            move = tag.get_text(strip=True)
            if move:
                candidates.append(
                    {
                        "move": move,
                        "justification": None,
                        "legal": False,
                        "move_uci": None,
                    }
                )
        elif candidates and candidates[-1]["justification"] is None:
            candidates[-1]["justification"] = tag.get_text(" ", strip=True)

    return {
        "position_analysis": analysis,
        "ideas": ideas,
        "candidates": candidates,
        "parse_ok": bool(candidates),
    }


def check_legal(fen: str, move: str | None) -> tuple[bool, str | None]:
    """Return (is_legal, normalized_uci) for a model move, trying SAN then UCI."""
    if not move:
        return False, None
    cleaned = _MOVE_NUMBER.sub("", move.strip()).strip().rstrip("!?")
    board = chess.Board(fen)
    for parser in (board.parse_san, board.parse_uci):
        try:
            parsed = parser(cleaned)
        except ValueError:
            continue
        if parsed in board.legal_moves:
            return True, parsed.uci()
    return False, None


def annotate_candidates(fen: str, candidates: list[Candidate]) -> list[Candidate]:
    """Attach `legal` and `move_uci` to each candidate move."""
    for cand in candidates:
        is_legal, uci = check_legal(fen, cand["move"])
        cand["legal"] = is_legal
        cand["move_uci"] = uci
    return candidates
