"""Parse a model's response into candidate moves and check their legality.

One parser per prompt style (config.PromptStyle): "xml" reads this harness's own tag
format, "c1" reads C1-4B's single `FINAL_ANSWER: <uci>` line. Both produce a ParseResult,
so everything downstream is format-agnostic.
"""

import re
from typing import TypedDict

import chess
from bs4 import BeautifulSoup

import config

# Leading move-number notation the model often prepends to a SAN move, e.g.
# "8.Nf3", "8... h6", "12...Qb6". python-chess can't parse these, so strip them.
_MOVE_NUMBER = re.compile(r"^\s*\d*\.{1,3}\s*")

# C1-4B's answer line, verbatim from the reward function it was trained against (the C1
# repo's code/chess_reward_function.py extract_chess_move_from_response). Matched with
# re.search — the FIRST occurrence wins, unlike the xml parser's last-tag rule — and
# lowercased, so our scoring stays bit-compatible with theirs.
_C1_ANSWER = re.compile(r"FINAL_ANSWER:\s*([a-h][1-8][a-h][1-8][qrbn]?)", re.IGNORECASE)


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


def parse_response(
    raw: str, style: config.PromptStyle = config.DEFAULT_PROMPT_STYLE
) -> ParseResult:
    """Extract analysis, ideas, and candidate moves from raw output, per the model's style."""
    return _parse_c1(raw) if style == "c1" else _parse_xml(raw)


def _parse_c1(raw: str) -> ParseResult:
    """C1-4B emits free-form reasoning, then one `FINAL_ANSWER: <uci>` line.

    Mapped onto ParseResult: the reasoning *preceding* the answer line becomes
    `position_analysis` (it is prose about the position, and the field the viewer renders as
    the model's analysis). `ideas` stays empty — the model emits no discrete plan list, and
    slicing the prose into pseudo-ideas would invent structure that downstream code then
    counts as real. The single move becomes one candidate with no justification: the
    reasoning is not per-move and is already stored once as the analysis.
    """
    match = _C1_ANSWER.search(raw)
    if match is None:
        # No answer line. Written for a generation cut off at max_tokens, but that is not what
        # the recorded c1 runs show: all 10 failures in `20260730_000900` came back with `raw`
        # empty after an API error, so there is nothing to keep and `position_analysis` lands
        # None. Truncation does happen — 11 cases on disk — but every one is in the xml arm.
        # Keep whatever text there is so a non-empty row stays inspectable, and report it.
        return {
            "position_analysis": raw.strip() or None,
            "ideas": [],
            "candidates": [],
            "parse_ok": False,
        }
    candidate: Candidate = {
        "move": match.group(1).lower(),
        "justification": None,
        "legal": False,
        "move_uci": None,
    }
    return {
        "position_analysis": raw[: match.start()].strip() or None,
        "ideas": [],
        "candidates": [candidate],
        "parse_ok": True,
    }


def _parse_xml(raw: str) -> ParseResult:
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


def clean_move(move: str) -> str:
    """Strip the notation a model wraps a move in: move numbers and trailing !/?.

    Shared with verify.py, which cleans the same tokens out of a whole sequence — one place
    that knows what a model's move text looks like, rather than two that drift apart.
    """
    return _MOVE_NUMBER.sub("", move.strip()).strip().rstrip("!?")


def check_legal(fen: str, move: str | None) -> tuple[bool, str | None]:
    """Return (is_legal, normalized_uci) for a model move, trying SAN then UCI."""
    if not move:
        return False, None
    cleaned = clean_move(move)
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
