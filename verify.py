"""Settle a claim about a position — this one, or one a move sequence reaches.

`get_critical_line` fixes calculation: it hands the model a line it could not have found.
Nothing fixed *perception*, and perception is where the answers still go wrong — a knight on
the square beside the one it is really on, a fork against a piece captured three plies back, a
mate the king walks out of. The failures cluster on positions a few moves ahead, because until
now nothing let the model look at one.

ChessQA (arXiv 2510.23948) measures exactly this and calls it the dominant LLM chess failure:
board-state hallucination, phantom pieces, a knight remembered on the wrong square. Its causal
test is the one worth quoting — pasting the piece arrangement into the prompt lifts Gemini 2.5
Flash from 24.1% to 31.0% overall, so what is missing is perception rather than reasoning.

**These tools answer claims. They do not supply facts.** The model works the position out and
says what it believes; this says whether that holds, and when it does not, what is true of the
squares it named. Not what other tactics are there, not a summary of the position. A tool that
volunteered a *finding* would be answering the question the model was asked, and the answer
would stop being the model's — and a model handed findings parrots them: refute one fork while
listing the two real ones and the next answer is about those two, chosen by a detector rather
than by anything that understood the position.

**The line is a finding, not a fact, and board state is on the fact side.** Where a piece stands
is bookkeeping, not analysis, and a model made to work it out spends its budget on the one part
of the task that was never the point: watched live, a position spent 7,938 generated tokens in a
single round expanding `1P2q1PP` rank by rank, out loud, and got it wrong. So the board is given
away freely — `get_piece_positions` hands over the whole arrangement, the prompt carries the
same listing beside the FEN, a mismatch hands back the real FEN, an illegal move comes back with
the legal ones, and a refuted placement says where the piece actually is. What stays withheld is
every motif the model did not name. Motifs are where "make it work" earns something; squares are
where it only costs.

**Why six of the seven detectors are geometric.** They are ports of ChessQA's released
`dataset/02_motifs.py` — its *code*, not its paper, which describes a pin rule the shipped
generator contradicts. That means attack geometry, not legality: a pinned piece still attacks
the squares it attacks (FIDE 3.1.3), a fork of two defended pawns is a fork, and a skewer nobody
can play is a skewer. Deliberate, and it has a known cost — ChessQA's own worked failure D.4 is
a model refusing to call a skewer a skewer because it was not practically playable. So some
refutations are this convention rather than the model being wrong, which is what the `refuted`
count in a run summary has to be read against. The docstrings the model reads say so outright
for that reason.

`hanging` is the exception, and not a ChessQA motif: it plays the exchange out and answers yes
only when taking wins material, so a piece defended from behind through its own attacker is not
hanging. Geometry cannot answer that question — attacker and defender counts get it wrong the
moment the exchange order matters — and unlike the other six there is no published gold set
holding the definition still. Changing the convention therefore means changing three places:
the detector, `check_motif`'s docstring, and here.

**Why the FEN is read but never answered from.** The tools take the FEN of the position under
analysis and compute from the closed-over root regardless. Asking for it is what makes a call
self-contained: the model states the position it is reasoning about rather than relying on
anything the tool remembers between calls, and nothing here remembers anything. The argument is not dead: it is
parsed, compared on board and side to move, diffed down to the square, prefixed to the reply as
FEN-MISMATCH, and counted per position as `positions_fen_mismatch`. What it never becomes is the
board. A model that cannot hold a position in its head is not one you want retyping a position
into a lookup — but asking it to write the FEN down turns that risk into a reading: a mismatch
is board drift, caught and recorded rather than silently answered.

Pure python-chess: no Stockfish, no maia, microseconds a call. That is what lets a worker
answer these inside a model request without holding a lock or an engine (see generate.py).
"""

import re
from collections.abc import Callable, Iterable, Mapping

import chess

import parse
import playout

# ChessQA's skewer ladder. The king's 100 exists so that every skewer through it counts as one,
# which is the point of the motif.
VALUES: Mapping[chess.PieceType, int] = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 100,
}

# The six geometric detectors plus `hanging`.
#
# Do not make `motif` a `Literal` in the tool signature. It compiles to a proper schema enum,
# which is the better contract, but google-genai then invokes through `isinstance(value,
# annotation)` (`_extra_utils.py:275`) and a subscripted generic raises there — so every call
# returns a Python TypeError string where the answer should be. The SDK swallows it, nothing
# local catches it, and the first signal is a paid run. Still live in 2.10.0. Enforced below
# and in the docstring the model reads instead.
MOTIFS: tuple[str, ...] = (
    "pin",
    "skewer",
    "fork",
    "battery",
    "discovered_check",
    "double_check",
    "hanging",
)

# The ray movers, and so the only pieces that can pin, skewer or be discovered past: each of
# those needs a line with something standing in it. A knight has no square between it and its
# target, so nothing can be interposed there and nothing uncovered.
_SLIDERS = (chess.BISHOP, chess.ROOK, chess.QUEEN)

# PGN furniture a model pastes along with the moves and means nothing by: result tokens,
# NAGs, and the braces/parens around comments and sidelines. Stripped rather than rejected —
# refusing a sequence over a trailing "*" would be a correction about nothing.
_RESULTS = frozenset({"*", "1-0", "0-1", "1/2-1/2", "½-½"})
_COMMENT = re.compile(r"\{[^}]*\}|\([^)]*\)|\$\d+")

# How a piece on a square is written. Letter case carries nothing — `_COLOUR_GROUP` has why.
# A bare square asks what stands there and is answered: "do not volunteer" governs motifs, not
# board structure, and refusing cost rounds while models asked anyway — twenty times across two
# runs, once with sixteen squares in one call.
_PIECE_CLAIM = re.compile(r"^([KQRBNPkqrbnp])?([a-h][1-8])$")
# The plural is accepted because of how a list splits. "pawns b4, g4, h3" is one heading over
# three squares, but splitting on commas leaves the word attached to the first alone — "pawns b4",
# then bare "g4" and "h3". The bare two already read as pawns under a colour heading; without the
# `s?` the first was the only unreadable claim in an otherwise perfect call.
_NAMED_CLAIM = re.compile(
    r"^(?:(white|black)\s+)?(king|queen|rook|bishop|knight|pawn)s?\s*(?:at|on)?\s*([a-h][1-8])$",
    re.IGNORECASE,
)

_SQUARE = re.compile(r"[a-h][1-8]")

# "White:" / "Black:" heading a run of claims — how colour is meant to be stated.
#
# Case was the previous channel and models could not carry it: 86 of 613 claims came back
# inverted, and in half the affected calls *every* one was, so a whole call went out under the
# wrong convention rather than slipping on a piece. Algebraic notation writes Rf8 and Kg8, letter
# always upper case, colour never encoded; FEN case only lives inside a FEN. We were asking for
# the rarer convention in a place that looks like move notation.
#
# A heading fixes salience rather than notation — which list a piece goes in is not a choice
# inattention can get wrong — and matches how models already write: the claims that prompted
# this were eight Black pieces in a row.
_COLOUR_GROUP = re.compile(r"(?i)^(white|black)\s*:\s*(.*)$")


def grouped_claims(claims: str) -> "list[tuple[str, chess.Color | None]]":
    """Each claim with the colour of the group it was written under, or None if ungrouped."""
    out: "list[tuple[str, chess.Color | None]]" = []
    colour: "chess.Color | None" = None
    for part in re.split(r"[,;\n]", claims):
        text = part.strip()
        if not text:
            continue
        if head := _COLOUR_GROUP.match(text):
            colour = head.group(1).lower() == "white"
            text = head.group(2).strip()
            if not text:
                continue
        out.append((text, colour))
    return out


# --- replay -------------------------------------------------------------------


def ply_count(moves: str) -> int:
    """How many plies a claimed sequence runs — 0 when the claim is about the root itself.

    For `evaluate.tool_stats`, which splits claim accuracy by how far ahead the claim reached.
    That split is the whole point of these tools: a model that reads the board in front of it
    correctly and loses it four plies out looks identical to one that never loses it, unless
    the two are counted apart."""
    return len(_tokens(moves))


def move_tokens(moves: str) -> list[str]:
    """The move tokens of a SAN/PGN fragment — public for `evaluate.tool_stats`, which reads
    the given line out of the trace to tell an on-line check from a search."""
    return _tokens(moves)


def _tokens(moves: str) -> list[str]:
    """The move tokens of a SAN/PGN fragment, with the numbering and furniture dropped."""
    out: list[str] = []
    for raw in _COMMENT.sub(" ", moves).replace(",", " ").split():
        token = parse.clean_move(raw)
        if token and token not in _RESULTS:
            out.append(token)
    return out


# A movetext line always opens with a move number, because the line is generated PGN. A block
# with no such line is one of `playout`'s prose trailers.
_MOVETEXT = re.compile(r"^\s*\d+\.")
# SAN as `playout` writes it: castling, a piece move, or a pawn move with an optional promotion.
_SAN = re.compile(
    r"^(?:O-O(?:-O)?|[KQRBN][a-h]?[1-8]?x?[a-h][1-8]"
    r"|[a-h](?:x[a-h])?[1-8](?:=[QRBN])?)[+#]?$"
)


def _line_moves(block: str) -> list[str]:
    """The moves in one block of the line, with its heading and its trailer dropped.

    Three filters, none sufficient alone. A block with no movetext line is a trailer, dropped
    whole — by the block, because the `max_plies` label ends "...of the Ne5 line" and `Ne5` is
    a move. A heading goes by position, always a block's first line: a SAN filter cannot catch
    "After Bd6:" because that names a move too, and it was arriving as a duplicated first ply.
    What survives is filtered to SAN-shaped tokens. Only the front line is dropped, because a
    sideline can wrap and taking its closing paren leaves `_COMMENT` unable to pair it.

    Both leaks fed the off-line check, which compares token by token: `UMBlXuHl_15` played the
    engine's line exactly and was told it was five plies off it and to drop it.

    Retained for `tests/` only. Production hands `tools` the move lists themselves, so nothing
    parses the rendering back out any more — but a test with a rendered line still has to.
    """
    lines = block.splitlines()
    if not any(_MOVETEXT.match(ln) for ln in lines):
        return []
    if lines and not _MOVETEXT.match(lines[0]):
        lines = lines[1:]
    return [token for token in move_tokens("\n".join(lines)) if _SAN.match(token)]


def replay(
    root: chess.Board, moves: str
) -> "tuple[chess.Board | None, list[str], str]":
    """Play `moves` out from `root`: the position they reach, their SAN, and what went wrong.

    Returns a board only when every token landed. The failure message is written for the model
    and is the whole value of a failed call — it is the first moment anything has been able to
    tell it that the sequence it has been reasoning from does not exist.

    Four failures are told apart because they mean different things. An illegal move is a
    move-order slip or an invented piece. An ambiguous one is a real position the model has
    only half-specified. A **phantom capture** — an `x` written against an empty square — is
    the interesting one: python-chess parses `Nxg5` onto an empty g5 without complaint, so
    without this check it scores as a clean legal move, and it is one of the clearest signals
    that the board the model is holding is not the board in front of it. A **lying suffix**
    (`_bad_suffix`) is that same signal aimed at the king: `Qh5+` parses whether or not it
    gives check, `#` whether or not it mates.
    """
    board = root.copy()
    sans: list[str] = []
    for i, token in enumerate(_tokens(moves), start=1):
        try:
            move = board.parse_san(token)
        except chess.AmbiguousMoveError:
            options = _disambiguations(board, token)
            where = f" (after {_numbered(root, sans)})" if sans else ""
            return (
                None,
                sans,
                (
                    f"ERROR — {token!r} is ambiguous at ply {i}{where}: "
                    + (
                        f"say which of {', '.join(options)} you mean."
                        if options
                        else "more than one piece can go there. Name the file or rank "
                        "it comes from."
                    )
                ),
            )
        except chess.IllegalMoveError, chess.InvalidMoveError, ValueError:
            move = _as_legal_uci(board, token)
            if move is None:
                mover = "White" if board.turn == chess.WHITE else "Black"
                where = f" (after {_numbered(root, sans)})" if sans else ""
                return (
                    None,
                    sans,
                    (
                        f"ERROR — {token!r} is not legal at ply {i}{where}. It is {mover} to move "
                        f"there; {_alternatives(board, token)}"
                    ),
                )
        if "x" in token and not board.is_capture(move):
            square = chess.square_name(move.to_square)
            return (
                None,
                sans,
                (
                    f"ERROR — you wrote {token!r} at ply {i}, but {square} is empty: nothing is "
                    f"captured there. Check what you think stands on {square} before going on."
                ),
            )
        if wrong := _bad_suffix(board, move, token):
            return None, sans, f"ERROR — you wrote {token!r} at ply {i}, but {wrong}"
        sans.append(board.san(move))
        board.push(move)
    return board, sans, ""


def _bad_suffix(board: chess.Board, move: chess.Move, token: str) -> str:
    """Whether a `+` or `#` on a token is a lie, and how.

    The same class of signal as a phantom capture and just as invisible: python-chess accepts
    `Qh5+` whether or not the move gives check, so an unchecked sequence carries the model's
    belief about the king's safety through as though it had been confirmed. It is a claim, so
    it is treated as one.
    """
    if not token.endswith(("+", "#")):
        return ""
    board.push(move)
    check, mate = board.is_check(), board.is_checkmate()
    board.pop()
    if token.endswith("#") and not mate:
        return "it is not mate — " + (
            "the check has replies." if check else "it is not check."
        )
    if token.endswith("+") and not check:
        return "it does not give check."
    return ""


def _alternatives(board: chess.Board, token: str, limit: int = 8) -> str:
    """What the piece the model tried to move can actually do here.

    Every error a tool returns has to leave the model able to carry on. "No such move" does
    not: it says the sequence is broken without saying what would mend it, and a model with
    nowhere to go re-derives the position instead — which is how one request span to 62,915
    thinking tokens and produced no answer at all. Scoped to the piece the model named rather
    than the whole legal-move list, so it corrects without becoming a lookup.
    """
    kind = token[0] if token[:1] in "KQRBN" else ""
    moves = [board.san(m) for m in board.legal_moves]
    same = [m for m in moves if (m.startswith(kind) if kind else m[:1] in "abcdefgh")]
    shown = sorted(same or moves)[:limit]
    named = (
        chess.piece_name(chess.Piece.from_symbol(kind).piece_type) if kind else "pawn"
    )
    if not same:
        return f"there is no legal {named} move at all. Legal here: {', '.join(shown)}."
    return f"the {named} can play: {', '.join(shown)}."


def _disambiguations(board: chess.Board, token: str) -> list[str]:
    """Every legal move an ambiguous `token` could have meant, written out in SAN.

    Derived from the position, not illustrated from a fixed example. The old message showed
    "e.g. Nbd2 or N1d2" whatever the board held, and on the position that caught this neither
    was legal and neither knight was on the b-file — so a model copying the form of the example
    wrote another illegal move and came straight back. An error that suggests a wrong answer is
    worse than one that suggests none.
    """
    squares = _SQUARE.findall((parse.clean_move(token) or token).lower())
    if not squares:
        return []
    dest = chess.parse_square(squares[-1])
    kind = (
        chess.Piece.from_symbol(token[0]).piece_type
        if token[:1] in "KQRBN"
        else chess.PAWN
    )
    return sorted(
        board.san(m)
        for m in board.legal_moves
        if m.to_square == dest and board.piece_type_at(m.from_square) == kind
    )


def _as_legal_uci(board: chess.Board, token: str) -> "chess.Move | None":
    """The token read as UCI, if that is legal here — models mix the two notations."""
    try:
        move = board.parse_uci(token)
    except ValueError:
        return None
    return move if move in board.legal_moves else None


def _numbered(root: chess.Board, sans: Iterable[str]) -> str:
    """A played sequence in the position's real move numbers, e.g. "17... Nf5 18. exf5".

    Real numbers rather than 1..n for the reason playout.numbering gives: the model is holding
    a FEN, and a line that disagrees with it about what move it is becomes a fact the model
    then reasons from.
    """
    label = playout.numbering(root)
    parts: list[str] = []
    for i, san in enumerate(sans, start=1):
        mark = label(i)
        parts.append(f"{mark} {san}" if i == 1 or mark.endswith(".") else san)
    return " ".join(parts)


def piece_lines(board: chess.Board) -> list[str]:
    """Where every piece stands, one line per colour.

    Shared by `get_piece_positions` and by the prompt's opening block, deliberately: the board a
    model is handed at the start should be written the way the board it asks for later is
    written, or it has two formats to hold instead of one. One function is what makes that true
    by construction rather than by matching two pieces of code by eye.

    Heaviest piece first, and within a type by file then rank, so a listing reads left to right
    across the board; `chess.SquareSet` iterates bottom to top. Piece types are numbered PAWN=1
    up to KING=6, so descending is already the order to read in.

    **Spelled out, not lettered.** `Bh7` puts the piece on the one channel a model reads worst —
    a single letter whose case is the only thing telling a bishop from the b-file, in a string
    where `b4` beside it means a file. That is colour-by-case (`_COLOUR_GROUP`) on a narrower
    channel. This is text a model reads rather than writes, so the characters cost nothing, and
    `check_board` takes the form back verbatim (`_NAMED_CLAIM`) so a listing round-trips.
    """
    rows: list[str] = []
    for colour, side in ((chess.WHITE, "White"), (chess.BLACK, "Black")):
        pieces: list[str] = []
        pawns: list[str] = []
        squares = sorted(
            chess.SquareSet(board.occupied_co[colour]),
            key=lambda sq: (
                -(board.piece_type_at(sq) or 0),
                chess.square_file(sq),
                chess.square_rank(sq),
            ),
        )
        for square in squares:
            kind = board.piece_type_at(square)
            if (
                kind is None
            ):  # unreachable: `occupied_co` is where the squares came from
                continue
            name = chess.square_name(square)
            if kind == chess.PAWN:
                pawns.append(name)
            else:
                pieces.append(f"{_upper_first(chess.piece_name(kind))} {name}")
        if pawns:
            pieces.append("pawns " + ", ".join(pawns))
        rows.append(f"{side}: {', '.join(pieces) if pieces else 'nothing'}")
    return rows


def _upper_first(text: str) -> str:
    """Capitalise the first letter and leave every other character alone."""
    return text[:1].upper() + text[1:]


def _after(root: chess.Board, sans: list[str]) -> str:
    """ "after 17... Nf5 18. exf5" — or "here" when the claim was about the root itself."""
    return f"after {_numbered(root, sans)}" if sans else "in this position"


# --- what the model handed us -------------------------------------------------


def fen_note(root: chess.Board, fen: str) -> str:
    """A warning when the model's FEN is not the position under analysis, else "".

    Reported, never obeyed. The board it names is not consulted for anything: answering about
    the position a model believes it is looking at would make a drifted board self-confirming,
    which is the failure this module exists to catch. The mismatch is named down to the square
    because "your FEN is wrong" is not something a model can act on.
    """
    # **Not given is not unreadable.** Every parameter here defaults to "", so omitting the FEN
    # is legal — and it answered "I could not read that FEN", which is false, tells the model to
    # go fix a string it never sent, and counts as `positions_fen_mismatch`, a board-drift signal
    # raised by a call that never drifted. Measured: 9 of 13 checking calls in one run.
    #
    # Said rather than passed over, because the FEN is what makes a call state the position it
    # reasons about — but said as its own thing, so nothing downstream reads it as drift.
    text = "" if fen is None else str(fen).strip()
    if not text:
        return (
            f"NO FEN — answered for the position under analysis. {_the_position(root)}"
        )
    try:
        given = chess.Board(text)
    except ValueError:
        return f"FEN-MISMATCH — I could not read that FEN. {_the_position(root)}"
    if given.board_fen() == root.board_fen() and given.turn == root.turn:
        return ""
    if given.board_fen() == root.board_fen():
        side = "White" if root.turn == chess.WHITE else "Black"
        return f"FEN-MISMATCH — it is {side} to move. {_the_position(root)}"
    return f"FEN-MISMATCH — {_diff(root, given)}. {_the_position(root)}"


def _the_position(root: chess.Board) -> str:
    """The correct FEN, handed back whenever the model's differs.

    The one place this module gives something away, and it is not a fact about the position —
    it is the position, already in the prompt verbatim. Withholding it was a mistake: told only
    that its FEN was wrong and shown one bad square, a model has to reconstruct the board from
    scratch — the runaway `_alternatives` describes, reached the other way. A correction the
    model cannot act on is not a correction.
    """
    return f"The position is {root.fen()} — answered for that.\n"


def _diff(root: chess.Board, given: chess.Board, limit: int = 2) -> str:
    """The first squares two boards disagree about, phrased for the model."""
    notes: list[str] = []
    for square in chess.SQUARES:
        mine, theirs = root.piece_at(square), given.piece_at(square)
        if mine == theirs:
            continue
        name = chess.square_name(square)
        if theirs is None:
            notes.append(f"you have {name} empty, but it holds {_name(mine)}")
        elif mine is None:
            notes.append(f"you have {_name(theirs)} on {name}, but {name} is empty")
        else:
            notes.append(
                f"you have {_name(theirs)} on {name}, but it holds {_name(mine)}"
            )
        if len(notes) == limit:
            break
    return (
        "; ".join(notes) if notes else "the castling rights or en passant square differ"
    )


def _name(piece: "chess.Piece | None") -> str:
    """ "a Black knight" — the phrasing ChessQA's own prompts use."""
    if piece is None:
        return "nothing"
    colour = "White" if piece.color == chess.WHITE else "Black"
    return f"a {colour} {chess.piece_name(piece.piece_type)}"


def _at(board: chess.Board, square: chess.Square) -> str:
    """ "the Black queen on h4"."""
    return f"the {_name(board.piece_at(square))[2:]} on {chess.square_name(square)}"


def _occupancy(board: chess.Board, name: str) -> str:
    """ "f5 is empty" / "f5 holds a White knight" — the true state of one named square."""
    piece = board.piece_at(chess.parse_square(name))
    return f"{name} is empty" if piece is None else f"{name} holds {_name(piece)}"


# --- the detectors -------------------------------------------------------------
# Ports of ChessQA's released generators. Both colours every time, and attack geometry rather
# than legality throughout: `board.attacks` is the primitive, and a pinned piece keeps every
# square it attacks. Each returns canonical strings in ChessQA's own claim format, so a claim
# and a finding are compared as strings and the format the model is asked for is the format
# the benchmark defines. Nothing here is ever shown to the model as a list — a detector's
# output settles a claim and no more.


def pins(board: chess.Board) -> list[str]:
    """ "pinning>pinned>target" — a slider holding an enemy piece in front of a better one.

    Absolute and relative alike. It was absolute-only, following ChessQA, and that refused real
    chess: 3 of 21 recorded pin claims were correct relative pins scored as board errors, among
    them a rook holding a bishop in front of its queen. A king behind is not a different motif,
    it is the most valuable thing that can be there — `VALUES[KING]` is 100, so the absolute
    case falls out of the same test.

    Exactly the geometry `skewers` walks, and the value order is the only thing separating them:
    the piece behind must be worth *more* than the one in front, or it is a skewer. Strictly
    more, so neither claims a rook standing behind a rook.
    """
    found: list[str] = []
    for colour in (chess.WHITE, chess.BLACK):
        for square in chess.SquareSet(board.occupied_co[colour]):
            behind = board.piece_at(square)
            if behind is None:
                continue
            for attacker in _bearing_on(board, square, not colour):
                between = [
                    s
                    for s in chess.SquareSet(chess.between(attacker, square))
                    if board.piece_at(s)
                ]
                if len(between) != 1:
                    continue
                blocker = board.piece_at(between[0])
                if (
                    blocker is not None
                    and blocker.color == colour
                    and VALUES[behind.piece_type] > VALUES[blocker.piece_type]
                ):
                    found.append(
                        f"{chess.square_name(attacker)}>"
                        f"{chess.square_name(between[0])}>{chess.square_name(square)}"
                    )
    return sorted(found)


def _bearing_on(
    board: chess.Board, square: chess.Square, colour: chess.Color
) -> list[chess.Square]:
    """Sliders of `colour` on a line with `square`, blockers ignored.

    `board.attackers` will not do: it stops at the first piece, and a pin is by definition a
    ray with something standing in it.
    """
    return [
        origin
        for piece_type in _SLIDERS
        for origin in board.pieces(piece_type, colour)
        if square in _ray_squares(origin, piece_type)
    ]


def _ray_squares(origin: chess.Square, piece_type: chess.PieceType) -> chess.SquareSet:
    """Every square a slider on an otherwise empty board would reach from `origin`."""
    empty = chess.BB_EMPTY
    diagonal = chess.BB_DIAG_ATTACKS[origin][empty]
    straight = (
        chess.BB_RANK_ATTACKS[origin][empty] | chess.BB_FILE_ATTACKS[origin][empty]
    )
    if piece_type == chess.BISHOP:
        return chess.SquareSet(diagonal)
    if piece_type == chess.ROOK:
        return chess.SquareSet(straight)
    return chess.SquareSet(diagonal | straight)


def skewers(board: chess.Board) -> list[str]:
    """ "attacker>front>back" — a slider hitting a valuable enemy piece with a cheaper one behind."""
    found: list[str] = []
    for colour in (chess.WHITE, chess.BLACK):
        for piece_type in _SLIDERS:
            for origin in board.pieces(piece_type, colour):
                for front in board.attacks(origin):
                    front_piece = board.piece_at(front)
                    if front_piece is None or front_piece.color == colour:
                        continue
                    back = _behind(board, origin, front)
                    back_piece = None if back is None else board.piece_at(back)
                    if (
                        back is not None
                        and back_piece is not None
                        and back_piece.color != colour
                        and VALUES[front_piece.piece_type]
                        > VALUES[back_piece.piece_type]
                    ):
                        found.append(
                            f"{chess.square_name(origin)}>"
                            f"{chess.square_name(front)}>{chess.square_name(back)}"
                        )
    return sorted(found)


def _behind(
    board: chess.Board, origin: chess.Square, front: chess.Square
) -> "chess.Square | None":
    """The next occupied square on the ray past `front`, or None if the ray runs out empty."""
    df = chess.square_file(front) - chess.square_file(origin)
    dr = chess.square_rank(front) - chess.square_rank(origin)
    step_f, step_r = (df > 0) - (df < 0), (dr > 0) - (dr < 0)
    file_, rank = chess.square_file(front) + step_f, chess.square_rank(front) + step_r
    while 0 <= file_ < 8 and 0 <= rank < 8:
        square = chess.square(file_, rank)
        if board.piece_at(square):
            return square
        file_, rank = file_ + step_f, rank + step_r
    return None


def forks(board: chess.Board) -> list[str]:
    """ "forking>sq1-sq2(-sq3)" — one piece attacking two or more enemy pieces.

    Purely geometric, as ChessQA defines it: the targets need not be undefended, need not be
    worth taking, and the forking piece need not survive.
    """
    found: list[str] = []
    for colour in (chess.WHITE, chess.BLACK):
        for square, piece in board.piece_map().items():
            if piece.color != colour:
                continue
            targets = sorted(
                chess.square_name(s)
                for s in board.attacks(square)
                if (hit := board.piece_at(s)) is not None and hit.color != colour
            )
            if len(targets) >= 2:
                found.append(f"{chess.square_name(square)}>{'-'.join(targets)}")
    return sorted(found)


def _build_lines() -> "list[tuple[tuple[chess.Square, ...], bool]]":
    """Every rank, file and diagonal, with whether it is a diagonal.

    Built once. Batteries are the one motif that cannot be found pairwise — see `batteries`.
    """
    lines: list[tuple[tuple[chess.Square, ...], bool]] = []
    for rank in range(8):
        lines.append((tuple(chess.square(f, rank) for f in range(8)), False))
    for file_ in range(8):
        lines.append((tuple(chess.square(file_, r) for r in range(8)), False))
    for step in (1, -1):
        starts = [(0, r) for r in range(8)] + [
            (f, 0 if step == 1 else 7) for f in range(1, 8)
        ]
        for file_, rank in starts:
            run: list[chess.Square] = []
            f, r = file_, rank
            while 0 <= f < 8 and 0 <= r < 8:
                run.append(chess.square(f, r))
                f, r = f + 1, r + step
            if len(run) >= 2:
                lines.append((tuple(run), True))
    return lines


_LINES = _build_lines()


def _can_use(piece: chess.Piece, diagonal: bool) -> bool:
    """Whether this piece moves along a line of that kind (R rank/file, B diagonal, Q either)."""
    if piece.piece_type == chess.QUEEN:
        return True
    return piece.piece_type == (chess.BISHOP if diagonal else chess.ROOK)


def batteries(board: chess.Board) -> list[str]:
    """ "square>square(>square)" — aligned friendly sliders with nothing standing between them.

    The one motif that cannot be found a pair at a time. ChessQA's generator walks each line
    and emits the whole ordered group, so three rooks on a file are one battery rather than
    two overlapping pairs — and a model claiming the three-piece chain would be refuted by a
    detector that only knew about pairs, which is a wrong answer to a right claim. Verified
    against all 100 released battery items.
    """
    found: set[str] = set()
    for line, diagonal in _LINES:
        run: list[chess.Square] = []
        for square in line:
            piece = board.piece_at(square)
            if piece is None:
                continue  # empty squares do not break a battery; occupied ones do
            if run and _can_use(piece, diagonal):
                first = board.piece_at(run[0])
                if first is not None and first.color == piece.color:
                    run.append(square)
                    continue
            if len(run) >= 2:
                found.add(">".join(sorted(chess.square_name(s) for s in run)))
            run = [square] if _can_use(piece, diagonal) else []
        if len(run) >= 2:
            found.add(">".join(sorted(chess.square_name(s) for s in run)))
    return sorted(found)


def _blocked(board: chess.Board, first: chess.Square, second: chess.Square) -> bool:
    """Whether anything stands between two squares on a line."""
    return any(board.piece_at(s) for s in chess.SquareSet(chess.between(first, second)))


def discovered_checks(board: chess.Board) -> list[str]:
    """UCI moves that uncover a check from a slider the moving piece was blocking."""
    king = board.king(not board.turn)
    if king is None:
        return []
    found: list[str] = []
    for move in board.legal_moves:
        board.push(move)
        uncovered = any(
            checker != move.to_square
            and (piece := board.piece_at(checker)) is not None
            and piece.piece_type in _SLIDERS
            and move.from_square in chess.SquareSet(chess.between(checker, king))
            for checker in board.checkers()
        )
        board.pop()
        if uncovered:
            found.append(move.uci())
    return sorted(found)


def double_checks(board: chess.Board) -> list[str]:
    """UCI moves after which two pieces give check."""
    found: list[str] = []
    for move in board.legal_moves:
        board.push(move)
        if len(board.checkers()) >= 2:
            found.append(move.uci())
        board.pop()
    return sorted(found)


DETECTORS: Mapping[str, Callable[[chess.Board], list[str]]] = {
    "pin": pins,
    "skewer": skewers,
    "fork": forks,
    "battery": batteries,
    "discovered_check": discovered_checks,
    "double_check": double_checks,
}

# What each claim is supposed to look like, quoted back when one cannot be read.
FORMATS: Mapping[str, str] = {
    "pin": "pinning>pinned>target, e.g. b3>f7>g8",
    "skewer": "attacker>front>back, e.g. f6>d4>c3",
    "fork": "forking>target-target, e.g. f7>d6-d8-h8",
    "battery": "square>square, e.g. e1>e3",
    "discovered_check": "the move that gives it, e.g. Nd7 or c5d7",
    "double_check": "the move that gives it, e.g. Rh2+ or g2h2",
    "hanging": "a single square, e.g. e5",
}


def see(board: chess.Board, square: chess.Square) -> int:
    """Static exchange evaluation: what the attacking side wins by capturing on `square`.

    The textbook recursive SEE — least valuable attacker, `max(0, victim - see(...))` so either
    side may decline. Approximate in the usual ways: promotions and en passant are ignored and
    a pinned defender still counts, both conservative for "can this simply be taken".

    Here because counting attackers against defenders is not enough, and `000h0` proved it: a
    Black bishop on d6, a White rook on e6 attacking it, a Black rook on f6 behind that rook.
    `board.attackers` stops at the first piece on a ray, so d6 read as attacked-and-undefended
    — and is not, because Rxd6 empties e6 and the f6 rook recaptures, losing a rook for a
    bishop. A model was told the bishop was hanging and wrote it into its answer.
    """
    target = board.piece_at(square)
    return (
        0 if target is None else _see(board.copy(stack=False), square, not target.color)
    )


def _see(board: chess.Board, square: chess.Square, side: chess.Color) -> int:
    attackers = board.attackers(side, square)
    if not attackers:
        return 0
    frm = min(attackers, key=lambda s: VALUES[_piece_type(board, s)])
    victim = VALUES[_piece_type(board, square)]
    nxt = board.copy(stack=False)
    piece = nxt.piece_at(frm)
    nxt.remove_piece_at(frm)
    if piece is not None:
        nxt.set_piece_at(square, piece)
    return max(0, victim - _see(nxt, square, not side))


def hanging(board: chess.Board, square: chess.Square) -> "tuple[bool, str]":
    """Whether the piece on `square` can simply be taken, and what the exchange comes to.

    Hanging means the exchange on that square wins material for the attacker — decided by
    `see`, not by counting attackers, so an X-ray defender counts as the defender it is. Not
    one of ChessQA's six; added because it is the claim a model most often gets wrong about a
    position a few plies out, and the one that decides whether a line is worth playing.
    """
    piece = board.piece_at(square)
    name = chess.square_name(square)
    if piece is None:
        return False, f"{name} is empty."
    attackers = board.attackers(not piece.color, square)
    if not attackers:
        return False, f"{_at(board, square)} is not attacked."
    gain = see(board, square)
    if gain > 0:
        return True, f"{_at(board, square)} can be taken, winning {gain}."
    return False, (
        f"{_at(board, square)} is attacked, but the exchange there wins nothing "
        f"for {'White' if piece.color == chess.BLACK else 'Black'}."
    )


def _piece_type(board: chess.Board, square: chess.Square) -> chess.PieceType:
    piece = board.piece_at(square)
    return piece.piece_type if piece is not None else chess.PAWN


# --- adjudicating a claim ------------------------------------------------------
# Every refusal states what is true of the squares the claim named, and stops there. Listing
# the pins that *are* on the board would make the next answer a detector's reading rather than
# the model's, which is the failure this whole arm exists to avoid.


def normalise_motif(motif: str) -> str:
    """A motif name as the model might plausibly write it, mapped to the one word we know.

    "Fork", "pins", "discovered check" and "double-check" are the same claims as `fork`,
    `pin` and `discovered_check`, and rejecting them tells a model its chess is wrong when
    only its spelling was. The tool exists to verify chess, not to grade tool-call formatting.
    """
    key = re.sub(r"[\s\-]+", "_", motif.strip().lower())
    key = {
        "discovered": "discovered_check",
        "double": "double_check",
        "en_prise": "hanging",
        "undefended": "hanging",
        "loose": "hanging",
    }.get(key, key)
    if key.endswith("s") and key[:-1] in MOTIFS:
        key = key[:-1]  # "pins" -> "pin"
    if key.endswith("ies") and key[:-3] + "y" in MOTIFS:
        key = key[:-3] + "y"  # "batteries" -> "battery"
    return key


def _canonical(motif: str, claim: str) -> str:
    """A claim in the detector's own spelling, so the two can be compared as strings.

    Falls back to reading the squares in the order they appear when the `>`/`-` separators are
    not used, so "f7, d6, d8" and "f7 forks d6 and d8" mean what they obviously mean. The
    separators carry structure, but the order carries the same structure, and a model that
    writes it in prose has still made a perfectly clear claim.

    Only the unordered parts are sorted. A fork's targets and a battery's squares have no
    order to get wrong; a pin and a skewer read along a ray, and reversing one is a different
    claim rather than the same claim written differently.
    """
    text = claim.strip().replace(" ", "").lower()
    if ">" not in text:
        found = _SQUARE.findall(claim.lower())
        if len(found) >= 2:
            text = (
                f"{found[0]}>{'-'.join(found[1:])}"
                if motif == "fork"
                else ">".join(found)
            )
    if motif == "fork" and ">" in text:
        head, _, tail = text.partition(">")
        return f"{head}>{'-'.join(sorted(re.split(r'[-,]', tail)))}"
    if motif == "battery":
        return ">".join(sorted(text.split(">")))
    return text


def _holds(motif: str, claim: str, found: list[str]) -> bool:
    """Whether a claim is borne out — by subset for forks and batteries, exactly otherwise.

    A deliberate departure from ChessQA, which compares these as sets and demands every item
    because it scores whether a model can *enumerate* a position. Here the model is checking
    one claim it wants to make. `000h0` caught it: the queen on h3 does fork f1 and e6, but it
    also hits f3, so `h3>e6-f1-f3` did not equal the claimed `h3>e6-f1` and a true claim came
    back REFUTED. The model asserted it anyway and was right to — a verifier that refutes true
    claims is worse than none, and it poisons the accuracy figures with its own errors.

    Pins and skewers stay exact because an ordered relation along a ray has no subset to take;
    naming two of a three-piece battery is still a true statement about that battery.
    """
    text = _canonical(motif, claim)
    if motif not in ("fork", "battery"):
        return text in set(found)
    if motif == "battery":
        want = set(text.split(">"))
        return any(want <= set(f.split(">")) for f in found)
    head, _, tail = text.partition(">")
    want = set(tail.split("-"))
    return any(
        head == f.partition(">")[0] and want <= set(f.partition(">")[2].split("-"))
        for f in found
    )


def _why_not(board: chess.Board, motif: str, claim: str) -> str:
    """What is true of the squares a refuted claim named — and nothing beyond them.

    Deliberately not a reason. Naming the clause of the motif that failed was tried and
    reverted: to say why a skewer is not a skewer you have to say the front piece is worth
    less than the one behind, which is to hand over the pin that is really there. The tools
    adjudicate; the analysis stays the model's.
    """
    names = _SQUARE.findall(claim.lower())
    if not names:
        return ""
    facts = [_occupancy(board, name) for name in names]
    # An empty origin square already explains everything: adding "a1 does not attack b2" when
    # nothing is on a1 reads as a second, separate finding rather than a consequence.
    if board.piece_at(chess.parse_square(names[0])) is None:
        return "; ".join(facts) + "."
    if motif == "fork" and len(names) >= 2:
        origin = chess.parse_square(names[0])
        hits = board.attacks(origin)
        facts += [
            f"{names[0]} does not attack {t}"
            for t in names[1:]
            if chess.parse_square(t) not in hits
        ]
    elif motif in ("pin", "skewer", "battery") and len(names) >= 2:
        first, last = chess.parse_square(names[0]), chess.parse_square(names[-1])
        piece = board.piece_at(first)
        if piece is None or last not in _ray_squares(first, piece.piece_type):
            facts.append(
                f"{names[0]} and {names[-1]} are not on one line for that piece"
            )
        elif _blocked(board, first, last) and motif == "battery":
            facts.append(f"something stands between {names[0]} and {names[-1]}")
    return "; ".join(facts) + "."


def _unplayable(board: chess.Board, claim: str, sans: "list[str] | None" = None) -> str:
    """An ERROR for a move-claim that cannot be played here, else "".

    A claim naming a move that is illegal or captures nothing was never adjudicated — the same
    thing an unplayable *sequence* is, and it earns the same ERROR rather than a REFUTED that
    reads as though the chess had been checked. Worded exactly as `replay` words them, so
    `evaluate._faults` names the fault whichever door it came through; that it did not was how
    every phantom capture inside a discovered/double-check claim went uncounted.
    """
    cleaned = parse.clean_move(claim)
    move = None
    for parser in (board.parse_san, board.parse_uci):
        try:
            move = parser(cleaned)
            break
        except ValueError:
            continue
    ply = len(sans or []) + 1
    if move is None or move not in board.legal_moves:
        # The model writing the move at the end of the sequence as well used to land here, and
        # was refused for it. `check_motif` now steps that ply back off the board before
        # judging, so it never reaches this: a duplicated ply is bad arguments, not bad chess.
        mover = "White" if board.turn == chess.WHITE else "Black"
        return (
            f"ERROR — {claim!r} is not legal at ply {ply}. It is {mover} to move there; "
            f"{_alternatives(board, claim)}"
        )
    # The same phantom capture replay() catches, and worth catching here for the same reason:
    # parse_san reads the `x` as decoration, so without this the answer would be about the
    # move's check status and would leave the invented piece standing.
    if "x" in cleaned and not board.is_capture(move):
        square = chess.square_name(move.to_square)
        return (
            f"ERROR — you wrote {claim!r} at ply {ply}, but {square} is empty: nothing is "
            f"captured there. Check what you think stands on {square} before going on."
        )
    return ""


def _move_state(board: chess.Board, claim: str, kind: str) -> str:
    """What a claimed discovered/double check actually does. `claim` must be playable here —
    `_unplayable` is what says so, and the caller checks it first.

    The checkers are named while the move is on the board. Reading them after the pop reported
    whatever stood on the square *before* it — for `Bxh2+` it named the White pawn the bishop
    had just captured, and for a move to an empty square it said "the thing on f8".
    """
    move = board.parse_san(parse.clean_move(claim))
    board.push(move)
    checkers = [_at(board, s) for s in board.checkers()]
    board.pop()
    if not checkers:
        return f"{claim} does not give check."
    return f"{claim} gives check from {', '.join(checkers)} only."


# How many squares each claim format names, so an unreadable claim is told apart from a false
# one. Refuting something we could not parse would report a lie the model never told.
_ARITY: Mapping[str, tuple[int, int]] = {
    "pin": (3, 3),
    "skewer": (3, 3),
    # A fork needs the forking square and at least two targets. Three, not two: since a claim
    # is matched by subset, `h3>f1` would otherwise confirm as a "fork" on one piece.
    "fork": (3, 9),
    "battery": (2, 8),
}


# A correct call, shown whenever one could not be read. Anthropic's tool-writing guidance is
# explicit that an error should carry "specific and actionable improvements, rather than opaque
# error codes" and an example of correctly formatted input — and the traces bear it out: the
# commonest interface failure by far was a model omitting an argument or guessing at a shape,
# eight times for `motif` alone. Shown only on a failure, never on a normal reply, so it stays
# out of the context of every call that worked.
HOW_TO_BOARD = (
    'Call it like: check_board(fen="<the FEN above>", moves="Nf5 exf5", '
    'claims="White: Qh5, Rf1; Black: Kg8; check").'
)
HOW_TO_MOTIF = (
    'Call it like: check_motif(fen="<the FEN above>", moves="Nf5", motif="fork", '
    'squares="f5>e7-h6"). All four are needed.'
)


def _malformed(motif: str, claim: str) -> str:
    """Why a claim cannot be read as this motif, or "" if it can be."""
    low, high = _ARITY[motif]
    count = len(_SQUARE.findall(claim.lower()))
    if count < low or count > high:
        return (
            f"ERROR — I cannot read {claim!r} as a {motif.replace('_', ' ')} claim: it "
            f"names {count} square{'' if count == 1 else 's'}. Write it as "
            f"{FORMATS[motif]}. {HOW_TO_MOTIF}"
        )
    return ""


# --- board-state claims --------------------------------------------------------
# The tokens `check_board` accepts alongside a piece placement. A model that has lost the
# board loses these first, and there is no other way for it to state one — it cannot ask what
# the position is, so it has to say what it thinks and be told.

_STATE_CLAIMS = (
    "checkmate",
    "mate",
    "stalemate",
    "check",
    "white to move",
    "black to move",
)


def _state_claim(board: chess.Board, claim: str) -> "tuple[str, str] | None":
    """Adjudicate a king-state or side-to-move claim, or None if this is not one."""
    key = claim.strip().lower()
    if key not in _STATE_CLAIMS:
        return None
    side = "White" if board.turn == chess.WHITE else "Black"
    if key in ("checkmate", "mate"):
        if board.is_checkmate():
            return "right", ""
        return (
            "wrong",
            f"{side} is in check, not mated" if board.is_check() else "no check",
        )
    if key == "stalemate":
        if board.is_stalemate():
            return "right", ""
        return "wrong", "in check" if board.is_check() else "not stalemate"
    if key == "check":
        return (
            ("right", "") if board.is_check() else ("wrong", f"{side} is not in check")
        )
    return (
        ("right", "") if key.startswith(side.lower()) else ("wrong", f"{side} to move")
    )


def _whereabouts(
    board: chess.Board, kind: chess.PieceType, colour: "chess.Color | None"
) -> str:
    """Where that kind of piece actually stands, as a clause to append to a refutation.

    A refutation that says only what is on the square leaves the model with the question it
    asked still open — it wanted its rook, and "g3 holds a bishop" does not say where the rook
    went. On `CPugnPNA_63` that gap cost a whole position: told only that its claim was wrong,
    the model re-derived the board by hand until the token budget ran out.

    Board structure, not a finding, so this is inside the line "do not volunteer" draws — the
    same reasoning that lets a FEN mismatch hand back the real FEN and an illegal move come
    back with the legal ones. It says where a piece is; it says nothing about what to do.

    Colour comes from the claim when the claim carried one. Ungrouped and unspelled, both sides
    are named, because the model asserted no colour and guessing one would answer a question it
    did not ask."""
    sides = (chess.WHITE, chess.BLACK) if colour is None else (colour,)
    parts: list[str] = []
    for side in sides:
        squares = sorted(board.pieces(kind, side))
        label = (
            ("White" if side == chess.WHITE else "Black") + " " + chess.piece_name(kind)
        )
        if not squares:
            parts.append(f"no {label}s left")
            continue
        where = ", ".join(chess.square_name(sq) for sq in squares)
        parts.append(f"{label}{'' if len(squares) == 1 else 's'} on {where}")
    return "; ".join(parts)


def _piece_claim(
    board: chess.Board, claim: str, colour: "chess.Color | None" = None
) -> "tuple[str, str]":
    """Adjudicate one "Nf5"-shaped claim: does that piece stand on that square?

    `colour` is the side named by an enclosing "White:"/"Black:" group, or None when the claim
    was written outside one. It is the *only* source of colour: a letter's case never decides
    it, because the model could not carry that (see `_COLOUR_GROUP`). Spelling the colour into
    the claim itself — "Black Rook at a8" — still works and takes precedence over the group.

    Ungrouped and unspelled, the claim is about the piece and the square alone. That is the
    honest reading of a rule that says to make only claims you can verify: a model that wrote
    `Rf8` did not assert a colour, so there is no colour claim to refute."""
    text = claim.strip()
    spelled = _NAMED_CLAIM.match(text)
    if spelled:
        said, kind, name = spelled.groups()
        want_colour = (said.lower() == "white") if said else colour
        piece = board.piece_at(chess.parse_square(name))
        if piece is None:
            return "wrong", "empty"
        if piece.piece_type != chess.PIECE_NAMES.index(kind.lower()):
            return "wrong", _name(piece)
        if want_colour is not None and piece.color != want_colour:
            return "wrong", _name(piece)
        return "right", ""
    else:
        match = _PIECE_CLAIM.match(text)
        if match is None:
            # A phrase, not a paragraph. Everything a reply says is re-sent on every later
            # round of the same request, so instruction text here is paid for again and again
            # — and it duplicates the tool description, which is where the rules belong.
            #
            # It does say what was wrong with *this* token, though, which the generic form did
            # not. The one recurring malformed claim across three repeats was `db6` — a
            # transposition of `bd6`, the bishop on d6 — and "name the piece, e.g. Nf5" gives
            # a model no way to see that its letter was the problem. Not repaired
            # automatically: `d` is not a piece letter, and silently fixing two-character
            # swaps would accept wrong claims as readily as mistyped ones.
            head = text[:1]
            if head and head not in "KQRBNPkqrbnp" and _SQUARE.search(text):
                return "unreadable", f"{head!r} is not a piece letter (K Q R B N P)"
            return "unreadable", "not a claim (name the piece, e.g. Nf5)"
        letter, name = match.groups()
        if letter is None:
            # A bare square inside a "White:"/"Black:" group is a *pawn* claim, because that is
            # what algebraic notation means by a square with no letter in front of it: `e4` is
            # a pawn move, `Ne4` a knight's. Models write their pawns that way — one call listed
            # "White: Kf2, Bd2, b4, c3, e3, e5, g2, h2", correct in every particular, and got
            # back "5 claims, 12 squares answered" as though it had asked twelve questions.
            #
            # Ungrouped, it stays a question. There is no side to attribute a pawn to, and the
            # question form is documented and worth keeping — `f8` on its own still asks.
            piece = board.piece_at(chess.parse_square(name))
            if colour is None:
                return "asked", f"{_name(piece)}" if piece else "empty"
            if piece is None:
                return "wrong", "empty"
            if piece.piece_type != chess.PAWN or piece.color != colour:
                # **Name what was claimed, not only what is there.** A bare square carries no
                # piece, so `g3: a Black knight` reads as the claim rather than the correction —
                # and a model read it exactly that way, spending 7,938 tokens in one round
                # re-deriving the FEN rank by rank to find a knight it had never claimed. Its
                # own words: "the error message clearly states that `g3: a Black knight` is
                # incorrect." The lettered form (`Pg3: a Black knight`) does not have the
                # problem because the claim is visible on the left; this puts it back.
                #
                # Only on the piece case. `g3: empty` cannot be misread as a restatement.
                side = "White" if colour == chess.WHITE else "Black"
                return "wrong", f"{_name(piece)}, not a {side} pawn"
            return "right", ""
        # **The letter form claims a piece, not a colour.** `Rf8` and `rf8` both mean "a rook on
        # f8", and the reply names the colour without scoring it — see `_COLOUR_GROUP` for the
        # measurement behind that.
        #
        # The explicit form exists for a model that does want to assert colour — and in 3,842
        # letter-form claims it was used once, as "Knight at e7", which does not assert one
        # either. That is its own verdict on how discoverable an alternative buried in a
        # docstring is.
        piece = board.piece_at(chess.parse_square(name))
        want = chess.Piece.from_symbol(letter)
        if (
            piece is None
            or piece.piece_type != want.piece_type
            or (colour is not None and piece.color != colour)
        ):
            # Both halves of what the model needs: what the square holds, and where the piece
            # it was looking for actually is. See `_whereabouts`.
            here = f"{name} is empty" if piece is None else f"{_name(piece)} on {name}"
            return "wrong", f"{here}, {_whereabouts(board, want.piece_type, colour)}"
        return "right", ""


# --- the tools ----------------------------------------------------------------
# Closures over one position's root board, in the shape prompt.playout_tools already uses.
# The docstrings are what the SDK sends as the tool description — verified: it forwards the
# whole docstring and gives the parameters bare types, so every argument's meaning has to be
# in the prose here or the model never sees it. They are written for the model, not for us.


# How far off the given line a checked sequence may stray before it is refused.
#
# The line is the calculation; the tools are for checking how you describe it. Left advisory,
# that boundary is not held: told plainly to stay on the line, a run still put 3 of 16 checks
# off it, and on `000h0` the model answered a defence the line never played ("if 23. Rxd6 then
# Rxd3 wins the queen") — true, irrelevant, and arrived at by search rather than by reading.
#
# Two plies rather than zero because one legitimate use survives: seeing what a single
# different recapture or interposition runs into, which is a question about the line rather
# than a search past it. Beyond that the model is calculating, which is the one thing this
# design says it cannot do reliably.
#
# **The call is refused, not answered.** Answering with a warning attached was tried and is too
# weak: a model that gets its answer has no reason to abandon the line, and on `000h0` it went
# on to assert a mate it had found that way. Withholding the answer is what makes the boundary
# real — there is nothing to build on, so the line is a dead end rather than a discouraged one.
#
# The risk this trades into is a claim asserted unchecked, and the prompt covers that rather
# than the reply: an OVERCALCULATING result means the line is finished and may not be mentioned
# at all. The reply still names the move the line actually plays, which is the way back.
OFF_LINE_BUFFER = 2


def _off_line(
    mainlines: "list[list[str]]", played: list[str]
) -> "tuple[int, str, str]":
    """Plies past the line, the move the line plays at the divergence, and what was played."""
    # `len(played) + 1`, not `len(played)`: a sequence that matches nothing strays exactly
    # len(played) plies, so the shorter sentinel ties its own worst real case and the strict `<`
    # below never fires. The count came out right anyway — it is the same number — and only the
    # two strings were lost, which is what hid this: 42 of 48 off-line refusals in the 20260814
    # runs named no divergence, and those are the ones that matched nothing at all.
    best = (len(played) + 1, "", "")
    for main in mainlines:
        shared = 0
        for mine, theirs in zip(played, main):
            if mine != theirs:
                break
            shared += 1
        strayed = len(played) - shared
        if strayed < best[0]:
            # No divergence move when the sequence is a clean prefix — `shared` is then past
            # the end of what was played, and indexing it is how this first went wrong.
            best = (
                strayed,
                main[shared] if shared < len(main) else "",
                played[shared] if shared < len(played) else "",
            )
    return best


def repeat_guard() -> "Callable[[tuple, Callable[[], str]], str]":
    """One position's record of what it has been asked, and what it answered.

    Returns `once(key, produce)`: the first time a key is seen it calls `produce` and keeps the
    answer; after that it hands that answer straight back, prefixed with ALREADY ANSWERED.

    **Not a refusal.** It withholds nothing — the original reply is quoted in full — because
    withholding is what taught a model to work around it: *"add a dummy move to force a
    re-evaluation"*, which changes the position being checked and makes the answer stop
    describing the claim. What it does is tell the model the answer will not move, and stop
    `evaluate` counting the same claims once per time it asked.

    Every tool a position can call twice uses this, on the reasoning that a repeat is not a
    mistake in any one tool — it is a model deciding the tool is wrong and hoping a second ask
    disagrees with the first. It cannot: these are pure functions of (position, arguments).
    Measured: 18 identical repeats in 438 `check_motif` calls, one of which was a single
    position asking the same question sixteen times and reaching the round cap.

    One record per position — built where a position's tools are built, and never shared between
    them, since the SDK answers a call on the thread that made the request.
    """
    asked: dict[tuple, str] = {}

    def once(key: tuple, produce: "Callable[[], str]") -> str:
        if key in asked:
            return (
                "ALREADY ANSWERED — you asked this exact question earlier. It will not change: "
                "these tools are the same function of the same position every time. The answer "
                f"was:\n{asked[key]}\nAccept it, or ask something different — asking again "
                "costs you a round and settles nothing."
            )
        asked[key] = got = produce()
        return got

    return once


def _checkers(
    fen: str,
    mainlines: "list[list[str]] | None" = None,
) -> "dict[str, Callable[..., str]]":
    """Every checker implemented here, bound to the position under analysis, by name.

    Not all of them are offered to the model — `tools` is that list. This one exists because a
    checker the model cannot call is still worth having: the recorded corpus replays historical
    `check_board` calls through it, and anything scoring an answer after the fact wants the
    adjudicator without handing the model a probe.

    `mainlines` is the engine's line as move lists, from `playout.line_moves` — the same data
    `playout.line_text` renders for the model, handed over rather than parsed back out of the
    rendering. Recovering it from the prose is what `_line_moves` used to do here, and it went
    wrong in both directions at once; see that function. Empty or omitted constrains nothing,
    which is right for a position that has no line.

    `motif` stays a plain `str`, never a `Literal` — see MOTIFS. Noted here because the tool
    docstrings below are model-facing.
    """
    root = chess.Board(fen)
    # What this position has already been asked. See `repeat_guard` for why a repeat is
    # answered rather than refused, and what removing it cost.
    once = repeat_guard()
    # The line's own moves, so a checked sequence can be told from a search.
    mainlines = [m for m in (mainlines or []) if m]

    def _strayed(moves: str) -> str:
        """A refusal when a sequence leaves the line by more than the buffer, else "".

        Returned in place of the answer — see OFF_LINE_BUFFER for why it is not a warning."""
        played = move_tokens(moves)
        if not mainlines or not played:
            return ""
        strayed, theirs, mine = _off_line(mainlines, played)
        if strayed <= OFF_LINE_BUFFER:
            return ""
        return (
            f"OVERCALCULATING — {strayed} plies off the line"
            + (f", which plays {theirs} where you played {mine}" if theirs else "")
            + ". Nothing was checked and this line is finished: drop it, do not check it "
            "again, and do not mention it in your answer."
        )

    def check_board(fen: str = "", moves: str = "", claims: str = "") -> str:
        """Check what stands where in a position, including one you have not reached yet.

        Confirms or corrects what you believe is on the board. It never tells you what is
        there unasked.

        Call it before you assert where anything stands in a position you have not reached.
        Put every claim about one position in a single call — that is what `claims` is a list
        for. Do not call it to re-check something you have already checked, or once per claim
        when one call would do.

        fen    the initial position from the prompt — reuse it for every call
        moves  SAN played from it, space separated ("Kf8 Qh8+"); empty = the position as it
               stands. Move numbers optional. Stay on the line you were given, give or take a
               ply or two: this checks how you describe that line, it is not a search.
        claims comma separated, each piece written the ordinary way — Rf8, Qd8, Kg8 — under a
               `White:` or `Black:` heading. Alongside the pieces you may claim any of:
               check, checkmate, stalemate, white to move, black to move.

            fen="4r1k1/pb4pQ/1p3qB1/2n5/8/P1p2P2/1P4PP/5R1K b - - 3 30", moves="Kf8 Qh8+",
            claims="White: Qh8, Rf1; Black: Kf8, Re8; check"

        A claim outside any heading is about the piece alone: "Rf8" means a rook on f8, of
        either colour. A bare square, "f8", asks what stands there. You can also spell one out:
        "Black Rook at f8".
        """
        # The fen is in the key because this tool still takes one; dropping it is
        # what once made two different positions collide as a duplicate.
        return once(("board", str(fen).strip(), moves.strip(), claims.strip()),
                    lambda: _board(fen, moves, claims))

    def _board(fen: str, moves: str, claims: str) -> str:  # noqa: C901
        note = fen_note(root, fen)
        if strayed := _strayed(moves):
            return note + strayed
        board, sans, error = replay(root, moves)
        if board is None:
            return note + error
        items = grouped_claims(claims)
        if not items:
            return note + (
                f"ERROR — no claim given. Say what you believe is true "
                f"{_after(root, sans)}. {HOW_TO_BOARD}"
            )
        # Only what is not silently correct gets a line. A reply is re-sent on every later
        # round of the same request, so a line per confirmed claim is paid for again and again
        # to say nothing — "all 12 hold" carries the same information.
        #
        # The header counts have to reconcile with those lines, which they did not: it read
        # "2 of 27 wrong" above eight lines, because the tally counted only refutations while
        # the body also showed answered squares. Now every line is accounted for in the head.
        lines: list[str] = []
        wrong = answered = claimed = unreadable = 0
        for item, colour in items:
            kind, said = _state_claim(board, item) or _piece_claim(board, item, colour)
            claimed += kind != "asked"
            wrong += kind not in ("right", "asked", "unreadable")
            unreadable += kind == "unreadable"
            answered += kind == "asked"
            if kind != "right" or said:
                lines.append(f"  {item}: {said}")
        where = _after(root, sans)
        parts = [f"{claimed} claim{'' if claimed == 1 else 's'}"] if claimed else []
        if wrong:
            parts.append(f"{wrong} wrong")
        elif claimed and not unreadable:
            parts.append("all hold")
        # Counted apart from `wrong`, and said so, because they are different mistakes with
        # different fixes: a wrong claim means the model has lost the board, an unreadable one
        # means it wrote something this cannot parse and the board was never consulted. Telling
        # a model it was "1 wrong" about a piece it never managed to name sends it back to
        # re-read a position that was not the problem.
        if unreadable:
            parts.append(f"{unreadable} unreadable")
        if answered:
            parts.append(f"{answered} square{'' if answered == 1 else 's'} answered")
        # An unreadable claim was never adjudicated, so the call cannot be CONFIRMED — that
        # would tell a model everything held while one of its claims was never read, and it
        # would move on without fixing it. ERROR is the same verdict `check_motif` gives its
        # own unreadable claim. A refutation outranks it: a wrong claim is the more useful
        # thing to say, and the per-claim lines carry the unreadable ones either way.
        head = "REFUTED" if wrong else "ERROR" if unreadable else "CONFIRMED"
        helper = f"\n{HOW_TO_BOARD}" if any("not a claim" in ln for ln in lines) else ""
        body = ("\n" + "\n".join(lines)) if lines else ""
        return f"{note}{head} — {where}: {', '.join(parts)}.{body}{helper}"

    def check_motif(moves: str = "", motif: str = "", squares: str = "") -> str:
        """Check a tactical claim about a position, including one you have not reached yet.

        Confirms or refutes one claim you name. It never lists the motifs a position holds, so
        there is nothing to be had by asking whether one is there — you say it is, this agrees
        or does not. (Where the pieces are is a different question, and `get_piece_positions`
        answers it in full.)

        **Call it before you write the words pin, fork, skewer, battery, discovered check,
        double check, hanging, undefended or loose — every time, including in passing while
        describing the position.** "The rook is active, pinning the bishop" reads as a
        description and is a claim about two squares. If you are not willing to call this, do
        not use the word.

        Do not call it on a line more than two plies off the one you were given: that is
        refused and checks nothing.

        moves       the sequence from the position under analysis up to **and including**
                    the move that puts the motif on the board. Never stop one move short of
                    it: a fork that only exists after Nf2+ is not there before it.
        motif       exactly one of the seven below.
        squares     the claim, in that motif's format:

          pin               pinning>pinned>target      b3>f7>g8
          skewer            attacker>front>back        f6>d4>c3
          fork              forker>target-target       f7>d6-d8-h8
          battery           square>square              e1>e3
          discovered_check  the move giving it         Nd7
          double_check      the move giving it         Rh2+
          hanging           one square                 e5

        Order matters for pin and skewer; not for fork targets or battery squares.

        For `discovered_check` and `double_check` the claim *is* a move, so write that move at
        the end of `moves` like any other and name it again in `squares`: to test Nxd1+ after
        1... Nf2+ 2. Kg1, pass moves="Nf2+ Kg1 Nxd1+", squares="Nxd1+". Leaving it off `moves`
        also works and answers the same, so there is one rule to remember, not two.

        **A refutation is an answer, not a hint to guess again.** If the motif is not there,
        it is not there — do not retry with other squares.

        Judged on geometry alone: a fork of two defended pawns is a fork, an unplayable skewer
        is a skewer. Whether it is worth playing is yours to decide. `hanging` is the
        exception — it plays the whole exchange out and answers yes only if taking there wins
        material, so a piece defended from behind through its own attacker is not hanging.

        Example: moves="Qe6", motif="fork", squares="e6>c4-e1" — Qe6 is the move that makes
        the fork, and it is in `moves`.
        """

        # The reply is computed in here so the repeat check and the recording can wrap all
        # thirteen of its exits at once, rather than being repeated at each of them.
        def reply() -> str:
            # No note: the position is not a parameter, so there is no board to have drifted.
            note = ""
            kind = normalise_motif(motif)
            if kind not in MOTIFS:
                missing = (
                    "no motif given" if not kind else f"{kind!r} is not one I can check"
                )
                return note + (
                    f"ERROR — {missing}. I know: {', '.join(MOTIFS)}. {HOW_TO_MOTIF}"
                )
            if strayed := _strayed(moves):
                return note + strayed
            board, sans, error = replay(root, moves)
            if board is None:
                return note + error
            claim, where = squares.strip(), _after(root, sans)
            label = kind.replace("_", " ")
            # The move under test written at the end of the sequence *as well* as in `squares`.
            # The arguments are wrong and the idea is right: the model meant the position the
            # move is played from, and said so twice. Judged there rather than refused — this
            # measures board sense, not argument discipline, and a model that has found a real
            # discovered check should not lose it to a duplicated ply.
            if (
                kind in ("discovered_check", "double_check")
                and sans
                and parse.clean_move(sans[-1]) == parse.clean_move(claim)
            ):
                board = board.copy()
                board.pop()
                sans = sans[:-1]
                where = _after(root, sans)
            if not claim:
                return note + (
                    f"ERROR — no claim given. Write it as {FORMATS[kind]}. "
                    f"{HOW_TO_MOTIF}"
                )
            if kind == "hanging":
                try:
                    square = chess.parse_square(claim.lower())
                except ValueError:
                    return note + (
                        f"ERROR — {claim!r} is not a square. Write it as "
                        f"{FORMATS[kind]}. {HOW_TO_MOTIF}"
                    )
                # A king is never hanging, and `see` does not know that: it prices the king at
                # 100 and reports an attacked one as takeable "winning 91", which is both
                # chess-nonsense and an invitation to claim a decisive material edge that does
                # not exist. An attacked king is check — a thing `check_board` already answers.
                piece = board.piece_at(square)
                if piece is not None and piece.piece_type == chess.KING:
                    side = "White" if piece.color == chess.WHITE else "Black"
                    in_check = board.is_check() and board.turn == piece.color
                    return (
                        f"{note}REFUTED — a king is never hanging: it cannot be taken, so there "
                        f"is no exchange to win. The {side} king on {claim.lower()} is "
                        f"{'in check' if in_check else 'not in check'}. Ask about check with "
                        "get_piece_positions reports check."
                    )
                is_hanging, detail = hanging(board, square)
                return f"{note}{'CONFIRMED' if is_hanging else 'REFUTED'} — {where}, {detail}"
            if kind in ("discovered_check", "double_check"):
                if unplayable := _unplayable(board, claim, sans):
                    return note + unplayable
                if _matches_move(DETECTORS[kind](board), _san_to_uci(board, claim)):
                    return f"{note}CONFIRMED — {claim} is a {label} {where}."
                return (
                    f"{note}REFUTED — {claim} is not a {label} {where}. "
                    f"{_move_state(board, claim, kind)}"
                )
            if unreadable := _malformed(kind, claim):
                return note + unreadable
            if _holds(kind, claim, DETECTORS[kind](board)):
                return f"{note}CONFIRMED — {claim} is a {label} {where}."
            return (
                f"{note}REFUTED — {claim} is not a {label} {where}. "
                f"{_why_not(board, kind, claim)}"
            )

        # Normalised, so "Fork" and "fork" are one question rather than two.
        return once(("motif", moves.strip(), normalise_motif(motif), squares.strip()), reply)

    def get_piece_positions(moves: str = "") -> str:
        """Where every piece stands, in this position or in one the line reaches.

        Call it instead of working a square out. The board is also written above the line in
        your instructions; this is the same listing after any sequence you name.

        moves  SAN played from the position under analysis, space separated ("Kf8 Qh8+");
               empty = the position as it stands. Move numbers optional. Do not go more than
               two plies off the line you were given: that is refused and answers nothing.
        """
        return once(("positions", moves.strip()), lambda: _positions(moves))

    def _positions(moves: str) -> str:
        note = ""
        if strayed := _strayed(moves):
            return note + strayed
        board, sans, error = replay(root, moves)
        if board is None:
            return note + error
        rows = piece_lines(board)
        turn = "White" if board.turn == chess.WHITE else "Black"
        state = "in check" if board.is_check() else "not in check"
        if board.is_checkmate():
            state = "checkmated"
        elif board.is_stalemate():
            state = "stalemated"
        return (
            # `.capitalize()` would lowercase the SAN that follows it — "28... nb3".
            f"{note}{_upper_first(_after(root, sans))}, {turn} to move, {state}.\n"
            + "\n".join(rows)
        )

    return {
        "check_board": check_board,
        "check_motif": check_motif,
        "get_piece_positions": get_piece_positions,
    }


def all_checkers(
    fen: str, mainlines: "list[list[str]] | None" = None
) -> "dict[str, Callable[..., str]]":
    """Every checker, offered to the model or not. For replay and for scoring after the fact."""
    return _checkers(fen, mainlines)


def tools(
    fen: str,
    mainlines: "list[list[str]] | None" = None,
) -> "list[Callable[..., str]]":
    """The checkers the model is offered, in the order it reads them.

    **`check_board` is implemented and not offered.** Every claim it ever adjudicated —
    602 of 604 across the recorded runs, the rest unreadable — is answered by
    `get_piece_positions`, which returns the same squares plus the side to move and the check
    state. The two are not complements; they are the same information through opposite doors,
    and the door that makes the model assert the board first is the expensive one. Where a piece
    stands is bookkeeping, not analysis (see this module's docstring), so it is given rather than
    demanded.

    What that costs, stated plainly: `check_board` produced the board-accuracy metric, and
    without it a board error in the model's prose is neither corrected nor counted. `all_checkers`
    is what a post-hoc scorer would use to get it back without giving the model something to
    probe with.
    """
    made = _checkers(fen, mainlines)
    # Declared in the order they are meant to be used: read the board, then make claims about
    # it. The model reads these top to bottom, `check_motif`'s `moves` line points at
    # `get_piece_positions` for its format, and a forward reference to a tool further down the
    # list is a worse instruction than a backward one.
    return [made["get_piece_positions"], made["check_motif"]]


def _matches_move(found: list[str], claim: str) -> bool:
    """Whether a claimed move is in the detector's list, ignoring a missing promotion piece.

    A promotion that gives check gives it whichever piece it promotes to, so "d8" and "d8=Q"
    are the same claim about the same discovery. ChessQA's gold drops the suffix outright;
    refusing a claim over which queen the model named would be a wrong answer to a right one.
    """
    return claim in found or any(f[:4] == claim[:4] for f in found) and len(claim) == 4


def _san_to_uci(board: chess.Board, claim: str) -> str:
    """A move claim in UCI, accepting SAN — the notation the answer is written in."""
    cleaned = parse.clean_move(claim)
    for parser in (board.parse_san, board.parse_uci):
        try:
            return parser(cleaned).uci()
        except ValueError:
            continue
    return cleaned.lower()
