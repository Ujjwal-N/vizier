"""Prompt construction for chess-position inference, one template per prompt style.

"xml" is the harness's own FEN-only baseline; "c1" is C1-4B's training format. See
config.PromptStyle — the style also selects the answer parser (parse.parse_response).
"""

from collections.abc import Callable, Mapping

import chess

import config
import verify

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


# --- the playout prompt ------------------------------------------------------
# Not a PromptStyle: it is composed per position rather than being one fixed string, which is
# all `run.py` can send. Its callers are `generate.py --mode tool` and viewer.py's playground.
#
# The thesis: a model confabulates least around reasoning it produced itself, so it works the
# position out alone with as little outside context as possible. What it cannot do is calculate,
# so the line substitutes for the search it cannot run. Which instrument to trust depends on the
# position and `playout.character` knows — quiet positions favour the model's own reading, sharp
# ones the line — and `_LINE_IS_CALM` and `_LINE_IS_SHARP` say which, without ever naming a move
# or quoting a number. A number would be meaningless to the model and would leak the answer
# besides.
#
# The reading stays the model's own: nothing here hands it an assessment, and the checking tools
# answer claims rather than volunteering facts. What they will not settle is a line the model
# worked out itself — past `verify.OFF_LINE_BUFFER` plies off the given one, checking is refused
# — so the rules below ask for checking near the line and silence beyond it.

_OPENING = """You are a strong chess coach analyzing a position. Think like a human player, \
not an engine: reason about plans, pawn structure, king safety, piece activity, and the \
concrete ideas behind the moves. Do not produce numeric evaluations, centipawn scores, or \
engine-style "best line" calculations."""

_DECIDE = """Work the position out yourself — the reading has to be yours. The board and the \
line are given; what they mean is not. Settle on one move, or two if a second is genuinely competitive; no more \
than two."""

# Strictly descriptive: what the position IS, never what is available to look at. What to do
# about it belongs in `_TOOL_FLOW`, which is the only place that knows what the model was given.
_CALCULATION_NOTE = {
    "calm": "Playing this position out barely changes what it is worth, so there is no hidden "
    "sequence waiting in it: what it turns on is structure and plans, and those you "
    "can read straight off the board.",
    "mixed": "There is something concrete in this position, though not a great deal of it.",
    "sharp": "This position is worth something quite different once it is played out. There "
    "is a forcing sequence here that the board alone will not show you, and reading "
    "it statically will mislead you.",
}

# `clear` and `unknown` get nothing: `clear` is the ~3% of positions sitting between the two
# poles of a strongly bimodal distribution, and `unknown` means the margin was never measured.
# Saying something confident about either would be inventing a fact.
_CHOICE_NOTE = {
    "forced": "One move holds this position together; the alternatives are not close.",
    "open": "Several moves keep the balance, so this is a choice of plan rather than of "
    "necessity.",
}

# Five tools in two kinds needing different disciplines, hence two paragraphs rather than one
# list. The split is the one `FACT_TOOLS` makes: the first paragraph is the three that answer
# with facts, the second the two that adjudicate a claim.
#
# `get_piece_positions` belongs with the facts, and upstream of the checkers, because that is the
# order to use them in: read the board, then make claims about it. Put among the checkers it read
# as a footnote to them, and a model that speculates a motif first has already spent the round
# the tool exists to save.
#
# "or testing squares with `check_board`" names the failure it replaces rather than a good habit,
# because the model found the bad one on its own: told the king was on g8 and wanting to be sure,
# it submitted `Kh8` and `Kf8` as claims and read "empty" off both to triangulate. That is a
# search, run through an adjudicator, for something it had already been handed — and two refuted
# claims scored against it for asking. Naming the wrong tool by name is what makes the sentence
# land on that, since "rather than working it out" reads as being about calculation alone.
#
# The engine pair is called every time, including when it confirms the model's move: every
# position carries a line (playout.MIN_PLIES), and a model with no line does not stay silent
# about what follows — it writes its own. Naming the confirmed-move case outright is what closes
# the excuse the sentence before it hands over.
#
# The checking pair is the opposite: called as often as the model needs, on whatever position it
# likes. The sentence that matters most is the one saying they take a *sequence* — a model that
# does not notice will only ever check the board in front of it, and the board in front of it is
# not where the failures are. The engine deference in the last sentence is a claim about who is
# right, not about when to call.
_TOOL_FLOW = """Four tools. Call `get_best_moves` and `get_critical_line` every time, \
including when the first confirms the move you chose: that is the calculation you cannot do \
yourself, and where the concrete part of your justification comes from. If the engine's move \
is not yours, work out what you missed and answer with theirs. The board is given to you above and \
`get_piece_positions` gives it to you again after any sequence, so never work out where a piece \
stands. More than one check can go in the same turn: when two or three questions are ready at \
once — say a `get_piece_positions` after a move and a `check_motif` on the tactic in it — they \
can be asked together.

**Do not calculate.** The line is the calculation and it is already done; your job is to put \
it into words a player can use. `check_motif` is \
for describing positions accurately — and, at most, for looking two plies off the line. \
Further than that is refused, and refused means nothing was checked."""

# What the line *is* differs by position and must be said, because the same PGN means two
# different things: out of a sharp position it is the forcing sequence and it decides, out of a
# quiet one it is five plies nothing forces — real, calculated, and no kind of proof. Without
# the distinction a model reports a quiet drift as though the tactic had been demonstrated.
#
# The calm note splits by register rather than by how much to trust the line: "weigh your own
# judgement here" is heard as licence to invent specifics. Plans and structure are the model's
# own to write; a move, a capture or a sequence is a claim about a concrete position, and those
# come from the line or not at all.
_LINE_IS_CALM = """Nothing in this position forces anything, so the continuation you are \
given is one reasonable way the game goes rather than a proof of anything. That leaves you \
free where you are strongest: the plans, the pawn structure, the weak squares, where each \
piece belongs and what each side is trying to achieve are yours to judge and to describe in \
your own words. It is the specifics that have to be checked. The moment you name a move, a \
capture or a sequence, it is a claim about a concrete position — put it through a tool before \
it goes in.

Because the line proves nothing here you are not bound to it, and a plan of your own is a \
better answer than a retelling. What does not change is that this is not a position to \
calculate in: a couple of plies to show where a piece is heading is fine, a sequence you had \
to work out is not, and if you are checking one to find out how it ends you have gone past \
what you can do reliably."""

_LINE_IS_SHARP = """Here the line is the decisive thing. The board will mislead you, so build \
your answer by summarising what the line does. Write about what the position turns on, which \
is that sequence — not about whatever static features you noticed first. A battery, a loose \
piece, an open file: each may be perfectly real and still beside the point, and an answer \
spent on one is an answer that missed the position.

The moves you name are the line's. You were given a calculated continuation precisely so you \
would not have to find one, so stay on it: describe where it goes and what it does, and do not \
extend it, branch off it, or work out a defence it did not play. Where it branches, the \
branches are the alternatives worth naming and they are enough."""

# The closing rule is about how the answer reads: a settled view rather than a log of working,
# because replaying the author's search is not what the reader came for.
_ANSWER = """Respond with ONLY this XML and nothing else:
<position_analysis>what the position turns on — which pieces, which squares, what is \
threatened. Not an inventory of the board; that is given to you</position_analysis>
<idea>a plan or theme in the position, in your own words</idea>
<idea>another worth weighing</idea>
<move>the move you would play, in standard algebraic notation</move>
<justification>what the line does, move by move, and what it ends up winning</justification>
<move>a second candidate, only if one is genuinely competitive</move>
<justification>why it is worth considering</justification>

Be specific. Name the pieces and the squares. Say what the line wins — material, mate, or the \
square it ends up owning — and where it turns. A reader should be able to follow the whole \
sequence from your answer without replaying it themselves.

At most two moves, strongest first; one is fine. Write your settled view rather than a record \
of working: where the position stands, not how you got there."""

# The notation rule is last and alone because a length limit sharing a paragraph with a
# grounding rule reads as one thing to trade off against the other. It is length that has to be
# the qualified half: quoting the given line may run long, since `_ANSWER` asks that the reader
# follow the sequence without replaying it, and it is invented notation that is bounded. On
# `000jr` the justification ran a five-move king chase the model worked out itself, in a run
# where nothing said it could not.
#
# "Judgement stays yours" guards the same border from the other side: these tools settle facts
# and have no view on plans, and a model that treats them as an oracle has given up the reading
# that is the only thing it brings.
_CLAIM_RULES = """You have tools that settle facts, so you can afford to be specific — that is \
what they are for. Be concrete and check what you write: name the square, name the piece, say \
what is won.

Name a motif — pin, fork, skewer, battery, discovered or double check, hanging — only after \
`check_motif` has confirmed it, and drop it if the check comes back against you rather than \
repairing it into something adjacent. The analysis is not exempt; it is where an unchecked \
claim is likeliest to sit.

Judgement stays yours. Plans, structure, weak squares, where a piece belongs, whether a motif \
is worth playing for — no tool has a view on those. They settle what is on the board; what to \
make of it is the job.

Notation you were given or have checked may run as long as it is useful — quoting the line is \
the point, not a lapse. Notation you made up is the opposite: two or three plies at most, and \
only where it pins down what you mean."""


def position_note(character: Mapping[str, str]) -> str:
    """One or two sentences describing the position, from `playout.character`.

    Empty is a legitimate answer: where a dial has no clear reading, saying nothing keeps this
    a hint rather than an instruction, and keeps the loaded context small."""
    parts = [
        _CALCULATION_NOTE.get(character.get("calculation", ""), ""),
        _CHOICE_NOTE.get(character.get("choice", ""), ""),
    ]
    return " ".join(p for p in parts if p)


def playout_prompt(fen: str, character: Mapping[str, str]) -> str:
    """The composed prompt for one position: the note, and the tool flow around it.

    The line is not a parameter and never appears here — it reaches the model only by
    calling `playout_tools`, which is the entire experiment. Two other ways of delivering it —
    pasting it into the prompt, and the note with no line — were removed on 2026-08-11 and
    their prompt text is not recorded anywhere. The baseline arm does not come through
    this function at all: it is `build_messages` below, the harness's own prompt, used
    unchanged so the baseline is the real baseline rather than a restatement of it."""
    # The FEN *and* the same listing `get_piece_positions` returns. ChessQA's causal result is
    # that supplying the arrangement is what lifts a model — Gemini 2.5 Flash 24.1% -> 31.0% —
    # because the failure is perception rather than reasoning, and a FEN is that arrangement in
    # the one encoding a model reads worst. Watched live: a model given only the FEN spent a
    # whole round expanding `1P2q1PP` rank by rank, out loud, and still got it wrong.
    #
    # Both, not the listing alone. The FEN is the position's identity — castling rights, the
    # en-passant square and the halfmove clock are in it and in no line below it — and it is
    # what every other part of this repo names a position by.
    #
    # One block, because the blocks below are joined by a blank line and a board split across
    # one reads as two unrelated facts. `verify.piece_lines` rather than a formatter here, so
    # the board a model is given is written exactly like the board it asks for later.
    blocks = [
        _OPENING,
        f"FEN: {fen}\n" + "\n".join(verify.piece_lines(chess.Board(fen))),
    ]
    if note := position_note(character):
        blocks.append(note)
    blocks.extend([_DECIDE, _TOOL_FLOW])
    # What the line is worth, which differs by position and has to be said before the model
    # has it: a fact about the position rather than about the tool that fetches it.
    if framing := {"calm": _LINE_IS_CALM, "sharp": _LINE_IS_SHARP}.get(
        character.get("calculation", ""), ""
    ):
        blocks.append(framing)
    return "\n\n".join([*blocks, _ANSWER, _CLAIM_RULES])


# What `verify.repeat_guard` hands back: `once(key, produce)`. Named here because both engine
# tools take one and a bare Callable in two signatures says nothing about what it does.
RepeatGuard = Callable[[tuple, Callable[[], str]], str]


def _best_moves_tool(moves: str, once: RepeatGuard) -> "Callable[[], str]":
    """A zero-argument tool naming what the engine plays here, and nothing else.

    Deliberately the thinnest thing that answers "was I right": no evals, no line, no
    explanation. The reasoning has to stay the model's own, so this settles the move and
    leaves the model to work out why. `_TOOL_FLOW` carries the deference rule: this is the
    move, and a model that disagrees is wrong.

    The inner docstring here and in `_critical_line_tool` is what the SDK sends as the tool
    description, so both are written for the model — and why the repeat guard is taken as an
    argument rather than wrapped around the result, which would leave the description on the
    wrong function."""

    def get_best_moves() -> str:
        """The move the engine plays in the position under analysis, and a credible
        alternative when there is one. It takes no arguments and always describes the
        position you were given, so a second call returns the same string.

        This settles which move is right, not why — the reasoning is your job. Moves are in
        standard algebraic notation, and no evaluation comes with them: how good the position
        is, and how much the move wins by, are not things this can tell you, so do not put
        numbers on them.
        """
        return once(("best_moves",), lambda: moves)

    return get_best_moves


def _critical_line_tool(line: str, once: RepeatGuard) -> "Callable[[], str]":
    """A zero-argument tool returning one position's precomputed line.

    Zero-argument and closed over the line on purpose: a `get_critical_line(fen)` would let the
    model hand back a FEN it retyped, and a model that cannot calculate a line is not the thing
    you want copying a position into a lookup.

    The checking tools in `verify.py` do take a FEN, which is not the same mistake: they compute
    from the root they were built with, and use the argument only to report when the two
    disagree — so a retyped position cannot be answered about.

    Named in chess vocabulary rather than ours: with the tool called `get_playout`, models wrote
    things like "the playout reveals a forced sequence" — a word from this repo's plumbing,
    meaningless as chess prose. `critical line` is the term a coach would use."""

    def get_critical_line() -> str:
        """The engine's calculated continuation from the position under analysis, in PGN. It
        takes no arguments and returns the same fixed line every time.

        Variations in parentheses are other moves that side might play there, not necessarily
        better ones; the moves outside them are the line. After the moves comes each line's
        evaluation in pawns from White's point of view (positive favours White); play the moves
        to reach the position it describes, or ask `get_piece_positions` for it. The line runs
        at least five plies, and past that until the position is quiet enough to judge without
        calculating further — so unless the label
        says otherwise the last position is far simpler to assess than the one you started
        from.
        """
        return once(("critical_line",), lambda: line)

    return get_critical_line


def playout_tools(
    fen: str,
    best_moves: str,
    line: str,
    mainlines: "list[list[str]] | None" = None,
) -> "list[Callable[..., str]]":
    """The four callables `mode="tool"` promises, closed over one position.

    Two kinds, and the split is the design: the engine pair answers with facts a worker computed
    before the request went out, while the checking pair (`verify.tools`) carries nothing but
    the position and computes on demand, because what it is asked is not knowable in advance —
    the model chooses the sequence. `generate.py`'s module docstring has the mechanism, and what
    it costs: closures rather than a lookup, and so no Batch API for `mode="tool"`.

    Here rather than at the call sites because `_TOOL_FLOW` names every tool and says when to
    call it: the instruction and the thing it instructs about have to change together."""
    # The engine pair takes the same repeat guard the checkers use, passed in rather than
    # wrapped around them: a wrapper would need the docstring copied onto it, and the docstring
    # *is* the tool description the SDK sends. One function, one docstring, no copy to go stale.
    #
    # They take no arguments and return a fixed string, so a second call is always the model
    # deciding the tool is wrong and hoping a re-ask disagrees. It cannot.
    once = verify.repeat_guard()
    return [
        _best_moves_tool(best_moves, once),
        _critical_line_tool(line, once),
        *verify.tools(fen, mainlines),
    ]


# The two the prompt says to call every time, named here because two other files need to tell
# them from the checking pair. The checking tools are deliberately not listed as expected: they
# are called as often as a position needs, and a position that needed none is not a failure.
ENGINE_TOOLS: tuple[str, ...] = ("get_best_moves", "get_critical_line")

# Tools that answer with a fact rather than adjudicate a claim, so nothing they return is the
# model being right or wrong and `evaluate` must not score them as checks. Separate from
# ENGINE_TOOLS, which means the pair every position is required to call — `get_piece_positions`
# is optional and repeatable, like the checkers, but makes no claim, like the engine pair.
FACT_TOOLS: tuple[str, ...] = ENGINE_TOOLS + ("get_piece_positions",)


def tool_names() -> list[str]:
    """The names of the tools `mode="tool"` offers, without building a position's closures.

    For the viewer, which lists them so the trace can name a tool the model skipped. Needs a
    real FEN: the checking pair parses it, and an empty one raises and takes the whole
    `/api/sources` endpoint with it."""
    return [f.__name__ for f in playout_tools(chess.STARTING_FEN, "", "", [])]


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
