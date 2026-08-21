"""The seam between what `verify.py` writes and what `evaluate.py` counts.

`evaluate` reads tool replies as *strings*: verdict tokens at the start of a line, fault
phrases anywhere in the body, per-claim lines indented two spaces. Nothing enforces that, so
rewording a reply does not break a test, it silently sends a count to zero — and it has. Every
phantom capture inside a discovered/double-check claim went uncounted because `check_motif`
worded that error differently from `replay`, and the whole per-claim accuracy figure once read
0 wrong because it was scored off the tool's answer rather than the model's claim.

These tests drive the real tools and assert `evaluate` understands what comes back. That is the
only thing that catches a reword, because both sides are individually correct after one.
"""

from collections.abc import Callable

import pytest

import evaluate
import verify

FEN = "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"


def checkers() -> "dict[str, Callable[..., str]]":
    """A fresh pair per call: they remember what they have been asked (see `verify.repeat_guard`)."""
    return verify.all_checkers(FEN, [["Bxf7+", "Kxf7", "Ng5+", "Kg8"]])


def checkers_for(fen: str) -> "dict[str, Callable[..., str]]":
    """The same, for a position other than `FEN` and with no line to stray from."""
    return verify.all_checkers(fen, [])


# One call per fault `evaluate` knows how to name, and the name it must come back as. A marker
# `evaluate` lists but nothing here produces is either dead or unreachable — both worth knowing.
FAULTS = [
    ("unreadable_claim", "board", {"claims": "zzz"}),
    ("unreadable_claim", "board", {"claims": "dd4"}),
    ("empty_call", "board", {"claims": ""}),
    ("unknown_motif", "motif", {"motif": "deflection", "squares": "c4>f7"}),
    ("unknown_motif", "motif", {"motif": "", "squares": "c4>f7"}),
    ("malformed_squares", "motif", {"motif": "fork", "squares": "???"}),
    ("malformed_squares", "motif", {"motif": "fork", "squares": "z9>a1"}),
    ("illegal_move", "board", {"moves": "Qh8", "claims": "White: Bc4"}),
    ("phantom_capture", "board", {"moves": "Nxg5", "claims": "White: Bc4"}),
    ("false_check_suffix", "board", {"moves": "d3+", "claims": "White: Bc4"}),
    ("false_mate_suffix", "board", {"moves": "d3#", "claims": "White: Bc4"}),
]


@pytest.mark.parametrize(
    "want, tool, args", FAULTS, ids=[f"{f[0]}-{i}" for i, f in enumerate(FAULTS)]
)
def test_every_fault_evaluate_names_is_one_verify_can_produce(
    want: str, tool: str, args: dict
) -> None:
    made = checkers()
    # `check_board` still takes a fen and is no longer offered to the model; `check_motif` is
    # offered and takes none. The call shapes differ, so the arms cannot share one line.
    reply = (made["check_board"](fen=FEN, **args) if tool == "board"
             else made["check_motif"](**args))
    iface, chess_ = evaluate._faults(reply, False)
    assert want in iface + chess_, f"{want!r} not named for:\n{reply}"


def test_ambiguous_san_is_named() -> None:
    """Its own position: ambiguity needs two pieces able to reach one square."""
    fen = "4k3/8/8/8/8/2N1N3/8/4K3 w - - 0 1"
    reply = verify.all_checkers(fen)["check_board"](fen=fen, moves="Nd5", claims="White: Nd5")
    assert "ambiguous_san" in evaluate._faults(reply, False)[0], reply


@pytest.mark.parametrize(
    "kind, args",
    [
        ("phantom_capture", {"motif": "discovered_check", "squares": "Nxg5"}),
        ("illegal_move", {"motif": "discovered_check", "squares": "Qh8"}),
    ],
)
def test_a_claim_that_cannot_be_played_is_an_error_not_a_refutation(
    kind: str, args: dict
) -> None:
    """The regression this file exists for.

    `check_motif` used to answer an unplayable claim with REFUTED and its own wording, so the
    fault was invisible twice over: the phrase did not match, and chess faults are only counted
    on an ERROR. A claim that cannot be played was never adjudicated, which is what ERROR means
    here and what `replay` has always said for the same mistake in a sequence."""
    reply = checkers()["check_motif"](moves="", **args)
    assert evaluate._verdict(reply) == "error", reply
    assert kind in evaluate._faults(reply, False)[1], reply


def test_a_refutation_is_not_a_fault() -> None:
    """A legal move that simply is not the motif claimed. The model's chess is fine and nothing
    should be counted against it — the counterpart to the test above, which is what stops that
    one from being satisfied by calling everything an error."""
    reply = checkers()["check_motif"](moves="", motif="discovered_check", squares="Ng5")
    assert evaluate._verdict(reply) == "refuted", reply
    assert evaluate._faults(reply, False) == ([], []), reply


def test_a_repeated_question_settles_no_new_claims() -> None:
    """`verify.repeat_guard` quotes the original answer back in full, so its verdict line and its
    per-claim lines are still there to be parsed. Counting them again scores the same claims
    once per time the model asked — nineteen refutations from three questions, measured on
    `001aK` in the window where the guard was gone."""
    board = checkers()["check_board"]
    args = {"fen": FEN, "moves": "", "claims": "White: Bc4, Nf3"}
    first, again = board(**args), board(**args)
    assert again.startswith("ALREADY ANSWERED")
    counts = {"claims": "White: Bc4, Nf3"}
    assert evaluate._claim_counts(first, evaluate._verdict(first), counts)["right"] == 2
    assert evaluate._claim_counts(again, evaluate._verdict(again), counts) == {
        "right": 0, "wrong": 0, "unreadable": 0}


@pytest.mark.parametrize(
    "claims, verdict, counts",
    [
        ("White: Bc4, Nf3", "confirmed", {"right": 2, "wrong": 0, "unreadable": 0}),
        ("White: Qa1", "refuted", {"right": 0, "wrong": 1, "unreadable": 0}),
        ("zzz, qqq", "error", {"right": 0, "wrong": 0, "unreadable": 2}),
        ("White: Bc4, zzz", "error", {"right": 1, "wrong": 0, "unreadable": 1}),
        ("White: Bc4, zzz, Qa1", "refuted", {"right": 1, "wrong": 1, "unreadable": 1}),
        ("e4", "confirmed", {"right": 0, "wrong": 0, "unreadable": 0}),
    ],
)
def test_the_header_a_model_reads_matches_the_counts_we_record(
    claims: str, verdict: str, counts: dict
) -> None:
    """The reply's own tally and `_claim_counts` have to agree, because they are two readings of
    one adjudication and only one of them is ever checked by eye. A bare square (`e4`) is a
    question, so it is answered and scored as neither right nor wrong."""
    reply = checkers()["check_board"](fen=FEN, moves="", claims=claims)
    assert evaluate._verdict(reply) == verdict, reply
    assert evaluate._claim_counts(reply, verdict, {"claims": claims}) == counts, reply


def test_a_refusal_behind_a_mismatch_note_is_still_counted() -> None:
    """A drifted call carries FEN-MISMATCH on the line above whatever it actually says. Reading
    the refusal off the *start* of the reply missed 3 of the 52 on record.

    Asserted through `tool_stats`, not off the reply: the reply was never the thing that broke,
    and a test that only reads it passes with the counting reverted."""
    board = verify.all_checkers(FEN, [["Bxf7+", "Kxf7", "Ng5+", "Kg8"]])["check_board"]
    args = {"fen": "8/8/8/8/8/8/8/K6k w - - 0 1", "moves": "a3 a6 b3 b6 c3 c6",
            "claims": "White: Bc4"}
    reply = board(**args)
    assert reply.startswith("FEN-MISMATCH") and "OVERCALCULATING" in reply, reply
    row = {"meta": {"tool_calls": [
        {"name": "check_board", "args": args, "response": reply}]}}
    assert evaluate.tool_stats([row])["checks_refused"] == 1, reply


def test_the_move_written_in_both_arguments_is_judged_not_refused() -> None:
    """The model appends the move it is asking about to `moves` as well. Wrong arguments, right
    idea — it meant the position the move is played from, and said so twice.

    A real case: `Nxd8+` after six plies is a genuine discovered check, the queen on c4 bearing
    on g8 through the knight on f7. Sent with the move duplicated it used to come back ERROR,
    losing a correct finding to argument shape. This measures board sense, not call discipline.
    """
    fen = "r2q2k1/pp1n2bp/3P2b1/6N1/6Q1/P3P3/6P1/4K2R w K - 2 22"
    played = "Qc4+ Kh8 Rxh7+ Bxh7 Nf7+ Kg8"
    duplicated = checkers_for(fen)["check_motif"](
        moves=f"{played} Nxd8+", motif="discovered_check", squares="Nxd8+")
    correct = checkers_for(fen)["check_motif"](
        moves=played, motif="discovered_check", squares="Nxd8+")
    assert evaluate._verdict(duplicated) == "confirmed", duplicated
    assert duplicated == correct, f"{duplicated!r} != {correct!r}"
    assert evaluate._faults(duplicated, False) == ([], []), duplicated


def test_a_pawn_named_the_way_notation_names_one_is_a_claim() -> None:
    """A square with no letter in front of it is a pawn — that is what algebraic notation means
    by `e4` — so inside a White:/Black: group it is a claim, not a question.

    Read as questions, the twelve pawns in this real call were answered and never scored, which
    let two phantom ones through: the model put White pawns on f2 and g2, both empty. A phantom
    piece is the exact failure this arm exists to measure, and it was going uncounted.

    The other half matters as much. The pawns the model got right are not echoed back — a reply
    is re-sent on every later round, so confirming what was already true is paid for repeatedly
    and says nothing."""
    fen = "3rnrk1/1b3pp1/4pb2/p3q3/1p1N4/3B2R1/PPPQN2P/1K4R1 w - - 2 24"
    args = {
        "fen": fen,
        "moves": "Qh6 Be4 Rh3 g6 Qh7#",
        "claims": ("White: Qh7, Rh3, Rg1, Nd4, Ne2, Bd3, a2, b2, c2, f2, g2; "
                   "Black: Kg8, Be4, Qe5, Bf6, Nd8, Rd8, Rf8, a5, b4, e6, f7, g6; checkmate"),
    }
    reply = verify.all_checkers(fen, [])["check_board"](**args)
    assert evaluate._verdict(reply) == "refuted", reply
    # the two phantoms and the knight-that-is-a-rook, and nothing else
    assert [ln.strip() for ln in reply.splitlines() if ln.startswith("  ")] == [
        "f2: empty", "g2: empty",
        "Nd8: a Black rook on d8, Black knight on e8"], reply
    # Belt and braces on the line above. Matched with the colon so a square cannot collide with
    # the move list in the header — `Qh7` is there as the mating move, not as an echoed claim.
    for right in ("a2:", "b2:", "c2:", "a5:", "e6:"):
        assert right not in reply, f"{right} was correct and should not be echoed:\n{reply}"
    assert evaluate._claim_counts(reply, "refuted", args) == {
        "right": 21, "wrong": 3, "unreadable": 0}, reply


def test_a_bare_square_outside_a_group_still_asks() -> None:
    """The question form survives, because there is no side to attribute a pawn to. It has never
    been used — 0 of 205 recorded `check_board` calls — but it is what the tool description
    promises, and the promise is the contract."""
    fen = "3rnrk1/1b3pp1/4pb2/p3q3/1p1N4/3B2R1/PPPQN2P/1K4R1 w - - 2 24"
    args = {"fen": fen, "moves": "", "claims": "e4"}
    reply = verify.all_checkers(fen, [])["check_board"](**args)
    assert "square answered" in reply, reply
    assert evaluate._claim_counts(reply, evaluate._verdict(reply), args) == {
        "right": 0, "wrong": 0, "unreadable": 0}, reply


def test_correct_pawn_claims_are_scored_and_not_echoed_back() -> None:
    """A whole board written out, pawns bare as notation writes them.

    This call used to come back `1 claim, 1 wrong, 7 squares answered` with all seven squares
    quoted underneath — the model was told what it had just correctly said, on a reply that is
    re-sent on every later round, and its seven right answers were scored as nothing. Now the
    five real pawns count and stay silent, and only what it got wrong comes back.

    `d6` and `c4` are wrong on purpose: bare means pawn, and those squares hold the kings. The
    model knew where they were — it played `Kd6` and `Kc4` in the sequence — but wrote them
    without the letter, and a claim is read as written.
    """
    fen = "8/2p5/8/2pPk2p/8/3K3P/6P1/8 b - - 2 42"
    args = {"fen": fen, "moves": "h4 Kc4 Kd6 g4 hxg3",
            "claims": "Black: g3, c5, c7, d6; White: c4, d5, h3; black to move"}
    reply = verify.all_checkers(fen, [])["check_board"](**args)
    assert reply.splitlines()[0].endswith("8 claims, 3 wrong."), reply
    lines = [ln.strip() for ln in reply.splitlines() if ln.startswith("  ")]
    # The refuted squares name what was claimed as well as what is there — a bare square puts
    # no piece on the left of the colon, and without it the line reads as the claim itself.
    assert lines == ["d6: a Black king, not a Black pawn",
                     "c4: a White king, not a White pawn",
                     "black to move: White to move"], reply
    # Against the claim lines, never the whole reply: the header carries the move list, and
    # `44... hxg3` contains `g3` without echoing anything.
    echoed = {ln.split(":", 1)[0] for ln in lines}
    assert echoed.isdisjoint({"g3", "c5", "c7", "d5", "h3"}), reply
    assert evaluate._claim_counts(reply, "refuted", args) == {
        "right": 5, "wrong": 3, "unreadable": 0}, reply


def test_a_relative_pin_is_a_pin() -> None:
    """A rook holding a bishop in front of its queen. Real chess, and refused until now.

    `pins` followed ChessQA and found absolute pins only — the piece behind had to be the king.
    That scored 3 of 21 recorded pin claims as board errors when the model was right, in the
    one metric whose job is measuring hallucination. A king behind is not a different motif,
    it is the most valuable thing that can stand there.

    The value order is what still separates a pin from a skewer, so both are checked here: the
    same three squares cannot be a skewer, because the piece in front is worth less."""
    fen = "4r1k1/pb4pQ/1p3qB1/2n5/8/P1p2P2/1P4PP/5R1K b - - 3 30"
    moves = "Kf8 Qh8+ Ke7 Qxe8+ Kd6 Rd1+ Kc7 bxc3 Bxf3 Rf1"
    pin = verify.all_checkers(fen, [])["check_motif"](moves=moves, motif="pin", squares="f1>f3>f6")
    assert evaluate._verdict(pin) == "confirmed", pin
    skewer = verify.all_checkers(fen, [])["check_motif"](
        moves=moves, motif="skewer", squares="f1>f3>f6")
    assert evaluate._verdict(skewer) == "refuted", skewer


def test_the_absolute_pin_still_holds() -> None:
    """The old behaviour is a special case of the new one, not something it replaced."""
    fen = "4r1k1/pb4pQ/1p3qB1/2n5/8/P1p2P2/1P4PP/5R1K b - - 3 30"
    moves = "Kf8 Qh8+ Ke7 Qxe8+ Kd6 Rd1+ Kc7 bxc3 Bxf3 Rf1"
    reply = verify.all_checkers(fen, [])["check_motif"](moves=moves, motif="pin", squares="f3>g2>h1")
    assert evaluate._verdict(reply) == "confirmed", reply


def test_a_whole_board_written_out_says_nothing_back() -> None:
    """Twenty-five claims, every one of them right, and a reply that quotes none of them.

    This call has failed two different ways. First it came back `16 claims, 2 wrong, 9 squares
    answered` with eleven squares quoted underneath — nine correct pawns read as questions and
    echoed. Then, once bare squares were pawns, `pawns a2` was the sole unreadable claim in an
    otherwise perfect call, because a comma-split leaves the word attached to the first square
    only. Both are fixed: the plural is a piece word (`_NAMED_CLAIM`), so the whole board reads
    as twenty-five claims and holds.

    **Silence is the point.** Every line of a reply is re-sent on every later round of the same
    request, so a correct claim that costs a line is paid for again and again to say nothing.
    """
    fen = "r1bq1rk1/p3b1pp/n1p5/1p1pp3/3P4/1PP3N1/P5PP/RNBQR1K1 w - - 0 14"
    args = {"fen": fen, "moves": "",
            "claims": ("White: Kg1, Qd1, Ra1, Re1, Nb1, Ng3, pawns a2, b3, c3, d4, g2, h2; "
                       "Black: Kg8, Qd8, Ra8, Rf8, Bc8, Be7, Na6, pawns a7, b5, c6, d5, e5; "
                       "white to move")}
    reply = verify.all_checkers(fen, [])["check_board"](**args)
    assert evaluate._verdict(reply) == "confirmed", reply
    assert reply.splitlines()[0].endswith("25 claims, all hold."), reply
    assert [ln for ln in reply.splitlines() if ln.startswith("  ")] == [], reply
    assert evaluate._claim_counts(reply, "confirmed", args) == {
        "right": 25, "wrong": 0, "unreadable": 0}, reply
