"""What the loop sends: the conversation only grows, and model turns go back untouched.

The cost of breaking that is a lost position, not a slow one. Gemini 3 puts a
`thought_signature` on the first `function_call` part of each step, and a later turn that omits
it is a 400 — so a round that trims, reorders or rebuilds an earlier turn kills the request
outright. Nothing in this harness handles signatures; they survive only because the model's
`Content` is appended as the object it arrived in, which is what these tests pin.

Trimming history is the obvious thing to reach for when a position gets expensive, since input
grows quadratically with each round re-sending everything before it. It is the wrong lever, and
these fail loudly if anyone pulls it. Prefix caching wants the same property, but that was
measured at ~4% of input and is much the lesser reason.

No network. The client is replaced with a scripted one, so these are real `types` objects
going through the real loop, and only the transport is fake.
"""

import os

# Constructing a GeminiEngine builds a client, which wants a key; no request is ever made, so
# any string does. Set before importing inference so a checkout without a .env still runs these
# rather than skipping them — a guard that quietly does not run is not a guard.
os.environ.setdefault("GEMINI_API_KEY", "unused-no-request-is-made")

from typing import cast

from google.genai import types

import config
import inference


def _tool() -> str:
    """A tool the scripted model calls."""
    return "ok"


def _usage() -> "types.GenerateContentResponseUsageMetadata":
    return types.GenerateContentResponseUsageMetadata(
        prompt_token_count=100, candidates_token_count=10, thoughts_token_count=0
    )


def _calls_a_tool() -> "types.GenerateContentResponse":
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            function_call=types.FunctionCall(name="_tool", args={})
                        )
                    ],
                )
            )
        ],
        usage_metadata=_usage(),
    )


def _answers() -> "types.GenerateContentResponse":
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(
                    role="model", parts=[types.Part(text="<move>e4</move>")]
                )
            )
        ],
        usage_metadata=_usage(),
    )


def _run(
    script: "list[types.GenerateContentResponse]",
) -> "tuple[list[dict], inference.Generation]":
    """Drive one position through the real loop; return every request sent, and the result."""
    # The protocol has no `_client`; only the gemini engine does, and it is the one
    # whose loop is under test.
    engine = cast("inference.GeminiEngine", inference.load_engine("gemini-flash"))
    sent: list[dict] = []

    # Signature matched to the real `Models.generate_content` so the patch type-checks; the
    # narrowing below is what the loop actually always passes.
    def fake(
        *,
        model: str,
        contents: "types.ContentListUnionDict",
        config: "types.GenerateContentConfigOrDict | None" = None,
    ) -> "types.GenerateContentResponse":
        turns = cast("list[types.Content]", contents)
        sent.append(
            {
                "objects": list(turns),
                "contents": [c.model_dump_json(exclude_none=True) for c in turns],
                "tools": [str(t) for t in (getattr(config, "tools", None) or [])],
                "tool_config": getattr(config, "tool_config", None),
            }
        )
        return script[min(len(sent) - 1, len(script) - 1)]

    engine._client.models.generate_content = fake
    gen = engine.generate([{"role": "user", "content": "a position"}], [_tool])
    return sent, gen


def test_each_round_records_its_own_tokens_not_the_running_total() -> None:
    """`meta.rounds` is what makes "did the extra rounds cost anything?" answerable.

    A position's input total rises with round count whatever happens, so the sum cannot separate
    a model doing more checking from one struggling at greater length — and that is the question
    every round-cap decision turns on. Input *per round* separates them and is not recoverable
    from a sum: here each round is billed 100 against a position total of 300.

    The answering round writes no entry. Its text is `model_raw` and its reasoning is
    `meta.thought_summary`, so an entry would duplicate both.
    """
    _, gen = _run([_calls_a_tool(), _calls_a_tool(), _answers()])
    rounds = cast("list[dict]", gen["meta"]["rounds"])
    assert [r["round"] for r in rounds] == [1, 2]
    assert all(r["input"] == 100 and r["generated"] == 10 for r in rounds), rounds
    assert gen["meta"]["input_tokens"] == 300, "the position total is still the sum"
    # One entry's calls are that round's alone -- `_tool_calls` is cumulative.
    assert all(len(cast("list", r["calls"])) == 1 for r in rounds), rounds


def test_every_request_extends_the_previous_one_verbatim() -> None:
    """Request N's contents open with request N-1's, byte for byte.

    Checked on the serialized turns rather than on lengths, so a round that edited an earlier
    turn in place — same count, different bytes — cannot pass.
    """
    sent, _ = _run([_calls_a_tool(), _calls_a_tool(), _answers()])
    assert len(sent) == 3
    for i in range(1, len(sent)):
        previous, current = sent[i - 1]["contents"], sent[i]["contents"]
        assert current[: len(previous)] == previous, (
            f"request {i + 1} rewrote the conversation instead of appending to it"
        )
        assert len(current) > len(previous), "a round that adds nothing is a loop"


def test_the_forced_answer_turn_also_only_appends() -> None:
    """Rounds exhausted, so the answer turn fires — the one request built separately.

    It is assembled as `[*turns, ask]` rather than from the loop's own list, which is the kind
    of second construction that drifts.
    """
    sent, _ = _run([_calls_a_tool()] * config.MAX_TOOL_ROUNDS + [_answers()])
    assert len(sent) == config.MAX_TOOL_ROUNDS + 1, "the answer turn should have fired"
    previous, answer = sent[-2]["contents"], sent[-1]["contents"]
    assert answer[: len(previous)] == previous


def test_tools_are_identical_on_every_request_and_tool_config_moves_once() -> None:
    """Two regressions in one: declarations rebuilt per round, and `NONE` spreading.

    `tool_config` is the one field that legitimately changes, and only on the answer turn:
    `FunctionCallingConfigMode.NONE` is what forbids a call there (see `_tool_loop`). Pinned
    so that stays a single deliberate exception rather than something that spreads.
    """
    sent, _ = _run([_calls_a_tool()] * config.MAX_TOOL_ROUNDS + [_answers()])
    assert len({tuple(r["tools"]) for r in sent}) == 1, (
        "the declarations must not be rebuilt"
    )
    rounds, answer = sent[:-1], sent[-1]
    assert {r["tool_config"] for r in rounds} == {None}
    assert answer["tool_config"] is not None
    assert (
        answer["tool_config"].function_calling_config.mode
        == types.FunctionCallingConfigMode.NONE
    )


def test_the_model_turn_is_echoed_back_as_the_object_it_arrived_in() -> None:
    """Gemini 3 puts a `thought_signature` on the first `function_call` part of each step, and
    dropping it from a later turn is a 400, not a degradation.

    Nothing in this harness handles signatures. They survive because the model's `Content` is
    appended as-is rather than rebuilt from parsed fields, so what is pinned here is that:
    the object sent back is the object that arrived. Rebuilding a turn from `_tool_calls`'
    records would serialize identically on the fields we read and still lose the signature,
    which is why identity is asserted and not equality.
    """
    script = [_calls_a_tool(), _calls_a_tool(), _answers()]
    sent, _ = _run(script)
    for i, response in enumerate(script[:-1]):
        candidates = response.candidates
        assert candidates is not None
        # request i+1 opens with the prompt, then alternating model/tool-reply pairs
        assert sent[i + 1]["objects"][1 + 2 * i] is candidates[0].content


def test_the_deadline_stops_rounds_but_still_takes_an_answer_turn() -> None:
    """Running out of time must not cost the answer, only the checking.

    A deadline in the past is the whole loop's worst case in miniature: no round may start, so
    what comes back has to be the answer turn, and the row has to say time was the reason.
    """
    original = config.POSITION_DEADLINE_S
    config.POSITION_DEADLINE_S = 0.0
    try:
        # Only the answer turn can run, so the answer is the only scripted reply it can get.
        sent, gen = _run([_answers()])
    finally:
        config.POSITION_DEADLINE_S = original
    assert len(sent) == 1, "no tool round should have started"
    assert sent[0]["tool_config"] is not None, "the one request must be the answer turn"
    # What `generate.py` keys the no-retry decision on, and what the row reports.
    assert gen["meta"]["deadline_hit"] is True
    assert gen["meta"]["budget_capped"] is False, "out of time is not out of tokens"
    assert gen["text"].strip(), "the answer still has to come back"
