"""Model loading and single-prompt generation across local (MLX) and API providers.

Each engine turns a list of chat messages into a `Generation` (the visible text plus
whatever usage/metadata the provider exposes); the rest of the harness (prompt
building, XML parsing, legality checks) is provider-agnostic.
"""

import logging
import os
import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Literal, Protocol, TypedDict

import config

if TYPE_CHECKING:
    from google import genai
    from google.genai import types
    from mlx_lm.generate import GenerationResponse


class Generation(TypedDict):
    # The visible completion text (thinking excluded) that the parser consumes.
    text: str
    # Provider-reported extras: token usage, thought summary, finish reason, etc.
    # Shape varies by provider; persisted verbatim so no API detail is discarded.
    meta: dict[str, object]


# Called once per completed tool round with `(round number, what that round produced)`:
#
#   calls    every call made so far, in `_tool_calls`' shape — name, args, and the response
#            it got back. Cumulative rather than incremental, so a consumer that misses one
#            is not left with a hole; it is a handful of small dicts and costs nothing to
#            re-send.
#   text     the visible prose this round wrote, if any. A tool round usually emits a call
#            and little else, but a model that is narrating writes here as it goes.
#   thoughts this round's thought summary — the reasoning that produced the call.
#
# The last two are what a caller shows while a position is still being worked out. They are
# per round rather than per token: one round is one non-streamed request, so this is as fine
# as the generation gets without switching the loop to `generate_content_stream`, which would
# mean reassembling a response object the loop depends on the exact shape of.
#
# A per-call argument rather than the module-global `ROUND_HOOK` below, which is a debugging
# escape hatch and cannot be used by anything concurrent: the viewer serves requests on a
# thread pool, and two positions in flight would overwrite each other's hook. This one lives
# on the call, so it belongs to the position that passed it.
OnRound = Callable[[int, dict[str, object]], None]


class Engine(Protocol):
    """A loaded model that turns chat messages into a `Generation`.

    `tools` are plain Python callables the model may call before answering. Only the API
    providers support them — `MLXEngine.generate` refuses rather than ignores — and they are
    passed by `generate.py --mode tool` and by the viewer's Explain button.

    `on_round` is how a caller watches a tool position as it happens rather than after it: a
    position is a dozen sequential round-trips over ~40 s, so the difference between a
    progress display and a spinner is whether this is passed."""

    model_id: str
    provider: str
    gen_config: dict[str, object]

    def generate(
        self, messages: list[dict], tools: "list[Callable] | None" = None,
        max_tokens_per_position: "int | None" = None,
        on_round: "OnRound | None" = None,
    ) -> Generation: ...


class MLXEngine:
    """Local mlx-lm inference on Apple Silicon."""

    provider = "mlx"

    def __init__(self, model_id: str, max_tokens: int = config.MAX_TOKENS) -> None:
        from mlx_lm import load
        from mlx_lm.sample_utils import make_sampler

        self.model_id = model_id
        self._model, self._tokenizer, *_ = load(model_id)
        self._sampler = make_sampler(temp=config.TEMP, top_p=config.TOP_P)
        self._max_tokens = max_tokens
        self.gen_config: dict[str, object] = {
            "max_tokens": max_tokens,
            "temp": config.TEMP,
            "top_p": config.TOP_P,
        }

    def generate(
        self, messages: list[dict], tools: "list[Callable] | None" = None,
        max_tokens_per_position: "int | None" = None,
        on_round: "OnRound | None" = None,
    ) -> Generation:
        from mlx_lm import stream_generate

        # Accepted and ignored: a local model has no tools, so it has no rounds to report.
        # Refusing it instead would make every caller special-case the provider to watch a
        # position it can already watch on the one path where rounds exist.
        del on_round
        if tools:
            # Refused rather than ignored: silently dropping the tools would return an answer
            # to a prompt that told the model to call one, which reads as a model failure.
            raise ValueError("tool calling is not supported for local mlx models")

        prompt = self._tokenizer.apply_chat_template(
            messages, add_generation_prompt=True
        )
        # stream_generate rather than generate: only the stream hands back the final
        # GenerationResponse, carrying the exact token counts and the finish reason that
        # generate() throws away. Concatenating every chunk's text reproduces generate()'s
        # return value.
        chunks: list[str] = []
        last: "GenerationResponse | None" = None
        for response in stream_generate(
            self._model,
            self._tokenizer,
            prompt=prompt,
            max_tokens=self._max_tokens,
            sampler=self._sampler,
        ):
            chunks.append(response.text)
            last = response
        # No hidden thinking for a local model — its chain-of-thought is in `text`.
        # finish_reason "length" means the cap truncated the answer; for a model whose answer
        # is one trailing line that is a parse failure rather than a bad move, so it has to
        # be visible per position instead of inferred from the token totals.
        meta: dict[str, object] = {
            "input_tokens": last.prompt_tokens if last else len(prompt),
            "output_tokens": last.generation_tokens if last else 0,
            "finish_reason": last.finish_reason if last else None,
            "truncated": bool(last and last.finish_reason == "length"),
        }
        return {"text": "".join(chunks), "meta": meta}


class _ThinkingConfig(TypedDict):
    thinking_budget: int
    include_thoughts: bool


# What every gemini request's thinking config is built from. include_thoughts is sent on all of
# them (it surfaces the thought summary); thinking_budget=-1 — the dynamic budget, thinking as
# much as the model needs — is only the *default*, which a spec (gemma sets None) or a run
# (`--thinking`) overrides. Single-sourced so the sync and batch paths can't drift.
THINKING_CONFIG: _ThinkingConfig = {"thinking_budget": -1, "include_thoughts": True}

# The coarse thinking dial, an *alternative* to thinking_budget rather than a companion:
# sending both is a 400 ("You can only set only one of thinking budget and thinking level").
# Verified against gemini-3.5-flash and -flash-lite, where MINIMAL returns no thought tokens
# at all; the gemma models reject it exactly as they reject thinking_budget, so they must
# leave it None. Lower levels are a lever on confabulation, not just on cost — a model given
# a calculated line has less reason to reason its way past it.
ThinkingLevel = Literal["MINIMAL", "LOW", "MEDIUM", "HIGH"]
THINKING_LEVELS: tuple[ThinkingLevel, ...] = ("MINIMAL", "LOW", "MEDIUM", "HIGH")

# Below this much remaining allowance, a further tool round is not worth its request: the model
# would be reasoning on fumes. The loop stops and asks for the answer instead.
_MIN_ROUND_BUDGET = 512

# What one request may generate, or the position's remaining allowance when that is less.
#
# **It bounds a single round**, which the exact-remainder version did not: with 16,000 left,
# round one could spend all 16,000 and leave the position nothing. The largest round ever
# measured is 5,445, so this clears real work while making a runaway round impossible. The
# position total is still the only real bound — the loop enforces that — so this only has to be
# an upper bound, never the exact remainder. It is also the *only* per-request ceiling: nothing
# is added on the tool arm, since `_with_left` takes a minimum and a larger constant beside this
# one could never win.
#
# It was introduced on the theory that a *constant* config would help implicit caching, since
# the exact remainder drifted every round. False, and twice measured: generation config plays no
# part in the cache key, and it could not matter here anyway — the invariant prefix is 2,031
# tokens against this model's 4,096-token minimum, so no two positions can ever share a cache.
# Nothing about what we send is a lever on caching. The constant stays for the bound.
_ROUND_CEILING = 8_192

# Called with every raw response `_tool_loop` receives, when set. None in every normal run —
# set it from a scratch script to see inside a turn that generated tokens and returned nothing
# usable, which is the one failure nothing else can show. The stored trace cannot: it records
# calls that were *answered*, so a turn producing neither a parseable call nor text leaves no
# evidence at all. `001u3` spent 65,715 output tokens that way and the run recorded an empty
# string. A hook rather than a debug copy of the loop, so what is inspected is the loop that
# actually runs.
ROUND_HOOK: "Callable[[str, object], None] | None" = None


class _RetryCounter(logging.Handler):
    """Counts the SDK's transport retries, which are otherwise completely silent.

    Most of them are free: a retry after 429 or 5xx means the server never generated, so there
    is nothing to bill. A retry after a client-side `httpx.TimeoutException` is different — we
    abandoned a request the server may well have finished and charged for, and `_add_usage`
    only ever sees the response that finally returns, so those tokens appear in neither the
    position's recorded spend nor its budget. It is the one paid retry this harness does not
    itself initiate, and the SDK's predicate retries timeouts unconditionally — the
    `http_status_codes` option gates only the `APIError` branch — so it cannot be turned off.
    Counting is what is left.
    """

    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self._counts = threading.Lock()
        self.retries = 0
        self.timeouts = 0

    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage()
        if "Retrying" not in message:
            return
        with self._counts:
            self.retries += 1
            self.timeouts += int("timeout" in message.lower())


# tenacity logs every retry through this logger before it sleeps (`before_sleep_log`), but at
# INFO, which the root logger's default level swallows. Raising the level here rather than
# calling basicConfig keeps the records reaching this handler without printing anything:
# `propagate` is left alone, so genuine warnings still surface and INFO stops at the root's
# WARNING-level last-resort handler.
RETRY_COUNTER = _RetryCounter()
_sdk_logger = logging.getLogger("google_genai._api_client")
_sdk_logger.setLevel(logging.INFO)
_sdk_logger.addHandler(RETRY_COUNTER)


def gemini_client() -> "genai.Client":
    """An authenticated google-genai client configured with our request timeout."""
    if not os.environ.get("GEMINI_API_KEY"):
        raise SystemExit(
            "GEMINI_API_KEY is not set; export it to run a gemini model "
            "(create a key at https://aistudio.google.com/apikey)"
        )
    from google import genai
    from google.genai import types

    # Transport retries, which the SDK does not do by default (`retry_options` is None): a
    # 429 or a 503 raises, `generate._work` catches it, and the position is recorded as an
    # error. One position at 20 is visible; at 1000 a rate-limit spell would quietly become a
    # block of empty rows. These are the retryable statuses only — a 400 is deterministic and
    # retrying it burns quota to reach the same answer.
    #
    # Jitter is the part that matters with 12 workers: without it, retries from a shared rate
    # limit resynchronise on the same schedule and hit again together.
    return genai.Client(
        http_options=types.HttpOptions(
            timeout=config.REQUEST_TIMEOUT_MS,
            # `attempts` is pinned rather than inherited because it pairs with
            # REQUEST_TIMEOUT_MS to bound one round at 5 x 300s; an SDK default change must not
            # move that silently. Every other field is left to the SDK's own defaults —
            # 408/429/500/502/503/504 plus httpx timeouts and connect errors, 1s doubling to
            # 60s with jitter — which are tuned and would only drift if restated here.
            retry_options=types.HttpRetryOptions(attempts=5),
        )
    )


class GeminiEngine:
    """Google Gen AI API via the google-genai SDK (needs GEMINI_API_KEY in the env).

    Every gemini model we run is a reasoning model, so its hidden chain-of-thought is always
    requested (and its token usage/summary captured).

    **No cap is added here for the baseline arm; the tool arm is bounded per position.** A token
    cap covers thinking and answer together, so a cap the reasoning eats leaves nothing to answer
    with — fine while one prompt meant one request. A tool position is a dozen requests, where
    uncapped means unbounded, so `_tool_loop` spends one budget across all of them, reserving
    nothing for the answer turn (see there for why a reserve was worse). Without tools only the
    spec's own `max_output_tokens` is sent — None for the gemini models, 16,384 for the gemma
    ones — so every baseline run stays comparable with the ones made before any of this.
    """

    provider = "gemini"

    def __init__(
        self,
        model_id: str,
        thinking_budget: int | None = THINKING_CONFIG["thinking_budget"],
        max_output_tokens: int | None = None,
        thinking_level: "ThinkingLevel | None" = None,
    ) -> None:
        self.model_id = model_id
        self._client = gemini_client()
        self._thinking_budget = thinking_budget
        self._thinking_level = thinking_level
        self._max_output_tokens = max_output_tokens
        # Set per run by generate.py; falls back to the shared default.
        self.max_tokens_per_position: "int | None" = None
        self.gen_config: dict[str, object] = {
            "max_tokens": max_output_tokens,
            "temp": config.TEMP,
            "top_p": config.TOP_P,
            "thinking": thinking_level or thinking_budget,
        }

    def _thinking_config(self, budget: "int | None" = None) -> "types.ThinkingConfig":
        from google.genai import types

        # One dial or the other, never both (see THINKING_LEVELS). thinking_budget=None omits
        # the field entirely (Gemma rejects it); the thought summary is still requested via
        # include_thoughts for every gemini model.
        if self._thinking_level is not None:
            # Our own level is a plain Literal so nothing outside this module has to import
            # the SDK to name one; the enum is constructed from it here.
            return types.ThinkingConfig(
                include_thoughts=THINKING_CONFIG["include_thoughts"],
                thinking_level=types.ThinkingLevel(self._thinking_level),
            )
        return types.ThinkingConfig(
            include_thoughts=THINKING_CONFIG["include_thoughts"],
            thinking_budget=self._thinking_budget if budget is None else budget,
        )

    def _with_left(self, cfg: "types.GenerateContentConfig",
                   left: int) -> "types.GenerateContentConfig":
        """`cfg` with this request's ceiling set: the least of `left`, `_ROUND_CEILING`, and
        whatever cap `cfg` already carries.

        `max_output_tokens` is what makes the position bound real: the API applies it to
        thinking and visible output together, so it is a hard stop no matter how the model
        spends. It is also the only bound available when a thinking *level* is set instead of a
        budget — a level is a word, not a number.

        Deliberately not the exact remaining allowance. It only has to be an upper bound that
        never exceeds `left`, because the loop stops the position once the total is spent; why
        it is a constant rather than the remainder is at `_ROUND_CEILING`.
        """
        allowed = min(left, _ROUND_CEILING, cfg.max_output_tokens or _ROUND_CEILING)
        update: dict[str, object] = {"max_output_tokens": allowed}
        if self._thinking_level is None and (self._thinking_budget or 0) > 0:
            update["thinking_config"] = self._thinking_config(allowed)
        return cfg.model_copy(update=update)

    def _tool_loop(self, contents: str, cfg: "types.GenerateContentConfig", budget: int,
                   rounds: int, on_round: "OnRound | None" = None,
                   ) -> "tuple[object, list, dict[str, int]]":
        """Drive the tool-calling loop ourselves, with a cap on the whole position.

        The SDK's automatic function calling cannot do this. Its only bound is a round count,
        and every token dial the API offers — `thinking_budget`, `max_output_tokens` — is *per
        request*. A position is N requests, so the real ceiling is N x budget: at the 40 rounds
        and 8,000-token budget of the time, 320,000 tokens for one position, which is how a run
        with an ordinary-looking 2,866 recorded tokens took 339 seconds.

        **The budget is spent down, not re-issued.** Each request is allowed what is left of the
        position's allowance, capped at `_ROUND_CEILING` so no single round can take it all: of
        16,000, a round that spends 3,000 leaves 13,000 for the rest. That makes the total an
        arithmetic guarantee rather than something noticed afterwards — a check *after* a round
        can only stop the next one.

        **It counts thinking and output together** (`_spent`), because a cap on either alone
        has a blind side. Bounding thinking missed `001u3` entirely — 65,715 output tokens
        against 344 thinking ones, a malformed function call re-emitted round after round — and
        a position spending 1,200 of each per round crosses the budget without either half ever
        looking unusual.

        **Nothing is reserved and nothing is divided.** One number governs the position: one
        that does not fit has gone wrong, so fail it and retry rather than ration it into a
        shape that fails differently. Both rationing schemes were tried and removed — holding
        tokens back for the final turn starved the round that actually answers (`lLUnJOh8_41`:
        161 left for XML needing about 1,600, while 1,500 of reserve sat unspent; three
        positions in thirty, and the cap never once stopped a runaway), and splitting the
        allowance between thinking and output failed the same way.

        It also fixes a measurement blind spot. The SDK reassigns `response` each round and
        returns only the last, so `usage_metadata` describes the final request alone — every
        thinking and input figure recorded for a tool run before this was one round's, not the
        position's. Summing here is what makes the numbers mean what they say.
        """
        from google.genai import _extra_utils, types

        if rounds < 1:
            raise ValueError(f"MAX_TOOL_ROUNDS must be at least 1, got {rounds}")
        # Guarantees the first round runs, which is what binds `response` for every exit below.
        if budget < _MIN_ROUND_BUDGET:
            raise ValueError(
                f"token budget must be at least {_MIN_ROUND_BUDGET}, got {budget}")
        function_map = _extra_utils.get_function_map(cfg)
        deadline = time.perf_counter() + config.POSITION_DEADLINE_S
        turns: list = [types.Content(role="user", parts=[types.Part.from_text(text=contents)])]
        history: list = []
        used = {"thinking": 0, "input": 0, "output": 0, "cached": 0}
        # Where the wall clock actually goes. The tools are pure python-chess and should be
        # invisible next to the API; recording both is what proves it rather than assuming it,
        # and it separates "the model is slow" from "our checking is slow".
        api_secs: list[float] = []
        # The round-by-round record, kept for every caller rather than only the watching one.
        # `meta.tool_calls` is a flat list, so it says *what* was asked and never in what order
        # or against what reasoning — and reading a position back is how the interface problems
        # were found. One entry per round that made a call; the answering round writes no entry
        # because its text is `model_raw` and its reasoning is `meta.thought_summary`.
        rounds_log: list[dict[str, object]] = []
        logged_calls = 0
        tool_secs = 0.0
        response = None

        def done(response: object, forced: bool) -> "tuple[object, list, dict[str, int]]":
            """Attach the timings and return. Both exits go through here, so neither can
            return a position whose recorded time is missing — which is how `round_secs` came
            back None on 19 of 20 rows once already.

            `forced` says which exit it was: the model stopping on its own and writing an
            answer, or us making it. Recorded because the two are indistinguishable afterwards
            — they produce the same request count and the same round count — and the
            difference decides whether the answer turn is a rare backstop or the thing every
            position depends on."""
            used["api_secs"] = api_secs  # type: ignore[assignment]
            used["rounds"] = rounds_log  # type: ignore[assignment]
            used["tool_secs"] = round(tool_secs, 3)  # type: ignore[assignment]
            used["forced_answer"] = int(forced)
            return response, history, used

        for round_no in range(rounds):
            left = budget - _spent(used)
            # Below this there is not enough allowance left to work usefully, so stop spending
            # rounds on tool calls and go straight to the answer. Reaching here is the budget
            # running out mid-checking, not the model finishing, so it is flagged as a cap.
            if left < _MIN_ROUND_BUDGET:
                used["capped"] = 1
                break
            # Out of time rather than out of tokens, and recorded apart: `capped` says the
            # answer was cut off mid-reasoning and is suspect, which is why `generate.py`
            # retries it. This says nothing about the answer — only that we stopped waiting —
            # so it must not be read as the same thing or retried like one.
            if time.perf_counter() > deadline:
                used["deadline_hit"] = 1
                break
            began = time.perf_counter()
            response = self._client.models.generate_content(
                model=self.model_id, contents=turns,
                config=self._with_left(cfg, left),
            )
            api_secs.append(round(time.perf_counter() - began, 2))
            _add_usage(used, response)
            if ROUND_HOOK:
                ROUND_HOOK(f"round {round_no + 1}", response)
            began = time.perf_counter()
            try:
                replies = _extra_utils.get_function_response_parts(response, function_map)
            except Exception:  # noqa: BLE001 - a bad call must not take the position down
                # `function_map[name]` is a plain dict index, outside the SDK's own try, so
                # one hallucinated tool name raises KeyError and would end the position with a
                # traceback rather than an answer. Treated as "no usable call" and left to the
                # check below: the model's text if it wrote any, the answer turn if it did not.
                replies = []
            tool_secs += time.perf_counter() - began
            if not replies or not response.candidates:
                # No tool call to answer. Either the model wrote its answer — the ordinary
                # exit — or it produced neither, which is what a MALFORMED_FUNCTION_CALL looks
                # like from here. Returning on the second case is how `001u3` came back empty
                # after burning 65,715 output tokens on a call that never parsed; falling
                # through instead gives it the answer turn below.
                if _gemini_text(response).strip():
                    return done(response, forced=False)
                break
            turns.append(response.candidates[0].content)
            turns.append(types.Content(role="user", parts=replies))
            history.extend(turns[-2:])
            # After the extend, so a round's calls are recorded with the answers they got
            # rather than a round behind them.
            answer, thoughts = _split_parts(response)
            made = _tool_calls(history)
            rounds_log.append({
                "round": round_no + 1,
                # Only this round's calls: `_tool_calls` is cumulative, and a reader wants the
                # turn, not the running total.
                "calls": made[logged_calls:],
                "text": answer,
                "thoughts": thoughts,
                "secs": api_secs[-1] if api_secs else None,
                **_round_usage(response),
            })
            logged_calls = len(made)
            if on_round:
                # Guarded because a watcher is a display and a display must not be able to fail
                # a position — a browser that has closed the connection raises here, and the
                # model is still mid-answer. The record above is taken either way.
                try:
                    on_round(round_no + 1,
                             {"calls": made, "text": answer, "thoughts": thoughts})
                except Exception:  # noqa: BLE001 - see above
                    on_round = None
            if _spent(used) >= budget:
                used["capped"] = 1     # the allowance ran out, not the model finishing
                break
            if round_no + 1 >= rounds:
                used["rounds_exhausted"] = 1
                break
        # One last turn for the answer, with function calling *forbidden* rather than absent.
        #
        # Withdrawing the tools is the obvious move and the wrong one: `tools=None` after a
        # tool conversation is a documented google-genai failure (googleapis/python-genai#1818)
        # — the model goes on emitting calls with nothing left to match them against, and the
        # turn returns no text. Here that was `finish_reason` STOP, 12,521 output tokens,
        # nothing usable; two of the harness's three parse failures were this turn.
        #
        # `FunctionCallingConfigMode.NONE` is the API's own instrument, documented for exactly
        # this — forbidding calls without removing the declarations. They stay attached, so the
        # conversation keeps the shape the model has been answering in, and a call becomes
        # structurally impossible rather than merely unmatched.
        #
        # AFC is disabled explicitly, never left None: unset means *enabled* with ten remote
        # calls (`AutomaticFunctionCallingConfig`'s own defaults), which is the condition in
        # #1818 — and is what the issue's own workaround recommends. The line that looks like
        # it turns tool calling off turns it back on.
        #
        # Retried once if it still comes back empty. Worth a request because temperature 0 does
        # not make the API deterministic — identical inputs differ often enough on parallel
        # hardware — though the retry runs on whatever the first attempt left, so it is a second
        # chance rather than a better one. A position that reached here is already paid for.
        ask = types.Content(role="user", parts=[types.Part.from_text(
            text="Write your final answer now, in the XML described above. "
                 "Do not call any tool.")])
        for attempt in range(2):
            # Past the deadline the *first* attempt still runs — it is the request that
            # salvages the position, and skipping it would throw away everything already paid
            # for. A second one would not: it only fires when the first came back empty, and
            # buying another 5 x REQUEST_TIMEOUT_MS on a position we have already given up
            # waiting for is the case this deadline exists to stop.
            if attempt and time.perf_counter() > deadline:
                used["deadline_hit"] = 1
                break
            # Whatever is left, recomputed per attempt — a first attempt that came back empty
            # still spent tokens. Nothing is floored: a position with nothing left has already
            # failed, and buying it one more request would only overshoot the one number this
            # whole loop exists to hold.
            answer_left = budget - _spent(used)
            if answer_left <= 0:
                used["capped"] = 1
                break
            narrowed = self._with_left(cfg, answer_left)
            final_cfg = cfg.model_copy(update={
                "tool_config": types.ToolConfig(
                    function_calling_config=types.FunctionCallingConfig(
                        mode=types.FunctionCallingConfigMode.NONE)),
                "automatic_function_calling":
                    types.AutomaticFunctionCallingConfig(disable=True),
                "max_output_tokens": narrowed.max_output_tokens,
                "thinking_config": narrowed.thinking_config,
            })
            began = time.perf_counter()
            response = self._client.models.generate_content(
                model=self.model_id, contents=[*turns, ask], config=final_cfg,
            )
            api_secs.append(round(time.perf_counter() - began, 2))
            _add_usage(used, response)
            if ROUND_HOOK:
                ROUND_HOOK(f"answer turn {attempt + 1}", response)
            if _gemini_text(response).strip():
                break
        return done(response, forced=True)

    def generate(
        self, messages: list[dict], tools: "list[Callable] | None" = None,
        max_tokens_per_position: "int | None" = None,
        on_round: "OnRound | None" = None,
    ) -> Generation:
        from google.genai import types

        contents = "\n\n".join(m["content"] for m in messages)
        cfg = types.GenerateContentConfig(
            temperature=config.TEMP,
            top_p=config.TOP_P,
            # Whatever the model's own spec asks for, and nothing added here: None for the
            # gemini models, so `_with_left` falls back to `_ROUND_CEILING` per round and the
            # position budget is the only thing bounding a tool run.
            max_output_tokens=self._max_output_tokens,
            thinking_config=self._thinking_config(),
            # Plain callables: the SDK derives each declaration from the signature and
            # docstring. Note this is the sync path only — the Batch API is one request in,
            # one response out, with no loop.
            tools=tools,
            # Automatic function calling is *disabled* for the tool arm and the loop is run in
            # `_tool_loop` instead. The SDK's own loop cannot bound a position: every dial the
            # API offers is per request, and it discards each round's usage so the cost is not
            # even observable. See `_tool_loop`.
            automatic_function_calling=(
                types.AutomaticFunctionCallingConfig(disable=True) if tools else None
            ),
        )
        history: list = []
        used: dict[str, int] = {}
        if tools:
            response, history, used = self._tool_loop(
                contents, cfg,
                max_tokens_per_position or self.max_tokens_per_position
                or config.MAX_TOKENS_PER_POSITION,
                config.MAX_TOOL_ROUNDS, on_round,
            )
        else:
            response = self._client.models.generate_content(
                model=self.model_id, contents=contents, config=cfg
            )
        gen: Generation = {
            "text": _gemini_text(response),
            "meta": _gemini_meta(response),
        }
        if tools:
            calls = _tool_calls(history)
            gen["meta"]["tool_calls"] = calls
            gen["meta"]["tool_calls_unanswered"] = sum(1 for c in calls if "response" not in c)
            # The whole position's usage, not the last round's — see `_tool_loop`. Overwrites
            # what `_gemini_meta` read off the final response, which was only ever a slice.
            gen["meta"]["thinking_tokens"] = used.get("thinking", 0)
            gen["meta"]["input_tokens"] = used.get("input", 0)
            gen["meta"]["input_tokens_first_round"] = used.get("input_first", 0)
            gen["meta"]["output_tokens"] = used.get("output", 0)
            # Summed like the rest. It was not, and so reported the *last round's* cached
            # tokens against the *position's* input: 4% of input, where summing the same twelve
            # requests gives 22%. The four `20260814_*` runs predate this and carry the
            # understated figure — 2.0-5.7% of input, one round's worth — against 9.7-19.5%
            # across the four `20260819_*` runs that were summed. Any cost conclusion drawn
            # from the older four was drawn from a single round.
            gen["meta"]["cached_tokens"] = used.get("cached", 0)
            gen["meta"]["tool_rounds"] = len(history) // 2
            gen["meta"]["round_secs"] = used.get("api_secs")
            gen["meta"]["rounds"] = used.get("rounds")
            gen["meta"]["tool_secs"] = used.get("tool_secs")
            # Recomputed, not inherited: `_gemini_meta` read this off the final response, so it
            # described one round while the fields beside it described the position.
            gen["meta"]["total_tokens"] = (
                used.get("input", 0) + used.get("output", 0) + used.get("thinking", 0)
            )
            gen["meta"]["generated_tokens"] = used.get("thinking", 0) + used.get("output", 0)
            # Reported by the loop rather than inferred from the total: it stops as soon as
            # too little is left to start a round (`_MIN_ROUND_BUDGET`), so a position that
            # spent everything it was allowed to still totals short of the budget.
            #
            # Two ways to run out, and the loop sees only one. It knows when it has nothing
            # left to hand the next round (`capped`). It cannot see a *single* round swallowing
            # the whole remainder and being cut off mid-sentence — that round returns text, so
            # the loop reads it as the model answering and exits happily. `N7XFOnPO_59` did
            # exactly that: eight cheap rounds, a ninth that thought 5,445 tokens and hit the
            # ceiling, 908 characters of prose with no XML. 7,996 of 8,000, `budget_capped`
            # False, no retry.
            #
            # `MAX_TOKENS` is the API saying it stopped because of our ceiling, which is the
            # definition of the position having run out. Folding it in here is what makes the
            # retry in `generate.py` fire on the case it exists for.
            gen["meta"]["budget_capped"] = (
                bool(used.get("capped"))
                or "MAX_TOKENS" in str(gen["meta"].get("finish_reason"))
            )
            # Whether the answer came from the model choosing to stop calling tools, or from
            # the forced answer turn. Not recoverable afterwards — both exits leave the same
            # request and round counts — and it is what says whether that turn is a backstop
            # or the load-bearing step.
            gen["meta"]["forced_answer"] = bool(used.get("forced_answer"))
            gen["meta"]["rounds_exhausted"] = bool(used.get("rounds_exhausted"))
            gen["meta"]["deadline_hit"] = bool(used.get("deadline_hit"))
            # Tool calls and no text: the forced answer turn came back empty twice, so the
            # position is lost despite the backstop.
            #
            # It used to mean something else: the round cap, back when the SDK's own loop ran
            # the tools and exited on exhaustion with every call answered and no text, which
            # the SDK gave no flag for (`000jr`, all 24 of the then-cap's rounds spent
            # re-checking pin variants). `_tool_loop` reports the cap itself now and always
            # follows with an answer turn, so this must not be read as the round cap. The
            # recorded runs predate the field and say nothing either way.
            gen["meta"]["answer_turn_empty"] = bool(calls) and not gen["text"].strip()
        return gen


def _spent(used: dict[str, int]) -> int:
    """What the position has generated so far: hidden reasoning plus visible output.

    Input tokens are excluded deliberately. They are the prompt and the growing conversation —
    real cost, but not something the model can run away with, and counting them would shrink
    the reasoning allowance a little more with every round for reasons that have nothing to do
    with how the model is behaving.
    """
    return used["thinking"] + used["output"]


def _round_usage(response: object) -> "dict[str, int]":
    """One request's own tokens, not the position's running total.

    `input` is what that round was billed for — the whole conversation as it stood, which is why
    it climbs round on round — and `generated` is thinking plus visible output, the same pair
    `_spent` bounds. Recorded per round because the position total cannot answer the question
    that matters: whether a longer position is the model doing more checking or the same
    struggling written out at greater length. The discriminator is input *per round*, and it is
    not recoverable from a sum.
    """
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return {"input": 0, "generated": 0}
    return {
        "input": getattr(usage, "prompt_token_count", 0) or 0,
        "generated": ((getattr(usage, "thoughts_token_count", 0) or 0)
                      + (getattr(usage, "candidates_token_count", 0) or 0)),
    }


def _add_usage(used: dict, response: object) -> None:
    """Accumulate one round's tokens into the position's running total."""
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return
    used["thinking"] += getattr(usage, "thoughts_token_count", 0) or 0
    used["input"] += getattr(usage, "prompt_token_count", 0) or 0
    # The first round's input alone, kept beside the sum because they answer different
    # questions. The sum is what the position cost, and it is large — every round re-sends
    # the whole conversation, so one position reads ~51k input tokens. This is how big the
    # prompt actually was. Reporting the sum as "prompt size" is the easy mistake.
    used.setdefault("input_first", getattr(usage, "prompt_token_count", 0) or 0)
    used["output"] += getattr(usage, "candidates_token_count", 0) or 0
    used["cached"] += getattr(usage, "cached_content_token_count", 0) or 0


def _tool_calls(history: "list | None") -> list[dict[str, object]]:
    """What the model called and what came back, from the turns `_tool_loop` accumulated.

    Not the SDK's `automatic_function_calling_history`: AFC is disabled on both paths, so that
    field is always empty and the loop's own list is the only source.

    Recorded because "the model revised after seeing the line" and "the model never asked for
    the line" produce answers that look alike and mean opposite things. The response is kept
    beside the call and is the only copy there is — in `tool` mode the line never reaches the
    prompt text, and playing the position out again later answers with whatever the code does
    then, which is a different question from what the model was shown. Every metric over
    verification behaviour is derived from here.

    Calls and responses arrive in separate turns, so they are matched by name in call order —
    right even when one tool is called twice, which the checking tools are meant to be. Read
    through getattr throughout: a provider shape that shifts should cost the trace, not the
    run."""
    calls: list[dict[str, object]] = []
    replies: dict[str, list[object]] = {}
    turns = history or []
    for turn in turns:
        for part in getattr(turn, "parts", None) or []:
            call = getattr(part, "function_call", None)
            if call is not None:
                calls.append({"name": call.name, "args": dict(call.args or {})})
            reply = getattr(part, "function_response", None)
            if reply is not None:
                replies.setdefault(str(reply.name), []).append(reply.response)
    for call in calls:
        queue = replies.get(str(call["name"]))
        if queue:
            got = queue.pop(0)
            # The SDK wraps a plain return as {"result": value} and a *raised* one as
            # {"error": str(e)} (`_extra_utils`), carrying on either way. Both are unwrapped:
            # without the second case a tool fault is stored as a raw dict and reads as an
            # ordinary answer, while the model was handed a Python error string.
            if isinstance(got, dict) and set(got) == {"result"}:
                got = got["result"]
            elif isinstance(got, dict) and set(got) == {"error"}:
                got, call["failed"] = got["error"], True
            call["response"] = got
    return calls


def gemini_generation(response: object) -> Generation:
    """Extract text + metadata from a Gemini response (sync or batch inlined)."""
    return {"text": _gemini_text(response), "meta": _gemini_meta(response)}


def _gemini_text(response: object) -> str:
    """Concatenate only the visible answer parts (thought parts excluded)."""
    answer, _ = _split_parts(response)
    return answer


def _gemini_meta(response: object) -> dict[str, object]:
    """Everything the API exposes beyond the answer text: usage, thoughts, provenance."""
    _, thoughts = _split_parts(response)
    meta: dict[str, object] = {"thought_summary": thoughts}

    usage = getattr(response, "usage_metadata", None)
    if usage is not None:
        meta["input_tokens"] = getattr(usage, "prompt_token_count", None)
        meta["thinking_tokens"] = getattr(usage, "thoughts_token_count", None) or 0
        meta["output_tokens"] = getattr(usage, "candidates_token_count", None) or 0
        meta["cached_tokens"] = getattr(usage, "cached_content_token_count", None) or 0
        meta["total_tokens"] = getattr(usage, "total_token_count", None)

    meta["model_version"] = getattr(response, "model_version", None)
    meta["response_id"] = getattr(response, "response_id", None)
    candidates = getattr(response, "candidates", None) or []
    if candidates:
        finish = getattr(candidates[0], "finish_reason", None)
        meta["finish_reason"] = str(finish) if finish is not None else None
    return meta


def _split_parts(response: object) -> tuple[str, str]:
    """Split a Gemini response into (visible answer, thought summary) text."""
    answer: list[str] = []
    thoughts: list[str] = []
    candidates = getattr(response, "candidates", None) or []
    for cand in candidates:
        content = getattr(cand, "content", None)
        for part in getattr(content, "parts", None) or []:
            text = getattr(part, "text", None)
            if not text:
                continue
            (thoughts if getattr(part, "thought", False) else answer).append(text)
    return "".join(answer), "".join(thoughts)


def load_engine(
    alias: str,
    thinking_level: "ThinkingLevel | None" = None,
    thinking_budget: int | None = None,
) -> Engine:
    """Instantiate the engine for a registered model alias (see config.MODELS).

    `thinking_level` and `thinking_budget` both override the alias's thinking for this one
    engine — a per-run knob rather than a property of the model, so they live here and not in
    the spec. They are alternatives, never both: the API rejects the pair outright (400, "You
    can only set only one of thinking budget and thinking level").

    The two are different shapes of control. A level is a *depth* setting and still scales
    with how hard the task is — measured, `low` sat at 314-1569 thinking tokens across repeats
    of one position and at 5201 on a hard arithmetic proof. A budget is a ceiling in tokens,
    which is what you want when the thing being bounded is cost or latency rather than effort.
    """
    if alias not in config.MODELS:
        raise ValueError(
            f"{alias!r} is not a registered model alias; "
            f"choose from {sorted(config.MODELS)}"
        )
    if thinking_level is not None and thinking_budget is not None:
        raise ValueError("set a thinking level or a thinking budget, not both")
    spec = config.MODELS[alias]
    if spec["provider"] == "mlx":
        if thinking_level is not None or thinking_budget is not None:
            raise ValueError(f"{alias!r} is a local model and has no thinking dial")
        return MLXEngine(
            spec["model_id"], spec.get("max_output_tokens", config.MAX_TOKENS)
        )
    if (thinking_level is not None or thinking_budget is not None) and (
            spec.get("thinking_budget", -1) is None):
        # The spec marks a model that rejects the budget field; those reject the level too
        # (400 "Thinking level is not supported for this model"), so fail here with a reason
        # rather than at the API with a stack trace.
        raise ValueError(f"{alias!r} has no thinking dial to set")
    budget = (thinking_budget if thinking_budget is not None
              else spec.get("thinking_budget", THINKING_CONFIG["thinking_budget"]))
    return GeminiEngine(
        spec["model_id"],
        budget,
        spec.get("max_output_tokens"),
        thinking_level,
    )
