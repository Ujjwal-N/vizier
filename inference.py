"""Model loading and single-prompt generation across local (MLX) and API providers.

Each engine turns a list of chat messages into a `Generation` (the visible text plus
whatever usage/metadata the provider exposes); the rest of the harness (prompt
building, XML parsing, legality checks) is provider-agnostic.
"""

import os
from typing import TYPE_CHECKING, Protocol, TypedDict

import config

if TYPE_CHECKING:
    from google import genai


class Generation(TypedDict):
    # The visible completion text (thinking excluded) that the parser consumes.
    text: str
    # Provider-reported extras: token usage, thought summary, finish reason, etc.
    # Shape varies by provider; persisted verbatim so no API detail is discarded.
    meta: dict[str, object]


class Engine(Protocol):
    """A loaded model that turns chat messages into a `Generation`."""

    model_id: str
    provider: str
    gen_config: dict[str, object]

    def generate(self, messages: list[dict]) -> Generation: ...


class MLXEngine:
    """Local mlx-lm inference on Apple Silicon."""

    provider = "mlx"

    def __init__(self, model_id: str) -> None:
        from mlx_lm import load
        from mlx_lm.sample_utils import make_sampler

        self.model_id = model_id
        self._model, self._tokenizer, *_ = load(model_id)
        self._sampler = make_sampler(temp=config.TEMP, top_p=config.TOP_P)
        self.gen_config: dict[str, object] = {
            "max_tokens": config.MAX_TOKENS,
            "temp": config.TEMP,
            "top_p": config.TOP_P,
        }

    def generate(self, messages: list[dict]) -> Generation:
        from mlx_lm import generate

        prompt = self._tokenizer.apply_chat_template(
            messages, add_generation_prompt=True
        )
        text = generate(
            self._model,
            self._tokenizer,
            prompt=prompt,
            max_tokens=config.MAX_TOKENS,
            sampler=self._sampler,
            verbose=False,
        )
        # No hidden thinking for the local model — its chain-of-thought is in `text`.
        # Token counts are recomputed from the tokenizer (mlx-lm's generate() returns
        # only text), so they are exact for input and a faithful re-encode for output.
        # TokenizerWrapper delegates encode() dynamically via __getattr__, which the
        # type checker can't follow — hence the ignore.
        out_ids = self._tokenizer.encode(text)  # pyright: ignore[reportCallIssue]
        meta: dict[str, object] = {
            "input_tokens": len(prompt),
            "output_tokens": len(out_ids),
        }
        return {"text": text, "meta": meta}


class _ThinkingConfig(TypedDict):
    thinking_budget: int
    include_thoughts: bool


# Thinking config attached to every gemini request: thinking_budget=-1 is the dynamic
# budget (the model thinks as much as it needs, never capped) and include_thoughts
# surfaces the thought summary. Single-sourced so the sync and batch paths can't drift.
THINKING_CONFIG: _ThinkingConfig = {"thinking_budget": -1, "include_thoughts": True}


def gemini_client() -> "genai.Client":
    """An authenticated google-genai client configured with our request timeout."""
    if not os.environ.get("GEMINI_API_KEY"):
        raise SystemExit(
            "GEMINI_API_KEY is not set; export it to run a gemini model "
            "(create a key at https://aistudio.google.com/apikey)"
        )
    from google import genai
    from google.genai import types

    return genai.Client(
        http_options=types.HttpOptions(timeout=config.REQUEST_TIMEOUT_MS)
    )


class GeminiEngine:
    """Google Gen AI API via the google-genai SDK (needs GEMINI_API_KEY in the env).

    Every gemini model we run is a reasoning model, so its hidden chain-of-thought is
    always requested (and its token usage/summary captured). Generation is left uncapped
    because a token cap can be spent entirely on hidden reasoning, starving the answer.
    """

    provider = "gemini"

    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        self._client = gemini_client()
        self.gen_config: dict[str, object] = {
            "max_tokens": None,
            "temp": config.TEMP,
            "top_p": config.TOP_P,
        }

    def generate(self, messages: list[dict]) -> Generation:
        from google.genai import types

        contents = "\n\n".join(m["content"] for m in messages)
        response = self._client.models.generate_content(
            model=self.model_id,
            contents=contents,
            config=types.GenerateContentConfig(
                temperature=config.TEMP,
                top_p=config.TOP_P,
                max_output_tokens=None,
                thinking_config=types.ThinkingConfig(**THINKING_CONFIG),
            ),
        )
        return {"text": _gemini_text(response), "meta": _gemini_meta(response)}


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


def load_engine(alias: str) -> Engine:
    """Instantiate the engine for a registered model alias (see config.MODELS)."""
    if alias not in config.MODELS:
        raise ValueError(
            f"{alias!r} is not a registered model alias; "
            f"choose from {sorted(config.MODELS)}"
        )
    spec = config.MODELS[alias]
    if spec["provider"] == "mlx":
        return MLXEngine(spec["model_id"])
    return GeminiEngine(spec["model_id"])
