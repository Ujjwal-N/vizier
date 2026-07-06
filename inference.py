"""MLX-LM model loading and single-prompt generation."""

from collections.abc import Callable

import mlx.nn as nn
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler
from mlx_lm.tokenizer_utils import TokenizerWrapper

import config


def load_model() -> tuple[nn.Module, TokenizerWrapper, Callable]:
    """Load the model, tokenizer, and sampler once for reuse across positions."""
    model, tokenizer, *_ = load(config.MODEL)
    sampler = make_sampler(temp=config.TEMP, top_p=config.TOP_P)
    return model, tokenizer, sampler


def run(
    model: nn.Module,
    tokenizer: TokenizerWrapper,
    sampler: Callable,
    messages: list[dict],
) -> str:
    """Apply the chat template and generate, returning the model's text output."""
    prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
    return generate(
        model,
        tokenizer,
        prompt=prompt,
        max_tokens=config.MAX_TOKENS,
        sampler=sampler,
        verbose=False,
    )
