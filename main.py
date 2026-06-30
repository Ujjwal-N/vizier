from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

MODEL = "mlx-community/gemma-4-e2b-it-qat-OptiQ-4bit"


def main() -> None:
    model, tokenizer, *_ = load(MODEL)

    messages = [{"role": "user", "content": "Write a haiku about Apple Silicon."}]
    prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True)

    sampler = make_sampler(temp=0.7, top_p=0.95)
    generate(
        model,
        tokenizer,
        prompt=prompt,
        max_tokens=512,
        sampler=sampler,
        verbose=True,
    )


if __name__ == "__main__":
    main()
