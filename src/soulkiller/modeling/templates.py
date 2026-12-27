from typing import Dict, List, Tuple


def format_chat_for_model(
    tokenizer,
    messages: List[Dict],
    model_name: str = "",
    add_generation_prompt: bool = False,
) -> str:
    """
    Applies the model's native chat template across Qwen3, Qwen2.5, and Gemma 3.
    - Disables Qwen3 `<think>` blocks (`enable_thinking=False`) for natural human texting.
    - Folds `system` header into the first `user` turn for Gemma 3 templates.
    """
    is_gemma3 = "gemma-3" in model_name.lower()
    is_qwen3 = "qwen3" in model_name.lower()

    msgs = [dict(m) for m in messages]
    if is_gemma3 and msgs and msgs[0]["role"] == "system":
        sys_text = msgs[0]["content"]
        msgs = msgs[1:]
        if msgs and msgs[0]["role"] == "user":
            msgs[0] = {"role": "user", "content": f"{sys_text}\n\n{msgs[0]['content']}"}

    kwargs = dict(tokenize=False, add_generation_prompt=add_generation_prompt)
    if is_qwen3:
        try:
            return tokenizer.apply_chat_template(msgs, enable_thinking=False, **kwargs)
        except TypeError:
            pass
    return tokenizer.apply_chat_template(msgs, **kwargs)


def detect_response_delimiters(sample_formatted_text: str) -> Tuple[str, str]:
    """Detects exact instruction/response markers for `train_on_responses_only`."""
    if "<start_of_turn>model" in sample_formatted_text:
        return "<start_of_turn>user\n", "<start_of_turn>model\n"
    if "<|im_start|>assistant" in sample_formatted_text:
        return "<|im_start|>user\n", "<|im_start|>assistant\n"
    raise RuntimeError(
        f"Unrecognized chat template delimiters in formatted sample:\n{sample_formatted_text[:300]}"
    )
