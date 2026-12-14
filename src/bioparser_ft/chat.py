"""The chat text of the model for the training and the inference (no torch).

The training text and the inference prompt must come from the same function. If they do not, the
model learns one format and gets another one. The functions need only a tokenizer or a processor
object, so the tests can use a stub.

The format is Qwen ChatML without thinking (the same prefix as the Qwen3.5 code of Unsloth)::

    <|im_start|>system\n{maptask.SYSTEM_PROMPT}<|im_end|>\n
    <|im_start|>user\n{the table message}<|im_end|>\n
    <|im_start|>assistant\n<think>\n\n</think>\n\n{the JSON mapping}<|im_end|>
                             '-- the prompt ends here --'  '-- the trained part --'
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .schema import neutralize_special_tokens

NO_THINK_PREFIX = "<think>\n\n</think>\n\n"
OPEN_THINK = "<think>\n"
INSTRUCTION_PART = "<|im_start|>user\n"  # The markers for train_on_responses_only of Unsloth
RESPONSE_PART = "<|im_start|>assistant\n"

Message = Mapping[str, str]


def text_tokenizer(processing_class: Any) -> Any:
    """The text tokenizer of a processor. For Qwen3.5, Unsloth gives a multimodal processor
    (Qwen3VLProcessor), because the checkpoint is Qwen3_5ForConditionalGeneration. Its text
    functions (eos_token, decode, the call on text) are on its ``.tokenizer``."""
    return getattr(processing_class, "tokenizer", processing_class)


def render_prompt(processing_class: Any, messages: Sequence[Message]) -> str:
    """The messages before the answer, and the assistant prefix without thinking, as one text.

    A last assistant message (the target of a training example) is not in the text. An earlier
    assistant message is: the answer of an example, or the first answer before a retry.
    """
    prompt_messages = [dict(m) for m in messages]
    if prompt_messages and prompt_messages[-1]["role"] == "assistant":
        prompt_messages.pop()
    for m in prompt_messages:
        if isinstance(m.get("content"), str):
            m["content"] = neutralize_special_tokens(m["content"])
    errors: list[str] = []
    text: str | None = None
    for owner in (text_tokenizer(processing_class), processing_class):
        if not getattr(owner, "chat_template", None):
            continue
        try:
            out = owner.apply_chat_template(
                prompt_messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            text = out[0] if isinstance(out, list) else out
            break
        except Exception as exc:  # Try the next owner. The error shows all the failures.
            errors.append(f"{type(owner).__name__}: {exc!r}")
    if text is None:
        raise RuntimeError(f"no usable chat template on {type(processing_class).__name__}: {errors}")
    # Some template versions ignore enable_thinking=False and open a thinking block. Others write
    # no thinking block. The text always gets the empty block.
    if text.endswith(OPEN_THINK):
        text = text[: -len(OPEN_THINK)]
    if not text.endswith(NO_THINK_PREFIX):
        text += NO_THINK_PREFIX
    return text


def render_training_text(processing_class: Any, messages: Sequence[Message]) -> str:
    """The prompt, the target and EOS. The text ends with EOS, so TRL does not add a second EOS."""
    if messages[-1]["role"] != "assistant":
        raise ValueError("training messages must end with the assistant turn")
    eos: str = text_tokenizer(processing_class).eos_token
    target = neutralize_special_tokens(messages[-1]["content"])
    return render_prompt(processing_class, messages) + target + eos


def count_tokens(processing_class: Any, texts: Sequence[str]) -> list[int]:
    if not texts:  # The tokenizer raises IndexError for an empty batch, for example an empty val split
        return []
    tok = text_tokenizer(processing_class)
    return [len(ids) for ids in tok(list(texts), add_special_tokens=False)["input_ids"]]


def prepare_training_texts(
    processing_class: Any, rows: Sequence[Mapping[str, Any]], max_seq_length: int
) -> tuple[list[dict[str, Any]], list[tuple[str, int]]]:
    """The training texts of the dataset rows. A text longer than max_seq_length is dropped, not
    cut: a cut removes the end of the text, that is the target.

    Returns (the kept rows with id, text and n_tokens; the dropped rows as (id, n_tokens)).
    """
    texts = [render_training_text(processing_class, r["messages"]) for r in rows]
    lengths = count_tokens(processing_class, texts)
    kept, dropped = [], []
    for row, text, n in zip(rows, texts, lengths, strict=True):
        if n <= max_seq_length:
            kept.append({"id": row["id"], "text": text, "n_tokens": n})
        else:
            dropped.append((row["id"], n))
    return kept, dropped


def check_prompt(processing_class: Any, messages: Sequence[Message]) -> list[str]:
    """The problems of the prompt text, for a person to read. An empty list: no problem."""
    text = render_prompt(processing_class, messages)
    prompt_messages = (
        list(messages[:-1]) if messages and messages[-1]["role"] == "assistant" else list(messages)
    )
    expected_responses = 1 + sum(m["role"] == "assistant" for m in prompt_messages)
    problems = []
    response_count = text.count(RESPONSE_PART)
    if response_count == 0:
        problems.append("no '<|im_start|>assistant' header: not a ChatML template?")
    elif response_count != expected_responses:
        problems.append(
            f"expected exactly {expected_responses} {RESPONSE_PART!r} header(s) in prompt, "
            f"found {response_count} (injection?)"
        )
    for m in prompt_messages:
        if m["role"] != "assistant":
            expected_prefix = neutralize_special_tokens(m["content"])[:200]
            if expected_prefix not in text:
                problems.append(f"{m['role']} message not found verbatim in the prompt")
    return problems


def check_label_masking(
    dataset: Any, processing_class: Any, n: int | None = None, *, packed: bool = False
) -> list[str]:
    """After train_on_responses_only: the trained part must be the target only.

    Validates label-start positions and prompt non-leakage across ALL examples in `dataset` (or at
    least the first `n` for detailed format checks if `n` is given, while still checking every row
    for prompt injection / split unmasked regions / leakage).
    """
    from .maptask import SYSTEM_PROMPT as MAPPING_PROMPT
    from .schema import NO_RECORDS, OUTPUT_KEYS, SYSTEM_PROMPT, TRAITS_PROMPT

    tok = text_tokenizer(processing_class)
    problems = []
    fully_masked = 0
    prompts = (SYSTEM_PROMPT, TRAITS_PROMPT, MAPPING_PROMPT)
    keys = tuple(OUTPUT_KEYS.values())
    check_limit = len(dataset) if n is None else min(n, len(dataset))
    for i, ex in enumerate(dataset):
        labels = ex["labels"]
        unmasked_positions = [pos for pos, t in enumerate(labels) if t != -100]
        if not unmasked_positions:
            fully_masked += 1
            continue
        first_pos, last_pos = unmasked_positions[0], unmasked_positions[-1]
        if first_pos == 0:
            problems.append(f"example {i}: label training starts at token 0 (missing prompt mask)")
        if not packed and last_pos - first_pos + 1 != len(unmasked_positions):
            problems.append(f"example {i}: multiple disjoint unmasked label spans (injected turn boundary?)")
        decoded = tok.decode([labels[pos] for pos in unmasked_positions])
        if (
            any(p[:60] in decoded for p in prompts)
            or "<article" in decoded
            or "\nr0 | " in decoded
            or RESPONSE_PART in decoded
            or INSTRUCTION_PART in decoded
        ):
            problems.append(f"example {i}: the prompt tokens are trained")
        if i < check_limit:
            has_records = (
                any(f"{k}=" in decoded or f'"{k}":' in decoded for k in keys) or '"table":' in decoded
            )
            if not has_records and NO_RECORDS not in decoded:
                problems.append(f"example {i}: the trained part has no records and no table mapping")
    if fully_masked:
        problems.insert(0, f"{fully_masked} examples have no trained tokens (marker not found?)")
    return problems
