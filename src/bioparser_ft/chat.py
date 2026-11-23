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
    return render_prompt(processing_class, messages) + messages[-1]["content"] + eos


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
    problems = []
    if RESPONSE_PART not in text:
        problems.append("no '<|im_start|>assistant' header: not a ChatML template?")
    for m in messages:
        if m["role"] != "assistant" and m["content"][:200] not in text:
            problems.append(f"{m['role']} message not found verbatim in the prompt")
    return problems


def check_label_masking(dataset: Any, processing_class: Any, n: int = 3) -> list[str]:
    """After train_on_responses_only: the trained part must be the target only.

    The target is records of the block model in the keyed format (taxon=...) or the JSON format
    ("taxon": ...), the list of step 1 of two steps (taxon=...), NO_RECORDS, or a table mapping of
    the mapping task (maptask.py: a JSON object with "table").
    """
    from .maptask import SYSTEM_PROMPT as MAPPING_PROMPT
    from .schema import NO_RECORDS, OUTPUT_KEYS, SYSTEM_PROMPT, TRAITS_PROMPT

    tok = text_tokenizer(processing_class)
    problems = []
    fully_masked = sum(all(t == -100 for t in ex["labels"]) for ex in dataset)
    if fully_masked:
        problems.append(f"{fully_masked} examples have no trained tokens (marker not found?)")
    for i in range(min(n, len(dataset))):
        decoded = tok.decode([t for t in dataset[i]["labels"] if t != -100])
        keys = OUTPUT_KEYS.values()
        has_records = any(f"{k}=" in decoded or f'"{k}":' in decoded for k in keys) or '"table":' in decoded
        if not has_records and NO_RECORDS not in decoded:
            problems.append(f"example {i}: the trained part has no records and no table mapping")
        prompts = (SYSTEM_PROMPT, TRAITS_PROMPT, MAPPING_PROMPT)
        if any(p[:60] in decoded for p in prompts) or "<article" in decoded or "\nr0 | " in decoded:
            problems.append(f"example {i}: the prompt tokens are trained")
    return problems
