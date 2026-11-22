"""Model loading and generation (GPU) for the mapping task (maprun.py).

load_for_inference loads a base model or a trained adapter, and generate_from_messages writes the
answer to one chat (greedy decoding). An adapter keeps the prompt version of its training in
bioparser_ft.json, and check_prompt_version stops if the code has another version.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .chat import render_prompt, text_tokenizer
from .maptask import MAPPING_PROMPT_VERSION

log = logging.getLogger(__name__)


@dataclass
class Generation:
    text: str
    complete: bool  # ended with EOS; False = cut by the token budget
    prompt_tokens: int
    new_tokens: int
    seconds: float


def read_training_metadata(model_path: str | Path) -> dict[str, Any] | None:
    """Return the bioparser_ft.json of train.save_artifacts, or None if the folder has no such file."""
    meta_path = Path(model_path) / "bioparser_ft.json"
    if not meta_path.is_file():  # For example, a Hub id
        return None
    meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
    return meta


def check_prompt_version(model_path: str | Path) -> None:
    """Stop if the model was trained with another MAPPING_PROMPT_VERSION.

    With a different version, the model gets a prompt that it did not learn. Then the output is
    worse, but no error occurs. train.save_artifacts writes the version to bioparser_ft.json.
    """
    meta = read_training_metadata(model_path)
    if meta is None:
        log.warning(
            "Cannot examine the prompt version: %s does not exist", Path(model_path) / "bioparser_ft.json"
        )
        return
    trained = meta.get("prompt_version")
    if trained != MAPPING_PROMPT_VERSION:
        raise ValueError(
            f"{model_path} was trained with prompt_version {trained!r}, but the code uses "
            f"{MAPPING_PROMPT_VERSION!r}. Train the model again, or use the code of its version."
        )


def base_model_of_adapter(model_path: str | Path) -> tuple[str, str] | None:
    """Return (base model name, commit) for a local adapter folder of the training, else None.

    None for a merged model, a Hub id, or an adapter without bioparser_ft.json or without a commit.
    """
    config = Path(model_path) / "adapter_config.json"
    commit = (read_training_metadata(model_path) or {}).get("base_model_commit")
    if not config.is_file() or not commit:
        return None
    name = json.loads(config.read_text(encoding="utf-8")).get("base_model_name_or_path")
    return (str(name), str(commit)) if name else None


def check_base_model(model: Any, model_path: str | Path) -> bool:
    """Warn if the loaded base weights are not the base weights of the training. Return False then.

    For an adapter folder, Unsloth loads the base model by name and ignores `revision` for it, so it
    gets the newest commit on the Hub. If that commit changed after the training, the adapter
    operates on other weights: the output can be worse, but no error occurs. A merged model has
    its own weights, and a local base model has no commit, so the check does nothing for them.
    """
    trained = (read_training_metadata(model_path) or {}).get("base_model_commit")
    loaded = getattr(getattr(model, "config", None), "_commit_hash", None)
    if trained and loaded and trained != loaded:
        log.warning(
            "The base model commit %s is not the commit of the training (%s). Use the merged model of "
            "bioparser-train --merge-16bit, or train the adapter again on this commit.",
            loaded,
            trained,
        )
        return False
    return True


def use_memory_efficient_attention() -> bool:
    """On a GPU without FlashAttention, make the attention memory linear in the sequence length.

    The full-attention layers of Qwen3.5 have 8 query heads and 2 key/value heads. transformers then
    calls scaled_dot_product_attention with enable_gqa=True. For this call, PyTorch can only use the
    FlashAttention kernel or the math kernel. A GPU with compute capability below 8.0 (RTX 20xx, T4)
    has no FlashAttention, so the math kernel keeps the full attention matrix in memory. This is
    1.6 GiB for one layer at 8,192 tokens in float32: it stopped a training on a GPU with 6 GB. If
    transformers copies the key/value heads first, PyTorch uses the memory-efficient kernel. It needs
    0.6 GiB at 8,192 tokens and 2.4 GiB at 32,768 tokens, with the backward pass. The result is the
    same.
    Returns True if the function made the change.
    """
    import torch
    from transformers.integrations import sdpa_attention

    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] >= 8:
        return False
    sdpa_attention.use_gqa_in_sdpa = lambda *args, **kwargs: False
    return True


def load_for_inference(model_path: str | Path, *, max_seq_length: int = 32768) -> tuple[Any, Any]:
    """Load the base model and the adapter as they were trained: 16-bit LoRA, or 4-bit for an adapter
    of a QLoRA training (load_in_4bit in bioparser_ft.json). With other weights than in the training,
    the adapter works on other weights."""
    check_prompt_version(model_path)  # A fast check before the slow model load
    from unsloth import FastLanguageModel  # Before transformers, so that the changes of Unsloth apply

    four_bit = bool(((read_training_metadata(model_path) or {}).get("config") or {}).get("load_in_4bit"))
    base = base_model_of_adapter(model_path)
    if base is not None:
        # Unsloth loads the base model of an adapter by name and ignores `revision`, so it gets the
        # newest commit on the Hub (and fails offline, where only the commit of the training is in
        # the cache). Load the base model of the training, then add the adapter.
        from peft import PeftModel

        model, processor = FastLanguageModel.from_pretrained(
            model_name=base[0],
            revision=base[1],
            max_seq_length=max_seq_length,
            load_in_4bit=four_bit,
            use_exact_model_name=four_bit,  # The pinned weights, as in train.load_model
        )
        model = PeftModel.from_pretrained(model, str(model_path))
    else:
        model, processor = FastLanguageModel.from_pretrained(
            model_name=str(model_path),
            max_seq_length=max_seq_length,
            load_in_4bit=four_bit,
            use_exact_model_name=four_bit,
        )
    use_memory_efficient_attention()
    check_base_model(model, model_path)
    FastLanguageModel.for_inference(model)
    return model, processor


def _stop_token_ids(tok: Any) -> list[int]:
    ids = {tok.eos_token_id}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end != getattr(tok, "unk_token_id", None):
        ids.add(im_end)
    return sorted(i for i in ids if i is not None)


def generate_from_messages(
    model: Any,
    processor: Any,
    messages: Sequence[dict[str, str]],
    *,
    max_new_tokens: int = 8192,
    max_seq_length: int | None = None,
) -> Generation:
    """The answer to the messages, with greedy decoding (the same output each time).

    The generation stops at EOS or at the token budget (then complete is False). An assistant
    message before the last user message stays in the prompt (render_prompt).
    """
    import torch

    tok = text_tokenizer(processor)
    prompt = render_prompt(processor, messages)
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    n_prompt = int(enc["input_ids"].shape[1])
    budget = max_new_tokens if max_seq_length is None else min(max_new_tokens, max_seq_length - n_prompt)
    if budget <= 0:
        return Generation("", False, n_prompt, 0, 0.0)
    stop = _stop_token_ids(tok)
    start = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(
            **enc,
            max_new_tokens=budget,
            do_sample=False,
            use_cache=True,
            eos_token_id=stop,
            pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else stop[0],
        )
    new = out[0, n_prompt:].tolist()
    return Generation(
        text=tok.decode(new, skip_special_tokens=True),
        complete=bool(new) and new[-1] in stop,
        prompt_tokens=n_prompt,
        new_tokens=len(new),
        seconds=time.perf_counter() - start,
    )
