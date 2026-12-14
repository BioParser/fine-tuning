"""Model loading and generation (GPU) for the mapping task (maprun.py).

load_for_inference loads a base model or a trained adapter, and generate_from_messages writes the
answer to one chat (greedy decoding). An adapter keeps the prompt version of its training in
bioparser_ft.json, and check_prompt_version stops if the code has another version.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import logging
import os
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .blocks import DEFAULT_BLOCK_CHARS
from .chat import render_prompt, text_tokenizer
from .evaluate import aggregate, format_summary, gold_tsv, score_output
from .maptask import MAPPING_PROMPT_VERSION
from .schema import (
    DEFAULT_FORMAT,
    DEFAULT_PROMPT,
    PROMPT_VERSION,
    TRAITS_PROMPT,
    article_blocks,
    block_messages,
    sanitize_untrusted_text,
)

log = logging.getLogger(__name__)


@dataclass
class Generation:
    text: str
    complete: bool  # ended with EOS; False = cut by the token budget
    prompt_tokens: int
    new_tokens: int
    seconds: float
    p_no: float | None = None  # P("no") of the first token, with a decision threshold (decision.py)


def decision_threshold_of(model_path: str | Path, option: str = "auto") -> float | None:
    """The decision threshold for an adapter: "auto" is the threshold of bioparser-calibrate in its
    bioparser_ft.json (None if it has none), "none" is None (the most probable first token), else the
    number."""
    if option == "none":
        return None
    if option == "auto":
        decision = (read_training_metadata(model_path) or {}).get("decision") or {}
        threshold = decision.get("threshold")
        return float(threshold) if threshold is not None else None
    return float(option)


def read_training_metadata(model_path: str | Path) -> dict[str, Any] | None:
    """Return the bioparser_ft.json of train.save_artifacts, or None if the folder has no such file."""
    meta_path = Path(model_path) / "bioparser_ft.json"
    if not meta_path.is_file():  # For example, a Hub id
        return None
    meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
    return meta


def check_prompt_version(model_path: str | Path, expected: str = MAPPING_PROMPT_VERSION) -> None:
    """Stop if the model was trained with another prompt version than expected (the mapping task:
    maptask.MAPPING_PROMPT_VERSION; the block model: schema.PROMPT_VERSION).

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
    if trained != expected:
        raise ValueError(
            f"{model_path} was trained with prompt_version {trained!r}, but the code uses "
            f"{expected!r}. Train the model again, or use the code of its version."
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


def loads_in_4bit(model_path: str | Path) -> bool:
    """True for the adapter of a QLoRA training (load_in_4bit in its bioparser_ft.json): its base model
    loads in 4 bits, as in the training. Merged weights (no adapter_config.json) load in 16 bits."""
    if not (Path(model_path) / "adapter_config.json").is_file():
        return False
    return bool(((read_training_metadata(model_path) or {}).get("config") or {}).get("load_in_4bit"))


def load_for_inference(
    model_path: str | Path, *, max_seq_length: int = 32768, prompt_version: str = MAPPING_PROMPT_VERSION
) -> tuple[Any, Any]:
    """Load the base model and the adapter as they were trained: 16-bit LoRA, or 4-bit for an adapter
    of a QLoRA training (load_in_4bit in bioparser_ft.json). With other weights than in the training,
    the adapter works on other weights."""
    check_prompt_version(model_path, prompt_version)  # A fast check before the slow model load
    from unsloth import FastLanguageModel  # Before transformers, so that the changes of Unsloth apply

    four_bit = loads_in_4bit(model_path)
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
        adapter_path = Path(model_path)
        if (adapter_path / "tokenizer_config.json").is_file() or (
            adapter_path / "chat_template.jinja"
        ).is_file():
            from transformers import AutoProcessor, AutoTokenizer

            try:
                processor = AutoProcessor.from_pretrained(str(adapter_path))
            except Exception:
                processor = AutoTokenizer.from_pretrained(str(adapter_path))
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


# A loop of the model repeats a few lines again and again (measured: 429 lines with 10 different
# lines). A table of the labels gives a new value on almost each line, and the builder removes the
# repeated rows. The generation stops when the last LOOP_WINDOW lines have LOOP_MAX_DISTINCT
# different lines or less.
LOOP_WINDOW = 40


LOOP_MAX_DISTINCT = 10


_LOOP_CHECK_EVERY = 64  # tokens


def is_looping(text: str, window: int = LOOP_WINDOW, max_distinct: int = LOOP_MAX_DISTINCT) -> bool:
    """True if the last `window` full lines of the text have `max_distinct` different lines or less."""
    lines = [ln for ln in text.split("\n")[:-1] if ln.strip()]  # The last line can be partial
    return len(lines) >= window and len(set(lines[-window:])) <= max_distinct


class _LoopStop:
    """A transformers stopping criterion: stop when is_looping() is True for the generated text.

    Decodes newly generated tokens incrementally in O(N) total time instead of re-decoding from
    token 0 on every check (which is O(N^2) on long outputs).
    """

    def __init__(self, tok: Any, n_prompt: int) -> None:
        from collections import Counter, deque

        self.tok = tok
        self.n_prompt = n_prompt
        self.calls = 0
        self.stopped = False
        self._pos = n_prompt
        self._tail = ""
        self._window: deque[str] = deque()
        self._counts: Counter[str] = Counter()

    def _consume(self, token_ids: list[int]) -> None:
        if not token_ids:
            return
        chunk = self.tok.decode(token_ids, skip_special_tokens=True)
        # If the slice ends mid-UTF-8 multibyte sequence, defer trailing 1..3 tokens to the next check.
        deferred = 0
        while chunk.endswith("\ufffd") and deferred < 3 and len(token_ids) - deferred > 1:
            deferred += 1
            chunk = self.tok.decode(token_ids[:-deferred], skip_special_tokens=True)
        self._pos += len(token_ids) - deferred
        if not chunk:
            return
        combined = self._tail + chunk
        parts = combined.split("\n")
        self._tail = parts[-1]
        for line in parts[:-1]:
            if not line.strip():
                continue
            self._window.append(line)
            self._counts[line] += 1
            if len(self._window) > LOOP_WINDOW:
                old = self._window.popleft()
                self._counts[old] -= 1
                if self._counts[old] == 0:
                    del self._counts[old]
            if len(self._window) == LOOP_WINDOW and len(self._counts) <= LOOP_MAX_DISTINCT:
                self.stopped = True

    def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> Any:
        import torch

        self.calls += 1
        if not self.stopped and self.calls % _LOOP_CHECK_EVERY == 0:
            total = int(input_ids.shape[1])
            if total > self._pos:
                self._consume(input_ids[0, self._pos : total].tolist())
        return torch.full((input_ids.shape[0],), self.stopped, dtype=torch.bool, device=input_ids.device)


def generate_from_messages(
    model: Any,
    processor: Any,
    messages: Sequence[dict[str, str]],
    *,
    max_new_tokens: int = 8192,
    max_seq_length: int | None = None,
    streamer: Any = None,
    inference_mode: bool = True,
    decision_threshold: float | None = None,
) -> Generation:
    """The answer to the messages, with greedy decoding (the same output each time).

    The generation stops at EOS, at the token budget, or at a loop (is_looping). Then complete is
    False, and the parser drops the last line, which can be incomplete. An assistant message before
    the last user message stays in the prompt (render_prompt).

    inference_mode=False uses torch.no_grad() in place of torch.inference_mode(). Use it during
    training: a tensor that inference mode makes, for example a longer rotary cache, cannot go
    into autograd in the next training step.

    decision_threshold: the first token is "no" (NO_RECORDS) only if P("no") is above it, else the
    model may not write "no" (decision.DecisionProcessor; bioparser-calibrate gives the threshold).
    """
    import torch
    from transformers import LogitsProcessorList, StoppingCriteriaList

    from .decision import DecisionProcessor, no_token_id

    tok = text_tokenizer(processor)
    prompt = render_prompt(processor, messages)
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    n_prompt = int(enc["input_ids"].shape[1])
    budget = max_new_tokens if max_seq_length is None else min(max_new_tokens, max_seq_length - n_prompt)
    if budget <= 0:
        return Generation("", False, n_prompt, 0, 0.0)
    stop = _stop_token_ids(tok)
    loop_stop = _LoopStop(tok, n_prompt)
    decision = (
        DecisionProcessor(no_token_id(tok), decision_threshold, n_prompt)
        if decision_threshold is not None
        else None
    )
    start = time.perf_counter()
    with torch.inference_mode() if inference_mode else torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=budget,
            do_sample=False,
            use_cache=True,
            eos_token_id=stop,
            pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else stop[0],
            streamer=streamer,
            stopping_criteria=StoppingCriteriaList([loop_stop]),
            logits_processor=LogitsProcessorList([decision]) if decision is not None else None,
        )
    new = out[0, n_prompt:].tolist()
    if loop_stop.stopped:
        log.warning("the generation repeated a few lines (a loop): stopped after %d tokens", len(new))
    return Generation(
        text=tok.decode(new, skip_special_tokens=True),
        complete=bool(new) and new[-1] in stop,
        prompt_tokens=n_prompt,
        new_tokens=len(new),
        seconds=time.perf_counter() - start,
        p_no=decision.p_no if decision is not None else None,
    )


# The block model (bioparser-predict): the records of each block of an article.


def prompt_settings(model_path: str | Path) -> dict[str, Any]:
    """Return the keyword arguments of generate_article: prompt, block_chars, two_step, output_format,
    glossary, table_form.

    The model must get the prompt, the blocks and the steps that it learned (bioparser_ft.json). A
    model folder without the file (for example a Hub id) gets the defaults.
    """
    meta = read_training_metadata(model_path) or {}
    return {
        "prompt": meta.get("prompt", DEFAULT_PROMPT),
        "block_chars": int(meta.get("block_chars") or DEFAULT_BLOCK_CHARS),
        "two_step": bool(meta.get("two_step")),
        "output_format": meta.get("output_format", DEFAULT_FORMAT),
        "glossary": bool(meta.get("glossary")),  # Not in the files of ets-v5 and before
        # tableform.py / doc_header: only when non-default so cache keys of older adapters do not change
        **({"table_form": str(meta["table_form"])} if meta.get("table_form", "html") != "html" else {}),
        **({"doc_header": True} if meta.get("doc_header") else {}),
    }


def generate_article(
    model: Any,
    processor: Any,
    markdown: str,
    *,
    prompt: str = DEFAULT_PROMPT,
    block_chars: int = DEFAULT_BLOCK_CHARS,
    two_step: bool = False,
    output_format: str = DEFAULT_FORMAT,
    glossary: bool = False,
    table_form: str = "html",
    doc_header: bool = False,
    **kwargs: Any,
) -> list[Generation]:
    """Write the records of each block of a parsed article. Use the settings of the training
    (prompt_settings). postprocess.block_outputs_to_ets_records joins the outputs.

    two_step: for each block, first generate the list of taxa and traits, then the records with that
    list after the article. The time of a Generation then includes step 1.
    """
    gens: list[Generation] = []
    for where in article_blocks(
        markdown,
        block_chars=block_chars,
        glossary=glossary,
        table_form=table_form,
        doc_header=doc_header,
    ):
        if two_step:
            # The <traits> placeholder is replaced by the list that the model writes in step 1
            messages = block_messages(**where, prompt=prompt, traits="", output_format=output_format)
            gens.append(generate_two_steps(model, processor, messages, **kwargs))
        else:
            messages = block_messages(**where, prompt=prompt, output_format=output_format)
            gens.append(generate_from_messages(model, processor, messages, **kwargs))
    return gens


def step1_messages(messages: Sequence[dict[str, str]]) -> list[dict[str, str]]:
    """The step-1 messages (the list of taxa and traits) of a step-2 example of two steps."""
    user = next(m["content"] for m in messages if m["role"] == "user")
    marker = "\n<traits>\n"
    if marker not in user:
        raise ValueError("the example has no <traits> list")
    return [
        {"role": "system", "content": TRAITS_PROMPT},
        {"role": "user", "content": user[: user.index(marker)]},
    ]


def generate_two_steps(
    model: Any, processor: Any, messages: Sequence[dict[str, str]], **kwargs: Any
) -> Generation:
    """Two steps for one block: generate the list of taxa and traits, then the records with that list.

    messages are the step-2 messages (their <traits> list is replaced). The result has the text of
    step 2, the time and the new tokens of both steps, and complete is False if one step was cut:
    a cut list gives fewer records.
    """
    step1_kwargs = {k: v for k, v in kwargs.items() if k != "decision_threshold"}  # A list, not records
    step1 = generate_from_messages(model, processor, step1_messages(messages), **step1_kwargs)
    if not step1.complete:
        log.warning("step 1 (the list of traits) hit the token budget; step 2 gets a partial list")
    gen = generate_from_messages(model, processor, with_traits(messages, step1.text), **kwargs)
    return Generation(
        text=gen.text,
        complete=gen.complete and step1.complete,
        prompt_tokens=gen.prompt_tokens,
        new_tokens=gen.new_tokens + step1.new_tokens,
        seconds=gen.seconds + step1.seconds,
        p_no=gen.p_no,
    )


def with_traits(messages: Sequence[dict[str, str]], traits: str) -> list[dict[str, str]]:
    """Replace the <traits> list of a step-2 example of a dataset with the list that the model wrote."""
    out = [dict(m) for m in messages if m["role"] != "assistant"]
    user = out[1]["content"]
    marker = "\n<traits>\n"
    if marker not in user:
        raise ValueError("the example has no <traits> list")
    safe_traits = sanitize_untrusted_text(traits.strip())
    out[1]["content"] = user[: user.index(marker)] + f"{marker}{safe_traits}\n</traits>"
    return out


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="adapter dir (or merged model dir / hub id)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--markdown", type=Path, help="one parsed PDF (.md)")
    src.add_argument("--dataset", type=Path, help="split JSONL from bioparser-build-dataset")
    ap.add_argument("--references", help="verified Harvard citation; overrides the generated one")
    ap.add_argument("--max-new-tokens", type=int, default=8192)
    ap.add_argument("--max-seq-length", type=int, default=32768, help="prompt + output token cap")
    ap.add_argument("--out", type=Path, help="output file (default: stdout for --markdown)")
    ap.add_argument(
        "--decision-threshold",
        default="auto",
        help="the threshold of P(no) for NO_RECORDS: auto (the threshold of bioparser-calibrate in the "
        "adapter, else none), none (the most probable first token), or a number",
    )
    args = ap.parse_args(argv)

    from .postprocess import block_outputs_to_ets_records

    threshold = decision_threshold_of(args.model, args.decision_threshold)
    print(f"decision threshold: {threshold}", file=sys.stderr)
    model, processor = load_for_inference(
        args.model, max_seq_length=args.max_seq_length, prompt_version=PROMPT_VERSION
    )
    kw = {
        "max_new_tokens": args.max_new_tokens,
        "max_seq_length": args.max_seq_length,
        "decision_threshold": threshold,
    }
    if args.markdown:
        gens = generate_article(
            model, processor, args.markdown.read_text(encoding="utf-8"), **prompt_settings(args.model), **kw
        )
        for i, gen in enumerate(gens, start=1):
            print(f"part {i}/{len(gens)}: {gen.new_tokens} tokens in {gen.seconds:.0f}s", file=sys.stderr)
        result = block_outputs_to_ets_records(
            [g.text for g in gens], [g.complete for g in gens], references=args.references
        )
        payload = result.to_json()
        if args.out:
            args.out.write_text(payload, encoding="utf-8")
        else:
            sys.stdout.write(payload + "\n")
        return

    if args.out is None:
        ap.error("--out is required with --dataset")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    scores: list[dict[str, Any]] = []  # One item for each example with a gold table
    # Two steps: the list of step 1 of each block replaces the gold list in its step-2 example.
    # build_dataset writes step 1 of a block before step 2.
    traits_of_block: dict[str, str] = {}
    with args.dataset.open(encoding="utf-8") as fin, args.out.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            ex = json.loads(line)
            messages = ex["messages"]
            if ex.get("two_step") and ex.get("task") == "records":
                if ex["id"] not in traits_of_block:
                    raise SystemExit(f"{ex['id']}: no step-1 example before it in {args.dataset}")
                messages = with_traits(messages, traits_of_block[ex["id"]])
            step_kw = kw | {"decision_threshold": None} if ex.get("task") == "traits" else kw
            gen = generate_from_messages(model, processor, messages, **step_kw)
            if ex.get("task") == "traits":
                traits_of_block[ex["id"].removesuffix(":traits")] = gen.text
            row = {"id": ex["id"], "output": gen.text} | {k: v for k, v in asdict(gen).items() if k != "text"}
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            fout.flush()
            print(f"{ex['id']}: {gen.new_tokens} tokens in {gen.seconds:.0f}s complete={gen.complete}")
            if (gold := gold_tsv(ex)) is not None:
                scores.append(score_output(gen.text, gold, complete=gen.complete))
                print(f"    this article: {format_summary(aggregate(scores[-1:]))}")
                print(f"    all articles: {format_summary(aggregate(scores))}")
    if scores:
        print(json.dumps(aggregate(scores), indent=2))


def stop_loop(text: str) -> tuple[str, bool]:
    """The text up to the first line where is_looping is True, and True if it stops there: the loop
    stop of generate_from_messages for the text of an engine without it (the vLLM server)."""
    from collections import Counter

    lines = text.split("\n")
    window: list[str] = []
    counts: Counter[str] = Counter()
    for idx, raw in enumerate(lines, start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        window.append(stripped)
        counts[stripped] += 1
        if len(window) > LOOP_WINDOW:
            old = window.pop(0)
            counts[old] -= 1
            if counts[old] == 0:
                del counts[old]
        if len(window) == LOOP_WINDOW and len(counts) <= LOOP_MAX_DISTINCT:
            return "\n".join(lines[:idx]), True
    return text, False


def article_markdown(path: Path) -> str:
    """The clean markdown of a parsed article (a MinerU zip or a markdown file): the input of the
    block model, as bioparser-build-dataset makes it."""
    from .linking import MarkdownSource, _zip_markdown_member
    from .markdown import clean_markdown

    member = _zip_markdown_member(path) if path.suffix == ".zip" else None
    if path.suffix == ".zip" and member is None:
        raise ValueError(f"{path}: the zip has no single markdown file")
    return clean_markdown(MarkdownSource(path, member).read_text())


def _free_gpu_memory() -> None:
    """Give the GPU memory of a model back before the next model (only if torch and a GPU are there: the
    tests run the extract command with a stub model and without torch)."""
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


_FINGERPRINT_CACHE: dict[tuple[str, tuple[tuple[str, int, int], ...]], str] = {}
_LARGE_WEIGHT_CACHE_THRESHOLD = 1_048_576  # Skip stat-based caching for tiny (<1 MiB) test fixtures


def _weight_files_of(folder: Path) -> list[Path]:
    """Return the ordered list of local weight/index files that define a model folder's fingerprint."""
    for filename in ("adapter_model.safetensors", "adapter_model.bin", "model.safetensors"):
        path = folder / filename
        if path.is_file():
            return [path]
    index_path = folder / "model.safetensors.index.json"
    if index_path.is_file():
        return [index_path, *sorted(folder.glob("model-*.safetensors"))]
    return []


def _hash_weight_files(files: Sequence[Path]) -> str:
    digest = hashlib.sha256()
    if len(files) == 1:
        with files[0].open("rb") as fh:
            for chunk in iter(lambda: fh.read(4 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()[:16]
    # Sharded model: index_path first, then each shard preceded by its filename (exact legacy order)
    digest.update(files[0].read_bytes())
    for shard in files[1:]:
        digest.update(shard.name.encode("utf-8"))
        with shard.open("rb") as fh:
            for chunk in iter(lambda: fh.read(4 << 20), b""):
                digest.update(chunk)
    return digest.hexdigest()[:16]


def weights_metadata(folder: Path) -> dict[str, Any]:
    """Compute `{weights_sha256, weights_files}` to store in `bioparser_ft.json` at save/export time."""
    files = _weight_files_of(folder)
    if not files:
        return {}
    return {
        "weights_sha256": _hash_weight_files(files),
        "weights_files": {p.name: p.stat().st_size for p in files},
    }


def adapter_fingerprint(model_path: str | Path, *, cache_dir: Path | None = None) -> str | None:
    """Short SHA-256 of the local adapter/model weights file(s) if present, else None.

    Fast paths avoid re-streaming multi-GB safetensors on every invocation:
    1. Reads precomputed `weights_sha256` from `bioparser_ft.json` when `weights_files` sizes match.
    2. For large (>1 MiB) legacy checkpoints lacking stored digests, uses an in-process and optional
       `cache_dir/.fingerprints.json` stat-keyed cache `(resolved_path, name, size, mtime_ns)`.
    """
    folder = Path(model_path)
    files = _weight_files_of(folder)
    if not files:
        return None
    stats = [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in files]
    sizes_map = {name: size for name, size, _ in stats}
    meta = read_training_metadata(folder)
    if (
        meta is not None
        and isinstance(meta.get("weights_sha256"), str)
        and meta.get("weights_files") == sizes_map
    ):
        return str(meta["weights_sha256"])

    total_bytes = sum(size for _, size, _ in stats)
    use_stat_cache = total_bytes > _LARGE_WEIGHT_CACHE_THRESHOLD
    cache_key = (str(folder.resolve()), tuple(stats))
    if use_stat_cache and cache_key in _FINGERPRINT_CACHE:
        return _FINGERPRINT_CACHE[cache_key]

    fp_file = (cache_dir / ".fingerprints.json") if (use_stat_cache and cache_dir is not None) else None
    disk_key = json.dumps([cache_key[0], [list(x) for x in stats]])
    disk_map: dict[str, str] = {}
    if fp_file is not None and fp_file.is_file():
        try:
            loaded = json.loads(fp_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                disk_map = {str(k): str(v) for k, v in loaded.items() if isinstance(v, str)}
                if disk_key in disk_map:
                    _FINGERPRINT_CACHE[cache_key] = disk_map[disk_key]
                    return disk_map[disk_key]
        except (OSError, ValueError):
            disk_map = {}

    fp = _hash_weight_files(files)
    if use_stat_cache:
        _FINGERPRINT_CACHE[cache_key] = fp
        if fp_file is not None:
            try:
                disk_map[disk_key] = fp
                _write_atomic(fp_file, json.dumps(disk_map, indent=2))
            except OSError:
                pass
    return fp


def extract_cache_key(
    model_path: str | Path,
    threshold: float | None,
    *,
    max_new_tokens: int,
    max_seq_length: int,
    extra: Mapping[str, Any] | None = None,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """The settings of the outputs of one adapter in the cache of bioparser-extract: the prompt
    version, the settings of the training (prompt_settings), the generation limits, the decision
    threshold, the adapter weights fingerprint (when local weights exist), and optional decoding
    extras (e.g. vLLM engine/sampling params)."""
    fingerprint = adapter_fingerprint(model_path, cache_dir=cache_dir)
    return {
        "prompt_version": PROMPT_VERSION,
        **prompt_settings(model_path),
        "max_new_tokens": max_new_tokens,
        "max_seq_length": max_seq_length,
        **({"decision_threshold": threshold} if threshold is not None else {}),
        **({"weights_sha256": fingerprint} if fingerprint is not None else {}),
        **(dict(extra) if extra else {}),
    }


def _truncate_utf8(text: str, max_bytes: int) -> str:
    """Truncate `text` so its UTF-8 encoding is at most `max_bytes` bytes (never splitting a codepoint)."""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


def extract_cache_path(
    cache_dir: Path, model_path: str | Path, article: Path, markdown: str, settings: Mapping[str, Any]
) -> Path:
    """The cache file of the outputs of one adapter for one article: <adapter>/<article>.<digest>.json.
    The digest is of the article text and the generation settings, so a new parse of the article
    (for example after bioparser-repair-fonts) or other settings do not use old outputs."""
    resolved = str(Path(model_path).resolve())
    raw_key = resolved.strip("/\\").replace("/", "_").replace("\\", "_").replace(":", "_")
    if len(raw_key.encode("utf-8")) > 120:
        path_hash = hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:16]
        key = f"{_truncate_utf8(raw_key, 80)}_{path_hash}"
    else:
        key = raw_key or "root"
    data = json.dumps([markdown, dict(settings)], sort_keys=True, ensure_ascii=False, default=str)
    digest = hashlib.sha256(data.encode("utf-8")).hexdigest()[:16]
    stem = article.stem
    if len(stem.encode("utf-8")) > 160:
        stem_hash = hashlib.sha256(stem.encode("utf-8")).hexdigest()[:12]
        stem = f"{_truncate_utf8(stem, 80)}_{stem_hash}"
    return cache_dir / key / f"{stem}.{digest}.json"


def _write_atomic(path: Path, text: str) -> None:
    """Write a file in one step: another process (a second GPU with the same cache) reads the
    complete file or no file, never a part."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_prefix = f".{_truncate_utf8(path.name, 120)}."
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=tmp_prefix,
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = fh.name
            fh.write(text)
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)


def extract_main(argv: Sequence[str] | None = None) -> None:
    """bioparser-extract: the ETS JSON of parsed articles from more block-model adapters (a vote).

    Each adapter writes the records of each block of each article (generate_article, with the
    settings of its training). Then ensemble.article_items keeps the values that --min-votes adapters
    give, and the records with evidence in the article. The adapters load one after the other, so
    one GPU is sufficient.
    """
    from .document import load_document
    from .ensemble import article_items
    from .postprocess import block_outputs_to_ets_records, ets_dataset

    ap = argparse.ArgumentParser(description=extract_main.__doc__)
    ap.add_argument("--articles", type=Path, nargs="+", required=True, help="parsed articles: MinerU zips")
    ap.add_argument("--models", nargs="+", required=True, help="the lora_adapter folders of the block model")
    ap.add_argument("--min-votes", type=int, default=2)
    ap.add_argument(
        "--pool-specimens",
        action="store_true",
        help="one summary record for the single specimens of each group of a table (the client rule for"
        " tables of specimens, docs/annotation.md section 6)",
    )
    ap.add_argument(
        "--table-taxa",
        action="store_true",
        help="the taxon of a table value from the labels of its cells, if the model wrote another taxon"
        " (taxonnames.correct_table_taxa)",
    )
    ap.add_argument(
        "--context-fields",
        action="store_true",
        help="sex, lifeStage and statisticalMethod from the evidence of each record"
        " (contextfields.article_context_fields, the client rules)",
    )
    ap.add_argument(
        "--context-vote",
        action="store_true",
        help="each context field of a kept record is the value of most adapters for its fact"
        " (selection.vote_context)",
    )
    ap.add_argument(
        "--decision-threshold",
        default="auto",
        help="auto: the threshold of bioparser-calibrate of each adapter (else none); none; or a number",
    )
    ap.add_argument("--max-new-tokens", type=int, default=20000)
    ap.add_argument("--max-seq-length", type=int, default=32768)
    ap.add_argument(
        "--out-dir", type=Path, required=True, help="<article>.json: the ETS JSON of each article"
    )
    ap.add_argument(
        "--predictions",
        type=Path,
        help="also write the records of all the articles as a predictions file (run 'extract'), for "
        "bioparser-map-score --predictions",
    )
    ap.add_argument(
        "--cache-only",
        action="store_true",
        help="use only the outputs in --cache-dir (for example the votes of scripts/vllm_extract.py); "
        "stop if one is not there",
    )
    ap.add_argument(
        "--cache-dir",
        type=Path,
        help="keep the outputs of each adapter and article here (<adapter>/<article>.<digest>.json, "
        "the digest of the article text and the settings), and use them again: an adapter with the "
        "outputs of all the articles does not load. Two processes can share the folder",
    )
    ap.add_argument(
        "--expand-samples",
        action="store_true",
        help="when cache entries contain raw multi-sample outputs (from scripts/vllm_extract.py --samples), "
        "expand them into separate runs for article-level with_taxon_keys voting (recommended for single-model deployment)",
    )
    ap.add_argument(
        "--samples",
        type=int,
        default=0,
        help="match sampled cache entries written by scripts/vllm_extract.py --samples N (0: greedy default)",
    )
    ap.add_argument("--no-greedy", action="store_true", help="match vllm_extract.py --no-greedy cache key")
    ap.add_argument(
        "--sample-min-votes", type=int, default=4, help="match vllm_extract.py --min-votes cache key"
    )
    ap.add_argument(
        "--temperature", type=float, default=1.0, help="match vllm_extract.py --temperature cache key"
    )
    ap.add_argument("--min-p", type=float, default=0.2, help="match vllm_extract.py --min-p cache key")
    ap.add_argument("--top-p", type=float, default=1.0, help="match vllm_extract.py --top-p cache key")
    ap.add_argument("--seed", type=int, default=None, help="match vllm_extract.py --seed cache key")
    args = ap.parse_args(argv)
    if not args.expand_samples and not 1 <= args.min_votes <= len(args.models):
        ap.error(f"--min-votes must be 1 to {len(args.models)}")
    for option, values in (("--models", args.models), ("--articles", args.articles)):
        paths = [Path(v).resolve() for v in values]
        if len(set(paths)) < len(paths):  # The vote would count it two times
            ap.error(f"{option} has a path two times")
    if args.cache_only and args.cache_dir is None:
        ap.error("--cache-only needs --cache-dir")
    # Disambiguate duplicate basenames (e.g. dir1/001.zip, dir2/001.zip) so outputs never overwrite each other.
    stem_counts: dict[str, int] = {}
    for p in args.articles:
        stem_counts[p.stem] = stem_counts.get(p.stem, 0) + 1
    out_keys: dict[Path, str] = {}
    for p in args.articles:
        if stem_counts[p.stem] > 1:
            h = hashlib.sha256(str(p.resolve()).encode("utf-8")).hexdigest()[:8]
            out_keys[p] = f"{p.stem}__{h}"
        else:
            out_keys[p] = p.stem
    # Validate MinerU zips (structured_content.json) BEFORE running GPU inference so .md or corrupt zips fail fast.
    docs = {path: load_document(path, key=out_keys[path]) for path in args.articles}
    markdowns = {path: article_markdown(path) for path in args.articles}
    runs: dict[Path, list[list[dict[str, str]]]] = {path: [] for path in args.articles}
    for model_path in args.models:
        settings = prompt_settings(model_path)
        threshold = decision_threshold_of(model_path, args.decision_threshold)
        decoding_extra: dict[str, Any] | None = None
        if args.samples > 0:
            base_fp = adapter_fingerprint(model_path, cache_dir=args.cache_dir)
            model_name = Path(model_path).resolve().parent.name
            seed_basis = f"{model_name}:{base_fp or str(Path(model_path).resolve())}"
            sample_seed = (
                args.seed
                if args.seed is not None
                else 1 + int(hashlib.sha256(seed_basis.encode()).hexdigest()[:7], 16)
            )
            decoding_extra = {
                "samples": args.samples,
                "no_greedy": args.no_greedy,
                "sample_min_votes": args.sample_min_votes,
                "temperature": args.temperature,
                "min_p": args.min_p,
                "top_p": args.top_p,
                "seed": sample_seed,
            }
        key = extract_cache_key(
            model_path,
            threshold,
            max_new_tokens=args.max_new_tokens,
            max_seq_length=args.max_seq_length,
            extra=decoding_extra,
            cache_dir=args.cache_dir,
        )
        caches = {
            path: extract_cache_path(args.cache_dir, model_path, path, markdown, key)
            for path, markdown in markdowns.items()
            if args.cache_dir is not None
        }
        outputs = {
            path: json.loads(c.read_text(encoding="utf-8")) for path, c in caches.items() if c.is_file()
        }
        if len(outputs) < len(args.articles) and args.cache_only:
            missing = sorted(path.name for path in args.articles if path not in outputs)
            raise SystemExit(f"{model_path}: no cached outputs for {', '.join(missing)} (--cache-only)")
        if len(outputs) < len(args.articles):
            model, processor = load_for_inference(
                model_path, max_seq_length=args.max_seq_length, prompt_version=PROMPT_VERSION
            )
            for path, markdown in markdowns.items():
                if path in outputs:
                    continue
                gens = generate_article(
                    model,
                    processor,
                    markdown,
                    **settings,
                    max_new_tokens=args.max_new_tokens,
                    max_seq_length=args.max_seq_length,
                    decision_threshold=threshold,
                )
                outputs[path] = [[g.text, g.complete] for g in gens]
                if path in caches:
                    _write_atomic(caches[path], json.dumps(outputs[path], ensure_ascii=False))
            del model, processor
            _free_gpu_memory()
        for path in args.articles:
            entries = outputs[path]
            if args.expand_samples and entries and all(len(e) >= 4 for e in entries):
                width = max(len(e[2]) for e in entries)
                for sample_idx in range(width):
                    s_texts = [e[2][sample_idx if sample_idx < len(e[2]) else 0] for e in entries]
                    s_comps = [e[3][sample_idx if sample_idx < len(e[3]) else 0] for e in entries]
                    result = block_outputs_to_ets_records(s_texts, s_comps)
                    runs[path].append([dict(r) for r in result.records])
                print(
                    f"{model_path} {path.name}: {len(entries)} blocks x {width} samples (article-level vote)",
                    file=sys.stderr,
                )
            else:
                texts = [entry[0] for entry in entries]
                result = block_outputs_to_ets_records(texts, [entry[1] for entry in entries])
                runs[path].append([dict(r) for r in result.records])
                print(
                    f"{model_path} {path.name}: {len(texts)} blocks, {len(result.records)} records",
                    file=sys.stderr,
                )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    for path in args.articles:
        art_key = out_keys[path]
        doc = docs[path]
        eff_min_votes = min(args.min_votes, max(1, len(runs[path])))
        items = article_items(
            doc,
            runs[path],
            eff_min_votes,
            pool=args.pool_specimens,
            table_taxa=args.table_taxa,
            context=args.context_fields,
            context_vote=args.context_vote,
        )
        payload = json.dumps(ets_dataset(items), ensure_ascii=False, indent=1)
        _write_atomic(args.out_dir / f"{art_key}.json", payload + "\n")
        lines.append(
            {"run": "extract", "fold": 0, "article": art_key, "records": [i["record"] for i in items]}
        )
        print(f"{art_key}: {len(items)} records", file=sys.stderr)
    if args.predictions:
        _write_atomic(args.predictions, "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines))


if __name__ == "__main__":
    main()
