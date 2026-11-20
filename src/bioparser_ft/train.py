"""CLI: LoRA fine-tuning of Qwen3.5 with Unsloth (GPU).  `uv run bioparser-train --help`

Memory on small GPUs (developed against an RTX 2060 Max-Q, 6 GB):
* use_gradient_checkpointing="unsloth" offloads checkpointed activations to CPU RAM
  (asynchronous, double-buffered), so long sequences fit; this is the
  "Unsloth: Will smartly offload gradients to save VRAM!" message;
* offload_embedding="auto" (Unsloth default) moves the 248K-vocab input embedding
  to RAM when the training reserve for max_seq_length does not fit in VRAM;
* --tiled-mlp chunks MLP activations along the sequence for very long context.
Precision: GPUs without bf16 (RTX 20xx, T4) train Qwen3.5 in float32. Unsloth
forces it: the Gated-DeltaNet layers give NaN gradients in float16. 4-bit QLoRA
is not recommended for Qwen3.5, so the base stays 16-bit.

More than one GPU: --num-gpus 2 starts one training process for each GPU with torchrun
(data parallel, see distributed.py). The effective batch and the number of optimizer steps
are the same as with 1 GPU. Only the first process writes the files.

Metrics: after each epoch, the model writes the tables of the validation articles, and
callbacks.ExtractionMetricsCallback logs precision, F1, accuracy and exact match
(evaluate.py). The best checkpoint is the one with the best --best-metric (default cell_f1).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import sys
import tomllib
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import MISSING, asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any

from . import __version__, distributed
from .chat import (
    INSTRUCTION_PART,
    RESPONSE_PART,
    check_label_masking,
    check_prompt,
    prepare_training_texts,
)
from .evaluate import SCALAR_METRICS, gold_tsv
from .infer import use_memory_efficient_attention
from .schema import MODEL_COLUMNS, PROMPT_VERSION

# Qwen3.5 = 3 Gated-DeltaNet (linear attention) layers per full-attention layer. The
# original notebook targeted only q/k/v/o (+MLP), which exist only in the 6 full-
# attention layers, so 18 of 24 layers had no attention adapters. Same list as
# Unsloth's own Qwen3.5 recipe. (in_proj_a / in_proj_b are tiny gate projections.)
# fmt: off
LORA_TARGET_MODULES: tuple[str, ...] = (
        "q_proj", "k_proj", "v_proj", "o_proj",  # full attention (6 of 24 layers)
        "in_proj_qkv", "in_proj_z", "out_proj",  # Gated DeltaNet (18 of 24 layers)
        "gate_proj", "up_proj", "down_proj",     # MLP (all layers)
        )
# fmt: on


# The tested commits of the base models on the Hub (the same as in configs/). A run without
# --model-revision uses the commit of its model from this table, so each run trains on the same weights.
MODEL_REVISIONS: Mapping[str, str] = {
    "Qwen/Qwen3.5-4B": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
    "Qwen/Qwen3.5-0.8B": "2fc06364715b967f1860aea9cf38778875588b17",
}


@dataclass
class TrainConfig:
    dataset_dir: Path = Path("data/processed")
    output_dir: Path = Path("outputs/qwen3.5-4b-ets")

    # Model. Qwen3.5-4B is the default. For a GPU with less than 16 GB, use Qwen3.5-0.8B
    # (configs/rtx2060.toml): the 16-bit weights of the 4B model alone are approximately 9 GB.
    model_name: str = "Qwen/Qwen3.5-4B"
    model_revision: str | None = None  # pin of model. None: MODEL_REVISIONS of the model
    # bioparser-build-dataset splits the long articles into blocks (blocks.py). With the default
    # block size, all the examples of dataset v3 fit in 32,768 tokens.
    max_seq_length: int = 32768

    # LoRA: W' = W + (alpha / r) * B @ A, with A of shape (r, d_in) and B of shape (d_out, r).
    # Each adapted linear layer adds r * (d_in + d_out) trainable parameters: 32,768 for one
    # 1024 x 1024 layer with r = 16, and 131,072 with r = 64. The adapter has the sum for all the
    # adapted layers (model.print_trainable_parameters() shows it).
    # alpha / r is the scale of the update: r = 16 with alpha = 32 gives 2, r = 64 with alpha = 64
    # gives 1. If you change r, also change alpha to keep the scale. A higher rank is not always
    # better: with a small dataset, it can learn the noise of the labels.
    lora_r: int = 16
    lora_alpha: int = 16  # The scale alpha / r is 1
    lora_dropout: float = 0.0  # 0 enables Unsloth's fast LoRA kernels
    target_modules: tuple[str, ...] = LORA_TARGET_MODULES

    # Training
    epochs: float = 3.0
    learning_rate: float = 2e-4
    batch_size: int = 1  # long sequences; use grad_accum for the effective batch
    grad_accum: int = 8
    warmup_fraction: float = 0.05
    weight_decay: float = 0.01
    seed: int = 3407
    tiled_mlp: bool = True  # False if enough compute
    eval: bool = True
    # Validation articles that the model writes a table for after each epoch, for the extraction
    # metrics. None: all the articles that are not longer than max_seq_length. 0: no generation.
    eval_docs: int | None = None
    eval_max_new_tokens: int = 8192  # The same budget as bioparser-predict
    best_metric: str = "cell_f1"  # A key of evaluate.scalar_metrics(), or "loss" for eval_loss
    # Stop when best_metric did not improve by more than early_stopping_threshold in this number of
    # evaluations (epochs). 0: no early stopping. The best checkpoint is loaded at the end.
    early_stopping_patience: int = 0
    early_stopping_threshold: float = 0.0
    num_gpus: int = 1  # Data parallel; more than 1 needs torchrun (bioparser-train --num-gpus)
    resume: bool = False  # continue from the last checkpoint in output_dir/checkpoints
    merge_16bit: bool = False
    push_to_hub: str | None = None  # private repo id; token from $HF_TOKEN or `hf auth login`
    profile: str | None = None  # The --config file of the run. bioparser_ft.json records it.
    extra: dict[str, Any] = field(default_factory=dict)  # More SFTConfig options, for example from a profile

    def __post_init__(self) -> None:
        if not 0.0 <= self.warmup_fraction < 1.0:
            raise ValueError(f"warmup_fraction must be in [0, 1), not {self.warmup_fraction}")
        distributed.per_device_grad_accum(self.grad_accum, self.num_gpus)  # Raises if not a multiple
        if self.best_metric not in ("loss", *SCALAR_METRICS):
            raise ValueError(
                f"best_metric must be 'loss' or one of {SCALAR_METRICS}, not {self.best_metric!r}"
            )
        if self.model_revision is None:
            self.model_revision = MODEL_REVISIONS.get(self.model_name)
        if self.early_stopping_patience < 0 or self.early_stopping_threshold < 0:
            raise ValueError("early_stopping_patience and early_stopping_threshold must be 0 or more")
        if self.eval_docs is not None and self.eval_docs < 0:
            raise ValueError(f"eval_docs must be 0 or more, not {self.eval_docs}")


# A profile value has the type of the default of its TrainConfig field. These fields have the
# default None, so their type is here.
_NONE_DEFAULT_TYPES: dict[str, type] = {"model_revision": str, "eval_docs": int, "push_to_hub": str}
_PROFILE_PATHS = ("dataset_dir", "output_dir")
_NO_PROFILE_KEYS = ("resume", "profile")  # A property of one run, not of a computer


def read_profile(path: Path) -> dict[str, Any]:
    """Read a training profile: a TOML file with the names of the TrainConfig fields.

    configs/ has one profile for each computer, for example configs/h100x8.toml. The command-line
    options override the values of the profile. Raises ValueError for an unknown key or a value of
    the wrong type, so that a typing error does not silently use a default value.
    """
    try:
        with path.open("rb") as fh:
            data = tomllib.load(fh)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
    known = {f.name: f for f in fields(TrainConfig)}
    unknown = sorted((set(data) - set(known)) | (set(data) & set(_NO_PROFILE_KEYS)))
    if unknown:
        raise ValueError(f"{path}: these keys are not profile settings: {unknown}")
    out: dict[str, Any] = {}
    for key, value in data.items():
        f = known[key]
        default = f.default_factory() if f.default_factory is not MISSING else f.default
        if key in _PROFILE_PATHS and isinstance(value, str):
            value = Path(value)
        elif key == "target_modules" and isinstance(value, list) and all(isinstance(v, str) for v in value):
            value = tuple(value)
        elif isinstance(default, float) and isinstance(value, int) and not isinstance(value, bool):
            value = float(value)  # "epochs = 3" is 3.0
        expected = _NONE_DEFAULT_TYPES[key] if default is None else type(default)
        if isinstance(value, bool) != (expected is bool) or not isinstance(value, expected):
            raise ValueError(f"{path}: {key} = {value!r} is not a {expected.__name__}")
        out[key] = value
    return out


def _info(message: str) -> None:
    """Show a progress message one time: with more than one GPU, only the first process shows it."""
    if distributed.is_main_process():
        print(message, flush=True)


def read_split(dataset_dir: Path, split: str) -> list[dict[str, Any]]:
    path = dataset_dir / f"{split}.jsonl"
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    stale = {r.get("prompt_version") for r in rows} - {PROMPT_VERSION}
    if stale:
        raise ValueError(f"{path} built with prompt_version {stale}, code is {PROMPT_VERSION}: rebuild it")
    return rows


def prompt_settings(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Return the settings of the dataset rows that inference needs: prompt, block_chars, two_step,
    output_format and glossary (the keyword arguments of infer.generate_article).

    All the rows must have the same values: inference uses them for each article. Raises ValueError.
    """
    from .blocks import DEFAULT_BLOCK_CHARS
    from .schema import DEFAULT_FORMAT, DEFAULT_PROMPT

    settings = {
        (
            str(r.get("prompt", DEFAULT_PROMPT)),
            int(r.get("block_chars", DEFAULT_BLOCK_CHARS)),
            bool(r.get("two_step")),
            str(r.get("output_format", DEFAULT_FORMAT)),
            bool(r.get("glossary")),
        )
        for r in rows
    }
    if len(settings) != 1:
        raise ValueError(f"the dataset splits have different settings: {sorted(settings)}")
    prompt, block_chars, two_step, output_format, glossary = settings.pop()
    return {
        "prompt": prompt,
        "block_chars": block_chars,
        "two_step": two_step,
        "output_format": output_format,
        "glossary": glossary,
    }


def last_checkpoint(folder: Path) -> Path | None:
    """Return the checkpoint-<step> folder with the largest step, or None. The rule of transformers."""
    if not folder.is_dir():
        return None
    steps = [
        (int(m[1]), path)
        for path in folder.iterdir()
        if path.is_dir() and (m := re.fullmatch(r"checkpoint-(\d+)", path.name))
    ]
    return max(steps)[1] if steps else None


def _sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def _package_versions() -> dict[str, str | None]:
    """Return the versions of the training stack. A person needs them to make the same model again."""
    versions: dict[str, str | None] = {}
    for name in ("unsloth", "unsloth-zoo", "torch", "transformers", "trl", "peft", "datasets"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def lora_report(model: Any) -> Counter[str]:
    """Number of LoRA-wrapped modules per leaf name (verifies the targets really attached)."""
    counts: Counter[str] = Counter()
    for name, module in model.named_modules():
        lora_a = getattr(module, "lora_A", None)
        if lora_a is not None and hasattr(lora_a, "keys") and len(lora_a):
            counts[name.rsplit(".", 1)[-1]] += 1
    return counts


def load_model(cfg: TrainConfig) -> tuple[Any, Any]:
    from unsloth import FastLanguageModel  # must precede transformers/trl imports

    model, processor = FastLanguageModel.from_pretrained(
        model_name=cfg.model_name,
        revision=cfg.model_revision,
        max_seq_length=cfg.max_seq_length,  # also sizes Unsloth's embedding-offload decision
        dtype=None,  # auto: bf16 if supported, else float32 for Qwen3.5
        load_in_4bit=False,  # 16-bit LoRA
        use_gradient_checkpointing="unsloth",  # activation offload to CPU RAM
        unsloth_tiled_mlp=cfg.tiled_mlp,
        random_state=cfg.seed,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        target_modules=list(cfg.target_modules),
        finetune_vision_layers=False,  # text-only task: leave the vision tower frozen
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        use_gradient_checkpointing="unsloth",
        random_state=cfg.seed,
    )
    if use_memory_efficient_attention():
        _info("No FlashAttention on this GPU: the attention uses the memory-efficient kernel")
    return model, processor


def build_trainer(
    cfg: TrainConfig,
    model: Any,
    processor: Any,
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    eval_examples: Sequence[Mapping[str, Any]] = (),
) -> Any:
    """Build the SFTTrainer.

    eval_examples are dataset rows with messages, normally the validation split. The callback writes
    a table for each of them that is also in val_rows (not too long), and calculates the metrics.
    """
    from unsloth import FastLanguageModel  # noqa: I001 - unsloth must patch trl first
    from unsloth.chat_templates import train_on_responses_only
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    has_eval = cfg.eval and bool(val_rows)
    kept = {r["id"] for r in val_rows}
    gen_examples = [ex for ex in eval_examples if ex["id"] in kept and gold_tsv(ex) is not None]
    gen_examples = gen_examples[: cfg.eval_docs]  # None gives all
    best_metric = cfg.best_metric if gen_examples else "loss"
    # With more than one GPU, DDP searches for parameters without a gradient after each backward
    # pass if find_unused_parameters is on. Unsloth turns it on, but all the LoRA weights get a
    # gradient (DDP warns that it found none without one), so the search only costs time.
    extra = ({"ddp_find_unused_parameters": False} if cfg.num_gpus > 1 else {}) | cfg.extra
    if has_eval:
        _info(
            f"validation: {len(gen_examples)} articles for the extraction metrics; best checkpoint: {best_metric}"
        )
    args = SFTConfig(
        output_dir=str(cfg.output_dir / "checkpoints"),
        dataset_text_field="text",
        max_length=cfg.max_seq_length,  # TRL default is 1024 and truncates silently
        packing=False,
        dataset_num_proc=1,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=1,
        # The effective batch is batch_size * grad_accum for each number of GPUs
        gradient_accumulation_steps=distributed.per_device_grad_accum(cfg.grad_accum, cfg.num_gpus),
        num_train_epochs=cfg.epochs,
        learning_rate=cfg.learning_rate,
        # transformers 5 reads a value below 1 as a fraction of the optimizer steps. The Trainer knows the
        # real number of steps, also when more than one GPU gives the examples of one step.
        warmup_steps=cfg.warmup_fraction,
        lr_scheduler_type="linear",
        weight_decay=cfg.weight_decay,
        optim="adamw_8bit",
        logging_steps=1,
        eval_strategy="epoch" if has_eval else "no",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=has_eval,
        metric_for_best_model=f"eval_{best_metric}" if has_eval else None,
        greater_is_better=not best_metric.endswith("loss") if has_eval else None,
        seed=cfg.seed,
        report_to="none",
        **extra,
    )
    trainer = SFTTrainer(
        model=model,
        tokenizer=processor,  # Unsloth accepts the processor here (as in its notebooks)
        train_dataset=Dataset.from_list([{"text": r["text"]} for r in train_rows]),
        eval_dataset=Dataset.from_list([{"text": r["text"]} for r in val_rows]) if has_eval else None,
        args=args,
    )
    # Loss only on the assistant TSV. Without this the loss is dominated by
    # reproducing the paper text (thousands of prompt tokens per example).
    trainer = train_on_responses_only(trainer, instruction_part=INSTRUCTION_PART, response_part=RESPONSE_PART)
    if has_eval and gen_examples:
        from .callbacks import ExtractionMetricsCallback

        trainer.add_callback(
            ExtractionMetricsCallback(
                trainer,
                processor,
                gen_examples,
                max_new_tokens=cfg.eval_max_new_tokens,
                max_seq_length=cfg.max_seq_length,
                for_inference=FastLanguageModel.for_inference,
                for_training=FastLanguageModel.for_training,
            )
        )
    if has_eval and cfg.early_stopping_patience:
        from transformers import EarlyStoppingCallback

        # After ExtractionMetricsCallback: the callbacks run in this sequence in on_evaluate, and the
        # early stopping must see the metrics that the extraction callback adds.
        trainer.add_callback(
            EarlyStoppingCallback(
                early_stopping_patience=cfg.early_stopping_patience,
                early_stopping_threshold=cfg.early_stopping_threshold,
            )
        )
        _info(
            f"early stopping: {cfg.early_stopping_patience} evaluations without an improvement of "
            f"{best_metric} by more than {cfg.early_stopping_threshold}"
        )
    return trainer


def push_private(folder: Path, repo_id: str) -> None:
    """Upload to a PRIVATE hub repo. The adapter was trained on client data and can
    regurgitate it, so a public repo is refused."""
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ.get("HF_TOKEN"))  # None -> cached `hf auth login` token
    api.create_repo(repo_id, private=True, exist_ok=True)
    if not api.repo_info(repo_id).private:
        raise RuntimeError(f"{repo_id} exists and is public; refusing to upload client-derived weights")
    api.upload_folder(repo_id=repo_id, folder_path=str(folder))


def run(cfg: TrainConfig) -> Path:
    if cfg.profile:
        _info(f"profile: {cfg.profile} (model {cfg.model_name}, max_seq_length {cfg.max_seq_length})")
    # Cheap checks first: fail before a multi-minute model load.
    if cfg.num_gpus != distributed.world_size():
        raise SystemExit(
            f"num_gpus is {cfg.num_gpus}, but {distributed.world_size()} training processes run. "
            "Use bioparser-train --num-gpus, which starts one process for each GPU."
        )
    train_raw, val_raw = read_split(cfg.dataset_dir, "train"), read_split(cfg.dataset_dir, "val")
    if not train_raw:
        raise SystemExit(f"no training data in {cfg.dataset_dir}; run bioparser-build-dataset first")
    try:
        settings = prompt_settings(train_raw + val_raw)
    except ValueError as exc:
        raise SystemExit(f"{cfg.dataset_dir}: {exc}. Build the dataset again.") from exc
    _info(
        f"system prompt: {settings['prompt']}; format: {settings['output_format']}; blocks of "
        f"{settings['block_chars']} characters or less"
        + ("; two steps (traits, then records)" if settings["two_step"] else "")
        + ("; a glossary for each block" if settings["glossary"] else "")
    )
    if cfg.model_revision is None:
        _info(f"WARNING: no --model-revision. The Hub gives the newest commit of {cfg.model_name}.")
    resume_from = last_checkpoint(cfg.output_dir / "checkpoints") if cfg.resume else None
    if cfg.resume and resume_from is None:
        raise SystemExit(f"--resume: there is no checkpoint in {cfg.output_dir / 'checkpoints'}")

    model, processor = load_model(cfg)
    import torch  # after unsloth

    attached = lora_report(model)
    _info(f"LoRA modules per target: {dict(attached)}")
    if missing := [t for t in cfg.target_modules if not attached.get(t)]:
        _info(f"WARNING: no adapters attached to {missing}")

    if problems := check_prompt(processor, train_raw[0]["messages"]):
        raise SystemExit(f"prompt rendering problems: {problems}")
    train_rows, dropped = prepare_training_texts(processor, train_raw, cfg.max_seq_length)
    val_rows, val_dropped = prepare_training_texts(processor, val_raw, cfg.max_seq_length)
    _info(f"train: {len(train_rows)} kept, {len(dropped)} longer than {cfg.max_seq_length} tokens dropped")
    _info(f"val:   {len(val_rows)} kept, {len(val_dropped)} dropped")
    if cfg.num_gpus > 1:
        accum = distributed.per_device_grad_accum(cfg.grad_accum, cfg.num_gpus)
        _info(
            f"{cfg.num_gpus} GPUs: each GPU accumulates {accum} steps; "
            f"effective batch {cfg.batch_size * cfg.grad_accum}, as on 1 GPU"
        )
    if not train_rows:
        raise SystemExit("every training example is longer than max_seq_length")

    trainer = build_trainer(cfg, model, processor, train_rows, val_rows, eval_examples=val_raw)
    if problems := check_label_masking(trainer.train_dataset, processor):
        raise SystemExit(f"label masking problems: {problems}")

    if resume_from is not None:
        _info(f"resume from {resume_from}. Use the same dataset and options as the first run.")
    stats = trainer.train(resume_from_checkpoint=str(resume_from) if resume_from else None)
    if torch.cuda.is_available():  # Each process shows the memory of its GPU
        gpu = f"GPU {torch.cuda.current_device()} " if cfg.num_gpus > 1 else ""
        print(f"{gpu}peak reserved VRAM: {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB", flush=True)
    adapter_dir = cfg.output_dir / "lora_adapter"
    if trainer.is_world_process_zero():  # The other processes have the same weights: they write nothing
        save_artifacts(
            cfg,
            model,
            processor,
            train_rows,
            val_rows,
            dropped + val_dropped,
            stats.metrics,
            trainer.state,
            settings=settings,
        )
    distributed.destroy_process_group()
    return adapter_dir


def save_artifacts(
    cfg: TrainConfig,
    model: Any,
    processor: Any,
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    dropped: list[tuple[str, int]],
    metrics: dict[str, Any],
    trainer_state: Any = None,
    *,
    settings: Mapping[str, Any] | None = None,
) -> Path:
    """Save adapter + processor + provenance (prompt version, dataset hashes, ids, metrics).

    trainer_state (trainer.state) adds the validation metrics of each epoch and the best checkpoint.
    settings are the settings of the dataset (prompt_settings). Inference reads them
    (infer.prompt_settings), so that the model gets the prompt, the blocks and the format of the training.
    """
    adapter_dir = cfg.output_dir / "lora_adapter"
    model.save_pretrained(str(adapter_dir))
    processor.save_pretrained(str(adapter_dir))
    meta = {
        "bioparser_ft": __version__,
        "prompt_version": PROMPT_VERSION,
        **(settings or prompt_settings([{}])),
        "model_columns": list(MODEL_COLUMNS),
        # The commit that the Hub gave. transformers sets config._commit_hash, also without a revision.
        "base_model_commit": getattr(getattr(model, "config", None), "_commit_hash", None),
        "packages": _package_versions(),
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(cfg).items()},
        "train_ids": [r["id"] for r in train_rows],
        "val_ids": [r["id"] for r in val_rows],
        "dropped_too_long": dropped,
        "dataset_sha256": {s: _sha256(cfg.dataset_dir / f"{s}.jsonl") for s in ("train", "val", "test")},
        "train_metrics": metrics,
        "eval_history": [
            entry
            for entry in getattr(trainer_state, "log_history", [])
            if any(key.startswith("eval_") for key in entry)
        ],
        "best_model_checkpoint": getattr(trainer_state, "best_model_checkpoint", None),
    }
    (adapter_dir / "bioparser_ft.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"adapter saved to {adapter_dir}")

    if cfg.merge_16bit:  # standalone weights for vLLM / transformers serving
        merged = cfg.output_dir / "merged_16bit"
        model.save_pretrained_merged(str(merged), processor, save_method="merged_16bit")
        # The serving code reads this file and examines the prompt version (infer.check_prompt_version).
        (merged / "bioparser_ft.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"merged model saved to {merged}")
    if cfg.push_to_hub:
        push_private(adapter_dir, cfg.push_to_hub)
        print(f"adapter uploaded to private repo {cfg.push_to_hub}")
    return adapter_dir


def main(argv: Sequence[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    # The profile gives the defaults of the other options: read it first. With more than one GPU,
    # torchrun gives the same arguments to each process, so each process reads the same profile.
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path)
    config: Path | None = pre.parse_known_args(args)[0].config
    try:
        profile = read_profile(config) if config else {}
        d = replace(TrainConfig(), **profile)
    except ValueError as exc:
        raise SystemExit(f"--config: {exc}") from exc
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--config",
        type=Path,
        metavar="TOML",
        help="the training profile of a computer, for example configs/h100x8.toml. The other options "
        "override the values of the profile.",
    )
    ap.add_argument("--dataset-dir", type=Path, default=d.dataset_dir)
    ap.add_argument("--output-dir", type=Path, default=d.output_dir)
    ap.add_argument("--model-name", default=d.model_name)
    ap.add_argument(
        "--model-revision",
        # Not d.model_revision: that is the pin of the default model, also when --model-name changes
        default=profile.get("model_revision"),
        help="commit hash of the base model on the Hub. With it, each run trains on the same weights. "
        "Default: the pin of the model in train.MODEL_REVISIONS.",
    )
    ap.add_argument("--max-seq-length", type=int, default=d.max_seq_length)
    ap.add_argument("--lora-r", type=int, default=d.lora_r)
    ap.add_argument("--lora-alpha", type=int, default=d.lora_alpha)
    ap.add_argument("--epochs", type=float, default=d.epochs)
    ap.add_argument("--learning-rate", type=float, default=d.learning_rate)
    ap.add_argument(
        "--grad-accum",
        type=int,
        default=d.grad_accum,
        help="gradient accumulation steps for 1 GPU. With N GPUs, each GPU accumulates GRAD_ACCUM / N steps.",
    )
    ap.add_argument(
        "--num-gpus",
        type=int,
        choices=range(1, 9),
        metavar="N",
        default=profile.get("num_gpus"),
        help="the number of GPUs on this computer, for example 1 or 2 (default: 1). With more than 1, "
        "the command starts one training process for each GPU with torchrun (data parallel).",
    )
    ap.add_argument("--seed", type=int, default=d.seed)
    ap.add_argument(
        "--tiled-mlp",
        action=argparse.BooleanOptionalAction,
        default=d.tiled_mlp,
        help="tiled MLP: less activation memory at long context. On by default; --no-tiled-mlp turns it off",
    )
    ap.add_argument("--no-eval", action="store_true", default=not d.eval)
    ap.add_argument(
        "--eval-docs",
        type=int,
        metavar="N",
        default=d.eval_docs,
        help="the number of validation articles that the model writes a table for after each epoch, for "
        "the extraction metrics. Default: all. 0: no generation, only eval_loss.",
    )
    ap.add_argument(
        "--eval-max-new-tokens",
        type=int,
        default=d.eval_max_new_tokens,
        help="the maximum number of tokens for each generated table after each epoch",
    )
    ap.add_argument(
        "--early-stopping-patience",
        type=int,
        metavar="N",
        default=d.early_stopping_patience,
        help="stop when --best-metric did not improve in N evaluations (epochs). 0: no early stopping.",
    )
    ap.add_argument(
        "--early-stopping-threshold",
        type=float,
        default=d.early_stopping_threshold,
        help="the smallest change of --best-metric that is an improvement (default: %(default)s)",
    )
    ap.add_argument(
        "--best-metric",
        choices=("loss", *SCALAR_METRICS),
        default=d.best_metric,
        help="the validation metric that selects the best checkpoint at the end. With --eval-docs 0, "
        "the command uses loss.",
    )
    ap.add_argument(
        "--resume",
        action="store_true",
        help="continue an interrupted training from the last checkpoint in OUTPUT_DIR/checkpoints",
    )
    ap.add_argument(
        "--merge-16bit",
        action=argparse.BooleanOptionalAction,
        default=d.merge_16bit,
        help="also save merged 16-bit weights",
    )
    ap.add_argument(
        "--push-to-hub", metavar="REPO_ID", default=d.push_to_hub, help="upload adapter to a PRIVATE hub repo"
    )
    a = ap.parse_args(args)
    processes = distributed.world_size()  # More than 1 in a process that torchrun started
    try:
        distributed.per_device_grad_accum(a.grad_accum, a.num_gpus or processes)
    except ValueError as exc:
        ap.error(str(exc))  # Before torchrun starts: one clear message, not one error for each GPU
    if processes == 1 and (a.num_gpus or 1) > 1:
        # This process only starts torchrun. torchrun starts this module again, one time for each GPU.
        raise SystemExit(distributed.launch(a.num_gpus, "bioparser_ft.train", args))
    if a.num_gpus is not None and a.num_gpus != processes:
        ap.error(f"--num-gpus {a.num_gpus}, but torchrun started {processes} processes")
    run(
        replace(  # The fields without an option, for example warmup_fraction, keep the profile value
            d,
            dataset_dir=a.dataset_dir,
            output_dir=a.output_dir,
            model_name=a.model_name,
            model_revision=a.model_revision,
            max_seq_length=a.max_seq_length,
            lora_r=a.lora_r,
            lora_alpha=a.lora_alpha,
            epochs=a.epochs,
            learning_rate=a.learning_rate,
            grad_accum=a.grad_accum,
            seed=a.seed,
            tiled_mlp=a.tiled_mlp,
            eval=not a.no_eval,
            eval_docs=a.eval_docs,
            eval_max_new_tokens=a.eval_max_new_tokens,
            best_metric=a.best_metric,
            early_stopping_patience=a.early_stopping_patience,
            early_stopping_threshold=a.early_stopping_threshold,
            num_gpus=processes,
            resume=a.resume,
            merge_16bit=a.merge_16bit,
            push_to_hub=a.push_to_hub,
            profile=str(config) if config else None,
        )
    )


if __name__ == "__main__":
    main()
