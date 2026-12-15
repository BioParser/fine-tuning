"""bioparser-train: LoRA fine-tuning of Qwen3.5 with Unsloth (GPU). `uv run bioparser-train --help`

The dataset is a folder with train.jsonl and, optionally, val.jsonl (from bioparser-build-dataset).
The loss is computed only on the assistant target tokens.

Memory on a small GPU:
* use_gradient_checkpointing="unsloth" moves the activations of the checkpoints to the CPU memory, so
  long sequences fit. The message "Unsloth: Will smartly offload gradients to save VRAM!" shows it.
* offload_embedding="auto" (the default of Unsloth) moves the input embedding (248K tokens) to the
  CPU memory if the GPU memory is not sufficient for max_seq_length.
* --tiled-mlp divides the MLP activations along the sequence, for a very long context.

Precision: a GPU without bf16 (RTX 20xx, T4) trains Qwen3.5 in float32. Unsloth does this because the
Gated DeltaNet layers give NaN gradients in float16. 4-bit QLoRA is not recommended for Qwen3.5, so
the base model stays in 16 bits.

More than one GPU: --num-gpus 2 starts one training process for each GPU with torchrun (data
parallel, distributed.py). The effective batch and the number of optimizer steps are the same as with
1 GPU. Only the first process writes the files.

Validation: with a val split, the trainer calculates the validation loss after each epoch. The best
checkpoint has the lowest validation loss, and early stopping (--early-stopping-patience) uses it.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import sys
import tomllib
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import MISSING, asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any, cast

from . import __version__, distributed
from .chat import (
    INSTRUCTION_PART,
    RESPONSE_PART,
    check_label_masking,
    check_prompt,
    prepare_training_texts,
    text_tokenizer,
)
from .infer import use_memory_efficient_attention
from .io_utils import restrict_dir_permissions
from .maptask import MAPPING_PROMPT_VERSION
from .schema import PROMPT_VERSION

_restrict_dir_permissions = restrict_dir_permissions

# Qwen3.5 has 3 Gated DeltaNet (linear attention) layers for each full attention layer. q, k, v and o
# are only in the 6 full attention layers, so the adapters also go on the projections of the Gated
# DeltaNet layers. This is the list of the Qwen3.5 recipe of Unsloth. (in_proj_a and in_proj_b are
# very small gate projections: they get no adapter.)
# fmt: off
LORA_TARGET_MODULES: tuple[str, ...] = (
        "q_proj", "k_proj", "v_proj", "o_proj",  # Full attention (6 of 24 layers)
        "in_proj_qkv", "in_proj_z", "out_proj",  # Gated DeltaNet (18 of 24 layers)
        "gate_proj", "up_proj", "down_proj",     # MLP (all the layers)
        )
LORA_TARGET_MODULES_FULL_DELTANET: tuple[str, ...] = (
        *LORA_TARGET_MODULES,
        "in_proj_a", "in_proj_b",                # Gated DeltaNet decay (alpha) & write (beta) gates
        )
# fmt: on


# The tested commits of the base models on the Hub (the same as in configs/). A run without
# --model-revision uses the commit of its model from this table, so each run trains on the same weights.
MODEL_REVISIONS: Mapping[str, str] = {
    "Qwen/Qwen3.5-9B": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
    "Qwen/Qwen3.5-4B": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
    "Qwen/Qwen3.5-0.8B": "2fc06364715b967f1860aea9cf38778875588b17",
}


@dataclass
class TrainConfig:
    dataset_dir: Path = Path("data/map")
    output_dir: Path = Path("outputs/map/sft")

    # The model. For a GPU with less than 16 GB, use Qwen3.5-0.8B: the 16-bit weights of the 4B model
    # alone are approximately 9 GB.
    model_name: str = "Qwen/Qwen3.5-4B"
    model_revision: str | None = None  # The commit of the model. None: MODEL_REVISIONS of the model
    # An example longer than this is dropped (prepare_training_texts). A table example is short.
    max_seq_length: int = 32768
    # QLoRA: the base weights in 4 bits. Only for a model that is too large for 16-bit LoRA on one GPU
    # (Qwen3.5-9B on a 24 GB GPU: its 16-bit weights alone are approximately 19 GB).
    load_in_4bit: bool = False

    # LoRA: W' = W + (alpha / r) * B @ A, with A of shape (r, d_in) and B of shape (d_out, r).
    # Each adapted linear layer adds r * (d_in + d_out) trainable parameters: 32,768 for one
    # 1024 x 1024 layer with r = 16, and 131,072 with r = 64. The adapter has the sum for all the
    # adapted layers (model.print_trainable_parameters() shows it).
    # alpha / r is the scale of the update: r = 16 with alpha = 32 gives 2, r = 64 with alpha = 64
    # gives 1. If you change r, also change alpha to keep the scale. A higher rank is not always
    # better: with a small dataset, it can learn the noise of the labels.
    lora_r: int = 16
    lora_alpha: int | float = 16  # The scale alpha / r is 1
    lora_dropout: float = 0.0  # 0 enables the fast LoRA kernels of Unsloth
    use_rslora: bool = False  # Rank-stabilized LoRA scaling (alpha / sqrt(r))
    target_modules: tuple[str, ...] = LORA_TARGET_MODULES

    # Training
    epochs: float = 3.0
    learning_rate: float = 2e-4
    lr_scheduler_type: str = "linear"
    batch_size: int = 1  # Use grad_accum for the effective batch
    grad_accum: int = 8
    warmup_fraction: float = 0.05
    weight_decay: float = 0.01
    seed: int = 3407
    # Modern SFT v2 options (losses.py & soup.py; defaults preserve legacy behavior)
    loss_type: str = "nll"  # "nll" or "dft" (floored Dynamic Fine-Tuning)
    dft_floor: float = 0.35  # Minimum probability weight for DFT (prevents p -> 0 dead zone)
    length_alpha: float = 1.0  # 1.0 = token average; 0.5 = sqrt length balancing
    boilerplate_weight: float = 1.0  # < 1.0 down-weights key=/TAB syntax boilerplate
    salient_weight: float = 1.0  # > 1.0 up-weights digits & EOS
    decision_boost: float = 1.0  # > 1.0 up-weights first answer (decision) token
    loraplus_lr_ratio: float = 1.0  # > 1.0 applies LoRA+ differential LR (lr * ratio) on lora_B
    neftune_noise_alpha: float = 0.0  # > 0 enables NEFTune embedding noise (e.g. 5.0)
    packing: bool = False  # Sequence packing in SFTConfig
    swa_last: int = 0  # >= 2 saves last N epoch checkpoints & builds exact Delta-SVD SWA adapter
    # The weight of the loss on the first answer token, the decision between records and NO_RECORDS
    # (decision.py). 0: only the SFT loss (the runs before 2026-11-25).
    decision_weight: float = 0.0
    tiled_mlp: bool = True  # Less memory for long sequences, but slower
    eval: bool = True
    # Stop when the validation loss did not decrease by more than early_stopping_threshold in this
    # number of evaluations (epochs). 0: no early stopping. The best checkpoint is loaded at the end.
    early_stopping_patience: int = 0
    early_stopping_threshold: float = 0.0
    num_gpus: int = 1  # Data parallel; more than 1 needs torchrun (bioparser-train --num-gpus)
    resume: bool = False  # Continue from the last checkpoint in output_dir/checkpoints
    merge_16bit: bool = False
    push_to_hub: str | None = None  # A private repository id. The token: $HF_TOKEN or `hf auth login`
    profile: str | None = None  # The --config file of the run. bioparser_ft.json records it.
    extra: dict[str, Any] = field(default_factory=dict)  # More SFTConfig options, for example from a profile

    def __post_init__(self) -> None:
        if not 0.0 <= self.warmup_fraction < 1.0:
            raise ValueError(f"warmup_fraction must be in [0, 1), not {self.warmup_fraction}")
        distributed.per_device_grad_accum(self.grad_accum, self.num_gpus)  # Raises if not a multiple
        if self.model_revision is None or any(
            k != self.model_name and v == self.model_revision for k, v in MODEL_REVISIONS.items()
        ):
            self.model_revision = MODEL_REVISIONS.get(self.model_name)
        if self.early_stopping_patience < 0 or self.early_stopping_threshold < 0:
            raise ValueError("early_stopping_patience and early_stopping_threshold must be 0 or more")
        if self.decision_weight < 0:
            raise ValueError(f"decision_weight must be 0 or more, not {self.decision_weight}")
        if self.loss_type not in ("nll", "dft"):
            raise ValueError(f"loss_type must be 'nll' or 'dft', not {self.loss_type!r}")
        if not 0.0 <= self.length_alpha <= 1.0:
            raise ValueError(f"length_alpha must be in [0, 1], not {self.length_alpha}")
        if self.loraplus_lr_ratio <= 0:
            raise ValueError(f"loraplus_lr_ratio must be positive, not {self.loraplus_lr_ratio}")
        if self.neftune_noise_alpha < 0 or self.swa_last < 0:
            raise ValueError("neftune_noise_alpha and swa_last must be 0 or more")
        if not 0.0 <= self.dft_floor <= 1.0:
            raise ValueError(f"dft_floor must be in [0, 1], not {self.dft_floor}")
        if self.packing and (
            self.loss_type == "dft"
            or self.length_alpha != 1.0
            or self.boilerplate_weight != 1.0
            or self.salient_weight != 1.0
            or self.decision_boost != 1.0
            or self.decision_weight > 0.0
        ):
            raise ValueError(
                "packing=True is incompatible with custom per-example SFT/decision loss weighting"
            )
        _validate_extra_options(self.extra)


# Strict allowlist for TOML [extra] SFTConfig options: explicitly blocks push_to_hub, hub_*,
# output_dir, logging_dir, report_to, etc., so profiles cannot bypass push_private() or escape paths.
_ALLOWED_EXTRA_KEYS: frozenset[str] = frozenset(
    {
        "bf16",
        "dataloader_num_workers",
        "dataloader_pin_memory",
        "ddp_find_unused_parameters",
        "fp16",
        "group_by_length",
        "logging_first_step",
        "max_grad_norm",
        "save_only_model",
        "tf32",
        "torch_compile",
    }
)


def _validate_extra_options(extra: object) -> None:
    if not isinstance(extra, Mapping):
        raise ValueError("extra must be a mapping of allowed SFTConfig options")
    disallowed = sorted(str(k) for k in extra if k not in _ALLOWED_EXTRA_KEYS)
    if disallowed:
        raise ValueError(
            f"disallowed [extra] SFTConfig option(s): {disallowed} (allowed: {sorted(_ALLOWED_EXTRA_KEYS)})"
        )


# A profile value has the type of the default of its TrainConfig field. These fields have the
# default None, so their type is here.
_NONE_DEFAULT_TYPES: dict[str, type] = {"model_revision": str, "push_to_hub": str}
_PROFILE_PATHS = ("dataset_dir", "output_dir")
_NO_PROFILE_KEYS = ("resume", "profile")  # A property of one run, not of a computer


def read_profile(path: Path) -> dict[str, Any]:
    """Read a training profile: a TOML file with the names of the TrainConfig fields.

    configs/ has one profile for each computer, for example configs/rtx3090x2.toml. The command-line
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
        elif key == "lora_alpha" and isinstance(value, (int, float)) and not isinstance(value, bool):
            out[key] = value
            continue
        elif isinstance(default, float) and isinstance(value, int) and not isinstance(value, bool):
            value = float(value)  # "epochs = 3" is 3.0
        expected = _NONE_DEFAULT_TYPES[key] if default is None else type(default)
        if isinstance(value, bool) != (expected is bool) or not isinstance(value, expected):
            raise ValueError(f"{path}: {key} = {value!r} is not a {expected.__name__}")
        if key == "extra":
            _validate_extra_options(value)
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
    versions = {r.get("prompt_version") for r in rows}
    if stale := versions - {PROMPT_VERSION, MAPPING_PROMPT_VERSION}:
        raise ValueError(
            f"{path} has the prompt version {stale}, but the code has {PROMPT_VERSION} (the block model) "
            f"and {MAPPING_PROMPT_VERSION} (the mapping task): build it again"
        )
    if len(versions) > 1:
        raise ValueError(
            f"{path} has more prompt versions {sorted(map(str, versions))}: one task for each dataset"
        )
    return rows


def prompt_settings(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Return the settings of the dataset rows that inference needs: prompt, block_chars, two_step,
    output_format, glossary and table_form (the keyword arguments of infer.generate_article). table_form
    is in the result only if it is not "html" (the files of older adapters do not have it).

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
            str(r.get("table_form", "html")),
            bool(r.get("doc_header")),
        )
        for r in rows
    }
    if len(settings) != 1:
        raise ValueError(f"the dataset splits have different settings: {sorted(settings)}")
    prompt, block_chars, two_step, output_format, glossary, table_form, doc_header = settings.pop()
    return {
        "prompt": prompt,
        "block_chars": block_chars,
        "two_step": two_step,
        "output_format": output_format,
        "glossary": glossary,
        **({"table_form": table_form} if table_form != "html" else {}),
        **({"doc_header": True} if doc_header else {}),
    }


def dataset_prompt(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The prompt version of the dataset rows, and for the block model also the settings that the
    inference needs (prompt_settings). bioparser_ft.json gets these keys at its top level."""
    versions = {r.get("prompt_version") for r in rows}
    if len(versions) != 1:
        raise ValueError(f"the dataset splits have more prompt versions: {sorted(map(str, versions))}")
    version = str(versions.pop())
    if version == MAPPING_PROMPT_VERSION:
        return {"prompt_version": version}
    return {"prompt_version": version, **prompt_settings(rows)}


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
    """The number of modules with a LoRA adapter for each module name (a check of the targets)."""
    counts: Counter[str] = Counter()
    for name, module in model.named_modules():
        lora_a = getattr(module, "lora_A", None)
        if lora_a is not None and hasattr(lora_a, "keys") and len(lora_a):
            counts[name.rsplit(".", 1)[-1]] += 1
    return counts


def _configure_pre_ampere_compat() -> bool:
    """Apply pre-Ampere (< sm_80) workarounds for Qwen3.5 float32 training (e.g. RTX 2060 / T4).

    1. Disable Unsloth's forced float32 GradScaler (init_scale=4096 overflows Gated DeltaNet).
    2. Disable optional `fla` Triton kernels whose fp32 backward pass requires >64 KiB shared memory,
       falling back to Transformers' pure-PyTorch `torch_chunk_gated_delta_rule`.
    No-op on Ampere/Hopper+ GPUs (>= sm_80) or CPU-only hosts.
    """
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] >= 8:
        return False
    os.environ.setdefault("UNSLOTH_FORCED_FLOAT32_GRAD_SCALER", "0")
    props = torch.cuda.get_device_properties(0)
    if getattr(props, "shared_memory_per_block_optin", 0) < 73_728:
        cast(dict[str, Any], sys.modules).setdefault("fla", None)
    return True


def load_model(cfg: TrainConfig) -> tuple[Any, Any]:
    _configure_pre_ampere_compat()
    from unsloth import FastLanguageModel  # Before the imports of transformers and trl

    model, processor = FastLanguageModel.from_pretrained(
        model_name=cfg.model_name,
        revision=cfg.model_revision,
        max_seq_length=cfg.max_seq_length,  # Unsloth also uses it to decide the embedding offload
        dtype=None,  # bf16 if the GPU has it, else float32 for Qwen3.5
        load_in_4bit=cfg.load_in_4bit,  # 16-bit LoRA, or QLoRA
        # 4-bit: quantize the pinned weights. Else Unsloth loads its own 4-bit copy of the model from
        # the Hub, which is not the pinned commit (and is not in the cache of an offline run).
        use_exact_model_name=cfg.load_in_4bit,
        use_gradient_checkpointing="unsloth",  # The activations go to the CPU memory
        unsloth_tiled_mlp=cfg.tiled_mlp,
        random_state=cfg.seed,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        use_rslora=cfg.use_rslora,
        bias="none",
        target_modules=list(cfg.target_modules),
        finetune_vision_layers=False,  # A text task: the vision layers do not change
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        use_gradient_checkpointing="unsloth",
        random_state=cfg.seed,
    )
    if use_memory_efficient_attention():
        _info("No FlashAttention on this GPU: the attention uses the memory-efficient kernel")
    return model, processor


@contextlib.contextmanager
def _serialized_model_load(cfg: TrainConfig) -> Iterator[None]:
    """Serialize multi-GPU model download and Unsloth cache compilation across ranks."""
    if cfg.num_gpus <= 1:
        yield
        return
    try:
        import fcntl
    except ImportError:
        yield
        return
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    lock_path = cfg.output_dir / ".load_model.lock"
    with lock_path.open("a+") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def build_trainer(
    cfg: TrainConfig,
    model: Any,
    processor: Any,
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
) -> Any:
    """Build the SFTTrainer. With validation rows, the best checkpoint has the lowest validation loss."""
    import unsloth  # noqa: F401, I001 - Unsloth must change trl before trl is imported
    from unsloth.chat_templates import train_on_responses_only
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    has_eval = cfg.eval and bool(val_rows)
    # With more than one GPU, DDP searches for parameters without a gradient after each backward
    # pass if find_unused_parameters is on. Unsloth turns it on, but all the LoRA weights get a
    # gradient (DDP warns that it found none without one), so the search only costs time.
    _validate_extra_options(cfg.extra)
    extra = ({"ddp_find_unused_parameters": False} if cfg.num_gpus > 1 else {}) | cfg.extra
    use_weighted_loss = (
        cfg.loss_type == "dft"
        or cfg.length_alpha != 1.0
        or cfg.boilerplate_weight != 1.0
        or cfg.salient_weight != 1.0
        or cfg.decision_boost != 1.0
    )
    args = SFTConfig(
        output_dir=str(cfg.output_dir / "checkpoints"),
        dataset_text_field="text",
        max_length=cfg.max_seq_length,  # The default of TRL is 1024, and TRL cuts longer texts without a warning
        packing=cfg.packing,
        # Always keep SFTConfig loss_type="nll" so eval_loss is true NLL cross-entropy;
        # floored DFT runs strictly during training via attach_weighted_sft_loss.
        loss_type="nll",
        neftune_noise_alpha=cfg.neftune_noise_alpha if cfg.neftune_noise_alpha > 0 else None,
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
        lr_scheduler_type=cfg.lr_scheduler_type,
        weight_decay=cfg.weight_decay,
        optim="adamw_8bit",
        logging_steps=1,
        eval_strategy="epoch" if has_eval else "no",
        save_strategy="epoch",
        save_total_limit=(cfg.swa_last + 1) if (has_eval and cfg.swa_last >= 2) else max(2, cfg.swa_last),
        load_best_model_at_end=has_eval,
        metric_for_best_model="eval_loss" if has_eval else None,
        greater_is_better=False if has_eval else None,
        seed=cfg.seed,
        report_to="none",
        **extra,
    )
    trainer = SFTTrainer(
        model=model,
        tokenizer=processor,  # Unsloth accepts the processor here (as in its examples)
        train_dataset=Dataset.from_list([{"text": r["text"]} for r in train_rows]),
        eval_dataset=Dataset.from_list([{"text": r["text"]} for r in val_rows]) if has_eval else None,
        args=args,
    )
    # The loss is only on the target (the mapping). Without this, the prompt tokens (the table) give
    # most of the loss.
    trainer = train_on_responses_only(trainer, instruction_part=INSTRUCTION_PART, response_part=RESPONSE_PART)
    if use_weighted_loss:
        from .losses import SftLossConfig, attach_weighted_sft_loss

        lcfg = SftLossConfig(
            dft=cfg.loss_type == "dft",
            dft_floor=cfg.dft_floor,
            length_alpha=cfg.length_alpha,
            boilerplate_weight=cfg.boilerplate_weight,
            salient_weight=cfg.salient_weight,
            decision_boost=cfg.decision_boost,
        )
        attach_weighted_sft_loss(trainer, text_tokenizer(processor), lcfg)
        _info(
            f"weighted fused SFT loss: dft={lcfg.dft}, length_alpha={lcfg.length_alpha}, "
            f"boilerplate={lcfg.boilerplate_weight}, salient={lcfg.salient_weight}, decision_boost={lcfg.decision_boost}"
        )
    if cfg.loraplus_lr_ratio != 1.0:
        from .losses import attach_loraplus_optimizer

        attach_loraplus_optimizer(trainer, lr_ratio=cfg.loraplus_lr_ratio)
        _info(f"LoRA+ optimizer enabled: lora_B lr_ratio={cfg.loraplus_lr_ratio}x")
    if cfg.decision_weight > 0:
        from .decision import add_decision_loss

        trainer._decision_state = add_decision_loss(trainer, text_tokenizer(processor), cfg.decision_weight)
        _info(f"decision loss on the first answer token, weight {cfg.decision_weight}")
    if has_eval and cfg.early_stopping_patience:
        from transformers import EarlyStoppingCallback

        trainer.add_callback(
            EarlyStoppingCallback(
                early_stopping_patience=cfg.early_stopping_patience,
                early_stopping_threshold=cfg.early_stopping_threshold,
            )
        )
        _info(
            f"early stopping: {cfg.early_stopping_patience} evaluations without a decrease of the "
            f"validation loss by more than {cfg.early_stopping_threshold}"
        )
    return trainer


def push_private(folder: Path, repo_id: str) -> None:
    """Upload to a PRIVATE repository of the Hub. The adapter learned client data and can write it
    again, so the function refuses a public repository."""
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ.get("HF_TOKEN"))  # None: the token of `hf auth login`
    api.create_repo(repo_id, private=True, exist_ok=True)
    if not api.repo_info(repo_id).private:
        raise RuntimeError(f"{repo_id} exists and is public: the weights of client data cannot go to it")
    api.upload_folder(repo_id=repo_id, folder_path=str(folder))


def run(cfg: TrainConfig) -> Path:
    if cfg.profile:
        _info(f"profile: {cfg.profile} (model {cfg.model_name}, max_seq_length {cfg.max_seq_length})")
    # The fast checks first: stop before the model load, which takes minutes.
    if cfg.num_gpus != distributed.world_size():
        raise SystemExit(
            f"num_gpus is {cfg.num_gpus}, but {distributed.world_size()} training processes run. "
            "Use bioparser-train --num-gpus, which starts one process for each GPU."
        )
    train_raw, val_raw = read_split(cfg.dataset_dir, "train"), read_split(cfg.dataset_dir, "val")
    if train_raw:
        _info(f"prompt: {dataset_prompt(train_raw + val_raw)}")  # Stops here for mixed settings
    if not train_raw:
        raise SystemExit(f"no training data in {cfg.dataset_dir}: run bioparser-build-dataset first")
    if cfg.model_revision is None:
        _info(f"WARNING: no --model-revision. The Hub gives the newest commit of {cfg.model_name}.")
    resume_from = last_checkpoint(cfg.output_dir / "checkpoints") if cfg.resume else None
    if cfg.resume and resume_from is None:
        raise SystemExit(f"--resume: there is no checkpoint in {cfg.output_dir / 'checkpoints'}")

    with _serialized_model_load(cfg):
        model, processor = load_model(cfg)
    import torch  # After Unsloth

    attached = lora_report(model)
    _info(f"LoRA modules per target: {dict(attached)}")
    if missing := [t for t in cfg.target_modules if not attached.get(t)]:
        _info(f"WARNING: no adapters attached to {missing}")

    if problems := check_prompt(processor, train_raw[0]["messages"]):
        raise SystemExit(f"problems of the prompt text: {problems}")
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
        raise SystemExit("all the training examples are longer than max_seq_length")

    trainer = build_trainer(cfg, model, processor, train_rows, val_rows)
    if problems := check_label_masking(trainer.train_dataset, processor, packed=cfg.packing):
        raise SystemExit(f"problems of the label masking: {problems}")

    if resume_from is not None:
        _info(f"resume from {resume_from}. Use the same dataset and options as the first run.")
    try:
        stats = trainer.train(resume_from_checkpoint=str(resume_from) if resume_from else None)
    finally:
        decision_state = getattr(trainer, "_decision_state", None)
        if decision_state is not None and hasattr(decision_state, "close"):
            decision_state.close()
    if torch.cuda.is_available():  # Each process shows the memory of its GPU
        gpu = f"GPU {torch.cuda.current_device()} " if cfg.num_gpus > 1 else ""
        print(f"{gpu}peak reserved VRAM: {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB", flush=True)
    adapter_dir = cfg.output_dir / "lora_adapter"
    distributed.barrier()
    try:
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
                dataset_prompt(train_raw + val_raw),
            )
    finally:
        distributed.barrier()
        distributed.destroy_process_group()
    return adapter_dir


def merged_metadata(meta: Mapping[str, Any]) -> dict[str, Any]:
    """The bioparser_ft.json of the merged 16-bit weights: the facts of the training, but load_in_4bit
    false. The merged weights are 16-bit: a 4-bit load (as for the adapter of a QLoRA training) would
    round most of the fine-tuning away."""
    config = {**dict(meta.get("config") or {}), "load_in_4bit": False}
    return {**dict(meta), "config": config, "merged_16bit": True}


def save_artifacts(
    cfg: TrainConfig,
    model: Any,
    processor: Any,
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    dropped: list[tuple[str, int]],
    metrics: dict[str, Any],
    trainer_state: Any = None,
    prompt: Mapping[str, Any] | None = None,
) -> Path:
    """Save the adapter, the processor and the facts of the training in bioparser_ft.json. The facts
    are the prompt version, the hashes of the dataset, the example ids and the metrics.

    prompt: dataset_prompt of the dataset (the prompt version, and the block settings that
    infer.prompt_settings reads). Without it: the mapping task. trainer_state (trainer.state) adds
    the validation metrics of each epoch and the best checkpoint.
    """
    adapter_dir = cfg.output_dir / "lora_adapter"
    model.save_pretrained(str(adapter_dir))
    processor.save_pretrained(str(adapter_dir))
    meta = {
        "bioparser_ft": __version__,
        **(prompt or {"prompt_version": MAPPING_PROMPT_VERSION}),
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
    from .infer import weights_metadata

    meta.update(weights_metadata(adapter_dir))
    (adapter_dir / "bioparser_ft.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    _restrict_dir_permissions(adapter_dir)
    if (cfg.output_dir / "checkpoints").is_dir():
        _restrict_dir_permissions(cfg.output_dir / "checkpoints")
    print(f"adapter saved to {adapter_dir}")

    if cfg.swa_last >= 2:
        ckpt_root = cfg.output_dir / "checkpoints"
        max_step = int(getattr(trainer_state, "global_step", 0) or 0)
        if ckpt_root.is_dir():
            numbered: list[tuple[int, Path]] = []
            for p in ckpt_root.iterdir():
                if (
                    p.is_dir()
                    and (m := re.fullmatch(r"checkpoint-(\d+)", p.name))
                    and (p / "adapter_model.safetensors").is_file()
                ):
                    step = int(m[1])
                    if max_step <= 0 or step <= max_step:
                        numbered.append((step, p))
            selected = [path for _, path in sorted(numbered)][-cfg.swa_last :]
            if len(selected) >= 2:
                from .soup import merge_lora_adapters

                swa_dir = cfg.output_dir / "lora_adapter_swa"
                swa_report = merge_lora_adapters(selected, swa_dir, method="svd")
                # Copy tokenizer files and bioparser_ft.json from adapter_dir (checkpoints lack metadata)
                for item in adapter_dir.iterdir():
                    if item.is_file() and item.name not in (
                        "adapter_model.safetensors",
                        "adapter_config.json",
                        "bioparser_ft.json",
                    ):
                        shutil.copy2(item, swa_dir / item.name)
                swa_meta = {**meta, "soup": swa_report}
                (swa_dir / "bioparser_ft.json").write_text(
                    json.dumps(swa_meta, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                _restrict_dir_permissions(swa_dir)
                print(
                    f"SWA adapter saved to {swa_dir} ({len(selected)} checkpoints, "
                    f"mean SVD energy {swa_report['mean_svd_energy_retained']:.4f})"
                )

    if cfg.merge_16bit:  # Weights without an adapter, for vLLM or transformers
        merged = cfg.output_dir / "merged_16bit"
        model.save_pretrained_merged(str(merged), processor, save_method="merged_16bit")
        # The serving code reads this file and examines the prompt version (infer.check_prompt_version).
        (merged / "bioparser_ft.json").write_text(
            json.dumps(merged_metadata(meta), indent=2), encoding="utf-8"
        )
        _restrict_dir_permissions(merged)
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
        help="the training profile of a computer, for example configs/rtx3090x2.toml. The other options "
        "override the values of the profile.",
    )
    ap.add_argument("--dataset-dir", type=Path, default=d.dataset_dir)
    ap.add_argument("--output-dir", type=Path, default=d.output_dir)
    ap.add_argument("--model-name", default=d.model_name)
    ap.add_argument(
        "--model-revision",
        # Not d.model_revision: that is the pin of the default model, also when --model-name changes
        default=profile.get("model_revision"),
        help="the commit hash of the base model on the Hub. With it, each run trains on the same weights. "
        "Default: the pin of the model in train.MODEL_REVISIONS.",
    )
    ap.add_argument("--max-seq-length", type=int, default=d.max_seq_length)
    ap.add_argument(
        "--load-in-4bit",
        action=argparse.BooleanOptionalAction,
        default=d.load_in_4bit,
        help="QLoRA: the base weights in 4 bits, for a model that is too large for 16-bit LoRA (Qwen3.5-9B)",
    )
    ap.add_argument("--lora-r", type=int, default=d.lora_r)
    ap.add_argument("--lora-alpha", type=float, default=d.lora_alpha)
    ap.add_argument(
        "--use-rslora",
        action=argparse.BooleanOptionalAction,
        default=d.use_rslora,
        help="use rank-stabilized LoRA scaling (alpha / sqrt(r))",
    )
    ap.add_argument(
        "--full-deltanet",
        action="store_true",
        default=False,
        help="also adapt Gated DeltaNet in_proj_a (decay) and in_proj_b (write) gates",
    )
    ap.add_argument("--epochs", type=float, default=d.epochs)
    ap.add_argument("--learning-rate", type=float, default=d.learning_rate)
    ap.add_argument("--lr-scheduler-type", default=d.lr_scheduler_type)
    ap.add_argument("--loss-type", choices=("nll", "dft"), default=d.loss_type)
    ap.add_argument("--length-alpha", type=float, default=d.length_alpha)
    ap.add_argument("--boilerplate-weight", type=float, default=d.boilerplate_weight)
    ap.add_argument("--salient-weight", type=float, default=d.salient_weight)
    ap.add_argument("--decision-boost", type=float, default=d.decision_boost)
    ap.add_argument("--loraplus-lr-ratio", type=float, default=d.loraplus_lr_ratio)
    ap.add_argument("--neftune-noise-alpha", type=float, default=d.neftune_noise_alpha)
    ap.add_argument("--packing", action=argparse.BooleanOptionalAction, default=d.packing)
    ap.add_argument(
        "--swa-last",
        type=int,
        default=d.swa_last,
        help="save last N epoch checkpoints and merge into lora_adapter_swa via exact Delta-SVD (0 disables)",
    )
    ap.add_argument(
        "--decision-weight",
        type=float,
        default=d.decision_weight,
        help="the weight of the loss on the first answer token (records or NO_RECORDS; decision.py). "
        "0: only the SFT loss (default: %(default)s)",
    )
    ap.add_argument(
        "--grad-accum",
        type=int,
        default=d.grad_accum,
        help="the gradient accumulation steps for 1 GPU. With N GPUs, each GPU accumulates GRAD_ACCUM / N steps.",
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
        help="tiled MLP: less memory for the activations of a long context. On by default; --no-tiled-mlp turns it off",
    )
    ap.add_argument("--no-eval", action="store_true", default=not d.eval)
    ap.add_argument(
        "--early-stopping-patience",
        type=int,
        metavar="N",
        default=d.early_stopping_patience,
        help="stop when the validation loss did not decrease in N evaluations (epochs). 0: no early stopping.",
    )
    ap.add_argument(
        "--early-stopping-threshold",
        type=float,
        default=d.early_stopping_threshold,
        help="the smallest decrease of the validation loss that is an improvement (default: %(default)s)",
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
        help="also save the merged 16-bit weights",
    )
    ap.add_argument(
        "--push-to-hub",
        metavar="REPO_ID",
        default=d.push_to_hub,
        help="upload the adapter to a PRIVATE repository",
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
            # The pin of a profile is the commit of the model of the profile. For another
            # --model-name, None gives the pin of that model (MODEL_REVISIONS).
            model_revision=a.model_revision
            if a.model_name == d.model_name or a.model_revision != profile.get("model_revision")
            else None,
            max_seq_length=a.max_seq_length,
            load_in_4bit=a.load_in_4bit,
            lora_r=a.lora_r,
            lora_alpha=a.lora_alpha,
            use_rslora=a.use_rslora,
            target_modules=LORA_TARGET_MODULES_FULL_DELTANET if a.full_deltanet else d.target_modules,
            epochs=a.epochs,
            learning_rate=a.learning_rate,
            lr_scheduler_type=a.lr_scheduler_type,
            loss_type=a.loss_type,
            length_alpha=a.length_alpha,
            boilerplate_weight=a.boilerplate_weight,
            salient_weight=a.salient_weight,
            decision_boost=a.decision_boost,
            loraplus_lr_ratio=a.loraplus_lr_ratio,
            neftune_noise_alpha=a.neftune_noise_alpha,
            packing=a.packing,
            swa_last=a.swa_last,
            grad_accum=a.grad_accum,
            seed=a.seed,
            decision_weight=a.decision_weight,
            tiled_mlp=a.tiled_mlp,
            eval=not a.no_eval,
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
