"""Modern SFT loss functions and LoRA+ optimizer groups for long-document extraction.

Implements three composable upgrades on top of TRL 1.15.0 / Unsloth's fused LM head
(`model(**inputs, fused_lm_head=True)`, zero full-vocab logit materialization):

1. Dynamic Fine-Tuning (DFT; Wu et al., arXiv:2508.05629): weights per-token NLL by stop-gradient
   model probability `p.detach()`, preventing overconfident boilerplate overfitting and improving
   out-of-distribution generalization.
2. Sublinear Example-Length Normalization (`length_alpha` in [0, 1]): scales each sequence's total
   gradient weight to `L^alpha` instead of `L` (`alpha=0.5` cuts the 4,829x empty-block vs.
   longest-block gradient disparity down to ~69x, stabilizing NO_RECORDS without decision_weight).
3. Salient-Token Weighting: down-weights repetitive `key=` / TAB boilerplate tokens (43.2% of target
   tokens) while up-weighting numeric values, EOS, and the first answer (decision) token.
4. LoRA+ differential learning rates (Hayou et al., ICML 2024): applies `lr_ratio * lr` to `lora_B`
   parameters and `lr` to `lora_A` parameters.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .decision import IGNORE, build_skip_mask, skip_tokens

_KEY_BOILERPLATE = re.compile(
    r"^\s*(?:ref|taxon|rank|trait|unit|n|min|max|disp|stat|value|sex|stage|by|locality|source)=?\s*$"
)


@dataclass(frozen=True)
class SftLossConfig:
    """Configuration for weighted fused-LM-head SFT loss."""

    dft: bool = False
    dft_floor: float = (
        0.35  # Minimum probability weight under DFT; prevents p -> 0 dead-zone collapse on novel formats
    )
    length_alpha: float = 0.5  # 1.0 = standard token average; 0.5 = sqrt length balancing; 0.0 = per-example
    boilerplate_weight: float = 0.85
    salient_weight: float = 1.25
    decision_boost: float = 3.0  # Weight on the first non-skip answer token (NO_RECORDS vs records)

    def __post_init__(self) -> None:
        if not 0.0 <= self.length_alpha <= 1.0:
            raise ValueError(f"length_alpha must be in [0, 1], not {self.length_alpha}")
        if not 0.0 <= self.dft_floor <= 1.0:
            raise ValueError(f"dft_floor must be in [0, 1], not {self.dft_floor}")
        if self.boilerplate_weight <= 0 or self.salient_weight <= 0 or self.decision_boost <= 0:
            raise ValueError("token weights must be positive")


def build_vocab_salience_table(tok: Any, cfg: SftLossConfig) -> Any:
    """Precompute a 1D float32 tensor [vocab_size] mapping token ID -> salience weight.

    Runs once before training (~20 ms for Qwen3.5's 248K vocab) so the forward/loss loop does zero
    string decoding.
    """
    import torch

    vocab_size = max(int(getattr(tok, "vocab_size", 0)), len(tok))
    table = torch.ones(vocab_size, dtype=torch.float32)
    eos_id = getattr(tok, "eos_token_id", None)
    if isinstance(eos_id, int) and 0 <= eos_id < vocab_size:
        table[eos_id] = cfg.salient_weight
    vocab = tok.get_vocab() if hasattr(tok, "get_vocab") else {}
    for raw_token, tid in vocab.items():
        if not (0 <= tid < vocab_size) or tid == eos_id:
            continue
        # Convert BPE byte-level space/tab/newline markers (Ġ, Ċ, ĉ) to plain ASCII for matching
        piece = raw_token.replace("Ġ", " ").replace("Ċ", "\n").replace("ĉ", "\t").replace("▁", " ")
        if any("0" <= ch <= "9" for ch in piece):
            table[tid] = cfg.salient_weight
        elif _KEY_BOILERPLATE.fullmatch(piece):
            table[tid] = cfg.boilerplate_weight
    return table


def compute_token_weights(
    labels: Any,
    vocab_table: Any,
    skip_ids: frozenset[int],
    cfg: SftLossConfig,
    *,
    skip_mask: Any = None,
) -> Any:
    """Compute per-token loss weights matching causal-LM shifted labels `labels[:, 1:]`.

    Returns a float32 tensor of shape `[B, T - 1]` with zero on ignored positions (`-100`).
    Within each sequence `b` having `L` trained tokens, weights are normalized to have mean 1.0 and
    then scaled by `L^(length_alpha - 1)` so the total sequence weight equals `L^length_alpha`.
    Runs completely on `labels.device` with zero GPU-to-CPU synchronizations.
    """
    import torch

    shift_labels = labels[:, 1:]
    valid = shift_labels != IGNORE
    safe_ids = shift_labels.clamp(min=0, max=vocab_table.shape[0] - 1)
    weights = torch.where(valid, vocab_table[safe_ids], torch.zeros_like(shift_labels, dtype=torch.float32))

    # Boost the first non-skip answer token (decision between records and NO_RECORDS) on GPU.
    min_possible_weight = min(1.0, cfg.boilerplate_weight, cfg.salient_weight)
    if cfg.decision_boost > min_possible_weight and weights.shape[1] > 0:
        if skip_mask is None:
            skip_mask = build_skip_mask(int(vocab_table.shape[0]), skip_ids, labels.device)
        valid_full = labels != IGNORE
        safe_full = labels.clamp(min=0, max=skip_mask.shape[0] - 1)
        is_answer = valid_full & (~skip_mask[safe_full])
        has_answer = is_answer.any(dim=1)
        first_pos = is_answer.to(torch.int64).argmax(dim=1)
        shift_idx = (first_pos - 1).clamp(min=0, max=weights.shape[1] - 1)
        row_idx = torch.arange(labels.shape[0], device=labels.device)
        apply_boost = (
            has_answer & (first_pos > 0) & (first_pos - 1 < weights.shape[1]) & valid[row_idx, shift_idx]
        )
        cur = weights[row_idx, shift_idx]
        boosted = torch.maximum(cur, cur.new_full((), cfg.decision_boost))
        weights[row_idx, shift_idx] = torch.where(apply_boost, boosted, cur)

    # Normalize salience per sequence, then apply sublinear length factor L^(alpha - 1)
    seq_lens = valid.sum(dim=1, keepdim=True).to(torch.float32)  # [B, 1]
    seq_wsum = weights.sum(dim=1, keepdim=True).clamp(min=1e-8)  # [B, 1]
    has_tokens = seq_lens > 0
    target_total = torch.where(
        has_tokens, seq_lens.clamp(min=1.0).pow(cfg.length_alpha), torch.zeros_like(seq_lens)
    )
    weights = weights * (target_total / seq_wsum)
    return weights


def fused_weighted_loss(
    log_probs: Any,
    labels: Any,
    weights_2d: Any,
    *,
    dft: bool = False,
    dft_floor: float = 0.0,
    mean_seq_weight: float | None = None,
) -> Any:
    """Compute scalar weighted NLL/DFT loss from fused-LM-head `log_probs` and `[B, T-1]` weights.

    When `dft=True`, per-token NLL is weighted by `dft_floor + (1 - dft_floor) * p.detach()`.
    Setting `dft_floor > 0` (e.g. 0.35) eliminates the pure-DFT `p -> 0` fixed-point trap where
    novel structured delimiters (TAB, `taxon=`, `no records`) receive near-zero gradient.
    When `mean_seq_weight` is provided (the dataset-wide mean of `L_i^length_alpha`), the denominator
    is `n_active_seqs * mean_seq_weight` rather than `w.sum()`. That preserves exact `L^length_alpha`
    relative weighting across gradient-accumulation steps even when `per_device_train_batch_size == 1`.
    """
    if dft:
        p_w = dft_floor + (1.0 - dft_floor) * log_probs.exp().detach()
        per_token = -log_probs * p_w
    else:
        per_token = -log_probs
    shift_mask = labels[:, 1:] != IGNORE

    def _denom(w: Any) -> Any:
        if mean_seq_weight is not None and mean_seq_weight > 0.0:
            active_seqs = shift_mask.any(dim=1).sum().to(device=w.device, dtype=w.dtype).clamp(min=1.0)
            return active_seqs * float(mean_seq_weight)
        return w.sum().clamp(min=1e-6)

    if log_probs.ndim == 2 and log_probs.shape == weights_2d.shape:
        w = weights_2d.to(device=log_probs.device, dtype=log_probs.dtype)
        return (per_token * w).sum() / _denom(w)
    if log_probs.ndim == 1:
        w = weights_2d[shift_mask].to(device=log_probs.device, dtype=log_probs.dtype)
        if log_probs.shape[0] == w.shape[0]:
            return (per_token * w).sum() / _denom(w)
    raise ValueError(
        f"unexpected fused log_probs shape {tuple(log_probs.shape)} for weights {tuple(weights_2d.shape)} "
        f"(active tokens={int(shift_mask.sum().item())})"
    )


def _dataset_mean_seq_weight(train_dataset: Any, length_alpha: float) -> float | None:
    """Compute dataset-wide E[L_i^length_alpha] over active response lengths L_i > 0."""
    if train_dataset is None:
        return None
    cols = getattr(train_dataset, "column_names", None) or ()
    if "labels" not in cols:
        return None
    totals = []
    for lbls in train_dataset["labels"]:
        n = sum(1 for x in lbls[1:] if x != IGNORE)
        if n > 0:
            totals.append(float(n) ** length_alpha)
    return (sum(totals) / len(totals)) if totals else None


def attach_weighted_sft_loss(trainer: Any, tok: Any, cfg: SftLossConfig) -> None:
    """Patch `trainer.compute_loss` to run DFT + length-balanced + salient-token loss on TRL's fused head."""
    vocab_table = build_vocab_salience_table(tok, cfg)
    skip_ids = skip_tokens(tok)
    mean_seq_weight = _dataset_mean_seq_weight(getattr(trainer, "train_dataset", None), cfg.length_alpha)
    original: Callable[..., Any] = trainer.compute_loss
    device_cache: dict[Any, tuple[Any, Any]] = {}

    def compute_loss(
        model: Any,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: Any = None,
    ) -> Any:
        if not model.training or inputs.get("labels") is None:
            return original(
                model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
            )
        labels = inputs["labels"]
        dev = labels.device
        cached = device_cache.get(dev)
        if cached is None:
            vt = vocab_table.to(dev)
            sm = build_skip_mask(int(vt.shape[0]), skip_ids, dev)
            cached = (vt, sm)
            device_cache[dev] = cached
        vt, sm = cached
        model_inputs = {**inputs, "use_cache": False}
        outputs = model(**model_inputs, fused_lm_head=True)
        if getattr(outputs, "log_probs", None) is None:
            raise RuntimeError(
                "Weighted DFT/salient SFT loss requires TRL's fused LM head (outputs.log_probs was None)."
            )
        weights_2d = compute_token_weights(labels, vt, skip_ids, cfg, skip_mask=sm)
        loss = fused_weighted_loss(
            outputs.log_probs,
            labels,
            weights_2d,
            dft=cfg.dft,
            dft_floor=cfg.dft_floor,
            mean_seq_weight=mean_seq_weight,
        )
        # Note: Trainer divides by gradient_accumulation_steps when model_accepts_loss_kwargs is False;
        # when num_items_in_batch is passed, Trainer expects the micro-batch loss already divided by grad_accum.
        if num_items_in_batch is not None and getattr(trainer, "model_accepts_loss_kwargs", True):
            loss = loss / max(1, int(trainer.current_gradient_accumulation_steps))
        if return_outputs:
            import torch

            with torch.no_grad():
                outputs = model(**{k: v for k, v in model_inputs.items() if k != "labels"})
            return loss, outputs
        return loss

    trainer.compute_loss = compute_loss


def build_loraplus_param_groups(
    model: Any,
    *,
    lr: float,
    lr_ratio: float = 8.0,
    weight_decay: float = 0.01,
) -> list[dict[str, Any]]:
    """Create LoRA+ parameter groups (Hayou et al., ICML 2024): `lora_B` uses `lr * lr_ratio`."""
    if lr_ratio <= 0:
        raise ValueError(f"loraplus_lr_ratio must be positive, not {lr_ratio}")
    lora_b_decay: list[Any] = []
    lora_b_nodecay: list[Any] = []
    other_decay: list[Any] = []
    other_nodecay: list[Any] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_b = "lora_B" in name or "lora_embedding_B" in name
        no_decay = param.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower()
        if is_b:
            (lora_b_nodecay if no_decay else lora_b_decay).append(param)
        else:
            (other_nodecay if no_decay else other_decay).append(param)
    groups: list[dict[str, Any]] = []
    if other_decay:
        groups.append({"params": other_decay, "lr": lr, "weight_decay": weight_decay})
    if other_nodecay:
        groups.append({"params": other_nodecay, "lr": lr, "weight_decay": 0.0})
    if lora_b_decay:
        groups.append({"params": lora_b_decay, "lr": lr * lr_ratio, "weight_decay": weight_decay})
    if lora_b_nodecay:
        groups.append({"params": lora_b_nodecay, "lr": lr * lr_ratio, "weight_decay": 0.0})
    return groups


def attach_loraplus_optimizer(trainer: Any, *, lr_ratio: float = 8.0) -> None:
    """Patch `trainer.create_optimizer` to use LoRA+ differential LRs on `lora_B` vs `lora_A`."""
    from transformers import Trainer

    def create_optimizer() -> Any:
        if trainer.optimizer is not None:
            return trainer.optimizer
        groups = build_loraplus_param_groups(
            trainer.model,
            lr=float(trainer.args.learning_rate),
            lr_ratio=lr_ratio,
            weight_decay=float(trainer.args.weight_decay),
        )
        opt_cls, opt_kwargs = Trainer.get_optimizer_cls_and_kwargs(trainer.args, trainer.model)
        opt_kwargs.pop("lr", None)
        opt_kwargs.pop("weight_decay", None)
        trainer.optimizer = opt_cls(groups, **opt_kwargs)
        return trainer.optimizer

    trainer.create_optimizer = create_optimizer
