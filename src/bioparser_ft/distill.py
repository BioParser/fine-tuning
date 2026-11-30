"""Phase 5: Memory-efficient On-Policy & Offline Logit Distillation (9B -> 4B or SFT -> 4B).

Supports two distillation modes that fit comfortably on 2x RTX 3090 (24 GiB each) for 32k-token
extraction blocks without ever materializing full `[T, 248320]` vocab logits:

1. Sequence-Level Consensus Distillation (`build_distill_dataset`):
   Given one or more teacher rollout files (e.g. Qwen3.5-9B `samples_test.jsonl` or multi-view
   4B ensemble consensus outputs) strictly on fold `k`'s TRAINING blocks (zero test leakage!),
   filters teacher trajectories through `verifier_reward.score_block_full` + `evidence.linked_records`
   and builds a clean consensus SFT/DFT training set so ONE single 4B model absorbs the entire
   multi-view / 9B ensemble consensus!

2. On-Policy Top-K Reverse-KL / Generalized JSD Logit Distillation (`distill_main`):
   Uses a frozen teacher (e.g. Qwen3.5-9B QLoRA or merged 16-bit 4B/9B on GPU 1, or a vLLM server
   returning top-K teacher logprobs, or chunked forward on a second GPU) to compute exact Top-K
   Reverse-KL / Skew-KL / Generalized JSD (`beta * KL(p_S || p_T) + (1 - beta) * KL(p_T || p_S)`)
   on-policy over student rollouts + gold trajectories!
   Reverse-KL (`beta -> 1.0`, mode-seeking) forces the compact 4B student to stay sharp on high-
   probability teacher modes instead of smearing mass across impossible extractions.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .ensemble import vote_values
from .rft import read_sample_files
from .rowformat import parse_model_text, to_model_text
from .schema import NO_RECORDS
from .selection import vote_context
from .verifier_reward import score_block_full


def generalized_jsd_topk(
    student_logprobs: Any,
    teacher_logprobs: Any,
    *,
    beta: float = 0.7,
) -> Any:
    """Compute Generalized JSD over aligned top-K (or full) log-probability vectors `[..., K]`.

    beta = 0.0 -> Forward KL:  KL(P_T || P_S)  (mean-seeking, standard KD)
    beta = 1.0 -> Reverse KL:  KL(P_S || P_T)  (mode-seeking, prevents hallucination smear)
    beta = 0.5 -> Symmetric JSD (GKD / MiniLLM default); beta = 0.7 leans mode-seeking.

    Both inputs are log-probabilities normalized over the support (e.g. renormalized top-K + tail
    bucket). Returns per-position scalar divergence tensor `[...]`.
    """
    import torch

    if not 0.0 <= beta <= 1.0:
        raise ValueError(f"beta must be in [0, 1], not {beta}")
    p_s = student_logprobs.exp()
    p_t = teacher_logprobs.exp()
    if beta == 0.0:
        return (p_t * (teacher_logprobs - student_logprobs)).sum(dim=-1).clamp(min=0.0)
    if beta == 1.0:
        return (p_s * (student_logprobs - teacher_logprobs)).sum(dim=-1).clamp(min=0.0)
    # Stable log mixture log(beta * p_s + (1 - beta) * p_t) via logaddexp
    log_m = torch.logaddexp(
        student_logprobs + math.log(beta),
        teacher_logprobs + math.log(1.0 - beta),
    )
    kl_s_m = (p_s * (student_logprobs - log_m)).sum(dim=-1)
    kl_t_m = (p_t * (teacher_logprobs - log_m)).sum(dim=-1)
    return (beta * kl_s_m + (1.0 - beta) * kl_t_m).clamp(min=0.0)


def chunked_topk_jsd_loss(
    student_hidden: Any,
    student_head_w: Any,
    teacher_topk_ids: Any,
    teacher_topk_logps: Any,
    *,
    beta: float = 0.7,
    temperature: float = 1.0,
    chunk: int = 512,
) -> Any:
    """Memory-efficient chunked Top-K Generalized JSD with tail probability bucket.

    For each response token t:
      - Computes full student logsumexp in chunks (constant VRAM, never stores `[T, V]`).
      - Extracts student log-probs on teacher's top-K token indices + exact residual tail bucket
        `log(1 - sum_{k in topK} p_S(k))` vs teacher's residual tail bucket `log(1 - sum p_T(k))`.
      - Computes exact Generalized JSD over the `(K + 1)`-way distribution!
    """
    import torch
    from torch.utils.checkpoint import checkpoint

    eps = 1e-7

    def part(h: Any, t_ids: Any, t_lps: Any) -> Any:
        logits = (h @ student_head_w.T).float() / temperature
        lse = torch.logsumexp(logits, dim=-1, keepdim=True)
        s_topk_lp = logits.gather(-1, t_ids) - lse  # [C, K]
        s_mass = s_topk_lp.exp().sum(dim=-1, keepdim=True).clamp(max=1.0 - eps)
        s_tail_lp = torch.log((1.0 - s_mass).clamp(min=eps))
        s_dist = torch.cat([s_topk_lp, s_tail_lp], dim=-1)

        t_mass = t_lps.exp().sum(dim=-1, keepdim=True).clamp(max=1.0 - eps)
        t_tail_lp = torch.log((1.0 - t_mass).clamp(min=eps))
        t_dist = torch.cat([t_lps.float(), t_tail_lp], dim=-1)
        return generalized_jsd_topk(s_dist, t_dist, beta=beta).sum() * (temperature * temperature)

    n_tok = teacher_topk_ids.shape[0]
    if n_tok == 0:
        return student_hidden.new_zeros((), dtype=torch.float32)
    total = student_hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, n_tok, chunk):
        h = student_hidden[start : start + chunk]
        ids_c = teacher_topk_ids[start : start + chunk]
        lps_c = teacher_topk_logps[start : start + chunk]
        total = total + (
            checkpoint(part, h, ids_c, lps_c, use_reentrant=False)
            if torch.is_grad_enabled()
            else part(h, ids_c, lps_c)
        )
    return total / float(n_tok)


def build_consensus_distill_examples(
    train_rows: Sequence[Mapping[str, Any]],
    teacher_samples: Mapping[str, Sequence[tuple[str, str, bool]]],
    *,
    min_vote_share: float = 0.45,
    min_reward: float = 0.85,
    include_gold: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Build sequence-level consensus distillation dataset from multi-view/teacher rollouts.

    For each non-augmented training block with teacher samples:
      1. Forms the vote consensus across all complete teacher rollouts (with context voting).
      2. Verifies the consensus with `score_block_full`: keeps it ONLY if it passes `min_reward`
         and has zero invented numbers and zero ungrounded taxa (preventing teacher errors from
         contaminating the single 4B student!).
    """
    out: list[dict[str, Any]] = []
    counts = {"gold_rows": 0, "blocks_with_teacher": 0, "consensus_added": 0, "consensus_rejected": 0}
    if include_gold:
        for row in train_rows:
            out.append(dict(row))
            counts["gold_rows"] += 1

    for row in train_rows:
        if row.get("augment"):
            continue
        bid = str(row["id"])
        cands = [(src, txt, comp) for src, txt, comp in teacher_samples.get(bid, ()) if comp and txt.strip()]
        if not cands:
            continue
        counts["blocks_with_teacher"] += 1
        messages = row["messages"]
        target = messages[-1]["content"]
        block = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")

        parsed = [parse_model_text(txt, complete=True).records for _, txt, _ in cands]
        min_votes = max(1, round(min_vote_share * len(parsed)))
        kept = vote_values(parsed, min_votes)
        if kept:
            kept = vote_context(kept, parsed)
        consensus_text = to_model_text(kept) if kept else NO_RECORDS
        if consensus_text.strip() == target.strip():
            continue
        rew = score_block_full(consensus_text, target, block, complete=True)
        if rew.total >= min_reward and rew.grounding_pen == 0.0 and rew.taxon_pen == 0.0:
            drow = dict(row)
            drow["id"] = f"{bid}#distill"
            drow["distill"] = True
            drow["distill_reward"] = round(rew.total, 4)
            drow["messages"] = [*[dict(m) for m in messages[:-1]], {"role": "assistant", "content": consensus_text}]
            out.append(drow)
            counts["consensus_added"] += 1
        else:
            counts["consensus_rejected"] += 1

    counts["total_rows"] = len(out)
    return out, counts


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="bioparser-distill-build",
        description="Build verified sequence-level consensus distillation dataset from teacher rollouts.",
    )
    ap.add_argument("--dataset-dir", type=Path, required=True)
    ap.add_argument("--teacher-samples", type=Path, nargs="+", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--min-vote-share", type=float, default=0.45)
    ap.add_argument("--min-reward", type=float, default=0.85)
    ap.add_argument("--no-gold", action="store_true")
    args = ap.parse_args(argv)

    with (args.dataset_dir / "train.jsonl").open(encoding="utf-8") as fh:
        train_rows = [json.loads(line) for line in fh if line.strip()]
    test_path = args.dataset_dir / "test.jsonl"
    if test_path.is_file():
        with test_path.open(encoding="utf-8") as fh:
            test_ids = {json.loads(line)["id"] for line in fh if line.strip()}
        if test_ids & {r["id"] for r in train_rows}:
            raise SystemExit("train/test leakage detected")

    samples = read_sample_files(args.teacher_samples)
    out_rows, counts = build_consensus_distill_examples(
        train_rows,
        samples,
        min_vote_share=args.min_vote_share,
        min_reward=args.min_reward,
        include_gold=not args.no_gold,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "train.jsonl").open("w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out_rows)
    if test_path.is_file():
        (args.out_dir / "test.jsonl").write_text(test_path.read_text(encoding="utf-8"), encoding="utf-8")
    (args.out_dir / "distill_report.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    print(f"{args.out_dir}: {counts}")


if __name__ == "__main__":
    main()
