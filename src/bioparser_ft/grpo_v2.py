"""Phase 4B: SAPO / GSPO RLVR with vLLM rollout importance sampling, frozen SFT KL, and R_full.

Fixes the five root causes that stalled legacy GRPO in grpo_server.py:
  1. Train-vs-vLLM off-policy mismatch: requests exact behavior log-probabilities (`logprobs=1`)
     from vLLM during rollout and applies exact Importance Sampling (IS) correction.
  2. Smooth trust-region gating:
     - `sapo` (Qwen SAPO, arXiv:2511.20347): temperature-controlled smooth sigmoid gate per token
       with asymmetric temperatures `tau_pos` (1.0) and `tau_neg` (1.05), eliminating hard-clip
       dead gradients and long-sequence collapse on hybrid DeltaNet/attention models.
     - `gspo` (Group Sequence Policy Optimization, arXiv:2507.18071): sequence-level geometric-mean
       importance ratio with DAPO Clip-Higher `[1 - eps_low, 1 + eps_high]`.
  3. True frozen SFT reference KL (`k3` unbiased KL estimator) via a lightweight CPU snapshot of
     the initial LoRA tensors (~80 MiB host RAM, 0.0 GiB extra VRAM, 100% compatible with Unsloth
     single-adapter fast kernels, never pulling toward untrained base weights!).
  4. Full-record anti-hacking verifier (`verifier_reward.score_block_full`): scores numbers,
     value_lenient, cell (all context columns), and record_lenient minus invented numbers,
     ungrounded taxa, format, truncation, and duplicate-spam penalties.
  5. Chunked per-token log-probabilities (`_chunked_weighted_logps`) reusing detached forward hidden
     states for `lp_pol` (eliminating redundant decoder forward passes) and never materializing
     `[T, 248320]` logits, fitting 32k-token extraction sequences comfortably on 1x RTX 3090 (24 GiB).

Usage:
    scripts/vllm_server.sh 1 8001 Qwen/Qwen3.5-4B "" --language-model-only
    CUDA_VISIBLE_DEVICES=0 uv run python -m bioparser_ft.grpo_v2 \\
        --adapter outputs/cv5/b4v2_s3407_f0/lora_adapter_swa \\
        --dataset-dir data/cv5/etsaug_f0 --server http://127.0.0.1:8001 \\
        --output-dir outputs/cv5/b4v2_sapo_f0 --loss-type sapo --beta-kl 0.02 --records-only
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import random
import shutil
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .grpo_server import (
    Sample,
    VllmServer,
    eligible_rows,
    group_advantages,
    records_only_rows,
    response_tokens,
    save_adapter,
)
from .verifier_reward import score_block_full


def sapo_token_weights(
    logp_policy: Sequence[float],
    logp_rollout: Sequence[float],
    advantage: float,
    *,
    tau_pos: float = 1.0,
    tau_neg: float = 1.05,
    max_log_ratio: float = 5.0,
) -> list[float]:
    """Exact per-token gradient multipliers `d L_SAPO / d log pi_theta(y_t)` (stop-gradient).

    For SAPO objective J_t = A * (4 / tau) * sigmoid(tau * (r_t - 1)) with r_t = pi_theta / pi_rollout:
        d(-J_t) / d(log pi_theta) = -A * r_t * 4 * s_t * (1 - s_t),
    where s_t = sigmoid(tau * (r_t - 1)). Notice at r_t == 1: s_t = 0.5 -> 4*s*(1-s) = 1.0!
    """
    tau = tau_pos if advantage >= 0.0 else tau_neg
    weights: list[float] = []
    for lp_pol, lp_rol in zip(logp_policy, logp_rollout, strict=True):
        diff = max(-max_log_ratio, min(max_log_ratio, lp_pol - lp_rol))
        r = math.exp(diff)
        z = max(-30.0, min(30.0, tau * (r - 1.0)))
        s = 1.0 / (1.0 + math.exp(-z))
        gate = 4.0 * s * (1.0 - s)
        weights.append(-advantage * r * gate)
    return weights


def gspo_token_weights(
    logp_policy: Sequence[float],
    logp_rollout: Sequence[float],
    advantage: float,
    *,
    eps_low: float = 3e-4,
    eps_high: float = 4e-4,
    max_log_ratio: float = 5.0,
) -> tuple[list[float], float]:
    """Sequence-level geometric-mean GSPO gradient weights (-A * s_i / |y_i|) + sequence ratio s_i."""
    n = max(1, len(logp_policy))
    mean_diff = sum(
        max(-max_log_ratio, min(max_log_ratio, lp - lr))
        for lp, lr in zip(logp_policy, logp_rollout, strict=True)
    ) / n
    s_i = math.exp(max(-max_log_ratio, min(max_log_ratio, mean_diff)))
    # Clipped sequence-level PPO/GSPO objective stops gradient when ratio exceeds trust region
    clipped = (advantage > 0.0 and s_i > 1.0 + eps_high) or (advantage < 0.0 and s_i < 1.0 - eps_low)
    w = 0.0 if clipped else (-advantage * s_i / n)
    return [w] * len(logp_policy), s_i


def k3_kl_grad_weights(
    logp_policy: Sequence[float],
    logp_ref: Sequence[float],
    *,
    beta_kl: float,
    max_log_ratio: float = 5.0,
) -> tuple[list[float], float]:
    """Exact per-token gradient `beta_kl * d(k3_KL)/d(log pi_theta)` and mean k3 KL value.

    k3_t = exp(logp_ref - logp_pol) - (logp_ref - logp_pol) - 1 >= 0.
    d(k3_t) / d(logp_pol) = 1 - exp(logp_ref - logp_pol).
    """
    if beta_kl <= 0.0 or not logp_policy:
        return [0.0] * len(logp_policy), 0.0
    grads: list[float] = []
    kl_sum = 0.0
    for lp_pol, lp_ref in zip(logp_policy, logp_ref, strict=True):
        delta = max(-max_log_ratio, min(max_log_ratio, lp_ref - lp_pol))
        ratio = math.exp(delta)
        kl_sum += ratio - delta - 1.0
        grads.append(beta_kl * (1.0 - ratio))
    return grads, kl_sum / len(logp_policy)


def _chunked_weighted_logps(
    hidden: Any,
    weight: Any,
    targets: Any,
    token_weights: Any,
    chunk: int = 1024,
) -> Any:
    """Compute sum_t token_weights[t] * log p(targets[t] | hidden[t]) in chunks (constant VRAM)."""
    import torch
    from torch.utils.checkpoint import checkpoint

    def part(h: Any, t: Any, w: Any) -> Any:
        logits = (h @ weight.T).float()
        lps = logits.gather(-1, t.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(logits, dim=-1)
        return (lps * w).sum()

    total = hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, targets.shape[0], chunk):
        h = hidden[start : start + chunk]
        t = targets[start : start + chunk]
        w = token_weights[start : start + chunk]
        total = total + (
            checkpoint(part, h, t, w, use_reentrant=False) if torch.is_grad_enabled() else part(h, t, w)
        )
    return total


def _chunked_logps_from_hidden_no_grad(
    hidden: Any,
    weight: Any,
    targets: Any,
    chunk: int = 1024,
) -> list[float]:
    """Compute exact per-token log p(targets[t] | hidden[t]) under torch.no_grad() in chunks."""
    import torch

    out: list[float] = []
    with torch.no_grad():
        h_det = hidden.detach()
        for s in range(0, targets.shape[0], chunk):
            h = h_det[s : s + chunk]
            t = targets[s : s + chunk]
            logits = (h @ weight.T).float()
            lps = logits.gather(-1, t.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(logits, dim=-1)
            out.extend(float(v) for v in lps.cpu().tolist())
    return out


def _token_logps_no_grad(
    model: Any,
    prompt_ids: list[int],
    response_ids: list[int],
    chunk: int = 1024,
) -> list[float]:
    """Compute exact per-token log p(y_t | x, y_<t) under torch.no_grad() in chunks."""
    import torch

    from .dpo import _decoder_and_head

    decoder, head = _decoder_and_head(model)
    device = head.weight.device
    ids = torch.tensor([prompt_ids + response_ids], device=device)
    with torch.no_grad():
        hidden = decoder(input_ids=ids, use_cache=False).last_hidden_state[0]
        start = len(prompt_ids) - 1
        targets = ids[0, len(prompt_ids) :]
        return _chunked_logps_from_hidden_no_grad(
            hidden[start : start + targets.shape[0]], head.weight, targets, chunk
        )


def _snapshot_params_cpu(params: Sequence[Any]) -> list[Any]:
    """Clone trainable LoRA tensors to host RAM (preserves GPU Parameter objects & AdamW state)."""
    return [p.detach().cpu().clone() for p in params]


def _restore_params_inplace(params: Sequence[Any], snapshot: Sequence[Any]) -> None:
    """Copy a CPU snapshot back into GPU Parameter tensors in-place under torch.no_grad()."""
    import torch

    with torch.no_grad():
        for p, src in zip(params, snapshot, strict=True):
            p.copy_(src.to(device=p.device, dtype=p.dtype))


def _sample_groups_with_logprobs(
    server: VllmServer,
    adapter: str,
    batch: Sequence[Mapping[str, Any]],
    *,
    samples: int,
    temperature: float,
    max_seq_length: int,
    seed: int,
    min_p: float = 0.0,
    top_p: float = 1.0,
) -> list[list[Sample]]:
    def one(i: int) -> list[Sample]:
        row = batch[i]
        max_tokens = min(max_seq_length - len(row["prompt"]), int(row["n_target"] * 1.5) + 256)
        if max_tokens <= 0:
            return [Sample(text="", tokens=[], cut=True) for _ in range(samples)]
        return server.sample(
            adapter,
            row["prompt"],
            samples,
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed + i,
            min_p=min_p,
            top_p=top_p,
            return_logprobs=True,
        )

    with ThreadPoolExecutor(max(1, len(batch))) as pool:
        return list(pool.map(one, range(len(batch))))


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="bioparser-grpo-v2",
        description="SAPO/GSPO RLVR with vLLM IS correction, frozen SFT KL, and R_full verifier.",
    )
    ap.add_argument("--adapter", type=Path, required=True, help="initial SFT/RFT/SimPO lora_adapter")
    ap.add_argument("--dataset-dir", type=Path, required=True, help="fold dataset dir (train.jsonl)")
    ap.add_argument("--server", default="http://127.0.0.1:8001")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--loss-type", choices=("sapo", "gspo"), default="sapo")
    ap.add_argument("--tau-pos", type=float, default=1.0, help="SAPO positive-advantage gate temperature")
    ap.add_argument("--tau-neg", type=float, default=1.05, help="SAPO negative-advantage gate temperature")
    ap.add_argument("--beta-kl", type=float, default=0.02, help="k3 KL weight to frozen SFT reference adapter")
    ap.add_argument("--samples", type=int, default=8, help="group size G per prompt")
    ap.add_argument("--prompts", type=int, default=4, help="prompts per optimizer step")
    ap.add_argument("--steps", type=int, default=40, help="total optimizer steps (0: one pass)")
    ap.add_argument("--save-every", type=int, default=10)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--min-p", type=float, default=0.2)
    ap.add_argument("--top-p", type=float, default=1.0, help="nucleus sampling top_p (set 0.90 with --min-p 0 for MTP)")
    ap.add_argument("--records-only", action="store_true")
    ap.add_argument("--learning-rate", type=float, default=3e-6)
    ap.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant")
    ap.add_argument("--scale-advantages", action="store_true")
    ap.add_argument("--max-prompt-tokens", type=int, default=16384)
    ap.add_argument("--max-target-tokens", type=int, default=6144)
    ap.add_argument("--max-seq-length", type=int, default=32768)
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=3407)
    args = ap.parse_args(argv)

    import torch

    from .chat import text_tokenizer
    from .decision import RECORDS_START, records_start_tokens
    from .dpo import _decoder_and_head
    from .grpo import load_trainable_adapter, without_decision

    torch.manual_seed(args.seed)
    start = time.perf_counter()
    server = VllmServer(args.server)
    server.wait()
    model, processor, meta = load_trainable_adapter(args.adapter, args.max_seq_length)
    params = [q for q in model.parameters() if q.requires_grad]
    # Keep a frozen CPU snapshot (~80 MiB) of the initial SFT LoRA weights for exact k3 KL
    # without adding a second PEFT adapter (0.0 GiB extra VRAM; 100% Unsloth-safe).
    ref_snapshot: list[Any] | None = _snapshot_params_cpu(params) if args.beta_kl > 0.0 else None

    meta = without_decision(meta)
    tok = text_tokenizer(processor)
    with (args.dataset_dir / "train.jsonl").open(encoding="utf-8") as fh:
        raw_train = [json.loads(line) for line in fh if line.strip()]
    test_path = args.dataset_dir / "test.jsonl"
    if test_path.is_file():
        train_ids = {str(r.get("article_id", "")) for r in raw_train if r.get("article_id")}
        with test_path.open(encoding="utf-8") as fh:
            test_ids = {str(json.loads(line).get("article_id", "")) for line in fh if line.strip()}
        leak = train_ids & test_ids
        if leak:
            raise SystemExit(f"fold leakage in {args.dataset_dir}: shared articles {sorted(leak)[:5]}")
    rows = eligible_rows(raw_train, processor, args.max_prompt_tokens, args.max_target_tokens)
    if args.records_only:
        rows = records_only_rows(rows, RECORDS_START, records_start_tokens(tok))
    if not rows:
        raise SystemExit(f"{args.dataset_dir}: no eligible blocks fit max_prompt/max_target token limits")
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    steps = args.steps or math.ceil(len(rows) / args.prompts)
    print(
        f"RLVR ({args.loss_type}, beta_kl={args.beta_kl}): {len(rows)} blocks; "
        f"{steps} steps of {args.prompts}x{args.samples}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(params, lr=args.learning_rate, weight_decay=0.0)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    work = args.output_dir / "adapters"
    log = (args.output_dir / "rlvr_log.jsonl").open("w", encoding="utf-8")
    current = "sft_init"
    server.load_adapter(current, args.adapter)

    rl_info = {
        "loss_type": args.loss_type,
        "sft_adapter": str(args.adapter),
        "dataset_dir": str(args.dataset_dir),
        "blocks": len(rows),
        "tau_pos": args.tau_pos,
        "tau_neg": args.tau_neg,
        "beta_kl": args.beta_kl,
        "samples": args.samples,
        "prompts": args.prompts,
        "temperature": args.temperature,
        "min_p": args.min_p,
        "top_p": args.top_p,
        "records_only": args.records_only,
        "learning_rate": args.learning_rate,
        "lr_schedule": args.lr_schedule,
        "seed": args.seed,
    }

    try:
        for step in range(steps):
            if args.lr_schedule == "cosine" and steps > 1:
                frac = step / max(1, steps - 1)
                cur_lr = args.learning_rate * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr
            batch = [rows[(step * args.prompts + i) % len(rows)] for i in range(args.prompts)]
            model.eval()
            t0 = time.perf_counter()
            drawn = _sample_groups_with_logprobs(
                server,
                current,
                batch,
                samples=args.samples,
                temperature=args.temperature,
                max_seq_length=args.max_seq_length,
                seed=args.seed + 1000 * step,
                min_p=args.min_p,
                top_p=args.top_p,
            )
            sample_seconds = time.perf_counter() - t0

            groups = []
            trained: list[tuple[Mapping[str, Any], Sample, float]] = []
            for row, samples in zip(batch, drawn, strict=True):
                rewards = [
                    score_block_full(
                        row.get("prefix", "") + s.text, row["target"], row["block"], complete=not s.cut
                    ).total
                    for s in samples
                ]
                # Compute zero-mean group baseline strictly over non-cut completions that enter the update
                kept_pairs = [(s, r) for s, r in zip(samples, rewards, strict=True) if not s.cut]
                kept_advs = (
                    group_advantages([r for _, r in kept_pairs], scale=args.scale_advantages)
                    if len(kept_pairs) >= 2
                    else None
                )
                groups.append((row, samples, rewards, kept_advs))
                if kept_advs is not None:
                    for (s, _), a in zip(kept_pairs, kept_advs, strict=True):
                        if a != 0.0:
                            trained.append((row, s, a))
            responses = [response_tokens(s, tok) for _, s, _ in trained]
            total_tokens = max(1, sum(len(r) for r in responses))
            n_trained = max(1, len(trained))
            kl_values: list[float] = []
            mean_is_ratios: list[float] = []

            decoder, head = _decoder_and_head(model)
            device = head.weight.device

            # 1. Batch frozen SFT reference log-probs once per step via fast in-place weight swap
            lp_ref_list: list[list[float] | None] = [None] * len(trained)
            if ref_snapshot is not None and trained:
                cur_snapshot = _snapshot_params_cpu(params)
                _restore_params_inplace(params, ref_snapshot)
                model.eval()
                try:
                    for idx, ((row, _, _), resp) in enumerate(zip(trained, responses, strict=True)):
                        lp_ref_list[idx] = _token_logps_no_grad(model, row["prompt"], resp, args.chunk)
                finally:
                    _restore_params_inplace(params, cur_snapshot)

            # 2. Single forward+backward pass per response: reuse detached hidden states for exact lp_pol
            model.train()
            for idx, ((row, sample, adv), resp) in enumerate(zip(trained, responses, strict=True)):
                ids = torch.tensor([row["prompt"] + resp], device=device)
                hidden = decoder(input_ids=ids, use_cache=False).last_hidden_state[0]
                start_pos = len(row["prompt"]) - 1
                targets = ids[0, len(row["prompt"]) :]
                resp_hidden = hidden[start_pos : start_pos + targets.shape[0]]

                lp_pol = _chunked_logps_from_hidden_no_grad(resp_hidden, head.weight, targets, args.chunk)

                # Use exact vLLM behavior logprobs if lengths match; fall back to lp_pol on EOS mismatch
                if len(sample.token_logprobs) == len(resp):
                    lp_rol = list(sample.token_logprobs)
                elif len(sample.token_logprobs) + 1 == len(resp):
                    lp_rol = [*sample.token_logprobs, lp_pol[-1]]
                else:
                    lp_rol = lp_pol

                if args.loss_type == "sapo":
                    pg_w = sapo_token_weights(
                        lp_pol, lp_rol, adv, tau_pos=args.tau_pos, tau_neg=args.tau_neg
                    )
                    mean_r = sum(
                        math.exp(max(-5.0, min(5.0, a - b))) for a, b in zip(lp_pol, lp_rol, strict=True)
                    ) / max(1, len(lp_pol))
                    mean_is_ratios.append(mean_r)
                else:
                    pg_w, seq_r = gspo_token_weights(lp_pol, lp_rol, adv)
                    mean_is_ratios.append(seq_r)

                lp_ref = lp_ref_list[idx]
                if lp_ref is not None:
                    kl_w, kl_mean = k3_kl_grad_weights(lp_pol, lp_ref, beta_kl=args.beta_kl)
                    kl_values.append(kl_mean)
                else:
                    kl_w = [0.0] * len(resp)

                pg_denom = total_tokens if args.loss_type == "sapo" else n_trained
                combined_w = torch.tensor(
                    [pw / pg_denom + kw / total_tokens for pw, kw in zip(pg_w, kl_w, strict=True)],
                    device=device,
                    dtype=torch.float32,
                )
                loss = _chunked_weighted_logps(resp_hidden, head.weight, targets, combined_w, args.chunk)
                loss.backward()

            norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0)) if trained else 0.0
            if trained:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            all_rewards = [r for _, _, rewards, _ in groups for r in rewards]
            all_samples = [s for _, samples, _, _ in groups for s in samples]
            entry = {
                "step": step + 1,
                "of": steps,
                "reward": round(sum(all_rewards) / len(all_rewards), 4),
                "best_of_group": round(sum(max(r) for _, _, r, _ in groups) / len(groups), 4),
                "groups_skipped": sum(a is None for *_, a in groups),
                "cut": sum(s.cut for s in all_samples),
                "mean_kl": round(sum(kl_values) / len(kl_values), 5) if kl_values else 0.0,
                "mean_is_ratio": round(sum(mean_is_ratios) / len(mean_is_ratios), 4) if mean_is_ratios else 1.0,
                "trained": len(trained),
                "grad_norm": round(norm, 4),
                "sample_seconds": round(sample_seconds),
                "seconds": round(time.perf_counter() - start),
            }
            log.write(json.dumps(entry) + "\n")
            log.flush()
            print(entry, flush=True)

            if trained:
                new = f"step{step + 1}"
                model.save_pretrained(str(work / new))
                shutil.copy2(args.adapter / "adapter_config.json", work / new / "adapter_config.json")
                server.load_adapter(new, work / new)
                server.unload_adapter(current)
                if current != "sft_init":
                    shutil.rmtree(work / current, ignore_errors=True)
                current = new
            if args.save_every and (step + 1) % args.save_every == 0 and step + 1 < steps:
                keep = args.output_dir / f"lora_adapter_step{step + 1}"
                save_adapter(model, args.adapter, keep, {**meta, "rlvr": {**rl_info, "steps": step + 1}})
    finally:
        log.close()
        with contextlib.suppress(Exception):
            server.unload_adapter(current)
        shutil.rmtree(work, ignore_errors=True)

    out = args.output_dir / "lora_adapter"
    save_adapter(model, args.adapter, out, {**meta, "rlvr": {**rl_info, "steps": steps}})
    print(f"saved {out}")


if __name__ == "__main__":
    main()
