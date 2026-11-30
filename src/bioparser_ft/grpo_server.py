"""GRPO of a block-model adapter, with a vLLM server for the samples (plan v4, step 5).

Each step takes --prompts training blocks. The vLLM server (scripts/vllm_server.sh: the image
vllm/vllm-openai of the BioParser service) writes --samples outputs for each block with the current
adapter. The verifier of DPO gives each output its reward (dpo.block_verifier: the mean of the
numbers F1 and the value_lenient F1 of its rows against the target rows, minus the part of its
numbers that are not in the block; -1 for an output that is not records and not NO_RECORDS).

* The advantage of an output is its reward minus the mean reward of its group (the outputs of one
  block), as in Dr. GRPO; with --scale-advantages also divided by the standard deviation of the
  group (GRPO). A group with the same reward for all its outputs gives no signal: it is skipped
  (dynamic sampling, as in DAPO).
* An output that the length limit cut has no end, so it is not trained (it is masked).
* The loss is the policy gradient of one update on fresh samples: the importance ratio is 1, so the
  clip of PPO has no effect. It is -sum_i A_i * log p(output_i) / (the tokens of the trained outputs
  of the step): the token-level mean of DAPO, without a length bias for each output. There is no KL
  term (as in DAPO): the LoRA adapter and a small learning rate keep the model near the SFT model.
* After each step the trainer saves the adapter, and the server loads it under a new name (runtime
  LoRA loading); the old adapter is unloaded.
* With --records-only, GRPO trains only the blocks with records, and each output starts after the token
  "ref", as in the calibrated decision of scripts/vllm_predict.py: there the threshold on P("no") decides
  NO_RECORDS, and the outputs of the other blocks start with "ref". So GRPO does not train the
  decision. With --temperature 1.0 --min-p 0.2 the outputs are those of the sample vote.

The log-probabilities come from dpo._sequence_logps (chunked, one sequence in memory at a time).

    scripts/vllm_server.sh 1 8001          # GPU 1: the server
    CUDA_VISIBLE_DEVICES=0 uv run bioparser-grpo-vllm --adapter outputs/cv5/b4_s3407_f0/lora_adapter \\
        --dataset-dir data/cv5/base_f0 --server http://127.0.0.1:8001 --output-dir outputs/cv5/b4_grpo_f0
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
import urllib.request
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

HOST_ROOT = Path(__file__).resolve().parents[2]  # The project folder; the server sees it as /project


@dataclass(frozen=True)
class Sample:
    text: str
    tokens: list[int]
    cut: bool  # The length limit stopped the output
    token_logprobs: tuple[float, ...] = ()  # Behavior-policy log p_vllm(y_t) when logprobs=True


class VllmServer:
    """The parts of the OpenAI-compatible API of a vLLM server that GRPO needs (stdlib only)."""

    def __init__(self, url: str, timeout: float = 3600.0, container_root: str = "/project") -> None:
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.container_root = container_root

    def _post(self, path: str, body: Mapping[str, Any]) -> Any:
        request = urllib.request.Request(
            self.url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            text = response.read().decode()
        return json.loads(text) if text.strip().startswith(("{", "[")) else text

    def wait(self, seconds: float = 900.0) -> None:
        """Wait until the server answers on /health."""
        end = time.monotonic() + seconds
        while True:
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=10) as response:
                    if response.status == 200:
                        return
            except OSError:
                pass
            if time.monotonic() > end:
                raise TimeoutError(f"{self.url}: no answer on /health in {seconds} s")
            time.sleep(5)

    def container_path(self, path: Path) -> str:
        """The path of a file of the project in the container of the server."""
        return f"{self.container_root}/{path.resolve().relative_to(HOST_ROOT)}"

    def _model_list(self) -> list[dict[str, Any]]:
        with urllib.request.urlopen(self.url + "/v1/models", timeout=60) as response:
            return list(json.loads(response.read())["data"])

    def models(self) -> list[str]:
        """The names of the models on the server: the base model and the loaded adapters."""
        return [m["id"] for m in self._model_list()]

    def base_model(self) -> str:
        """The name of the base model of the server: the model without a parent (an adapter has the
        base model as its parent). For the outputs of the model without fine-tuning."""
        bases = [str(m["id"]) for m in self._model_list() if not m.get("parent")]
        if len(bases) != 1:
            raise RuntimeError(f"{self.url}: not one base model: {bases}")
        return bases[0]

    def load_adapter(self, name: str, path: Path) -> None:
        """Load an adapter under a name. A name that is already loaded (for example by a client that
        stopped before it unloaded it) is unloaded first, so the name has this adapter."""
        if name in self.models():
            self.unload_adapter(name)
        self._post("/v1/load_lora_adapter", {"lora_name": name, "lora_path": self.container_path(path)})

    def unload_adapter(self, name: str) -> None:
        self._post("/v1/unload_lora_adapter", {"lora_name": name})

    def first_token_probability(self, model: str, prompt: list[int], token: str) -> float:
        """The probability of a token (its text) as the first generated token after the prompt, from
        the top 20 log-probabilities of the server (0 if it is not in them)."""
        reply = self._post(
            "/v1/completions",
            {"model": model, "prompt": prompt, "max_tokens": 1, "temperature": 0, "logprobs": 20},
        )
        top = reply["choices"][0]["logprobs"]["top_logprobs"][0]
        return math.exp(top[token]) if token in top else 0.0

    def sample(
        self,
        model: str,
        prompt: list[int],
        n: int,
        *,
        temperature: float,
        max_tokens: int,
        seed: int,
        min_p: float = 0.0,
        top_p: float = 1.0,
        logit_bias: Mapping[int, float] | None = None,
        return_logprobs: bool = False,
    ) -> list[Sample]:
        """n outputs for the token ids of a prompt. min_p: a token with a probability under min_p times
        the probability of the most probable token is not sampled (0: no limit). logit_bias: a value
        added to the logits of these tokens at each step (-100 forbids a token). return_logprobs: request
        exact per-token behavior log-probabilities for IS-corrected RLVR (SAPO/GSPO)."""
        body: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "n": n,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "seed": seed,
            "return_token_ids": True,
            "skip_special_tokens": True,
        }
        if min_p > 0:
            body["min_p"] = min_p
        if logit_bias:
            body["logit_bias"] = {str(token): bias for token, bias in logit_bias.items()}
        if return_logprobs:
            body["logprobs"] = 1
        reply = self._post("/v1/completions", body)
        out = []
        for choice in sorted(reply["choices"], key=lambda c: c["index"]):
            tokens = choice.get("token_ids") or []
            raw_lps = (choice.get("logprobs") or {}).get("token_logprobs") or []
            token_lps = tuple(float(lp) if lp is not None else 0.0 for lp in raw_lps)
            out.append(
                Sample(
                    text=choice["text"],
                    tokens=list(tokens),
                    cut=choice.get("finish_reason") == "length",
                    token_logprobs=token_lps,
                )
            )
        return out


def response_tokens(sample: Sample, tok: Any) -> list[int]:
    """The token ids of an output that stopped at EOS, with that EOS (it is part of the answer). The
    ids of the server, else the ids of the text (the tokenizer of the training)."""
    ids = list(sample.tokens) or tok(sample.text, add_special_tokens=False)["input_ids"]
    eos = tok.eos_token_id
    return ids if ids and ids[-1] == eos else [*ids, eos]


def group_advantages(
    rewards: Sequence[float], *, scale: bool = False, eps: float = 1e-6
) -> list[float] | None:
    """r - mean of the rewards of one group (as in Dr. GRPO), or (r - mean) / std with scale=True (as
    in GRPO). None if all the rewards are the same. The reward is continuous, so a division by the
    std makes a very small difference (0.70 against 0.69) as large as a large one."""
    mean = sum(rewards) / len(rewards)
    std = math.sqrt(sum((r - mean) ** 2 for r in rewards) / len(rewards))
    if std < eps:
        return None
    return [(r - mean) / std if scale else r - mean for r in rewards]


def sample_groups(
    server: VllmServer,
    adapter: str,
    batch: Sequence[Mapping[str, Any]],
    *,
    samples: int,
    temperature: float,
    max_seq_length: int,
    seed: int,
    min_p: float = 0.0,
) -> list[list[Sample]]:
    """The outputs of each block of a step. The requests go to the server at the same time, so that
    the server batches all the outputs of the step. The token limit of an output is 1.5 times its
    target and 256 tokens, within the sequence length. min_p as in VllmServer.sample."""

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
        )

    with ThreadPoolExecutor(max(1, len(batch))) as pool:
        return list(pool.map(one, range(len(batch))))


def eligible_rows(
    rows: Sequence[Mapping[str, Any]], processor: Any, max_prompt_tokens: int, max_target_tokens: int
) -> list[dict[str, Any]]:
    """The training blocks of the dataset (not the simulated examples) with the prompt tokens (as in
    the SFT: chat.render_prompt), the target and the block text, within the limits."""
    from .chat import render_prompt, text_tokenizer

    tok = text_tokenizer(processor)
    out = []
    for row in rows:
        if row.get("augment") or row.get("task", "records") != "records":
            continue
        messages = row["messages"]
        prompt = tok(render_prompt(processor, messages), add_special_tokens=False)["input_ids"]
        target = messages[-1]["content"]
        n_target = len(tok(target, add_special_tokens=False)["input_ids"])
        if len(prompt) <= max_prompt_tokens and n_target <= max_target_tokens:
            block = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
            out.append(
                {"id": row["id"], "prompt": prompt, "target": target, "block": block, "n_target": n_target}
            )
    return out


def records_only_rows(
    rows: Sequence[Mapping[str, Any]], prefix: str, prefix_tokens: list[int]
) -> list[dict[str, Any]]:
    """The rows of the blocks with records (the target is not NO_RECORDS), with the prompt tokens and
    the tokens of the prefix ("ref" of the calibrated decision) at the end of the prompt. The prefix is
    kept in the row: the reward reads the prefix and the output together."""
    from .schema import NO_RECORDS

    return [
        {**row, "prompt": [*row["prompt"], *prefix_tokens], "prefix": prefix}
        for row in rows
        if row["target"].strip() != NO_RECORDS
    ]


def save_adapter(model: Any, sft_adapter: Path, out: Path, meta: Mapping[str, Any]) -> None:
    """A complete adapter folder for bioparser-predict: the files of the SFT adapter (tokenizer,
    adapter_config.json), the trained LoRA weights, and bioparser_ft.json with the GRPO settings."""
    if out.resolve() == sft_adapter.resolve():
        raise ValueError(f"output adapter path {out} must differ from input adapter {sft_adapter}")
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(sft_adapter, out)
    model.save_pretrained(str(out))
    shutil.copy2(sft_adapter / "adapter_config.json", out / "adapter_config.json")
    (out / "bioparser_ft.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="bioparser-grpo-vllm", description="GRPO with a vLLM server.")
    ap.add_argument("--adapter", type=Path, required=True, help="the SFT lora_adapter")
    ap.add_argument("--dataset-dir", type=Path, required=True, help="the fold (its train.jsonl)")
    ap.add_argument("--server", default="http://127.0.0.1:8001")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--samples", type=int, default=8, help="the outputs of each block (the group)")
    ap.add_argument("--prompts", type=int, default=4, help="the blocks of each step")
    ap.add_argument("--steps", type=int, default=0, help="0: one pass over the blocks")
    ap.add_argument(
        "--save-every",
        type=int,
        default=0,
        help="also keep the adapter after each N steps (lora_adapter_stepN)",
    )
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument(
        "--min-p",
        type=float,
        default=0.0,
        help="no token under min_p times the probability of the most probable token (0: no limit)",
    )
    ap.add_argument(
        "--records-only",
        action="store_true",
        help='only the blocks with records; each output starts after the token "ref" (the calibrated decision)',
    )
    ap.add_argument("--learning-rate", type=float, default=5e-6)
    ap.add_argument(
        "--scale-advantages", action="store_true", help="divide the advantages by the std of the group"
    )
    ap.add_argument("--max-prompt-tokens", type=int, default=16384)
    ap.add_argument("--max-target-tokens", type=int, default=6144)
    ap.add_argument("--max-seq-length", type=int, default=32768)
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=3407)
    args = ap.parse_args(argv)

    import torch

    from .chat import text_tokenizer
    from .decision import RECORDS_START, records_start_tokens
    from .dpo import _sequence_logps, block_verifier
    from .grpo import load_trainable_adapter, without_decision

    torch.manual_seed(args.seed)
    start = time.perf_counter()
    server = VllmServer(args.server)
    server.wait()
    model, processor, meta = load_trainable_adapter(args.adapter, args.max_seq_length)
    meta = without_decision(meta)  # The GRPO adapter is calibrated again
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
        f"{len(rows)} blocks fit the limits; {steps} steps of {args.prompts} blocks x {args.samples} outputs"
    )
    verify = block_verifier()
    params = [q for q in model.parameters() if q.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.learning_rate, weight_decay=0.0)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    work = args.output_dir / "adapters"
    log = (args.output_dir / "grpo_log.jsonl").open("w", encoding="utf-8")
    current = "sft"
    server.load_adapter(current, args.adapter)
    grpo_info = {
        "sft_adapter": str(args.adapter),
        "dataset_dir": str(args.dataset_dir),
        "blocks": len(rows),
        **{
            k: getattr(args, k)
            for k in (
                "samples",
                "prompts",
                "temperature",
                "min_p",
                "records_only",
                "learning_rate",
                "scale_advantages",
                "seed",
            )
        },
    }
    try:
        for step in range(steps):
            batch = [rows[(step * args.prompts + i) % len(rows)] for i in range(args.prompts)]
            model.eval()
            sample_seconds = time.perf_counter()
            drawn = sample_groups(
                server,
                current,
                batch,
                samples=args.samples,
                temperature=args.temperature,
                max_seq_length=args.max_seq_length,
                seed=args.seed + 1000 * step,
                min_p=args.min_p,
            )
            groups = []
            trained: list[tuple[Mapping[str, Any], Sample, float]] = []
            for row, samples in zip(batch, drawn, strict=True):
                rewards = [
                    verify(row.get("prefix", "") + s.text, row["target"], row["block"]) for s in samples
                ]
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
            sample_seconds = time.perf_counter() - sample_seconds
            model.train()
            responses = [response_tokens(s, tok) for _, s, _ in trained]
            total_tokens = max(1, sum(len(r) for r in responses))
            for (row, _, a), response in zip(trained, responses, strict=True):
                logp = _sequence_logps(model, row["prompt"], response, args.chunk)
                (-a * logp / total_tokens).backward()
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
                "tokens": round(sum(len(s.tokens) for s in all_samples) / len(all_samples)),
                "trained": len(trained),
                "grad_norm": round(norm, 4),
                "sample_seconds": round(sample_seconds),
                "seconds": round(time.perf_counter() - start),
            }
            log.write(json.dumps(entry) + "\n")
            log.flush()
            print(entry, flush=True)
            if trained:  # The server gets the new adapter for the next step
                new = f"step{step + 1}"
                model.save_pretrained(str(work / new))
                shutil.copy2(args.adapter / "adapter_config.json", work / new / "adapter_config.json")
                server.load_adapter(new, work / new)
                server.unload_adapter(current)
                if current != "sft":
                    shutil.rmtree(work / current, ignore_errors=True)
                current = new
            if args.save_every and (step + 1) % args.save_every == 0 and step + 1 < steps:
                keep = args.output_dir / f"lora_adapter_step{step + 1}"
                save_adapter(model, args.adapter, keep, {**meta, "grpo": {**grpo_info, "steps": step + 1}})
    finally:
        log.close()
        shutil.rmtree(work, ignore_errors=True)
    out = args.output_dir / "lora_adapter"
    save_adapter(model, args.adapter, out, {**meta, "grpo": {**grpo_info, "steps": steps}})
    print(f"saved {out}")
