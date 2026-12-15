"""Exact Delta-SVD LoRA Soup, Checkpoint SWA, and TIES/DARE-TIES adapter merging (CPU).

Naive averaging of LoRA weights ((avg B) @ (avg A)) introduces spurious cross-terms B_i @ A_j (i != j).
Instead, this module reconstructs each adapter's exact dense weight update:

    Delta_W_k = scale_k * (B_k @ A_k)

where scale_k = lora_alpha / sqrt(r) if use_rslora else lora_alpha / r, combines the deltas via
Linear Soup / SWA (`svd`), TIES-Merging (`ties`), or DARE-TIES (`dare_ties`), and projects the
merged delta back to rank `out_rank` via exact truncated SVD (optimal Frobenius approximation).

    uv run python -m bioparser_ft.soup --adapters run1/lora_adapter run2/lora_adapter \\
        --out outputs/soups/merged_adapter --method svd
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def _lora_scale(cfg: dict[str, Any]) -> float:
    r = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    return alpha / math.sqrt(r) if cfg.get("use_rslora") else alpha / r


def _ties_merge(deltas: list[Any], weights: list[float], density: float) -> Any:
    """TIES-Merging (Yadav et al., NeurIPS 2023): trim small entries, elect consensus sign, disjoint merge."""
    import torch

    trimmed: list[Any] = []
    for d in deltas:
        if density < 1.0:
            k = max(1, round(d.numel() * density))
            thresh = torch.topk(d.abs().reshape(-1), k, sorted=False).values.min()
            trimmed.append(torch.where(d.abs() >= thresh, d, torch.zeros_like(d)))
        else:
            trimmed.append(d)
    weighted_sum = sum((w * t for w, t in zip(weights, trimmed, strict=True)), torch.zeros_like(trimmed[0]))
    consensus = torch.sign(weighted_sum)
    agree_num = torch.zeros_like(weighted_sum)
    agree_den = torch.zeros_like(weighted_sum)
    for w, t in zip(weights, trimmed, strict=True):
        mask = (torch.sign(t) == consensus) & (t != 0)
        agree_num = agree_num + torch.where(mask, w * t, torch.zeros_like(t))
        agree_den = agree_den + torch.where(mask, torch.full_like(t, w), torch.zeros_like(t))
    return torch.where(agree_den > 0, agree_num / agree_den.clamp(min=1e-8), torch.zeros_like(weighted_sum))


def _dare_preprocess(deltas: list[Any], drop_rate: float, seed: int) -> list[Any]:
    """DARE (Yu et al., ICML 2024): randomly drop delta entries with probability drop_rate and rescale."""
    import torch

    if drop_rate <= 0.0:
        return deltas
    gen = torch.Generator().manual_seed(seed)
    keep_prob = 1.0 - drop_rate
    out: list[Any] = []
    for d in deltas:
        mask = (torch.rand(d.shape, generator=gen, dtype=torch.float32) < keep_prob).to(d.dtype)
        out.append(d * mask / keep_prob)
    return out


def merge_lora_adapters(
    adapters: Sequence[Path],
    out_dir: Path,
    *,
    weights: Sequence[float] | None = None,
    method: str = "svd",
    density: float = 0.7,
    dare_drop: float = 0.2,
    out_rank: int | None = None,
    seed: int = 3407,
) -> dict[str, Any]:
    """Merge 2+ PEFT LoRA adapters via exact Delta-SVD (`svd`, `ties`, or `dare_ties`) on CPU.

    Returns a summary report with per-method settings and singular-value energy retention.
    """
    import torch
    from safetensors.torch import load_file, save_file

    if len(adapters) < 2:
        raise ValueError(f"need at least 2 adapters to merge, got {len(adapters)}")
    if method not in ("svd", "ties", "dare_ties"):
        raise ValueError(f"unknown merge method {method!r}; use 'svd', 'ties', or 'dare_ties'")
    w_list = [1.0 / len(adapters)] * len(adapters) if weights is None else list(weights)
    if len(w_list) != len(adapters) or any(not math.isfinite(w) or w < 0 for w in w_list) or sum(w_list) <= 0:
        raise ValueError(
            "weights must match adapter count, be finite and non-negative, and have positive sum"
        )
    w_sum = sum(w_list)
    w_norm = [w / w_sum for w in w_list]

    configs = [json.loads((a / "adapter_config.json").read_text(encoding="utf-8")) for a in adapters]
    base_models = {c.get("base_model_name_or_path") for c in configs if c.get("base_model_name_or_path")}
    if len(base_models) > 1:
        raise ValueError(f"cannot merge adapters trained on different base models: {sorted(base_models)}")
    prompt_versions = set()
    for a in adapters:
        mp = a / "bioparser_ft.json"
        if mp.is_file():
            pv = json.loads(mp.read_text(encoding="utf-8")).get("prompt_version")
            if pv:
                prompt_versions.add(str(pv))
    if len(prompt_versions) > 1:
        raise ValueError(f"cannot merge adapters with different prompt_version: {sorted(prompt_versions)}")
    state_dicts = [load_file(str(a / "adapter_model.safetensors"), device="cpu") for a in adapters]
    scales = [_lora_scale(c) for c in configs]

    # Collect all adapted module prefixes ("...q_proj") across all adapters
    prefixes: set[str] = set()
    for sd in state_dicts:
        for key in sd:
            if key.endswith(".lora_A.weight"):
                prefixes.add(key[: -len(".lora_A.weight")])

    first_cfg = dict(configs[0])
    target_r = out_rank or max(int(c["r"]) for c in configs)
    first_cfg["r"] = target_r
    # Preserve effective scale of adapter 0 if rank changed
    if out_rank is not None and out_rank != int(configs[0]["r"]):
        if first_cfg.get("use_rslora"):
            first_cfg["lora_alpha"] = round(scales[0] * math.sqrt(target_r), 4)
        else:
            first_cfg["lora_alpha"] = round(scales[0] * target_r, 4)
    out_scale = _lora_scale(first_cfg)
    sqrt_scale = math.sqrt(out_scale)

    merged_sd: dict[str, Any] = {}
    energies: list[float] = []
    target_dtype = next(iter(state_dicts[0].values())).dtype

    for prefix in sorted(prefixes):
        ka, kb = f"{prefix}.lora_A.weight", f"{prefix}.lora_B.weight"
        if method == "svd":
            # Exact thin QR-SVD of sum_i (w_i * scale_i * B_i @ A_i) = B_cat @ A_cat:
            # avoids O(d_out * d_in^2) dense SVD (~100x faster on CPU, exact to float32 precision).
            b_blocks: list[Any] = []
            a_blocks: list[Any] = []
            for sd, sc, w_i in zip(state_dicts, scales, w_norm, strict=True):
                if ka in sd and kb in sd:
                    b_blocks.append(sd[kb].float() * (w_i * sc))
                    a_blocks.append(sd[ka].float())
            b_cat = torch.cat(b_blocks, dim=1)  # [d_out, sum_r]
            a_cat = torch.cat(a_blocks, dim=0)  # [sum_r, d_in]
            d_out, d_in = b_cat.shape[0], a_cat.shape[1]
            if b_cat.shape[1] < min(d_out, d_in):
                qb, rb = torch.linalg.qr(b_cat, mode="reduced")
                qa, ra = torch.linalg.qr(a_cat.T, mode="reduced")
                u_s, s, vh_s = torch.linalg.svd(rb @ ra.T, full_matrices=False)
                k = min(target_r, s.shape[0])
                u = qb @ u_s[:, :k]
                vh = vh_s[:k, :] @ qa.T
            else:
                u, s, vh = torch.linalg.svd(b_cat @ a_cat, full_matrices=False)
                k = min(target_r, s.shape[0])
                u, vh = u[:, :k], vh[:k, :]
        else:
            deltas: list[Any] = []
            ref_shape: tuple[int, int] | None = None
            for sd, sc in zip(state_dicts, scales, strict=True):
                if ka in sd and kb in sd:
                    delta = sc * (sd[kb].float() @ sd[ka].float())
                    ref_shape = (delta.shape[0], delta.shape[1])
                    deltas.append(delta)
                else:
                    deltas.append(None)
            assert ref_shape is not None
            d_out, d_in = ref_shape
            deltas = [d if d is not None else torch.zeros(ref_shape, dtype=torch.float32) for d in deltas]
            if method == "ties":
                combined = _ties_merge(deltas, w_norm, density)
            else:
                # Independent per-layer DARE seed so layers do not share identical dropout masks
                layer_seed = (
                    seed ^ int(hashlib.sha256(prefix.encode("utf-8")).hexdigest()[:8], 16)
                ) & 0x7FFFFFFF
                combined = _ties_merge(_dare_preprocess(deltas, dare_drop, layer_seed), w_norm, density)
            u, s, vh = torch.linalg.svd(combined, full_matrices=False)
            k = min(target_r, s.shape[0])
            u, vh = u[:, :k], vh[:k, :]

        total_energy = float((s * s).sum().item())
        kept_energy = float((s[:k] * s[:k]).sum().item())
        energies.append(kept_energy / total_energy if total_energy > 0 else 1.0)

        sqrt_s = torch.sqrt(s[:k])
        b_new = (u * sqrt_s.unsqueeze(0)) / sqrt_scale
        a_new = (sqrt_s.unsqueeze(1) * vh) / sqrt_scale
        if k < target_r:
            b_pad = torch.zeros((d_out, target_r), dtype=torch.float32)
            a_pad = torch.zeros((target_r, d_in), dtype=torch.float32)
            b_pad[:, :k] = b_new
            a_pad[:k, :] = a_new
            b_new, a_new = b_pad, a_pad
        merged_sd[ka] = a_new.to(target_dtype).contiguous()
        merged_sd[kb] = b_new.to(target_dtype).contiguous()

    # Copy non-LoRA keys if any (e.g. modules_to_save) averaged linearly
    extra_keys = {k for sd in state_dicts for k in sd if ".lora_A." not in k and ".lora_B." not in k}
    for key in sorted(extra_keys):
        present = [(w, sd[key].float()) for w, sd in zip(w_norm, state_dicts, strict=True) if key in sd]
        ws = sum(w for w, _ in present)
        merged_sd[key] = (sum(w * t for w, t in present) / ws).to(target_dtype).contiguous()

    from .infer import _write_atomic

    out_dir.mkdir(parents=True, exist_ok=True)
    # Copy tokenizer/processor/README metadata files from first adapter (never trainer/optimizer state)
    _SKIP_COPY = {
        "adapter_model.safetensors",
        "adapter_model.bin",
        "adapter_config.json",
        "bioparser_ft.json",
        "optimizer.pt",
        "scheduler.pt",
        "scaler.pt",
        "trainer_state.json",
        "training_args.bin",
    }
    same_dir = out_dir.resolve() == adapters[0].resolve()
    if not same_dir:
        for item in adapters[0].iterdir():
            if (
                item.is_file()
                and item.name not in _SKIP_COPY
                and not item.name.startswith("rng_state")
                and item.suffix not in (".pt", ".pth", ".bin")
            ):
                dst = out_dir / item.name
                if item.resolve() != dst.resolve():
                    shutil.copy2(item, dst)
    all_targets = sorted(
        {
            t
            for c in configs
            if isinstance(c.get("target_modules"), list)
            for t in c["target_modules"]
            if isinstance(t, str) and len(t) > 1
        }
    )
    if all_targets:
        first_cfg["target_modules"] = all_targets
    meta_path = adapters[0] / "bioparser_ft.json"
    meta_text = meta_path.read_text(encoding="utf-8") if meta_path.is_file() else None

    tmp_sf_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=out_dir, prefix=".adapter_model.", suffix=".tmp", delete=False
        ) as tf:
            tmp_sf_name = tf.name
        save_file(merged_sd, tmp_sf_name)
        os.replace(tmp_sf_name, out_dir / "adapter_model.safetensors")
        tmp_sf_name = None
    finally:
        if tmp_sf_name is not None:
            with contextlib.suppress(OSError):
                os.unlink(tmp_sf_name)
    _write_atomic(out_dir / "adapter_config.json", json.dumps(first_cfg, indent=2))

    report = {
        "method": method,
        "adapters": [str(a) for a in adapters],
        "weights": [round(w, 6) for w in w_norm],
        "out_rank": target_r,
        "modules": len(prefixes),
        "mean_svd_energy_retained": round(sum(energies) / max(1, len(energies)), 6),
        "min_svd_energy_retained": round(min(energies) if energies else 1.0, 6),
    }
    if meta_text is not None:
        meta = json.loads(meta_text)
        meta.pop("decision", None)  # Merged adapter must be re-calibrated fresh
        if isinstance(meta.get("config"), dict):
            meta["config"]["lora_r"] = int(first_cfg["r"])
            meta["config"]["lora_alpha"] = first_cfg["lora_alpha"]
            meta["config"]["use_rslora"] = bool(first_cfg.get("use_rslora", False))
            if all_targets:
                meta["config"]["target_modules"] = all_targets
        meta["soup"] = report
        _write_atomic(out_dir / "bioparser_ft.json", json.dumps(meta, indent=2, ensure_ascii=False))
    return report


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Merge PEFT LoRA adapters via exact Delta-SVD / TIES / DARE-TIES."
    )
    ap.add_argument("--adapters", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--weights", type=float, nargs="+", default=None)
    ap.add_argument("--method", choices=("svd", "ties", "dare_ties"), default="svd")
    ap.add_argument("--density", type=float, default=0.7)
    ap.add_argument("--dare-drop", type=float, default=0.2)
    ap.add_argument("--out-rank", type=int, default=None)
    ap.add_argument("--seed", type=int, default=3407)
    args = ap.parse_args(argv)
    rep = merge_lora_adapters(
        args.adapters,
        args.out,
        weights=args.weights,
        method=args.method,
        density=args.density,
        dare_drop=args.dare_drop,
        out_rank=args.out_rank,
        seed=args.seed,
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
