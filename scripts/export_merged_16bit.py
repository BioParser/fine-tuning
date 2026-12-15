"""Export a single LoRA adapter (SWA / Thin QR-SVD Soup / RFT) into a standalone
merged_16bit Qwen3.5 checkpoint with bioparser_ft.json and preserved MTP weights for single-model deployment.

Usage:
    CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 uv run --offline python scripts/export_merged_16bit.py \
        --adapter outputs/final/b4v3_final/lora_adapter_soup \
        --out outputs/final/b4v3_final/merged_16bit
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoModelForImageTextToText, AutoProcessor

from bioparser_ft.infer import read_training_metadata, weights_metadata
from bioparser_ft.io_utils import restrict_dir_permissions
from bioparser_ft.train import merged_metadata

log = logging.getLogger(__name__)


def _load_extra_mtp_tensors(
    base_name: str, revision: str | None, dtype: torch.dtype
) -> dict[str, torch.Tensor]:
    """Load any base-checkpoint MTP tensors (e.g. Qwen3.5 `mtp.*`) omitted by AutoModelForImageTextToText."""
    snap_dir = Path(snapshot_download(base_name, revision=revision, local_files_only=True))
    extra: dict[str, torch.Tensor] = {}
    for sf in sorted(snap_dir.glob("*.safetensors")):
        with safe_open(sf, framework="pt", device="cpu") as fh:
            for k in fh.keys():  # noqa: SIM118
                if k.startswith("mtp."):
                    extra[k] = fh.get_tensor(k).to(dtype=dtype)
    return extra


def merge_lora_inplace(base: torch.nn.Module, adapter_dir: Path) -> int:
    """Apply every LoRA (lora_A, lora_B) weight delta directly onto base nn.Linear weights in fp32."""
    acfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    r = int(acfg["r"])
    alpha = float(acfg["lora_alpha"])
    use_rslora = bool(acfg.get("use_rslora", False))
    scale = alpha / math.sqrt(r) if use_rslora else alpha / r

    tensors = load_file(str(adapter_dir / "adapter_model.safetensors"))
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for k, v in tensors.items():
        if ".lora_A." in k:
            prefix = k.split(".lora_A.", 1)[0]
            pairs.setdefault(prefix, {})["A"] = v
        elif ".lora_B." in k:
            prefix = k.split(".lora_B.", 1)[0]
            pairs.setdefault(prefix, {})["B"] = v
        else:
            raise ValueError(f"unexpected adapter tensor key: {k}")

    modules = dict(base.named_modules())
    merged_count = 0
    for prefix, ab in pairs.items():
        if "A" not in ab or "B" not in ab:
            raise ValueError(f"incomplete LoRA pair for {prefix}")
        mod_name = prefix
        for strip in ("base_model.model.", "base_model."):
            if mod_name.startswith(strip):
                mod_name = mod_name[len(strip) :]
                break
        if mod_name not in modules:
            raise KeyError(f"adapter target module not found in base model: {mod_name}")
        mod = modules[mod_name]
        weight = getattr(mod, "weight", None)
        if not isinstance(weight, torch.Tensor):
            raise TypeError(f"module {mod_name} has no tensor weight")
        a = ab["A"].to(device=weight.device, dtype=torch.float32)
        b = ab["B"].to(device=weight.device, dtype=torch.float32)
        delta = (b @ a) * scale
        if delta.shape != weight.shape:
            raise ValueError(f"shape mismatch on {mod_name}: delta {delta.shape} != weight {weight.shape}")
        with torch.no_grad():
            weight.copy_((weight.float() + delta).to(dtype=weight.dtype))
        merged_count += 1
    return merged_count


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Merge a single LoRA adapter into a standalone 16-bit model.")
    ap.add_argument("--adapter", type=Path, required=True, help="source LoRA adapter directory")
    ap.add_argument("--out", type=Path, required=True, help="output directory for merged_16bit model")
    ap.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.out.resolve() == args.adapter.resolve():
        raise SystemExit(f"--out ({args.out}) must not overwrite --adapter ({args.adapter})")

    meta = read_training_metadata(args.adapter)
    if meta is None:
        raise SystemExit(f"{args.adapter}: missing bioparser_ft.json")
    cfg = meta.get("config") or {}
    base_name = str(cfg["model_name"])
    revision = meta.get("base_model_commit") or cfg.get("model_revision")
    torch_dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16

    base = AutoModelForImageTextToText.from_pretrained(
        base_name,
        revision=revision,
        dtype=torch_dtype,
        device_map="cpu",
        local_files_only=True,
    )
    n_merged = merge_lora_inplace(base, args.adapter)
    processor = AutoProcessor.from_pretrained(str(args.adapter), local_files_only=True)

    state_dict = {k: v.detach().cpu() for k, v in base.state_dict().items()}
    mtp_tensors = _load_extra_mtp_tensors(base_name, revision, torch_dtype)
    for k, v in mtp_tensors.items():
        state_dict.setdefault(k, v)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Stage into a sibling temporary directory so an OOM/disk-full crash never destroys existing weights.
    stage_dir = Path(tempfile.mkdtemp(prefix=f".{args.out.name}.", suffix=".tmp", dir=args.out.parent))
    try:
        base.save_pretrained(
            str(stage_dir), state_dict=state_dict, safe_serialization=True, max_shard_size="10GB"
        )
        processor.save_pretrained(str(stage_dir))
        out_meta = {
            **merged_metadata(meta),
            "merged_from_adapter": str(args.adapter),
            "merged_lora_modules": n_merged,
            "preserved_mtp_tensors": len(mtp_tensors),
            **weights_metadata(stage_dir),
        }
        if cfg.get("load_in_4bit"):
            out_meta.pop("decision", None)
        (stage_dir / "bioparser_ft.json").write_text(
            json.dumps(out_meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        restrict_dir_permissions(stage_dir)
        if not args.out.exists():
            os.replace(stage_dir, args.out)
        else:
            written_names = {p.name for p in stage_dir.iterdir()}
            for item in stage_dir.iterdir():
                dst = args.out / item.name
                if dst.is_dir():
                    shutil.rmtree(dst)
                os.replace(item, dst)
            for old_sf in args.out.glob("*.safetensors*"):
                if old_sf.name not in written_names:
                    old_sf.unlink()
            restrict_dir_permissions(args.out)
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)
    log.info(
        "merged_16bit model saved to %s (%d LoRA modules merged in fp32 -> %s, %d MTP tensors preserved)",
        args.out,
        n_merged,
        args.dtype,
        len(mtp_tensors),
    )


if __name__ == "__main__":
    main()
