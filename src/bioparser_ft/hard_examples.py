"""More copies of the hard training blocks (plan v4, step 3b): bioparser-hard-examples.

A hard block is a block that the models get wrong. In the cross-validation, each training block of a
fold is a test block of another fold, so the held-out outputs of the runs on that block show how hard
it is, without the test blocks of the fold (dpo.held_out_outputs). The reward of an output is the
verifier of DPO (dpo.block_verifier: the numbers F1 and the value_lenient F1 of its rows against the
target rows, minus the part of its numbers that are not in the block). A block with a mean reward
under --threshold gets --copies copies in the training split in all. The other splits stay.

    uv run bioparser-hard-examples --dataset-dir data/cv5/base_f0 --runs b4_s3407 b9_s3407 \\
        --out-dir data/cv5/hard_f0
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .dpo import Verifier, block_verifier, held_out_outputs


def block_rewards(
    rows: Sequence[Mapping[str, Any]], outputs: Mapping[str, Sequence[tuple[str, str]]], verify: Verifier
) -> dict[str, float]:
    """The mean reward of the held-out outputs of each training block that has outputs."""
    out: dict[str, float] = {}
    for row in rows:
        found = outputs.get(row["id"], [])
        if not found:
            continue
        messages = row["messages"]
        target = messages[-1]["content"]
        block = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        out[row["id"]] = sum(verify(output, target, block) for _, output in found) / len(found)
    return out


def upsample(
    rows: Sequence[dict[str, Any]], rewards: Mapping[str, float], threshold: float, copies: int
) -> list[dict[str, Any]]:
    """The rows, and after them the extra copies of the hard blocks (id "<id>~hard<n>", "hard": the
    mean reward). The training shuffles the rows."""
    extra = []
    for row in rows:
        reward = rewards.get(row["id"])
        if reward is not None and reward < threshold:
            for n in range(1, copies):
                extra.append({**row, "id": f"{row['id']}~hard{n}", "hard": round(reward, 4)})
    return [*rows, *extra]


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="bioparser-hard-examples", description=__doc__.split("\n\n")[0])
    ap.add_argument("--dataset-dir", type=Path, required=True, help="a cross-validation fold")
    ap.add_argument("--runs", nargs="+", required=True, help="the runs of scripts/cv_fold.sh")
    ap.add_argument("--runs-dir", type=Path, default=Path("outputs/cv5"))
    ap.add_argument("--threshold", type=float, default=0.7)
    ap.add_argument("--copies", type=int, default=2, help="the copies of a hard block in all")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)
    with (args.dataset_dir / "train.jsonl").open(encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh]
    rewards = block_rewards(rows, held_out_outputs(args.runs, args.runs_dir), block_verifier())
    out_rows = upsample(rows, rewards, args.threshold, args.copies)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "train.jsonl").open("w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out_rows)
    for extra in args.dataset_dir.iterdir():
        if extra.is_file() and extra.name != "train.jsonl":
            shutil.copy2(extra, args.out_dir / extra.name)
    hard = sum(r < args.threshold for r in rewards.values())
    print(
        f"{args.out_dir}: {len(rows)} training blocks, {len(rewards)} with held-out outputs, {hard} hard "
        f"(mean reward < {args.threshold}); {len(out_rows)} training rows"
    )
