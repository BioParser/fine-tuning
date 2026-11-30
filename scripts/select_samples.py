"""Select one output for each block from the outputs of scripts/vllm_predict.py --samples
(bioparser_ft.selection: MBR, or the vote of the outputs), in the format of bioparser-predict.

    uv run python scripts/select_samples.py --samples outputs/cv5/sRUN_f0/samples_test.jsonl \\
        --out outputs/cv5/RUN_mbr_f0/preds_test.jsonl --method mbr
    uv run python scripts/select_samples.py --samples ... --out ... --method vote --min-votes 3
    uv run python scripts/select_samples.py --samples A/samples_test.jsonl B/samples_test.jsonl \\
        --out ... --method vote --min-share 0.34

The first output of each block in a file is the greedy output; --without-greedy leaves it out. A block
with one output (a block that the decision calls NO_RECORDS) keeps its greedy output. With two or more
files (the runs of other seeds or models on the same blocks) the outputs of a block are pooled; a file
with one output for a block (its decision NO_RECORDS) counts with the weight of the file with the most
outputs, so each run has the same weight. --min-share gives the votes as a part of the pooled outputs
(round(share * outputs), at least 1): 3 of 9 is 0.34, 6 of 18 too.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from bioparser_ft.selection import select_text


def read_samples(path: Path) -> dict[str, dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return {item["id"]: item for item in map(json.loads, fh)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--samples", type=Path, nargs="+", required=True, help="the --samples-out files of vllm_predict.py"
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--method", choices=("mbr", "vote", "greedy", "sample"), required=True)
    ap.add_argument(
        "--min-votes", type=int, default=0, help="method vote: the outputs that must give a value"
    )
    ap.add_argument("--min-share", type=float, help="method vote: the votes as a part of the outputs")
    ap.add_argument(
        "--context",
        action="store_true",
        help="method vote: also the vote of the context fields (vote_context)",
    )
    ap.add_argument(
        "--without-greedy", action="store_true", help="select only from the outputs with a temperature"
    )
    ap.add_argument(
        "--max-samples", type=int, help="use only the first N outputs with a temperature of a file"
    )
    args = ap.parse_args()
    if args.method == "vote" and (args.min_votes > 0) == (args.min_share is not None):
        ap.error("method vote needs --min-votes or --min-share")
    files = [read_samples(p) for p in args.samples]
    lines = []
    for block in files[0]:
        parts = []
        for f in files:
            if block not in f:
                raise SystemExit(f"block {block} is not in all the samples files")
            texts, complete = f[block]["outputs"], f[block]["complete"]
            if args.max_samples is not None:
                texts, complete = texts[: 1 + args.max_samples], complete[: 1 + args.max_samples]
            if len(texts) > 1 and args.without_greedy:
                texts, complete = texts[1:], complete[1:]
            parts.append((texts, complete))
        width = max(len(t) for t, _ in parts)
        texts = [x for t, _ in parts for x in (t * width if len(t) == 1 else t)]
        complete = [x for t, c in parts for x in (c * width if len(t) == 1 else c)]
        if args.method == "greedy" or len(texts) == 1:
            index, text = 0, texts[0]
        elif args.method == "sample":  # the first output with a temperature: the score of one sample
            index = 0 if args.without_greedy else 1
            text = texts[index]
        else:
            votes = 0
            if args.method == "vote":
                votes = args.min_votes or max(1, round(args.min_share * len(texts)))
            text = select_text(texts, complete, args.method, votes, context=args.context)
            index = texts.index(text) if text in texts else -1
        lines.append(
            {
                "id": block,
                "output": text,
                # A vote text is a new text of whole records (rowformat.to_model_text): it is complete, as
                # in scripts/vllm_extract.py, also if one of the outputs was cut
                "complete": True if args.method == "vote" else (complete[index] if index >= 0 else True),
                "selected": index,
                "candidates": len(texts),
            }
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as out:
        out.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in lines)
    chosen = [x["selected"] for x in lines if x["candidates"] > 1]
    print(
        f"{args.out}: {len(lines)} blocks; {len(chosen)} with candidates; "
        f"selected the first candidate in {sum(i == 0 for i in chosen)}"
    )


if __name__ == "__main__":
    main()
