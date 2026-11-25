"""Select one output for each block from the outputs of scripts/vllm_predict.py --samples
(bioparser_ft.selection: MBR, or the vote of the outputs), in the format of bioparser-predict.

    uv run python scripts/select_samples.py --samples outputs/cv5/sRUN_f0/samples_test.jsonl \\
        --out outputs/cv5/RUN_mbr_f0/preds_test.jsonl --method mbr
    uv run python scripts/select_samples.py --samples ... --out ... --method vote --min-votes 5

The first output of each block is the greedy output; --without-greedy leaves it out. A block without
the outputs of --samples (a block that the decision calls NO_RECORDS) keeps its greedy output.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bioparser_ft.selection import select_text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--samples", type=Path, required=True, help="the --samples-out file of vllm_predict.py")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--method", choices=("mbr", "vote", "greedy", "sample"), required=True)
    ap.add_argument(
        "--min-votes", type=int, default=0, help="method vote: the outputs that must give a value"
    )
    ap.add_argument(
        "--without-greedy", action="store_true", help="select only from the outputs with a temperature"
    )
    args = ap.parse_args()
    lines = []
    with args.samples.open(encoding="utf-8") as fh:
        for line in fh:
            item = json.loads(line)
            texts, complete = item["outputs"], item["complete"]
            if len(texts) > 1 and args.without_greedy:
                texts, complete = texts[1:], complete[1:]
            if args.method == "greedy" or len(texts) == 1:
                index = 0
                text = texts[0]
            elif args.method == "sample":  # the first output with a temperature: the score of one sample
                index = 1 if not args.without_greedy else 0
                text = texts[index]
            else:
                text = select_text(texts, complete, args.method, args.min_votes)
                index = texts.index(text) if text in texts else -1
            lines.append(
                {
                    "id": item["id"],
                    "output": text,
                    "complete": complete[index] if index >= 0 else all(complete),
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
