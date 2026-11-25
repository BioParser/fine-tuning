"""Write a dataset of the block model again in another output format (schema.OUTPUT_FORMATS): the
same blocks and records, the system prompt and the targets of the new format.

    uv run python scripts/derive_format.py --src data/cv5/base_f0 --dst data/cv5/ktx_f0 --format keyed_taxon

The script stops if a system prompt is not the prompt of the source format, or if a new target does
not give the same records as the old target (rowformat.parse_model_text). bioparser-build-dataset
--format gives the same result from the articles; this script keeps the blocks of an existing split.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bioparser_ft.rowformat import parse_model_text, to_model_text
from bioparser_ft.schema import NO_RECORDS, OUTPUT_FORMATS, system_prompt


def derive_row(row: dict, output_format: str) -> dict:
    """A dataset row in the new format."""
    old_format = row.get("output_format")
    if row.get("task", "records") != "records" or row.get("two_step"):
        raise SystemExit(f"{row['id']}: only rows of the records task without two steps")
    messages = [dict(m) for m in row["messages"]]
    old_prompt = system_prompt(row["prompt"], output_format=old_format)
    new_prompt = system_prompt(row["prompt"], output_format=output_format)
    for m in messages:
        if m["role"] == "system":
            if m["content"] != old_prompt:
                raise SystemExit(f"{row['id']}: the system prompt is not the prompt of {old_format}")
            m["content"] = new_prompt
    target = messages[-1]["content"]
    if target.strip() != NO_RECORDS:
        records = parse_model_text(target).records
        new = to_model_text(records, output_format)
        if parse_model_text(new).records != records:
            raise SystemExit(f"{row['id']}: the new target gives other records")
        messages[-1]["content"] = new
    return {**row, "messages": messages, "output_format": output_format}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--format", choices=OUTPUT_FORMATS, required=True)
    args = ap.parse_args()
    args.dst.mkdir(parents=True, exist_ok=False)
    for split in ("train", "val", "test"):
        src = args.src / f"{split}.jsonl"
        if not src.is_file():
            continue
        with src.open(encoding="utf-8") as fh:
            rows = [derive_row(json.loads(line), args.format) for line in fh]
        with (args.dst / f"{split}.jsonl").open("w", encoding="utf-8") as out:
            out.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        print(f"{args.dst / split}.jsonl: {len(rows)} rows")
    report_path = args.src / "build_report.json"
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        report["output_format"] = args.format
        report["derived_from"] = str(args.src)
        (args.dst / "build_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
