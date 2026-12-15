#!/usr/bin/env bash
# Parse PDFs with MinerU into the layout that the document model (document.py) reads.
#
#   scripts/parse_pdfs.sh [PDF_DIR] [OUT_DIR]      (defaults: fine_tuning_data/pdfs, fine_tuning_data/parsed)
#
# * MinerU runs in an isolated, version-pinned uv tool environment and never touches the
#   training venv (its packages are not compatible with the packages of Unsloth).
# * MINERU_VERSION must equal the version used in production. Otherwise the model is trained
#   on one markdown dialect and sees another at inference.
# * Output: one <pdf-stem>.zip per PDF with markdown.md, middle_json.json,
#   structured_content.json and images (verified for mineru-kit 4.1.6 and 4.2.3). Name PDFs like
#   the TSVs without the "ETS_" prefix so they pair automatically.
# * Since MinerU 4.2.2, a PDF that fails (damaged, encrypted, too large) does not stop the batch:
#   the other PDFs are parsed, MinerU prints "Batch finished: succeeded=.. failed=..", and this
#   script exits with an error. Older versions stopped at the first failure.
# * Local parsing only. Do NOT add --remote: it uploads the client's PDFs to mineru.net.
# * GPUS="0 1" starts one MinerU process for each GPU. Each process gets a part of the PDFs in
#   PDF_DIR (not in its subfolders). The standard tier runs its VLM in llama.cpp on Vulkan, so
#   GGML_VK_VISIBLE_DEVICES selects the GPU (CUDA_VISIBLE_DEVICES does not). The ONNX models
#   use the default GPU in all processes. The output does not change with the GPU.
# * First, bioparser-repair-fonts gives the symbol fonts of the Advent 3B2 typesetter the
#   characters that they draw (bioparser_ft/symbol_fonts.py: "a ¼ 0.05" -> "a = 0.05",
#   "10.0e13.1" -> "10.0–13.1"). MinerU parses these copies (a PDF without a change is a byte copy),
#   and $OUT_DIR/font_repair.json lists the changes. The copies are deleted at the end.
set -euo pipefail

MINERU_VERSION="${MINERU_VERSION:-4.2.3}"
TIER="${TIER:-standard}" # basic = local lightweight models; standard = also a local VLM
GPUS="${GPUS:-}"
PDF_DIR="${1:-fine_tuning_data/pdfs}"
OUT_DIR="${2:-fine_tuning_data/parsed}"

mkdir -p "$OUT_DIR"
PDF_DIR="$(cd -- "$PDF_DIR" && pwd)"
OUT_DIR="$(cd -- "$OUT_DIR" && pwd)"
REPAIRED_DIR="$(mktemp -d "${OUT_DIR%/}/.repaired.XXXXXX")"
MINERU_WORKDIR="$(mktemp -d "${OUT_DIR%/}/.mineru-work.XXXXXX")"
trap 'rm -rf "$REPAIRED_DIR" "$MINERU_WORKDIR"' EXIT INT TERM
uv run bioparser-repair-fonts "$PDF_DIR" "$REPAIRED_DIR" --report "$OUT_DIR/font_repair.json"
PDF_DIR="$REPAIRED_DIR"

cmd=(uvx --from "mineru==${MINERU_VERSION}" mineru-kit parse)
opts=(-o "$OUT_DIR" --format zip --tier "$TIER")
if command -v systemd-inhibit >/dev/null 2>&1; then # keep the machine awake for long batches
  cmd=(systemd-inhibit --what=idle --who=mineru --why="PDF parsing" "${cmd[@]}")
fi
if [ -z "$GPUS" ]; then
  (cd -- "$MINERU_WORKDIR" && "${cmd[@]}" "$PDF_DIR" "${opts[@]}")
else
  read -r -a gpus <<< "$GPUS"
  # The largest files first, in turn to each GPU, so that the parts have a similar size.
  mapfile -t pdfs < <(find "$PDF_DIR" -maxdepth 1 -type f -iname '*.pdf' -printf '%s\t%p\n' | sort -rn | cut -f2-)
  pids=()
  for i in "${!gpus[@]}"; do
    part=()
    for ((j = i; j < ${#pdfs[@]}; j += ${#gpus[@]})); do part+=("${pdfs[j]}"); done
    [ ${#part[@]} -gt 0 ] || continue
    log="$OUT_DIR/parse_gpu${gpus[i]}.log"
    echo "GPU ${gpus[i]}: ${#part[@]} PDF files, log $log"
    (
      cd -- "$MINERU_WORKDIR" && \
      GGML_VK_VISIBLE_DEVICES=${gpus[i]} CUDA_VISIBLE_DEVICES=${gpus[i]} \
        "${cmd[@]}" "${part[@]}" "${opts[@]}"
    ) > "$log" 2>&1 &
    pids+=($!)
  done
  failed=0
  for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
  grep -h "Batch finished" "$OUT_DIR"/parse_gpu*.log || true
  if [ "$failed" -ne 0 ]; then
    echo "MinerU did not parse all files. Find the errors in $OUT_DIR/parse_gpu*.log." >&2
    exit 1
  fi
fi
echo "Parsed into $OUT_DIR. Next: uv run bioparser-evidence"
