#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
[[ -f "$ROOT/local.env" ]] && source "$ROOT/local.env"

export SPAG_QWEN_BASE=${SPAG_QWEN_BASE:-Qwen/Qwen-Image}
export SPAG_LORA_CKPT=${SPAG_LORA_CKPT:-$ROOT/checkpoint/model.safetensors}
export SPAG_EVAL_MANIFEST=${SPAG_EVAL_MANIFEST:-$ROOT/samples/inference/multilingual/manifest.json}
export SPAG_OUTPUT_DIR=${SPAG_OUTPUT_DIR:-$ROOT/outputs/inference}
PYTHON=${PYTHON:-python}

cd "$ROOT"
exec "$PYTHON" code/tools/run_lora_multilingual_generation.py \
  --manifest "$SPAG_EVAL_MANIFEST" --output "$SPAG_OUTPUT_DIR"
