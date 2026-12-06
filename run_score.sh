#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
[[ -f "$ROOT/local.env" ]] && source "$ROOT/local.env"

export SPAG_EVAL_MANIFEST=${SPAG_EVAL_MANIFEST:-$ROOT/test_set/manifest.json}
export SPAG_GEN_DIR=${SPAG_GEN_DIR:-$ROOT/outputs/inference}
export SPAG_SCORE_DIR=${SPAG_SCORE_DIR:-$ROOT/outputs/scores}
PYTHON=${SPAG_METRICS_PYTHON:-${PYTHON:-python}}

cd "$ROOT"
exec "$PYTHON" code/tools/score_lora_multilingual.py \
  --manifest "$SPAG_EVAL_MANIFEST" \
  --generation "$SPAG_GEN_DIR" \
  --output "$SPAG_SCORE_DIR"
