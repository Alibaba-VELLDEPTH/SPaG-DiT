#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
[[ -f "$ROOT/local.env" ]] && source "$ROOT/local.env"

CODE_DIR=$ROOT/code
export SPAG_QWEN_BASE=${SPAG_QWEN_BASE:-Qwen/Qwen-Image}
export SPAG_TRAIN_MANIFEST=${SPAG_TRAIN_MANIFEST:?set SPAG_TRAIN_MANIFEST to the training JSON}
export SPAG_TEST_MANIFEST=${SPAG_TEST_MANIFEST:-$ROOT/test_set/manifest.json}
export SPAG_TRAIN_OUTPUT_DIR=${SPAG_TRAIN_OUTPUT_DIR:-$ROOT/outputs/training}
PYTHON=${PYTHON:-python}
export PYTHONPATH=$CODE_DIR${PYTHONPATH:+:$PYTHONPATH}

cd "$ROOT"
exec "$PYTHON" "$CODE_DIR/train.py" \
  --config-file "$CODE_DIR/configs/spag_dit_train.py"
