#!/usr/bin/env sh
set -eu

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
export DETECTION_ENGINE=unet
export MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to a trained U-Net TorchScript checkpoint}"
export EXECUTION_MODE="${EXECUTION_MODE:-local}"
export PORT="${PORT:-8002}"
exec sh "$SCRIPT_DIR/start_objdection.sh"
