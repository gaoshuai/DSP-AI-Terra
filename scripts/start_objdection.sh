#!/usr/bin/env sh
set -eu

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
REPO_ROOT="$(dirname -- "$SCRIPT_DIR")"
cd "$REPO_ROOT"

# Authentication and model. A local checkpoint must be visible to the worker.
export API_KEY="${API_KEY:?Set API_KEY before starting the YOLO server}"
export DETECTION_ENGINE="${DETECTION_ENGINE:-yolo}"
export SERVICE_ID="${SERVICE_ID:-$DETECTION_ENGINE}"

# A replica uses one GPU, or zero for CPU inference.
export EXECUTION_MODE="${EXECUTION_MODE:-ray_actor}"
export RAY_ADDRESS="${RAY_ADDRESS:-auto}"
export RAY_PLACEMENT_STRATEGY="${RAY_PLACEMENT_STRATEGY:-PACK}"
export RAY_SHIP_CORE_MODULE="${RAY_SHIP_CORE_MODULE:-true}"
if [ "$EXECUTION_MODE" = "local" ]; then
    case "${YOLO_DEVICE:-cpu}" in
        cpu) export GPU_COUNT="${GPU_COUNT:-0}" ;;
        *) export GPU_COUNT="${GPU_COUNT:-1}" ;;
    esac
else
    export GPU_COUNT="${GPU_COUNT:-1}"
fi
export MIN_VRAM_GB="${MIN_VRAM_GB:-$GPU_COUNT}"
export CPU_CORES="${CPU_CORES:-2}"
export MEMORY_GB="${MEMORY_GB:-4}"

# HTTP listener, image sources, and timeouts.
export ALLOW_HTTP_URLS="${ALLOW_HTTP_URLS:-false}"
export HOST="${HOST:-127.0.0.1}"
export PORT="${PORT:-8001}"
export LOG_LEVEL="${LOG_LEVEL:-info}"
export REQUEST_TIMEOUT_SECONDS="${REQUEST_TIMEOUT_SECONDS:-120}"
export RAY_ALLOCATION_TIMEOUT="${RAY_ALLOCATION_TIMEOUT:-180}"
export RAY_RELEASE_TIMEOUT="${RAY_RELEASE_TIMEOUT:-45}"
export DRAIN_TIMEOUT="${DRAIN_TIMEOUT:-45}"
export CLEANUP_TIMEOUT="${CLEANUP_TIMEOUT:-45}"

printf '[INFO] Starting %s (%s, GPUs=%s) on %s:%s\n' \
    "$SERVICE_ID" "$EXECUTION_MODE" "$GPU_COUNT" "$HOST" "$PORT"
exec "${PYTHON_BIN:-python3}" "$SCRIPT_DIR/serve_objdection.py"
