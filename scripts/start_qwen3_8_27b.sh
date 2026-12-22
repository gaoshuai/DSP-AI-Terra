#!/usr/bin/env sh
set -eu
if (set -o pipefail 2>/dev/null); then
    set -o pipefail
fi

# 切换到仓库根目录，确保相对路径与模块分发一致（兼容 sh/dash 与 bash）
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

# ==============================================================================
# 1. 必填安全与模型路径配置（上线前请替换为真实值）
# ==============================================================================
export API_KEY="${API_KEY:-replace-with-strong-random-secret}"
export MODEL_PATH="${MODEL_PATH:-/mnt/sdg-test}"   # 本地共享挂载目录或 HF Repo ID
export SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen3.8-27b}"
export SERVICE_ID="${SERVICE_ID:-qwen3-8-27b}"
export MODEL_TYPE="${MODEL_TYPE:-vlm}"                          # 多模态填 vlm；纯文本填 llm

# ==============================================================================
# 2. Ray 集群与 GPU 算力拓扑（按实际机器规格三选一）
#    - 方案 A (默认): 单机 4x24G (L40S/A10/4090) -> GPU_COUNT=4, MIN_VRAM_GB=24
#    - 方案 B: 单机 2x80G (A100/H100)            -> GPU_COUNT=2, MIN_VRAM_GB=48
#    - 方案 C: 单机 4x80G 高吞吐长上下文         -> GPU_COUNT=4, MIN_VRAM_GB=80, MAX_MODEL_LEN=32768
#    - 远端 Head 直连: RAY_ADDRESS="ray://<HEAD_IP>:10001"
#    - 集群内节点连接: RAY_ADDRESS="<HEAD_IP>:6379" 或 "auto"
# ==============================================================================
export RAY_ADDRESS="${RAY_ADDRESS:-172.17.0.2:6379}"
export RAY_PLACEMENT_STRATEGY="${RAY_PLACEMENT_STRATEGY:-PACK}" # 单机多卡优先 PACK / STRICT_PACK
export RAY_SHIP_CORE_MODULE="${RAY_SHIP_CORE_MODULE:-true}"     # 自动通过 runtime_env 分发 core 包
export EXECUTION_MODE="${EXECUTION_MODE:-ray_actor}"

export GPU_COUNT="${GPU_COUNT:-4}"
export MIN_VRAM_GB="${MIN_VRAM_GB:-24}"
export VRAM_REQUIREMENT_MODE="${VRAM_REQUIREMENT_MODE:-per_gpu}"
export CPU_CORES="${CPU_CORES:-16}"
export MEMORY_GB="${MEMORY_GB:-96}"

# ==============================================================================
# 3. vLLM 推理引擎与安全参数
# ==============================================================================
export MODEL_DTYPE="${MODEL_DTYPE:-bfloat16}"
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
export GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.88}"
export MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
export MAX_IMAGES="${MAX_IMAGES:-4}"
export ALLOW_HTTP_URLS="${ALLOW_HTTP_URLS:-false}"              # 仅允许 Base64 图片；需拉公网 URL 时改 true
export TRUST_REMOTE_CODE="${TRUST_REMOTE_CODE:-false}"          # 若集群 vLLM 未原生内置 qwen3.8 可改 true
export WARMUP_ENABLED="${WARMUP_ENABLED:-false}"                # 待 vllm_engine 预热图改 64x64 后可设 true
export ENABLE_THINKING="${ENABLE_THINKING:-true}"               # 默认开启思考模式；可设为 false 关闭并在请求级覆盖
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"  # 关闭 FlashInfer JIT 采样，避免低版本 nvcc 报 --compress-mode=size 错误
# 若集群节点安装了 CUDA 12.8+ 且希望启用 FlashInfer JIT，可指定 CUDA_HOME 并设 VLLM_USE_FLASHINFER_SAMPLER=1：
# export CUDA_HOME="/usr/local/cuda-12.8"
# 若 24GB 显卡加载时显存吃紧，可取消下一行注释以关闭 CUDA Graph：
# export ENFORCE_EAGER=true

# ==============================================================================
# 4. 服务监听、并发背压与优雅停机超时
# ==============================================================================
export HOST="${HOST:-0.0.0.0}"
export PORT="${PORT:-8000}"
export LOG_LEVEL="${LOG_LEVEL:-INFO}"
export MAX_CONCURRENT_REQUESTS="${MAX_CONCURRENT_REQUESTS:-32}"
export QUEUE_WAIT_TIMEOUT_SECONDS="${QUEUE_WAIT_TIMEOUT_SECONDS:-5}"
export REQUEST_TIMEOUT_SECONDS="${REQUEST_TIMEOUT_SECONDS:-180}"
export RAY_ALLOCATION_TIMEOUT="${RAY_ALLOCATION_TIMEOUT:-180}"
export WARMUP_TIMEOUT="${WARMUP_TIMEOUT:-300}"
export DRAIN_TIMEOUT="${DRAIN_TIMEOUT:-45}"
export CLEANUP_TIMEOUT="${CLEANUP_TIMEOUT:-45}"

# ==============================================================================
# 5. 启动前预检（远端 ray:// 模式下模型目录在远端 Worker 上，跳过本机路径校验）
# ==============================================================================
case "${RAY_ADDRESS}" in
    ray://*)
        ;;
    *)
        case "${MODEL_PATH}" in
            /*)
                if [ ! -d "${MODEL_PATH}" ]; then
                    echo "[ERROR] 本地模型目录不存在: ${MODEL_PATH}" >&2
                    exit 1
                fi
                ;;
        esac
        ;;
esac

echo "[INFO] Starting ${SERVED_MODEL_NAME} (type=${MODEL_TYPE}, tp=${GPU_COUNT}, strategy=${RAY_PLACEMENT_STRATEGY}, ray=${RAY_ADDRESS}) on ${HOST}:${PORT} ..."

# 使用 exec 替换当前 shell 进程，确保 SIGTERM / SIGINT 直接送达 uvicorn 触发优雅排空与 PG 回收
exec python3 "${REPO_ROOT}/scripts/serve_qwen3_vl.py"
