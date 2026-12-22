export API_KEY="replace-with-strong-random-secret"
export RAY_ADDRESS="auto"
export MODEL_PATH="/shared/models/Qwen3-VL-8B-Instruct"  # 或 HF repo ID
export GPU_COUNT=4
export RAY_PLACEMENT_STRATEGY=PACK
export ALLOW_HTTP_URLS=false   # 若仅接受 Base64 图片建议保持 false；需拉公网 URL 时设为 true
python scripts/serve_qwen3_vl.py