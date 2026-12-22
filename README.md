# DSP AI Inference Engine

Run Qwen vision-language chat, object detection, or U-Net segmentation through FastAPI. The examples below use Linux shell commands.

## Container layout

The examples match this layout inside the container. Run the commands from `/root/code/DSP-AI-InferEngine`. Model checkpoints and test images are kept alongside the checkout.

```text
/root/code/
├── DSP-AI-InferEngine/
│   ├── README.md
│   ├── scripts/
│   └── src/
├── image/
│   ├── bus.jpg
│   └── soda_cans.png
└── models/
    ├── grounding-dino-tiny/
    ├── sam2.1_t.pt
    └── yolo26n.pt
```

```sh
cd /root/code/DSP-AI-InferEngine
```

## Set up Python

Use a Python 3 environment compatible with the backend you plan to run. Create one with:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install fastapi uvicorn 'pydantic>=2' pillow httpx
```

Install the backend dependencies in the same environment. For Ray deployments, install the model dependencies on the workers too.

| Backend | Dependencies |
| --- | --- |
| YOLO26 or SAM 2.1 | `python -m pip install ultralytics` |
| Grounding DINO | `python -m pip install torch torchvision transformers` |
| WeVisOne-VL | Use the separate Conda environment in [Run WeVisOne-VL](#run-wevisone-vl). |
| Qwen | Install a model-compatible vLLM build and Ray using the [vLLM installation guide](https://docs.vllm.ai/en/stable/getting_started/installation/) and [Ray installation guide](https://docs.ray.io/en/latest/ray-overview/installation.html). |

In the server terminal, set a private API key:

```sh
export API_KEY='replace-with-your-own-secret'
```

Use the same key in the test terminal. The Python clients read `/root/gougou.jpg` and generate a red test image if the file is missing. To use the bus photo with either client, copy `../image/bus.jpg` to `/root/gougou.jpg`. The detection examples below also show how to send a photo directly from `../image/`.

## Run YOLO, SAM, Grounding DINO, or WeVisOne

The detection service exposes `POST /v1/detections` on port `8001`. Run one launcher command at a time in the server terminal. Stop the current backend with Ctrl+C before starting another on the same port. These commands use the checkpoints already staged in `../models/`.

```sh
MODEL_PATH=../models/yolo26n.pt \
  DETECTION_ENGINE=yolo EXECUTION_MODE=local GPU_COUNT=0 sh scripts/start_objdection.sh

MODEL_PATH=../models/sam2.1_t.pt \
  DETECTION_ENGINE=sam EXECUTION_MODE=local GPU_COUNT=0 sh scripts/start_objdection.sh

HF_HUB_OFFLINE=1 MODEL_PATH=../models/grounding-dino-tiny \
  DETECTION_ENGINE=grounding_dino EXECUTION_MODE=local GPU_COUNT=0 sh scripts/start_objdection.sh
```

| Backend | Default checkpoint | Results |
| --- | --- | --- |
| `yolo` | `yolo26n.pt` | Labeled boxes and confidence scores. |
| `sam` | `sam2.1_t.pt` | Unlabeled regions with boxes and polygon outlines. |
| `grounding_dino` | `IDEA-Research/grounding-dino-tiny` | Boxes and scores for the supplied categories. |
| `wevisone` | `tencent/WeVisOne-VL-2B` | Boxes for the supplied categories with `null` confidence. |

After Uvicorn reports that startup is complete, open a second terminal in the same host or container. Activate the environment and set the same `API_KEY`. Run the command for your backend:

```sh
# YOLO or SAM
curl -fsS http://127.0.0.1:8001/readyz &&
  curl -fsS -H "Authorization: Bearer $API_KEY" -H 'Content-Type: image/jpeg' \
    --data-binary @../image/bus.jpg http://127.0.0.1:8001/v1/detections

# Grounding DINO or WeVisOne on the soda-can photo
curl -fsS http://127.0.0.1:8001/readyz &&
  curl -fsS -H "Authorization: Bearer $API_KEY" -H 'Content-Type: image/png' \
    --data-binary @../image/soda_cans.png \
    'http://127.0.0.1:8001/v1/detections?labels=soda%20can&confidence=0.25'
```

If you copied the bus photo to `/root/gougou.jpg`, you can also run `python scripts/test_objdection.py`. Prefix it with `LABELS='bus,person'` for Grounding DINO or WeVisOne. For the soda-can photo, Grounding DINO returned 31 individual cans and one tray-level box at `0.25`. Exclude the tray box when counting cans.

For a local GPU, set `EXECUTION_MODE=local GPU_COUNT=1 YOLO_DEVICE=cuda:0`. PyTorch must see that GPU inside the server environment. To use an existing Ray cluster, install Ray and set `EXECUTION_MODE=ray_actor RAY_ADDRESS=auto GPU_COUNT=1`, or use the Ray head address. Each detector instance uses up to one GPU. Set `PORT` on the server and `BASE_URL` on the client if you need another port.

## Run WeVisOne-VL

Install Tencent's package in a separate Python 3.12 Conda environment. The install requires access to GitHub and a Python package index. [Tencent installation guide](https://github.com/Tencent/WeVisOne-VL#-installation)

```sh
conda create -y -n wevisone python=3.12 pip
conda run -n wevisone python -m pip install \
  'git+https://github.com/Tencent/WeVisOne-VL.git' fastapi uvicorn httpx
conda run -n wevisone python -c 'from wevisone_vl import WeVisOneVL; print("WeVisOne import OK")'
```

Download the checkpoint from the [Hugging Face files page](https://huggingface.co/tencent/WeVisOne-VL-2B/tree/main) and upload it to `../models/WeVisOne-VL-2B/`. Keep `model.safetensors`, `mask_decoder.pt`, `config.json`, `generation_config.json`, `processor_config.json`, `tokenizer.json`, `tokenizer_config.json`, and `chat_template.jinja` together in that directory. From the project root, with `API_KEY` set and port `8001` available, run:

```sh
HF_HUB_OFFLINE=1 MODEL_PATH=../models/WeVisOne-VL-2B \
  DETECTION_ENGINE=wevisone EXECUTION_MODE=local GPU_COUNT=1 \
  conda run --no-capture-output -n wevisone sh scripts/start_objdection.sh
```

Once startup completes, open a second terminal in the same container and run the soda-can test. Enter the key used in the server terminal when prompted:

```bash
cd /root/code/DSP-AI-InferEngine
read -rsp 'Server API key: ' API_KEY
printf '\n'
export API_KEY
curl -fsS http://127.0.0.1:8001/readyz && printf '\n' &&
  curl -fsS -H "Authorization: Bearer $API_KEY" -H 'Content-Type: image/png' \
    --data-binary @../image/soda_cans.png \
    'http://127.0.0.1:8001/v1/detections?labels=soda%20can'
```

In the offline local GPU test, WeVisOne returned 31 boxes labeled `soda can` for the 1430 × 804 image, matching the 31 visible cans. The response uses `null` for `class_id` and `confidence`.

## Run U-Net segmentation

Install PyTorch and TorchVision in the inference environment:

```sh
python -m pip install torch torchvision
```

Supply a trained U-Net exported with TorchScript. For example, with your trained PyTorch model already loaded as `model`, export a checkpoint for 256 × 256 RGB input:

```python
import torch

example = torch.zeros(1, 3, 256, 256)
torch.jit.trace(model.cpu().eval(), example).save("unet.ts")
```

The export must accept an RGB float32 tensor in `[0, 1]` with shape `[1, 3, size, size]` and return a logits tensor `[1, classes, height, width]`. Choose weights that expect this preprocessing, or include any additional normalization in the exported model. Set `UNET_INPUT_SIZE` to match the export.

```sh
MODEL_PATH=/shared/models/unet.ts UNET_INPUT_SIZE=256 sh scripts/start_segmentation.sh
```

The launcher defaults to local CPU on port `8002`. It supports the same local CUDA and Ray resource settings as the detection launcher. With the same API key in a second terminal, send a JPEG:

```sh
curl -fsS http://127.0.0.1:8002/readyz &&
  curl -fsS -H "Authorization: Bearer $API_KEY" -H 'Content-Type: image/jpeg' \
    --data-binary @/root/gougou.jpg http://127.0.0.1:8002/v1/segmentations > segmentation.json
python -c "import base64,json,pathlib; result=json.load(open('segmentation.json')); pathlib.Path('mask.png').write_bytes(base64.b64decode(result['mask_png_base64']))"
```

The PNG stores a class ID per pixel at the original image size. For single-channel binary logits, pixel values are 0 or 1 and the optional `threshold` query parameter defaults to 0.5. Multiclass logits use the highest-scoring class per pixel. A mask containing only low class IDs may look nearly black in a regular image viewer.

## Run Qwen

The Qwen server exposes `POST /v1/chat/completions` on port `8000`. Start an existing Ray cluster with the available GPUs before running the launcher. The default 27B profile requests four GPUs with at least 24 GiB of VRAM each, 16 CPU cores, and 96 GiB of host memory. The model directory must be readable by the Ray workers.

```sh
RAY_ADDRESS=auto MODEL_PATH=/shared/models/your-qwen-checkpoint \
  HOST=127.0.0.1 sh scripts/start_qwen3_8_27b.sh
```

Replace the example path with your checkpoint. Use the Ray head address if automatic discovery fails. The launcher lets you override `GPU_COUNT`, `MIN_VRAM_GB`, `CPU_CORES`, and `MEMORY_GB` for the checkpoint and hardware. The shorter `scripts/start.sh` contains fixed 8B example settings that you can edit for your environment.

In the test terminal, activate the environment and set the same API key. Use `MODEL_NAME` to match the value of `SERVED_MODEL_NAME` on the server:

```sh
curl -fsS http://127.0.0.1:8000/readyz && \
  MODEL_NAME=qwen3.8-27b python scripts/test.py
```

## Run with offline checkpoints

If the server cannot reach Hugging Face, download the entire model snapshot on a connected machine. For example:

```sh
python -m pip install huggingface_hub
python -c "from huggingface_hub import snapshot_download; snapshot_download('IDEA-Research/grounding-dino-tiny', local_dir='grounding-dino-tiny')"
```

Copy the directory to the inference host, then launch from that local directory:

```sh
HF_HUB_OFFLINE=1 MODEL_PATH=../models/grounding-dino-tiny \
  DETECTION_ENGINE=grounding_dino EXECUTION_MODE=local GPU_COUNT=0 sh scripts/start_objdection.sh
```

Use the same snapshot approach for WeVisOne and Hugging Face Qwen checkpoints. Keep the weights and all configuration and processor files together, including WeVisOne's `mask_decoder.pt`. For YOLO or SAM, copy the corresponding `.pt` file and set `MODEL_PATH` to its absolute path. Ray workers need access to the path when running in Ray mode. Install backend packages separately before running offline.

## Troubleshooting

- **Connection refused** means no service is listening at the address. Check the server terminal and wait for startup to finish before running a client.
- **HTTP 401** means the API key is missing or mismatched. Set the server's key in the client terminal before sending the detection request. The readiness endpoint can return `{"ready":true}` before you set the key.
- **Unexpected keyword argument `model_type` at startup** can occur when the launcher and core code come from different revisions. Deploy `scripts/` and `src/` from the same checkout.
- **CUDA device unavailable** means the process cannot use the requested device. Check `python -c 'import torch; print(torch.cuda.is_available(), torch.cuda.device_count())'` in the inference environment. For a detection smoke test, use local CPU mode.
- **Missing `PIL` or `wevisone_vl`** means a dependency is absent from the active Python environment. Install Pillow or the WeVisOne package in that environment.
- **Missing `libGL.so.1` or `libgthread-2.0.so.0` on Ubuntu 22.04** means OpenCV needs system libraries. As root in the container, run `apt-get update && apt-get install -y libgl1 libglib2.0-0`.
- **Network is unreachable during startup** means the checkpoint download cannot proceed. Copy the model to the server and set `MODEL_PATH` as shown above.
- **Repo ID validation error for a filesystem path** usually means the model directory cannot be found. From the project root, check `ls ../models/grounding-dino-tiny/config.json`. The `models/` directory in the layout above is a sibling of the checkout.

YOLO, SAM, and Grounding DINO passed local CPU inference tests on Linux. Grounding DINO also loaded its offline checkpoint on a local GPU. WeVisOne-VL-2B passed offline local GPU inference. Ray GPU inference remains unverified.
