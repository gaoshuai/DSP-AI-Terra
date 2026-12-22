"""Serve image inference on a local device or Ray."""

import asyncio
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import secrets
import sys
from typing import Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
import httpx
import uvicorn

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

from core.engines.object_detection_engine import DetectorBusyError
from core.models.media import DEFAULT_MAX_IMAGE_BYTES
from core.services import InferenceServiceNotReadyError, ServiceController
from core.services.inference_service import build_object_detection_service_config
from core.types import ModelType, parse_strict_bool

DEFAULT_WEIGHTS = {
    "yolo": "yolo26n.pt",
    "sam": "sam2.1_t.pt",
    "grounding_dino": "IDEA-Research/grounding-dino-tiny",
    "wevisone": "tencent/WeVisOne-VL-2B",
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    api_key = os.getenv("API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Set a nonempty API_KEY before starting the server")

    engine_name = os.getenv("DETECTION_ENGINE", "yolo").strip().lower()
    segmentation = engine_name == "unet"
    if engine_name not in DEFAULT_WEIGHTS and not segmentation:
        raise ValueError(f"Unknown DETECTION_ENGINE: {engine_name}")
    weights = os.getenv("MODEL_PATH")
    if not weights and engine_name == "yolo":
        weights = os.getenv("YOLO_WEIGHTS")
    if segmentation and not weights:
        raise RuntimeError("Set MODEL_PATH to a trained U-Net TorchScript checkpoint")
    execution_mode = os.getenv("EXECUTION_MODE", "local").strip().lower()
    device = os.getenv("YOLO_DEVICE", "").strip()
    default_gpu_count = "1" if execution_mode == "ray_actor" or device not in {"cpu", ""} else "0"
    gpu_count = int(os.getenv("GPU_COUNT", default_gpu_count))
    allow_http_urls = parse_strict_bool(os.getenv("ALLOW_HTTP_URLS", "false"), "ALLOW_HTTP_URLS")
    input_size = int(os.getenv("UNET_INPUT_SIZE", "256")) if segmentation else 256
    if not 1 <= input_size <= 2048:
        raise ValueError("UNET_INPUT_SIZE must be between 1 and 2048")
    config = build_object_detection_service_config(
        service_id=os.getenv("SERVICE_ID", engine_name),
        engine_name=engine_name,
        weights=weights or DEFAULT_WEIGHTS[engine_name],
        device=device or ("cuda:0" if gpu_count else "cpu"),
        execution_mode=execution_mode,
        gpu_count=gpu_count,
        min_vram_gb=int(os.getenv("MIN_VRAM_GB", str(gpu_count))),
        cpu_cores=float(os.getenv("CPU_CORES", "1")),
        memory_gb=int(os.getenv("MEMORY_GB", "1")),
        placement_strategy=os.getenv("RAY_PLACEMENT_STRATEGY", "PACK"),
        allocation_timeout=float(os.getenv("RAY_ALLOCATION_TIMEOUT", "180")),
        release_timeout=float(os.getenv("RAY_RELEASE_TIMEOUT", "45")),
        drain_timeout=float(os.getenv("DRAIN_TIMEOUT", "45")),
        cleanup_timeout=float(os.getenv("CLEANUP_TIMEOUT", "45")),
        allow_http_urls=allow_http_urls,
        model_type=ModelType.SEGMENTATION if segmentation else ModelType.OBJECT_DETECTION,
        input_size=input_size,
    )
    controller = ServiceController()
    app.state.controller = controller
    app.state.api_key = api_key.encode("utf-8")
    app.state.allow_http_urls = allow_http_urls
    app.state.segmentation = segmentation
    app.state.request_timeout = float(os.getenv("REQUEST_TIMEOUT_SECONDS", "120"))

    ray = None
    if config.execution_mode == "ray_actor":
        import ray

        ship_core = parse_strict_bool(os.getenv("RAY_SHIP_CORE_MODULE", "true"), "RAY_SHIP_CORE_MODULE")
        runtime_env = {"py_modules": [str(SRC_DIR / "core")]} if ship_core else {}
        ray.init(address=os.getenv("RAY_ADDRESS", "auto"), runtime_env=runtime_env)
    try:
        app.state.service = await controller.create_service(config, start=True)
        yield
    finally:
        try:
            await controller.shutdown()
        finally:
            if ray is not None:
                ray.shutdown()


app = FastAPI(title="Image Inference", lifespan=lifespan)


def authorize(request: Request, authorization: Optional[str] = Header(None)) -> None:
    scheme, _, token = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not secrets.compare_digest(
        token.encode("utf-8"), request.app.state.api_key
    ):
        raise HTTPException(401, "Invalid or missing API key", {"WWW-Authenticate": "Bearer"})


@app.get("/readyz")
async def readyz(request: Request):
    if not await request.app.state.service.health_check():
        raise HTTPException(503, "Detection service is unavailable")
    return {"ready": True}


@app.post("/v1/detections", dependencies=[Depends(authorize)])
async def detect(
    request: Request,
    confidence: float = Query(0.25, ge=0, le=1),
    labels: Optional[str] = Query(None, max_length=3232),
):
    if request.app.state.segmentation:
        raise HTTPException(404, "This instance serves segmentation")
    return await infer_image(request, {"confidence": confidence}, labels=labels)


@app.post("/v1/segmentations", dependencies=[Depends(authorize)])
async def segment(request: Request, threshold: float = Query(0.5, ge=0, le=1)):
    if not request.app.state.segmentation:
        raise HTTPException(404, "Start this instance with the U-Net engine")
    return await infer_image(request, {"threshold": threshold})


async def infer_image(request: Request, options: dict, *, labels: str | None = None):
    content_type = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    is_url_request = content_type == "application/json"
    if request.app.state.segmentation and not content_type.startswith("image/"):
        raise HTTPException(415, "Send raw image bytes with an image Content-Type")
    if not content_type.startswith("image/") and not is_url_request:
        raise HTTPException(415, "Send raw image bytes or JSON with an image_url")
    if is_url_request and not request.app.state.allow_http_urls:
        raise HTTPException(400, "HTTP image URLs are disabled")

    data = bytearray()
    upload_limit = 8192 if is_url_request else DEFAULT_MAX_IMAGE_BYTES
    async for chunk in request.stream():
        if len(data) + len(chunk) > upload_limit:
            raise HTTPException(413, "Request exceeds the upload size limit")
        data.extend(chunk)

    try:
        payload = {"image": bytes(data), **options}
        if is_url_request:
            body = json.loads(data)
            if not isinstance(body, dict) or not isinstance(body.get("image_url"), str):
                raise ValueError("Send a JSON object with an image_url string")
            payload = {"image_url": body["image_url"], **options}
        if labels is not None:
            payload["labels"] = labels.split(",")
        return await asyncio.wait_for(
            request.app.state.service.infer(payload),
            timeout=request.app.state.request_timeout,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except DetectorBusyError as exc:
        raise HTTPException(429, str(exc)) from exc
    except InferenceServiceNotReadyError as exc:
        raise HTTPException(503, "Detection service is unavailable") from exc
    except (TimeoutError, httpx.TimeoutException) as exc:
        raise HTTPException(504, "Detection request timed out") from exc
    except httpx.HTTPError as exc:
        raise HTTPException(400, "Could not fetch the image URL") from exc


if __name__ == "__main__":
    uvicorn.run(
        app,
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8001")),
        log_level=os.getenv("LOG_LEVEL", "info").lower(),
    )
