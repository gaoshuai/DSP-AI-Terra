"""Online Qwen3.8-27B inference service backed by DSP-AI-InferEngine on a Ray cluster.

Supports both multimodal VLM (default) and text-only LLM serving modes via `MODEL_TYPE`.

Usage (from repository root):
    export API_KEY="your-strong-secret-key"
    export RAY_ADDRESS="auto"
    export MODEL_PATH="/shared/models/Qwen3.8-27B"   # 或 HF repo ID
    export GPU_COUNT=4                               # 27B bf16 (~54GB权重): 推荐 4x24G+ 或 2x80G
    export MIN_VRAM_GB=24
    export RAY_PLACEMENT_STRATEGY=PACK
    python scripts/serve_qwen3_vl.py
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
import contextlib
from contextlib import asynccontextmanager
import json
import logging
import os
from pathlib import Path
import secrets
import sys
from typing import Any, Dict, List, Optional, Union

import ray
import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field


def _locate_src_dir() -> Path:
    """自动兼容脚本放在仓库根目录或 scripts/ 等一级子目录。"""
    script_path = Path(__file__).resolve()
    for candidate in (script_path.parent / "src", script_path.parents[1] / "src"):
        if (candidate / "core").is_dir():
            return candidate
    raise RuntimeError(
        "无法定位包含 core 包的 src 目录，请确认脚本位于仓库根目录或一级子目录中"
    )


SRC_DIR = _locate_src_dir()
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from core.services import (  # noqa: E402
    InferenceService,
    InferenceServiceConfig,
    InferenceServiceNotReadyError,
    ServiceController,
)
from core.types import (  # noqa: E402
    ModelMetadata,
    ModelType,
    ResourceRequirement,
    parse_strict_bool,
)

# ---------------- 日志与全局运行配置（针对 Qwen3.8 27B 调优） ----------------

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").strip().upper()
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
LOG = logging.getLogger("qwen3_8_27b_service")

MODEL_PATH = os.getenv("MODEL_PATH", "Qwen/Qwen3.8-27B").strip()
SERVED_MODEL_NAME = os.getenv("SERVED_MODEL_NAME", "qwen3.8-27b").strip()
SERVICE_ID = os.getenv("SERVICE_ID", "qwen3-8-27b").strip()
TENANT_ID = os.getenv("TENANT_ID", "default").strip()
API_KEY = os.getenv("API_KEY", "").strip()

MAX_CONCURRENT_REQUESTS = int(os.getenv("MAX_CONCURRENT_REQUESTS", "32"))
QUEUE_WAIT_TIMEOUT_SECONDS = float(os.getenv("QUEUE_WAIT_TIMEOUT_SECONDS", "5.0"))
REQUEST_TIMEOUT_SECONDS = float(os.getenv("REQUEST_TIMEOUT_SECONDS", "180.0"))
MAX_REQUEST_BODY_BYTES = int(
    os.getenv("MAX_REQUEST_BODY_BYTES", str(50 * 1024 * 1024))
)
DRAIN_TIMEOUT_SECONDS = float(os.getenv("DRAIN_TIMEOUT", "45.0"))
CLEANUP_TIMEOUT_SECONDS = float(os.getenv("CLEANUP_TIMEOUT", "45.0"))
ABORT_GRACE_TIMEOUT_SECONDS = float(os.getenv("ABORT_GRACE_TIMEOUT", "5.0"))


def _resolve_model_type() -> ModelType:
    raw = os.getenv("MODEL_TYPE", "vlm").strip().lower()
    if raw in {"vlm", "vision_language_model"}:
        return ModelType.VLM
    if raw in {"llm", "language_model"}:
        return ModelType.LLM
    raise ValueError(f"不支持的 MODEL_TYPE='{raw}'，仅支持 'vlm' 或 'llm'")


def build_service_config() -> InferenceServiceConfig:
    """构造面向 Qwen3.8 27B 的单一事实来源、经拓扑与安全校验的分布式服务配置。"""
    model_type = _resolve_model_type()
    gpu_count = int(os.getenv("GPU_COUNT", "4"))
    max_images = int(os.getenv("MAX_IMAGES", "4"))
    vram_mode = os.getenv("VRAM_REQUIREMENT_MODE", "per_gpu").strip().lower()
    allow_http_urls = parse_strict_bool(
        os.getenv("ALLOW_HTTP_URLS", "false"),
        "ALLOW_HTTP_URLS",
    )
    trust_remote_code = parse_strict_bool(
        os.getenv("TRUST_REMOTE_CODE", "false"),
        "TRUST_REMOTE_CODE",
    )
    # 27B VLM 预热需确认 vllm_engine.py 预热图尺寸满足视觉因子（>=64x64），默认可按环境开启
    warmup_enabled = parse_strict_bool(
        os.getenv("WARMUP_ENABLED", "false" if model_type == ModelType.VLM else "true"),
        "WARMUP_ENABLED",
    )
    enable_thinking = parse_strict_bool(
        os.getenv("ENABLE_THINKING", "true"),
        "ENABLE_THINKING",
    )
    execution_mode = os.getenv("EXECUTION_MODE", "ray_actor").strip().lower()
    placement_strategy = os.getenv("RAY_PLACEMENT_STRATEGY", "PACK").strip().upper()

    # 27B bfloat16 权重约 54 GiB，4 卡切分约 13.5 GiB/卡，默认要求单卡 >=24 GiB，
    # 主机内存按 24 GiB/Worker（4 卡 96 GiB）预留，避免分片加载与解码期触发主机 OOM。
    default_min_vram = 24 if gpu_count >= 4 else (48 if gpu_count == 2 else 80)
    default_cpu = float(max(8, gpu_count * 4))
    default_mem_gb = max(64, gpu_count * 24)

    req = ResourceRequirement(
        gpu_count=gpu_count,
        gpu_type=os.getenv("GPU_TYPE") or None,
        min_vram_gb=int(os.getenv("MIN_VRAM_GB", str(default_min_vram))),
        cpu_cores=float(os.getenv("CPU_CORES", str(default_cpu))),
        memory_gb=int(os.getenv("MEMORY_GB", str(default_mem_gb))),
    )

    if model_type == ModelType.VLM:
        extra_config: Dict[str, Any] = {
            "family": os.getenv("VLM_FAMILY", "qwen_vl").strip().lower(),
            "max_images": max_images,
            "allow_http_urls": allow_http_urls,
            "enable_thinking": enable_thinking,
        }
    else:
        extra_config = {
            "chat_template_format": os.getenv("CHAT_TEMPLATE_FORMAT", "chatml"),
            "enable_thinking": enable_thinking,
        }

    metadata = ModelMetadata(
        model_id=SERVED_MODEL_NAME,
        name=SERVED_MODEL_NAME,
        version=os.getenv("MODEL_REVISION_LABEL", "3.8-27b"),
        model_type=model_type,
        source_uri=MODEL_PATH,
        supported_engines=["vllm"],
        dtype=os.getenv("MODEL_DTYPE", "bfloat16"),
        quantization=os.getenv("MODEL_QUANTIZATION") or None,
        max_context_length=int(os.getenv("MAX_MODEL_LEN", "8192")),
        resource_req=req,
        extra_config=extra_config,
    )

    engine_params: Dict[str, Any] = {
        "tensor_parallel_size": gpu_count,
        "distributed_executor_backend": "ray",
        "gpu_memory_utilization": float(os.getenv("GPU_MEMORY_UTILIZATION", "0.88")),
        "trust_remote_code": trust_remote_code,
        "max_num_seqs": int(os.getenv("MAX_NUM_SEQS", "32")),
        "warmup_timeout_seconds": float(os.getenv("WARMUP_TIMEOUT", "300")),
        "health_check_timeout_seconds": float(os.getenv("HEALTH_CHECK_TIMEOUT", "5")),
        "vram_requirement_mode": vram_mode,
    }
    if model_type == ModelType.VLM:
        engine_params["limit_mm_per_prompt"] = {"image": max_images}
    if os.getenv("ENFORCE_EAGER") is not None:
        engine_params["enforce_eager"] = parse_strict_bool(
            os.getenv("ENFORCE_EAGER", "false"),
            "ENFORCE_EAGER",
        )
    if os.getenv("MODEL_REVISION"):
        engine_params["revision"] = os.getenv("MODEL_REVISION")
    if os.getenv("LOCAL_CACHE_DIR"):
        engine_params["local_cache_dir"] = os.getenv("LOCAL_CACHE_DIR")

    resource_params: Dict[str, Any] = {
        "tensor_parallel_size": gpu_count,
        "placement_strategy": placement_strategy,
        "allocation_timeout_seconds": float(os.getenv("RAY_ALLOCATION_TIMEOUT", "180")),
        "release_timeout_seconds": float(os.getenv("RAY_RELEASE_TIMEOUT", "45")),
        "vram_requirement_mode": vram_mode,
        "use_ray_executor": execution_mode == "ray_actor",
    }

    return InferenceServiceConfig(
        service_id=SERVICE_ID,
        tenant_id=TENANT_ID,
        model_metadata=metadata,
        engine_name="vllm",
        engine_params=engine_params,
        resource_provider="ray_serve",
        resource_params=resource_params,
        execution_mode=execution_mode,
        warmup_enabled=warmup_enabled,
        drain_timeout_seconds=DRAIN_TIMEOUT_SECONDS,
        cleanup_timeout_seconds=CLEANUP_TIMEOUT_SECONDS,
        abort_grace_timeout_seconds=ABORT_GRACE_TIMEOUT_SECONDS,
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """应用级生命周期：初始化 Ray -> 启动 27B 分布式服务 -> 停机优雅排空并确认释放 PG -> 关闭 Ray。"""
    if not API_KEY:
        raise RuntimeError(
            "请先设置非空环境变量 API_KEY，拒绝在无鉴权保护状态下启动在线服务"
        )

    ray_init_kwargs: Dict[str, Any] = {
        "address": os.getenv("RAY_ADDRESS", "auto"),
        "ignore_reinit_error": True,
    }
    worker_env_vars: Dict[str, str] = {
        # 规避 flashinfer JIT 传入 CUDA 12.8+ 专属 --compress-mode=size 导致低版本 nvcc 报错
        "VLLM_USE_FLASHINFER_SAMPLER": os.getenv("VLLM_USE_FLASHINFER_SAMPLER", "0").strip(),
    }
    cuda_home = os.getenv("CUDA_HOME", "").strip()
    if cuda_home:
        worker_env_vars["CUDA_HOME"] = cuda_home
    vllm_attn_backend = os.getenv("VLLM_ATTENTION_BACKEND", "").strip()
    if vllm_attn_backend:
        worker_env_vars["VLLM_ATTENTION_BACKEND"] = vllm_attn_backend

    runtime_env: Dict[str, Any] = {"env_vars": worker_env_vars}
    ship_core = parse_strict_bool(
        os.getenv("RAY_SHIP_CORE_MODULE", "true"),
        "RAY_SHIP_CORE_MODULE",
    )
    if ship_core:
        runtime_env["py_modules"] = [str(SRC_DIR / "core")]
    ray_init_kwargs["runtime_env"] = runtime_env

    ray.init(**ray_init_kwargs)
    controller = ServiceController()
    app.state.controller = controller
    app.state.service = None
    app.state.concurrency_sem = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)

    try:
        cfg = build_service_config()
        service = await controller.create_service(cfg, start=True)
        app.state.service = service
        LOG.info(
            "Model ready: name=%s type=%s service_id=%s tp=%s runtime=%s",
            SERVED_MODEL_NAME,
            cfg.model_metadata.model_type.value,
            SERVICE_ID,
            cfg.effective_tensor_parallel_size(),
            service.runtime_metadata(),
        )
        yield
    finally:
        LOG.info("Shutting down service controller: service_id=%s", SERVICE_ID)
        try:
            await controller.shutdown()
        except Exception as exc:
            LOG.exception(
                "ServiceController shutdown finished with errors (failed_cleanups=%d): %s",
                controller.failed_cleanup_count,
                exc,
            )
        finally:
            app.state.service = None
            ray.shutdown()
            LOG.info("Ray connection closed cleanly.")


app = FastAPI(
    title="Qwen3.8-27B Distributed Inference Service",
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------- 请求体大小中间件（防止大 Base64 报文撑爆网关内存） ----------------


@app.middleware("http")
async def limit_request_body_size(request: Request, call_next: Any) -> Any:
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            if int(content_length) > MAX_REQUEST_BODY_BYTES:
                return JSONResponse(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    content={
                        "error": {
                            "message": f"Request body exceeds limit ({MAX_REQUEST_BODY_BYTES} bytes)",
                            "type": "invalid_request_error",
                        }
                    },
                )
        except ValueError:
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={"error": {"message": "Invalid Content-Length header"}},
            )
    return await call_next(request)


# ---------------- 鉴权与请求 Schema ----------------


def authorize(authorization: Optional[str] = Header(default=None)) -> None:
    """常量时间 Bearer Token 校验，防御时序侧信道攻击。"""
    if not authorization:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Authorization header",
            headers={"WWW-Authenticate": "Bearer"},
        )
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token or not secrets.compare_digest(token, API_KEY):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key",
            headers={"WWW-Authenticate": "Bearer"},
        )


def _get_ready_service(request: Request) -> InferenceService:
    service: Optional[InferenceService] = getattr(request.app.state, "service", None)
    if service is None or not service.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Inference service is not ready",
        )
    return service


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model: str = Field(..., min_length=1)
    messages: List[Dict[str, Any]] = Field(..., min_length=1)
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=None, gt=0.0, le=1.0)
    max_tokens: Optional[int] = Field(default=None, ge=1)
    stop: Optional[Union[str, List[str]]] = None
    stream: bool = False
    enable_thinking: Optional[bool] = None
    chat_template_kwargs: Optional[Dict[str, Any]] = None


def _map_inference_exception(exc: BaseException) -> HTTPException:
    """将内核领域异常规范映射为精确的 HTTP 状态码，不向客户端泄露内部堆栈。"""
    if isinstance(exc, InferenceServiceNotReadyError):
        return HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Inference service is temporarily unavailable",
        )
    if isinstance(exc, ValueError):
        return HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        )
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="Inference request timed out",
        )
    if isinstance(exc, RuntimeError) and "解码队列已满" in str(exc):
        return HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Media decode queue is saturated; retry later",
        )
    LOG.exception("Unhandled inference error: %s", exc)
    return HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail="Internal inference engine error",
    )


async def _acquire_concurrency_slot(sem: asyncio.Semaphore) -> None:
    try:
        await asyncio.wait_for(sem.acquire(), timeout=QUEUE_WAIT_TIMEOUT_SECONDS)
    except asyncio.TimeoutError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Server busy: max concurrent requests reached",
        ) from exc


# ---------------- 探针与 OpenAI 兼容接口 ----------------


@app.get("/healthz")
async def healthz() -> Dict[str, str]:
    """存活探针（Liveness）：仅确认 HTTP 进程存活。"""
    return {"status": "ok"}


@app.get("/readyz")
async def readyz(request: Request) -> JSONResponse:
    """就绪探针（Readiness）：执行真实后端健康检查与资源状态探测，用于负载均衡摘流。"""
    service: Optional[InferenceService] = getattr(request.app.state, "service", None)
    controller: Optional[ServiceController] = getattr(request.app.state, "controller", None)
    if service is None:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"ready": False, "reason": "service_initializing"},
        )

    healthy = await service.health_check()
    body = {
        "ready": healthy,
        "service_id": service.service_id,
        "state": service.state.value,
        "active_requests": service.active_requests,
        "failed_cleanups": controller.failed_cleanup_count if controller else 0,
        "runtime": service.runtime_metadata(),
    }
    return JSONResponse(
        status_code=status.HTTP_200_OK if healthy else status.HTTP_503_SERVICE_UNAVAILABLE,
        content=body,
    )


@app.get("/v1/models", dependencies=[Depends(authorize)])
async def list_models() -> Dict[str, Any]:
    return {
        "object": "list",
        "data": [
            {
                "id": SERVED_MODEL_NAME,
                "object": "model",
                "owned_by": TENANT_ID,
            }
        ],
    }


@app.post("/v1/chat/completions", dependencies=[Depends(authorize)])
async def chat_completions(
    req: ChatCompletionRequest,
    http_request: Request,
) -> Any:
    if req.model != SERVED_MODEL_NAME:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model '{req.model}' not found; served model is '{SERVED_MODEL_NAME}'",
        )

    service = _get_ready_service(http_request)
    sem: asyncio.Semaphore = http_request.app.state.concurrency_sem
    payload = req.model_dump(exclude={"model", "stream"}, exclude_none=True)

    await _acquire_concurrency_slot(sem)

    if not req.stream:
        try:
            return await asyncio.wait_for(
                service.infer(payload),
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
        except HTTPException:
            raise
        except BaseException as exc:
            if isinstance(exc, asyncio.CancelledError):
                raise
            raise _map_inference_exception(exc) from exc
        finally:
            sem.release()

    # 流式路径：先预取首帧，确保请求结构错误/SSRF拦截/像素超限在提交 200 SSE 响应头前返回精确 4xx
    raw_stream = service.infer_stream(payload)
    try:
        first_chunk = await asyncio.wait_for(
            raw_stream.__anext__(),
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except StopAsyncIteration as exc:
        with contextlib.suppress(BaseException):
            await raw_stream.aclose()
        sem.release()
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Inference stream ended without output",
        ) from exc
    except BaseException as exc:
        with contextlib.suppress(BaseException):
            await raw_stream.aclose()
        sem.release()
        if isinstance(exc, asyncio.CancelledError):
            raise
        raise _map_inference_exception(exc) from exc

    async def sse_event_generator() -> AsyncIterator[str]:
        try:
            async with contextlib.aclosing(raw_stream) as guarded_stream:
                yield f"data: {json.dumps(first_chunk, ensure_ascii=False)}\n\n"
                async for chunk in guarded_stream:
                    if await http_request.is_disconnected():
                        LOG.info("Client disconnected during SSE stream; aborting backend request")
                        break
                    yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                else:
                    yield "data: [DONE]\n\n"
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            LOG.exception("Error while streaming SSE chunks: %s", exc)
            err_payload = {
                "error": {
                    "message": "Stream interrupted by backend error",
                    "type": "server_error",
                }
            }
            yield f"data: {json.dumps(err_payload, ensure_ascii=False)}\n\n"
        finally:
            sem.release()

    return StreamingResponse(
        sse_event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def main() -> None:
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    graceful_timeout = int(DRAIN_TIMEOUT_SECONDS + CLEANUP_TIMEOUT_SECONDS + 15)
    uvicorn.run(
        app,
        host=host,
        port=port,
        workers=1,
        log_level=LOG_LEVEL.lower(),
        timeout_graceful_shutdown=graceful_timeout,
    )


if __name__ == "__main__":
    main()
