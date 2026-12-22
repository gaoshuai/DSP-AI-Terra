"""vLLM 分布式推理引擎适配器（F04 / F07 / F12 / T06 / T13 / T14 / T15 / T17）。"""

import asyncio
import base64
from collections.abc import AsyncGenerator
import copy
import gc
import inspect
import io
import logging
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union
import uuid

from pydantic import BaseModel, ConfigDict, Field, field_validator

from core.engines.base import BaseInferenceEngine, EngineNotReadyError
from core.engines.factory import EngineFactory
from core.models.artifacts import ResolvedModelArtifact, resolve_model_artifact
from core.models.base import BaseAIModel
from core.resources.base import BaseResourceManager, ResourceExecutionContext
from core.resources.device import (
    normalize_vram_requirement_mode,
    verify_visible_gpu_vram,
)
from core.types import DTYPE_ALIAS_VALUES, Modality, ModelType

logger = logging.getLogger("core.engines.vllm_engine")


_THINK_START_TAG = "<think>"
_THINK_END_TAG = "</think>"
_PREFILLED_THINK_SUFFIX = "<|im_start|>assistant\n<think>\n"


def _coalesce(value: Any, default: Any) -> Any:
    """仅在值为 None 时回退默认值，保留 0 / 0.0 / 空列表等合法显式值。"""
    return default if value is None else value


def _split_reasoning_content(
    text: str,
    *,
    prefilled_think: bool = False,
) -> Tuple[Optional[str], str]:
    """拆分 <think>...</think> 推理过程与最终正文，过滤空思考标签。"""
    stripped = text.lstrip()
    if prefilled_think:
        after_start = (
            stripped[len(_THINK_START_TAG) :]
            if stripped.startswith(_THINK_START_TAG)
            else text
        )
        end_idx = after_start.find(_THINK_END_TAG)
        if end_idx != -1:
            reasoning = after_start[:end_idx].strip()
            content = after_start[end_idx + len(_THINK_END_TAG) :].lstrip("\r\n")
            return (reasoning or None), content
        return (after_start.strip() or None), ""

    if stripped.startswith(_THINK_START_TAG):
        after_start = stripped[len(_THINK_START_TAG) :]
        end_idx = after_start.find(_THINK_END_TAG)
        if end_idx != -1:
            reasoning = after_start[:end_idx].strip()
            content = after_start[end_idx + len(_THINK_END_TAG) :].lstrip("\r\n")
            return (reasoning or None), content
        return (after_start.strip() or None), ""

    return None, text


class _ThinkStreamParser:
    """流式 <think>...</think> 增量解析状态机，分离 reasoning_content 与 content。"""

    def __init__(self, *, prefilled_think: bool = False) -> None:
        self._state: str = "THINKING" if prefilled_think else "INIT"
        self._buf: str = ""
        self._emitted_reasoning: bool = False
        self._end_guard: int = len(_THINK_END_TAG) - 1

    def feed(self, delta: str) -> List[Tuple[str, str]]:
        if not delta:
            return []
        self._buf += delta
        out: List[Tuple[str, str]] = []

        while True:
            if self._state == "INIT":
                stripped = self._buf.lstrip()
                if not stripped:
                    break
                if stripped.startswith(_THINK_START_TAG):
                    self._buf = stripped[len(_THINK_START_TAG) :]
                    self._state = "THINKING"
                    continue
                if _THINK_START_TAG.startswith(stripped):
                    break
                out.append(("content", self._buf))
                self._buf = ""
                self._state = "CONTENT"
                break

            if self._state == "THINKING":
                if not self._emitted_reasoning:
                    trimmed = self._buf.lstrip("\r\n")
                    if trimmed != self._buf:
                        self._buf = trimmed
                    if not self._buf:
                        break
                    if self._buf.startswith(_THINK_START_TAG):
                        self._buf = self._buf[len(_THINK_START_TAG) :]
                        continue
                    if _THINK_START_TAG.startswith(self._buf):
                        break

                end_idx = self._buf.find(_THINK_END_TAG)
                if end_idx != -1:
                    before = self._buf[:end_idx]
                    after = self._buf[end_idx + len(_THINK_END_TAG) :]
                    piece = (
                        before.rstrip("\r\n")
                        if self._emitted_reasoning
                        else before.strip()
                    )
                    if piece:
                        out.append(("reasoning_content", piece))
                        self._emitted_reasoning = True
                    self._buf = after
                    self._state = "AFTER_THINK_TRIM"
                    continue

                if len(self._buf) > self._end_guard:
                    emit_part = self._buf[: -self._end_guard]
                    self._buf = self._buf[-self._end_guard :]
                    if not self._emitted_reasoning:
                        emit_part = emit_part.lstrip()
                    if emit_part:
                        out.append(("reasoning_content", emit_part))
                        self._emitted_reasoning = True
                break

            if self._state == "AFTER_THINK_TRIM":
                trimmed = self._buf.lstrip("\r\n")
                if not trimmed:
                    self._buf = ""
                    break
                out.append(("content", trimmed))
                self._buf = ""
                self._state = "CONTENT"
                break

            if self._buf:
                out.append(("content", self._buf))
                self._buf = ""
            break

        return out

    def finish(self) -> List[Tuple[str, str]]:
        out: List[Tuple[str, str]] = []
        if not self._buf:
            return out
        if self._state == "INIT":
            out.append(("content", self._buf))
        elif self._state == "THINKING":
            piece = (
                self._buf.rstrip("\r\n")
                if self._emitted_reasoning
                else self._buf.strip()
            )
            if piece:
                out.append(("reasoning_content", piece))
        elif self._state == "AFTER_THINK_TRIM":
            trimmed = self._buf.lstrip("\r\n")
            if trimmed:
                out.append(("content", trimmed))
        else:
            out.append(("content", self._buf))
        self._buf = ""
        return out


def _build_minimal_rgb_png_data_url() -> str:
    """构造最小 64x64 RGB PNG Data URL，用于 VLM 视觉+文本预热验证（T17 / D10）。"""
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(0, 0, 0)).save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _close_prepared_media(vllm_inputs: Dict[str, Any]) -> None:
    """当请求在进入后端前因服务停机/重启被拦截时，主动关闭已解码图像句柄防止内存泄漏（F04）。"""
    mm_data = vllm_inputs.get("multi_modal_data")
    if not isinstance(mm_data, dict):
        return
    images = mm_data.get("image")
    if isinstance(images, list):
        for img in images:
            close_fn = getattr(img, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass


class VLLMEngineRuntimeParams(BaseModel):
    """vLLM 引擎专属运行参数白名单 Schema（拒绝未知参数静默失效，T14 / F12）。"""

    model_config = ConfigDict(extra="forbid")

    tensor_parallel_size: Optional[int] = Field(default=None, ge=1)
    gpu_memory_utilization: float = Field(
        default=0.90, gt=0.0, le=1.0, allow_inf_nan=False
    )
    trust_remote_code: bool = False
    dtype: Optional[str] = None
    quantization: Optional[str] = None
    revision: Optional[str] = None
    distributed_executor_backend: Optional[str] = None
    enforce_eager: Optional[bool] = None
    max_num_seqs: Optional[int] = Field(default=None, ge=1)
    limit_mm_per_prompt: Optional[Dict[str, int]] = None
    mm_processor_kwargs: Optional[Dict[str, Any]] = None
    local_cache_dir: Optional[str] = None
    health_check_timeout_seconds: float = Field(
        default=5.0, gt=0.0, allow_inf_nan=False
    )
    warmup_timeout_seconds: float = Field(
        default=30.0, gt=0.0, allow_inf_nan=False
    )
    verify_local_artifact_on_load: bool = True
    verify_device_vram_on_load: bool = True
    vram_requirement_mode: Optional[str] = None

    @field_validator("tensor_parallel_size", "max_num_seqs", mode="before")
    @classmethod
    def reject_bool_for_ints(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("整数配置字段不能传入布尔值")
        return value

    @field_validator("dtype")
    @classmethod
    def normalize_dtype(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = value.strip().lower()
        if not cleaned:
            return None
        return {"fp16": "float16", "bf16": "bfloat16", "fp32": "float32"}.get(
            cleaned, cleaned
        )

    @field_validator("quantization")
    @classmethod
    def validate_quantization(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = value.strip().lower()
        if not cleaned:
            return None
        if cleaned in DTYPE_ALIAS_VALUES:
            raise ValueError(
                f"'{cleaned}' 属于计算精度 dtype 而非量化算法 quantization，请改用 dtype 字段"
            )
        return cleaned

    @field_validator("vram_requirement_mode")
    @classmethod
    def validate_vram_mode(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        return normalize_vram_requirement_mode(value)


@EngineFactory.register("vllm", [ModelType.LLM, ModelType.VLM])
class VLLMEngine(BaseInferenceEngine):
    """vLLM 分布式推理引擎适配器。

    关键保证：
    - 仅依赖 `core.resources` 只读上下文与设备核验工具，零 `core.services` 逆向引用（F07）；
    - 与 `ResourceExecutionContext` 共享唯一权威 TP 与 `vram_requirement_mode` 事实来源（F12）；
    - 维护 `_load_generation` 并在输入预处理完成后二次核验就绪态与代际，杜绝停机空指针或跨代际串单（F04）；
    - 追踪全部在途 `request_id`，流式断连/卸载先中止请求，卸载失败不吞错并保留句柄供重试（T06 / D04）。
    """

    def __init__(
        self,
        model: BaseAIModel,
        execution_context: Union[ResourceExecutionContext, BaseResourceManager],
        runtime_params: Dict[str, Any],
        *,
        device_vram_inspector: Optional[Callable[[], Optional[List[float]]]] = None,
    ) -> None:
        super().__init__(
            model=model,
            execution_context=execution_context,
            runtime_params=runtime_params,
        )
        self._engine: Any = None
        self._accepting_requests: bool = False
        self._load_generation: int = 0
        self._active_request_ids: Set[str] = set()
        self._failed_aborts: List[Tuple[str, str]] = []
        self._parsed_params: Optional[VLLMEngineRuntimeParams] = None
        self._resolved_artifact: Optional[ResolvedModelArtifact] = None
        self._device_vram_inspector = device_vram_inspector

    @property
    def generation(self) -> int:
        """当前已加载引擎实例的代际序号（每次 load 递增，用于防御跨代际竞争，F04）。"""
        return self._load_generation

    @property
    def active_request_ids(self) -> frozenset[str]:
        return frozenset(self._active_request_ids)

    @property
    def failed_aborts(self) -> List[Tuple[str, str]]:
        return list(self._failed_aborts)

    @property
    def resolved_artifact(self) -> Optional[ResolvedModelArtifact]:
        return self._resolved_artifact

    def _resolve_tp_and_vram_mode(
        self,
        params: VLLMEngineRuntimeParams,
        ctx: ResourceExecutionContext,
    ) -> Tuple[int, str]:
        """基于权威 ResourceExecutionContext 解析并校验 TP 与显存核验模式一致性（F12）。"""
        effective_gpus = ctx.requirement.gpu_count
        if effective_gpus < 1:
            raise ValueError(
                f"当前 VLLMEngine GPU 路径要求至少 1 张 GPU，实际生效 gpu_count={effective_gpus}"
            )

        ctx_tp = (
            ctx.tensor_parallel_size
            if ctx.tensor_parallel_size is not None
            else effective_gpus
        )
        if params.tensor_parallel_size is not None:
            tp_size = params.tensor_parallel_size
            if (
                ctx.metadata.get("tp_size_explicit")
                and ctx.tensor_parallel_size is not None
                and tp_size != ctx.tensor_parallel_size
            ):
                raise ValueError(
                    f"engine_params.tensor_parallel_size({tp_size}) 与资源上下文权威 "
                    f"tensor_parallel_size({ctx.tensor_parallel_size}) 冲突"
                )
        else:
            tp_size = ctx_tp

        if tp_size < 1 or tp_size > effective_gpus:
            raise ValueError(
                f"tensor_parallel_size({tp_size}) 与服务生效 gpu_count({effective_gpus}) 不一致"
            )

        ctx_vram_mode = normalize_vram_requirement_mode(ctx.vram_requirement_mode)
        if params.vram_requirement_mode is not None:
            vram_mode = normalize_vram_requirement_mode(params.vram_requirement_mode)
            if ctx.metadata.get("vram_mode_explicit") and vram_mode != ctx_vram_mode:
                raise ValueError(
                    f"engine_params.vram_requirement_mode('{vram_mode}') 与资源上下文权威 "
                    f"vram_requirement_mode('{ctx_vram_mode}') 冲突"
                )
        else:
            vram_mode = ctx_vram_mode

        return tp_size, vram_mode

    def validate_runtime_params(self) -> None:
        """在构造期验证运行参数白名单、GPU/TP/显存模式一致性与制品 URI/revision（T13 / T14 / F12）。"""
        params = VLLMEngineRuntimeParams(**self.runtime_params)
        ctx = self.execution_context
        self._resolve_tp_and_vram_mode(params, ctx)

        artifact = resolve_model_artifact(
            self.model.metadata.source_uri,
            engine_revision=params.revision,
            local_cache_dir=params.local_cache_dir,
            verify_local_exists=False,
        )

        self._parsed_params = params
        self._resolved_artifact = artifact

    def build_engine_kwargs(
        self,
        *,
        verify_local_artifact: bool = False,
    ) -> Dict[str, Any]:
        """构建完整、确定的 vLLM AsyncEngineArgs 参数字典（便于真实加载与参数单测验证，T14 / F12）。"""
        if self._parsed_params is None:
            self.validate_runtime_params()
        assert self._parsed_params is not None
        params = self._parsed_params
        ctx = self.execution_context
        meta = self.model.metadata

        tp_size, _ = self._resolve_tp_and_vram_mode(params, ctx)

        artifact = resolve_model_artifact(
            meta.source_uri,
            engine_revision=params.revision,
            local_cache_dir=params.local_cache_dir,
            verify_local_exists=verify_local_artifact,
        )
        self._resolved_artifact = artifact

        engine_kwargs: Dict[str, Any] = {
            "model": artifact.model_ref,
            "tensor_parallel_size": tp_size,
            "max_model_len": meta.max_context_length,
            "gpu_memory_utilization": params.gpu_memory_utilization,
            "trust_remote_code": params.trust_remote_code,
        }

        if artifact.revision is not None:
            engine_kwargs["revision"] = artifact.revision

        effective_dtype = params.dtype or meta.dtype
        if effective_dtype is not None:
            engine_kwargs["dtype"] = effective_dtype

        effective_quant = params.quantization or meta.quantization
        if effective_quant is not None:
            engine_kwargs["quantization"] = effective_quant

        if params.enforce_eager is not None:
            engine_kwargs["enforce_eager"] = params.enforce_eager

        if params.max_num_seqs is not None:
            engine_kwargs["max_num_seqs"] = params.max_num_seqs

        # T15：通过窄执行上下文获取分布式后端，不再硬编码 provider_name == "ray_serve"
        backend = params.distributed_executor_backend or ctx.distributed_backend
        if backend is not None and (
            tp_size > 1
            or backend == "ray"
            or params.distributed_executor_backend is not None
        ):
            engine_kwargs["distributed_executor_backend"] = backend

        # T09：VLM 多模态限额与模型实际启用的 input_modalities 严格对齐
        if meta.model_type == ModelType.VLM:
            if params.limit_mm_per_prompt is not None:
                engine_kwargs["limit_mm_per_prompt"] = copy.deepcopy(
                    params.limit_mm_per_prompt
                )
            else:
                max_images = int(meta.extra_config.get("max_images", 16))
                mm_limits: Dict[str, int] = {"image": max_images}
                if Modality.VIDEO in self.model.input_modalities:
                    mm_limits["video"] = int(meta.extra_config.get("max_videos", 2))
                engine_kwargs["limit_mm_per_prompt"] = mm_limits

            if params.mm_processor_kwargs is not None:
                engine_kwargs["mm_processor_kwargs"] = copy.deepcopy(
                    params.mm_processor_kwargs
                )

        return engine_kwargs

    async def load(self) -> None:
        ctx = self.execution_context
        if not ctx.is_ready:
            raise RuntimeError(
                "加载 vLLM 引擎前计算资源必须已完成分配就绪："
                f"resource_id={ctx.resource_id}"
            )

        if self._parsed_params is None:
            self.validate_runtime_params()
        assert self._parsed_params is not None

        tp_size, vram_mode = self._resolve_tp_and_vram_mode(self._parsed_params, ctx)

        # T16 / D08 / F07 / F12：加载权重前核验真实 Worker 可见 GPU 物理显存
        if self._parsed_params.verify_device_vram_on_load:
            verify_visible_gpu_vram(
                min_vram_gb=ctx.requirement.min_vram_gb,
                required_gpu_count=tp_size,
                vram_mode=vram_mode,
                device_inspector=self._device_vram_inspector,
            )

        engine_kwargs = self.build_engine_kwargs(
            verify_local_artifact=self._parsed_params.verify_local_artifact_on_load,
        )

        # 延迟导入底层 CUDA/vLLM 库，确保无 GPU 控制面可安全导入注册表
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.engine.async_llm_engine import AsyncLLMEngine

        engine_args = AsyncEngineArgs(**engine_kwargs)
        self._engine = AsyncLLMEngine.from_engine_args(engine_args)
        self._load_generation += 1
        self._is_ready = True
        self._accepting_requests = True
        logger.info(
            "VLLMEngine loaded: resource_id=%s model=%s tp=%s generation=%d",
            ctx.resource_id,
            engine_kwargs["model"],
            engine_kwargs["tensor_parallel_size"],
            self._load_generation,
        )

    async def warmup(self, timeout_seconds: Optional[float] = None) -> None:
        """按模型能力执行带超时的最小合法输入预热（T17 / D10）。"""
        self._ensure_loaded()
        timeout = (
            float(timeout_seconds)
            if timeout_seconds is not None
            else (
                self._parsed_params.warmup_timeout_seconds
                if self._parsed_params is not None
                else 30.0
            )
        )

        meta = self.model.metadata
        if meta.model_type == ModelType.VLM:
            warmup_payload: Dict[str, Any] = {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": _build_minimal_rgb_png_data_url()},
                            },
                            {"type": "text", "text": "hi"},
                        ],
                    }
                ],
                "max_tokens": 1,
                "temperature": 0.0,
                "enable_thinking": False,
            }
        else:
            warmup_payload = {
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 1,
                "temperature": 0.0,
                "enable_thinking": False,
            }

        try:
            await asyncio.wait_for(
                self.infer(warmup_payload),
                timeout=timeout,
            )
        except asyncio.TimeoutError as exc:
            raise TimeoutError(
                f"VLLMEngine warmup 超时 ({timeout}s): model={meta.name}"
            ) from exc

    def _ensure_loaded(self) -> Tuple[int, Any]:
        if not self._is_ready or not self._accepting_requests or self._engine is None:
            raise EngineNotReadyError(
                "VLLMEngine 尚未加载就绪或已停止接收请求，无法执行推理"
            )
        return self._load_generation, self._engine

    def _verify_post_preprocess_generation(
        self,
        entry_generation: int,
        expected_backend: Any,
        vllm_inputs: Dict[str, Any],
    ) -> Any:
        """预处理完成后二次复查引擎就绪态与实例代际，杜绝停机空指针或跨代际请求串入（F04）。"""
        if (
            not self._is_ready
            or not self._accepting_requests
            or self._engine is None
            or self._engine is not expected_backend
            or self._load_generation != entry_generation
        ):
            _close_prepared_media(vllm_inputs)
            raise EngineNotReadyError(
                "Service stopped during input preprocessing: "
                "VLLMEngine 在输入预处理期间已停止、卸载或重启"
            )
        return expected_backend

    async def _prepare_vllm_request(
        self,
        request: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], Any]:
        """统一适配层：将 LLM 或 VLM 请求转换为 vLLM 原生输入字典与 SamplingParams。"""
        from vllm import SamplingParams

        prepared = self.model.prepare_engine_input(request)
        if inspect.isawaitable(prepared):
            prepared = await prepared

        sp_cfg = prepared.get("sampling_params", {})
        sampling_params = SamplingParams(
            temperature=_coalesce(sp_cfg.get("temperature"), 0.7),
            top_p=_coalesce(sp_cfg.get("top_p"), 0.95),
            max_tokens=_coalesce(sp_cfg.get("max_tokens"), 1024),
            stop=sp_cfg.get("stop") or None,
        )

        vllm_inputs: Dict[str, Any] = {"prompt": prepared["prompt"]}
        if prepared.get("multi_modal_data"):
            vllm_inputs["multi_modal_data"] = prepared["multi_modal_data"]
        if prepared.get("mm_processor_kwargs"):
            vllm_inputs["mm_processor_kwargs"] = prepared["mm_processor_kwargs"]

        return vllm_inputs, sampling_params

    async def abort(self, request_id: str) -> None:
        """中止指定的 vLLM 在途生成请求；若 abort 失败记录并上报，不静默吞错（T06）。"""
        if self._engine is None:
            return
        abort_fn = getattr(self._engine, "abort", None)
        if not callable(abort_fn):
            raise RuntimeError("底层 vLLM 引擎不支持 abort 接口")

        try:
            result = abort_fn(request_id)
            if inspect.isawaitable(result):
                await result
        except BaseException as exc:
            self._failed_aborts.append((request_id, f"{type(exc).__name__}: {exc}"))
            logger.error(
                "VLLMEngine abort failed: request_id=%s err=%s",
                request_id,
                exc,
            )
            raise

    async def infer(self, request: Dict[str, Any]) -> Dict[str, Any]:
        entry_gen, entry_backend = self._ensure_loaded()
        vllm_inputs, sampling_params = await self._prepare_vllm_request(request)
        backend = self._verify_post_preprocess_generation(
            entry_gen, entry_backend, vllm_inputs
        )

        request_id = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())

        final_output = None
        completed = False
        self._active_request_ids.add(request_id)
        try:
            async for output in backend.generate(vllm_inputs, sampling_params, request_id):
                final_output = output
            completed = True
        finally:
            self._active_request_ids.discard(request_id)
            if not completed:
                try:
                    await self.abort(request_id)
                except Exception:
                    pass

        if final_output is None or not getattr(final_output, "outputs", None):
            raise RuntimeError(
                f"vLLM 推理引擎未产生任何最终输出：request_id={request_id}"
            )

        first_seq = final_output.outputs[0]
        raw_text = first_seq.text
        prefilled_think = str(vllm_inputs.get("prompt", "")).endswith(
            _PREFILLED_THINK_SUFFIX
        )
        reasoning_content, content = _split_reasoning_content(
            raw_text,
            prefilled_think=prefilled_think,
        )
        finish_reason = first_seq.finish_reason or "stop"
        prompt_tokens = len(final_output.prompt_token_ids)
        completion_tokens = len(first_seq.token_ids)

        message: Dict[str, Any] = {"role": "assistant", "content": content}
        if reasoning_content is not None:
            message["reasoning_content"] = reasoning_content

        return {
            "id": request_id,
            "object": "chat.completion",
            "created": created,
            "model": self.model.metadata.name,
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }

    async def infer_stream(
        self,
        request: Dict[str, Any],
    ) -> AsyncGenerator[Dict[str, Any], None]:
        entry_gen, entry_backend = self._ensure_loaded()
        vllm_inputs, sampling_params = await self._prepare_vllm_request(request)
        backend = self._verify_post_preprocess_generation(
            entry_gen, entry_backend, vllm_inputs
        )

        request_id = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())
        model_name = self.model.metadata.name
        prev_len = 0
        last_finish_reason = None
        saw_real_output = False
        completed = False
        prefilled_think = str(vllm_inputs.get("prompt", "")).endswith(
            _PREFILLED_THINK_SUFFIX
        )
        think_parser = _ThinkStreamParser(prefilled_think=prefilled_think)

        self._active_request_ids.add(request_id)
        try:
            async for output in backend.generate(vllm_inputs, sampling_params, request_id):
                if not getattr(output, "outputs", None):
                    continue

                if not saw_real_output:
                    saw_real_output = True
                    yield {
                        "id": request_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"role": "assistant", "content": ""},
                                "finish_reason": None,
                            }
                        ],
                    }

                first_seq = output.outputs[0]
                full_text = first_seq.text
                delta = full_text[prev_len:]
                prev_len = len(full_text)
                if first_seq.finish_reason:
                    last_finish_reason = first_seq.finish_reason
                if delta:
                    for field_name, piece in think_parser.feed(delta):
                        yield {
                            "id": request_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {field_name: piece},
                                    "finish_reason": None,
                                }
                            ],
                        }

            if not saw_real_output:
                raise RuntimeError(
                    f"vLLM 流式引擎未产生任何输出：request_id={request_id}"
                )

            for field_name, piece in think_parser.finish():
                yield {
                    "id": request_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {field_name: piece},
                            "finish_reason": None,
                        }
                    ],
                }

            yield {
                "id": request_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [
                    {
                        "index": 0,
                        "delta": {},
                        "finish_reason": last_finish_reason or "stop",
                    }
                ],
            }
            completed = True
        finally:
            self._active_request_ids.discard(request_id)
            if not completed:
                try:
                    await self.abort(request_id)
                except Exception:
                    pass

    async def unload(self) -> None:
        """停止接单 -> 中止全部在途请求 -> 关闭底层引擎（失败保留引用且上抛异常，T06 / F15 / D04）。"""
        self._accepting_requests = False
        self._is_ready = False

        if self._engine is None:
            self._active_request_ids.clear()
            return

        # 1. 受控中止仍未结束的在途请求
        abort_errors: List[str] = []
        for req_id in list(self._active_request_ids):
            try:
                await self.abort(req_id)
            except BaseException as exc:
                abort_errors.append(f"{req_id}: {type(exc).__name__}: {exc}")
            finally:
                self._active_request_ids.discard(req_id)

        # 2. 按受支持后端接口关闭引擎，失败时保留 self._engine 供下次重试且不吞异常
        shutdown_candidates = [
            (attr, getattr(self._engine, attr, None))
            for attr in ("shutdown_background_loop", "shutdown")
            if callable(getattr(self._engine, attr, None))
        ]

        if not shutdown_candidates:
            raise RuntimeError(
                "底层 vLLM 引擎未暴露受支持的关闭接口 "
                "(shutdown_background_loop / shutdown)，无法确认退出"
            )

        last_shutdown_error: Optional[BaseException] = None
        shutdown_succeeded = False
        for attr_name, fn in shutdown_candidates:
            try:
                res = fn()
                if inspect.isawaitable(res):
                    await res
                shutdown_succeeded = True
                logger.info("VLLMEngine backend closed via %s", attr_name)
                break
            except BaseException as exc:
                last_shutdown_error = exc
                logger.error(
                    "VLLMEngine shutdown via %s failed: %s",
                    attr_name,
                    exc,
                )

        if not shutdown_succeeded:
            assert last_shutdown_error is not None
            raise RuntimeError(
                f"VLLMEngine 后端关闭失败，保留引擎引用以便重试：{last_shutdown_error}"
            ) from last_shutdown_error

        # 3. 确认关闭成功后释放引用，再执行辅助 GC / CUDA cache 清理（D04）
        engine_ref = self._engine
        self._engine = None
        del engine_ref
        gc.collect()
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None and torch_mod.cuda.is_available():
            torch_mod.cuda.empty_cache()

        if abort_errors:
            raise RuntimeError(
                f"VLLMEngine 卸载时存在未成功中止的请求：{'; '.join(abort_errors)}"
            )

    async def health_check(self, timeout_seconds: Optional[float] = None) -> bool:
        """带超时的真实后端健康探测；不支持以“引用非空”冒充健康（T17 / D10）。"""
        if not self._is_ready or self._engine is None:
            return False

        check_fn = getattr(self._engine, "check_health", None)
        if not callable(check_fn):
            logger.warning(
                "VLLMEngine backend lacks check_health(); "
                "refusing to report healthy from local reference alone"
            )
            return False

        timeout = (
            float(timeout_seconds)
            if timeout_seconds is not None
            else (
                self._parsed_params.health_check_timeout_seconds
                if self._parsed_params is not None
                else 5.0
            )
        )

        try:
            result = check_fn()
            if inspect.isawaitable(result):
                await asyncio.wait_for(result, timeout=timeout)
            return True
        except Exception as exc:
            logger.warning("VLLMEngine health_check failed: %s", exc)
            return False
