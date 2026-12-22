"""InferenceService 完整配置（单副本运行时规格与拓扑单一事实来源，T18 / D06 / F01 / F09 / F12）。"""

import copy
from typing import Any, Dict, Optional

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from core.resources.device import normalize_vram_requirement_mode
from core.types import (
    DeploymentSpec,
    ModelMetadata,
    ResourceRequirement,
    parse_strict_bool,
)

VALID_EXECUTION_MODES = frozenset({"auto", "local", "ray_actor"})


class InferenceServiceConfig(BaseModel):
    """创建一个单副本 InferenceService 所需的完整配置。

    关键约束：
    - `model_metadata.resource_req` 是推荐资源需求，可通过 `resource_requirement` 覆盖；
      仅当模型显式声明 `model_metadata.min_resource_req` 时，覆盖不得低于该硬最低要求（D06）。
    - 统一在装配期收敛 `effective_tensor_parallel_size()` 与 `effective_vram_requirement_mode()`，
      消除 ResourceManager 与 Engine 之间的配置分歧（F12）。
    - `execution_mode` 支持 `auto`（Ray 资源自动启用分布式 Actor，本地/测试资源走进程内）、
      `local`（进程内）与 `ray_actor`（强制分布式 Ray Actor）（F01）。
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    service_id: str
    tenant_id: str

    # Model 配置
    model_metadata: ModelMetadata

    # Engine 配置
    engine_name: str
    engine_params: Dict[str, Any] = Field(default_factory=dict)

    # Resource 配置
    resource_provider: str = "ray_serve"
    resource_requirement: Optional[ResourceRequirement] = None
    resource_params: Dict[str, Any] = Field(default_factory=dict)

    # 运行时执行载体与生命周期超时配置
    execution_mode: str = Field(
        default="auto",
        description="执行载体模式：auto | local | ray_actor",
    )
    warmup_enabled: bool = True
    drain_timeout_seconds: float = Field(
        default=30.0,
        gt=0,
        allow_inf_nan=False,
        description="停机排空在途推理请求的最大有限等待秒数",
    )
    cleanup_timeout_seconds: Optional[float] = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="单步清理操作最大等待秒数（未指定时取 max(5.0, drain_timeout_seconds)）",
    )
    abort_grace_timeout_seconds: float = Field(
        default=3.0,
        gt=0,
        allow_inf_nan=False,
        description="清理超时发起取消后等待底层协程退出的硬截止宽限秒数（F09）",
    )

    @field_validator(
        "service_id",
        "tenant_id",
        "engine_name",
        "resource_provider",
        "execution_mode",
    )
    @classmethod
    def validate_non_empty(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("配置字段不能为空")
        return normalized

    @field_validator("engine_name", "resource_provider", "execution_mode")
    @classmethod
    def normalize_name(cls, value: str) -> str:
        return value.strip().lower()

    @field_validator("execution_mode")
    @classmethod
    def validate_execution_mode(cls, value: str) -> str:
        if value not in VALID_EXECUTION_MODES:
            raise ValueError(
                f"不支持的 execution_mode='{value}'，仅支持 {sorted(VALID_EXECUTION_MODES)}"
            )
        return value

    @field_validator("engine_params", "resource_params", mode="after")
    @classmethod
    def deepcopy_dict_fields(cls, value: Dict[str, Any]) -> Dict[str, Any]:
        return copy.deepcopy(value)

    @model_validator(mode="after")
    def validate_against_hard_minimum_resource(self) -> "InferenceServiceConfig":
        """校验硬最低资源下限（D06）以及 TP/显存模式的跨组件单一事实一致性（F12）。"""
        hard_min = self.model_metadata.min_resource_req
        if hard_min is not None:
            effective = self.effective_resource_requirement()
            if effective.gpu_count < hard_min.gpu_count:
                raise ValueError(
                    f"生效 gpu_count({effective.gpu_count}) 低于模型硬最低要求({hard_min.gpu_count})"
                )
            if effective.min_vram_gb < hard_min.min_vram_gb:
                raise ValueError(
                    f"生效 min_vram_gb({effective.min_vram_gb}) 低于模型硬最低要求({hard_min.min_vram_gb})"
                )
            if effective.cpu_cores < hard_min.cpu_cores:
                raise ValueError(
                    f"生效 cpu_cores({effective.cpu_cores}) 低于模型硬最低要求({hard_min.cpu_cores})"
                )
            if effective.memory_gb < hard_min.memory_gb:
                raise ValueError(
                    f"生效 memory_gb({effective.memory_gb}) 低于模型硬最低要求({hard_min.memory_gb})"
                )

        # F12：构造期统一验证 TP 与显存核验模式无跨字典冲突
        self.effective_vram_requirement_mode()
        self.effective_tensor_parallel_size()
        return self

    def effective_resource_requirement(self) -> ResourceRequirement:
        """返回服务实际使用的资源要求（未显式覆盖时使用模型推荐要求）。"""
        requirement = (
            self.resource_requirement
            or self.model_metadata.resource_req
        )
        return requirement.model_copy(deep=True)

    def effective_vram_requirement_mode(self) -> str:
        """收敛统一的显存核验模式（per_gpu | total），拒绝 engine_params 与 resource_params 冲突（F12）。"""
        eng_raw = self.engine_params.get("vram_requirement_mode")
        res_raw = self.resource_params.get("vram_requirement_mode")

        eng_mode = (
            normalize_vram_requirement_mode(str(eng_raw))
            if eng_raw is not None
            else None
        )
        res_mode = (
            normalize_vram_requirement_mode(str(res_raw))
            if res_raw is not None
            else None
        )

        if eng_mode is not None and res_mode is not None and eng_mode != res_mode:
            raise ValueError(
                f"显存核验模式配置冲突：engine_params.vram_requirement_mode='{eng_mode}' "
                f"但 resource_params.vram_requirement_mode='{res_mode}'"
            )

        return eng_mode or res_mode or "per_gpu"

    def effective_tensor_parallel_size(self) -> Optional[int]:
        """收敛统一的张量并行度 TP，保证 Ray Bundle 切片数与引擎并行度一致（F12）。"""
        effective_req = self.effective_resource_requirement()
        eng_tp = self.engine_params.get("tensor_parallel_size")
        res_tp = self.resource_params.get("tensor_parallel_size")

        for field_label, raw_val in (
            ("engine_params.tensor_parallel_size", eng_tp),
            ("resource_params.tensor_parallel_size", res_tp),
        ):
            if raw_val is not None:
                if isinstance(raw_val, bool) or not isinstance(raw_val, int):
                    raise ValueError(f"{field_label}({raw_val!r}) 必须是正整数")

        if effective_req.gpu_count <= 0:
            if eng_tp is not None or (res_tp is not None and res_tp != 0):
                raise ValueError(
                    "当生效 gpu_count == 0 时，不能指定正数 tensor_parallel_size"
                )
            return None

        if eng_tp is not None and res_tp is not None and eng_tp != res_tp:
            raise ValueError(
                f"并行度配置冲突：engine_params.tensor_parallel_size={eng_tp} "
                f"但 resource_params.tensor_parallel_size={res_tp}"
            )

        explicit_tp = eng_tp if eng_tp is not None else res_tp
        if explicit_tp is None:
            return effective_req.gpu_count

        if explicit_tp < 1 or explicit_tp > effective_req.gpu_count:
            raise ValueError(
                f"tensor_parallel_size({explicit_tp}) 超出生效 gpu_count({effective_req.gpu_count}) 范围"
            )

        allow_unused = parse_strict_bool(
            self.resource_params.get("allow_unused_gpus", False),
            "resource_params.allow_unused_gpus",
        )
        if explicit_tp != effective_req.gpu_count and not allow_unused:
            raise ValueError(
                f"单副本服务 tensor_parallel_size({explicit_tp}) 与生效 gpu_count({effective_req.gpu_count}) "
                "不一致，禁止无意预留闲置 GPU Bundle"
            )

        return explicit_tp

    def effective_resource_options(self) -> Dict[str, Any]:
        """构造注入 ResourceManager 的标准化参数字典（携带权威 TP 与显存模式，F12）。"""
        opts = copy.deepcopy(self.resource_params)
        opts["vram_requirement_mode"] = self.effective_vram_requirement_mode()
        tp_size = self.effective_tensor_parallel_size()
        if tp_size is not None:
            opts["tensor_parallel_size"] = tp_size
        return opts

    @classmethod
    def from_deployment_spec(
        cls,
        spec: DeploymentSpec,
        *,
        resource_requirement: Optional[ResourceRequirement] = None,
        resource_params: Optional[Dict[str, Any]] = None,
        execution_mode: str = "auto",
        warmup_enabled: bool = True,
        drain_timeout_seconds: float = 30.0,
    ) -> "InferenceServiceConfig":
        """从控制面 DeploymentSpec 构造单副本运行时 InferenceServiceConfig。"""
        return cls(
            service_id=spec.deployment_id,
            tenant_id=spec.tenant_id,
            model_metadata=spec.model_metadata.model_copy(deep=True),
            engine_name=spec.engine_name,
            engine_params=copy.deepcopy(spec.engine_params),
            resource_provider=spec.resource_provider,
            resource_requirement=(
                resource_requirement.model_copy(deep=True)
                if resource_requirement is not None
                else None
            ),
            resource_params=copy.deepcopy(resource_params or {}),
            execution_mode=execution_mode,
            warmup_enabled=warmup_enabled,
            drain_timeout_seconds=drain_timeout_seconds,
        )
