from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import (
    BaseModel,
    Field,
    field_validator,
    model_validator,
)

# 常见计算精度名（属于 dtype 而非量化算法 quantization，用于防止混淆配置，T14）
DTYPE_ALIAS_VALUES = {"fp16", "bf16", "fp32", "float16", "bfloat16", "float32", "half", "auto"}

_TRUE_STRINGS = frozenset({"true", "1", "yes", "on"})
_FALSE_STRINGS = frozenset({"false", "0", "no", "off"})


def parse_strict_bool(value: Any, field_name: str = "flag") -> bool:
    """严格解析布尔安全开关，杜绝 bool('false') == True 的 Fail-Open 配置漏洞。"""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if cleaned in _TRUE_STRINGS:
            return True
        if cleaned in _FALSE_STRINGS:
            return False
        raise ValueError(
            f"配置开关 {field_name}({value!r}) 不是合法布尔字符串，"
            "仅支持 true/false/1/0/yes/no/on/off"
        )
    raise ValueError(
        f"配置开关 {field_name}({value!r}) 必须是 bool 或明确布尔字符串，"
        f"实际类型为 {type(value).__name__}"
    )


class ModelType(str, Enum):
    OBJECT_DETECTION = "object_detection"
    SEGMENTATION = "segmentation"
    LLM = "language_model"
    VLM = "vision_language_model"
    EMBEDDING = "embedding_model"
    IMAGE_GEN = "image_generation_model"
    VIDEO_GEN = "video_generation_model"
    ASR = "speech_recognition_model"
    TTS = "speech_synthesis_model"
    SCENE_3D_UNDERSTANDING = "3d_scene_understanding"
    RECONSTRUCTION_3D = "3d_reconstruction"
    GENERATION_3D = "3d_generation"


class Modality(str, Enum):
    TEXT = "text"
    IMAGE = "image"
    VIDEO = "video"
    AUDIO = "audio"
    POINT_CLOUD = "point_cloud"
    MODEL_3D = "model_3d"


class ResourceRequirement(BaseModel):
    gpu_count: int = Field(default=1, ge=0)
    gpu_type: Optional[str] = Field(
        default=None,
        description="A100-80G, H100-80G, L40S",
    )
    min_vram_gb: int = Field(default=16, ge=0)
    cpu_cores: float = Field(default=4.0, gt=0, allow_inf_nan=False)
    memory_gb: int = Field(default=16, ge=1)

    @field_validator("gpu_type")
    @classmethod
    def normalize_gpu_type(
        cls,
        value: Optional[str],
    ) -> Optional[str]:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned if cleaned else None

    @model_validator(mode="after")
    def validate_gpu_consistency(
        self,
    ) -> "ResourceRequirement":
        if self.gpu_count > 0 and self.min_vram_gb < 1:
            raise ValueError(
                "当 gpu_count > 0 时，min_vram_gb 必须大于等于 1"
            )
        if self.gpu_count == 0 and self.gpu_type is not None:
            raise ValueError(
                "当 gpu_count == 0（纯 CPU 模式）时，不能指定 gpu_type"
            )
        return self


class ModelMetadata(BaseModel):
    model_id: str
    name: str
    version: str
    model_type: ModelType
    source_uri: str  # 本地路径、HF repo ID 或 hf://org/repo[@revision]
    supported_engines: List[str]
    dtype: Optional[str] = None  # auto, float16, bfloat16, float32
    quantization: Optional[str] = None  # awq, gptq, fp8, marlin, bitsandbytes
    max_context_length: Optional[int] = None
    resource_req: ResourceRequirement  # 推荐资源需求（非硬最低下限，D06）
    min_resource_req: Optional[ResourceRequirement] = None  # 可选显式硬最低资源要求（D06）
    extra_config: Dict[str, Any] = Field(default_factory=dict)

    @field_validator(
        "model_id",
        "name",
        "version",
        "source_uri",
    )
    @classmethod
    def validate_non_empty_str(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("模型元数据字符串字段不能为空")
        return cleaned

    @field_validator("dtype")
    @classmethod
    def normalize_dtype(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = value.strip().lower()
        if not cleaned:
            return None
        alias_map = {
            "fp16": "float16",
            "bf16": "bfloat16",
            "fp32": "float32",
        }
        return alias_map.get(cleaned, cleaned)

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
                f"'{cleaned}' 属于计算精度 dtype 而非量化算法 quantization，"
                "请改用 dtype 字段（如 dtype='float16' / 'bfloat16'）"
            )
        return cleaned

    @field_validator("supported_engines")
    @classmethod
    def normalize_supported_engines(
        cls,
        engines: List[str],
    ) -> List[str]:
        normalized: List[str] = []
        seen = set()
        for item in engines:
            if not isinstance(item, str):
                raise ValueError("supported_engines 元素必须是字符串")
            name = item.strip().lower()
            if name and name not in seen:
                seen.add(name)
                normalized.append(name)
        if not normalized:
            raise ValueError("supported_engines 至少需要声明一个支持的推理引擎")
        return normalized


class DeploymentStatus(str, Enum):
    PENDING = "PENDING"
    VALIDATING = "VALIDATING"
    SCHEDULING = "SCHEDULING"
    LOADING = "LOADING"
    RUNNING = "RUNNING"
    SCALING = "SCALING"
    STOPPED = "STOPPED"
    FAILED = "FAILED"


class DeploymentSpec(BaseModel):
    """
    声明式部署规范（纯数据对象）：
    控制面与数据面之间唯一的通信契约；副本扩缩容字段（min_replicas / max_replicas /
    target_ongoing_requests）由外层部署控制器消费，单副本 InferenceServiceConfig 不负责扩缩容。
    """

    deployment_id: str
    tenant_id: str
    model_metadata: ModelMetadata
    engine_name: str
    engine_params: Dict[str, Any] = Field(default_factory=dict)

    # 资源与扩缩容配置（外层控制器契约）
    resource_provider: str = "ray_serve"
    min_replicas: int = Field(default=1, ge=0)
    max_replicas: int = Field(default=2, ge=1)
    target_ongoing_requests: int = Field(default=10, ge=1)

    @field_validator(
        "deployment_id",
        "tenant_id",
        "engine_name",
        "resource_provider",
    )
    @classmethod
    def validate_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("部署规范字段不能为空")
        return cleaned

    @field_validator("engine_name", "resource_provider")
    @classmethod
    def normalize_lower(cls, value: str) -> str:
        return value.strip().lower()

    @model_validator(mode="after")
    def validate_replica_bounds(self) -> "DeploymentSpec":
        if self.min_replicas > self.max_replicas:
            raise ValueError(
                f"min_replicas({self.min_replicas}) 不能大于 max_replicas({self.max_replicas})"
            )
        return self
