"""计算节点物理设备与显存核验工具（F07 / T16 / D08）。

归属底层 resources 层，供引擎适配器与分布式 Worker 运行时共同调用，
消除 engines 层对 services 层的跨层反向依赖。
"""

from typing import Callable, List, Optional

VALID_VRAM_REQUIREMENT_MODES = frozenset({"per_gpu", "total"})


def normalize_vram_requirement_mode(mode: str) -> str:
    """校验并标准化显存核验模式（仅允许 per_gpu 或 total）。"""
    if not isinstance(mode, str) or not mode.strip():
        raise ValueError("vram_requirement_mode 必须是非空字符串")
    normalized = mode.strip().lower()
    if normalized not in VALID_VRAM_REQUIREMENT_MODES:
        raise ValueError(
            f"不支持的 vram_requirement_mode='{mode}'，"
            f"仅支持 {sorted(VALID_VRAM_REQUIREMENT_MODES)}"
        )
    return normalized


def _default_cuda_vram_inspector() -> Optional[List[float]]:
    """探测当前 Worker 进程可见的全部 CUDA 设备物理显存（单位 GiB）。无 CUDA 时返回 None。"""
    try:
        import torch
    except ImportError:
        return None

    if not torch.cuda.is_available():
        return None

    count = torch.cuda.device_count()
    return [
        torch.cuda.get_device_properties(idx).total_memory / float(1024**3)
        for idx in range(count)
    ]


def verify_visible_gpu_vram(
    min_vram_gb: int,
    required_gpu_count: int,
    *,
    vram_mode: str = "per_gpu",
    device_inspector: Optional[Callable[[], Optional[List[float]]]] = None,
) -> None:
    """在真实计算 Worker 加载模型权重前核验可见 GPU 数量与物理显存容量（T16 / D08 / F07）。

    - 使用 GiB (1024**3 字节) 与 min_vram_gb 比较；
    - `vram_mode="per_gpu"`：要求每张分配的可见卡均满足 `>= min_vram_gb`；
    - `vram_mode="total"`：要求前 `required_gpu_count` 张可见卡总显存满足 `>= min_vram_gb`；
    - 若环境无 CUDA（如纯单测环境），inspector 返回 None 时跳过物理设备检查。
    """
    normalized_mode = normalize_vram_requirement_mode(vram_mode)

    if required_gpu_count <= 0 or min_vram_gb <= 0:
        return

    inspector = device_inspector or _default_cuda_vram_inspector
    visible_gib = inspector()
    if visible_gib is None:
        return

    if len(visible_gib) < required_gpu_count:
        raise RuntimeError(
            f"Worker 可见 GPU 数量不足：可见 {len(visible_gib)} 张，需要 {required_gpu_count} 张"
        )

    allocated_devices = visible_gib[:required_gpu_count]
    if normalized_mode == "total":
        total_gib = sum(allocated_devices)
        if total_gib < float(min_vram_gb):
            raise RuntimeError(
                f"Worker 分配的 {required_gpu_count} 张 GPU 总显存不足："
                f"实际 {total_gib:.2f} GiB < 所需 {min_vram_gb} GiB"
            )
        return

    # 默认 per_gpu：逐卡核验，避免单卡显存不均导致加载期 OOM
    for idx, device_gib in enumerate(allocated_devices):
        if device_gib < float(min_vram_gb):
            raise RuntimeError(
                f"Worker 可见 GPU[{idx}] 显存不足："
                f"实际 {device_gib:.2f} GiB < 所需 {min_vram_gb} GiB"
            )
