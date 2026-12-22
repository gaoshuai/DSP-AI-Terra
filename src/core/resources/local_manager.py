"""In-process resource provider for one CPU or CUDA device."""

from dataclasses import replace
import re
from typing import Any

from core.resources.base import BaseResourceManager, ResourceExecutionContext, ResourceState


class LocalResourceManager(BaseResourceManager):
    @property
    def native_handle(self) -> str | None:
        return self.options["device"] if self.is_ready else None

    def validate(self) -> None:
        device = self.options.get("device", "cpu")
        if not isinstance(device, str) or not re.fullmatch(r"cpu|cuda(?::[0-9]+)?", device):
            raise ValueError("Device must be cpu, cuda, or cuda:<index>")
        if self.requirement.gpu_count != int(device != "cpu"):
            raise ValueError("Local provider requires zero GPUs for CPU or one GPU for CUDA")
        if self.requirement.gpu_type is not None:
            raise ValueError("Select the local GPU by device index instead of GPU type")
        self.options["device"] = "cuda:0" if device == "cuda" else device

    async def allocate(self) -> None:
        device = self.options["device"]
        if device != "cpu":
            import torch

            index = int(device.split(":")[1])
            if not torch.cuda.is_available() or index >= torch.cuda.device_count():
                raise RuntimeError(f"CUDA device {device} is unavailable")
            properties = torch.cuda.get_device_properties(index)
            if properties.total_memory < self.requirement.min_vram_gb * 1024**3:
                raise RuntimeError(f"CUDA device {device} has insufficient VRAM")
        self.state = ResourceState.ALLOCATED

    def execution_options(self, slot: int = -1) -> dict[str, Any]:
        return {"device": self.options["device"]}

    def execution_context(self) -> ResourceExecutionContext:
        return replace(super().execution_context(), scheduling_options=self.execution_options())

    async def health_check(self) -> bool:
        return self.is_ready

    async def release(self) -> None:
        self.state = ResourceState.RELEASED
