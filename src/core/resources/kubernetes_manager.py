"""Kubernetes / KubeRay 原生计算资源管理器预留模块。

说明：
- 当前平台默认通过 `RayResourceManager`（provider="ray_serve"）管理算力预留与 Placement Group。
- 在正式接入原生 Kubernetes Pod / KubeRay CRD 控制器之前，本模块不向 `ResourceManagerFactory`
  注册半成品或空实现类，确保 `ResourceManagerFactory.list_registered_providers()` 仅暴露真正可用的资源后端。
"""

__all__: list[str] = []
