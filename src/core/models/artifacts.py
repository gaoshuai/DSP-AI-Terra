"""模型制品 URI 与版本解析器（T13 / F07）。

职责边界：
- 将平台 URI（本地目录、标准 HF repo ID、`hf://org/repo[@revision]`、或已映射本地缓存的 `s3://`）
  解析为底层推理引擎可直接消费的 `(model_ref, revision)`；
- 校验 URI 中声明的 revision 与 `engine_params.revision` 是否冲突；
- 本地路径可读性校验支持在真实 Worker 加载阶段（`verify_local_exists=True`）执行，
  避免仅在控制面误判 Worker 节点文件可见性；
- 不在本模块擅自下载权重或执行任意远程协议。
"""

from dataclasses import dataclass
import os
from pathlib import Path
import re
from typing import Optional
from urllib.parse import unquote, urlparse

_HF_REPO_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")


@dataclass(frozen=True)
class ResolvedModelArtifact:
    """解析后的标准模型制品引用。"""

    source_kind: str  # "local" | "huggingface"
    model_ref: str
    revision: Optional[str]
    original_uri: str


def _merge_revision(
    uri_revision: Optional[str],
    engine_revision: Optional[str],
) -> Optional[str]:
    u_rev = uri_revision.strip() if isinstance(uri_revision, str) and uri_revision.strip() else None
    e_rev = engine_revision.strip() if isinstance(engine_revision, str) and engine_revision.strip() else None
    if u_rev and e_rev and u_rev != e_rev:
        raise ValueError(
            f"模型 revision 冲突：source_uri 指定 '{u_rev}'，但 engine_params.revision 指定 '{e_rev}'"
        )
    return u_rev or e_rev


def _verify_local_dir(path_str: str) -> None:
    target = Path(path_str)
    if not target.exists():
        raise FileNotFoundError(f"本地模型制品路径不存在：{path_str}")
    if not target.is_dir():
        raise ValueError(f"本地模型制品路径必须是目录：{path_str}")
    if not os.access(target, os.R_OK):
        raise PermissionError(f"本地模型制品目录不可读：{path_str}")


def resolve_model_artifact(
    source_uri: str,
    *,
    engine_revision: Optional[str] = None,
    local_cache_dir: Optional[str] = None,
    verify_local_exists: bool = False,
) -> ResolvedModelArtifact:
    """解析平台 `source_uri` 为后端模型参数与固定 revision（T13）。"""
    if not isinstance(source_uri, str) or not source_uri.strip():
        raise ValueError("source_uri 必须是非空字符串")

    raw = source_uri.strip()

    # 1. Windows 盘符路径（例如 C:\models\qwen）直接按本地路径处理，避免 urlparse 误识别 scheme="c"
    if _WINDOWS_DRIVE_RE.match(raw) or raw.startswith(("/", "./", "../", "~")):
        expanded = os.path.expanduser(raw)
        if verify_local_exists:
            _verify_local_dir(expanded)
        return ResolvedModelArtifact(
            source_kind="local",
            model_ref=expanded,
            revision=_merge_revision(None, engine_revision),
            original_uri=raw,
        )

    # 2. 带显式协议前缀的 URI
    if "://" in raw:
        parsed = urlparse(raw)
        scheme = parsed.scheme.lower()

        if scheme == "hf":
            # hf://org/repo 或 hf://org/repo@revision
            repo_and_rev = f"{parsed.netloc}{parsed.path}".strip("/")
            uri_rev: Optional[str] = None
            if "@" in repo_and_rev:
                repo_part, uri_rev = repo_and_rev.split("@", 1)
                if not uri_rev.strip():
                    raise ValueError(f"非法的 hf:// revision 语法：{raw}")
            else:
                repo_part = repo_and_rev

            if ".." in repo_part or not _HF_REPO_RE.match(repo_part):
                raise ValueError(
                    f"非法的 HuggingFace 仓库标识 '{repo_part}'，期望格式 hf://org/repo[@revision]"
                )
            resolved_rev = _merge_revision(uri_rev, engine_revision)
            return ResolvedModelArtifact(
                source_kind="huggingface",
                model_ref=repo_part,
                revision=resolved_rev,
                original_uri=raw,
            )

        if scheme == "file":
            if parsed.netloc and parsed.netloc.lower() != "localhost":
                raise ValueError(f"不支持远程 file:// 主机：{raw}")
            local_path = unquote(parsed.path)
            if verify_local_exists:
                _verify_local_dir(local_path)
            return ResolvedModelArtifact(
                source_kind="local",
                model_ref=local_path,
                revision=_merge_revision(None, engine_revision),
                original_uri=raw,
            )

        if scheme == "s3":
            if local_cache_dir and local_cache_dir.strip():
                cache_root = os.path.expanduser(local_cache_dir.strip())
                if verify_local_exists:
                    _verify_local_dir(cache_root)
                return ResolvedModelArtifact(
                    source_kind="local",
                    model_ref=cache_root,
                    revision=_merge_revision(None, engine_revision),
                    original_uri=raw,
                )
            raise ValueError(
                f"当前引擎未直接支持远程对象存储协议 '{raw}'，"
                "请先将权重同步/挂载至 Worker 本地目录并通过 local_cache_dir 指定缓存路径"
            )

        raise ValueError(
            f"不支持的模型制品协议 '{scheme}://'，当前仅支持本地目录、HF repo ID、hf:// 或带 local_cache_dir 的 s3://"
        )

    # 3. 无协议前缀：先判断是否为标准 HF repo ID（org/repo），否则按相对本地路径
    if _HF_REPO_RE.match(raw) and not Path(raw).exists():
        return ResolvedModelArtifact(
            source_kind="huggingface",
            model_ref=raw,
            revision=_merge_revision(None, engine_revision),
            original_uri=raw,
        )

    if verify_local_exists:
        _verify_local_dir(raw)
    return ResolvedModelArtifact(
        source_kind="local",
        model_ref=raw,
        revision=_merge_revision(None, engine_revision),
        original_uri=raw,
    )
