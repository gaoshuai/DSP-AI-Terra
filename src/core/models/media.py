"""多模态媒体安全校验、统一固定 IP HTTP 路径、解码前预算预扣减及取消安全有界解码器（T10 / T11 / D02 / D07 / D09 / F14）。"""

import asyncio
import base64
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import io
import ipaddress
import socket
import threading
from typing import TYPE_CHECKING, Any, Callable, Deque, Optional, Tuple, TypeVar
from urllib.parse import urlparse, urlunparse

import httpx

if TYPE_CHECKING:
    from PIL import Image

T = TypeVar("T")

ALLOWED_MEDIA_SCHEMES = {"http", "https"}
DEFAULT_MAX_IMAGE_BYTES = 20 * 1024 * 1024          # 单图压缩字节上限 20 MiB
DEFAULT_MAX_IMAGE_PIXELS = 20_000_000               # 单图像素总数上限 20 MP
DEFAULT_MAX_REQUEST_COMPRESSED_BYTES = 40 * 1024 * 1024  # 请求累计压缩字节上限
DEFAULT_MAX_REQUEST_PIXELS = 64_000_000             # 请求累计像素上限
DEFAULT_MAX_REQUEST_DECODED_BYTES = 192 * 1024 * 1024    # 请求累计估算 RGB 解码字节上限 (width*height*3)
STREAM_CHUNK_BYTES = 64 * 1024


@dataclass(frozen=True)
class MediaPolicy:
    """可配置的媒体安全与预算策略（区分压缩字节、像素数与估算 RGB 解码内存三类单位，D07）。"""

    max_image_bytes: int = DEFAULT_MAX_IMAGE_BYTES
    max_image_pixels: int = DEFAULT_MAX_IMAGE_PIXELS
    max_request_compressed_bytes: int = DEFAULT_MAX_REQUEST_COMPRESSED_BYTES
    max_request_pixels: int = DEFAULT_MAX_REQUEST_PIXELS
    max_request_decoded_bytes: int = DEFAULT_MAX_REQUEST_DECODED_BYTES
    allow_http_urls: bool = True
    timeout_seconds: float = 15.0


class RequestMediaBudget:
    """单次推理请求的媒体累计资源预算跟踪器（支持解码前线程安全预扣减与失败回滚，T11 / F14）。"""

    def __init__(self, policy: MediaPolicy) -> None:
        self.policy = policy
        self.compressed_bytes: int = 0
        self.total_pixels: int = 0
        self.decoded_rgb_bytes: int = 0
        self._lock = threading.Lock()

    def reserve_compressed_bytes(self, size: int) -> None:
        with self._lock:
            if self.compressed_bytes + size > self.policy.max_request_compressed_bytes:
                raise ValueError(
                    f"请求累计媒体压缩字节 ({self.compressed_bytes + size}) "
                    f"超出上限 ({self.policy.max_request_compressed_bytes})"
                )
            self.compressed_bytes += size

    def reserve_decoded_image(self, width: int, height: int) -> None:
        pixels = width * height
        rgb_bytes = pixels * 3
        with self._lock:
            if self.total_pixels + pixels > self.policy.max_request_pixels:
                raise ValueError(
                    f"请求累计图像像素 ({self.total_pixels + pixels}) "
                    f"超出上限 ({self.policy.max_request_pixels})"
                )
            if self.decoded_rgb_bytes + rgb_bytes > self.policy.max_request_decoded_bytes:
                raise ValueError(
                    f"请求累计图像估算解码内存 ({self.decoded_rgb_bytes + rgb_bytes} B) "
                    f"超出上限 ({self.policy.max_request_decoded_bytes} B)"
                )
            self.total_pixels += pixels
            self.decoded_rgb_bytes += rgb_bytes

    def release_decoded_image(self, width: int, height: int) -> None:
        """当头信息预扣减通过但后续像素体解压损坏失败时，回滚预留额度。"""
        pixels = width * height
        rgb_bytes = pixels * 3
        with self._lock:
            self.total_pixels = max(0, self.total_pixels - pixels)
            self.decoded_rgb_bytes = max(0, self.decoded_rgb_bytes - rgb_bytes)


class BoundedDecodeExecutor:
    """取消安全的有界同步解码执行器（D09）。

    与普通 `async with semaphore: await asyncio.to_thread(...)` 不同：
    容量配额在工作线程真正退出（`finally`）时才归还，而不是在等待协程被取消时归还。
    因此即使上游频繁取消并重新提交，后台实际运行中的解码线程数也严格不超过 `max_workers`，
    排队+运行总数不超过 `max_workers + max_queue`。
    """

    def __init__(
        self,
        *,
        max_workers: int = 4,
        max_queue: int = 16,
    ) -> None:
        if max_workers < 1:
            raise ValueError("max_workers 必须大于等于 1")
        if max_queue < 0:
            raise ValueError("max_queue 不能为负数")
        self._max_workers = max_workers
        self._max_queue = max_queue
        self._pool = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="dsp-media-decode",
        )
        self._lock = threading.Lock()
        self._running_workers: int = 0
        self._waiters: Deque[Tuple[asyncio.AbstractEventLoop, asyncio.Future[None]]] = deque()
        self._closed: bool = False

    @property
    def max_workers(self) -> int:
        return self._max_workers

    @property
    def running_workers(self) -> int:
        with self._lock:
            return self._running_workers

    @property
    def queued_waiters(self) -> int:
        with self._lock:
            return len(self._waiters)

    async def run(self, fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        loop = asyncio.get_running_loop()
        waiter: Optional[asyncio.Future[None]] = None

        with self._lock:
            if self._closed:
                raise RuntimeError("BoundedDecodeExecutor 已关闭")
            if self._running_workers < self._max_workers:
                self._running_workers += 1
            else:
                if len(self._waiters) >= self._max_queue:
                    raise RuntimeError("媒体解码队列已满，请稍后重试")
                waiter = loop.create_future()
                self._waiters.append((loop, waiter))

        if waiter is not None:
            try:
                await waiter
            except BaseException:
                removed = False
                with self._lock:
                    try:
                        self._waiters.remove((loop, waiter))
                        removed = True
                    except ValueError:
                        removed = False
                if not removed and waiter.done() and not waiter.cancelled():
                    self._release_worker_slot()
                raise

        def _execute_and_release() -> T:
            try:
                return fn(*args, **kwargs)
            finally:
                self._release_worker_slot()

        try:
            cf_future = self._pool.submit(_execute_and_release)
        except BaseException:
            self._release_worker_slot()
            raise

        return await asyncio.wrap_future(cf_future, loop=loop)

    def _release_worker_slot(self) -> None:
        next_item: Optional[Tuple[asyncio.AbstractEventLoop, asyncio.Future[None]]] = None
        with self._lock:
            while self._waiters:
                candidate_loop, candidate_fut = self._waiters.popleft()
                if not candidate_fut.done():
                    next_item = (candidate_loop, candidate_fut)
                    break
            if next_item is None:
                self._running_workers = max(0, self._running_workers - 1)

        if next_item is not None:
            target_loop, target_fut = next_item

            def _wake() -> None:
                if not target_fut.done():
                    target_fut.set_result(None)
                else:
                    self._release_worker_slot()

            try:
                target_loop.call_soon_threadsafe(_wake)
            except RuntimeError:
                self._release_worker_slot()

    def shutdown(self, wait: bool = True) -> None:
        with self._lock:
            self._closed = True
            pending = list(self._waiters)
            self._waiters.clear()
        for target_loop, fut in pending:
            try:
                target_loop.call_soon_threadsafe(fut.cancel)
            except RuntimeError:
                pass
        self._pool.shutdown(wait=wait)


_DEFAULT_DECODE_EXECUTOR = BoundedDecodeExecutor(max_workers=4, max_queue=16)


def get_default_decode_executor() -> BoundedDecodeExecutor:
    return _DEFAULT_DECODE_EXECUTOR


def _assert_public_ip(ip_str: str, hostname: str) -> ipaddress._BaseAddress:
    """采用白名单语义（必须为 is_global）校验公网 IP，拦截 RFC 6598 共享地址（100.64.0.0/10）及 IPv6 映射内网地址。"""
    ip = ipaddress.ip_address(ip_str)
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            _assert_public_ip(str(ip.ipv4_mapped), hostname)
        if ip.sixtofour is not None:
            _assert_public_ip(str(ip.sixtofour), hostname)
        if ip.teredo is not None:
            for teredo_ip in ip.teredo:
                _assert_public_ip(str(teredo_ip), hostname)

    if (
        not ip.is_global
        or ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_multicast
        or ip.is_unspecified
    ):
        raise ValueError(
            f"安全策略拦截：禁止访问内部或非公网受限网络地址 ({hostname})"
        )
    return ip


async def validate_external_media_url(url: str) -> str:
    """校验外部媒体 URL 协议白名单与全部 DNS 解析结果，返回首个通过校验的公网 IP。"""
    parsed = urlparse(url)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ALLOWED_MEDIA_SCHEMES:
        raise ValueError(
            f"不支持的外部媒体协议 '{parsed.scheme}'，仅允许 http:// 或 https://"
        )

    hostname = parsed.hostname
    if not hostname:
        raise ValueError("无效的外部媒体 URL：缺少主机名")

    try:
        ip_obj = _assert_public_ip(hostname, hostname)
        return str(ip_obj)
    except ValueError as exc:
        if "安全策略拦截" in str(exc):
            raise

    loop = asyncio.get_running_loop()
    try:
        addr_info = await loop.getaddrinfo(
            hostname,
            parsed.port,
            type=socket.SOCK_STREAM,
        )
    except socket.gaierror as exc:
        raise ValueError(f"无法解析媒体域名: {hostname}") from exc

    if not addr_info:
        raise ValueError(f"无法解析媒体域名: {hostname}")

    verified_ip: Optional[str] = None
    for info in addr_info:
        ip_str = info[4][0]
        _assert_public_ip(ip_str, hostname)
        if verified_ip is None:
            verified_ip = ip_str

    assert verified_ip is not None
    return verified_ip


def decode_and_verify_image_bytes(
    raw_bytes: bytes,
    *,
    max_image_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
    max_image_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
    budget: Optional[RequestMediaBudget] = None,
) -> "Image.Image":
    """先轻量读取图像文件头探测尺寸并预扣减累计预算，通过后再执行完整 RGB 解码（F14）。"""
    from PIL import Image, UnidentifiedImageError

    if len(raw_bytes) > max_image_bytes:
        raise ValueError(
            f"图像体积超过最大限制 ({max_image_bytes // (1024 * 1024)}MB)"
        )

    reserved_dims: Optional[Tuple[int, int]] = None
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            width, height = img.size
            if width <= 0 or height <= 0:
                raise ValueError("非法的图像尺寸")
            if width * height > max_image_pixels:
                raise ValueError(
                    f"图像像素总量 ({width * height}) 超过安全上限 ({max_image_pixels})"
                )

            # F14：在触发重量级 img.convert("RGB") 展开像素缓冲区之前，先预扣减请求累计像素与估算内存预算
            if budget is not None:
                budget.reserve_decoded_image(width, height)
                reserved_dims = (width, height)

            return img.convert("RGB")
    except ValueError:
        if reserved_dims is not None and budget is not None:
            budget.release_decoded_image(*reserved_dims)
        raise
    except (
        UnidentifiedImageError,
        Image.DecompressionBombError,
        OSError,
        SyntaxError,
    ) as exc:
        if reserved_dims is not None and budget is not None:
            budget.release_decoded_image(*reserved_dims)
        raise ValueError("非法的图像文件或图像已损坏") from exc
    except BaseException:
        if reserved_dims is not None and budget is not None:
            budget.release_decoded_image(*reserved_dims)
        raise


def _decode_base64_data_url_sync(
    url: str,
    max_image_bytes: int,
) -> bytes:
    try:
        _, b64_data = url.split(",", 1)
        if len(b64_data) > (max_image_bytes * 4 // 3) + 1024:
            raise ValueError(
                f"图像体积超过最大限制 ({max_image_bytes // (1024 * 1024)}MB)"
            )
        raw_bytes = base64.b64decode(b64_data, validate=False)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("非法的 Base64 图像编码") from exc

    if len(raw_bytes) > max_image_bytes:
        raise ValueError(
            f"图像体积超过最大限制 ({max_image_bytes // (1024 * 1024)}MB)"
        )
    return raw_bytes


def _build_ip_pinned_request(
    url: str,
    verified_ip: str,
) -> Tuple[str, dict[str, str], dict[str, str]]:
    """将 URL 主机替换为已校验 IP 并保留原 Host 与 TLS SNI，阻断 DNS Rebinding 二次解析攻击。"""
    parsed = urlparse(url)
    hostname = parsed.hostname or ""
    ip_obj = ipaddress.ip_address(verified_ip)
    ip_host = f"[{verified_ip}]" if ip_obj.version == 6 else verified_ip

    if parsed.port:
        pinned_netloc = f"{ip_host}:{parsed.port}"
        host_header = f"{hostname}:{parsed.port}"
    else:
        pinned_netloc = ip_host
        host_header = hostname

    pinned_url = urlunparse(
        (
            parsed.scheme,
            pinned_netloc,
            parsed.path,
            parsed.params,
            parsed.query,
            parsed.fragment,
        )
    )
    headers = {"Host": host_header}
    extensions = (
        {"sni_hostname": hostname}
        if parsed.scheme.lower() == "https"
        else {}
    )
    return pinned_url, headers, extensions


async def load_and_verify_image(
    url: str,
    *,
    max_image_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
    max_image_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
    timeout_seconds: float = 15.0,
    allow_http_urls: bool = True,
    client: Optional[httpx.AsyncClient] = None,
    budget: Optional[RequestMediaBudget] = None,
    executor: Optional[BoundedDecodeExecutor] = None,
) -> "Image.Image":
    """安全加载 Base64 Data URL 或 HTTP/HTTPS 远程图像。

    - T10 & D02：内外部 client 统一使用固定 IP + Host + SNI + 请求级 `follow_redirects=False` 并拒绝 3xx。
    - T11 & D09 & F14：Base64/Pillow 同步重操作在 `BoundedDecodeExecutor` 执行；
      在读取文件头后、RGB 完整解码前即完成累计预算核验与预扣减。
    """
    decode_exec = executor or _DEFAULT_DECODE_EXECUTOR

    if url.startswith("data:image/"):
        raw_bytes = await decode_exec.run(
            _decode_base64_data_url_sync,
            url,
            max_image_bytes,
        )
    elif url.startswith(("http://", "https://")):
        if not allow_http_urls:
            raise ValueError("当前媒体策略禁止加载外部 HTTP(S) 图像 URL")
        verified_ip = await validate_external_media_url(url)
        pinned_url, headers, extensions = _build_ip_pinned_request(
            url, verified_ip
        )

        effective_max_bytes = max_image_bytes
        if budget is not None:
            remaining_budget = (
                budget.policy.max_request_compressed_bytes
                - budget.compressed_bytes
            )
            effective_max_bytes = min(effective_max_bytes, max(0, remaining_budget))

        if client is not None:
            raw_bytes = await _stream_download_bounded(
                client,
                pinned_url,
                max_bytes=effective_max_bytes,
                headers=headers,
                extensions=extensions,
                timeout=timeout_seconds,
            )
        else:
            async with httpx.AsyncClient(
                timeout=timeout_seconds,
                follow_redirects=False,
            ) as owned_client:
                raw_bytes = await _stream_download_bounded(
                    owned_client,
                    pinned_url,
                    max_bytes=effective_max_bytes,
                    headers=headers,
                    extensions=extensions,
                    timeout=timeout_seconds,
                )
    else:
        raise ValueError("不支持的图像地址格式，仅支持 data:image/* 或 http(s)://")

    if budget is not None:
        budget.reserve_compressed_bytes(len(raw_bytes))

    return await decode_exec.run(
        decode_and_verify_image_bytes,
        raw_bytes,
        max_image_bytes=max_image_bytes,
        max_image_pixels=max_image_pixels,
        budget=budget,
    )


async def _stream_download_bounded(
    client: httpx.AsyncClient,
    target_url: str,
    *,
    max_bytes: int,
    headers: Optional[dict[str, str]] = None,
    extensions: Optional[dict[str, str]] = None,
    timeout: Optional[float] = None,
) -> bytes:
    """发送前显式禁重定向、拒绝 3xx，并按块流式限流防止 OOM（D02 / T10）。"""
    stream_kwargs: dict[str, Any] = {
        "headers": headers,
        "extensions": extensions,
        "follow_redirects": False,
    }
    if timeout is not None:
        stream_kwargs["timeout"] = timeout

    async with client.stream("GET", target_url, **stream_kwargs) as resp:
        if 300 <= resp.status_code < 400:
            raise ValueError(
                f"安全策略拦截：禁止远程媒体 URL 重定向 (HTTP {resp.status_code})"
            )

        resp.raise_for_status()

        content_length = resp.headers.get("Content-Length")
        if content_length is not None:
            try:
                declared_len = int(content_length)
            except ValueError:
                declared_len = 0
            if declared_len > max_bytes:
                raise ValueError(
                    f"远程图像超过最大限制 ({max_bytes} 字节)"
                )

        buffer = bytearray()
        async for chunk in resp.aiter_bytes(STREAM_CHUNK_BYTES):
            buffer.extend(chunk)
            if len(buffer) > max_bytes:
                raise ValueError(
                    f"远程图像超过最大限制 ({max_bytes} 字节)"
                )

        return bytes(buffer)
