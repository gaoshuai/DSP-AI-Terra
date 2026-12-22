"""Send a local image to the object detection server and print its detections."""

import io
import json
import mimetypes
import os
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

IMAGE_PATH = Path("/root/gougou.jpg")


def main() -> None:
    api_key = os.getenv("API_KEY", "").strip()
    if not api_key:
        raise SystemExit("Set API_KEY to the same value used by the server")

    if IMAGE_PATH.is_file():
        try:
            raw = IMAGE_PATH.read_bytes()
        except OSError as exc:
            raise SystemExit(str(exc)) from exc
        content_type = mimetypes.guess_type(IMAGE_PATH.name)[0]
        if content_type is None or not content_type.startswith("image/"):
            content_type = "image/unknown"
    else:
        from PIL import Image

        buffer = io.BytesIO()
        with Image.new("RGB", (128, 128), color=(220, 30, 30)) as image:
            image.save(buffer, format="PNG")
        raw, content_type = buffer.getvalue(), "image/png"

    base_url = os.getenv("BASE_URL", "http://127.0.0.1:8001").rstrip("/")
    params = {"confidence": os.getenv("CONFIDENCE", "0.25")}
    if os.getenv("LABELS"):
        params["labels"] = os.environ["LABELS"]
    query = urlencode(params)
    request = Request(
        f"{base_url}/v1/detections?{query}",
        data=raw,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": content_type},
        method="POST",
    )
    try:
        with urlopen(request, timeout=180) as response:
            print(json.dumps(json.load(response), ensure_ascii=False, indent=2))
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise SystemExit(f"HTTP {exc.code}: {detail}") from exc


if __name__ == "__main__":
    main()
