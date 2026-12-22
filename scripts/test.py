import base64
import io
import json
import os
import urllib.request
import textwrap

from PIL import Image

img_path = "/root/gougou.jpg"    # os.environ.get("TEST_IMAGE_PATH", "")
if img_path and os.path.exists(img_path):
    with open(img_path, "rb") as f:
        raw = f.read()
    mime = "image/png" if img_path.lower().endswith(".png") else "image/jpeg"
else:
    buf = io.BytesIO()
    Image.new("RGB", (128, 128), color=(220, 30, 30)).save(buf, format="PNG")
    raw, mime = buf.getvalue(), "image/png"

b64 = base64.b64encode(raw).decode("ascii")
enable_thinking = os.environ.get("ENABLE_THINKING", "true").strip().lower() in {
    "true",
    "1",
    "yes",
    "on",
}

TARGET = "猫"
prompt_template = """
    请定位图中所有的{TARGET}，并沿{TARGET}外轮廓顺时针提取详细的多边形边界坐标点序列。
    要求：
    1. 每个物体用 30（最少）到 50（最多）个关键顶点勾勒出清晰轮廓。
    2. 严格按以下 JSON 格式输出，不要包含任何 Markdown 标记（如 ```json）或额外的解释文本：
    [
      {
        "label": "{TARGET}",
        "bbox_2d": [x_min, y_min, x_max, y_max],
        "polygon": [[x1, y1], [x2, y2], ...]
      }
    ]
"""
prompt_text = textwrap.dedent(prompt_template).strip().replace("{TARGET}", TARGET)

payload = {
    "model": os.environ.get("MODEL_NAME", "qwen3.8-27b"),
    "messages": [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                {"type": "text", "text": prompt_text},
            ],
        }
    ],
    "max_tokens": int(os.environ.get("MAX_TOKENS", "4096")),
    "temperature": float(os.environ.get("TEMPERATURE", "0.1")),
    "enable_thinking": enable_thinking,
    "stream": False,
}

req = urllib.request.Request(
    f"{os.environ.get('BASE_URL', 'http://127.0.0.1:8000')}/v1/chat/completions",
    data=json.dumps(payload).encode("utf-8"),
    headers={
        "Authorization": f"Bearer {os.environ['API_KEY']}",
        "Content-Type": "application/json;charset=utf-8",
    },
    method="POST",
)
with urllib.request.urlopen(req, timeout=180) as resp:
    data = json.loads(resp.read().decode("utf-8"))
    choice = data["choices"][0]
    msg = choice["message"]
    if msg.get("reasoning_content"):
        print("思考过程:\n" + msg["reasoning_content"] + "\n")
    print("回复内容:\n" + msg["content"])
    # print("Token 统计:", data.get("usage"))
