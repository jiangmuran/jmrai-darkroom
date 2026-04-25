"""
OpenAI 图片生成接口 -> grsai (/v1/draw/completions) 代理

把 OpenAI 标准的 /v1/images/generations 与 /v1/images/edits 请求,
翻译成 grsai 的 /v1/draw/completions 调用。本地监听 127.0.0.1。

依赖:
    pip install fastapi 'uvicorn[standard]' httpx python-multipart pydantic

启动:
    # API key 透传:客户端用 Authorization: Bearer xxx 传 grsai key,代理直接转发。
    # GRSAI_API_KEY 仅作兜底,客户端没传时才用。
    export GRSAI_HOST=https://grsai.dakka.com.cn   # 可选,默认国内站
    python grsai_proxy.py

使用 (兼容 openai SDK,把 base_url 指向 http://127.0.0.1:47821/v1 即可):
    curl http://127.0.0.1:47821/v1/images/generations \\
      -H "Content-Type: application/json" \\
      -H "Authorization: Bearer sk-grsai-xxx" \\
      -d '{"model":"gpt-image-2","prompt":"a cat on grass","size":"1024x1024"}'

    # 带参考图 (URL 或 base64 都行):
    curl http://127.0.0.1:47821/v1/images/generations \\
      -H "Content-Type: application/json" \\
      -H "Authorization: Bearer sk-grsai-xxx" \\
      -d '{"prompt":"put it on the moon","image":["https://x.com/cat.png"]}'

    # 文件上传 (multipart, OpenAI edits 接口风格):
    curl http://127.0.0.1:47821/v1/images/edits \\
      -H "Authorization: Bearer sk-grsai-xxx" \\
      -F prompt='make it cyberpunk' \\
      -F image=@cat.png
"""

from __future__ import annotations

import base64
import json
import logging
import os
import time
from typing import Any, NamedTuple, Optional

import httpx
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from pydantic import BaseModel, ConfigDict, Field

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
log = logging.getLogger("grsai-proxy")

# ---------- 配置 ----------
GRSAI_HOST = os.getenv("GRSAI_HOST", "https://grsai.dakka.com.cn").rstrip("/")
GRSAI_API_KEY = os.getenv("GRSAI_API_KEY", "")
DEFAULT_MODEL = os.getenv("GRSAI_DEFAULT_MODEL", "gpt-image-2")
TIMEOUT = float(os.getenv("GRSAI_TIMEOUT", "600"))


# 模型注册表: 暴露给 OpenAI 客户端的名字 -> (grsai 上游模型名, 上游路径, imageSize 默认值)
class ModelSpec(NamedTuple):
    upstream: str
    endpoint: str
    default_image_size: Optional[str]  # None 表示该模型不支持 imageSize


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "gpt-image-2":       ModelSpec("gpt-image-2", "/v1/draw/completions",  None),
    "gpt-image-2-cheap": ModelSpec("gpt-image-2", "/v1/draw/completions",  None),
    "nano-banana-2":     ModelSpec("nano-banana-2",    "/v1/draw/nano-banana",  "1K"),
    "nano-banana-pro":   ModelSpec("nano-banana-pro",  "/v1/draw/nano-banana",  "1K"),
    "nano-banana-lite":  ModelSpec("nano-banana-fast", "/v1/draw/nano-banana",  None),
}
SUPPORTED_MODELS: list[str] = list(MODEL_REGISTRY)


def resolve_model(name: str) -> ModelSpec:
    spec = MODEL_REGISTRY.get(name)
    if spec is not None:
        return spec
    # 兜底: nano-banana-* 直接透传到 nano-banana 端点 (覆盖 grsai 文档里的 vip/cl/4k 等变体)
    if name.startswith("nano-banana"):
        default_size = "1K" if "-pro" in name else None
        return ModelSpec(name, "/v1/draw/nano-banana", default_size)
    raise HTTPException(400, f"unsupported model: {name}")


# OpenAI quality -> grsai imageSize
QUALITY_TO_SIZE: dict[str, str] = {
    "low": "1K",
    "standard": "1K",
    "medium": "1K",
    "high": "2K",
    "hd": "2K",
}


def resolve_image_size(
    image_size: Optional[str],
    quality: Optional[str],
    default: Optional[str],
) -> Optional[str]:
    if image_size:
        return image_size
    if quality and quality.lower() in QUALITY_TO_SIZE:
        return QUALITY_TO_SIZE[quality.lower()]
    return default

# OpenAI size -> grsai aspectRatio
SIZE_TO_RATIO: dict[str, str] = {
    "auto": "auto",
    "256x256": "1:1",
    "512x512": "1:1",
    "1024x1024": "1:1",
    "1024x1792": "9:16",
    "1792x1024": "16:9",
    "1024x1536": "2:3",
    "1536x1024": "3:2",
    "1024x768": "4:3",
    "768x1024": "3:4",
}

ALLOWED_RATIOS = {
    "auto", "1:1", "3:2", "2:3", "16:9", "9:16",
    "5:4", "4:5", "4:3", "3:4", "21:9", "9:21",
    "1:3", "3:1", "2:1", "1:2",
    # nano-banana-2 系列额外比例
    "1:4", "4:1", "1:8", "8:1",
}

app = FastAPI(title="OpenAI -> grsai proxy")


# ---------- 请求体 ----------
class ImageGenRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="allow")

    prompt: str
    model: Optional[str] = None
    n: Optional[int] = 1
    size: Optional[str] = None
    quality: Optional[str] = None                     # OpenAI: "standard"|"hd" -> grsai imageSize
    response_format: Optional[str] = "url"           # "url" | "b64_json"
    user: Optional[str] = None
    # 扩展字段 (OpenAI 标准里没有,但我们兼容)
    aspect_ratio: Optional[str] = Field(default=None, alias="aspectRatio")
    image_size: Optional[str] = Field(default=None, alias="imageSize")  # nano-banana 用
    image: Optional[Any] = None                       # str | list[str], URL / base64 / data-URL
    urls: Optional[list[str]] = None                  # 直接透传 grsai 的 urls


# ---------- 工具函数 ----------
def size_to_aspect_ratio(size: Optional[str]) -> str:
    if not size:
        return "1:1"
    if size in ALLOWED_RATIOS:
        return size
    return SIZE_TO_RATIO.get(size.lower(), "1:1")


def coerce_to_urls(image_input: Any) -> list[str]:
    """把任意形式的图片输入转成 grsai 接受的 URL/data-URL 列表。"""
    if image_input is None:
        return []
    items = image_input if isinstance(image_input, list) else [image_input]
    out: list[str] = []
    for item in items:
        if not isinstance(item, str) or not item:
            continue
        if item.startswith(("http://", "https://", "data:")):
            out.append(item)
        else:
            # 当成裸 base64
            out.append(f"data:image/png;base64,{item}")
    return out


def resolve_api_key(authorization: Optional[str]) -> str:
    # 透传:优先用客户端 Authorization 头里的 key,env 只在客户端没传时兜底
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization.split(None, 1)[1].strip()
        if token:
            return token
    return GRSAI_API_KEY


# ---------- 调用 grsai ----------
async def stream_grsai(
    *,
    api_key: str,
    endpoint: str,
    upstream_model: str,
    prompt: str,
    aspect_ratio: str,
    urls: list[str],
    image_size: Optional[str] = None,
) -> dict:
    """以流式方式调用 grsai 指定 endpoint (/v1/draw/completions 或 /v1/draw/nano-banana),
    等到 status=succeeded 后把整段 JSON 返回。"""
    if not api_key:
        raise HTTPException(401, "GRSAI_API_KEY 未设置 (env 或 Authorization 头都没有)")

    payload: dict[str, Any] = {
        "model": upstream_model,
        "prompt": prompt,
        "aspectRatio": aspect_ratio,
        "shutProgress": True,
    }
    if urls:
        payload["urls"] = urls
    if image_size:
        payload["imageSize"] = image_size

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    timeout = httpx.Timeout(connect=15.0, read=TIMEOUT, write=60.0, pool=15.0)
    log.info("grsai POST %s model=%s aspect=%s urls=%d size=%s", endpoint, upstream_model, aspect_ratio, len(urls), image_size)

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            async with client.stream(
                "POST",
                f"{GRSAI_HOST}{endpoint}",
                headers=headers,
                json=payload,
            ) as resp:
                if resp.status_code != 200:
                    body = (await resp.aread()).decode("utf-8", "replace")
                    log.error("grsai %s HTTP %d body=%.500s", endpoint, resp.status_code, body)
                    raise HTTPException(resp.status_code, f"grsai HTTP {resp.status_code}: {body[:300]}")

                last: Optional[dict] = None
                bad_lines: list[str] = []
                async for raw in resp.aiter_lines():
                    line = raw.strip()
                    if not line:
                        continue
                    if line.startswith("data:"):
                        line = line[5:].strip()
                    if line in ("[DONE]", "DONE"):
                        break
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        if len(bad_lines) < 3:
                            bad_lines.append(line[:200])
                        continue
                    if not isinstance(data, dict):
                        continue
                    last = data
                    status = data.get("status")
                    if status == "succeeded":
                        log.info("grsai %s succeeded id=%s", endpoint, data.get("id"))
                        return data
                    if status == "failed":
                        reason = (data.get("failure_reason") or "").strip()
                        msg = (data.get("error") or "").strip() or reason or "unknown"
                        if reason in ("input_moderation", "output_moderation") or "moderation" in reason.lower():
                            log.warning("grsai %s moderation id=%s reason=%s msg=%s",
                                        endpoint, data.get("id"), reason, msg)
                            raise HTTPException(400, f"[{reason or 'moderation'}] {msg}")
                        log.error("grsai %s failed id=%s reason=%s msg=%s",
                                  endpoint, data.get("id"), reason, msg)
                        raise HTTPException(502, f"[grsai_failed{f' {reason}' if reason else ''}] {msg}")

                log.error("grsai %s stream ended without succeeded; last=%.500s bad_lines=%s",
                          endpoint, json.dumps(last) if last else "None", bad_lines)
                if last and last.get("results"):
                    return last
                raise HTTPException(
                    502,
                    f"grsai stream ended without succeeded. last_chunk={json.dumps(last) if last else 'none'} non_json_lines={bad_lines}",
                )
    except httpx.HTTPError as e:
        log.error("grsai %s httpx error: %r", endpoint, e)
        raise HTTPException(502, f"upstream httpx error: {e!r}") from e


async def url_to_b64(url: str) -> Optional[str]:
    try:
        async with httpx.AsyncClient(timeout=120) as client:
            r = await client.get(url)
            if r.status_code == 200:
                return base64.b64encode(r.content).decode()
    except httpx.HTTPError:
        return None
    return None


async def to_openai_response(grsai_data: dict, response_format: str) -> dict:
    out: list[dict] = []
    for r in grsai_data.get("results") or []:
        url = r.get("url")
        if not url:
            continue
        item: dict[str, Any] = {}
        if response_format == "b64_json":
            b64 = await url_to_b64(url)
            if b64:
                item["b64_json"] = b64
            else:
                item["url"] = url
        else:
            item["url"] = url
        # nano-banana 的文本回复 -> OpenAI revised_prompt
        if r.get("content"):
            item["revised_prompt"] = r["content"]
        out.append(item)
    return {"created": int(time.time()), "data": out}


# ---------- 路由 ----------
@app.post("/v1/images/generations")
async def images_generations(
    req: ImageGenRequest,
    authorization: Optional[str] = Header(default=None),
):
    api_key = resolve_api_key(authorization)
    spec = resolve_model(req.model or DEFAULT_MODEL)
    aspect_ratio = req.aspect_ratio or size_to_aspect_ratio(req.size)
    urls = req.urls or coerce_to_urls(req.image)
    image_size = (
        resolve_image_size(req.image_size, req.quality, spec.default_image_size)
        if spec.default_image_size is not None
        else None
    )

    grsai_data = await stream_grsai(
        api_key=api_key,
        endpoint=spec.endpoint,
        upstream_model=spec.upstream,
        prompt=req.prompt,
        aspect_ratio=aspect_ratio,
        urls=urls,
        image_size=image_size,
    )
    return await to_openai_response(grsai_data, req.response_format or "url")


@app.post("/v1/images/edits")
async def images_edits(
    prompt: str = Form(...),
    image: list[UploadFile] = File(...),
    mask: Optional[UploadFile] = File(None),
    model: Optional[str] = Form(None),
    n: Optional[int] = Form(1),
    size: Optional[str] = Form(None),
    quality: Optional[str] = Form(None),
    image_size: Optional[str] = Form(None),
    response_format: Optional[str] = Form("url"),
    authorization: Optional[str] = Header(default=None),
):
    api_key = resolve_api_key(authorization)
    spec = resolve_model(model or DEFAULT_MODEL)
    urls: list[str] = []
    for img in image:
        data = await img.read()
        mime = img.content_type or "image/png"
        urls.append(f"data:{mime};base64,{base64.b64encode(data).decode()}")
    if mask is not None:
        data = await mask.read()
        mime = mask.content_type or "image/png"
        urls.append(f"data:{mime};base64,{base64.b64encode(data).decode()}")

    img_size = (
        resolve_image_size(image_size, quality, spec.default_image_size)
        if spec.default_image_size is not None
        else None
    )

    grsai_data = await stream_grsai(
        api_key=api_key,
        endpoint=spec.endpoint,
        upstream_model=spec.upstream,
        prompt=prompt,
        aspect_ratio=size_to_aspect_ratio(size),
        urls=urls,
        image_size=img_size,
    )
    return await to_openai_response(grsai_data, response_format or "url")


@app.get("/v1/models")
async def list_models():
    now = int(time.time())
    return {
        "object": "list",
        "data": [
            {"id": m, "object": "model", "created": now, "owned_by": "grsai"}
            for m in SUPPORTED_MODELS
        ],
    }


@app.get("/v1/models/{model_id}")
async def get_model(model_id: str):
    if model_id not in SUPPORTED_MODELS:
        raise HTTPException(404, f"model not found: {model_id}")
    return {
        "id": model_id,
        "object": "model",
        "created": int(time.time()),
        "owned_by": "grsai",
    }


@app.get("/")
async def root():
    return {
        "service": "openai-to-grsai-proxy",
        "upstream": GRSAI_HOST,
        "model_default": DEFAULT_MODEL,
        "models": SUPPORTED_MODELS,
        "endpoints": [
            "/v1/models",
            "/v1/models/{id}",
            "/v1/images/generations",
            "/v1/images/edits",
        ],
    }


# ---------- 入口 ----------
if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "47821"))
    uvicorn.run(app, host=host, port=port)
