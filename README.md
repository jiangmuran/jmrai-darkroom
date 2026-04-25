# jmrai-darkroom

OpenAI-compatible image-generation proxy + single-file web playground, used in production at [jmrai.net](https://jmrai.net). Speaks OpenAI dialect on the front, [grsai](https://grsaiapi.com) on the back.

Drop the proxy in, point any OpenAI SDK at it, and get GPT-Image / Nano-Banana through one API surface. The playground is a self-contained HTML page that talks the same OpenAI dialect — paste, drag-drop, mask-paint, in-browser format/background conversion.

## What's in the box

```
grsai_proxy.py            FastAPI proxy: OpenAI /v1/images/* -> grsai /v1/draw/*
playground/index.html     Standalone web UI ("Darkroom"), ~1500 lines, no build step
systemd/grsai-proxy.service  Reference unit file for bare-metal deployment
```

## Why

grsai's HTTP API is its own dialect (`/v1/draw/completions`, `/v1/draw/nano-banana`, `aspectRatio`, `imageSize`, streamed progress chunks). OpenAI clients can't speak it directly. This proxy speaks both sides:

| Client request                 | Forwarded as                                      |
|--------------------------------|---------------------------------------------------|
| `POST /v1/images/generations`  | `POST /v1/draw/completions` or `/v1/draw/nano-banana` (model-routed) |
| `POST /v1/images/edits`        | Same, with multipart images flattened to `data:` URLs in `urls[]`    |
| `GET /v1/models`               | Static catalog of registered models               |

It also normalizes:
- OpenAI `size` → grsai `aspectRatio`
- OpenAI `quality` → grsai `imageSize` (`standard` → `1K`, `hd` → `2K`)
- nano-banana's `results[].content` → OpenAI's `revised_prompt`
- moderation refusals → HTTP 400 with the model's actual message (instead of opaque 502s)

## Quick start

```bash
pip install fastapi 'uvicorn[standard]' httpx python-multipart pydantic
python3 grsai_proxy.py
# Listening on 127.0.0.1:47821 by default
```

Point any OpenAI SDK at it:

```python
from openai import OpenAI
client = OpenAI(api_key="<your-grsai-key>", base_url="http://127.0.0.1:47821/v1")
out = client.images.generate(model="nano-banana-pro", prompt="a cat on the moon", size="1024x1024")
print(out.data[0].url)
```

The proxy passes the client's `Authorization: Bearer …` straight through to grsai (透传). `GRSAI_API_KEY` env var is a fallback if the client doesn't send one.

### Environment variables

| Var                  | Default                          | Purpose                                                   |
|----------------------|----------------------------------|-----------------------------------------------------------|
| `GRSAI_HOST`         | `https://grsai.dakka.com.cn`     | Upstream host (CN) — switch to `https://grsaiapi.com` outside CN |
| `GRSAI_API_KEY`      | _(empty)_                        | Fallback API key when client doesn't send `Authorization`  |
| `GRSAI_DEFAULT_MODEL`| `gpt-image-2`                    | Model when client omits `model`                            |
| `GRSAI_TIMEOUT`      | `600`                            | Read timeout in seconds for grsai's stream                 |
| `HOST`               | `127.0.0.1`                      | Bind address                                               |
| `PORT`               | `47821`                          | Bind port                                                  |

### Models exposed

Out of the box `/v1/models` returns:

| Public name          | Upstream model       | Endpoint                  | imageSize default |
|----------------------|----------------------|---------------------------|-------------------|
| `gpt-image-2`        | gpt-image-2          | `/v1/draw/completions`    | —                 |
| `gpt-image-2-cheap`  | gpt-image-2          | `/v1/draw/completions`    | —                 |
| `nano-banana-2`      | nano-banana-2        | `/v1/draw/nano-banana`    | 1K                |
| `nano-banana-pro`    | nano-banana-pro      | `/v1/draw/nano-banana`    | 1K                |
| `nano-banana-lite`   | nano-banana-fast     | `/v1/draw/nano-banana`    | —                 |

Any other `nano-banana-*` model name (`nano-banana-pro-vip`, `nano-banana-2-cl`, etc.) is also accepted and routed to `/v1/draw/nano-banana` automatically — the registry is just for what `/v1/models` advertises. Edit `MODEL_REGISTRY` in `grsai_proxy.py` to change the catalog.

## systemd deployment

Bare-metal preferred (Docker has been flaky on Chinese networks):

```bash
sudo mkdir -p /opt/grsai-proxy
sudo cp grsai_proxy.py /opt/grsai-proxy/
sudo python3 -m venv /opt/grsai-proxy/.venv
sudo /opt/grsai-proxy/.venv/bin/pip install -r requirements.txt
sudo cp systemd/grsai-proxy.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now grsai-proxy.service
```

If you're fronting it with NewAPI / OneAPI in Docker on the same host, bind to the docker bridge IP instead of `127.0.0.1` and add a narrow UFW allow rule:

```ini
# /etc/systemd/system/grsai-proxy.service
Environment=HOST=172.18.0.1
```

```bash
sudo ufw allow from 172.18.0.0/16 to any port 47821 proto tcp
```

Replace `172.18.0.1` with the gateway of whatever docker network your gateway lives on (`docker network inspect <net>` shows it).

## Playground

`playground/index.html` is a single file — drop it in any static webroot or open it directly. Features:

- **Paste reference images** anywhere on the page (Ctrl/Cmd-V)
- **In-browser mask painter** (click the mask uploader once a reference image is loaded)
- **Format / background conversion in the browser** (`output_format` and `background` are applied via canvas at download time, so models that don't support them — like nano-banana — still work)
- API key + base URL stored in `localStorage` only

The default base URL is `http://127.0.0.1:47821`. Override in the API key modal in-app.

## License

MIT — see [LICENSE](LICENSE).
