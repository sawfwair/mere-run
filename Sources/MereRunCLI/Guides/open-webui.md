# Open WebUI

## Purpose

Connect Open WebUI to a local mere.run API server while keeping mere.run as the
runtime provider. Open WebUI is an optional companion UI; do not vendor,
rename, or rebrand it unless a deliberate packaging and license review says so.

## Required Models

- Chat: any installed API-capable `text-chat-*` model, such as
  `text-chat-gemma4-12b`, `text-chat-gemma4`, or `text-chat-qwen36-35b-a3b-optiq-4bit`.
- Vision chat: `vision-chat-gemma4-12b`.
- RAG embeddings: `text-embed-qwen3-0.6b`.
- Image generation: `image-zimage-turbo-4bit`.
- Text-to-speech: `speech-tts-qwen3-1.7b-voicedesign`.
- Speech-to-text: `speech-asr-parakeet-tdt-0.6b-v3`.

## Quickstart command

The quickstart starts the API on `127.0.0.1:8080` and publishes Open WebUI
on `127.0.0.1:3000`. Preview the steps without starting services. The plan
shows environment variable names. It omits the API key and password.

```bash
mere.run open-webui quickstart --dry-run
```

Start Docker and install the models you want to serve. Set a new, private
admin password. In a Mac terminal, run the first line, enter your password
at the hidden prompt, and press Return. Then run the remaining lines.

```bash
IFS= read -rs MERERUN_OPEN_WEBUI_ADMIN_PASSWORD
export MERERUN_OPEN_WEBUI_ADMIN_PASSWORD
mere.run open-webui quickstart
```

Open `http://127.0.0.1:3000` and sign in as `admin@example.com` with that
password. Use `--admin-email` to choose another address at first startup.
The container enables authentication and disables signups. Keep your
password in a password manager. Docker administrators can inspect container
environment variables, including the key and the initial password. Only
use a trusted Docker daemon and image.

For a new loopback pair the CLI generates a fresh API key unless you set
`MERERUN_API_KEY`. To share the key with other clients, set your own before
launch. Supply it when using `--skip-server`, `--skip-docker` or a
non-loopback API bind. Use a single-line key without semicolons. Prefer
environment variables over `--api-key` and `--admin-password` to keep
values out of process arguments and shell history.

The WebUI must stay on loopback. If you need remote access, use a protected
HTTPS endpoint. A non-loopback `--host` exposes the API on that interface.
On a Mac the Docker client uses `http://host.docker.internal:8080/v1`.
The command configures chat, vision and embeddings and leaves image editing
off.

Use `--pull` to download missing weights. Review each model's terms and
add `--accept-model-license` only if you accept the restrictions.

## Upgrade an existing installation

The default Docker volume is now `open-webui-mere-run-auth`. It keeps
the old `open-webui-mere-run` volume separate. Back up earlier data before
changing containers. If the old container name is in use, stop that
container and choose a different `--container-name`. Use a fresh volume
for an installation that previously had authentication disabled.
Changing a bootstrap password doesn't change an existing account.

If you let quickstart generate an API key, it stays with that server and
container. To start a new pair after stopping the API, stop and remove only
the quickstart container in Docker. Keep the named volume. Run quickstart
again with the existing admin password to keep your account and chats
and generate a new key.

To reuse an authenticated container, set its current admin password and the
server's API key. Pass `--skip-docker` and, if the API is running,
`--skip-server`. Supply `--admin-email` if the account differs. The CLI
checks whether authentication is enabled before sending login details.

`--skip-configure` skips the admin API calls. A new Docker launch still
needs the password to create the account. `--reset` deletes the selected
container and volume. Use it only if you intend to discard their data.

To configure a running pair, set both credentials first and run the following.

```bash
mere.run open-webui quickstart --skip-server --skip-docker
```

## Install And Check

Pull the models you want Open WebUI to see:

```bash
mere.run model pull text-chat-gemma4-12b
mere.run model pull vision-chat-gemma4-12b
mere.run model pull text-embed-qwen3-0.6b
mere.run model pull image-zimage-turbo-4bit
mere.run model pull speech-tts-qwen3-1.7b-voicedesign
mere.run model pull speech-asr-parakeet-tdt-0.6b-v3
mere.run model list
```

For manual setups, set a private `MERERUN_API_KEY` in both terminals
and `MERERUN_OPEN_WEBUI_ADMIN_PASSWORD` in the Open WebUI terminal.
Start the local provider on your Mac.

```bash
mere.run api serve \
  --engine text-chat-gemma4 \
  --model text-chat-gemma4-12b \
  --host 127.0.0.1 \
  --port 8080
```

## Docker Path

Start the API in one terminal and the container below in a second terminal.
Export the same `MERERUN_API_KEY` in both. Once the disposable WebUI
instance is running, run the smoke test from the repository root.

```bash
MERERUN_OPENWEBUI_TEXT_MODEL=text-chat-gemma4-12b \
  scripts/smoke-open-webui.sh live-smoke
```

`live-smoke` waits for Open WebUI, signs in as the admin, filters the OpenAI chat connection to the configured text and vision
chat models, imports per-model metadata wrappers, sends text and vision chat
through Open WebUI's own proxy, then exercises the direct mere.run API surface
and the Open WebUI model list. Use `configure`, `proxy-smoke`, `api-smoke`, and
`ui-smoke` separately when debugging one stage.

For the fully expanded Docker command, run the official Open WebUI container and
point it at the host's mere.run API:

```bash
DEFAULT_MODEL_METADATA='{"capabilities":{"file_context":true,"vision":false,"file_upload":true,"web_search":false,"image_generation":true,"code_interpreter":false,"terminal":false,"citations":true,"status_updates":true,"builtin_tools":true}}'
(
export OPENAI_API_KEY="${MERERUN_API_KEY:?}"
export OPENAI_API_KEYS="$OPENAI_API_KEY" RAG_OPENAI_API_KEY="$OPENAI_API_KEY"
export IMAGES_OPENAI_API_KEY="$OPENAI_API_KEY" IMAGES_EDIT_OPENAI_API_KEY="$OPENAI_API_KEY"
export AUDIO_TTS_OPENAI_API_KEY="$OPENAI_API_KEY" AUDIO_STT_OPENAI_API_KEY="$OPENAI_API_KEY"
export WEBUI_ADMIN_PASSWORD="${MERERUN_OPEN_WEBUI_ADMIN_PASSWORD:?}"
docker run -d \
  --name open-webui \
  --restart unless-stopped \
  -p 127.0.0.1:3000:8080 \
  -e OPENAI_API_BASE_URL=http://host.docker.internal:8080/v1 \
  -e OPENAI_API_BASE_URLS=http://host.docker.internal:8080/v1 \
  -e OPENAI_API_KEY \
  -e OPENAI_API_KEYS \
  -e DEFAULT_MODELS=text-chat-gemma4-12b \
  -e DEFAULT_MODEL_PARAMS='{"function_calling":"native"}' \
  -e DEFAULT_MODEL_METADATA="$DEFAULT_MODEL_METADATA" \
  -e RAG_EMBEDDING_ENGINE=openai \
  -e RAG_OPENAI_API_BASE_URL=http://host.docker.internal:8080/v1 \
  -e RAG_OPENAI_API_KEY \
  -e RAG_EMBEDDING_MODEL=text-embed-qwen3-0.6b \
  -e ENABLE_IMAGE_GENERATION=True \
  -e ENABLE_IMAGE_EDIT=False \
  -e IMAGE_GENERATION_ENGINE=openai \
  -e IMAGE_GENERATION_MODEL=image-zimage-turbo-4bit \
  -e IMAGE_SIZE=1024x1024 \
  -e IMAGE_EDIT_ENGINE=openai \
  -e IMAGE_EDIT_MODEL=qwen-image-edit \
  -e IMAGE_EDIT_SIZE=1024x1024 \
  -e IMAGES_OPENAI_API_BASE_URL=http://host.docker.internal:8080/v1 \
  -e IMAGES_OPENAI_API_KEY \
  -e IMAGES_EDIT_OPENAI_API_BASE_URL=http://host.docker.internal:8080/v1 \
  -e IMAGES_EDIT_OPENAI_API_KEY \
  -e AUDIO_TTS_ENGINE=openai \
  -e AUDIO_TTS_MODEL=speech-tts-qwen3-1.7b-voicedesign \
  -e AUDIO_TTS_VOICE=nova \
  -e AUDIO_TTS_OPENAI_API_BASE_URL=http://host.docker.internal:8080/v1 \
  -e AUDIO_TTS_OPENAI_API_KEY \
  -e AUDIO_TTS_OPENAI_PARAMS='{"response_format":"wav"}' \
  -e AUDIO_STT_ENGINE=openai \
  -e AUDIO_STT_MODEL=speech-asr-parakeet-tdt-0.6b-v3 \
  -e AUDIO_STT_OPENAI_API_BASE_URL=http://host.docker.internal:8080/v1 \
  -e AUDIO_STT_OPENAI_API_KEY \
  -e ENABLE_PERSISTENT_CONFIG=False \
  -e WEBUI_AUTH=True -e ENABLE_SIGNUP=False \
  -e WEBUI_ADMIN_EMAIL=admin@example.com -e WEBUI_ADMIN_PASSWORD \
  -v open-webui-auth:/app/backend/data \
  ghcr.io/open-webui/open-webui:main
)
```

Open `http://localhost:3000`. The environment variables above preconfigure the
OpenAI-compatible chat provider and RAG embedding provider on a fresh Open WebUI
data volume. Run `scripts/smoke-open-webui.sh configure` after the container is
healthy to set Open WebUI's OpenAI connection `model_ids` filter and import
per-model capability wrappers. That keeps image, embedding, TTS, and STT
sidecars out of the chat selector while still using them in their own settings.
You can also set the same values in the admin UI:

- Base URL: `http://host.docker.internal:8080/v1`
- API key: the value of `MERERUN_API_KEY`
- Chat model: select an installed `text-chat-*` model from `/v1/models`
- Vision model: select `vision-chat-gemma4-12b`
- Embedding model for RAG/knowledge: `text-embed-qwen3-0.6b`
- Image generation engine/model: `openai` / `image-zimage-turbo-4bit`
- Image editing: disabled for the live smoke path with `ENABLE_IMAGE_EDIT=False`
- Image edit engine/model when enabled: `openai` / `qwen-image-edit`
- TTS engine/model: `openai` / `speech-tts-qwen3-1.7b-voicedesign`
- STT engine/model: `openai` / `speech-asr-parakeet-tdt-0.6b-v3`
- Function calling: set model params to native mode with
  `{"function_calling":"native"}`

If Docker cannot resolve `host.docker.internal` on your Linux install, keep the
same Open WebUI settings and add the `--add-host=host.docker.internal:host-gateway`
flag. Use the bridge IP and an explicit API key if your engine can't reach
a loopback service. Restrict access to that bridge.
If an existing Open WebUI volume ignores changed environment variables, update
the values in the admin UI, set `ENABLE_PERSISTENT_CONFIG=False` for smoke, or
start with a fresh data volume.

## Docker Compose / DGX Spark Path

Use Compose for a longer-lived Open WebUI companion on Linux, a LAN workstation,
or DGX Spark. Keep mere.run itself on the host so it owns the local model store
and GPU/runtime setup, then point the Open WebUI container at the host's
mere.run `/v1` API.

Start the mere.run provider first:

```bash
mere.run api serve \
  --engine text-chat-gemma4 \
  --model text-chat-gemma4-12b \
  --host 127.0.0.1 \
  --port 8080
```

Create a small Compose directory:

```bash
mkdir -p open-webui-mere-run
cd open-webui-mere-run
export WEBUI_SECRET_KEY="$(openssl rand -hex 32)"
```

In the Compose terminal, export the same `MERERUN_API_KEY` as the API server
and `MERERUN_OPEN_WEBUI_ADMIN_PASSWORD`. Set a distinct, stable
`WEBUI_SECRET_KEY`. Write `.env` with your settings.
Keep secret values out of version control.

```dotenv
OPEN_WEBUI_IMAGE=ghcr.io/open-webui/open-webui:main
OPEN_WEBUI_BIND=127.0.0.1
OPEN_WEBUI_URL=http://127.0.0.1:3000
MERERUN_OPENWEBUI_API_URL=http://host.docker.internal:8080/v1
MERERUN_OPENWEBUI_TEXT_MODEL=text-chat-gemma4-12b
MERERUN_OPENWEBUI_VISION_MODEL=vision-chat-gemma4-12b
```

On a Mac, use the built-in `host.docker.internal` address. Other Docker
engines may need an explicit bridge address and a firewall rule. For an API
on another machine, use an HTTPS endpoint for `MERERUN_OPENWEBUI_API_URL`.

Write `compose.yaml`:

```yaml
services:
  open-webui:
    image: ${OPEN_WEBUI_IMAGE:-ghcr.io/open-webui/open-webui:main}
    container_name: open-webui
    restart: unless-stopped
    ports:
      - "${OPEN_WEBUI_BIND:-127.0.0.1}:3000:8080"
    environment:
      WEBUI_URL: ${OPEN_WEBUI_URL:-http://localhost:3000}
      WEBUI_AUTH: "True"
      ENABLE_SIGNUP: "False"
      WEBUI_ADMIN_EMAIL: admin@example.com
      WEBUI_ADMIN_PASSWORD: ${MERERUN_OPEN_WEBUI_ADMIN_PASSWORD:?Set MERERUN_OPEN_WEBUI_ADMIN_PASSWORD}
      WEBUI_SECRET_KEY: ${WEBUI_SECRET_KEY:?Set WEBUI_SECRET_KEY}
      ENABLE_PERSISTENT_CONFIG: "True"
      OPENAI_API_BASE_URL: ${MERERUN_OPENWEBUI_API_URL:-http://host.docker.internal:8080/v1}
      OPENAI_API_BASE_URLS: ${MERERUN_OPENWEBUI_API_URL:-http://host.docker.internal:8080/v1}
      OPENAI_API_KEY: ${MERERUN_API_KEY:?Set MERERUN_API_KEY}
      OPENAI_API_KEYS: ${MERERUN_API_KEY}
      DEFAULT_MODELS: ${MERERUN_OPENWEBUI_TEXT_MODEL:-text-chat-gemma4-12b}
      DEFAULT_MODEL_PARAMS: '{"function_calling":"native"}'
      DEFAULT_MODEL_METADATA: '{"capabilities":{"file_context":true,"vision":false,"file_upload":true,"web_search":false,"image_generation":true,"code_interpreter":false,"terminal":false,"citations":true,"status_updates":true,"builtin_tools":true}}'
      RAG_EMBEDDING_ENGINE: openai
      RAG_OPENAI_API_BASE_URL: ${MERERUN_OPENWEBUI_API_URL:-http://host.docker.internal:8080/v1}
      RAG_OPENAI_API_KEY: ${MERERUN_API_KEY:?Set MERERUN_API_KEY}
      RAG_EMBEDDING_MODEL: text-embed-qwen3-0.6b
      ENABLE_IMAGE_GENERATION: "True"
      ENABLE_IMAGE_EDIT: "False"
      IMAGE_GENERATION_ENGINE: openai
      IMAGE_GENERATION_MODEL: image-zimage-turbo-4bit
      IMAGE_SIZE: 1024x1024
      IMAGE_EDIT_ENGINE: openai
      IMAGE_EDIT_MODEL: qwen-image-edit
      IMAGE_EDIT_SIZE: 1024x1024
      IMAGES_OPENAI_API_BASE_URL: ${MERERUN_OPENWEBUI_API_URL:-http://host.docker.internal:8080/v1}
      IMAGES_OPENAI_API_KEY: ${MERERUN_API_KEY:?Set MERERUN_API_KEY}
      IMAGES_EDIT_OPENAI_API_BASE_URL: ${MERERUN_OPENWEBUI_API_URL:-http://host.docker.internal:8080/v1}
      IMAGES_EDIT_OPENAI_API_KEY: ${MERERUN_API_KEY:?Set MERERUN_API_KEY}
      AUDIO_TTS_ENGINE: openai
      AUDIO_TTS_MODEL: speech-tts-qwen3-1.7b-voicedesign
      AUDIO_TTS_VOICE: nova
      AUDIO_TTS_OPENAI_API_BASE_URL: ${MERERUN_OPENWEBUI_API_URL:-http://host.docker.internal:8080/v1}
      AUDIO_TTS_OPENAI_API_KEY: ${MERERUN_API_KEY:?Set MERERUN_API_KEY}
      AUDIO_TTS_OPENAI_PARAMS: '{"response_format":"wav"}'
      AUDIO_STT_ENGINE: openai
      AUDIO_STT_MODEL: speech-asr-parakeet-tdt-0.6b-v3
      AUDIO_STT_OPENAI_API_BASE_URL: ${MERERUN_OPENWEBUI_API_URL:-http://host.docker.internal:8080/v1}
      AUDIO_STT_OPENAI_API_KEY: ${MERERUN_API_KEY:?Set MERERUN_API_KEY}
    volumes:
      - open-webui-auth:/app/backend/data

volumes:
  open-webui-auth:
```

Start it:

```bash
docker compose up -d
docker compose logs -f open-webui
```

Open `OPEN_WEBUI_URL` from `.env` and sign in as `admin@example.com`.
To apply the same model settings to the running pair, keep both secrets
in the environment and run the following command.

```bash
mere.run open-webui quickstart \
  --skip-server \
  --skip-docker \
  --host 127.0.0.1 \
  --port 8080 \
  --webui-port 3000 \
  --admin-email admin@example.com
```

For Open WebUI on a different machine, use the admin UI to keep Base URL set to
that machine's `MERERUN_OPENWEBUI_API_URL` value.

For team or production-like deployments, pin `OPEN_WEBUI_IMAGE` to a release tag
after testing it, back up the Open WebUI volume before upgrades and keep
sign-in enabled.

## Pip Path

Use a fresh data directory and the credentials from the manual setup.

```bash
python3.11 -m pip install --upgrade open-webui
export DATA_DIR="$HOME/.open-webui-mere-run-auth"
DEFAULT_MODEL_METADATA='{"capabilities":{"file_context":true,"vision":false,"file_upload":true,"web_search":false,"image_generation":true,"code_interpreter":false,"terminal":false,"citations":true,"status_updates":true,"builtin_tools":true}}'
OPENAI_API_BASE_URL=http://127.0.0.1:8080/v1 \
OPENAI_API_BASE_URLS=http://127.0.0.1:8080/v1 \
OPENAI_API_KEY="${MERERUN_API_KEY:?}" \
OPENAI_API_KEYS="$MERERUN_API_KEY" \
DEFAULT_MODELS=text-chat-gemma4-12b \
DEFAULT_MODEL_PARAMS='{"function_calling":"native"}' \
DEFAULT_MODEL_METADATA="$DEFAULT_MODEL_METADATA" \
RAG_EMBEDDING_ENGINE=openai \
RAG_OPENAI_API_BASE_URL=http://127.0.0.1:8080/v1 \
RAG_OPENAI_API_KEY="${MERERUN_API_KEY:?}" \
RAG_EMBEDDING_MODEL=text-embed-qwen3-0.6b \
ENABLE_IMAGE_GENERATION=True \
ENABLE_IMAGE_EDIT=False \
IMAGE_GENERATION_ENGINE=openai \
IMAGE_GENERATION_MODEL=image-zimage-turbo-4bit \
IMAGE_SIZE=1024x1024 \
IMAGE_EDIT_ENGINE=openai \
IMAGE_EDIT_MODEL=qwen-image-edit \
IMAGE_EDIT_SIZE=1024x1024 \
IMAGES_OPENAI_API_BASE_URL=http://127.0.0.1:8080/v1 \
IMAGES_OPENAI_API_KEY="${MERERUN_API_KEY:?}" \
IMAGES_EDIT_OPENAI_API_BASE_URL=http://127.0.0.1:8080/v1 \
IMAGES_EDIT_OPENAI_API_KEY="${MERERUN_API_KEY:?}" \
AUDIO_TTS_ENGINE=openai \
AUDIO_TTS_MODEL=speech-tts-qwen3-1.7b-voicedesign \
AUDIO_TTS_VOICE=nova \
AUDIO_TTS_OPENAI_API_BASE_URL=http://127.0.0.1:8080/v1 \
AUDIO_TTS_OPENAI_API_KEY="${MERERUN_API_KEY:?}" \
AUDIO_TTS_OPENAI_PARAMS='{"response_format":"wav"}' \
AUDIO_STT_ENGINE=openai \
AUDIO_STT_MODEL=speech-asr-parakeet-tdt-0.6b-v3 \
AUDIO_STT_OPENAI_API_BASE_URL=http://127.0.0.1:8080/v1 \
AUDIO_STT_OPENAI_API_KEY="${MERERUN_API_KEY:?}" \
ENABLE_PERSISTENT_CONFIG=False \
WEBUI_AUTH=True ENABLE_SIGNUP=False \
WEBUI_ADMIN_EMAIL=admin@example.com \
WEBUI_ADMIN_PASSWORD="${MERERUN_OPEN_WEBUI_ADMIN_PASSWORD:?}" \
open-webui serve --host 127.0.0.1 --port 3000
```

Open `http://127.0.0.1:3000`. The environment variables above preconfigure the
same connection values on a fresh Open WebUI data directory. You can also set
them in the admin UI:

- Base URL: `http://127.0.0.1:8080/v1`
- API key: the value of `MERERUN_API_KEY`
- Chat model: select an installed `text-chat-*` model from `/v1/models`
- Vision model: select `vision-chat-gemma4-12b`
- Embedding model for RAG/knowledge: `text-embed-qwen3-0.6b`
- Image generation engine/model: `openai` / `image-zimage-turbo-4bit`
- Image editing: disabled for the live smoke path with `ENABLE_IMAGE_EDIT=False`
- Image edit engine/model when enabled: `openai` / `qwen-image-edit`
- TTS engine/model: `openai` / `speech-tts-qwen3-1.7b-voicedesign`
- STT engine/model: `openai` / `speech-asr-parakeet-tdt-0.6b-v3`
- Function calling: set model params to native mode with
  `{"function_calling":"native"}`

For pip-based smoke configuration, use the same-host provider URL:

```bash
OPEN_WEBUI_MERERUN_API_URL=http://127.0.0.1:8080/v1 \
scripts/smoke-open-webui.sh configure
```

## uv Path

Use `uvx` when you want a disposable same-host Open WebUI process without
managing a virtualenv by hand. This is the same connection shape as the pip
path: mere.run stays on loopback and Open WebUI talks to `127.0.0.1`.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export DATA_DIR="$HOME/.open-webui-mere-run-auth"

mere.run api serve \
  --engine text-chat-gemma4 \
  --model text-chat-gemma4-12b \
  --host 127.0.0.1 \
  --port 8080
```

In another terminal, set both credentials and run the following.

```bash
DEFAULT_MODEL_METADATA='{"capabilities":{"file_context":true,"vision":false,"file_upload":true,"web_search":false,"image_generation":true,"code_interpreter":false,"terminal":false,"citations":true,"status_updates":true,"builtin_tools":true}}'
DATA_DIR="$HOME/.open-webui-mere-run-auth" \
OPENAI_API_BASE_URL=http://127.0.0.1:8080/v1 \
OPENAI_API_BASE_URLS=http://127.0.0.1:8080/v1 \
OPENAI_API_KEY="${MERERUN_API_KEY:?}" \
OPENAI_API_KEYS="$MERERUN_API_KEY" \
DEFAULT_MODELS=text-chat-gemma4-12b \
DEFAULT_MODEL_PARAMS='{"function_calling":"native"}' \
DEFAULT_MODEL_METADATA="$DEFAULT_MODEL_METADATA" \
RAG_EMBEDDING_ENGINE=openai \
RAG_OPENAI_API_BASE_URL=http://127.0.0.1:8080/v1 \
RAG_OPENAI_API_KEY="${MERERUN_API_KEY:?}" \
RAG_EMBEDDING_MODEL=text-embed-qwen3-0.6b \
ENABLE_IMAGE_GENERATION=True \
ENABLE_IMAGE_EDIT=False \
IMAGE_GENERATION_ENGINE=openai \
IMAGE_GENERATION_MODEL=image-zimage-turbo-4bit \
IMAGE_SIZE=1024x1024 \
IMAGES_OPENAI_API_BASE_URL=http://127.0.0.1:8080/v1 \
IMAGES_OPENAI_API_KEY="${MERERUN_API_KEY:?}" \
AUDIO_TTS_ENGINE=openai \
AUDIO_TTS_MODEL=speech-tts-qwen3-1.7b-voicedesign \
AUDIO_TTS_VOICE=nova \
AUDIO_TTS_OPENAI_API_BASE_URL=http://127.0.0.1:8080/v1 \
AUDIO_TTS_OPENAI_API_KEY="${MERERUN_API_KEY:?}" \
AUDIO_TTS_OPENAI_PARAMS='{"response_format":"wav"}' \
AUDIO_STT_ENGINE=openai \
AUDIO_STT_MODEL=speech-asr-parakeet-tdt-0.6b-v3 \
AUDIO_STT_OPENAI_API_BASE_URL=http://127.0.0.1:8080/v1 \
AUDIO_STT_OPENAI_API_KEY="${MERERUN_API_KEY:?}" \
ENABLE_PERSISTENT_CONFIG=False \
WEBUI_AUTH=True ENABLE_SIGNUP=False \
WEBUI_ADMIN_EMAIL=admin@example.com \
WEBUI_ADMIN_PASSWORD="${MERERUN_OPEN_WEBUI_ADMIN_PASSWORD:?}" \
uvx --python 3.11 open-webui@latest serve --host 127.0.0.1 --port 3000
```

Open `http://127.0.0.1:3000`. If you omit `--port 3000`, current Open WebUI
`uvx` examples default to port `8080`, which conflicts with the mere.run API
recipe above.

## Model Metadata

Open WebUI defaults many capabilities to enabled. For mere.run, start with
conservative defaults so text models do not advertise web search, code
interpreter, terminal access, or vision by accident:

```json
{
  "capabilities": {
    "file_context": true,
    "vision": false,
    "file_upload": true,
    "web_search": false,
    "image_generation": true,
    "code_interpreter": false,
    "terminal": false,
    "citations": true,
    "status_updates": true,
    "builtin_tools": true
  }
}
```

For the specific `vision-chat-gemma4-12b` model, set the per-model capability
override `vision=true` in Workspace/Admin Models before testing image uploads.
Keep `function_calling=native` in the model params for Open WebUI tools,
knowledge tools, and agentic RAG.

The smoke helper applies those wrappers for you:

```bash
scripts/smoke-open-webui.sh configure
```

Set `OPEN_WEBUI_CHAT_MODELS` to a semicolon-separated list when you want a
different chat selector allowlist, for example
`OPEN_WEBUI_CHAT_MODELS='text-chat-gemma4-12b;vision-chat-gemma4-12b'`.

## Smoke Tests

For these checks, start the server with a key you set yourself. Set
`MERERUN_API_KEY` to the same value in the client terminal. The examples
use Bash or Zsh to pass the bearer header to curl through standard input.

Check the provider before opening the UI.

```bash
curl -q http://127.0.0.1:8080/v1/models \
  -H @- <<<"Authorization: Bearer ${MERERUN_API_KEY:?}"
```

Text chat:

```bash
curl -q http://127.0.0.1:8080/v1/chat/completions \
  -H @- <<<"Authorization: Bearer ${MERERUN_API_KEY:?}" \
  -H "Content-Type: application/json" \
  --data '{
    "model": "text-chat-gemma4",
    "messages": [{"role": "user", "content": "Reply with only: mere.run online"}],
    "max_tokens": 16
  }'
```

Embeddings for RAG:

```bash
curl -q http://127.0.0.1:8080/v1/embeddings \
  -H @- <<<"Authorization: Bearer ${MERERUN_API_KEY:?}" \
  -H "Content-Type: application/json" \
  --data '{
    "model": "text-embed-qwen3-0.6b",
    "input": ["mere.run native embeddings", "Open WebUI RAG"]
}'
```

Image generation:

```bash
curl -q http://127.0.0.1:8080/v1/images/generations \
  -H @- <<<"Authorization: Bearer ${MERERUN_API_KEY:?}" \
  -H "Content-Type: application/json" \
  --data '{
    "model": "image-zimage-turbo-4bit",
    "prompt": "a compact local AI workstation in morning light",
    "size": "1024x1024",
    "response_format": "b64_json"
  }'
```

Text-to-speech:

```bash
curl -q http://127.0.0.1:8080/v1/audio/speech \
  -H @- <<<"Authorization: Bearer ${MERERUN_API_KEY:?}" \
  -H "Content-Type: application/json" \
  --output speech.wav \
  --data '{
    "model": "speech-tts-qwen3-1.7b-voicedesign",
    "input": "Open WebUI is speaking through mere.run.",
    "voice": "nova",
    "response_format": "wav"
  }'
```

Speech-to-text:

```bash
curl -q http://127.0.0.1:8080/v1/audio/transcriptions \
  -H @- <<<"Authorization: Bearer ${MERERUN_API_KEY:?}" \
  -F model=speech-asr-parakeet-tdt-0.6b-v3 \
  -F response_format=json \
  -F file=@speech.wav
```

Vision chat, using a local image encoded as a data URL:

```bash
IMAGE_DATA_URL="$(python3 - <<'PY'
import base64
from pathlib import Path

print("data:image/png;base64," + base64.b64encode(Path("smoke.png").read_bytes()).decode())
PY
)"
curl -q http://127.0.0.1:8080/v1/chat/completions \
  -H @- <<<"Authorization: Bearer ${MERERUN_API_KEY:?}" \
  -H "Content-Type: application/json" \
  --data "{
    \"model\": \"vision-chat-gemma4-12b\",
    \"messages\": [{
      \"role\": \"user\",
      \"content\": [
        {\"type\": \"text\", \"text\": \"Describe this image in one sentence.\"},
        {\"type\": \"image_url\", \"image_url\": {\"url\": \"$IMAGE_DATA_URL\"}}
      ]
    }],
    \"max_tokens\": 64
  }"
```

Then smoke Open WebUI itself:

1. Start a new chat and pick each installed `text-chat-*` model you want to
   support.
2. Send a one-line prompt and confirm the response comes from the local mere.run
   server logs.
3. Pick `vision-chat-gemma4-12b`, upload a local image, and confirm the model
   answers about the image. If the upload control is hidden, set that model's
   per-model `vision` capability to `true`.
4. Create or update a knowledge/RAG collection with the embedding model set to
   `text-embed-qwen3-0.6b`, then ask a question that retrieves from it.
5. Generate an image and confirm Open WebUI receives a rendered PNG.
6. Keep image editing disabled during the first live smoke; enable it later if
   you want to exercise `/v1/images/edits` with `qwen-image-edit`.
7. Use voice playback and audio upload/transcription with the OpenAI-compatible
   audio engines set to the mere.run base URL.
8. Attach a small knowledge base and enable native function calling to exercise
   Open WebUI's knowledge/tool path against mere.run `tool_calls`.

## Troubleshooting

- Open WebUI says no models: check `curl /v1/models` with the same Base URL and
  API key configured in Open WebUI.
- If Docker cannot reach mere.run on a Mac, check that
  `http://host.docker.internal:8080/v1` reaches the host and that the port
  matches the server. Check the bridge settings before widening the bind.
- RAG asks for another embedding provider: set the OpenAI-compatible embedding
  endpoint to the same mere.run Base URL and use `text-embed-qwen3-0.6b`.
- Image generation fails: set `ENABLE_IMAGE_GENERATION=True`,
  `IMAGE_GENERATION_ENGINE=openai`, and point `IMAGES_OPENAI_API_BASE_URL` at
  the same mere.run `/v1` base URL.
- Image editing controls appear during smoke: set `ENABLE_IMAGE_EDIT=False`.
- Image editing fails after enabling it: set `IMAGE_EDIT_ENGINE=openai`,
  `IMAGE_EDIT_MODEL=qwen-image-edit`, and point `IMAGES_EDIT_OPENAI_API_BASE_URL`
  at the same mere.run `/v1` base URL.
- Tools or knowledge do not run: set `DEFAULT_MODEL_PARAMS` or the per-model
  params to `{"function_calling":"native"}`.
- TTS fails because `ffmpeg` is unavailable: keep
  `AUDIO_TTS_OPENAI_PARAMS='{"response_format":"wav"}'` so Open WebUI asks for
  native Qwen3-TTS WAV output. For MP3/Opus/AAC/FLAC, install `ffmpeg`.
- STT upload fails: set `AUDIO_STT_ENGINE=openai`,
  `AUDIO_STT_MODEL=speech-asr-parakeet-tdt-0.6b-v3`, and upload an audio file as multipart
  form data.
- Vision uploads fail: use `vision-chat-gemma4-12b`; the local runtime accepts
  one image content part per message as a file path, `file://` URL, or base64
  data URL.
- Non-loopback bind rejected: set `MERERUN_API_KEY` or pass `--api-key`.

## Sources

- https://github.com/open-webui/open-webui
- https://docs.openwebui.com/getting-started/quick-start/
- https://docs.openwebui.com/openai-compatible/
- https://docs.openwebui.com/reference/env-configuration/
- https://github.com/sawfwair/mere-run/blob/main/Sources/MereRunCLI/Commands/APIServeCommand.swift
