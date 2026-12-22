# Local API server

Run `mere.run api serve` to use a model from an editor, a script, or
Open WebUI. For a client on the same Mac, use the address for its API.

| Client | Base URL |
| --- | --- |
| OpenAI-compatible client | `http://127.0.0.1:8080/v1` |
| [Messages client or Claude Code](./messages-api.md) | `http://127.0.0.1:8080` |

A local server handles requests sent to that address. Check your client’s
other network connections separately.

## Commands

| Command | What it does |
| --- | --- |
| `mere.run api serve` | Start the local server for chat, text, embeddings, image, video, vision, and audio requests. |
| `mere.run api connect claude-code` | [Preview or write Claude Code settings](./messages-api.md#connect-claude-code) for a running Messages server. |
| `mere.run model runtime get` | Print typed API runtime settings for a managed model. |
| `mere.run model runtime set` | Update typed API runtime settings for a managed model. |
| `mere.run status` | Show local server, loaded model, and installed model status. |
| `mere.run open-webui quickstart` | Start `api serve` and the optional Open WebUI companion against it. |

## Keep image run records

To retain accepted image operations for local inspection and retry, start the
server with `--image-run-records`:

```bash
mere.run api serve --image-run-records ./runs/api-images
mere.run run list --root ./runs/api-images --json
```

Each resolved image operation creates its own directory. The shared image
operation records success, failure, and cancellation, copies uploaded edit
inputs before request cleanup, and retains the output. Image requests rejected
before their operation plan is resolved do not create records. API response
shapes, authentication, request admission, and API v1 image defaults are unchanged.
The image endpoints still treat accepted mask uploads as whole-image edits;
recording does not enable strict masking.

Recording is off by default. Enabling it retains prompts and uploaded images
on the server until you remove the run directories. It does not record API keys
or HTTP headers. Use the local [`run inspect` and `run retry` commands](image.md#record-and-retry-an-image-run)
to inspect or retry a record; there is no HTTP run-history endpoint.

## Keep transcription run records

To retain file transcriptions and translations, set a transcription record root:

```bash
mere.run api serve --transcription-run-records ./runs/api-transcriptions
mere.run run list --root ./runs/api-transcriptions --json
```

Each resolved operation creates a private run directory. It retains the uploaded
audio before temporary-file cleanup, records terminal outcomes, and saves the
structured result and plain transcript. Requests rejected before their operation
plan resolves do not create records. JSON, text, SRT, and VTT responses keep
their existing formats.

Recording is off by default. Enabling it retains uploaded audio, transcription
settings, and results until you remove the run directories. It does not record
API keys or HTTP headers. Use the local
[inspection and retry commands](speech.md#record-and-retry-a-transcription)
to work with saved runs. The API does not expose an HTTP history endpoint.

## macOS Server domain

In Studio, choose **Go > Server** or press **Option-Command-4**. Open
**API** to check your settings before you start a server. You can also
connect to a server you started in Terminal.

- Start, stop, or restart a server from Studio. To listen outside the Mac,
  configure an API key first. Studio passes it through `MERERUN_API_KEY`.
- Check which models are ready, see queued requests, and set aliases and
  idle timeouts. You can load and unload text models here.
- Inspect unified memory, CPU use, Metal allocations, and available thermal
  and power readings. Compare request counts, failures, tokens, latency,
  throughput, prefix reuse, decode batching, and multi-token prediction
  (MTP) counters.
- Install and configure Pi, use guided setup for Codex or Claude (BYOA),
  or copy the connection settings for the OpenAI SDK, curl, or Open WebUI.

The activity feed omits prompts, messages, media, and generated content.
Studio records server launches and agent setup sessions in the Library.

## HTTP routes

`mere.run api serve` registers the following routes. Every route except
`/health` requires the API key when one is configured. The `/v1/videos` and
`/v1/vision` routes are also loopback-only.

| Method and path | Purpose |
| --- | --- |
| `GET /health` | Health check |
| `GET /v1/models` | Discover served models, aliases, sidecars, and limits. |
| `GET /v1/models/:id` | Look up one served model by ID. |
| `HEAD /api/hello` | Probe the client connection with the configured authentication. |
| `POST /v1/messages` | Generate a buffered or streamed [Messages response](./messages-api.md#endpoints). |
| `POST /v1/messages/count_tokens` | Count prepared input tokens without generating a reply. |
| `POST /v1/chat/completions` | Chat completions, with streaming |
| `POST /v1/completions` | Raw text completions for Inkling 2 Mini Base, with sibling continuations |
| `POST /v1/embeddings` | Qwen3 text embeddings |
| `POST /v1/images/generations` | Image generation |
| `POST /v1/images/edits` | Image editing |
| `POST /v1/videos/generations` | Video generation |
| `POST /v1/vision/geometry` | Single-image metric geometry |
| `POST /v1/vision/geometry/multiview` | DA3 multi-view geometry and cameras |
| `POST /v1/vision/image-to-3d` | TripoSR mesh reconstruction |
| `POST /v1/vision/image-to-3d-multiview` | InstantMesh reconstruction from uploaded views |
| `POST /v1/vision/depth-video` | Temporally consistent video depth |
| `POST /v1/audio/speech` | Text to speech |
| `POST /v1/audio/transcriptions` | Speech to text and translation |
| `POST /v1/audio/diarizations` | Speaker diarization |
| `POST /v1/audio/diarizations/stream` | Live Nemotron 3 speaker activity from PCM |
| `POST /v1/text/classifications` | GLiNER2.5 Decide label classification |
| `POST /v1/text/extractions` | GLiNER2.5 Decide schema extraction |
| `POST /v1/text/decisions` | Laya typed decisions |

Use [runtime control endpoints](#runtime-control-endpoints) to check server
state, load or unload models, and manage model settings. The local Messages
API rejects hosted file, batch, organization, and MCP server management
requests. See [adapter capabilities](./messages-api.md#adapter-capabilities)
before using a client that depends on those services.

Laguna chat requests enable reasoning by default. Chat responses return reasoning
in `reasoning_content`, including buffered streaming tool-call replies. Clients
that preserve reasoning across tool turns should send that field back on the
assistant message alongside its `tool_calls`.
Qwen, Ornith, Laguna, Gemma 4, and Muse use their native templates to render
`tool_calls`; the API keeps assistant `content` separate from those calls.
Streaming responses send server-sent events (SSE) keepalive comments during
long generations, including buffered tool calls. Clients must ignore comment
frames and wait for response data and the final usage chunk.

### Model scope

Chat, image generation and edits, video generation, speech, transcription, and
diarization requests go through the CLI's
[model scope check](../cli.md#model-scope-check) before anything loads. The
server reads the request's fields as the command-line options they stand for,
such as `guidance_scale` as `image generate --cfg` or `top_k` as
`text chat --top-k`, and resolves the model the way the CLI does.

- A field the selected model refuses returns HTTP 400 with an
  `invalid_request_error` that names the field, for example `steps` other than
  4 on `image-qwen-edit-2511-lightning`. The request fails before the model
  loads.
- A field the model accepts but never reads, such as `guidance_scale` on Krea 2,
  `top_p` on DiffusionGemma, or `max_tokens` on Parakeet, still runs. Each
  warning comes back as an `x-mere-warning` response header in the CLI's
  words; the response body is unchanged:

  ```text
  x-mere-warning: --cfg has no effect with Krea 2. It applies to FLUX.1-dev, FLUX.2 Klein, ...
  ```

The route's own validation still runs after the check. The check never refuses
a request that the route would otherwise run; it only moves a refusal ahead of
model loading. The check reads only the fields a client sent: the server's own
defaults, such as video's 24 fps or transcription's token budget, never warn.
Chat leaves models that `text chat` can't run, such as
`text-agent-deepseek-v4-flash`, to the server, which serves them under their
own engines. The other routes (embeddings, decisions, and the vision geometry,
3D, and depth routes) run one model family with no options to scope.

## Generate the yellow coupe

Try the [same prompt in Studio, Terminal, and the local API](https://mere.run/#interfaces).
The car in this exercise comes from a short prompt. The [object detection tutorial](../showcase.md)
uses a different photograph with a cactus and a doorway.

Follow the [FLUX 3 Klein setup](./image.md#flux-3-klein) to check memory,
review the model license, and install the weights. If you only want the image,
run this command in a new folder.

```bash
mere.run image generate \
  --model image-flux3-klein \
  --prompt 'A yellow coupe against a pink concrete wall' \
  --width 1280 --height 720 \
  --seed 2632 --output coupe.png
```

To try the API, use a local server that's already running on port 8080 or
start one with an installed chat model. The server loads that model at
startup. The image request selects FLUX 3 Klein separately, so allow memory
for both. We used [Flint INT4](./flint.md) on a Mac with 128 GB of unified
memory. Substitute the engine and model you have installed.

```bash
mere.run api serve --engine text-chat-flint --model text-chat-flint-4bit
```

Send the request from another terminal on the same Mac. If the server
requires a key, add `-H "Authorization: Bearer $MERERUN_API_KEY"` and set
that variable to the server's key in the client terminal.

```bash
curl http://127.0.0.1:8080/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "image-flux3-klein",
    "prompt": "A yellow coupe against a pink concrete wall",
    "size": "1280x720", "seed": 2632,
    "response_format": "url"
  }'
```

Open the local `file://` URL in `data[0].url`. Save a copy if you want to keep it.
In our run, the response file and `coupe.png` were byte-for-byte identical.
[Open the 1280 × 720 result](https://mere.run/coupe.png).
A different model revision, runtime build, or device can change the pixels.
If you started the server for this exercise, press Control-C in its terminal
when you finish.

## Generate a video

Send video requests from the serving machine. This route is loopback-only
because its response contains a server-local MP4 URL. The server retains the
artifact for one hour and includes its byte count and SHA-256.

With `video-ltx25-distilled-bf16` installed, send a bounded video-only request:

```bash
curl http://127.0.0.1:8080/v1/videos/generations \
  -H "Content-Type: application/json" \
  --data '{
    "model": "video-ltx25-distilled-bf16",
    "prompt": "A small wooden boat floats on calm water.",
    "size": "512x320",
    "num_frames": 9,
    "fps": 24,
    "seed": 42,
    "output_mode": "video-only"
  }'
```

If you omit `model`, the API selects LTX 2.5 Distilled for drafts and Full
for final quality, HQ, DFR and keyframe interpolation. Omit `size` or use
`"auto"` for the recipe canvas, normally 1536 × 1024 or 1920 × 1088 for HQ.
The default is 24 fps. Use either `seconds` or `num_frames` to specify
length. The selected model normalizes frame counts to its native cadence.

The optional `options` array accepts additional `video generate` arguments,
such as `["--ltx-preset", "hq"]` for a compatible full model. Typed request
fields control the model, canvas, duration, frame rate, seed, quality, and
output mode; you cannot replace those flags in `options`, and the `--variant`
compatibility selector is rejected for the same reason. `--skip-mp4` is
unavailable because the response requires an MP4 artifact. Flags that name a
server-local path (`--model-root`, `--audio`, `--timings-output`, and
`--ltx-teacache-calibration-output`) are rejected as well.

CLI and API video generation use the same Core preparation and execution
operation. Video runtimes load for each request; they do not join a resident
sidecar pool. One API request slot encloses preparation, generation, and
artifact publication. Invalid video arguments and native settings return HTTP 400. Failed
requests remove partial output, and successful responses retain the artifact.
The HTTP response contains JSON; CLI progress and receipt flags do not create
an HTTP event stream or command output.

## What it is for

Use the server for repeated requests so the model stays loaded. It supports:

- Editor tooling and local automation
- Retrieval-augmented generation (RAG) and knowledge-base embeddings over private documents
- Image generation, speech, and transcription from an existing OpenAI client
- Runtime evaluation over HTTP before a permanent integration

It is not a hosted service or a relay layer. The server binds to loopback by
default. For remote jobs, prefer [portable workflows](../workflows.md); when
you deliberately bind the API server to a non-loopback address, configure its
bearer token and rate limit first.

The server keeps its existing in-process request admission, resident model
pool, prefix caches, and continuous batching. In addition, the server process
holds a weighted machine-wide reservation shared with other `mere.run`
processes. This prevents a terminal, Studio, Raycast, or a second server from
blindly loading incompatible working sets while allowing measured concurrency
inside the resident pool. Standard servers consume two RAM-scaled permits;
DeepSeek V4 Flash servers run with exclusive machine admission.

`MereRunAdmission` owns machine reservations and the in-process request queue.
The server holds its machine lease for its lifetime; request slots operate
inside that reservation. The runtime adapters use
[shared residency services](../internals/runtime-residency.md) for model leases
and eviction. Their model implementations retain batching and KV caches. See
[Inference admission](../internals/inference-admission.md) for reservation details.

## Runtime entrypoints

### CLI

- `Sources/MereRunCLI/Commands/APIServeCommand.swift`

### Supporting stack

- `Sources/MereRunCLI/Support/APIServer.swift`: routing, authentication, and streaming transport
- `Sources/MereRunCLI/Support/APIServerContract.swift`: request and response contracts
- `Sources/MereRunCLI/Support/RuntimeServingServices.swift`: runtime composition and request scopes
- `Hummingbird` package dependency declared in `Package.swift`

## Example

```bash
swift run mere.run api serve --engine text-chat-gemma4
```

For Gemma 4 12B vision chat:

```bash
swift run mere.run model pull vision-chat-gemma4-12b
swift run mere.run api serve \
  --engine text-chat-gemma4 \
  --model vision-chat-gemma4-12b
```

For DiffusionGemma text chat:

```bash
swift run mere.run model pull text-chat-diffusiongemma-26b-optiq-4bit
swift run mere.run api serve \
  --engine text-chat-diffusiongemma \
  --model text-chat-diffusiongemma-26b-optiq-4bit
```

This engine serves text and function tools with a maximum output budget of 256
tokens. It rejects image content parts even though the managed checkpoint
includes a validated BF16 vision sidecar. The resident model pool runs one
seeded denoising warmup after loading so the first user request does not pay the
initial MLX graph-compilation cost.

OpenAI-compatible requests accept `seed`. Streaming requests can also set the
Mere extension `mere_show_unmasking: true`; revision-aware drafts arrive in
`delta.mere_diffusion_draft`, while the final response remains in
`delta.content`. Completion responses expose diffusion diagnostics in
`mere_diffusion`, and response headers include the seed, canvas tokens,
denoising steps, work tokens, work tokens per second, and first-draft latency.

```json
{
  "model": "text-chat-diffusiongemma-26b-optiq-4bit",
  "messages": [{"role": "user", "content": "Explain block diffusion."}],
  "max_tokens": 128,
  "temperature": 0,
  "seed": 123,
  "stream": true,
  "mere_show_unmasking": true
}
```

For [Muse Glimmer 1.5 INT4](./text.md#glimmer-1-5-int4), install the official
target and matching DFlash-2 assistant, then start the native server.

```bash
mere.run api serve --engine text-chat-muse-glimmer \
  --model vision-chat-muse-glimmer-1.5-30b-int4 --context-size 131072
```

The OpenAI chat endpoint accepts images, tools and `reasoning_effort`.
Glimmer 1.5 keeps multiple `image_url` and `text` parts in the order you
send them within a user message.
Read `reasoning_content` and `content` separately in the response or in
streaming deltas. The output budget includes both. If you omit the output
limit, Glimmer 1.5 allows up to 16,384 new tokens within the remaining
context. Set `max_tokens` to use a smaller budget. When the request includes
tools, the server buffers the response until it can validate the calls.

For non-streaming chat, a client that reads HTTP trailers can inspect
`Server-Timing` and `x-mere-kv-cache`. When speculative decoding reports
counts, `x-mere-speculative-rounds` gives the number of verification rounds,
`x-mere-drafted-tokens` gives the number of proposals and
`x-mere-accepted-draft-tokens` gives the number the target accepted.
The default 1.5 block verifies one anchor and up to seven proposals.

The original Muse Glimmer 30B uses a separate 21.38 GB Q4 target and
5.54 GB DFlash2 assistant.

```bash
swift run mere.run model pull vision-chat-muse-glimmer-30b --accept-model-license
swift run mere.run api serve \
  --engine text-chat-muse-glimmer \
  --model vision-chat-muse-glimmer-30b
```

This engine accepts OpenAI image content parts and function tools. It exposes
reasoning effort, but does not claim constrained `json_object` decoding. The
managed pull also installs z-lab's pinned DFlash2 assistant. Requests for
at least 32 output tokens use target-verified speculation and return to
target-only decode when draft acceptance is poor.

The native DFlash2 companion can be refreshed independently:

```bash
swift run mere.run model pull vision-chat-muse-glimmer-30b-dflash2
swift run mere.run api serve \
  --model vision-chat-muse-glimmer-30b
```

For NVIDIA Nemotron 3.5 Lightning with its automatically installed DSpark
companion:

```bash
swift run mere.run model pull text-chat-nemotron-35-lightning
swift run mere.run api serve \
  --engine text-chat-nemotron-h \
  --model text-chat-nemotron-35-lightning
```

The native engine serves text, tools, and stop sequences. Requests with at
least 16 output tokens probe DSpark at NVIDIA's recommended three-token width;
low draft acceptance automatically routes the rest of that request through the
serial target.

Serve an [installed LFM3 model](./text.md#lfm3-with-dflash2) with DFlash2.
The default for this engine is the text model. Select the vision model for
still image inputs. A user message can interleave text and multiple
`image_url` parts. Supply a local path or base64 data URL for each image.

```bash
mere.run api serve --engine text-chat-lfm3 --model vision-chat-lfm3-2b-qad-4bit
```

Both models accept function tools, stop sequences, a seed, top-k, top-p,
min-p and repetition, presence and frequency penalties. Thinking defaults
to on. Use `"reasoning_effort": "none"` or
`"chat_template_kwargs": {"enable_thinking": false}` to disable it.
A thinking response streams reasoning and answer text in separate channels.
Each request has its own decode state. The runtime serializes generation
for a resident pair.

For the compact LiquidAI LFM2.5 2.6B MLX 4-bit model:

```bash
swift run mere.run model pull text-chat-lfm25-2.6b-4bit --accept-model-license
swift run mere.run api serve --engine text-chat-lfm2 --model text-chat-lfm25-2.6b-4bit
```

For LFM2.5-VL image content parts, select the pinned vision model explicitly:

```bash
swift run mere.run model pull vision-chat-lfm25-3b-8bit --accept-model-license
swift run mere.run api serve --engine text-chat-lfm2 --model vision-chat-lfm25-3b-8bit
```

For the opt-in Laguna S 2.1 target with its automatically installed DFlash
companion:

```bash
swift run mere.run model pull text-chat-laguna-s-2-1
swift run mere.run api serve \
  --engine text-chat-laguna \
  --max-active-requests 2
```

Laguna uses its validated `1/1/20/0.02` temperature, top-p, top-k, and min-p
recipe when a request does not override sampling. The server automatically
routes output budgets of at least 32 tokens through DFlash and falls back
losslessly when measured draft acceptance is poor.

To serve the smaller experimental XS checkpoint instead, select it explicitly;
the server will not attach the S DFlash companion:

```bash
swift run mere.run model pull text-chat-laguna-xs-2-1
swift run mere.run api serve \
  --engine text-chat-laguna \
  --model text-chat-laguna-xs-2-1
```

In another terminal, confirm that the server is reachable and which model it
reports:

```bash
swift run mere.run status
```

Native embeddings use the same OpenAI-compatible base URL:

```bash
swift run mere.run model pull text-embed-qwen3-0.6b
curl http://127.0.0.1:8080/v1/embeddings \
  -H "Content-Type: application/json" \
  --data '{
    "model": "text-embed-qwen3-0.6b",
    "input": ["mere.run native embeddings", "local RAG"]
}'
```

Image generation and editing return base64 PNG JSON by default:

```bash
swift run mere.run model pull image-zimage-turbo-4bit
curl http://127.0.0.1:8080/v1/images/generations \
  -H "Content-Type: application/json" \
  --data '{
    "model": "image-zimage-turbo-4bit",
    "prompt": "a compact local AI workstation in morning light",
    "size": "1024x1024"
  }'

curl http://127.0.0.1:8080/v1/images/edits \
  -F model=image-zimage-turbo-4bit \
  -F prompt="make the workstation dusk-lit while preserving the layout" \
  -F image=@input.png
```

Audio endpoints use the same base URL:

```bash
swift run mere.run model pull speech-tts-qwen3-1.7b-voicedesign
swift run mere.run model pull speech-asr-parakeet-tdt-0.6b-v3

curl http://127.0.0.1:8080/v1/audio/speech \
  -H "Content-Type: application/json" \
  --output speech.wav \
  --data '{
    "model": "speech-tts-qwen3-1.7b-voicedesign",
    "input": "mere.run is serving native audio.",
    "voice": "nova",
    "response_format": "wav"
  }'

curl http://127.0.0.1:8080/v1/audio/transcriptions \
  -F model=speech-asr-parakeet-tdt-0.6b-v3 \
  -F response_format=json \
  -F file=@speech.wav
```

Optional per-model defaults live with the active model store:

```bash
swift run mere.run model runtime set text-chat-gemma4 \
  --alias chat-default \
  --pinned \
  --ttl-seconds 3600 \
  --max-context-tokens 8192 \
  --max-tokens 1024 \
  --temperature 0.6 \
  --top-p 0.9 \
  --min-p 0.05
```

To serve other machines, choose the network interface deliberately.
`--host 0.0.0.0` listens on all IPv4 interfaces. Set `MERERUN_API_KEY` to
a private value in the server environment. For an interactive Mac terminal,
run `read -rs MERERUN_API_KEY`, enter the key, press Return, and then run
`export MERERUN_API_KEY`. Use the same value on the client.

```bash
mere.run api serve \
  --engine text-chat-gemma4 \
  --host 0.0.0.0 \
  --port 11434 \
  --rate-limit-per-minute 120 \
  --max-active-requests 1
```

If only applications on this Mac need access, omit `--host` to keep the
default loopback listener.

## Design notes

- The API server follows the same model-resolution and model-store rules as the
  rest of the CLI.
- `ManagedModelCatalog` is the API model authority; the server does not scan
  arbitrary model folders as request-addressable models.
- `--engine` and `--model` still define and preload the startup default, while
  each chat request can select another installed API-capable catalog model with
  the OpenAI `model` field.
- `/v1/embeddings` uses the native `text-embed-qwen3-0.6b` sidecar model; it is
  listed in `/v1/models` when installed even though it is not a chat-serving engine.
- `/v1/images/generations`, `/v1/images/edits`, `/v1/audio/speech`, and
  `/v1/audio/transcriptions` are sidecar routes over existing native CLI
  runtime paths. Installed embedding, image, TTS, and ASR sidecar catalog IDs are listed in
  `/v1/models` even though they are not chat-serving engines.
- The server keeps one most-recently-used embedding lane, one image lane shared
  by generation and editing, one TTS lane, and one ASR lane resident. Repeated requests for the
  same model reuse loaded components; mutable generators execute exclusively,
  and a model or ASR-backend switch unloads the previous runtime before loading
  the next one so request-selected local paths cannot grow residency without
  bound.
- Sidecars default to a 300-second idle time to live (TTL). Per-lane autonomous timers expire
  idle residents without waiting for another request and re-read managed
  `pinned` and `ttlSeconds` settings while idle, so live settings changes take
  effect. Managed embedding, image, TTS, and ASR models accept
  `model runtime set <id> --ttl-seconds <seconds>` and `--pinned`;
  sidecar-specific settings reject text-only sampling, engine, alias, context,
  and KV controls. The special `qwen-image-edit` repository lane is resident but
  uses the default lifecycle policy because it is not configurable
  through `model runtime`.
- Sidecar admission samples the same `--memory-guard` policy before and after an
  operation. Cold sidecar operations are exclusive across lanes, preventing two
  model loads from racing each other or an already-running warm sidecar. Image
  operations remain exclusive because staged image pipelines can reload
  components even when their resident generator is warm. Before another resident loads, the
  catalog estimate (or resolved local directory size) is projected against the
  hard guard with conservative per-family working-set floors; idle unpinned residents are proactively released, and the request
  fails with a memory-pressure error if adequate headroom cannot be recovered.
  Under pressure, admission gives idle unpinned text runtimes the first
  opportunity to unload, one at a time with pressure re-sampled after each
  eviction; the idle startup default is eligible for this sidecar admission
  path. If pressure remains, eligible idle sidecars are evicted oldest first.
  Active, queued, or pinned residents are protected throughout.
- Chat, embedding, image, TTS, and ASR inference pass through a fair first-in,
  first-out (FIFO) request
  admission actor; the default `--max-active-requests 1` serializes local
  inference across text and media activation peaks and exposes queue depth in
  status. Raising it is an explicit throughput and unified-memory tradeoff;
  queued client cancellations are removed from the FIFO instead of being
  admitted later. Explicit runtime model load/unload maintenance shares the
  same queue.
- A disconnected client cancels request preparation and active work. Admission
  remains held until the operation finishes its cleanup, so the next request
  cannot start while that cleanup is still using the runtime. Streaming response
  producers keep their existing cancellation lifecycle after response handoff.
  Cancellation remains cooperative at the runtime's supported checkpoints.
- Machine admission complements rather than replaces `--max-active-requests`:
  the server's local limit controls request and batching concurrency inside its
  weighted machine reservation.
- Gemma4, Qwen-family, and LFM2 prefills are chunked with cancellation and
  progress checkpoints before decode; this is cooperative single-request
  prefill, not continuous batching. Qwen3.8 defaults to 1,024-token chunks and
  caps them at 512 when live reclaimable memory falls below 16 GiB or a peer is
  admitted, so a live decoder is not held behind a pressure-heavy prefill.
- Gemma4 uses in-memory prefix KV reuse by default in `api serve`; set
  `MERERUN_GEMMA4_PREFIX_KV_CACHE=0` for a baseline. `/runtime/status` reports
  cache entries, hits, and reused tokens when the Gemma4 model is loaded; the
  cache stores chunk boundaries plus the stable chat prefix before the final
  message when it is an exact token prefix, and pruning keeps that stable prefix
  ahead of ordinary chunk boundaries.
- Qwen-family chat uses text-only prefix KV reuse by default in `api serve`; set
  `MERERUN_Q35_PREFIX_KV_CACHE=0` for a baseline. Vision prompts are excluded
  because image embeddings alter the effective prefix; text-only requests use
  the same stable chat-prefix checkpoint and pruning rule as Gemma4. Flash-Next
  greedy MTP checkpoints include the draft history as well as the target KV,
  so matching conversations no longer bypass prefix reuse to rebuild MTP
  history. Each request receives a private fork of both states.
- LFM2 chat uses prefix KV reuse by default in `api serve`; set
  `MERERUN_LFM2_PREFIX_KV_CACHE=0` for a baseline. It retains exact prompts and
  the stable conversation prefix before the final message, without cloning
  every intermediate prefill chunk. Both attention KV and short-convolution
  state are forked at those retained checkpoints.
- Native NemoChonk Metal reuses matching prefixes of the last text prompt
  for requests of at least 4,096 tokens. Keep the document in an unchanged
  message for follow-up questions. Set `MERERUN_NEMOCHONK_PREFIX_KV_CACHE=0`
  to disable reuse. Image prompts bypass the cache.
- Inkling 2 chat uses prefix KV reuse by default in `api serve`; set
  `MERERUN_INKLING2_PREFIX_KV_CACHE=0` for a baseline. It retains exact prompts
  and the stable conversation prefix before the final message. A checkpoint
  holds the attention KV and short-convolution state of each looped layer pass,
  plus the DSpark draft state when DSpark prefilled the prompt; a request
  reuses only a checkpoint made the same way. A checkpoint can extend past
  images and matches only a prompt with the same image pixels. The server also
  keeps the vision features of the 16 most recent images, so an agent's
  screenshots are encoded once. Prefill after a reused prefix keeps the chunk
  boundaries of a cold prefill. `/runtime/status` reports entries, hits, and reused tokens.
- Inkling 2 chat accepts several images in one message and reads each image
  after the first as its own message. `reasoning_effort: "none"` selects
  effort level 0.
- `text-chat-gemma4-12b-4bit` accepts short audio through `/v1/chat/completions`
  when served with `--engine text-chat-gemma4`. Send at most one `input_audio`
  part per message with base64 WAV or MP3 data. Each clip can be up to 30
  seconds and must fit within the request's context limit. Include earlier
  clips and replies in chronological order to continue a conversation. The
  server returns HTTP 400 for clips over 30 seconds or with unreadable
  audio metadata.
- Managed Gemma4 12B text and vision installs include the
  `text-chat-gemma4-12b-mtp` assistant companion. The API server uses it only
  for greedy serial decode-tail speculation after prefill; sampled requests,
  raw local model paths, prefix-KV seeded requests, and continuous batching stay
  on baseline decode.
- Gemma4, Qwen-family, and LFM2 decode batching engages automatically when
  `--max-active-requests` is above `1`. Their engine-specific continuous-batching
  variables can force the implementation on or force the serial path, and
  `/runtime/status` reports actual batched decode steps instead of assuming the
  scheduler is active. An eligible Qwen MTP request takes its speculative lane
  only when no peer is already admitted; contended arrivals use ordinary
  batching, and a late arrival does not migrate an MTP request already in
  progress. Gemma4 full-attention rows remain same-position because
  that engine still uses scalar RoPE/cache offsets. Qwen-family and LFM2
  full-attention rows use row-offset-aware ragged KV caches; Qwen-family linear
  attention and LFM2 short-convolution layers use typed recurrent state, so
  compatible rows may batch across decode positions. The scheduler services the
  earliest decode position first, batching compatible rows there or advancing a
  single lower-offset row until it can join one.
- Gemma4 has an experimental packed PolarKV path behind
  `--kv-quant-scheme polar --kv-bits 2`; use it for memory-pressure and
  long-context synthetic decode testing. It is not the default until checkpoint
  benchmarks prove the end-to-end model path.
- Gemma4, Qwen-family, and LFM2 runtime settings can set `kvCacheMode` to
  explicit `affine8` as a memory control relative to full-precision KV.
  Qwen-family and LFM2 dequantize the generic cache for attention. Gemma 4 26B-A4B NVFP4
  already defaults to a smaller 4-bit TurboQuant cache, so forcing affine 8-bit
  can increase its KV residency. `default` restores the engine/model/server
  default, not necessarily full precision. Gemma additionally accepts `polar2`
  or `auto`; `auto` keeps the default KV path below 1024 prompt tokens and
  switches to decode-deferred packed PolarKV at or above that threshold.
- `/runtime/status` aggregates prefix hits, reused tokens, and batched decode
  steps across loaded models under `cacheStats`; it also reports completed chat
  request counts, generated tokens, and average load/prefill/decode timings
  under `benchmarkStats`. The additive `sidecars` object reports the embedding,
  image, speech, and transcription resident model/path, active and queued requests,
  load/access/eviction timestamps, TTL/pinned state, readiness, and lifecycle
  counters. For text and sidecar entries, `loaded` remains the compatibility
  signal that a resident object exists; additive `ready: false` means text
  preparation is in progress or a sidecar's first operation is loading or
  failed. Older payloads can omit `ready`, and older clients can ignore it. SSD
  KV persistence remains unavailable until the in-memory counters justify it.
- Runtime settings are stored at
  `<active model store>/.mere-run/runtime-model-settings.json`.
- The runtime pool applies `ttlSeconds` opportunistically when handling pool
  operations; expired idle models unload automatically unless their settings are
  pinned. Explicit unload remains available for pinned models.
- Memory-pressure least-recently-used (LRU) eviction uses the API server's
  `--memory-guard` tier. The guard
  derives soft/hard ceilings from Darwin physical footprint (RSS elsewhere),
  host memory
  headroom, and a tier reserve (`safe`, `balanced`, `aggressive`, or
  `custom`). Elevated pressure pauses extra concurrent admissions and evicts the
  least-recently-used idle unpinned model; critical pressure evicts every idle
  unpinned model. Active requests are never evicted.
- Run `mere.run status` before you connect an editor or agent to a local server.
- The server is local-first and has no relay or hosted-infrastructure layer.
- Non-loopback binds require an API key, and the OpenAI-compatible routes
  support basic rate limiting.
- Chat, embedding, image generation, and TTS requests must use
  `Content-Type: application/json`; image editing, STT, and vision
  geometry/3D/depth requests must use `multipart/form-data`; browser-simple
  form and text posts are rejected before the request body is processed.
- Chat requests are validated before generation; `max_tokens`,
  `max_completion_tokens`, `temperature`, `top_p`, and the supported `min_p`
  extension must stay within bounded ranges. When neither `max_tokens` nor
  `max_completion_tokens` is sent, the default budget is the smaller of 2,048
  and `--context-size`, matching the CLI; an explicit value above the context
  is still rejected. `top_k` accepts nonnegative integers on engines that
  support top-k sampling; `0` disables the cutoff.
- LoRA adapters are configured at server startup with `--lora`; request bodies
  cannot select local LoRA paths.
- Streaming and JSON error paths are sanitized so the local server does not
  reflect raw internal runtime details back to clients.

## Ornith sampling controls

To use Ornith's precise coding profile, include these fields in your
`/v1/chat/completions` request:

```json
{
  "model": "text-agent-ornith-35b-mlx-4bit",
  "messages": [{ "role": "user", "content": "Write a Python function that sorts dates." }],
  "temperature": 0.6,
  "top_p": 0.95,
  "top_k": 20,
  "min_p": 0.0,
  "presence_penalty": 0.0,
  "repetition_penalty": 1.0
}
```

The [Ornith sampling guide](https://github.com/ornith-ai/Ornith-1#quickstart)
also provides a general-task profile with temperature `1.0` and
`presence_penalty: 1.5`. The other fields in this example stay the same.
These settings configure sampling; they do not establish agent task quality.

The Qwen-family runtime, including Ornith, supports these penalties:

- `presence_penalty`: subtracts the value once from each token's logit if the
  token has appeared in the generated response. Accepts `-2` through `2`.
- `frequency_penalty`: subtracts the value multiplied by the token's occurrence
  count in the generated response. Accepts `-2` through `2`.
- `repetition_penalty`: divides positive logits and multiplies negative logits
  for tokens in the prompt or generated response. Accepts finite positive
  values representable by the sampler; `1.0` disables it.

Presence and frequency penalties exclude the prompt and default to `0`.
Repetition penalties default to `1.0`. Penalties apply before sampling filters
and reset for each request. Requests with active penalties use target-only
decode, including streaming and batched requests. Other native engines reject
active penalty controls they do not support.

## Runtime control endpoints

The control endpoints use the same bearer-token behavior as `/v1/models`,
`/v1/chat/completions`, and `/v1/embeddings`.

- `GET /runtime/status`: server health, pool entries, active request counts,
  request admission state, runtime capability flags, memory snapshot, settings
  path, aggregate cache stats, per-model prefix KV cache stats, per-model decode
  batching stats when enabled, text/sidecar residency and readiness, and
  aggregate traffic stats measured from completed native chat requests.
  Newer servers also include additive `process` telemetry: PID, start time,
  uptime, sampled process CPU, macOS thermal/low-power state, Metal device,
  live Metal allocation, recommended maximum working set, and unified-memory
  capability. Older clients ignore it and older servers may omit it.
- `POST /runtime/models/{id}/load`: explicitly load an installed API-capable
  text-pool catalog model.
- `POST /runtime/models/{id}/unload`: unload a text-pool model; returns `409`
  while active requests are using it.
- `GET /runtime/models/{id}/settings`: read typed text-pool runtime defaults.
- `PATCH /runtime/models/{id}/settings`: replace typed text-pool runtime
  defaults.

These four `/runtime/models/{id}` HTTP operations address the chat/text runtime
pool only. Managed embedding, image, TTS, and ASR sidecar TTL/pinning is configured with
`mere.run model runtime set` (or the settings file); there is no sidecar HTTP
load/unload/settings endpoint. Sidecars still appear in `/v1/models` and in the
`sidecars` object returned by `/runtime/status`.

`GET /v1/models` returns installed API-servable chat managed IDs, configured
aliases, and installed native sidecars. In addition to the standard OpenAI
fields, each entry can describe its `task`, `tool_call`, `reasoning`,
`thinking_levels`, input/output `modalities`, context/output `limit`, and
`openai_compat` dialect. Agent harnesses can therefore discover what the
running server supports instead of inferring capabilities from a
model name. Missing catalog models fail with an OpenAI-style error that tells
the user to pull the model first.

For managed models, these capabilities come from the typed API profile attached
to the managed-model catalog entry. The runtime layer adds the request-facing
ID or alias and applies configured context/output defaults to the reported
limits. A server started from an explicit uncataloged path uses a conservative
profile for its selected serving engine.

## OpenAI chat compatibility

[Inspect a local chat request and reply](https://mere.run/workflow/#api).
In the Night Jazz example, a workflow removes a fictional customer’s contact
details before Gemma writes a one-line hold slip.

`POST /v1/chat/completions` accepts the common Chat Completions request shape:

- `system`, `developer`, `user`, `assistant`, and `tool` messages
- string content, text content parts, nullable assistant content, and image
  content parts when the selected engine supports vision
- assistant `tool_calls` and tool response messages
- `tools`, `tool_choice`, `parallel_tool_calls`; `tool_choice` accepts `none`,
  `auto`, `required`, and specific function choices. Required and specific
  choices become explicit native generation instructions, specific choices
  narrow the advertised list to the named function, and
  `parallel_tool_calls: false` limits the response to one validated call
- `response_format`
- `stream_options.include_usage`
- `stop`, `seed`, penalties, logprobs, reasoning controls, and
  provider-thinking controls as typed request fields
- `max_completion_tokens` alongside legacy `max_tokens`

The server does not silently drop high-impact fields. Native engines either map
supported fields into `ChatRequest` or return an OpenAI-style
`invalid_request_error` before generation. Metadata-style fields such as
`metadata`, `user`, and `service_tier` are accepted as request context but do
not change local generation.

For function tools, supply `parameters` as a JSON Schema object. Native prompts
retain the complete schema, including nested properties, array items, enums,
references, and constraints such as `additionalProperties`. If you omit
`parameters` or set it to `null`, the API supplies an empty object schema.
Other non-object values return `invalid_request_error`. Schema preservation
does not add full JSON Schema validation of generated arguments; check arguments
before executing a tool.

Checkpoint templates that use `loop.previtem` and `loop.nextitem` retain the
role boundaries around individual and consecutive tool results. You do not
need to edit the installed chat template.

For non-streaming chat responses, native runtimes split `<think>...</think>`
blocks out of `message.content` and expose them as OpenAI-compatible
`message.reasoning_content` when present. Tool-capable streaming requests buffer
generated chunks until the runtime can emit either typed `tool_calls` or
protocol-free text, so native XML control markup is never exposed as assistant
content.

Native Qwen-family, Nemotron Lightning, and Laguna catalog profiles accept
`logprobs: true` for non-streaming requests, with `top_logprobs` from 0 through
20. Log-probability capture requires unconstrained text output instead of
`json_object` or `json_schema`. The response keeps the OpenAI
`choices[].logprobs.content[]` shape and adds
explicit `raw_logprob`, `policy_logprob`, entropy, margin, region, summary, and
capture-overhead fields. Raw measures the target model before sampling
transforms; policy measures the exact distribution after temperature/top-k/
top-p/min-p. Reasoning token text is omitted. Capture routes through serial
final-target decode, so speculative draft distributions never appear as model
confidence.

Engine compatibility:

- `text-chat-deepseek-v4-flash`: raw-proxies the original request body to
  `ds4-server`, preserving DS4's OpenAI-compatible behavior.
- `text-chat-gemma4`: accepts function tools and emits OpenAI tool-call
  responses when the model generates a tool call.
- `text-chat-diffusiongemma`: accepts text and function tools, then generates
  each block through parallel token denoising. It rejects image content parts,
  structured JSON mode, LoRA adapters, and log-probability capture.
- `text-chat-nemotron-h`: accepts function tools using the checkpoint's native
  Qwen-style XML envelope. Both final-target and DSpark decode stop at the first
  structurally complete envelope when parallel calls are disabled; malformed
  envelopes and calls that do not match an advertised function or its required
  arguments are not promoted to OpenAI `tool_calls`.
- `vision-chat-gemma4-12b`: uses the Gemma4 serving engine and accepts one
  OpenAI image content part per message. The native runtime accepts local file
  paths, `file://` URLs, or base64 data URLs; it does not fetch remote images.
- `text-chat-qwen36-35b-a3b-optiq-4bit`: uses the Qwen-family serving engine with Qwen3.6
  35B-A3B OptiQ chat weights, accepts function tools, and accepts one image
  content part per message. It also accepts
  `response_format: {"type":"json_object"}` and reports structured-output
  support with strict mode disabled. JSON-object mode forces thinking off and
  uses token-level constrained serial decoding; it does not implement
  `json_schema`.
- `vision-chat-q38-27b` and `vision-chat-q38-27b-4bit`: use the same native
  Qwen-family serving engine for the official dense Qwen3.8 27B BF16 checkpoint
  or the pinned MLX 4-bit conversion. Both accept function tools, one
  local/base64 image content part per message, and structured JSON output; both
  default to thinking and the published 1.0/0.95/20 sampling. Pull the 55.59 GB
  BF16 lane or 19.49 GB 4-bit lane with its MTP and official vision components
  explicitly before serving it.
- `text-chat-bonsai-27b-1bit` and `text-chat-bonsai-27b-2bit`: use the same
  native Qwen-family serving engine for Prism ML's dense packed binary and
  ternary 27B checkpoints. They accept function tools and one local/base64
  image content part per message, default to thinking, and use the published
  0.7/0.95/20 sampling when omitted. Start the server with
  `--context-size 262144` to expose their full advertised context; the
  server-wide default remains the conservative 32K limit.
- `text-agent-ornith-9b`: uses the same Qwen-family serving engine for the
  Ornith 1.0 9B OptiQ coding-agent experiment; start it with
  `api serve --engine text-chat-q36 --model text-agent-ornith-9b`.
- `text-agent-ornith-35b-mlx-4bit`, `-6bit`, `-8bit`, and BF16
  `text-agent-ornith-35b-mlx`: use the Qwen-family serving engine for Ornith's
  official 1.5 35B-A3B MLX family. Install a RAM-appropriate tier explicitly,
  then pass that id to `api serve --engine text-chat-q36 --model`.
- `text-agent-ornith-35b-mlx-4bit`: the recommended lane, using Ornith's official
  Q4 target with the authoritative base vision shard and shared MTP companion.
  `vision-chat-ornith-35b` remains the full-BF16 quality reference. Both
  accept one local/base64 image content part per message, advertise text and
  image input modalities, and resize inputs to a watchdog-safe 65,536-pixel
  budget before encoding. Image requests decode target-only.
- The Ornith lanes serve with thinking-enabled generation by default (the
  models degenerate without it); the reasoning arrives in the response's
  `reasoning_content` field while `content` carries only the visible answer.
  Each omitted sampling field retains its model default independently. Ornith
  uses temperature `1.0`, top-p `0.95`, and top-k `20`; setting `temperature`
  or `min_p` does not remove the top-k cutoff. Set `top_k: 0` to disable it.
- `text-chat-lfm25-a1b-8bit`: uses the LFM2 serving engine with the
  LiquidAI LFM2.5 8B-A1B MLX 8-bit weights, accepts function tools, and rejects
  image content parts.
- `text-chat-lfm25-2.6b-4bit`: uses the same native LFM2 serving engine with
  LiquidAI's dense 2.6B MLX 4-bit weights, accepts function tools, and rejects
  image content parts.
- `text-chat-lfm25-24b-a2b-bf16`: uses the native LFM2 serving engine with the
  original BF16 weights and always generates reasoning. Non-streaming and
  tool-buffered replies separate `reasoning_content` from the final answer.
  Plain token streams include `<think>` markup and reasoning in
  `delta.content`.
- `vision-chat-lfm25-3b-8bit`: uses the native LFM2 serving engine with
  LiquidAI's dense language backbone, SigLIP2 vision tower, and multimodal
  projector. It accepts local-file and base64 image content parts; it does not
  fetch remote image URLs.
- `vision-chat-lfm25-3b-bf16`: uses the same image input path with the BF16
  language and vision weights. Its managed pull installs a matching DSpark
  companion for native speculative decoding.
- `text-chat-klein`: supports `response_format: {"type":"json_object"}` with
  local JSON retry behavior.
- `text-code`: accepts plain text chat requests and OpenAI `stop` sequences;
  use it for GGUF code models such as `text-code-qwen3-coder-next-q4-k-m`,
  `text-code-north-mini`, and `text-agent-ornith-35b`. It rejects tools,
  images, reasoning controls, logprobs, seed, and structured outputs with
  explicit errors.

The JSON-object capability applies to the native MLX Qwen-family runtime,
including Q35-compatible models that share that generator. The Linux/GGUF Q36
lane still routes through llama.cpp and rejects structured output until its
JSON grammar is wired.

Streaming responses only emit assistant content tokens. Local progress labels
stay in logs/stderr, and `stream_options.include_usage` adds the final usage
chunk before `[DONE]`.

## Raw text completions

[Explore an Inkling continuation](https://mere.run/showcase/#next-word) and compare the probabilities of the alternatives.

`POST /v1/completions` continues a raw prompt with
`vision-chat-inkling-2-mini-base`. It accepts the legacy OpenAI completion
fields `model`, `prompt` (one string), `max_tokens`, `temperature`, `top_p`,
`top_k`, `min_p`, `n`, `stop`, `seed`, the penalties, `logprobs`, `stream`,
and `stream_options.include_usage`. It rejects `echo`, `suffix`, and a
`best_of` that differs from `n`. Chat checkpoints answer with an
`invalid_request_error`.

`n` from 1 through 8 decodes sibling continuations of one prompt together:
the prompt is prefilled once and each step runs one batched forward. On an
M5 Max, four 48-token continuations take about 1.5 times as long as one.
`logprobs` from 0 through 20 reports alternatives ranked by the model's own
distribution, so a greedy request still lists the words the model almost
chose. Streaming works with `logprobs`: each SSE chunk carries one token of
one choice, and a chunk per choice carries its `finish_reason`.

Each choice's `logprobs` holds the legacy `tokens`, `token_logprobs`,
`top_logprobs`, and `text_offset` arrays, plus `mere_tokens`: the text each
token completes, its log probability, its entropy in nats, its alternatives
with token IDs, and its `passes` when requested.

These fields add branching controls:

| Field | Values | Effect |
| --- | --- | --- |
| `mere_stop_mode` | `exact` (default), `natural`, `fork` | `natural` stops at a sentence or line end once half of `max_tokens` is written, and may run up to 48 tokens past the budget to reach one. `fork` stops before a token whose sampling entropy exceeds `mere_fork_entropy`, after a quarter of the budget. |
| `mere_fork_entropy` | nats, default 2.5 | The `fork` threshold. |
| `mere_loop_passes` | 1, 2, or 3 | Passes through the looped core for generated tokens. The prompt always uses the trained three. Fewer passes are experimental. |
| `mere_pass_logprobs` | 0 through 20 | Reports the chosen token's log probability, the entropy, and the top alternatives after each earlier loop pass. |

Requests that set `mere_loop_passes` or `mere_pass_logprobs` run the prompt's
last token in a forward of its own, so they never store a prefix computed
with fewer passes. Raw completions turn on prefix reuse for the served
generator: a later prompt that extends an earlier one reuses its cache, and a
prefix eight tokens short of the end covers continuations whose first token
merges with the prompt's last one.

```bash
curl http://127.0.0.1:8080/v1/completions -H 'Content-Type: application/json' -d '{
  "model": "vision-chat-inkling-2-mini-base",
  "prompt": "The lighthouse keeper climbed the stairs",
  "max_tokens": 48, "n": 4, "logprobs": 5, "stream": true,
  "mere_stop_mode": "natural"
}'
```

## OpenAI embeddings compatibility

`POST /v1/embeddings` accepts the common Embeddings request shape:

- `model`: `text-embed-qwen3-0.6b` or a local Qwen3 embedding model path
- `input`: a string or an array of strings
- `encoding_format`: omitted or `float`
- `user`: accepted as request context

Limit each request to 256 texts and 2 MiB of UTF-8 input. The native
runtime caps each row at 8,192 tokens, length-packs rows into sequential batches
with at most 8,192 padded tokens, and restores response order after evaluation.

The route returns `object: "list"`, one `embedding` object per input, and
`prompt_tokens`/`total_tokens` usage counts. Dimension overrides and base64
embedding encoding are rejected with `invalid_request_error` because the native
Qwen3 embedding model has a fixed vector size and returns float vectors.

<a name="openai-image-audio-compatibility"></a>
## OpenAI image/audio compatibility

`POST /v1/images/generations` accepts:

- `model`: a mere.run image model ID, local image model path, or an OpenAI image
  model name such as `dall-e-3` mapped to `image-zimage-turbo-4bit`
- `prompt`: required text prompt
- `size`: `WIDTHxHEIGHT`; defaults to `1024x1024`; each dimension must be a
  multiple of 16 from 16 through 4,096 pixels, with total area limited to
  4,194,304 pixels
- `n`: only `1`
- `response_format`: `b64_json` by default, or `url` for a local `file://` URL
- local extensions: `seed`, `negative_prompt`, `steps` (1 through 100), and
  `guidance_scale`

`POST /v1/images/edits` accepts multipart form fields:

- `image`: required input image file part; Open WebUI-style `image[]` repeated
  parts are accepted for multi-image edit requests
- `mask`: optional mask file part
- `model`: a mere.run image model ID, local image model path, `qwen-image-edit`,
  or an OpenAI image model name such as `gpt-image-1` mapped to
  `image-zimage-turbo-4bit`
- `prompt`: required edit instruction
- `size`: `WIDTHxHEIGHT`; defaults to `1024x1024`; each dimension must be a
  multiple of 16 from 16 through 4,096 pixels, with total area limited to
  4,194,304 pixels
- `n`: only `1`
- `response_format`: `b64_json` by default, or `url` for a local `file://` URL
- local extensions: `strength`, `seed`, `negative_prompt`, `steps` (1 through
  100), and `guidance_scale`

Image endpoints use the Core image operation for validation and execution. The
v1 API retains its existing Klein defaults: four steps and guidance 1 when you
omit them, with input images passed as image-to-image conditioning. The CLI uses
the Klein manifest defaults and promotes its input image to a reference. Set
`steps` and `guidance_scale` explicitly when comparing text-to-image results
across the two entry points. Legacy Qwen edit installations without manifest
defaults use 20 steps and guidance 4.

The API accepts masks for compatibility with clients. Native edit models
use the whole image as a reference and can change areas outside the mask.

`POST /v1/audio/speech` accepts:

- `model`: `speech-tts-qwen3-1.7b-voicedesign` (default), `speech-tts-qwen3-1.7b-customvoice`,
  `speech-tts-breeze-2`, `speech-tts-phonon-31m`, a local supported TTS model
  path, or the OpenAI names `tts-1`, `tts-1-hd`, and `gpt-4o-mini-tts`, which
  map to the default. `speech-tts-drama-3` is available only through
  `speech synthesize`.
- `input`: required text
- `voice`: OpenAI voice names are translated to speech style descriptions;
  custom descriptions are passed through
- `speed`, `instructions`, and `temperature`
- `seed`: optional mere.run extension for Breeze TTS 2 and Phonon 31m
- `cfg_scale`: optional mere.run extension for Breeze TTS 2 only;
  CFG accepts finite values from 0 through 20 and defaults to 4
- `response_format`: `wav`, `mp3`, `opus`, `aac`, or `flac`; non-WAV formats
  require `ffmpeg`

Keep the normalized input and voice instructions within a combined limit
of 32 KiB of UTF-8 text.

`temperature` defaults to 0.6 and must be finite and between 0 and 2. `speed`
defaults to 1 and accepts finite values from 0.25 through 4 for compatibility.
The Qwen3-TTS generator doesn't apply speed changes. Phonon accepts only its
default voice, no `instructions`, and a `speed` of 1.

Speech requests use the same validation, native generation, and PCM16 WAV
export as offline `speech synthesize`. The API retains its resident model and
request admission. It removes temporary audio files after materializing the
response body, including partial transcoding output on failure.

`POST /v1/audio/transcriptions` accepts multipart form fields:

- `file`: required audio file part
- `model`: `speech-asr-parakeet-tdt-0.6b-v3` (default), `speech-asr-qwen3-1.7b-8bit`,
  `speech-asr-whistle`, `speech-asr-nemotron-35-transcribe`, its
  `speech-asr-nemotron-35-transcribe-bf16` variant, or a local ASR model path.
  The OpenAI names `whisper-1`, `gpt-4o-transcribe`, and
  `gpt-4o-mini-transcribe` map to `speech-asr-parakeet-tdt-0.6b-v3`.
- `language`
- `task`: `transcribe` or `translate`. Qwen3-ASR and Nemotron Transcribe
  translate to English; a Parakeet translation request selects Qwen3-ASR.
  Whistle rejects translation. `language` does not change the target.
- `response_format`: `json`, `text`, `verbose_json`, `srt`, or `vtt`
- `max_tokens`: 1 through 4,096; defaults to 448
- `release_after_transcription`: set to `true` to unload Parakeet before
  returning a successful transcription when its runtime is unpinned and
  has no queued requests.

Nemotron Transcribe returns no timestamps. Whistle retains its transcription-only
and supported-language limits on this endpoint.

Unsupported format choices return OpenAI-style `invalid_request_error` payloads
instead of being ignored.

`POST /v1/audio/diarizations` accepts multipart form fields:

- `file`: one required audio file part
- `model`: `speech-diarization-nemotron3` (default) or `speech-diarization-sortformer-4spk-v2.1`
- `response_format`: `json` (default) or `rttm`
- `threshold`: speaker activity threshold from 0 through 1; defaults to 0.5
- `min_duration`, `merge_gap`: nonnegative seconds; both default to 0.25
- `latency`: `offline` (default), `1.04`, `0.64`, or `0.32`; streaming
  settings require Nemotron 3

The JSON response uses the same `schema_version: 1` speaker segment contract
as `mere.run speech diarize`. The endpoint runs under API admission and accepts
uploaded audio rather than client filesystem paths.

`POST /v1/audio/diarizations/stream` accepts a streaming
`application/octet-stream` request body of 16 kHz mono signed 16-bit
little-endian PCM. Query parameters are `model` (only
`speech-diarization-nemotron3`), `latency` (`1.04` by default, `0.64`, or
`0.32`), and `threshold` (0 through 1). The response is
`application/x-ndjson`: a `ready` event followed by `activity` events as
audio arrives and a `final` event at end of input. The session retains its
speaker cache and FIFO context across request chunks. Clients must stream the
request body and read the response concurrently; uploading a complete file
does not provide live end-to-end behavior. The route uses the same API key,
rate limit, and runtime admission as other inference routes.

## Vision geometry and 3D compatibility

The five `/v1/vision/*` routes take `multipart/form-data` and return JSON whose
artifacts are server-local `file://` URLs, retained for one hour. Because those
URLs only make sense on the serving machine, the routes are loopback-only:
authenticated remote clients get an error, and their model IDs are filtered out
of `/v1/models` for non-loopback clients. Inputs must be uploaded file parts;
client filesystem paths are rejected. Each route accepts only its managed
default model ID (depth video also accepts its metric variant).

`POST /v1/vision/geometry` accepts:

- `image`: required single input image file part
- `model`: only `vision-geometry-moge2-small`
- `resolution_level`: integer 0 through 9; defaults to 9
- `token_count`: optional integer 1 through 3,600
- `max_points`: optional positive point-count cap

This route and `vision geometry` use the same validated settings and native
operation. The derived patch grid must fit within 3,600 tokens after rounding;
the CLI dry-run checks this limit too. The API retains its single request slot
and creates a MoGe-2 runtime for each request. It awaits unloading before
publishing the artifact response. See the
[shared single-image geometry operation](../internals/geometry-generation-operation.md).

The multiview geometry, TripoSR, InstantMesh, and video-depth routes also share
Core operations with their CLI commands. The operations await runtime cleanup
within the API's existing admission slot. HTTP handlers retain upload cleanup,
failed-output removal, and artifact retention. See
[shared vision generation operations](../internals/vision-generation-operations.md).

`POST /v1/vision/geometry/multiview` accepts:

- `image` / `image[]`: one or more image file parts; multipart order is the
  view order
- `model`: only `vision-geometry-da3-small`
- `process_resolution`: defaults to 504
- `reference_view`: `first`, `middle`, `saddle-balanced`, or
  `saddle-similarity-range`; defaults to `saddle-balanced`
- `confidence_percentile`: 0 through 100; defaults to 40
- `max_points`: defaults to 1,000,000
- `cameras`: optional known-camera JSON, as either one uploaded JSON file or
  one inline field, not both

`POST /v1/vision/image-to-3d` accepts:

- `image`: exactly one input image file part
- `model`: only `image-3d-triposr`
- `resolution`: integer 2 through 512; defaults to 256
- `density_threshold`: defaults to 25
- `foreground_ratio`: greater than 0 and at most 1; defaults to 0.85
- `already_framed`: boolean; defaults to false
- `vertex_colors`: boolean; defaults to true

`POST /v1/vision/image-to-3d-multiview` accepts:

- `image` / `image[]`: exactly 4 or 6 non-empty view file parts
- `model`: only `image-3d-instantmesh-base`
- `resolution`: integer 2 through 256; defaults to 128
- `vertex_colors`: boolean; defaults to true
- `cameras`: optional `schemaVersion` 1 JSON with one 16-value camera per
  uploaded view

`POST /v1/vision/depth-video` accepts:

- `video`: exactly one input video file part
- `model`: `vision-depth-vda-small` (default) or `vision-depth-vda-small-metric`
- `input_size`: integer 14 through 1,008; defaults to 518
- `max_frames`: integer 1 through 2,400; defaults to 240

Uploads are capped at 100 MiB for the single-image geometry and image-to-3d
routes and 512 MiB for the multi-view and depth-video routes.

## Open WebUI companion

Choose **one** setup. Use the Docker quickstart for a local trial, the
manual bridge or Compose steps for a container you manage, or pip or uv
for a same-host client. Open WebUI is installed separately from mere.run.

### Preview the Docker quickstart

The quickstart starts the API on `127.0.0.1:8080` and publishes Open WebUI
on `127.0.0.1:3000`. Preview the steps without starting services. The plan
shows environment variable names. It omits the API key and password.

```bash
mere.run open-webui quickstart --dry-run
```

### Start the Docker quickstart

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

See the [configured models](../cli.md#mere-run-open-webui-quickstart).
Use `--pull` to install missing models. Check their
[terms](../model-sources.md#restricted-model-downloads) first and add
`--accept-model-license` only if you accept them.

Open WebUI documents [admin account creation on a fresh installation](https://docs.openwebui.com/reference/env-configuration/#webui_admin_email).
The CLI uses [Docker environment variables](https://docs.docker.com/reference/cli/docker/container/run/#env)
to pass credentials to the container.

### Upgrade an existing installation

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

### Run the smoke tests

For a disposable test environment, use the [manual Docker setup](#docker-bridge)
below. In the container terminal, keep `MERERUN_API_KEY` and
`MERERUN_OPEN_WEBUI_ADMIN_PASSWORD` set. Run the test from the repository
root. It sends inference requests. `scripts/smoke-open-webui.sh print-env`
prints a template with variable references and no secret values.

```bash
MERERUN_OPENWEBUI_TEXT_MODEL=text-chat-gemma4-12b \
  scripts/smoke-open-webui.sh live-smoke
```

`live-smoke` waits for Open WebUI, signs in as the admin, filters the OpenAI chat connection to the configured text and vision
chat IDs, imports per-model metadata wrappers, sends text and vision chat
through Open WebUI's own proxy, then exercises the direct mere.run API surface
and the Open WebUI model list. Use `configure`, `proxy-smoke`, `api-smoke`, and
`ui-smoke` separately when debugging one stage.

### Docker bridge

For this manual setup, set `MERERUN_API_KEY` to a private value in
both terminals. Start the API on your Mac. The
[Docker Desktop host name](https://docs.docker.com/desktop/features/networking/networking-how-tos/)
lets the container contact the host.

```bash
mere.run api serve \
  --engine text-chat-gemma4 \
  --model text-chat-gemma4-12b \
  --host 127.0.0.1 \
  --port 8080
```

Leave the API running. In the other terminal, export
`MERERUN_OPEN_WEBUI_ADMIN_PASSWORD` too. This example uses a fresh volume
and [publishes the UI on loopback](https://docs.docker.com/engine/network/port-publishing/).
Sign in as `admin@example.com`.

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

The environment variables in the Docker command preconfigure Open WebUI on a
fresh data volume.
Run `scripts/smoke-open-webui.sh configure` after the container is healthy to
set Open WebUI's OpenAI connection `model_ids` filter and import per-model
capability wrappers. That keeps image, embedding, TTS, and STT sidecars out of
the chat selector while still using them in their own settings. You can also set
the same values in the admin UI:

- Base URL: `http://host.docker.internal:8080/v1`
- API key: the value of `MERERUN_API_KEY`
- Chat model: an installed `text-chat-*` model from `/v1/models`
- Vision model: `vision-chat-gemma4-12b`
- RAG embedding model: `text-embed-qwen3-0.6b`
- Image generation engine/model: `openai` / `image-zimage-turbo-4bit`
- Image editing: disabled for the live smoke path with `ENABLE_IMAGE_EDIT=False`
- Image edit engine/model when enabled: `openai` / `qwen-image-edit`
- TTS engine/model: `openai` / `speech-tts-qwen3-1.7b-voicedesign`
- STT engine/model: `openai` / `speech-asr-parakeet-tdt-0.6b-v3`
- Function calling: native mode with `{"function_calling":"native"}`

### Docker Compose host path

Keep mere.run on your Mac and run Open WebUI in Docker. Set a private
`MERERUN_API_KEY` for the host process before you start it.

```bash
mere.run api serve \
  --engine text-chat-gemma4 \
  --model text-chat-gemma4-12b \
  --host 127.0.0.1 \
  --port 8080
```

Keep the API running. In a second terminal, export the same `MERERUN_API_KEY`
and `MERERUN_OPEN_WEBUI_ADMIN_PASSWORD`. Set a separate, stable `WEBUI_SECRET_KEY`. [Compose reads these values
from your shell](https://docs.docker.com/compose/how-tos/environment-variables/variable-interpolation/).
Keep them out of version control. Create `open-webui-mere-run/.env` with
the remaining settings.

```dotenv
OPEN_WEBUI_IMAGE=ghcr.io/open-webui/open-webui:main
OPEN_WEBUI_BIND=127.0.0.1
OPEN_WEBUI_URL=http://127.0.0.1:3000
MERERUN_OPENWEBUI_API_URL=http://host.docker.internal:8080/v1
MERERUN_OPENWEBUI_TEXT_MODEL=text-chat-gemma4-12b
```

Create `open-webui-mere-run/compose.yaml`:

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
      IMAGES_OPENAI_API_BASE_URL: ${MERERUN_OPENWEBUI_API_URL:-http://host.docker.internal:8080/v1}
      IMAGES_OPENAI_API_KEY: ${MERERUN_API_KEY:?Set MERERUN_API_KEY}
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

Then run:

```bash
cd open-webui-mere-run
docker compose up -d
```

Sign in as `admin@example.com`. To connect across machines, use an HTTPS
endpoint for `MERERUN_OPENWEBUI_API_URL`, such as `https://inference.example.com/v1`.
Keep
`WEBUI_AUTH=True`, keep a stable `WEBUI_SECRET_KEY`, and pin
`OPEN_WEBUI_IMAGE` to a tested release tag before treating the instance as
shared or production-like.

### Same-host pip setup

Start `mere.run api serve` on loopback in one terminal. Use another
terminal for Open WebUI and export the same `MERERUN_API_KEY` in both.
Set `MERERUN_OPEN_WEBUI_ADMIN_PASSWORD` in the second terminal and use a
fresh data directory. Sign in as `admin@example.com`.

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

For pip-based smoke configuration, use the same-host provider URL:

```bash
OPEN_WEBUI_MERERUN_API_URL=http://127.0.0.1:8080/v1 \
scripts/smoke-open-webui.sh configure
```

Use Base URL `http://127.0.0.1:8080/v1` for any admin UI edits in the pip
install. If an existing Open WebUI data directory ignores changed environment
variables, update the values in the admin UI, set `ENABLE_PERSISTENT_CONFIG=False`
for smoke, or start with a fresh data directory. Set the
`vision-chat-gemma4-12b` per-model capability `vision=true` before UI vision
upload smoke if you use the conservative global model metadata from this
example.

### Same-host uv setup

With uv installed, start `mere.run api serve` in one terminal. Use the
same API key in the second terminal, set `MERERUN_OPEN_WEBUI_ADMIN_PASSWORD`,
and sign in as `admin@example.com`.

```bash
export DATA_DIR="$HOME/.open-webui-mere-run-auth"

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
uvx --python 3.11 open-webui serve --host 127.0.0.1 --port 3000
```

Run the mere.run API on `127.0.0.1:8080` in another terminal. The explicit
Open WebUI `--port 3000` avoids colliding with the mere.run API recipe.

The CLI cookbook has the longer copy-paste recipe:

```bash
mere.run guide open-webui
```

Fair FIFO request admission is part of the runtime pool, and Gemma4,
Qwen-family, and LFM2 chat use engine-specific chunked prefill checkpoints.
Matching text prefixes reuse in-memory KV by default for all three families;
Qwen-family vision requests remain excluded, and the engine-specific prefix
variables can disable reuse for an A/B. Decode batching also engages for all
three when `--max-active-requests` is above `1`, with force-on/force-off
environment overrides. The implementations merge compatible typed cache rows
for actual batched decode calls, then split them so each request retains its own
state. Qwen-family and LFM2 full-attention rows can batch across positions with
row-offset-aware ragged KV caches; Qwen-family linear state and LFM2
short-convolution state are batched when their typed shapes are compatible.
Gemma4 full-attention rows still require matching scalar offsets. SSD KV
persistence remains later, measured work; use `cacheStats` plus
`benchmarkStats` to decide whether that experiment is worth expanding on a real
machine.

If you are working on this area, read
[CLI and runtime internals](../internals/cli-and-runtime.md) after the command source.

## Troubleshooting

Start with:

```bash
swift run mere.run status
```

- `server: down` means nothing answered the configured `/health` URL.
- `loaded models: unavailable (requires API key)` means `/health` worked but
  `/v1/models` needs `--api-key` or `MERERUN_API_KEY`.
- A wrong loaded model usually means another server is already bound to that
  host and port.

## Classify text with GLiNER2.5 Decide

After installing `text-classify-gliner25-decide`, send an authenticated JSON
request to `POST /v1/text/classifications`. The body contains the same `text`
and ordered `tasks` array as [`text classify`](./gliner25-decide.md), plus the
managed model ID:

```json
{
  "model": "text-classify-gliner25-decide",
  "text": "Please refund my order.",
  "tasks": [{"name": "intent", "labels": ["refund", "other"]}]
}
```

The endpoint uses the server's bearer authentication, JSON content-type
check, request limit, and runtime admission. The response contains the same
classification heads as the CLI.

To extract entities, relations, and structured records, send a request to
`POST /v1/text/extractions`:

```json
{
  "model": "text-classify-gliner25-decide",
  "text": "Alice Smith joined Acme in Paris.",
  "entities": [{"name": "person"}, {"name": "organization"}],
  "relations": [{"name": "works_for"}]
}
```

For either endpoint, set `long: true` to process overlapping document chunks.
To process a batch, send `model` and a `requests` array instead of top-level
`text` and schema fields. The response is an array in request order. Extraction
requests can include `classifications` for a joint schema.

## Evaluate Laya decisions

After installing a Laya model, send an authenticated JSON request to
`POST /v1/text/decisions`. This mere.run extension uses the request described in
[Laya decisions](./laya.md), with an additional top-level `model` field:

```json
{
  "model": "text-decide-laya",
  "state": "The parcel arrived on time.",
  "questions": [
    {"id": "delivered", "type": "noul", "instructions": "Did the parcel arrive?"}
  ]
}
```

The endpoint supports the three managed Laya IDs. It shares the server's bearer
authentication, content-type validation, request admission, and rate limiter.
Requests are limited to 2 MiB. Installed models appear in `/v1/models` with
`text.decisions` as their task. The response contains the same typed answers,
calibration metadata, and truncation plan as `text decide`.

One Laya checkpoint can remain resident in the sidecar pool. Requests use an
exclusive lease for that slot; idle TTL, pinning, cancellation, and memory
pressure follow the shared sidecar lifecycle.
