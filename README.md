<p align="center">
  <a href="https://mere.run"><img src="https://mere.run/showcase/banner.png" alt="mere.run. Create anything locally." /></a>
</p>

<p align="center">
  <a href="https://mere.run">mere.run</a> ·
  <a href="https://docs.mere.run/">Documentation</a> ·
  <a href="docs/cli.md#overview">Command reference</a> ·
  <a href="https://mere.run/releases">Downloads</a> ·
  <a href="https://relay.mere.run">Relay and nodes</a> ·
  <a href="https://plugins.mere.run">Plugins</a>
</p>

# mere.run

Run AI models on your Mac with the `mere.run` command-line interface (CLI)
or Studio. Chat with a local model, generate and edit media, transcribe
recordings, or run an OpenAI-compatible API. Both interfaces share your
models and run history.

Start with an Apple Silicon Mac running macOS 15 or later. See
[other clients and remote execution](#apps-and-execution-across-machines)
for iPhone, SSH, and relay workflows, or [Linux packages](#install-on-linux)
for headless hosts.

[Install on macOS](#install-on-macos) · [Try a small model](#start-here) ·
[Choose a workflow](#what-you-can-do) · [Troubleshoot](./docs/troubleshooting.md) ·
[Build from source](#build-from-source)

<p align="center">
  <img src="docs/media/demo-inline.gif" alt="Terminal demonstration of local chat, image, speech, music, video, 3D, API serving, and workflow commands." />
</p>

The demonstration shows a local terminal session on an M4 Max. The workflows
include chat, image generation, grounding, 3D reconstruction, sound, speech,
video, API serving, and a workflow graph.

## Start here

[Download the Mac disk image](https://mere.run/releases), move
`MereRun.app` to **Applications**, and open it. You can
[make a speech clip in Studio](./docs/getting-started.md#make-a-speech-clip-in-studio)
without installing a terminal command.

For the terminal examples, choose **Settings > Advanced > Install CLI** in
Studio and open a new terminal. If you have a source checkout, follow the
[build instructions](#build-from-source).

Check what your installation supports before you download weights.

```bash
mere.run --version
mere.run model capabilities --recommended
mere.run guide --list
```

### Generate a short speech clip

Phonon 31m synthesizes English speech. The download is about 103 MB.
Run the following check to see the source, disk requirements, and any
blockers without downloading the model.

```bash
mere.run model pull speech-tts-phonon-31m --preflight --json
```

If the report says `blocked`, follow its diagnostics first. Otherwise,
install the model and write `hello.wav` in your working directory.

```bash
mere.run model pull speech-tts-phonon-31m
mere.run speech synthesize "Hello from my Mac." --model speech-tts-phonon-31m --output ./hello.wav
afplay ./hello.wav
```

### Generate an image

Bonsai Image Binary downloads about 3.4 GB and needs at least 16 GB of
unified memory. Check the plan before installing it.

```bash
mere.run model pull image-bonsai-binary --preflight --json
```

If the model fits, generate `mug.png` with the same model ID.

```bash
mere.run model pull image-bonsai-binary
mere.run image generate \
  --model image-bonsai-binary \
  --prompt "A ceramic mug in soft morning light" \
  --output ./mug.png
```

For guided setup, run `mere.run setup`. For other workflows, see the
[command reference](./docs/cli.md#overview) and [model sources and licenses](./docs/model-sources.md).
This README follows the source tree. For a packaged build, check
`mere.run image generate --help` and `mere.run model capabilities --all --json`
for the flags and model IDs it accepts. Previously published IDs remain
[aliases](./docs/runtime/model-management.md#model-id-aliases) in newer builds.

## What you can do

Choose a task to find the required models, inputs, and limits. The
[model catalog](./docs/model-sources.md) lists checkpoints and their sources.

| Task | Commands to start with | What you can do |
| --- | --- | --- |
| [Chat and code](./docs/runtime/text.md) | `text chat`, `text code`, `agent` | Stream responses, call tools, use structured output, and connect a coding agent. |
| [Multimodal chat](./docs/runtime/text.md) | `text chat`, `vision caption`, `vision inspect` | Ask about images with [LFM3-VL and DFlash2](./docs/runtime/text.md#lfm3-with-dflash2), [Muse Glimmer](./docs/runtime/text.md#muse-glimmer), or [NemoChonk](./docs/runtime/text.md#nemochonk-nano-preview). Ask spoken questions with [SOV-Omni](./docs/runtime/sov-omni.md). |
| [Retrieval](./docs/runtime/embeddinggemma2.md) | `text embed`, `vision embed` | Embed text, images, audio, and video. Use [PPLX Embed](./docs/runtime/pplx-embed-v2.md) for token or contextual chunk vectors. |
| [Classification and extraction](./docs/runtime/gliner25-decide.md) | `text classify`, `text extract`, `text anonymize` | Classify text, redact personal information, or extract fields from images and PDFs with [Clairic](./docs/runtime/clairic.md). |
| [Decisions](./docs/runtime/text.md) | `text decide`, `speech decide` | Score choices with [Laya](./docs/runtime/laya.md), [D1](./docs/runtime/d1.md), [Nemotron Decision](./docs/runtime/nemotron-decision.md), [Clef](./docs/runtime/clef.md), or a [speech model](./docs/runtime/speech.md). |
| [Images](./docs/runtime/image.md) | `image generate`, `image upscale`, `image decompose` | Generate and edit images, upscale them, or split a design into [transparent layers](./docs/runtime/image.md#decompose-an-image-into-layers). |
| [Video](./docs/runtime/video.md) | `video generate`, `video session`, `video animate` | Generate synchronized audio and video, use keyframes or media references, and animate a subject. |
| [Worlds](./docs/runtime/world.md) | `video cosmos3`, `world serve` | Run persistent DreamX or Cosmos3 sessions and export captures. See [model setup](./docs/runtime/world.md#install-the-models). |
| [Music](./docs/runtime/music.md) | `music generate`, `music ace`, `music yue2`, `music accompany` | Compose songs, render scores, perform live accompaniment, and transcribe mixes to MIDI. |
| [Audio](./docs/runtime/audio.md) | `audio enhance`, `audio edit`, `audio generate`, `music separate` | Restore speech, generate audio, or [separate a recording into stems](./docs/runtime/music.md#source-separation-and-restoration). |
| [Sound effects](./docs/runtime/sfx.md) | `sfx generate`, `sfx video generate`, `sfx clap`, `sfx ae` | Generate sounds from text or silent video, score similarity, and encode or decode audio. |
| [Speech](./docs/runtime/speech.md) | `speech synthesize`, `speech transcribe`, `speech diarize`, `speech listen` | Create speech, save voice profiles, transcribe recordings or microphone input, and identify speaker turns. |
| [Spoken interaction](./docs/runtime/speech.md) | `speech converse`, `speech realtime`, `speech route` | Run full-duplex conversations, detect turns, and route recorded dialogue between models. |
| [Vision](./docs/runtime/vision.md) | `vision ground`, `vision segment`, `vision track`, `vision ocr`, `vision vectorize` | Locate and track objects, estimate pose and optical flow, extract text, and convert raster images to SVG. |
| [Depth and 3D](./docs/runtime/vision.md) | `vision depth`, `vision geometry`, `image reconstruct-3d`, `vision image-to-3d-flito` | Estimate depth, reconstruct meshes, or produce [FLiTo Gaussian splats](./docs/runtime/vision.md#flito-object-splats) for permitted research uses. |
| [Geospatial inference](./docs/runtime/geo.md) | `geo flood`, `geo fire`, `geo tessera`, `geo olmoearth` | Score flood and fire classes or embed Earth observation data. |
| [Training and adapters](./docs/cli.md) | `image train-lora`, `text train-lora`, `music train-adapter`, `adapter` | Train small low-rank adaptation (LoRA) adapters and reuse them with compatible checkpoints. |
| [Evaluation](./docs/evaluation-packs.md) | `eval pack validate`, `eval run`, `eval promote`, `model benchmark`, `gate` | Run evaluation packs, measure performance, and check installed models. |
| [API serving](./docs/runtime/api-server.md) | `api serve`, `open-webui quickstart`, `model runtime`, `status` | Serve local models, connect clients, and control model residency. |
| [Portable workflows](./docs/workflows.md) | `graph`, `executor`, `relay`, `run` | Execute a graph locally or remotely, monitor a run, and retrieve verified artifacts. |
| [Plugins](./docs/plugins.md) | `plugin list`, `plugin info`, `plugin doctor` | Discover companion workflows and check their dependencies. |

Geospatial commands accept prepared tensors. Your workflow remains responsible
for raster acquisition, reprojection, tiling, georeferencing, and evidence
review. Some checkpoints require the documented conversion step before native
inference. Predictions remain candidates for review.

Use `vision watch` with a local MIRAGE Qwen3.5 checkpoint to watch a video and
receive timestamped replies when events happen. [MIRAGE setup and examples](./docs/runtime/vision.md#mirage-video-understanding)

The `vision track-live` command records a camera clip before tracking it. It
doesn't run live frame-by-frame inference. Evaluation pack validation and
promotion receipts verify the declared pack and report checks. They don't
establish general model quality or operational approval.

For generated examples, see the [showcase](https://mere.run/#showcase).
Runtime support doesn't grant permission to use or redistribute a checkpoint.
Review the [model sources and licenses](./docs/model-sources.md) for those terms.

## Example workflows

These examples use the installed CLI. From a source checkout, replace
`mere.run` with `swift run mere.run`. Supply your own input files, such as
`reference.png`. Model pulls download weights, and generation commands write
the named outputs.

### Chat locally

To download the Gemma model and stream a response:

1. Install the model:

   ```bash
   mere.run model pull text-chat-gemma4-12b-4bit
   ```

2. Send a prompt:

   ```bash
   mere.run text chat \
     --model text-chat-gemma4-12b-4bit \
     --stream \
     --prompt "Explain unified memory for local inference."
   ```

The response appears in the terminal. To connect an agent, run
`mere.run agent onboard`. For Pi installation, other agent clients, and tool
permissions, see the [agent guide](./docs/getting-started.md#agent-commands).
To try speculative decoding with 4-bit Qwen3.8 and the Pi LoRA, see the
[DFlash 2 configuration](./docs/configuration.md#mererun_q35_dflash2_lora).

### Edit an image with SenseNova U1.5

Place an input image named `reference.png` in your working directory, then
follow these steps:

1. Install the model:

   ```bash
   mere.run model pull image-sensenova-u1-5-8b-mot
   ```

2. Generate an edited image named `sensenova-edit.png`:

   ```bash
   mere.run image generate \
     --model image-sensenova-u1-5-8b-mot \
     --input ./reference.png \
     --prompt "Turn this reference into a cinematic rainy-night scene" \
     --output ./sensenova-edit.png
   ```

For multiple references, structured prompts, Krea and Klein LoRA training, and
3D reconstruction, see the [image guide](./docs/runtime/image.md).

### Generate a song with ACE Music

Use `music ace` with a local ACE Music V1 Flash checkpoint for experimental
native song generation. [ACE Music](https://acemusic.ai) · [Checkpoint setup](./docs/runtime/music.md#ace-music-v1-flash).

### Compose a song with MiniMax Music 3

This workflow uses a chat model to plan the song and a music model to generate
the audio. First, install Gemma as described in [Chat locally](#chat-locally).
Review the music model's terms and memory requirements before downloading it.

1. Install MiniMax Music 3 after accepting its terms:

   ```bash
   mere.run model pull music-minimax-music3 --accept-license-terms
   ```

2. Compose and generate `song.wav`:

   ```bash
   mere.run music generate \
     "slow-burn dream pop about leaving a familiar city and finding home" \
     --model music-minimax-music3 \
     --compose \
     --composer-model text-chat-gemma4-12b-4bit \
     --require-composer-installed \
     --duration 180 \
     --lyrics-preflight strict \
     --performance-mode q8-lm \
     --sampling-tier fast \
     --output ./song.wav
   ```

The command also saves composition metadata. The
`--require-composer-installed` option prevents an implicit composer download,
and `--lyrics-preflight strict` enables strict lyric-duration checks.
The `q8-lm` mode quantizes the global language model and keeps the
residual-depth decoder in BF16.

For supplied lyrics, ACE-Step covers, stem separation, MIDI transcription, and
realtime performance, see the [music guide](./docs/runtime/music.md).

### Generate synchronized video and audio

Review the LTX model's terms and memory requirements before downloading it.
Then follow these steps:

1. Install the complete distilled bundle after accepting its terms:

   ```bash
   mere.run model pull video-ltx25-distilled-bf16 --accept-license-terms
   ```

2. Generate an MP4 file with video and audio:

   ```bash
   mere.run video generate \
     "a small red robot walks across a wooden table, tiny mechanical footsteps" \
     --model video-ltx25-distilled-bf16 \
     --quality final \
     --output-mode audio-video \
     --fps 24 \
     --output ./robot.mp4
   ```

The bundle uses BF16 weights for the video pipeline and a Q4 text encoder.
For the checksum-pinned MiniMax-H3 LightX2V 8-step workflow, MiniMax-H3
references, long-form generation, the full LTX pipeline, source audio, and
SCAIL subject animation, see the [video guide](./docs/runtime/video.md).

### Serve the local API

Install Gemma as described in [Chat locally](#chat-locally) before starting the
server. The following procedure uses a loopback address, which accepts
connections from the serving machine:

1. Inspect the serving plan without starting the server:

   ```bash
   mere.run api serve \
     --engine text-chat-gemma4 \
     --model text-chat-gemma4-12b-4bit \
     --preflight --json
   ```

2. Start the server:

   ```bash
   mere.run api serve \
     --engine text-chat-gemma4 \
     --model text-chat-gemma4-12b-4bit
   ```

3. In another terminal, send a chat request:

   ```bash
   curl http://127.0.0.1:8080/v1/chat/completions \
     -H 'Content-Type: application/json' \
     --data '{
       "model": "text-chat-gemma4-12b-4bit",
       "messages": [{
         "role": "user",
         "content": "Explain local inference in one sentence."
       }]
     }'
   ```

The server returns a JSON response containing the model's answer. To stop the
server, press <kbd>Control+C</kbd> in its terminal.

Use `GET /v1/models` to discover capabilities, tool support, input types,
and limits. The [route table](./docs/runtime/api-server.md#http-routes)
covers embeddings, image generation and editing, video, speech, and vision.
For Claude Code and other Messages clients, see the
[Messages API guide](./docs/runtime/messages-api.md). For authentication, model residency, and batching, see the
[API guide](./docs/runtime/api-server.md). For a chat interface, see the
[Open WebUI setup guide](./docs/runtime/api-server.md#open-webui-companion).

## Apps and execution across machines

Choose an interface based on where you want to create and run work:

| Surface | Execution location | Main functions |
| --- | --- | --- |
| [macOS Studio](./apps/macos/README.md) | The local CLI or configured executors | Media creation, training, a local artifact library, run inspection, model management, API serving, and agents. Command previews and logs remain available. |
| [iOS Studio](./docs/ios-studio.md) | A paired machine, a relay fleet, or selected iPhones | Job submission, progress monitoring, verified artifact downloads, Live Activities, and experimental local image and chat inference. |
| [Graph Studio](./docs/graph/studio.md) | A configured executor | Visual authoring for portable workflows. |
| [Relay and executors](./docs/workflows.md) | Local, SSH, relay fleet, or direct machine | Execution of the same job bundle across supported hosts. Credentials and machine-specific settings stay outside the bundle. |

Local iPhone models depend on device memory. Check inference and app
lifecycle on a physical device. Graph v2 uses `schema_version: 1` workflow
files. See [Graph Studio](./docs/graph/studio.md) for the format and runtime
versions.

The separate [Relay and Node project](https://relay.mere.run) manages fleet
hosts. [Official plugins](https://plugins.mere.run) add companion workflows and
typed graph providers outside the inference process. To inspect an available
plugin without installing it, run:

```bash
mere.run plugin list
mere.run plugin info mere-vfx-tools
```

Relay and Node source lives in `sawfwair/relay-mere-run`. Plugin contracts and
source live in [mere-run-plugins](https://github.com/sawfwair/mere-run-plugins).

### When mere.run uses the network

For local inference, your Mac runs the model. Model pulls fetch weights from
their publishers. Some commands fetch missing assets on first use. The live
plugin catalog and Pi installation also need a connection. Check the network
access of any plugins, tools, or clients you enable.

Remote execution sends a job and its inputs to the machine or fleet you select.
Review the [workflow bundle](./docs/workflows.md) before submitting a job.

## Model storage

The default macOS model store is
`~/Library/Application Support/MereRun/models`. To select a different writable
store, set `MERERUN_MODELS_DIR` or pass `--models-root`. For example, this command
lists models in a store on an external volume:

```bash
mere.run --models-root /Volumes/Models/mere-run model list
```

To register models already organized as `MODEL_ROOT/MODEL_ID`, add their root
with `model location add`. This example uses `/Volumes/Models` as `MODEL_ROOT`:

```bash
mere.run model location add /Volumes/Models
mere.run model location list
```

The registration adds a read-only search root. Model pulls continue to write
to the primary store. An explicit store override doesn't include registered
roots.

To inspect disk usage and preview cache cleanup without deleting files, run:

```bash
mere.run model storage
mere.run model gc
```

The `model gc` command only prints a plan unless you pass `--force`. The
`model remove` command reclaims backing files only when no other model link
uses them. Its `--keep-cache` option retains those files.

Model pulls use a separate Hugging Face snapshot cache. To choose its location,
set `MERERUN_HUB_CACHE` or pass `--cache-dir` to `model pull`. Keep an external
cache volume connected while using models that link to its files.
Existing [model IDs](./docs/runtime/model-management.md#model-id-aliases)
continue to work as aliases. You can leave installed models in place.
For resolution order and cache details, see
[model management](./docs/runtime/model-management.md) and
[configuration](./docs/configuration.md).

## Automation and command discovery

For agents, scripts, and other clients, inspect the capability metadata and
command guides:

```bash
mere.run catalog --json
mere.run catalog resolve --json -- video generate "a wave" --model video-ltx25-full-bf16
mere.run guide video generate
mere.run video --help
```

For commands with model-specific routing, `catalog resolve` reports the
selected family, model, warnings, and violations without loading weights.
Use it to check a command before starting a run. A violation stops the
command. A warning can mean the selected model ignores an option.

On commands that support preflight, `--preflight --json` reports a plan before
loading a model or writing output. The `--progress-json` option provides
structured progress on supported commands. Check the command's help for
available options.

Portable workflows preserve immutable plans, checksums, events, and run
directories. To inspect or retrieve work, use `run list`, `run inspect`,
`run watch`, and `run fetch`.

## Releases

For version-specific features, fixes, and qualification results, see the
[project changelog](./CHANGELOG.md). The
[GitHub releases page](https://github.com/sawfwair/mere-run/releases) lists the
artifacts available for each release. A release can contain just the macOS
disk image and its update and checksum files. Run `mere.run --version` and
check the command's `--help` before following instructions from a newer checkout.

## Install or build

Choose the installation instructions for your platform. For workflows that
use FFmpeg, make `ffmpeg` and `ffprobe` available on `PATH`.
The `MERERUN_FFMPEG` and `MERERUN_FFPROBE` variables accept absolute paths to
those executables.

### Install on macOS

Use an Apple Silicon Mac with macOS 15 or later:

1. Download the signed disk image from the
   [release downloads](https://mere.run/releases).
2. Open the disk image.
3. Drag `MereRun.app` to the **Applications** folder.
4. In Studio, choose **Settings > Advanced > Install CLI** to add `mere.run` to your terminal.
   You can also install the `use-mere-run` skill there.

Studio uses its bundled CLI even if you skip the terminal installation.
**Install CLI** copies the runtime into Application Support and links the
command. Open a new terminal and run `command -v mere.run` to check which
copy your shell finds.

For a terminal-only installation, mount the disk image. If it includes the
standalone installer, run it from the mounted volume. Adjust the volume
name if Finder shows a different one.

```bash
/Volumes/mere.run/.mere-run/install.sh
```

The installer places the CLI and its runtime assets in `/usr/local/bin`. It
uses `sudo` only if the destination requires it. For app integrations, see the
[preview and Library import deep links](./docs/macos-deep-links.md) and the
[Raycast integration](./docs/raycast.md).

### Install on Linux

Linux packages contain the headless CLI and runtime assets, not macOS Studio.
When a release includes Linux artifacts, they're CUDA tarballs and Debian
packages for x86_64 and arm64. Not every release includes them, so check the
assets on the [GitHub releases page](https://github.com/sawfwair/mere-run/releases).
Hosted CPU tests and release-hardware checks don't establish every model's
compatibility on every Linux host.

For dependencies, CUDA setup, packaging, and validation limits, see the
[Linux quickstart](./docs/linux-quickstart.md).

### Build from source

The package uses Swift tools 6.1 and declares macOS 15 and iOS 18 platforms.
For development on Apple Silicon macOS, install Xcode with the Metal toolchain,
select it with `xcode-select`, and use a [Git LFS-enabled checkout](./docs/configuration.md#magenta-assets-in-source-checkouts)
to include the bundled Magenta Metal libraries.

1. Install the validation tools:

   ```bash
   brew install swiftlint ripgrep
   ```

2. From the repository root, build the package:

   ```bash
   python3 scripts/prepare_mlx.py
   swift build
   ```

   The preparation step verifies the pinned MLX checkout and applies the audited
   M5 affine-Q8 host-dispatch patch. It leaves shader sources unchanged.
   See [MLX host patches](./docs/internals/mlx-host-patches.md) for provenance
   and regression checks. The main check script and app build also prepare MLX.

3. Run the tests:

   ```bash
   swift test
   ```

4. Inspect the CLI:

   ```bash
   swift run mere.run --help
   ```

To build and open the optional macOS app, run:

```bash
app_path="$(./scripts/build_mere_run_app.sh debug)"
open "$app_path"
```

Studio prefers a compatible installed model when its default is unavailable.
The ghost button in the header turns on private mode for chats and media tasks.
Private prompts and history stay out of the saved Library. Temporary results
are removed after their jobs stop when you switch capability or quit; choose
**Keep** in the **Private** menu to save selected work. If Studio can't confirm
that a private process stopped during quit, it preserves that workspace for
cleanup at the next launch after the owning app process exits.

Before opening a pull request, run `./scripts/check.sh`. To add runtime smoke
tests, set `MERERUN_RUN_E2E=core` or `MERERUN_RUN_E2E=installed`.
Installed-model checks require the relevant assets and hardware.

To build the documentation, use Node.js 20 or later and the pnpm version
pinned in `package.json`:

```bash
pnpm install --frozen-lockfile
bash ./scripts/check-docs-examples.sh
pnpm docs:build
```

For contribution requirements and platform-specific work, see
[contributing](./CONTRIBUTING.md), [testing](./docs/testing.md), and the
[iOS build instructions](./apps/ios/README.md).

## Security defaults

The default configuration requires explicit opt-in for higher-risk behavior:

- `mere.run api serve` binds to loopback by default. Other addresses require
  `MERERUN_API_KEY` or `--api-key`. Configure authentication and rate limits
  before exposing the server. Use the environment variable to keep the key
  out of process arguments for `api serve`.
- The [Open WebUI quickstart](./docs/runtime/api-server.md#open-webui-companion)
  binds both services to loopback by default. Set
  `MERERUN_OPEN_WEBUI_ADMIN_PASSWORD` for sign-in. A new local pair gets a
  random API key unless you supply one. Reusing a service or choosing a
  non-loopback API address requires `MERERUN_API_KEY` or `--api-key`.
  The preview shows variable names and omits credential values.
- Chat tools require interactive approval unless non-shell tools are explicitly
  approved for automatic execution. Shell execution is off by default and still
  requires interactive approval when enabled. File writes stay in the tool
  sandbox unless absolute paths are explicitly permitted.
- The server operator controls API LoRA selection. Requests can't supply
  adapter paths. Remote model and adapter downloads reject plaintext HTTP
  except for loopback and local development.
- Model licenses are separate from the runtime license. Before passing
  `--accept-license-terms` or its alias `--accept-model-license`, review the
  model's terms. Some models restrict commercial use or particular applications.
- External evaluation scorers require `--allow-external-scorer`. Before
  authorizing a scorer executable, validate its pack and review the dry-run plan.

For the complete policies, see the [security policy](./SECURITY.md) and the
[API guide](./docs/runtime/api-server.md).

## Repository and documentation

To use mere.run from Swift, [build a small Mac client](./docs/repository-tour.md#use-the-swift-package-in-a-mac-project)
that checks model IDs and chat families without loading weights. See the
[SwiftPM products](./docs/repository-tour.md#swiftpm-products) for library
dependencies and [source layout](./docs/internals/source-layout.md) for
target responsibilities.

| Path | Responsibility |
| --- | --- |
| `Sources/MereRunCLI` | Public `mere.run` command tree and local API server |
| `Sources/MereRunCore` | Runtime orchestration over the runtime libraries, model resolution, manifests, and training |
| `Sources/MereRunGemmaModel`, `Sources/MereRunQwenModel`, `Sources/MereRunLTXModel`, and the other `*Model` targets | Per-family model computation, over the shared `MereRunTensor`, `MereRunDecode`, and `MereRunKVCache` |
| `Sources/MereRunModelIDs`, `Sources/MereRunModelKit`, `Sources/MereRunExecution`, `Sources/MereRunAdmission`, `Sources/MereRunResidency` | Model identity and storage metadata, durable run records, inference admission, and runtime residency |
| `Sources/AudioCore`, `Sources/AudioCodecs`, `Sources/AudioSTT`, `Sources/AudioTTS`, `Sources/MediaIO` | Audio and media primitives, codecs, speech runtimes, and media input and output |
| `Sources/MereRunContract` | Typed command capability contract shared by the CLI and Studio |
| `Sources/MereRunEvaluation` | External evaluation-pack schemas, hashing, and validation |
| `Sources/MereRunRelayKit` | Portable relay client, executor profiles, workflow contracts, and bundle materialization |
| `apps/macos`, `apps/ios` | Open-source Apple apps and tests |
| `Tests`, `scripts` | Tests, quality checks, and packaging tools |
| `docs` | VitePress documentation and runtime guides |
| `vendor` | Bundled runtime artifacts with provenance in [third-party notices](./THIRD_PARTY_NOTICES.md) |

For an introduction to the repository, start with the
[documentation hub](./docs/README.md), [repository tour](./docs/repository-tour.md),
or [architecture map](./docs/architecture.md). For model-specific instructions,
use the offline cookbooks packaged in `mere.run guide`.

## Acknowledgments

These Python MLX projects informed model loading, inference, media generation,
and command design in the Swift runtime.

- [mlx-lm](https://github.com/ml-explore/mlx-lm) for chat and code inference.
- [mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm) for image captioning,
  text recognition, and visual inspection.
- [mlx-audio](https://github.com/Neywa-Labs/mlx-audio) for speech synthesis,
  recognition, codecs, and voice profiles.
- [mflux](https://github.com/mflux-community/mflux) for Z-Image and FLUX
  model loading, sampling, and image decoding.

For attribution and license terms for bundled third-party runtime artifacts,
see [third-party notices](./THIRD_PARTY_NOTICES.md).
