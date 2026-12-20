# Getting started

On an Apple Silicon Mac running macOS 15 or later, you can use Studio, the
terminal, or both. This guide walks you through generating a short speech
clip and checking the result. You'll need an internet connection for the
initial download. To use the terminal examples, choose a directory where
you can write the output files.

- [Install Studio and the CLI](#install-studio-and-the-cli) for the signed Mac build.
- [Build the package](#build-the-package) if you're working in a source checkout.
- See [iOS Studio](./ios-studio.md) for the iPhone client or the
  [Linux quickstart](./linux-quickstart.md) for a headless host.

## Install Studio and the CLI

1. Download the signed disk image from [mere.run releases](https://mere.run/releases).
2. Open the disk image, drag `MereRun.app` to **Applications**, and open the app.
3. To use the terminal examples, choose **Settings > Advanced > Install CLI**.
   Studio uses its bundled CLI even if you skip this step.
4. Open a new terminal and check which executable your shell finds.

   ```bash
   command -v mere.run
   mere.run --version
   mere.run model capabilities --recommended
   ```

If the first command returns no path, check the CLI status and installation
path in **Settings > Advanced**. If the path points to an older copy, check
`type -a mere.run` and the order of directories in your shell's `PATH`.

These docs describe the source tree. A signed build may have a different
command set or model catalog. Check `mere.run COMMAND --help` for an installed
command and `mere.run model list` for model IDs. See the
[model ID migration table](./runtime/model-management.md#model-id-aliases)
for renamed checkpoints. You can leave existing model directories in place.
See [Troubleshoot on Mac](./troubleshooting.md) for setup and download errors.

## Make a speech clip in Studio

You can try Phonon 31m, a 103 MB English speech model, entirely in Studio.
If you prefer the terminal, [pull the model with the CLI](#pull-a-model).

1. In **Models**, select **Download…** and search for `Phonon`. If the
   model is already installed, skip to step 3.
2. Select **Download** for Phonon 31m. Wait for the download to finish.
3. Choose **Voice** in the sidebar, then **Speak**. Select **Phonon 31m**
   in the model picker and leave the voice at its default.
4. Enter `Hello from my Mac.` and press **Command-Return**. Play the
   audio in the result.

Phonon uses its bundled voice. To try a voice description or a reference
recording, choose a [speech model that supports it](./runtime/speech.md#synthesize-speech).

## Pull a model

Phonon 31m synthesizes English speech. The download is about 103 MB. If
you want to use an external drive, [choose the model store](#choose-a-model-store-location)
before the first download.

1. Check the download plan. This command reports the source, support,
   disk requirements, and install state without fetching the weights.

   ```bash
   mere.run model pull speech-tts-phonon-31m --preflight --json
   ```

2. If the report says `blocked`, read its `diagnostics` and resolve the
   blockers. If the check passes, download the model and inspect the install.

   ```bash
   mere.run model pull speech-tts-phonon-31m
   mere.run model info speech-tts-phonon-31m
   ```

3. Write a WAV file to the current directory and play it with macOS.

   ```bash
   mere.run speech synthesize "Hello from my Mac." \
     --model speech-tts-phonon-31m \
     --output ./hello.wav
   afplay ./hello.wav
   ```

You can repeat the synthesis step with a different sentence and filename
without downloading the model again. To turn the recording back into text,
see [Speech transcription](#speech-transcription).

## Choose a model store location

The default macOS model store is `~/Library/Application Support/MereRun/models`.
To change the writable store for the rest of this shell session, replace
the sample path with a mounted, writable directory.

```bash
export MERERUN_MODELS_DIR="/Volumes/Models/mere-run"
mere.run model list
```

For a single command, pass the override before the command name.

```bash
mere.run --models-root /Volumes/Models/mere-run model list
```

Downloaded weights can live in a separate Hugging Face cache. Set
`MERERUN_HUB_CACHE` or pass `--cache-dir` to `model pull` to choose its
location. Keep the cache mounted when models link to it. To reuse a
read-only collection, [register a model location](./runtime/model-management.md#registered-catalog-locations).

## Check local status

Run these checks to see the server, model store, installed models, and
storage use. A stopped server is normal for local CLI generation.

```bash
mere.run status
mere.run model storage
mere.run model capabilities --all --json
```

The capability report includes models your machine can't run and the
reasons. Recommendations depend on the hardware and the installed CLI.
For an individual model, use `model pull` with `--preflight --json` before
downloading it. Some repositories require credentials, license acceptance,
or a separate conversion. See [Model sources](./model-sources.md).

## Make something

Use the installed `mere.run` command for the examples. If you built from
source, run them from the repository root with `.build/debug/mere.run` in
place of `mere.run`. Each example names its inputs and outputs.

### Image generation

Bonsai Image Binary needs at least 16 GB of unified memory and about 3.4 GB
for the download. Preview the plan first.

```bash
mere.run model pull image-bonsai-binary --preflight --json
```

If the model fits, download it and generate `mug.png`.

```bash
mere.run model pull image-bonsai-binary
mere.run image generate \
  --model image-bonsai-binary \
  --prompt "A ceramic mug in soft morning light" \
  --output ./mug.png
```

The bare `image generate` command uses a different default model. Pass
`--model` to reuse the one you installed. See [Image generation](./runtime/image.md)
for other sizes, editing, reference images, and training.

### Text chat

Gemma 4 12B 4-bit needs at least 16 GB of unified memory. To stream an
answer in the terminal, check the plan and then install the model if the
report allows it.

```bash
mere.run model pull text-chat-gemma4-12b-4bit --preflight --json
```

```bash
mere.run model pull text-chat-gemma4-12b-4bit
mere.run text chat --model text-chat-gemma4-12b-4bit --stream \
  --prompt "Explain classifier-free guidance in one paragraph."
```

See [Text models](./runtime/text.md) for smaller alternatives or
[Local API server](./runtime/api-server.md) to connect a client.

### Speech synthesis

The [first example](#pull-a-model) uses Phonon's bundled English voice.
For speaker selection, voice cloning, reusable profiles, or multilingual
speech, see the [speech guide](./runtime/speech.md).

### Speech transcription

Use the `hello.wav` file you generated earlier or supply another spoken
recording. Check the plan for the Parakeet checkpoint.

```bash
mere.run model pull speech-asr-parakeet-tdt-0.6b-v3 --preflight --json
```

If the plan succeeds, install Parakeet and print the transcript.

```bash
mere.run model pull speech-asr-parakeet-tdt-0.6b-v3
mere.run speech transcribe ./hello.wav --backend parakeet
```

### Vision inspect

To get a description of the image you generated, run the following
command. It can download the default vision model on first use.

```bash
mere.run vision inspect ./mug.png "Describe this image."
```

For other image tasks, supply your own files and follow the
[vision guide](./runtime/vision.md). It covers object grounding, face
analysis, segmentation, tracking, and 3D reconstruction.

### Vision ground

Find the mug in the [generated image](#image-generation) by giving Falcon
Perception a text query. See [object grounding](./runtime/vision.md#ground-objects-with-falcon-perception)
to export a separate mask for each detection.

```bash
mere.run model pull vision-ground-falcon-perception
mere.run vision ground ./mug.png --query "a ceramic mug"
```

### Vision segment

To mask the mug, review the [SAM 3.1 terms](./model-sources.md#restricted-model-downloads)
before accepting them. You can also [segment by point or box](./runtime/vision.md#segment-an-image-with-sam-3-1)
or [track an object in a video](./runtime/vision.md#track-objects-through-a-video).

```bash
mere.run model pull vision-segment-sam31 --accept-model-license
mere.run vision segment ./mug.png --prompt "a ceramic mug"
```

### Face analysis

For [face detection and comparison](./runtime/vision.md#analyze-faces), use
an image you have permission to process. Replace `group.jpg` with the file
path. Review the [InsightFace terms](./model-sources.md#restricted-model-downloads)
for the pretrained weights before accepting them.

```bash
mere.run model pull vision-face-buffalo-l --accept-model-license
mere.run vision face detect ./group.jpg --json
```

## Guided setup

You can use the CLI directly without setting up an agent. For guided setup,
run `mere.run setup` and choose a local Pi agent, a handoff prompt for an
existing agent, or manual instructions. Preview the local agent plan without
installing or starting anything.

```bash
mere.run setup --mode agent --dry-run
```

Check the proposed model, dependencies, and resource requirements before
using `--install` or `--start`. See [Setup choices](./runtime/model-management.md#mere-run-setup)
for model selection and hardware requirements.

## Agent commands

`mere.run agent` runs the guided setup agent directly. Its default
subcommand is `onboard`:

- `mere.run agent onboard`: summarizes this machine's model capabilities and
  prepares the optional Pi agent.
- `mere.run agent status`: inspects agent, Pi, provider, and model readiness.
- `mere.run agent install-pi`: installs the most recent published Pi
  coding-agent release.
- `mere.run agent start`: starts Pi against a local mere.run setup-agent API
  server.

First, review the agent plan and the recommended model's terms. Run the
following commands only if you accept the terms and want to download the
model and start Pi.

```bash
mere.run agent onboard --pull-recommended --accept-model-license
mere.run agent start
```

`agent onboard` also accepts `--install-pi`, `--configure-pi`, `--model`,
`--host`, and `--port`, which configure the Pi provider extension. By default,
`agent start` downloads a missing managed model and installs Pi. To refuse
both, pass `--no-bootstrap`. Other `start` options include `--model`,
`--prompt`, `--inline`, `--skip-server`, `--allow-unsupported`, and
`--pi-path`.

To start Pi with Inkling 2 Mini on an Apple Silicon Mac with at least 32 GB
of unified memory, select it by managed model ID.

```bash
mere.run agent start --model vision-chat-inkling-2-mini
```

## Build the package

### Prerequisites

Use an Apple Silicon Mac with macOS 15 or later, Xcode with Swift 6.1 or
later and the Metal toolchain, Python 3, and a
[Git LFS checkout](./configuration.md#magenta-assets-in-source-checkouts).
The validation scripts also use SwiftLint and ripgrep. From the repository
root, install those tools and run the Mac checks.

```bash
brew install swiftlint ripgrep
./scripts/check.sh
.build/debug/mere.run --help
```

The check script prepares the pinned MLX sources, selects Xcode's Metal
toolchain, builds the package, and runs tests and CLI checks. For a
[development build](./development-workflow.md) with a configured toolchain,
you can build just the CLI.

```bash
python3 scripts/prepare_mlx.py
swift build --product mere.run
.build/debug/mere.run model capabilities --recommended
```

For the [first download](#pull-a-model) and other terminal examples, use
`.build/debug/mere.run` to run this checkout even if a packaged CLI is
already on `PATH`.

### What you are building

The Swift package provides the CLI, the optional Studio executable, and
[reusable libraries](./repository-tour.md#swiftpm-products). Building from
source doesn't install a terminal command system-wide.

## Launch the macOS Studio

Open the installed app from **Applications**, or build the app bundle
from a checkout.

```bash
app_path="$(./scripts/build_mere_run_app.sh debug)"
open "$app_path"
```

Choose a task in the sidebar. Use the composer to start a run and the
Library to inspect saved results. Press **Option-Command-C** to see the
command for a generation in Command View. Open **Window > Command Console** to run a CLI
command in Studio. **Settings > Advanced** shows the CLI path and lets
you install the optional `use-mere-run` skill.

For signed builds, use **MereRun > Check for Updates…** to check for an
update. The app and its bundled CLI update together. Check the terminal
installation separately if your shell still uses an older executable.

## Build Linux package artifacts

The [Linux quickstart](./linux-quickstart.md) describes headless CLI
dependencies, packaging, and hardware validation limits.

## Validate your local environment

For contributor checks and optional smoke tests with installed models,
see the [testing guide](./testing.md). To inspect a local installation,
run `mere.run status --json`.

## Understand the command tree

The CLI generates this table. For command paths and common options, use
the [CLI reference](./cli.md). For options in your build, run
`mere.run image generate --help` or substitute the command you need.

<!-- BEGIN GENERATED: CLI TOP LEVEL -->
| Command | Purpose |
| --- | --- |
| [`mere.run guide`](/cookbooks) | Read offline mere.run command cookbooks. |
| [`mere.run catalog`](/cli) | Inspect the machine-readable command capability contract. |
| [`mere.run image`](/runtime/image) | Generate and validate image models. |
| [`mere.run text`](/runtime/text) | Run local chat, code, embedding, anonymization, classification, and decision workflows. |
| [`mere.run speech`](/runtime/speech) | Synthesize, transcribe, diarize, converse, and manage voice profiles. |
| [`mere.run vision`](/runtime/vision) | Analyze visual media, extract text, and convert raster images to SVG. |
| [`mere.run geo`](/runtime/geo) | Run native geospatial inference models on local Earth-observation data. |
| [`mere.run audio`](/runtime/audio) | Generate, edit, and enhance audio locally. |
| [`mere.run music`](/runtime/music) | Generate, accompany, analyze, transcribe, and separate music locally. |
| [`mere.run sfx`](/runtime/sfx) | Generate sound effects locally. |
| [`mere.run video`](/runtime/video) | Generate and understand video with native Swift/MLX pipelines. |
| [`mere.run world`](/runtime/world) | Run persistent local conditioned-video world sessions. |
| [`mere.run graph`](/workflows) | Validate, materialize, run, and submit portable workflow graphs. |
| [`mere.run executor`](/workflows#executor-profiles) | Manage local, SSH, and relay workflow executors. |
| [`mere.run relay`](/workflows#direct-relay-relay-serve) | Host the relay API surface directly on this machine. |
| [`mere.run run`](/workflows#run-directories) | Inspect durable mere.run workflow reports and run directories. |
| [`mere.run eval`](/evaluation-packs) | Run reproducible evaluations from external, content-addressed packs. |
| [`mere.run model`](/runtime/model-management) | List, pull, locate, remove, inspect, optimize, and clean up models. |
| [`mere.run adapter`](/runtime/model-management) | List and pull verified LoRA adapters. |
| [`mere.run status`](/runtime/model-management) | Show local server, loaded model, and installed model status. |
| [`mere.run gate`](/gate) | Run the end-to-end quality gate against installed models. |
| [`mere.run config`](/configuration) | Get and set persisted mere.run configuration (e.g. Hugging Face token). |
| [`mere.run api`](/runtime/api-server) | Serve local models through API surfaces. |
| [`mere.run open-webui`](/runtime/api-server#open-webui-companion) | Start the optional Open WebUI companion against a local mere.run API. |
| [`mere.run plugin`](/plugins) | Discover and install official mere.run companion plugins. |
| [`mere.run setup`](/getting-started) | Choose a guided, BYOA, or manual mere.run setup path. |
| [`mere.run agent`](/getting-started) | Install and start the optional guided local setup agent. |
<!-- END GENERATED: CLI TOP LEVEL -->

## What to read next

- [Offline cookbooks](./cookbooks.md) explain commands and models without a network connection.
- [Configuration](./configuration.md) covers paths, settings, and runtime options.
- [Workflow graphs](./workflows.md) connect commands into repeatable jobs.
- [Repository tour](./repository-tour.md) maps products to source modules.
