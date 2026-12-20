---
layout: home

hero:
  name: mere.run
  text: Run AI models on your Mac
  tagline: Chat, generate media, and analyze files in Studio or the terminal. Use the same local models from your apps and scripts.
  actions:
    - theme: brand
      text: Install and run
      link: /getting-started
    - theme: alt
      text: Choose a workflow
      link: /#choose-a-path

features:
  - icon: 01 / CREATE
    title: Create media
    details: Generate and edit images, compose music, synthesize speech, and produce video or 3D assets.
    link: /runtime/image
  - icon: 02 / UNDERSTAND
    title: Analyze files
    details: Ask questions about images, extract text and fields, track objects, and transcribe recordings.
    link: /runtime/vision
  - icon: 03 / AUTOMATE
    title: Automate a workflow
    details: Connect commands in a graph. Run it locally or send a job to a configured SSH or relay executor.
    link: /workflows
  - icon: 04 / SERVE
    title: Connect an app
    details: Serve chat, embeddings, images, speech, and transcription through a local OpenAI-compatible API.
    link: /runtime/api-server
---

<a id="try-six-commands"></a>

## Try a small model

[Install Studio](/getting-started) on an Apple Silicon Mac. You can
[make a speech clip in Studio](/getting-started#make-a-speech-clip-in-studio)
or use the terminal. If you installed the CLI, check your Mac's recommendations
and preview a 103 MB English speech model without downloading it.

```bash
mere.run model capabilities --recommended
mere.run model pull speech-tts-phonon-31m --preflight --json
```

If the check succeeds, download Phonon once. The second command writes
`hello.wav` to your working directory.

```bash
mere.run model pull speech-tts-phonon-31m
mere.run speech synthesize "Hello from my Mac." --model speech-tts-phonon-31m --output ./hello.wav
```

You can [generate an image](/getting-started#image-generation),
[chat with a local model](/getting-started#text-chat), or
[transcribe the clip](/getting-started#speech-transcription) next.

These docs follow the source tree. A [packaged release](https://mere.run/releases)
can have different model IDs and options. Check `mere.run model list` and the
command's `--help` on your machine. The [model ID table](/runtime/model-management#model-id-aliases)
maps earlier spellings to the names in this guide.

## The full command surface

The CLI generates this list. Each command links to its guide.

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

## Choose a path

### Get it running

Install the CLI, pull a first model, and generate a first result.

- [Getting started](/getting-started)
- [Troubleshoot on Mac](/troubleshooting)
- [Manage models and storage](/runtime/model-management)
- [Linux quickstart](/linux-quickstart)
- [CLI reference](/cli)
- [Offline cookbooks](/cookbooks): `mere.run guide` works without a network
- [Configuration](/configuration)
- [Model sources](/model-sources)
- [macOS deep links](/macos-deep-links): preview or import local artifacts from
  launchers, automations, agents, and other apps

### Make and analyze

Each runtime page lists what the family produces, which model to pull, and the
options that change the output.

- [Image generation](/runtime/image) covers text-to-image, editing,
  [layer extraction](/runtime/image#decompose-an-image-into-layers), and LoRA training.
- [Text](/runtime/text): chat, code, embeddings, tool use, PII redaction,
  classification, extraction, and typed decisions
- [Speech](/runtime/speech) covers synthesis, voice cloning, transcription,
  speaker diarization, [turn decisions](/runtime/speech#classify-a-spoken-turn-with-dialog-dcn),
  and spoken conversations.
- [Vision and 3D](/runtime/vision) covers captioning, segmentation, tracking,
  depth, [editable SVGs](/runtime/unlimited-svg), 3D objects, and OCR.
- [Audio generation and restoration](/runtime/audio) covers speech editing,
  audio generation, bandwidth extension, and super-resolution.
- [Music](/runtime/music) covers song generation, [scores and covers](/runtime/music#reuse-a-yue2-stage),
  stem separation, live accompaniment, MIDI control, and transcription.
- [Sound effects](/runtime/sfx): Foley from text or from a silent video
- [Video](/runtime/video): clips with synchronized audio, and subject animation
- [Persistent worlds](/runtime/world): persistent conditioned-video world
  sessions
- [Geospatial inference](/runtime/geo): flood and fire scores and
  Earth-observation embeddings

These model families also have their own pages:
[Recursive Flint](/runtime/flint), [Nemotron 3.5 Bolt](/runtime/nemotron-bolt),
[Nemotron 3.5 Transcribe](/runtime/nemotron-transcribe),
[SOV-Omni-1-Mini](/runtime/sov-omni),
[Whistle](/runtime/whistle), [Kolibri-1](/runtime/kolibri),
[GLiNER2.5 Decide](/runtime/gliner25-decide), [Laya](/runtime/laya),
[Clef](/runtime/clef), [D1](/runtime/d1),
[PPLX Embed v2](/runtime/pplx-embed-v2), and
[EmbeddingGemma 2](/runtime/embeddinggemma2).

### Put it to work

- [Business use cases](/business/): start with a support ticket or a shared
  archive
- [Portable workflows, executors, and run artifacts](/workflows)
- [Model and adapter management](/runtime/model-management)
- [Local API server and Open WebUI](/runtime/api-server)
- [Official companion plugins](/plugins)
- [Raycast example integration](/raycast): a launcher client for the macOS
  deep-link routes
- [Quality gate](/gate): end-to-end checks against installed models
- [Benchmarking](/benchmarking)

### Work on the code

- [Use the Swift package in a Mac project](/repository-tour#use-the-swift-package-in-a-mac-project)
- [Repository tour](/repository-tour)
- [Development workflow](/development-workflow)
- [Testing guide](/testing)
- [Documentation style](/documentation-style)
- [Documentation style audit](/documentation-style-audit)
- [Architecture reading map](/architecture)
- [CLI and runtime internals](/internals/cli-and-runtime)
