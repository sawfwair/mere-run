---
layout: home

hero:
  text: Run AI models on your Mac.
  tagline: Start with a short speech recording in Studio or Terminal. Phonon 31m takes about 103 MB to download.
  actions:
    - theme: brand
      text: Get started
      link: /getting-started
    - theme: alt
      text: Find two doors in a photo
      link: /showcase

features:
  - title: Generate an image
    details: Turn a prompt into a PNG and choose where to save it.
    link: /runtime/image#generate-an-image
  - title: Read a document
    details: Extract the text from a scanned page or a photo of a poster.
    link: /runtime/vision#extract-text-with-ocr
  - title: Chat about a photo
    details: Ask a question about an image and follow up in the same conversation.
    link: /runtime/text#image-input
  - title: Train an image adapter
    details: Teach a model a style with a folder of pictures and captions.
    link: /runtime/image#train-a-klein-adapter
  - title: Run a workflow
    details: Check a saved graph before you send it to another machine.
    link: /workflows#validate-and-preflight
  - title: Connect an app
    details: Start the local API server for your editor or Open WebUI.
    link: /runtime/api-server
---

## Inside the Creative Annual

Download the inputs for any of the [28 studies](https://mere.run/showcase/)
and run the commands on your Mac. [Mix a radio spot](https://mere.run/showcase/#on-the-air),
[move the records on a poster](https://mere.run/showcase/#layers), or
[follow a ticket request](https://mere.run/workflow/) from an RTF file to a hold slip.

<div class="annual-studies">
  <a href="https://mere.run/showcase/#ltx25-unified-av"><img src="/annual/vermillion.webp" width="1280" height="720" loading="lazy" alt="A red dress catches the wind on a limestone terrace."><span>Animate a photograph →</span></a>
  <a href="https://mere.run/showcase/#image-to-3d"><img src="/annual/robot.webp" width="1024" height="1024" loading="lazy" alt="Painted tin robot on a gray background."><span>Build a 3D model →</span></a>
  <a href="https://mere.run/showcase/#earth-observation-proof"><img src="/annual/fields.png" width="320" height="320" loading="lazy" alt="Circular fields in western Kansas as seen by Sentinel-2."><span>Map a patch of farmland →</span></a>
</div>

<small>Satellite image contains modified Copernicus Sentinel data (2026) from [Earth Search](https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items/S2C_14SKG_20260827_0_L2A).</small>

<style scoped>
.annual-studies {display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: clamp(18px, 3vw, 36px); margin: 24px 0 12px;}
.annual-studies img {width: 100%; height: auto; aspect-ratio: 4 / 3; object-fit: cover; margin-bottom: 10px;}
.annual-studies a:nth-child(2) img {object-fit: contain; background: #e4dfdb;}
.annual-studies a {text-decoration: none; font-size: 15px; line-height: 1.45;}
.annual-studies a:hover {text-decoration: underline;}
@media(max-width: 640px){.annual-studies {grid-template-columns: 1fr;}}
</style>

<a id="try-six-commands"></a>

## Try a small model

[Install Studio](/getting-started) on an Apple Silicon Mac with macOS 15 or
later. To stay in the app, [make a speech clip in Studio](/getting-started#make-a-speech-clip-in-studio).

If you installed the command-line interface (CLI), open Terminal. Check which
models fit your Mac and how much space the English speech model needs. These
commands don't download any weights.

```bash
mere.run model capabilities --recommended
mere.run model pull speech-tts-phonon-31m --preflight --json
```

If the check passes, download Phonon 31m. Then generate `hello.wav` in the
current folder and play it.

```bash
mere.run model pull speech-tts-phonon-31m
mere.run speech synthesize "Hello from my Mac." --model speech-tts-phonon-31m --output ./hello.wav
afplay ./hello.wav
```

You can [transcribe the clip](/getting-started#speech-transcription) to
compare what the model heard with what you typed.

These docs follow the source tree. A [packaged release](https://mere.run/releases)
can have different model IDs and options. Check `mere.run model list` and the
command's `--help` on your machine. The [model ID table](/runtime/model-management#model-id-aliases)
maps earlier spellings to the names in this guide.

<a id="the-full-command-surface"></a>

## CLI commands

Each top-level command links to its guide. For subcommands and options,
see the [CLI reference](/cli#overview).

<!-- BEGIN GENERATED: CLI TOP LEVEL -->
| Command | Purpose |
| --- | --- |
| [`mere.run guide`](/cookbooks) | Read command examples and model guides offline. |
| [`mere.run catalog`](/cli) | List commands and check which options a model supports. |
| [`mere.run image`](/runtime/image) | Generate and edit images, train adapters, and validate image models. |
| [`mere.run text`](/runtime/text) | Chat, write code, embed text, redact personal information, and classify or extract data. |
| [`mere.run speech`](/runtime/speech) | Generate speech, transcribe recordings, label speakers, and manage voice profiles. |
| [`mere.run vision`](/runtime/vision) | Find objects, read text, estimate depth, and build 3D models from images. |
| [`mere.run geo`](/runtime/geo) | Analyze satellite observations stored on this machine. |
| [`mere.run audio`](/runtime/audio) | Generate, edit, and enhance audio locally. |
| [`mere.run music`](/runtime/music) | Compose music, add accompaniment, transcribe notes, and separate tracks. |
| [`mere.run sfx`](/runtime/sfx) | Generate sound effects from a description or video. |
| [`mere.run video`](/runtime/video) | Generate, edit, and analyze video locally. |
| [`mere.run world`](/runtime/world) | Start a server that remembers where you are as you move through a generated scene. |
| [`mere.run graph`](/workflows) | Check a workflow, package its inputs, and run it locally or remotely. |
| [`mere.run executor`](/workflows#executor-profiles) | Manage the machines that run workflows locally, over SSH, or through Relay. |
| [`mere.run relay`](/workflows#direct-relay-relay-serve) | Host the Relay API on this machine. |
| [`mere.run run`](/workflows#run-directories) | Find past runs and inspect their reports and output files. |
| [`mere.run eval`](/evaluation-packs) | Compare models on the same set of evaluation cases. |
| [`mere.run model`](/runtime/model-management) | Find, download, and manage local models. |
| [`mere.run adapter`](/runtime/model-management) | Find and download verified LoRA adapters. |
| [`mere.run status`](/runtime/model-management) | Check the local server and see which models are installed or loaded. |
| [`mere.run gate`](/gate) | Run the end-to-end quality gate against installed models. |
| [`mere.run config`](/configuration) | Read or change saved settings, such as your Hugging Face token. |
| [`mere.run api`](/runtime/api-server) | Serve local models through the OpenAI-compatible API and the Messages API. |
| [`mere.run open-webui`](/runtime/api-server#open-webui-companion) | Connect Open WebUI to the local mere.run server. |
| [`mere.run plugin`](/plugins) | Discover and install official mere.run companion plugins. |
| [`mere.run setup`](/getting-started) | Set up mere.run manually, with the built-in agent, or with your own agent. |
| [`mere.run agent`](/getting-started) | Install and start the local setup agent. |
<!-- END GENERATED: CLI TOP LEVEL -->

## Choose a path

### Get it running

Choose a guide for your installation.

- [Getting started](/getting-started)
- [Troubleshoot on Mac](/troubleshooting)
- [Manage models and storage](/runtime/model-management)
- [Linux quickstart](/linux-quickstart)
- [CLI reference](/cli)
- [Read the built-in command guides offline](/cookbooks)
- [Configuration](/configuration)
- [Model sources](/model-sources)
- [Preview or import files with macOS deep links](/macos-deep-links)

### Make and analyze

The runtime guides list supported models, inputs, and output files.

- [Generate images](/runtime/image) or [separate a design into layers](/runtime/image#decompose-an-image-into-layers).
- [Chat with a local model](/getting-started#text-chat) or [write code with a model](/runtime/text#code-generation).
- [Transcribe speech](/runtime/speech), label speakers, or [detect when someone has finished speaking](/runtime/speech#classify-a-spoken-turn-with-dialog-dcn).
- [Find objects in a photo](/runtime/vision) or [trace a drawing as an editable SVG](/runtime/unlimited-svg).
- [Edit speech or restore a recording](/runtime/audio).
- [Write a song](/runtime/music) or [arrange a cover](/runtime/music#reuse-a-yue2-stage).
- [Add sound effects to a silent film](/runtime/sfx).
- [Generate a film with sound](/runtime/video#generate-synchronized-audio-and-video) or [make a video from a recording](/runtime/video#generate-video-from-source-audio).
- [Move through a generated scene](/runtime/world).
- [Analyze satellite observations](/runtime/geo).

For model-specific settings and examples, see the individual guides.

[Recursive Flint](/runtime/flint), [Nemotron 3.5 Bolt](/runtime/nemotron-bolt),
[Nemotron 3.5 Transcribe](/runtime/nemotron-transcribe),
[SOV-Omni-1-Mini](/runtime/sov-omni),
[Whistle](/runtime/whistle), [Kolibri-1](/runtime/kolibri),
[GLiNER2.5 Decide](/runtime/gliner25-decide), [Laya](/runtime/laya),
[Clef](/runtime/clef), [D1](/runtime/d1),
[PPLX Embed v2](/runtime/pplx-embed-v2), and
[EmbeddingGemma 2](/runtime/embeddinggemma2).

### Put it to work

- [Process a support ticket or search a shared archive](/business/)
- [Portable workflows, executors, and run artifacts](/workflows)
- [Model and adapter management](/runtime/model-management)
- [Local API server and Open WebUI](/runtime/api-server)
- [Official companion plugins](/plugins)
- [Open mere.run from Raycast](/raycast)
- [Test installed models with the quality gate](/gate)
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
