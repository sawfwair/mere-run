# Changelog

All notable changes to this public repository will be documented in this file.

The format is based on Keep a Changelog.

## Unreleased

### Changed

- Choose **mere.run → Credits** on Mac for project links, typefaces and
  bundled third-party notices. The ACE Music link moved from About to
  Credits and remains on the music screen.

## 1.1.0 - 2026-12-24

### Added

- Run [LFM3-1.7B and LFM3-VL-2B with DFlash2](./docs/runtime/text.md#lfm3-with-dflash2)
  through `text chat` or `api serve --engine text-chat-lfm3`. Each explicit
  model pull includes the matching drafter and requires license acceptance.
  Use `--stats` to check draft verification and vocabulary selection.
- Compare [tool calls](./docs/benchmarking.md#tool-calls) with `--thinking`,
  `--prompt-profile`, `--repetition-penalty`, and `--seed`. The default
  profile keeps the original tasks and scoring rules.
- Follow [workflow progress](./docs/workflows.md#follow-a-run) while a node
  runs. Image, video, music, sound effect, and speech nodes now append
  `node_progress` events with their stage and step count to `events.jsonl`.
- Follow LTX generation with `video generate --progress-json`, which now reports
  model loading, text encoding, each denoising step, and decoding.

### Changed

- Studio for Mac uses the same colors and display type as the docs and
  mere.run. The accent is green in place of bronze, in light and dark.

### Fixed

- The CLI inside `MereRun.app` no longer changes files in the app when it
  starts. In the 1.0.0 app and some earlier ones, each command that runs a model
  tried to replace a version file there. macOS could hold that write, which
  froze the command. If the app's Metal library is missing or wrong, the command
  now stops and asks you to reinstall the app.

## 1.0.0 - 2026-12-21

### Upgrading from 0.86.0 on Mac

- **Installed models.** Leave your model folders and manifests in place.
  All 228 previous IDs still work. The catalog keeps 204 names and maps
  24 to [new checkpoint names](https://docs.mere.run/runtime/model-management#model-id-aliases).
  Use the new names in scripts you write today. Run
  `mere.run model capabilities --all --json` to see each model’s aliases.
- **Open WebUI.** Back up your Docker volume. If you previously disabled
  sign-in, start with a fresh volume. The quickstart now listens on loopback,
  requires sign-in, and disables public registration. Set
  `MERERUN_OPEN_WEBUI_ADMIN_PASSWORD` for the admin account. The CLI can
  generate a key for a new local pair. Supply your own key to reuse a service
  or expose the API beyond loopback. See [Upgrade an existing installation](https://docs.mere.run/runtime/api-server#upgrade-an-existing-installation).
- **Swift SDK.** `ManagedModelID` (also `ModelResolver.ModelID`) is now a
  struct. Its constants and `allCases` order stay the same. Its `rawValue`
  returns the current catalog ID. [Add a default branch](https://docs.mere.run/repository-tour#matching-managed-model-ids-in-swift)
  to exhaustive switches on model IDs, manifest engines, families and
  capabilities, `TextChatFamily`, `ManagedModelValidationKind`, and
  `RuntimeServingEngine`. Keep your `NativeChatRuntime` constructors.
  Replace associated-value patterns with [typed generator access](https://docs.mere.run/repository-tour#accessing-a-native-chat-generator),
  `modelPath`, and `useStandalone`.

### Voice conversations

- Talk hands-free in **Chat → Voice Router** in Studio. Interrupt a spoken
  reply, link built-in or custom tools, and ask for confirmation before a
  tool runs. Studio can read replies aloud with a local or system voice.
- Open **Audio → Fish Realtime** or use `speech realtime` with
  [Fish Audio Realtime1-Mini](https://docs.mere.run/runtime/speech#fish-realtime1-mini).
  ATD detects when someone finishes speaking. Thinker answers questions
  directly from the recording.
- Use [Dialog-DCN](https://docs.mere.run/runtime/speech#classify-a-spoken-turn-with-dialog-dcn)
  with `speech decide --voice-turn` or Voice Router to check whether the
  speaker has finished, who they’re addressing, and their tone. The model
  runs locally with Core ML.

### Chat and decisions

- Ask [Muse Glimmer 1.5 INT4](https://docs.mere.run/runtime/text#glimmer-1-5-int4)
  about text or images. The native Swift and MLX runtime reads Meta’s packed
  weights directly. One pull installs the model and its DFlash-2 assistant.
- Run [NemoChonk Nano Preview](https://docs.mere.run/runtime/text#nemochonk-nano-preview)
  on text and images. Supported Macs use Metal by default for image prompts.
  Set `--context-size 1048576` for the full window, including images and output.
  The API server reuses matching text prefixes in memory by default.
  Set `MERERUN_NEMOCHONK_PREFIX_KV_CACHE=0` to disable reuse.
- Classify text or JSON with [Nemotron 3.5 Decision 8B](https://docs.mere.run/runtime/nemotron-decision)
  using `text decide --model text-decide-nemotron-3.5-8b-nvfp4`. Each question
  gets an independent read by default. You can share state across questions.
- [Fused benchmarks](https://docs.mere.run/benchmark-fused) use native
  profiles for NemoChonk and Glimmer. This release also fixes Python scoring.

### Creative tools

- Change the picture in an [LTX 2.5 retake](https://docs.mere.run/runtime/video#retake-a-region)
  with `video retake --preserve-audio`. Standard and HDR exports now copy
  the first audio track without re-encoding it. This fixes [#745](https://github.com/sawfwair/mere-run/issues/745).
- Split stereo music into 12 instrument stems with [DeFormer](https://docs.mere.run/runtime/music#source-separation-and-restoration).
  Run `music separate --model music-separate-deformer-m` or choose the model
  in Studio. The Swift and MLX runtime reads Meta’s checkpoints directly.
- Turn one object photo into a Gaussian splat with [FLiTo](https://docs.mere.run/runtime/vision#flito-object-splats).
  The three research-only checkpoints support PLY and SPZ v3 export,
  an optional vertex-colored GLB, and directional color in Studio.
  TRELLIS.2 now runs the final two residual blocks of its structure decoder,
  which can change the result for the same input and seed.
- Try the [Creative Annual](https://mere.run/showcase/). Explore 28 studies,
  follow a [ticket request](https://mere.run/workflow/) through a local workflow,
  or [find two doors in a photo](https://docs.mere.run/showcase) on your Mac.

## 0.86.0 - 2026-12-16

- Open **Chat → Voice Router** in macOS Studio to record a turn or attach
  audio. See the transcript, acoustic notes, and whether the compact model
  answered or passed the recording to SOV Mixed. You can play replies aloud
  and resume saved conversations.
  [Voice Router](apps/macos/README.md)
- Generate a single WAV from a DRAMA-3 script of up to 4,096 Unicode code
  points. Batch and streaming modes split long scripts at natural breaks and
  keep voice context across chunks. The default temperature is now 1.0.
  Streaming emits audio every seven frames by default.
- Set `--max-new-tokens` to give each DRAMA-3 chunk 1 to 4,096 acoustic
  frames (default 1,024). If a chunk reaches its limit, the CLI warns and
  continues with the next chunk. The affected sentence can end early.
  [DRAMA-3 guide](docs/runtime/speech.md#drama-3-on-a-36-gb-mac)
- Reduce lag while Studio streams a chat reply by updating the active turn
  and reusing model checks in the composer and sidebar.
- Try an individual model above this Mac’s recommended memory limit in
  **Settings → Models → Memory**. This experimental option is off by default.
  It applies only when memory is the sole catalog restriction. The CLI
  reports this as `blockedOnlyByMemory` in `model capabilities --all --json`.
  Runtime resource checks still apply.
  [Model capabilities](docs/runtime/model-management.md#mererun-model-capabilities)

## 0.85.0 - 2026-12-15

- Run Qwen4 35B-A3B 4-bit on native Metal by default on Apple Silicon.
  The backend supports image prompts, local LoRA adapters, concurrent serving,
  prefix caching, and contexts up to 262,144 tokens with Q8 or Q4 KV caches.
  It provisions and verifies the pinned DFlash2 draft. Set
  `MERERUN_QWEN4_NATIVE_METAL=0` to use MLX.
  [Qwen4 guide](docs/runtime/text.md#qwen4-35b-a3b)
- Open **Write** in macOS Studio to generate several Inkling 2 Mini Base
  continuations, branch from alternative words, and inspect changes made by
  Inkling's loop. The new `POST /v1/completions` endpoint supports up to eight
  continuations in one batch, streamed token alternatives, stop modes for
  natural continuations and branches, and per-pass log probabilities.
  [Write with Mini Base](docs/runtime/inkling2.md#write-with-mini-base-in-macos-studio)
- In Studio and `mere.run speech route`, carry tool proposals across
  recordings and confirm them before dispatch. Use the Gemma 4 Turbo acoustic
  projector to include sound and vocal-tone cues. Gemma 4 Turbo handles
  supported spoken edits locally and uses log probabilities to route uncertain
  replies. Regular multi-turn replies use plain text unless acoustic notes
  need structured state.
  [Recorded conversation guide](docs/runtime/sov-omni.md#route-a-recorded-conversation)
- Return token log probabilities from the native Gemma 4 chat API and fix a
  routing gradient crash when training LoRA adapters on Gemma 4 MoE checkpoints.
- Install the BF16 DreamX World 5B AR checkpoint with
  `mere.run model pull video-dreamx-world-5b-ar-mlx`. The pull reuses an
  installed Wan companion. `world serve` also accepts local directories.
  [DreamX setup](docs/runtime/world.md#install-the-models)
- Fix a DRAMA-3 decoding loop that can leave long silences after short
  opening sentences. The repetition-aware redraw excludes recent semantic
  tokens so speech can resume.

## 0.84.0 - 2026-12-12

- Continue raw text or image prompts with Inkling 2 Mini Base through the
  native CLI and local API. Packed expert prefill is faster on M5 Max.
  [Inkling 2 guide](docs/runtime/inkling2.md#complete-a-prompt-with-mini-base)
- Broaden DRAMA-3's repetition-aware sampling. Some short opening sentences can
  still produce long silences.
- Serialize MLX Metal library repairs and replace stale libraries atomically
  when multiple processes start at the same time.

## 0.83.0 - 2026-12-11

- Use LTX 2.5 for video generation by default. macOS Studio starts with
  Full and adds controls for first and last frames, timed keyframes,
  source audio, video references, and retaking a section of a clip.
  The CLI selects Distilled for plain generation and Full for final quality
  or workflows that require it. Native BF16 video generation reuses guidance
  work and uses faster Metal kernels.
  [Video guide](docs/runtime/video.md#direct-a-shot-in-macos-studio)
- Run Cloudflare Clef 2 locally with `mere.run text decide`. Choose the
  original BF16 checkpoint or the 39.7 GB mixed 4-bit MLX checkpoint to make
  structured decisions from text, JSON, images, or video frames.
  [Clef guide](docs/runtime/clef.md#choose-a-checkpoint)
- Generate music or ABC scores from a local ACE Music V1 Flash checkpoint
  with `mere.run music ace`. Play finished audio as it renders, resume a
  session, or retake part of a track.
  [ACE Music guide](docs/runtime/music.md#ace-music-v1-flash)

## 0.82.1 - 2026-12-10

- Attach images by dragging them from the macOS Studio Library onto the **Source
  image** slot in **Image > Layers**.
- Fix an output-folder error that stopped Ming Design Layer runs in Studio.
  Auto layer count also recognizes comma-separated numbered layer plans.

## 0.82.0 - 2026-12-10

- Generate images and edit from multiple references with Ideogram 4.6 Dev on
  Apple Silicon. Choose the BF16 checkpoint or the affine 8-bit MLX checkpoint.
  [Ideogram 4.6 Dev guide](docs/runtime/image.md#ideogram-46-dev)

- Decompose images into transparent layers on Apple Silicon with Ming Image 0.2
  Design Layer. In macOS Studio, open **Image > Layers** to move layers on or
  off the canvas, drag individual PNGs into other apps, and export the edited
  stack as a PNG or a layered Photoshop document. The CLI command is
  `mere.run image decompose`.

- Install native Magenta RealTime runtimes on demand with `mere.run model pull`.
  RT2 Small and Base share one runtime. Pull an existing Magenta model again
  to install its runtime and reuse its weights.

## 0.81.0 - 2026-12-09

- Generate native Magenta RealTime 3 accompaniment from an audio file or a
  live input on Apple Silicon. Mere bundles the runtime and downloads the
  model through `mere.run model pull`.

- Watch a local video at one frame per second with native MIRAGE Qwen3.5.
  `vision watch` emits a timestamped JSON line each time the model replies.
  [MIRAGE setup and examples](docs/runtime/vision.md#mirage-video-understanding)

- Match MLX-LM's Qwen4 attention scale and quantized projection layout. Refresh
  the MLX runtime and Metal library to 0.32.5 for the qualified Apple Silicon
  kernels.

- Report deterministic answer and format checks separately in fused benchmark
  results and preserve the existing strict pass rate and score. Grade declared
  answer values independently of trailing notes and Markdown.

- Match Qwen4's MLX-LM vision rotary frequency calculation when reading
  images in Mere.

- Transcribe files locally with Cohere Transcribe 2 or Transcribe 2 Nano.
  Both BF16 checkpoints support word timestamps and a clean mode that
  removes disfluencies. [Cohere transcription guide](docs/runtime/speech.md)
- Enhance images at their original size or upscale them by 2× or 4× with
  Kandinsky ImageSR 2.0. [Image upscaling command](docs/cli.md#mere-run-image-upscale)
- Try compact-first routing for recorded voice conversations with
  `speech route`. The opt-in route uses Parakeet and Gemma 4 for compact
  replies and falls back to SOV Mixed when needed.

- Convert raster images to editable SVG locally with `vision vectorize` and
  the native BF16 Unlimited-SVG checkpoint. [Unlimited-SVG guide](docs/runtime/unlimited-svg.md)

- Add native Qwen4 35B-A3B text and image inference on Apple Silicon.
  The managed 4-bit MLX checkpoint uses asynchronous target decoding.

- Use Sawfwair's Qwen4 HC8 Attention Down checkpoint for new
  `vision-chat-qwen4-35b-4bit` installs.
  [Qwen4 model source](docs/model-sources.md#qwen4-35b-a3b)

- Run MedGemma 2 E4B and 26B-A4B locally through the native Gemma 4 runtime.
  Both checkpoints accept text, images, and video. E4B also accepts audio.
  [MedGemma 2 model sources](docs/model-sources.md#medgemma-2)

- Answer spoken questions and return tool calls locally with
  `omni-chat-sov-omni-1-mini-mixed` or the original BF16
  `omni-chat-sov-omni-1-mini`. Use `text chat --audio` or send audio to
  the OpenAI-compatible chat endpoint. On Apple Silicon Macs with at least
  64 GiB of unified memory, `text chat --audio` selects the mixed checkpoint
  by default. [SOV-Omni guide](docs/runtime/sov-omni.md)

## 0.80.1 - 2026-11-29

- Ship the changes listed under 0.79.0 and 0.80.0 in the macOS app and CLI.
  The previous packaged release was 0.78.0.
- Fine-tune the Inkling 2 Mini output head with a text-only LoRA adapter.
  Speed, Official, and Q8 Head support the `unembed` target.
- Warn about likely `MERERUN_*` typos and invalid values. Inspect recognized
  overrides with `mere.run status --json` or `/runtime/status`.
- Restore Swift 6.4 builds with the default SwiftPM backend by removing
  references to debug symbols absent from the vendored llama.xcframework.

## 0.80.0 - 2026-11-29

- **Breaking Swift SDK change.** Clients using desktop modality APIs must add and import the
  corresponding library product. See the [migration guide](docs/repository-tour.md#migrating-desktop-swift-clients)
  for the six products. To use the default image executor, including Cosmos3-Super,
  import both `MereRunCore` and `MereRunVideo`.

- Read every `MERERUN_*` on/off switch the same way. `1`, `true`, `yes`, and
  `on` now turn any switch on, and `0`, `false`, `no`, and `off` turn it off,
  ignoring case and surrounding spaces. Before, many switches honored only
  `1`, and four (`MERERUN_Q35_PRISM_METAL`, `MERERUN_Q38_TUNED_DEFAULTS`,
  `MERERUN_INKLING2_PACKED_EXPERTS`, and `MERERUN_Q38_INCREMENTAL_PROGRESS`)
  stayed on when set to `false`. A value outside that list now keeps the
  switch's default instead of turning it on or off, and `MERERUN_LORA_DEBUG`
  needs an on value rather than any value.

## 0.79.0 - 2026-11-27

- Generate images on Apple Silicon with Nemotron Labs Image 30B-A3B. Pull the recommended mixed Q6
  checkpoint with `mere.run model pull image-nemotron-labs-30b-a3b-q6 --accept-model-license`.
  The native raster generator also supports the original checkpoint and local Q4 exports.
- Accept several images in one message for Inkling 2 in `api serve`. Each
  image after the first becomes its own message, so a Pi agent that calls
  several screenshot tools in one turn no longer gets a 400 error.
- Map `reasoning_effort: "none"` to Inkling 2's effort level 0 in `api serve`.
  It previously left the effort unset, so Inkling 2 reasoned at its default
  of 0.9.
- Extend Inkling 2 Mini Speed's compiled DSpark verifier to 131,072 tokens
  on M5 Max with 128 GiB of unified memory, including the generation budget.
  A matched 106,200-token prompt decoded at 65 tokens a second with the
  compiled verifier and 23 with the dynamic verifier.
- Reuse Inkling 2 prompt prefixes past images in `api serve`. A cached prefix
  matches only a prompt with the same image pixels, and the vision features of
  the 16 most recent images are kept, so an agent that looks at screenshots no
  longer re-reads everything after its first image on each turn.
- Use 256-token prefill chunks for Inkling 2 Mini prompts up to 131,072 tokens
  on M5 Max, instead of up to 32,768. A cold 45,800-token prompt now reads at
  about 450 tokens a second instead of about 170, a 105,000-token prompt at
  about 310, and peak memory doesn't rise. `MERERUN_INKLING2_PREFILL_CHUNK` overrides the chunk size, from 8
  through 512.
- Resample an Inkling 2 reply that ends a tool-using turn with neither text
  nor a tool call. Inkling 2 sometimes stops right after its reasoning, and an
  agent such as Pi reads that as the end of its task. Sampled requests with
  tools retry up to twice; `MERERUN_INKLING2_EMPTY_REPLY_RETRIES` sets 0
  through 5.

## 0.78.0 - 2026-11-26

- Reuse matching prompt prefixes for Inkling 2 in `api serve`. On a cache hit,
  the next turn prefills only the tokens after the cached prefix.
  `/runtime/status` reports cache hits and reused tokens. To disable reuse,
  set `MERERUN_INKLING2_PREFIX_KV_CACHE=0`.
- Group packed Inkling 2 Mini expert matmuls during fresh prefill on M5 Max.
  Prompts from 1,025 through 32,768 tokens use 256-token chunks.

## 0.77.0 - 2026-11-25

- Add `text-chat-bonsai-2-5-27b-2bit`, Prism ML's Ternary Bonsai 2.5 27B
  checkpoint for native MLX text and vision chat. The model uses its published
  sampling defaults and supports tool calls, reasoning effort, and an opt-in
  MTP v2 draft head for eligible text requests.
- Try experimental full-depth LoopCD-Hidden guidance for Inkling 2 Mini with
  `MERERUN_INKLING2_LOOPCD_STRENGTH=0.25`. Guidance is off by default.

- Transcribe the microphone in Studio's Haru conversation workspace with
  Parakeet 0.6B v3 (MLX). The live transcript shows your speech and Haru's
  replies, and Studio saves both with the conversation.
- Expand the [For Business guides](docs/business/index.md) with setup and
  verification steps for companion plugin workflows, including cited web
  research, shared archives, document review, and media handoffs. Simplify
  the selected-link highlight in the documentation sidebar.

## 0.76.0 - 2026-11-23

- Use Inkling 2 Mini Speed by default for `vision-chat-inkling-2-mini`. A single
  download includes quantized attention and output projections and the native
  DSpark draft assets. Select `vision-chat-inkling-2-mini-q8-head` for Q8 Head or
  `vision-chat-inkling-2-mini-official` for the original checkpoint.

- Run eligible Inkling 2 Mini Speed requests with native packed affine
  projections, split Metal attention, fused expert operations, and a compiled
  DSpark verifier. Speed uses three draft proposals per round and compiles
  verification for contexts up to 16,384 tokens; longer requests use the
  dynamic verifier. Existing Mini installs can pull the default model again
  to get Speed. The Q8 Head and original checkpoints remain selectable.
- Restore cached models when macOS Studio launches. Rebuild missing managed
  model directories from validated cache artifacts, preserve model-location
  bindings, and expose the same recovery through `model list --restore-cache`.

## 0.75.0 - 2026-11-21

- Add the managed `vision-chat-inkling-2-mini-q8-head` checkpoint. One
  `mere.run model pull vision-chat-inkling-2-mini-q8-head` installs the
  18.45 GiB snapshot, including the original expert and vision weights,
  tokenizer assets, and official DSpark weights.
- Load a prepacked MLX affine Q8 output head shared by the target and DSpark.
  Precomputed draft projections let the snapshot omit the original BF16
  output head. The original Mini checkpoint retains BF16 target verification.
  The checkpoint exporter verifies upstream weight hashes and checks saved
  projection logits against the in-memory Q8 projections.

## 0.74.1 - 2026-11-21

- Pass the running Core executable to companion plugins launched by
  `mere.run plugin run`, `plugin doctor`, or install setup. Restore catalog
  installation guidance when a plugin is missing.

## 0.74.0 - 2026-11-21

- Add a Haru conversation workspace under Studio's Chat section. Start a live
  microphone conversation or respond to an audio file, choose a character card
  and voice reference, follow the live transcript, and replay saved replies.
  End a conversation through the running job so cleanup and saved results stay
  coordinated when navigating between tasks.

- Lease reusable MLX request streams throughout FLUX.2 Klein generation and
  editing. Keep execution, cache cleanup, and cancellation on the leased stream
  and release it when the request finishes.

- Run Inkling 2 Mini text and image chat in Swift/MLX. Install the original
  mixed NVFP4/MXFP8 checkpoint with `mere.run model pull vision-chat-inkling-2-mini`.
  The decoder shares weights across three passes through its middle layers
  and keeps separate attention and convolution state for each pass. On macOS,
  Mini uses resident packed experts and fused short convolutions on Metal.
- Use the bundled Inkling 2 Mini DSpark draft by default for eligible sampled
  requests with resident Metal experts. Mini defaults to temperature `1` and
  unrestricted sampling. Set `MERERUN_INKLING2_DSPARK=0` to disable drafting.

- Serve Cosmos3-Super 4-Step through `image generate` and the image API.
  `image-cosmos3-super-t2i-4step` previously ran only as
  `video cosmos3 --mode text-to-image`, so `image generate` failed with
  "Missing mererun_model.json" for a model the inventory listed as an installed
  image model. Both commands now run the same runtime. The checkpoint keeps its
  fixed four steps and CFG 1 and accepts text prompts only. A folder registered
  with `model location bind` runs without a manifest.

- Add bounded schema-constrained Messages output and strict custom tools for
  switchable-thinking Qwen and Gemma adapters. Extend native Glimmer with
  channel-aware constrained JSON and typed tools while preserving adaptive
  reasoning. Publish the supported schema subset and reject unsupported
  combinations before generation. Constrained requests use final-target decoding;
  [Glimmer Q8 qualification](docs/benchmarks/glimmer-constrained-messages-2026-11-20.md)
  records known-answer and throughput checks and six independently verified fresh
  desktop trials. Preserve literal ATEM examples in user answers and exact
  incremental UTF-8 during native constrained sampling.
- Use a JSON envelope for strict Glimmer tool calls to preserve nested strings
  without mixing JSON and XML escaping. Retain native reasoning channels and
  validate complete turns before publishing calls. Preserve literal entity text
  in ordinary ATEM parameters, support nullable strict parameters, and version
  the strict-tool cache identity. Publish the
  [tool-string qualification](docs/benchmarks/glimmer-tool-strings-2026-11-20.md)
  separately from the earlier failure record.
- Render PDF pages, including image-only scans, for the native Glimmer Messages
  adapter on macOS. Preserve page order, document metadata, and image token
  counting with explicit rendering limits.

- Add opt-in DFlash 2 for the 4-bit Qwen3.8 27B model with a LoRA, including
  Pi tool calls. This mode reuses matching prompt prefixes by default when the
  server prefix cache is enabled and the request uses default KV storage.

## 0.73.1 - 2026-11-21

- Show the signed Mac install method in the CLI and Studio, retain pipx as an
  explicit source option, and support removing managed plugin packages from
  the Plugins view or with `mere.run plugin uninstall`.

## 0.73.0 - 2026-11-19

- Let unattended macOS test gates reopen synthetic run records while the
  screen is locked, using an explicit Debug-only file-protection policy.
  Release builds retain the existing protection for users' run records.

- Add native Haru-4B speech-to-speech inference. Use `speech converse` to
  replay an audio file or start a live macOS conversation. The command accepts
  a character card and voice reference and can save the reply as a WAV file.

- Add native SOV-Transcribe-1 file transcription with the original BF16
  checkpoint, language and vocabulary instructions, optional DFlash decoding,
  and opt-in packed Q8 experts. Add a portable Q8 bundle that loads without
  the original BF16 decoder or a conversion cache. Portable and cached Q8
  tensors and outputs match in the recorded tests; Q8 can differ from BF16.
  Broad multilingual accuracy and memory capacity limits remain unqualified.

- Add native Clairic and Clairic Flash BF16 extraction through `text extract`
  for text, images, and PDF pages on macOS. Return typed fields, confidence,
  null probabilities, and source spans; support explicitly printed dates and
  times with `source_only`. Both checkpoints passed the recorded text, image,
  and PDF cases. Learned computation, duration, estimation, forecasting, and
  inferred date/time heads remain unsupported; broader upstream parity is
  unmeasured.

- Register the pinned Qwen3.8-27B Pi LoRA adapter for native BF16 and MLX Q4
  models through `agent start`, `api serve`, and `text chat`. The cataloged
  adapter defaults to thinking off. A live Pi coding smoke passed with Q4;
  BF16 coverage is limited to projection and catalog tests.

- Enable native sampled-tree decoding for eligible single-request Qwen3.8
  27B Q4 xhigh text generation on the qualified M5 DFlash2 path. Preserve the
  request's sampling parameters and stream reasoning separately. A requested
  16,384-token output budget reserves 2,048 tokens for the answer transition
  and generation when it fits in context. Set `MERERUN_Q38_SAMPLED_TREE=0`
  to use the previous sampler, or `MERERUN_Q38_THINKING_TOKEN_LIMIT=0` to
  disable the transition independently. Qualification covers the recorded
  prompts and seeds; a separate writing prompt still failed.

- Clarify operation, engine, backend, and model selection throughout Studio.
  Offer operation and model alternatives when recovering from a missing model,
  filter incompatible choices, and preserve compatible models and local paths
  when switching operations. Bind OCR model selection to its backend and hide
  model menus for commands without a model argument.

- Add local checkpoint folder selection to macOS Chat and Server. Check that
  the Chat folder is available before sending, retain saved selections, and
  pass the chosen path to the selected CLI runtime. Keep these folder choices
  outside the managed model catalog.

- Add a native Swift/MLX reference runtime for Inkling 2 Small text and image
  chat, reasoning, and tools through `vision-chat-inkling-2-small` and the
  `text-chat-inkling2` API engine. Read original NVFP4/MXFP8 expert weights
  from disk with BF16 activations. Numerical fixtures and checkpoint headers
  are validated; full-checkpoint quality, memory fit, and throughput remain
  unqualified.

## 0.72.0 - 2026-11-11

- Restore M5 affine-Q8 matrix acceleration through an audited patch to the
  pinned MLX host dispatcher. Source preparation validates both revisions and
  exact file hashes; shader provenance still rejects other tracked edits.
  Add Metal regressions for tile boundaries, H3 projection widths, large
  dimensions, broadcast batches, and gathered experts. Batch H3-Image decode
  tiles with the original FP32 VAE and tune native Q8 attention scheduling on
  the qualified M5 architecture. Benchmark receipts record head/query limits
  and tile batch size.

- Add native MiniMax-H3-Image generation and editing with up to 16 references
  through `image-minimax-h3`. Load the pinned original BF16 checkpoint, fixed
  six-step PDD heads, and image VAE with Swift and MLX. Real 2K and 4K camera
  generations on a 128 GiB M5 Max took 213 and 499 seconds, with peak process
  footprints of 67.35 and 72.12 GiB. Qualification corrected the data-ward
  Euler update and bounded large GPU operations to avoid a 4K timeout.
  Independent fixtures cover the transformer, upstream scheduler, and image
  decoder. Reference editing and broader quality remain unqualified.

- Add standalone native Q8/group-64 H3-Image export with exact six-step AdaLN
  tables, strict sharded loading, and source identity. The qualified checkpoint
  occupies 52.04 GB; the original stays intact. Match upstream BF16 rotary
  precision and add cold/warm image benchmarks with optional resident BF16
  compute and attention batching controls. See the Q8 qualification report for
  measured speed, memory, and quality tradeoffs.

- Speed up Nemotron 3 Nano Omni prefill by grouping each MoE layer's routes by
  expert and running one dense BF16 matmul per used expert, in place of
  copying routed expert matrices per token in four-token batches. Raise the
  prefill chunk from 128 to 1,024 tokens. On an M5 Max with 128 GiB, an
  18,239-token prompt from a 128-frame video prefilled in 19 and 23 seconds in
  two runs and 83 seconds in a third that stalled mid-prefill, against 749
  seconds before. A 4,552-token prompt measured back to back took 22 seconds
  against 176. Greedy output was identical for the text, audio, and video
  prompts tested. An image prompt diverged at a decode step whose top two
  logits were one BF16 step apart, because the grouped matmul rounds
  differently from the gather path. One-token decode is unchanged.

## 0.71.0 - 2026-11-09

- Retain bounded Glimmer text and image prefix KV with draft context, keyed by
  prepared tokens and covered image identity. Reuse earlier text across later
  screenshot changes, and cache image features separately without inflating
  protocol cache accounting.

- Match Glimmer's image projection and decoder to the checkpoint's floating
  dtype, retaining float32 position calculations. Keep speculative decoding
  available when cache markers cannot produce a reusable prefix.
- Configure Claude Code to omit effort for adapters without effort control,
  preserving adaptive thinking and explicit API capability errors.
- Process native Glimmer image prompts in cancellable prefill chunks, preserving
  ordered image embeddings and captured layer states.
- Preserve cache breakpoints during context edits and deferred-tool loading,
  including markers inside tool-error content. Preserve streamed text and
  reasoning when continuing local tool search, and report each clearing once.
- Add an opt-in native Messages qualification harness for prepared counts,
  caching, deferred search, documents, and signed reasoning replay.

- Add native Messages routes, adapter capability discovery, exact prompt counting,
  local tool search and context editing, and preview-first Claude Code
  connection settings. See the Messages API guide for adapter limits and the
  separate model qualification status.
- Guide Qwen's native tool-parameter encoding immediately before generation,
  preserving strict validation. Ornith passes repeated coding and accessibility
  tasks; qualification applies only to the recorded cases.

- Use DFlash 2 speculative decoding and tiled M5 kernels by default for eligible
  Qwen3.8-27B Q4 text requests on M5 Macs with at least 64 GiB of memory and the
  installed draft. Preserve the requested sampling settings. The managed model
  download includes the pinned draft, adding about 3.85 GB; refresh older installs
  with `mere.run model pull vision-chat-q38-27b-4bit --force`. Set
  `MERERUN_Q35_DFLASH2=0` to opt out.
- Add sampling controls to Qwen speculation benchmarks and publish throughput
  reports, including the measured slowdown for non-thinking prose.

- Qualify bounded native YuE2 and SheetSage2 checkpoint paths on an M5 Max.
  Fix companion-model installation validation, fresh-stage containment, and
  offline export of managed license-directory links;
  bound checkpoint-hashing buffers and reclaim unused long-context MLX buffers.
  Add reproducible numerical, stage, and local API qualification tools and
  document the measured results and planning limit.
  Match the upstream instrumental helper's planner-only section tags.

- Add native YuE2 instrumental score conversion, reusable generation stages,
  decoder-only replay with standard or benchmark VAE weights, offline export,
  per-request JSONL batches, and a queued local job API. Add resident and
  phase-based memory modes and reusable acoustic attention storage.
- Add experimental native SheetSage2/MERT2 transcription and recording covers,
  with separate license-gated model installation and independent CPU numerical
  fixtures. Bounded released-checkpoint transcription is qualified separately;
  broader recording accuracy and long-song quality remain unqualified.

## 0.70.0 - 2026-11-06

- Wait for Studio's running processes and output streams to stop before
  completing shutdown or deleting a private workspace. Keep ownership of chat
  turns, recordings, server restarts, and diagnostic writes until they finish,
  and reject results from operations that have been canceled or replaced.
- Preserve interrupted model downloads for retry. On iOS, prevent stale model
  progress, runtime warmups, pairing results, and Relay snapshots from replacing
  newer state; cancel remote chat jobs when their turns are abandoned.
- Finish live transcription only after pending native decoding has settled.
  Coordinate repeated finish and cancellation requests so canceled decoding
  cannot publish a late transcript.
- Studio's **Runs** page can sign out of a Relay executor and remove its
  profile. Removing a profile also removes its saved credential.
- Reorganize Studio's tasks. **Vision** ▸ **Document** runs `vision ocr` with
  every backend, including Unlimited-OCR-2 for multi-page documents, and
  **Vision** ▸ **Read** keeps Inspect and Caption; a saved Read draft that chose
  OCR opens on Inspect. New tasks cover commands that only the Command Console
  reached: **Video** ▸ **Edit** (Retake and Dub-It), **Video** ▸ **Cosmos**
  (Cosmos3), **Voice** ▸ **Edit** (`audio edit`), and **Server** ▸ **World**
  (`world serve`). **Sound** ▸ **Latents** replaces Condition, Encode, and
  Decode with one task that has three variants. Depth and Geometry move from
  Vision to **3D**. Audio ▸ Separate is removed; use **Music** ▸ **Separate**.
  Renamed tasks: Who Spoke is Speakers, Embeddings is Embed, Decisions is
  Decide, Subjects is Animate, and the Server tasks are API, Music, and Vision.
- Studio's UI text follows the Google developer documentation style guide:
  sentence case inside the window, with title case kept for the menu bar,
  alert buttons, and window titles; **Download** instead of Pull for getting a
  model; errors that start with "Couldn't" and give the reason as a second
  sentence; present tense; US spelling ("Canceled"); and no ampersands.
  Empty-state titles drop idioms and closing periods, so the task tooltips
  built from them read as plain descriptions.
- Studio menus and shortcuts: Show Inspector moves to ⌥⌘I so ⌘E stays Use
  Selection for Find; Go ▸ Next Task (⇧⌘]) and Previous Task (⇧⌘[) cycle the
  current section's tasks; ⌘↩ and ⌘. are bound once, in the Run menu, which now
  starts Training and creates a voice on those pages. File ▸ New Chat works from
  any task. View items read Show or Hide like the sidebar item, Window ▸ Studio
  always brings the Studio window forward, and Help links to the mere.run
  website.
- Studio Settings: Menu bar and startup moves to General, which also gains
  **Automatically check for updates**; the CLI path and working directory move
  to Advanced and models root to Models; Delete reports asks first.
- Studio task segments show a tooltip, the sidebar follows the system sidebar
  size, and icon-only buttons and menus carry accessibility labels.
- Add `vision image-to-3d-idol` to the capability catalog as
  `vision.image-to-3d-idol`, so `mere.run catalog --json` lists it and shells
  can build its command line. Studio offers it as the **IDOL Gaussian splats**
  engine in **3D** ▸ **From image**. Pick the IDOL, DINOv3, and FLUX.2 VAE
  checkpoint folders in the inspector; the composer shows no model chip because
  IDOL has no managed model. The result card shows `object.ply` and the
  Gaussian count from `manifest.json`.
- Studio draws Gaussian splats. An IDOL result card shows `object.ply` in a
  Metal splat viewer instead of a Quick Look tile, which drew the PLY as
  uncolored points. The viewer starts from the input camera; drag to orbit,
  pinch to zoom, and double-click to reset. Studio detects a splat by its PLY
  header, so meshes and point clouds still open in Quick Look.
- Show more of each Studio prompt task's options in the inspector: BPM, key,
  time signature, vocal language, and guidance for Music; language and
  temperature for Speak; task, Parakeet provider, beam size, and keyword bias
  for Transcribe; LTX LoRAs and prompt enhancement for Video; negative prompt
  and CFG for Sound; and box overlays and multiple masks for Segment and Track.
- Attach audio and video to a Studio Chat turn for omni models such as Nemotron
  3 Nano Omni, the same way you attach an image. The composer offers only the
  kinds the selected model reads, routes dropped and pasted files by type, and
  explains when the model can't read an attachment before the turn runs. Each
  turn shows its files, and Retry, Edit, and Branch keep them.
- Draw Studio Earth results as maps. Flood and Fire show the class mask over
  the input bundle's natural color, with an opacity slider, each class's share
  of the tile, and a tile stepper. TESSERA and OlmoEarth show their embeddings
  as false color from the first three principal components. **Map** is now the
  first result view for the four Earth tasks; **Tensor** and **JSON** remain.

## 0.69.1 - 2026-11-04

- Make the Studio private-mode ghost button respond across its full button area.
- Use the CLI's model-specific sampling defaults throughout Studio instead of
  sending generic step counts and guidance values. Label untouched controls as
  **Model default**, keep explicit overrides and saved preferences, and preserve
  the settings recorded in Library commands.

- Seed Linux and iOS CI caches from successful main builds and report cache
  reuse and job timings. Keep cached Linux native libraries and Swift interop
  builds on a portable CPU baseline across runners.

## 0.69.0 - 2026-11-02

- Add Studio private mode for chats and media tasks. The ghost button keeps
  prompts, history, recordings, run records, and generated files in a temporary
  workspace. Switching capability, leaving private mode, or quitting cancels
  private work and removes its files. Choose **Keep** to save selected results
  and their referenced temporary inputs. User-owned inputs remain untouched.
  Private mode controls Studio-owned storage; it doesn't promise secure erasure
  or remove files written by external tools.
- Prefer a compatible installed model when a Studio task's default is
  unavailable, including when inventory arrives after startup. Preserve explicit
  model choices, existing conversations, and saved default preferences.
- Generate images from a prompt with Qwen Image Edit 2511 quality and Lightning
  models through the CLI and API without supplying a reference image. Editing
  continues to accept up to three ordered references.
- Preserve content-derived source timestamps, SwiftPM workspace state, Linux
  native build output, and compiled tests in CI caches so warm builds can reuse
  unchanged code. Keep macOS build-cache writes restricted to main and continue
  regenerating MLX Metal libraries for each run.

## 0.68.0 - 2026-10-31

- Load Gemma 4 BF16 experts through floating-point matrix multiplication. Remove
  unused quantized scale placeholders during full-precision loading to prevent
  the `gather_qmm` scale-type failure. Preserve NVFP4 expert loading.

- Add native Unlimited-OCR-2 document OCR through `vision ocr --backend unlimited`,
  with pinned BF16 checkpoint installation, ordered pages, dynamic image tiles,
  learned sparse reference attention, and the upstream serving repetition
  constraint. Include full-checkpoint Metal document tests and pinned upstream
  comparisons; see `docs/runtime/unlimited-ocr-2.md` for results and memory limits.

- Add `vision image-to-3d-idol` for native Swift/MLX object Gaussian splats,
  using explicit local IDOL, DINOv3 H+, and FLUX.2 VAE checkpoints. Export PLY,
  prepared input, camera, and hashed provenance. Native Swin-L BiRefNet removes
  opaque backgrounds; Pillow-compatible Lanczos preserves transparent input
  framing. Real-checkpoint qualification covers default sampling and numerical
  comparisons with upstream.

- Match upstream Unlimited-OCR-2 activation, scalar, rotary, positional-grid,
  letterbox centering, and prefill/decode precision boundaries. Add isolated
  tensor diagnostics and retain price, box, and layout comparisons alongside
  the Metal document tests.

- Match Pillow JPEG samples for Unlimited-OCR-2 with a private static
  libjpeg-turbo 3.2.0 decoder. Add independent RGB, chroma-subsampling,
  progressive, grayscale, and CMYK goldens, malformed-input checks, and repeated
  Metal receipt comparisons. Other image formats retain their platform decoder.

- Trace Unlimited-OCR-2's first receipt layout split with causal activation
  substitutions and identical-input BF16 projection probes. The first SAM
  convolution drift changes the coordinate; exact upstream parity remains open.

- Match upstream DASH router scalar promotion for Unlimited-OCR-2. Add exact
  PyTorch FP32 goldens and same-prefix price diagnostics. Verified receipt
  comparisons retain the remaining `9.00` versus `9.000` transcription gap.

- Bind MLX Metal provenance stamps to their compiled binaries and refresh
  same-size compatibility copies by content. Correct XCTest's library placement
  and add a real receipt comparison with the public CLI. This removes a kernel
  artifact mismatch that made CLI and XCTest OCR output differ.

- Resolve Studio's bundled Caveat wordmark font through Foundation bundles so
  flat SwiftPM and Xcode `Contents/Resources` layouts both find the font.

- Add the pinned Gemma 4 26B-A4B MLX BF16 export as a separate managed text-chat
  model, with native chat, API, and LoRA routing and its existing Gemma handbook.

- Add Cosmos3-Super 4-Step MLX INT4 to the image catalog, pinned to the published
  converted checkpoint. Validate its generation assets without requiring Edge
  reasoner files, and route it through `video cosmos3 --mode text-to-image`.

- Serve `speech-asr-nemotron-35-transcribe`, its BF16 variant, and
  `speech-asr-whistle` from `api serve` `/v1/audio/transcriptions`. These
  requests previously reached the Qwen3-ASR route and failed.

- Run Parakeet live in `speech listen --model speech-asr-parakeet`, as
  `speech transcribe --stream` does, instead of replacing it with Qwen3-ASR.

- Run Nemotron 3.5 Transcribe live in `speech listen` and
  `speech transcribe --stream`, one utterance at a time. Text arrives after a
  pause, and an utterance is cut at 30 seconds. Use the INT4 default live; BF16
  falls far behind.

- Skip partials in re-decoding live sessions, including Whistle, while audio is
  queued. Commits still decode every utterance.

- Refuse `api serve --engine text-chat-nemotron-h --model <id>` when the
  model is neither `text-chat-nemotron-35-lightning` nor a local checkpoint
  directory, instead of passing the ID through as a path.

- Extend `guide image generate --model` to every model `image generate`
  routes, including FLUX 3 Klein, FLUX.1-dev, FLUX.2-dev, and Qwen-Image 2.1,
  and `guide music separate --model` to all four RoFormer models.

- Print the command as invoked (for example `.build/release/mere.run`) in
  hints from a binary run directly from `.build`. Correct the `config` and
  `model benchmark code` help text.

- Declare the `MereRunAdmission` dependency of `MereRunCoreTests` and
  `AudioTTSTests`, so they link under the default Xcode 27 build system.

- Refresh the documentation against the v0.67.1 command tree and managed
  catalog: document about 85 commands missing from the CLI reference, add
  source entries for 57 catalog models, correct stale flags, defaults, model
  IDs, and guide invocations, and list every internals page in the sidebar.
- Add the Nemotron backend to the offline `speech transcribe` guide, and
  correct the `video session` guide, which said full LTX models were rejected.

## 0.67.1 - 2026-10-29

- Complete selected full-precision checkpoint reads on the CPU before GPU
  inference, preserving shard ownership and existing precision conversions.
  Prevent Muse Glimmer and its DFlash companion from timing out during GPU
  warm-up when checkpoint reads are still pending on external storage.

- Add native Nemotron 3.5 Transcribe 30B-A4B file transcription and speech
  translation to English through `speech transcribe --backend nemotron`.
  Load the audio encoders and hybrid Mamba/attention/MoE decoder directly in
  Swift/MLX, with speaker-aware audio encoding and corrected BF16 causal masks.
  Live ASR, timestamps, and speaker timelines are unsupported.

- Make the published routed-expert INT4 checkpoint the explicitly installed
  `speech-asr-nemotron-35-transcribe` default, with a pinned 25.09 GB download.
  Keep original BF16 as `speech-asr-nemotron-35-transcribe-bf16` and preserve
  existing BF16 installs when pulling either variant. Retain automatic backend
  preferences for Parakeet transcription and Qwen3-ASR translation.

- Support local affine 4-bit/group-64 Nemotron Transcribe expert conversion
  and packed native expert multiplication. On twelve English recordings with
  522 reference words, BF16 measured 0.38% WER and INT4 0.77% WER. On the
  46.57-second recording, median CLI time fell from 46.74 to 6.45 seconds;
  the largest observed process footprint fell from 61.74 to 21.83 GiB across
  the comparison. These M5 Max 128 GiB results do not qualify broad accuracy,
  multilingual/translation accuracy, or minimum-memory hardware.

- Update Swift Crypto to 4.5.2, Transformers to 1.3.5, Jinja to 2.5.2,
  Hummingbird to 2.26.0, Swift Log to 1.15.1, and Swift Metrics to 2.11.0,
  including their license notices. Cap Hummingbird below 2.27 and retain
  compatible logging and metrics pins to preserve Swift 6.1 support.

## 0.66.1 - 2026-10-28

- Fix wide-head NAX attention compilation in the pinned MLX JIT runtime,
  including the BF16 attention route used by LTX 2.5. Preserve the ordinary
  attention signature and quantized dispatch policy.
- Include the source README in lossless Nemotron Omni native exports so the
  standalone checkpoint passes installed-model discovery and loading.

## 0.66.0 - 2026-10-28

- Refresh the bundled DwarfStar runtime to upstream `ee7e8405232c`, including
  the Metal compressed-attention causality fix, DeepSeek V4.1 Flash engine
  support, and CUDA SSD-streamed prefill improvements. Rebuild the macOS
  executables for macOS 15 and the Apple M1 CPU baseline. The managed premier
  tier remains the pinned V4 Flash 0731 checkpoint; V4.1 requires separate
  weights and memory policy.

- Add native Recursive Flint chat and tool-history support for the original BF16
  checkpoint and published MLX INT4 export, with pinned artifact verification
  and full/sliding attention caches. Ignore hidden filesystem metadata when
  validating checkpoint shard sets, while rejecting unindexed model shards.

- Match serial MLX QMV arithmetic in small-batch affine-Q4 verification by
  promoting BF16 inputs before summing the bias correction. Restore bit-exact
  small and wide batching without changing comparison tolerances.

- Refresh the pinned MLX core to v0.32.4 and the Swift bridge through upstream
  0.32.3, preserving owned runtime patches and reusable request streams.
  Rebuild the Metal bundle and enforce the new dependency and kernel provenance.
  Keep the refreshed C-binding I/O diagnostics compatible with Ubuntu 22.04's
  C++ library.
  Scope the generation-17 NAX workaround to quantized dispatch, restoring
  upstream floating-point matmul and attention for original BF16 checkpoints.

- Add `text-chat-lfm25-24b-a2b-bf16`, a pinned native reasoning MoE install
  that loads original LiquidAI safetensors. Expose its declared 131,072-token
  context and required reasoning profile without changing existing model IDs or defaults.
  Bounded answers, tools, and the exact 127,242-token native retrieval probe
  pass on an M5 Max. Process the final LFM2 prompt token in a separate forward
  to match upstream initialization of the first generation logits.
- Correct LFM2 MoE routing, honor tokenizer `ignore_merges`, and align tool-history
  reasoning, JSON spacing, and Python scalar arguments with the upstream template.

- Add native DRAMA-3 speech synthesis, reference cloning, inline speaker and event
  tags, and causal audio streaming. `speech-tts-drama-3` downloads the pinned
  `Sawfwair/DRAMA-3-MLX-4bit` expert-only Q4 export with license, checksums, and
  qualification receipts. `model optimize --output` can also export from the
  original source checkpoint. The runtime preserves BF16 nonexpert weights and the original DAC codec.
  Batch synthesis releases the text/tower checkpoint before codec decoding;
  audio-tower masks preserve BF16 computation and temporary Metal buffers are
  cleared between acoustic frames.
  Seven bounded released-checkpoint probes pass on a 36 GiB system, including
  paragraph streaming and cancellation. Cold first audio takes 96–113 seconds;
  perceptual quality and Q4 quality loss remain unqualified.

## 0.65.0 - 2026-10-23

- Add native Phonon 31m English speech synthesis through
  `speech-tts-phonon-31m`, with the default voice, seeded sampling, 24 kHz WAV
  output, streaming, and the local `/v1/audio/speech` API. Load the pinned
  original safetensors directly in Swift/MLX. Spell out numbers, dates, units,
  and email addresses; text rewriting and voice cloning are unsupported.
  On an M3 Max, local ASR transcripts matched upstream on 20 prose cases.
  Warm synthesis measured 25–26 times real time;
  upstream CPU F32 and Q8 paths were faster on the same host.
  Fix non-finite Phonon audio on Linux CUDA by materializing attention projections.

- Add native Nemotron 3.5 Bolt 74B-A9B-24GB text and image chat through
  `vision-chat-nemotron-35-bolt-24gb`, loading the original packed IQ2_XXS,
  Q8_0, NVFP4, and BF16 weights directly. Support streamed responses, tools,
  thinking controls, stop sequences, and log probabilities. Twelve bounded
  text/image diagnostics passed on a 36 GiB M3 Max; broad quality, upstream
  parity, and long contexts remain unqualified.

- Add pinned Bonsai 2 Small 2B, 4B, and 9B vision chat packs to the native Swift/MLX runtime,
  including Hadamard-aware tied output embeddings for the 2B and 4B packs.

- Preserve Bonsai 2 checkpoint RMS scales and vision arithmetic, including
  bicubic Small-pack image preprocessing, FP16 position interpolation, Conv3d
  patch projection, and the upstream rotary-frequency formula. Add independent
  checkpoint parity evidence for all three Small packs. Use the precise Metal
  power intrinsic for vision rotary frequencies to match checkpoint rounding.

- Add experimental native Swift/MLX FLUX 3 Klein generation and ordered reference
  editing through `image-flux3-klein`, loading the pinned original BF16 package
  directly. Use 16-step flow-map sampling at CFG 1, explicit gated downloads,
  and the bundled FLUX Kommunity License notice.

- Add durable relay workflow batches with immutable child IDs and seeds, resumable
  shared-asset submission, bounded fleet admission, ordered verified results, and
  `graph batch submit`, `inspect`, `watch`, `fetch`, `cancel`, and `retry` commands.
  Each child executes its entire graph on one worker.

- Build bundled MLX shaders with Metal 3.2 and a macOS 15.0 deployment target,
  including the library link step, so Xcode 26 builds load on supported macOS 15
  systems. Validate both settings in the build and runtime provenance checks (#586).

- Restore Linux CI image pulls through the official Docker Hub registry after
  the ECR Public mirror reached its transfer limit. Prefer HTTPS Ubuntu package
  downloads while retaining mirror failover and the pinned Swift toolchain.

- Cache compiled Core ML embedding packages across processes, pack short text
  batches with bounded concurrent ANE predictions, and expose caller-owned warm
  embedding sessions. Include full runtime license notices in macOS app bundles.
- Add `text-embed-embeddinggemma2-coreml` for native Core ML text, image, audio,
  and ordered mixed embeddings on Apple Silicon macOS 15 or later, including
  macOS 26. The pinned export accepts 512 tokens and audio segments up to 10 seconds.
  An optional local conversion expands context to 8,192 tokens and audio segments
  to 30 seconds, using float32 GPU graphs for longer inputs.
  The existing MLX model and default selections remain unchanged.

## 0.64.0 - 2026-10-10

- Use portable MLX operations for packed Whistle inference on Linux, avoiding a
  call to the Metal-only custom-kernel API. Apple platforms retain packed Metal
  kernels; Linux expands projection rows and selected embedding rows on demand.
  Linux Whistle requires `MLX_USE_CUDA_GRAPHS=0` to avoid the pinned backend's
  graph-cache limit during beam decoding.

- Add native Whistle transcription with packed CQ2/CQ4 weights, cached beam search,
  keyword biasing, decoder-depth selection, estimated word timestamps, and resident
  file/PCM/microphone streaming. `speech-asr-whistle` pins the compact upstream archive;
  `--whistle-weights fp32` supports a local original-checkpoint baseline. Automatic
  routing keeps Parakeet as the default. Native numerical and live-session tests cover
  the new paths (#583); upstream A8 numerics, accuracy, memory, and latency are not claimed.

- Keep FastH3 model pulls and installed-model discovery free of MLX tensor
  evaluation, avoiding a fatal runtime error during artifact validation (#582).
  Preserve pinned cache checksums, source identity, and tensor geometry checks.

## 0.63.0 - 2026-10-09

- Add native Clef Omni BF16 structured decisions with the Qwen3-Omni MoE
  thinker, mixed local image/audio/video input, deep-stack vision,
  timestamp-interleaved video soundtracks, and 64,000-token preflight.
  Add streaming MLX Q4/group-64 expert conversion; eight short real-checkpoint
  text/media probes pass. Larger contexts and media budgets remain unqualified.

- Strip local symbols from the iOS Release executable while preserving its dSYM
  and exported symbols for hosted tests, keeping the existing CI size budget.
- Use the pinned official Swift image through its public ECR mirror for Linux
  CI, avoiding Docker Hub anonymous pull limits.

- Add native PPLX Embed v2 late 0.6B/9B text and image token embeddings, MaxSim
  scoring, and contextual 9B preview chunk embeddings through `text embed`, with
  pinned FP32 checkpoints, 1024/2048-dimensional int8 output, and optional normalization.
- Add native packed PPLX 9B support and pinned Sawfwair late mixed Q4/Q8 and
  context Q8 artifacts, with reproducible RunPod conversion, paired FP32
  diagnostics, native Apple validation, and NFC-aware Unicode chunk offsets.

- Add native Swift/MLX D1-3B and D1 omni 600M decision models to `text decide`,
  with ordered choice/score/yes-no questions, image inputs, omni audio inputs,
  token-budget preflight, and pinned original safetensors downloads.

- Upgrade the default LightOn OCR download to pinned LightOnOCR 3-1B; add native
  Qwen3.5 0.8B and 4B OCR variants and `--lighton-mode grounding` for labeled
  document regions, image descriptions, and chart data. Fix the released 1B
  text-weight prefix mapping and reject missing or mismatched weights.
- Qualify all three released OCR checkpoints on a bounded 30-case image matrix:
  1B and 4B pass their ten cases each; 0.8B misses a handwritten word in both
  modes. Preserve raw outputs and reproduction tools. Use the measured small
  admission class for managed 1B/0.8B single-backend OCR.

- Add native Qwen Image 2.1 Turbo through `image-qwen-21-turbo`, loading the
  original BF16 safetensors with the checkpoint's saved eight-step schedule and
  CFG 1 default. The existing base checkpoint and 40-step recipe remain available.
  Dense BF16 Turbo checkpoint inference remains unqualified.
- Support local Qwen Image 2.1 mixed-precision checkpoints with affine Q4/Q8
  group-64 weights, direct packed loading, and quantized matrix multiplication.
  Add pinned Turbo conversion and verified Sawfwair publication tooling, with
  bounded native generation, replay, text-rendering, and reference-editing results.

## 0.62.1 - 2026-10-06

- Make EmbeddingGemma 2 audio relative-position frequencies explicitly typed,
  fixing the Linux x86_64 Swift compiler failure while preserving the arithmetic.

This release includes the changes recorded under 0.61.0–0.62.0 below; those
versions were not published.

## 0.62.0 - 2026-10-06

This candidate includes the changes recorded under 0.61.0–0.61.2 below; those
versions were not published. The previous published release was 0.60.1.

- Add native EmbeddingGemma 2 text, code, image, audio, and video embeddings through `text embed`, with
  a pinned Google checkpoint, bidirectional local/global attention, task prefixes,
  an 8K context limit, and normalized 128/256/512/768-dimensional output.
  Ordered mixed records use `--input-json`; direct `--image`, `--audio`, and
  `--video` flags produce independent vectors. Media towers load lazily, audio
  segments accept up to 30 seconds, and video samples 1 fps with a 32-frame cap.
- Admit the pinned managed EmbeddingGemma 2 encoder through the existing small
  memory class (6 GiB headroom); unknown local folders retain the 16 GiB floor.
- Read Apple audio files through EOF rather than dropping a final short-read
  tail; full-file and segment decoding preserve all requested samples.

- Add native Kolibri-1 Swift/MLX text chat and API serving from explicit local
  checkpoint directories, with reasoning and tool messages, seeded sampling,
  stop sequences, token logprobs, and an 8,192-token default chat context.
  The owned runtime implements sliding/global attention, routed and shared
  experts, mixed quantization, and checkpoint weight verification.
- Add `model benchmark kolibri-logprobs`, pinned conversion and calibration
  tools, independent PyTorch fixtures, and English/German diagnostic receipts.
  Publish SHA-256-verified mixed 2-bit and Q8 artifacts on Hugging Face. The
  small diagnostic suite does not establish general accuracy or full-checkpoint
  Apple Silicon memory fit; managed Kolibri downloads remain unregistered.
  The recorded upstream BF16 revision is unavailable, so conversion reproduction
  requires a preserved source snapshot with the recorded checksums.
- Expose Kolibri chat and benchmark capabilities in Studio and the public
  capability catalog; add EmbeddingGemma 2 media inputs and compatible result
  destinations to Studio's embedding workflow.

## 0.61.2 - 2026-10-02

- Materialize Nemotron 3 query and key heads before rotary position encoding,
  preventing CUDA out-of-bounds writes, unstable speaker labels, and later
  inference crashes from strided packed-projection views.

## 0.61.1 - 2026-10-02

- Match NeMo's FP32 execution for Nemotron 3 diarization, preserving returning-
  speaker identity on the long A-B-A Spark regression recording.

## 0.61.0 - 2026-10-02

- Add the pinned 9B Clef Flash 4-bit checkpoint to `text decide`, reusing the
  native Clef runtime, media preprocessing, preflight, and installed-model smoke.

- Add native Clef 4-bit structured decisions to `text decide`, including a
  pinned managed checkpoint, joint schema head, JSON state, local images and
  video frame arrays, token-budget preflight, and reference parity fixtures.
- Keep single-step LTX audio-to-video diffusion finite by using its direct
  noise-to-clean schedule instead of stretching a zero-length interval.
- Honor the requested LTX Gemma runtime precision for quantized checkpoint
  scales and biases, avoiding unintended FP16 text-encoder activations.
- Exclude padded LTX text states with selection so unused non-finite values
  cannot enter the connector. Reject non-finite decoded video before converting
  it to integer pixels.
- Linux packages include only staged native DS4 executables and their notices;
  Linux runtime lookup no longer falls back to the macOS vendored binaries.
- Bound DS4 server cleanup so a child that blocks its termination signal cannot
  leave a completed benchmark waiting indefinitely.
- Fixed Qwen3.8 packaged PLE validation to check Hub symlink targets and
  DeepSeek V4 GGUF installation validation to use checkpoint files.
- Report MiniMax-H3 FastH3 VSA as unsupported on Linux because its sparse
  attention implementation requires Metal kernels.
- Fixed Nemotron Omni loading from managed installs that link
  `config.json` and the published expert pack into the Hub cache.
- Fixed standalone ACE-Step 5 Hz planner installation validation so it checks
  the planner files instead of requiring unrelated image model components.
- Fixed the installed-model gate to verify TESSERA Teacher's 1024-dimensional
  embeddings and exercise the LTX text encoder through video generation.
- Fixed BF16 LFM2.5 A1B loading by matching its dense `w1`/`w2`/`w3` names
  and stacking the official checkpoint's per-expert MoE weights while retaining
  the quantized MLX layout.
- Added a managed manifest for the original Muse Glimmer assistant so its
  downloaded checkpoint appears in inventory and can be gated with its parent.
- Fixed Linux package checksum manifests so they hash distributable artifacts
  without including the manifest itself.

## 0.60.1 - 2026-09-28

- Prevent the packaged release gate from hanging while cleaning up the DreamX
  world server after a successful transition. The gate now sends the server a
  termination signal without blocking on a synchronous process wait.

## 0.60.0 - 2026-09-28

- Linux CUDA packages include the pinned `llama-cli` and its shared libraries
  for isolated GGUF chat. The package build rejects a missing CLI, and chat
  forwards the requested reasoning mode to llama.cpp.
- `text code` now returns the code response without the model's reasoning by
  default. Pass `--thinking` to show the reasoning.
- Linux shell tools use `/bin/sh`, LFM2 model lookup preserves directory-name
  case, and geometry exports replace existing directories atomically. The
  LightOn OCR gate renders its fixture through FFmpeg, and video decoding
  bounds `showinfo` to the selected frames.
- On Linux, targeted installed-model gates no longer depend on unrelated
  incomplete companion models. The complete installed-model gate remains
  fail-closed. The catalog reports InsightFace Buffalo-L as unsupported on
  Linux, and `model pull --all` includes every managed companion.
- Linux CUDA packages include license and notice files for their bundled
  Swift, Foundation, ICU, dispatch, BlocksRuntime, and OpenBLAS libraries.
  Package fixtures check that these files are present.
- Refresh SwiftNIO, SwiftNIO Extras, and SwiftNIO HTTP/2 dependencies. Linux
  source builds require Swift 6.1 or later.

## 0.59.0 - 2026-09-26

- Studio's composer recalls earlier prompts. ↑ on the prompt's first line
  steps back through the page's prompts from the Library, newest first and each
  once; ↓ steps forward and back to what was typed. A clock button beside Run
  lists the recent prompts. A recall is an undo step.
- Studio has a coherent set of keyboard shortcuts, listed in Help ▸ Keyboard
  Shortcuts: ⌘L searches the Library, ⌘F searches the current list, ⌘Y and
  Space Quick Look the selected run, ⌘⌫ deletes the focused Library selection
  through the usual confirmation and undo, ⌘E shows the inspector, and ⇧⌘L
  shows the Library column. Show Library and Show Inspector moved from ⌥⌘L and
  ⌥⌘I to ⇧⌘L and ⌘E.
- Each Studio inspector can "Save as my defaults" and "Restore app defaults".
  Saved defaults keep the page's settings, never its inputs, prompt, seed,
  model, or output paths; fresh drafts and Reset start from them, and a value
  the current model does not use stays hidden and out of the run. Both are
  undo steps.
- Studio's Activity popover is now a run queue: everything running and waiting
  across every page, grouped by lane, with each job's model, status (including
  waiting for a GPU slot or for memory), progress, elapsed time, and time left
  when it can be measured from progress events or recent runs of the same
  template and model. Rows offer Stop, Open, and Move up or down for queued
  jobs; Cancel all queued clears every queue; recent runs link into the
  Library. The menu bar extra and the Dock icon show the number of runs in
  flight.
- Studio supports Undo and Redo (⌘Z, ⇧⌘Z) with named Edit menu steps. Library
  deletions of runs and chat threads, renames, and favorites can be undone; a
  deletion that moved files to the Trash moves them back. Inspector and composer
  changes, model switches, attachments, Reset, and "Use these settings" undo
  too, with slider drags coalesced into one step. Text fields keep their own
  undo for typing.
- Extend Library input selection to every attachment entry point, including
  well slots, empty-state Choose buttons, the Analyze canvas's Replace, and
  path rows. These entry points offer From Disk… and From Library… when the
  Library holds a compatible file. The searchable picker lists each file of a
  multi-output run, and Library rows and output tiles drag onto wells and
  canvases.
- Studio outputs can go straight to another task. Feed cards, output tiles,
  result rows, stems, and Library rows offer Send to, which lists every page
  and slot that takes the file, grouped by domain, and Use as input for the
  current page. Choosing a destination fills that slot, opens the page, and
  focuses its composer. Share… opens the system share picker for the output.
  ⌘V in the composer, a well, or the canvas attaches copied files, screenshots,
  and copied audio through the same path as a drop. Pasted pictures and sounds
  are written under Application Support, and text still pastes as text.
- Studio's Library has collections: named sets of runs, shown as chips under
  the search field that filter the column. Runs join from their context menu's
  Add to collection, from a multi-selection, or by being dragged onto a chip. A
  run can be in several collections, and deleting a collection keeps its runs.
  The filter beside the search field also narrows by task and by model. Runs
  record the Library items their inputs came from: a run's detail and a focused
  result show Made from and Used in links that open those runs, and feed cards
  show a one-line lineage. Links for older runs are inferred from their input
  paths. Collection and link edits undo. Collections live in `collections.json`
  beside `library.json`, which only gains an optional `sourceItemIDs` field, so
  earlier builds still read the Library.
- Studio runs a task once per file when several files are dropped, pasted, or
  picked for an input that takes one (Transcribe, Read, Find, Enhance,
  Separate, Depth, and more, decided by the slot schema). The well shows the
  stack with a file list to remove or add files, Run reads "Run 12", and the
  Library picker can check several files. Readiness is checked once and every
  file is checked before anything runs, with the option to skip the ones that
  can't. Each file is its own run with its own output, queued in order, and
  the Library rows share a batch id. A bar on the page and a row in the
  Activity popover follow the batch and stop it.
- Studio can run variations: the composer, a finished card, and a Library row
  run the same command 2, 4, or 8 times, each with its own recorded random
  seed, wherever the command takes `--seed` for its model. The runs join the
  run queue and are grouped in the Library. Compare opens a variation group,
  or two to four picked results of one kind, in place of the canvas: images
  side by side with linked zoom and pan or on an A/B slider, sounds as
  stacked waveforms on one playhead with instant A/B switching, and videos
  side by side on one transport. Each pane lists its seed, model, and the
  settings that differ, and offers Keep, Use these settings, and Send to.

## 0.58.0 - 2026-09-26

- Add native Breeze TTS 2 speech synthesis for voice design, reference
  cloning, voice direction, English vocal events, and incremental audio
  chunks. The CLI, loopback speech API, and Studio expose model-scoped seed
  and classifier-free guidance controls. Managed pulls pin the BreezeBlue
  checkpoint and require acceptance of its research and non-commercial
  license; automatic runtime download is unavailable. Local real-checkpoint
  tests covered seeded output, streaming, cloning proxies, and API parity.
  Chinese generation, perceptual quality, and packaged-app behavior remain
  outside that local qualification.
- Use completed Studio Library outputs as compatible inputs across composer
  wells, task canvases, inspectors, and Analyze. Search and select individual
  files from multi-output runs or drag them into accepted inputs. Video inputs
  no longer accept audio-only files. Automated schema, drag, and snapshot
  checks passed; native menu placement, keyboard interaction, and VoiceOver
  still require in-app acceptance.
- Add business guides for customer support and document archives, including
  direct GLiNER2.5 Decide and Cua Driver ticket triage and an Ornith-assisted
  route. The guides start with an approved ticket or source folder, keep
  ticket actions draft-only, and distinguish example workflows from verified
  deployment in a reader's app.

## 0.57.0 - 2026-09-25

- Add native GLiNER2.5 Decide extraction through `text extract`, batch and
  long-document inference, `POST /v1/text/extractions`, and Studio's Text >
  Extract page. The pinned English 340M checkpoint supports entities, relation
  pairs, structured records, and classification in one encoder pass. Real
  checkpoint checks cover schema combinations, batch order, and document
  offsets; broader extraction quality and the separate 1B and multilingual
  checkpoints remain unqualified.
- Add `gate --all-installed --only-model` for targeted installed-checkpoint
  reruns while retaining fail-closed full-catalog coverage. Run the high-memory
  DeepSeek V4 Flash check last, await its sidecar, and require its benchmark
  response to pass semantic checks. A local real-checkpoint targeted run passed;
  packaged-candidate evidence belongs to this release.
- Avoid repeating the full macOS, Linux, and iOS CI matrix after a merge-queue
  commit has passed the required checks. CLI-only changes still run macOS and
  Linux checks but do not build the unchanged iOS client.
- `speech transcribe --task translate` now translates. It always ran
  Qwen3-ASR, but the task never reached the prompt, so it returned a
  transcript in the spoken language. The prompt now asks Qwen3-ASR for an
  English translation after the audio, and the answer opens in English, for
  files, streams, and the API's `task=translate`. `--language` has no effect
  with `--task translate`, and the CLI warns about it. Transcription prompts
  are unchanged.
- Add `speech synthesize --speaker` for the Qwen3-TTS CustomVoice checkpoint's
  named speakers (`aiden`, `dylan`, `eric`, `ono_anna`, `ryan`, `serena`,
  `sohee`, `uncle_fu`, `vivian`), in style mode. The name is checked against
  the checkpoint's `config.json` before the weights load, so a local
  CustomVoice checkpoint can name its own. With a speaker, `--voice` is an
  optional delivery instruction and the default description is not sent;
  `dylan` and `eric` take their Chinese dialects as upstream does. Other
  checkpoints and clone mode ignore `--speaker` with a warning. Studio's
  Voice ▸ Speak inspector offers the speakers when CustomVoice is selected.
- Parse LFM2.5 tool calls in the checkpoint's native format and preserve that
  format in API conversation history. This fixes tool-call continuation for
  LFM2.5 text and vision models.
- Accept base64 image data URLs in Qwen-family vision chat requests, including
  Ornith screenshots sent through the local OpenAI-compatible API.
- Check every model-loading command line against the capability contract
  before machine admission, model resolution, or download. The contract now
  declares the runtime families behind each command (their models, the flags
  that select them, the defaults, and the managed models that can't run the
  command) and, for each option, which families use it. This is not a
  breaking change: no run that worked before is refused, though a few
  `--preflight` checks now stop earlier (see below).
  - A managed model that can't run the command stops at once with the reason
    and the command to use, for example `music analyze --model
    music-acestep-lm-4b` or a Woosh VFlow folder given to `sfx generate`.
  - An option the selected model already refused, often only after loading
    it, now stops before anything loads, with one message that names the
    model and the models that take the option: `--image` on a text-only chat
    model, `--lora` on Muse Glimmer, a Klein-only option on the Krea 2
    trainer, `--latency 1.04` on Sortformer, `--task-type extract` on
    ACE-Step Turbo, `video generate --skip-stage-2` on a full LTX
    checkpoint without source `--audio` (with it, the audio-to-video run
    drops the flag, which only warns), or `--skip-stage-2` and
    `--video-conditioning` on the merged `video-ltx-av` checkpoint with
    `--output-mode audio-video` or its compatibility spelling `--variant
    unified-av` (its video-only run drops them, which only warns).
  - An option a model accepts but never reads now prints a warning that it
    has no effect, and the run continues: `--cfg` on Krea 2, `--top-k` on
    Gemma 4, `--voice` in clone mode, `--max-tokens` on Parakeet, or
    `video generate --video-conditioning` with source `--audio`, which the
    audio-to-video run drops on LTX-2.5 Full too. A value
    the command reads as not passed only warns: an empty text value such as
    `--negative-prompt ""`, a blank `text chat --image`, or `--stems ","`.
    `--video-decoder diffusion` does not warn on an LTX-2.5 Distilled folder
    that holds the diffusion decoder, including the managed
    `video-ltx25-distilled-bf16` install with the decoder added by hand.
    Warnings print once the command line has parsed and validated, never
    beside a validation error, and not under `--quiet`. A command that prints
    a JSON object on stdout (`--json`, `--preflight --json`, `--dry-run
    --json`, `--receipt`, or a JSON result such as `music analyze`) adds them
    as a `warnings` array of strings, under `--quiet` too; with none the key
    is left out and the JSON is unchanged.
  - The check reads a command line the way the parser does: the last of a
    repeated single-value option, grouped short options such as `-qm`,
    `-m=<id>`, and the spellings a command normalizes, such as
    `--kv-quant-scheme UNIFORM` or `--input-rate 016000`. It skips `--help`,
    `-help`, `--experimental-dump-help`, `--version`, and listing flags such
    as `speech listen --list-devices`.
  - `api serve` applies the same check to chat, image, video, speech,
    transcription, and diarization requests before anything loads. A field
    the selected model refuses returns HTTP 400 naming the field, including
    ones that used to fail only after loading, such as `steps` 8 on Qwen-Image-Edit
    Lightning or an image sent to a text-only Qwen3.6 model. A field it
    ignores, such as `guidance_scale` on Krea 2 or `top_p` on DiffusionGemma,
    adds an `x-mere-warning` response header; response bodies are unchanged,
    and no request the server ran before is refused.
  - A refusal exits with status 64 and the usage line, like the commands' own
    option errors. It comes before any preflight work, so a refused
    `--preflight` run prints no report, and under `--json` no JSON. That
    includes a few preflights that used to pass because the command checked
    the option only in a real run: `--negative-prompt` for a Woosh model in
    `sfx video generate`, a `video generate` model given to `video animate`,
    and `--synthetic-samples` for a FLUX.2 Klein base in `image train-lora`.
- Fix runs the new checks surfaced. `text chat --seed` is now accepted on the
  Qwen family (Qwen3.6, Bonsai, Ornith, and Qwen3.8), where the CLI refused
  it, and reaches its sampler; `--kv-bits 4` or `8` now quantizes the Inkling
  and LFM2.5 KV cache. `speech transcribe --stream` routes like a file: it
  runs translation on Qwen3-ASR where it refused an explicit Parakeet backend,
  loads a named Qwen3-ASR model with the right loader, and sends a language
  Parakeet doesn't recognize to Qwen3-ASR, while a local model folder keeps
  its own backend. `--lora` on an LFM2.5 checkpoint other than the 8-bit A1B,
  and `--h3-adapter` on the legacy 4-bit MiniMax-H3 FL2VA checkpoint, now
  stop before loading instead of after. `music generate --progress-json`
  reports ACE-Step's stages. A Krea recipe on a FLUX.2 Klein base warns that
  it runs half-applied.
- Add `mere.run catalog resolve [--json] -- <command line>`, which reports the
  runtime family and model a command line runs, the options it would reject,
  and the ones that would have no effect, without loading anything. It answers
  what only the CLI knows: a local model folder, a managed model that runs
  whatever checkpoint is installed (such as `video-ltx-av` or an ACE-Step
  override root), the default this machine picks for `geo tessera`, and
  `speech transcribe`'s language routing. `mere.run catalog` keeps printing the
  capability contract; `mere.run catalog show` is the same command.
- Add to `catalog --json`, additively: every spelling of each option, such as
  `-m` for `--model`, as `aliases`; the per-capability `routing` (families,
  `default_models`, `excluded_models` with an optional `severity`,
  `identified_models`, `listing_flags`, and the `selectors_override_model` and
  `routed_by_command` flags, with a numeric `minimum` among a condition's
  tests); and per option, `families`, `ignored_by`, `family_rules` (with the
  `when` conditions under which a rule holds),
  `choice_spellings` (with `numeric`), `blank_reads_as_omitted`,
  `list_separator`, and `overridden_by`.
  `schema_version` stays 1.
- Scope Studio to the model a run uses. The composer's fields, chips, and
  attachment wells, the inspector, the task pages, the Command view, and the
  Command Console show, validate, and send only the options the model's
  runtime family uses, as the capability contract declares them, and leave off
  values the model runs by default. A value the model doesn't use stays in the
  draft and comes back when you switch models; a note beside the controls
  lists it, once per window. A value the model fixes, such as FastH3's 5 steps,
  shows locked. Model pickers offer every model that runs the command,
  including the ones whose family depends on the installed checkpoint
  (`video-ltx-av`, `video-ltx23-full-mlx`, `video-ltx23-a2vid-mlx`) and each
  command's default models, and never one the command excludes; a model the
  command excludes blocks the run with its reason. Where only the CLI can tell
  the family (a local folder, an install-dependent model, a machine-chosen
  default, or transcription's language routing), Studio asks
  `mere.run catalog resolve` about the whole command line and shows every
  option, locking none, until it knows. A run started before the first answer
  for a model the contract can't place asks you to run it again; otherwise it
  runs as the contract, or the last answer for the same routing flags, places
  it. Studio asks once typing stops, reads folder dates
  off the main thread, retries a failed answer, asks again after a model is
  pulled or removed, and never passes API keys to that helper process. Run
  again and Vary say which recorded options they left out for the model the
  row runs today, and the Command Console writes negative values as
  `--flag=-1`, which the CLI accepts. A music separation model's chunk
  overlap steps through the values that model takes, and the MiniMax-H3
  inspector no longer rewrites the draft's size, frame rate, and inputs.
- List the commands managed models run: `vision track`, `vision track-live`,
  and `video prepare-masks` for SAM 3.1, `music analyze` and
  `music train-adapter` for every ACE-Step checkpoint, `video dub-it` for both
  LTX-2.5 checkpoints, `video export-latents` for the merged LTX model,
  `speech listen` for Qwen3-ASR, `speech diarize-live` for Nemotron 3
  Diarization, `image generate` for Ideogram 4 and Krea 2 Raw,
  `image train-lora` for the FLUX.2 Klein 4B base, `text chat` for Psi and the
  Qwen and Ornith chat checkpoints, `agent start` for DeepSeek V4 Flash, and
  `sfx clap score` for Woosh CLAP.
- Document, in each command's guide and in the docs, which options each model
  uses, which the CLI refuses before loading, and which only warn.

## 0.56.0 - 2026-09-24

- Add pinned LFM2.5-VL 3B BF16 and vision DSpark checkpoints with managed
  license acceptance, CLI and Studio discovery, and native Swift/MLX greedy
  draft verification. On an M4 Max, installed-checkpoint image requests matched
  serial decoding byte for byte; a warmed synthetic prompt improved decode
  speed by 2.44×. This does not establish speed or quality across workloads,
  and the 8-bit vision model does not use DSpark.
- Add pinned NVIDIA Nemotron 3 Diarization as a native Swift/MLX,
  eight-speaker model. `speech diarize` supports file inference, and
  `speech diarize-live` emits speaker activity from microphone or 16 kHz mono
  PCM input. Authenticated file and streaming HTTP routes, macOS Studio views,
  managed-model metadata, and guides use the same runtime. Real-checkpoint
  chunked inference and streaming API checks passed; the 60-second speech smoke
  does not establish labeled diarization accuracy, and physical microphone
  capture remains unverified.
- Align Falcon Perception model-layout preflight, coordinate selection and
  query stopping, functional normalization, and file and batch RGB resizing
  with its pinned reference. Match LightOn OCR's installed chat template and
  reclaim unused MLX buffers during decoding. Focused reference fixtures and
  installed-checkpoint OCR runs passed; they do not establish full Falcon
  checkpoint accuracy, camera-scene OCR quality, or a process-memory bound.
- Update the docs site's pinned `postcss`, `vite`, `nanoid`, and `esbuild`
  packages to resolve seven reported dependency advisories. The frozen
  install, docs build, and dependency audit pass. This update does not change
  Swift dependencies.
- Keep model-path and Studio tests from leaving empty preferences files in
  `~/Library/Preferences` after the test suite runs.
- Show a benchmark's or quality gate's printed report in Studio's Models
  pages and Train dashboard as printed, in a fixed-width font, instead of
  reading its `*`, `_`, and `|` as Markdown.
- Fix Studio's Faces ▸ Embed and Compare running on the largest face while the
  face picker showed face 1: a fresh draft names face 0 as the Faces page
  did. 3D ▸ InstantMesh starts at the 3D page's grid resolution of 256 again,
  in the task and the Command Console.
- Fix Studio checks before a run: Image ▸ Datasets ▸ Run plan's Materialize
  and Preflight clear each other (the CLI refuses both, and a fresh Run plan
  starts with Preflight on), Validate with Compare asks for its reference
  folder, and Vision ▸ Faces ▸ Batch runs on an input list file alone instead
  of asking for images.
- Fix Studio's live sessions: an Audio ▸ Live session run from the Command
  view now streams into the page's transcript and the page follows it instead
  of offering a second Start, the menu's Stop (⌘.) on Audio ▸ Live lets the CLI
  flush its last events like the page's Stop, and Stop on Vision ▸ Live while
  macOS is still asking for the camera cancels the run instead of starting the
  capture once access is granted.
- Fix Studio's Vision ▸ Geometry (multi-view) cameras: a camera file that
  does not match the views, or will not read, now refuses the run instead of
  letting the model estimate cameras, and a camera file restored from a run or
  typed in the Command view is read into the editor instead of overwritten.
  Settings kept by the pages Studio's tasks replaced carry over whole: every
  command Audio ▸ Live and the other pages kept a draft for, the 3D page's
  engine, source picture, ordered views, and cameras, the Vision page's
  settings and multi-view cameras, and Video Foley's renoise mode. The renoise
  editor objects to exactly what the run refuses.
- Fix Studio's Train pages: choosing a recipe no longer blocks Preflight and
  Start (steps, rank, and learning rate left to the recipe are no longer
  "not positive"), a value set after the recipe is chosen stays an override
  even when it equals the old default, "Use these settings" on a preflight or
  dry-run row restores the training run instead of another check, Chat ▸
  Train uses a resume checkpoint and step once, a fresh Image ▸ Train draft
  gets its seed of 42 again, and Preflight is unavailable while training runs
  so ⌘. always stops the training.
- Keep each Studio task variant's settings: switching 3D ▸ From image,
  Faces, Geometry, or any other task's variant, or picking another variant's
  Library row, and switching back restores that variant as it was left
  (InstantMesh's ordered views and cameras, Compare's second picture). Stop
  (⌘.) in Audio ▸ Separate or Music ▸ Separate acts only on that task's own
  run, and each task on the shared workspace checks its own model readiness
  when it opens.
- Fix Studio refusing a run whose model is a folder on disk: a local
  checkpoints root given as the model (Sound ▸ Video Foley and the other Woosh
  commands, the Earth tasks), Chat ▸ Train's model path, and Music ▸ Train's
  checkpoints root no longer ask `model list` for a managed model. Image ▸
  Train with a recipe checks, names, and offers to get the base the recipe
  trains (the FLUX.2 Klein base for `klein-fast-style`) instead of Krea 2.
- Fix Studio task drafts that wrote every run to one file: a fresh draft no
  longer keeps the template's stamped destination, and a saved draft drops any
  destination in one of Studio's own folders, so Music ▸ Transcribe in JSON
  names a new `.json` file each run and a changed output root takes effect. A
  destination chosen in the Command view keeps its folder but steps aside to
  `-2`, `-3`… instead of overwriting an earlier run's file or folder, training
  adapters included. Run again keeps the extension a run's `--format` wrote,
  a run that falls back to App Outputs moves every sidecar in its command with
  it, and the Command view's "Will run" shows the destination the run writes.
- `vision track-live` now removes its temporary camera recording on SIGINT
  (Ctrl-C, or Studio's Stop) as well as SIGTERM, and exits with status 128 plus
  the signal number.
- `plugin install --yes` now runs a channel's declared `setup --yes` step after
  a verified signed-bundle install too, not only after a pipx source install.
  Every dry run and `plugin info` show the setup step; for a managed bundle it
  runs as `mere.run plugin run ENTRYPOINT -- setup --yes`.
- `plugin install --yes` registers a graph-provider plugin before it runs
  setup, so a failed setup leaves the provider registered and only the printed
  setup command needs retrying.
- `model pull MODEL --accept-model-license` on an installed restricted model now
  prints the same terms notice, `source:` lines, and confirmation statement as
  a download, records the current component terms in the manifest with the
  acceptance, and prints nothing under `--quiet`.
- `mere.run catalog --json` now reports `audio enhance --input-rate` as a
  `choice` of `8000`, `12000`, `16000`, and `24000` instead of an `integer`.
  Clients that build controls from the catalog should read its `choices`.
- Let a plugin catalog declare a setup step that runs through its verified
  entrypoint after installation. For an installed restricted model,
  `mere.run model pull MODEL --accept-model-license` now records explicit terms
  acceptance without downloading the model again.
- Show essential Music, Sound ▸ Video Foley, and 3D settings in Studio's
  composer and result chips. Stack Audio Analyze's result below its input
  when the Library narrows the workspace.
- Mark a Studio run that cannot launch as failed in the Library, and remove
  the temporary camera recording when `vision track-live` receives SIGTERM.
- Fix a Library row started from Studio's Command Console or a Command view for
  a command whose input is a positional file (`audio enhance`, `sfx ae encode`,
  `vision depth`, the Earth commands): the row now records that file as its
  input and is titled after the command, instead of showing the file path as
  its prompt.
- Fix Studio's Segment and Track drawing after a live click-through: a click
  inside a box with the Point or Negative tool now adds the point there (a box
  is grabbed only with the Box tool; points and handles always take the press),
  the selected box and point are plainly marked and Delete, Forward Delete,
  and Escape act on them through a key monitor that ignores keys while a text
  field is being edited (a click on the picture never gave the layer keyboard
  focus, so the keys went nowhere), a prompt's tag
  stays inside the picture at its edges, and the composer starts empty with a
  placeholder instead of sending `--prompt "a person"` with every drawing.
  Library ▸ "Use these settings" restores a Segment or Track run's drawn boxes,
  points, and frames along with its input (they were cleared by the input
  change). The Analyze picture fits the column above the composer, Track's
  frame-editor row no longer truncates, a failed run's summary prefers the
  CLI's `Error:` line over the list of searched model paths, Who Spoke shows a
  sub-second turn as "0.4 s", a specialist page dates the result it shows, and
  a unit test no longer creates an empty `caption-<stamp>` folder under
  `~/Documents/mere.run/Vision` on every test run. A Segment, Track, or Find run
  that matches nothing says so and suggests other words or a drawn box, instead
  of showing the CLI's summary text.
- Change how `vision segment` and `vision track` group `--box` and `--point`
  prompts: a labeled point now refines the box with the same label that
  contains it (else the first with that label), unlabeled points form one
  object together and refine the one unlabeled box when there is exactly one,
  and each box stays its own object. Points that match no box must include a
  positive point; a negative point on its own is rejected instead of running as
  an empty object. Before, every unlabeled point was a separate object and
  points never refined a box, so a drawn box with a positive and a negative
  point ran as three objects. In `vision track` the points seed the object on
  the init frame and return when a lost object is re-seeded; the box propagated
  from the previous frame carries none. Studio labels its drawn points after
  the box they refine (naming unlabeled boxes "object 1", "object 2", … when
  several boxes need telling apart) and no longer runs a drawing whose only
  prompts are negative points.
- Fix SAM 3.1 box and point prompts with more than one point, which were broken
  for every combination: the interactive prompt encoder added every point's
  label embedding to every point, so a positive and a negative point together,
  or a box with a point, masked the whole image. Each point now carries its own
  label, a box goes in as its two corners ahead of the points, and the list
  ends in the upstream pad token, as SAM 2's prompt encoder builds it. A
  box-only prompt on a photo no longer spills past its subject either.
- Fix Studio's Music ▸ Train, which could never start: its command line carried
  `--factor -1`, which the CLI read as a missing value. `--factor` is now sent
  only for a LoKr adapter with a factor set, and every negative option value
  Studio emits — Music ▸ Generate's default `--target-peak-db -1`, a repaint's
  end, a MIDI transposition — is joined to its flag as `--flag=-1`, which the
  Command view, the Library's "Use these settings", and replays read back.
- Keep Gemma 4 and Inkling reasoning out of Studio chat answers. With thinking
  shown, a streamed `<|channel>thought …` or `<|content_thinking|> …` block was
  rendered as the answer and replayed into the next turn's prompt; Studio now
  splits every reasoning marker the CLI strips (`<think>`, Gemma 4's thought
  channel, Inkling's thinking channel) beside the answer, and drops Inkling's
  tool-call frames from it.
- Give a failed Studio run the CLI's own reason instead of "See 'mere.run
  --help' for more information": the usage trailer ArgumentParser prints under
  an error no longer counts as the failure's last meaningful line.
- Say what Vision ▸ Track does with its frames: the tracker seeds the drawn
  prompts on the chosen frame and tracks the clip from frame 0 through the end
  frame, so the scrubber now reads "Prompts on frame 10 · tracks frames 0–30"
  and shades that span, where it promised tracking from the prompt frame.
- Add a macOS Studio menu bar extra for the local API server: its state and
  address, Start and Stop, why it stopped, the resident models with Unload, the
  Studio jobs in flight, and a way back into the Studio, with or without a Studio
  window open. Settings ▸ Server turns it off. The Server page, the menu bar, and
  the sidebar footer now read one app-wide server owner and agree.
- Run the Studio-started API, vision, and music servers outside the two
  inference slots, so a running server no longer halves generation capacity,
  takes over the console, or becomes a Library row. Restart waits for the old
  process to exit, and each server page shows its live log and why it stopped.
- Give the vision server its own Server ▸ Vision server task and reduce Server ▸
  Serving to six sections with one set of Start, Stop, and Restart controls.
- Fix the music server page, whose Stop cancelled whichever run held the console
  and which reported "Server already running" during any generation. Ports no
  longer render with thousands separators.
- Make ⌥⌘C always toggle the Command view; the Command Console moves to Window ▸
  Command Console (⇧⌘C). Settings ▸ Server applies the endpoint and key on Apply
  or Return rather than on every keystroke. The sidebar footer says "CLI not
  responding" instead of "Server unreachable" when `mere.run status` does not
  answer.
- Ask before quitting while a server Studio started or an inference job is still
  running.
- Show this Mac's load in the menu bar: CPU and the server's decode rate with
  two minutes of history, and a memory bar splitting the server's footprint from
  the rest, with a thermal warning when the Mac throttles. Load a server model
  from the menu bar.
- Let mere.run live in the menu bar: it leaves the Dock while no window is open,
  can start the API server when it opens, and can open at login. A server that
  stops on its own posts a notification while mere.run is in the background.
- Treat an API server that answers `/health` but not `/runtime/status` as up,
  and poll its status every 30 seconds instead of every 2 until it answers.
- Run `world serve` and servers started from the Command Console in the service
  lane too, and refresh the sidebar's status probe only when the model inventory
  or CLI settings change instead of every 20 seconds.
- Fix the Server page's Reconnect button, which did nothing, and Start, which
  after a relaunch cleared the runtime API key from the Keychain and could revert
  a host or port changed in Settings. Agent readiness is now read when the
  Agents section opens instead of every 16 seconds for the life of the app.
- Build Laya decision requests in macOS Studio instead of supplying a JSON file:
  enter the text and add choice, score, and yes-or-no questions, start from the
  handbook example, and read each answer's probabilities, confidence, and
  truncation as cards; **Check fit** shows token budgets before a run. Request
  files still import and export.
- When a run fails on a Studio specialist page, show why, its log, and **Get the
  model** when its model is not installed, instead of pointing to a Library row
  those pages do not have.
- Fix Earth's input checklists for TESSERA (`S2`, `S2_DOY`, and at least one
  complete Sentinel-1 pair) and OlmoEarth (`TIMESTAMPS` and at least one of
  `S2L2A`, `S1RTC`, `LANDSAT`), read Sound ▸ Score from the CLAP JSON by name,
  and draw disabled Studio buttons as disabled.
- Show why a Chat turn failed: one line read from the run's stderr, Retry beside
  it, and the run's last log lines behind Show log. A thread whose reply was cut
  off when Studio closed gets the same row. None of it is replayed into a later
  prompt.
- Show a reply's reasoning in Chat when thinking is on, as a collapsed Thinking
  disclosure above the answer that reads "Thinking…" live while the model is
  still reasoning. The reasoning is kept beside the reply and never re-enters a
  prompt; threads saved by earlier versions open unchanged.
- Stop pinning the Chat transcript to the bottom while a reply streams: it
  follows new output only while you are already there, and a "Jump to latest"
  pill brings you back after you scroll up. Deleting a thread now asks first.
- Draw box and point prompts on the picture in Vision ▸ Segment and Track
  instead of typing pixel coordinates: drag for a box, click for a point,
  Option-click for a negative point, with handles to resize, Delete to remove,
  and a Box / Point / Negative / Clear toolbar. The drawing becomes the CLI's
  `--box` and `--point` values, and a box or point counts as the prompt, so a
  text prompt is no longer required.
- Carry the boxes Find detected into Segment as drawn prompts when you choose
  "Segment these".
- Pick Track's start and end frames on a frame scrubber over the clip, with the
  prompts drawn on the start frame, instead of typing frame numbers.
- Choose the face for Vision ▸ Faces embedding and comparison by clicking it on
  the image once Face detection has run on that picture; the index stepper stays
  for pictures without a detection.
- Draw Video ▸ Subjects' precise selectors and keyframe corrections on the
  reference image or the driving frame at the plan's size, which is the space
  the mask plan is written in, instead of typing them.
- Build music training datasets in macOS Studio instead of writing a JSONL
  manifest by hand: add audio files or a folder of clips (or drop them in),
  caption each clip, add lyrics, play any clip, and see the trainer's checks
  before a run. Start training writes the manifest beside the adapter; manifests
  made elsewhere import, and the clip list exports.
- Show Image ▸ Datasets' run plan as a report — steps, resolution, batch, rank,
  learning rate, checkpoint and preview cadence, schedule, dataset counts, model,
  and output — read from the CLI's typed preflight and materialize output, with
  each file revealable, instead of a list of paths scraped from the JSON.
- Pick Music ▸ Transcribe's expected instruments from the list the CLI prints
  with `--list-instruments`, edit Vision's multi-view cameras and InstantMesh's
  cameras as per-view fields checked the way the CLI checks them, enter Klein
  per-target LoRA ranks as rows, and set Woosh renoise as a slider or a per-step
  schedule; Studio writes the exact files and arguments each command reads.
- Name models the same way everywhere in Studio: the model chip, the thread
  list, the Adapters page, the Library, and the readiness card now print the
  title the Models page prints, and fall back to a readable name only for ids
  the inventory has not named.
- Add "Use these settings" to Library rows and result cards, which opens the
  run's task with its recorded prompt, model, and options in the composer to
  tweak and run again; Run again and Edit command… stay for exact reruns.
- Let Library search find runs by model name or id, and narrow by a whole
  status word such as "failed" or "running" alongside the rest of the query.
- Offer Compare from the Library: batch two finished image runs and the bar and
  context menu open them side by side in the result workspace.
- Let Models ▸ Installed make a model the default for a task ("Use for Chat by
  default"); the task's composer moves onto it at once and fresh drafts start
  from it.
- Rewrite the readiness card in plain language and replace its Details button
  with the next step: Get the model (with the publisher's terms sheet when there
  is one), Choose another model, or Check again, keeping the CLI's last line as
  a muted detail when a check fails. A run that failed because its model is not
  on this Mac now says so on its card and offers Get the model.
- Save every macOS Studio specialist page's output where Settings ▸ General
  says. Vision, 3D, Sound, Voice, the Music tools, Train (adapters under the
  domain they train for), Video ▸ Subjects, Text ▸ Decisions, the Image
  utilities (validation and run plans under Image, embeddings and anonymization
  under Text), and voice recordings now propose `<Domain>/<page>-<timestamp>`
  under the per-media folders or the configured root, instead of
  `~/Movies/MereRun` and its siblings. A page's run gets the same unwritable-
  folder fallback a prompt run does, and two runs in one second no longer share
  a name.
- Render specialist results readably: Who Spoke draws its JSON timeline as
  speaker lanes and turn rows with Save timeline…, Music ▸ Analyze shows tempo,
  key, meter, language, caption, and lyrics, and Runs shows an inspected run's
  state, timings, steps, and outputs with Reveal, each with the raw report behind
  a disclosure.
- Name Studio's own CLI reads plainly in the Activity popover and the menu bar
  ("Checking models") and move the CLI path to the footer's tooltip. Head each
  Command panel row with the option's name over its flag, make the Settings path
  fields pickers with Reveal and Reset, and draw every specialist page's buttons
  in the Studio styles.
- Add still-image depth (Marigold V2) beside video depth in Vision ▸ Depth, pick
  the live-tracking camera by name, choose TESSERA output dimensions from the
  values the command accepts, and choose the model for a Models ▸ Locations
  binding from the inventory.
- Stop model inventory and lookup from hanging on a model location that does
  not answer, such as a removable or network volume whose macOS access prompt
  is unanswered. Each location gets a bounded directory check first, and
  `status`, `model list`, and `/runtime/status` report locations they skipped
  or were denied. `/runtime/status` now reads installed models from a
  background-refreshed scan instead of scanning on every request. The macOS
  app declares removable- and network-volume usage descriptions.
- Bring Sound, Music, Vision, Audio, Text, Image Datasets, 3D, and Earth
  generation and analysis into Studio's shared task workspace. Attach inputs in
  the composer, set contract-backed options in the inspector, review runs in the
  Library, restore recorded settings, and stop the task's active run. Studio
  names output files from the input or prompt and keeps sidecars beside them;
  saved page drafts import once where available. Inspector choices show segments
  when the whole row fits and a menu when it does not.
- Show Sound ▸ Video Foley's clip and generated waveform together, Condition's
  tensor header, Encode's `.npy` header, Decode's audio, and Score's CLAP gauge.
  The Renoise editor supports automatic, fixed, and per-step values and checks
  that a schedule matches the step count before starting.
- Show Music ▸ Analyze's tempo, key, meter, language, caption, and lyrics and
  Music ▸ Transcribe's piano roll and expected-instrument picker. Transcription
  saves MIDI under Music or JSON and JSON Lines under Documents, with musical
  context beside the result when enabled. Music ▸ Separate and Audio ▸ Separate
  list and play each stem from the CLI's manifest.
- Show Vision ▸ Faces' boxes, landmarks, and comparison results; Pose's
  landmarks; Flow's vectors and statistics; Depth's previews; and Geometry's
  point cloud and camera previews. The Faces and multi-view camera editors remain
  in the inspector. Vision ▸ Live uses a Session surface with camera and model
  controls, progress, and the annotated clip; denied camera access ends the run
  with a System Settings instruction.
- Make Audio ▸ Who Spoke, Enhance, and Separate contract-backed Analyze tasks.
  Who Spoke shows speaker turns on a timeline, and Enhance plays the output.
  Audio ▸ Live uses a Session surface with recording controls, a Library row,
  and Stop. Voice ▸ Voices uses a Manage list and detail with reference playback,
  creation, and confirmed deletion. Attach a voice reference in Speak to use
  clone mode.
- Show Text ▸ Embeddings' cosine matrix and Anonymize's protected text and
  spans. Image ▸ Datasets offers Discover, Validate, and Run plan with their
  results, including a direct handoff from a candidate dataset to Image ▸
  Train. Earth ▸ Flood, Fire, TESSERA, and OlmoEarth inspect bundle tensors
  before launch and show output tensors with the command's JSON.
- Make 3D ▸ From image a Generate task with TRELLIS.2, TripoSR, and InstantMesh
  engines. Ordered views and cameras remain editable; mismatched view counts or
  camera files fail before launch. Result cards show the mesh and its summary.
- Keep Image, Chat, and Music training as Project pages over shared task drafts.
  Dataset, evaluation, and resume inputs use attachment wells; runs share the
  Library and Command view. A selected recipe governs its options, and a Klein
  base receives checkpoint and preview intervals when those values are unset.
  Preserve small numeric options in the generated command: a learning rate of
  `0.0003` or `1e-5` no longer rounds to `0`.
- Add shared contract metadata for speech diarization, live listening, voice
  profiles, audio enhancement, and music separation so their options appear in
  the appropriate composer and inspector sections.

## 0.55.0 - 2026-09-22

- Add native Laya decisions through `text decide`, macOS Studio, and
  `/v1/text/decisions`. Support pinned English, multilingual, and typed-decision
  checkpoints, ordered questions, probability distributions, token-budget
  preflight, calibration disclosure, and resident API model lifecycle. Bounded
  M4 Max qualification covers all three real checkpoints, tokenizer parity,
  CLI/API inference, resident reuse, and Studio rendering. Numerical parity
  does not establish task accuracy or production confidence calibration.

## 0.54.0 - 2026-09-22

- Add experimental native Qwen Image 2.1 generation and editing with up to ten
  references, RGBA PNG output, Qwen3-VL conditioning, and prefix KV reuse.
  `image-qwen-21` uses pinned dense weights and requires acceptance of Qwen's
  research-only terms. Bounded M4 Max qualification covers real-checkpoint
  generation, editing, transparency, and repeatability. Numerical and visual
  limitations remain documented in the Qwen Image 2.1 qualification report.

## 0.53.0 - 2026-09-19

- Add experimental native Bonsai 2 text and image chat for the pinned
  `text-chat-bonsai-2-27b-2bit` checkpoint. Validate its packed projections,
  signed Hadamard transforms, and FP16 vision tower during loading. Share the
  transforms by default and fuse the 1,024-element transform on Metal. Bounded
  M4 Max chat and vision checks passed; full-checkpoint logit parity,
  sustained throughput, and long-context behavior remain unverified.
- Add experimental native AuK base and Flash speech generation and editing through
  `audio edit`, with a Qwen2.5-Omni encoder, direct safetensors loading, and
  sequential runtime stages. Base and Flash pass trained-weight parity and a
  bounded 16-case Apple Silicon audio qualification. Quantized inference,
  CUDA, longer outputs, and broader listening quality remain unqualified.

## 0.52.2 - 2026-09-17

- Evaluate the first FLUX.2 Klein denoising step one transformer stage at a
  time on Linux GPU hosts and report stages slower than one second on stderr,
  so a cold CUDA kernel compile shows where it spends its time instead of
  looking like a hang. `MERERUN_FLUX2_STAGED_FIRST_STEP` overrides the default
  and `MERERUN_FLUX2_TIMING=1` prints every stage.
- Materialize FLUX.2 Klein prompt conditioning before denoising so the text
  encoder graph is never carried into the first transformer evaluation.
- Store the packaged Linux CUDA launcher's compiled MLX kernels under the user
  cache directory, scoped by package id, so a reboot does not force another
  cold start and a different release never reuses stale kernels.

## 0.52.1 - 2026-09-16

- Compile MLX affine quantized matrix-multiplication JIT kernels with CUDA 12.8
  by avoiding an unavailable `cuda::std::min` lookup in the generated sub-byte
  pointer offset. This restores packaged Linux CUDA image inference.

## 0.52.0 - 2026-09-16

- Keep forked Gemma 4 quantized and TurboQuant KV caches isolated, so prefix
  caching with quantized KV no longer lets one request's tokens overwrite
  another request's saved prompt.
- Keep Studio history entries written by a different version of mere.run instead
  of dropping them on the next save. Rows the running build cannot read stay in
  `library.json` untouched, a copy of the original file is written beside it
  before the first rewrite, and the Library reports how many entries are kept
  but not shown. Drafts saved before a field existed load with the current
  default for that field.
- Store the macOS Studio runtime API key in the login Keychain instead of
  `UserDefaults`, migrate an existing value on launch (removing it from defaults
  only after the Keychain accepts it, and reporting a refused write with a
  banner while the key stays in effect for the session), and pass it to the
  `status --json` probe through `MERERUN_API_KEY` instead of `--api-key` on the
  command line.
- Read finished image and transcription run records in `run list` and `run inspect`
  without creating lock files, so read-only archives list cleanly instead of
  reporting every record as unreadable. Only an abandoned nonterminal record in
  a writable directory is rewritten as interrupted.
- Record each workflow child's process start time with its pid registration and
  require the identity to match before `run cancel` signals a child or recovery
  treats it as live. A reused pid is never signalled and no longer blocks
  resume; stale entries are pruned under the run lease.
- Reject a LoRA training run manifest whose `version` is unsupported before a
  resume can read it.
- Validate Studio Code reply budgets like Chat before regenerating, and apply the
  model and readiness checks that guard sending to regeneration as well. A rejected
  regenerate keeps the previous reply and unsent draft.
- Replay `--ltx-teacache`, `--ltx-teacache-threshold`,
  `--ltx-teacache-calibration-output`, `--ltx-guidance-projection-cache`,
  `--guidance-scale`, and `--shift` in the `video generate --preflight`
  start-video-generation action and echo them in the preflight request, so the
  suggested command reruns the generation that was preflighted.
- Reject `--model-root`, `--audio`, `--timings-output`,
  `--ltx-teacache-calibration-output`, and `--variant` in the video generation
  API `options` array.
- Default the chat API token budget to the smaller of 2,048 and
  `--context-size` when the request omits `max_tokens`, matching the CLI.
  Explicit values above the context are still rejected.
- Validate the MLX runtime before video generation resolves or downloads a
  model and before prompt enhancement runs.
- Remove every partially written view when a multi-view geometry or
  InstantMesh upload fails midway.
- Run `vision depth` through the shared single-image depth operation in Core: the
  command parses into one request, `--dry-run` reports the observational plan, and
  execution rechecks the input, snapshots it, and awaits unloading on success and
  failure. Add `--receipt`, which names the depth EXR, preview PNG, and manifest and
  is rejected with `--dry-run`. Admit every depth run as a large job from the managed
  catalog's declared 64 GB minimum rather than a command list, and declare the model
  CLI-only on its catalog entry instead of excluding it by name from API discovery.
  Studio's Image depth task now exposes the checkpoint, maximum edge, and native
  resolution options the contract declares, and the app's contract guard checks that
  every declared option is emittable.

- Correct Gemma 4 affine KV-cache reads on Metal after cache growth or token-range
  selection. Preserve exact dequantized values across incremental appends.

- Reuse Gemma4, Parakeet, and Laguna execution streams across serving eviction and
  generator replacement. Keep simultaneous operations on separate streams and
  preserve the selected CPU or GPU device.
- Honor cancellation at Gemma4, Parakeet, and Laguna preparation boundaries and at
  Parakeet feature extraction and decoding boundaries. Finish submitted GPU
  work before returning a stream for reuse.

- Add experimental single-image depth estimation through `vision depth`, backed by native
  Marigold V2 on a frozen, 4-bit quantized Qwen-Image-Edit-2509 transformer with
  rank-128 adapters and, where the checkpoint ships one, a fine-tuned VAE
  decoder. Inference is one rectified-flow step at a fixed timestep with no
  guidance, conditioned on the precomputed prompt embeddings, so the base text
  encoder is neither loaded nor downloaded. Output is affine-invariant and
  normalized per image; the run writes a depth EXR, a preview PNG, and a
  manifest recording the applied mapping, and writes no camera or point cloud
  because the model does not estimate them. Adds the managed model
  `vision-depth-marigold-v2`, and accepts a bare tensor written by
  `torch.save(tensor)` in the non-executing PyTorch state-dict reader. Keeps the
  first image-modulation projection unquantized to preserve depth structure.

- Add experimental native YuE2 song generation with ABC score planning,
  external score conditioning, semantic sampling, acoustic flow matching, and
  48 kHz stereo output. Pin both CC BY-NC 4.0 model components and require
  license acceptance. Validate the native implementation against upstream
  numerical fixtures and five bounded checkpoint runs, including natural
  end-of-song handling and a byte-identical seeded repeat. One vocal sample
  passed an owner listening review; broader quality and long-song qualification
  remain pending.

- Announce Studio reply progress, completion, cancellation, and prompt errors to
  VoiceOver while preserving composer focus. Prevent Studio jobs from remaining
  active after their subprocess exits and output has drained.

- Reuse LFM2 runtime streams between completed API requests, and wait for
  submitted work before reusing a cancelled request's streams. Overlapping
  requests retain separate stream contexts.

- Keep the Studio Command Console panes at the window's full height so command
  fields remain accessible. Wrap Settings explanations and stored configuration
  values instead of clipping them to one line.
- Reopen Studio from the Window menu after closing its main window. Identify
  user-stopped conversation replies separately from runtime failures, including
  after relaunch or branching.

- Validate Studio chat token budgets with the same bounds as the runtime before
  sending or retrying. Invalid budgets preserve the previous reply and unsent draft.

- Report LFM2 token-limited chat replies as `length` in the API. Preserve the
  checkpoint's thinking prefix in streamed and completed output so a truncated
  reasoning block stays hidden when thinking output is disabled.

- Cancel queued and active API work when its client disconnects, and retain
  request admission until cleanup finishes. Preserve HTTP keep-alive behavior.
- Settle active workflow nodes on cancellation, stop parallel child processes
  when the caller cancels, and recover abandoned local workers during inspection.
  Preserve incomplete event-log tails before repair and reuse verified completed
  outputs on resume without advertising stale outputs from a failed attempt.
- Drain Studio process output before completion and stop owned descendants on
  cancellation. Failed jobs and Library rows retain only confirmed outputs;
  partial files remain on disk.

- Share Studio model inventory and download jobs between the composer and Models.
  Keep download progress and cancellation available across navigation, reject stale
  inventory refreshes, and recheck the current model after a download completes.
  Reconcile result focus with Library selection and honor confirmed Save destinations.
  Folder exports keep existing files, deduplicate sources, and report partial failures.

- Preserve the previous conversation reply and unsent draft when Studio rejects
  a retry. Send and retry share Command overrides and validation. Prompt task
  edits save through one state owner, and legacy draft import retains unvisited
  tasks without replacing full saved settings.

- Reject TripoSR foreground padding that exceeds the VFX image budget before
  integer conversion or allocation, including extremely small positive ratios.

- Share Depth Anything 3 view/camera validation, generation, scene-export settings,
  and awaited cleanup between the multiview geometry CLI and API.

- Share bounded video-depth settings, preflight, execution, and awaited unloading
  between the CLI and API. Check cancellation between native temporal windows.

- Share InstantMesh view and camera validation, reconstruction execution, and
  awaited cleanup across the CLI and API while preserving ordered inputs.

- Share TripoSR settings and execution between both reconstruction commands and
  the API, with current-input checks and awaited cleanup before returning.

- Share MoGe-2 geometry settings, execution, and awaited unloading between the
  CLI and API. Make `vision geometry --dry-run` apply the native dimension and
  derived token-grid limits before model loading, and recheck inputs at execution.

- Share native video preparation, execution, unloading, and media output between
  the CLI and video API through a Core operation. Preserve API defaults,
  optional argument syntax, request admission, and artifact retention without
  running the CLI command inside the HTTP handler.
- Keep video API JSON fields literal, return HTTP 400 for invalid optional
  arguments and native settings, and check cooperative cancellation before
  video output and before reporting success.

- Share speech synthesis validation, model selection, native waveform generation,
  and WAV export between the CLI and resident API. Reject empty text and invalid
  temperatures before model loading or clone preparation.
- Finalize streaming speech WAV headers before publishing the file or receipt.
  Preserve existing output on failure or cooperative cancellation, cancel the
  producer when its stream consumer terminates, and retain float32 streaming
  output alongside PCM16 offline output.
- Emit streaming speech token progress with `--quiet --progress-json`.
- Share `video generate` model selection, option validation, geometry, and
  native request construction between preflight and execution in Core.
  Preflight now applies H3 conditioning rules, reads HDR IC-LoRA canvas
  metadata, and reports generation-only option conflicts before loading.
- Reject nonfinite durations and frame-count overflow before model resolution.
  Preserve timed-image conditioning strength when a CRF value is also supplied.
- Share ACE-Step and MiniMax music preparation and execution between the CLI
  and resident APIs. Keep loading and generation on retained CPU/GPU streams.
- Share music WAV export in `AudioCore`, with validated settings, explicit
  channel layouts, bounded encoding, atomic file replacement, and recipe
  statistics. Both music APIs accept optional nested `export` settings while
  preserving their existing export defaults.
- Check the declared target, product, and re-export policy for macOS and both
  Linux manifest variants in the repository validation gates.

- Bound audio export fades to the waveform length before converting to frame
  counts. Reject nonfinite peak targets and nonfinite or negative fades before
  music generation instead of risking a crash during WAV export.
- Write durable run records on Apple volumes without file protection support.
  Keep private permissions and atomic replacement on every filesystem; apply
  `completeUnlessOpen` on volumes that support it.
- Share text LoRA option validation, dataset preparation, native execution, and
  adapter-manifest publication in Core. Preserve CLI defaults and resume
  formats, await dashboard shutdown, and prevent cancelled training from
  publishing a successful manifest.
- Record cancelled image execution as cancelled when the executor throws a
  different error after task cancellation.
- Preserve explicit speech model IDs during resolution instead of silently
  loading an installed default checkpoint.

- Share chat sampling resolution, numeric validation, native invocation, and
  cleanup between `text chat` and the API. `text chat` now range-checks sampling
  values that it previously passed straight to the generator, rejecting them
  before generation and reporting them in preflight; `--max-tokens` clamps to a
  smaller `--context-size` rather than failing. Preserve existing defaults for
  each entry point and retain one runtime through CLI tool conversations.
- Keep API chat model residency and request admission under one session. Cancel
  upstream proxy reads when a streaming client disconnects, and await lease
  release on completion, failure, or cancellation.

- Add optional durable file-transcription records through `speech transcribe
  --run-dir` and `api serve --transcription-run-records`. Retain audio, resolved
  settings, and transcript artifacts; inspect terminal or interrupted outcomes
  and retry in a new directory through the existing run commands.
- Share run leases, atomic writes, file hashes, and terminal states in the
  portable `MereRunExecution` library. Preserve the image history schema and
  existing transcription stdout, receipt, and API response formats.

- Separate H3, Laguna, and shared BigVGAN computation from Core runtime adapters.
  Split generator stages and share routed quantization primitives with isolated
  model tests and enforced dependency boundaries.

- Extract LTX transformers, video and audio VAEs, DiffVAE, upsamplers, duration
  prediction, and model caches into `MereRunLTXModel`. Separate loading,
  conditioning, denoising, and output stages in Core. Preserve Core imports
  and checkpoint-loading APIs, and enforce an independent model test boundary.

- Extract Gemma model layers, caches, quantization, and MTP draft computation
  into `MereRunGemmaModel`. Split generator and model stages, and isolate
  numerical regressions from Core. Existing Core imports retain public types.
- Fix Gemma shared-KV query positions and retain preceding sliding-window
  context during multi-token forward passes.

- Extract native Qwen text and vision-language layers into `MereRunQwenModel`.
  Split generator loading, prefill, decode, batching, and speculation into
  focused files, and add model regressions that build without Core. Existing
  Core imports retain the public Qwen types.

- Extract Qwen ASR, Qwen TTS, Parakeet, Sortformer, and shared KV caches into
  libraries that build without `MereRunCore`. Existing speech and Core imports
  retain compatibility exports and audio-input methods.
- Separate speech model layers, token decoders, prompt preparation, generation,
  and streaming output. Add isolated tests for recurrent state, batched windows,
  token timing, cached attention, waveform context, and checkpoint loading.
- Declare package targets separately to keep the expanded manifest compatible
  with the Swift 6.0 Linux compiler.

- Add `MereRunResidency` for shared cold preparation, concurrent model leases,
  exclusive media slots, and TTL/LRU eviction. Active leases and generation
  checks protect warm runtimes from stale unload decisions.
- Separate API command parsing, protocol contracts, HTTP serving, and runtime
  service composition. Model maintenance and non-streaming media requests use
  scoped admission; streaming producers retain explicit leases.
- Share file transcription plans, validation, execution, and typed outcomes
  between CLI and API adapters. `AudioCore` builds without C++ interoperability
  or inference dependencies; native executors unload temporary generators.
- When transcription policy switches from Parakeet to Qwen, select a compatible
  built-in model. Reject incompatible explicit local paths and nonpositive
  transcription token limits before loading. Remove API audio uploads after
  processing.

- Extract machine-wide reservations, request admission, and memory-pressure
  policy into the dependency-free `MereRunAdmission` library. Servers retain
  one machine reservation while their request queues manage local concurrency.
- Reject requests cancelled before admission or during pressure sampling before
  they take a request slot. Scoped operations release admission on every outcome
  and count cancellation separately from completion.

- Add the `MereRunModelKit` library for model metadata, storage locations, artifact
  verification, and installed lookup without inference dependencies. Existing
  Core imports and model-resolution APIs remain source-compatible; Core supplies
  catalog facts and runtime validation.

- Accept explicit `top_k` in supported native chat APIs and preserve model
  sampling defaults independently when clients override temperature or min-p.
- Add presence, frequency, and repetition penalty controls to Qwen-family API
  generation, including Ornith. Apply penalties consistently in serial,
  streaming, and batched sampling; use target-only decode for active penalties.

- Reuse Qwen-family CPU and GPU streams across completed requests. This bounds
  stream allocation by overlapping requests instead of accumulating command
  queues throughout a long-running API session.
- Reclaim reusable Qwen-family MLX buffers at 4 GiB during generation and at
  request boundaries. Growing agent conversations no longer retain disposable
  buffers until the device-wide memory limit approaches total system RAM.
- Preserve complete function parameter schemas in native API prompts, including
  nested properties, array items, enums, and constraints. Reject non-null, non-object
  parameter schemas instead of replacing them with an empty schema.
- Update the chat-template interpreter to preserve adjacent tool-result groups
  in official templates that use `loop.previtem` and `loop.nextitem`.

- Add opt-in durable image records with `image generate --run-dir` and
  `api serve --image-run-records`. Records separate requested and effective
  settings, retain input and output fingerprints, and distinguish terminal
  outcomes from process interruption. Use `run list`, `run inspect`, and
  `run retry` to inspect records and start a new run from resolved settings.

- Fix approved shell tools hanging on large output. Shell execution now drains
  output while running, retains up to 256 KiB, and stops the owned process group
  on cancellation or after five minutes. Code benchmark sandboxes use the same
  bounded process runner.
- Reconcile the capability catalog with every displayed CLI option group,
  including aliases, Boolean inversions, array values, positional arguments,
  static defaults, and enum choices. Catalog v1 adds backward-compatible
  positional `repeatable` metadata. Parity tests discover commands from the
  parser instead of a manual fixture list.
- Share image model selection, sampling, validation, adapter resolution, input
  preparation, and execution through Core. CLI preflight uses the same rules;
  unsupported combinations fail before loading weights, including reference
  images and LoRA adapters that a selected backend previously ignored. Typed
  Swift events distinguish success, failure, and cancellation and report the actual seed.
  Existing CLI output formats and API v1 defaults remain compatible.

- Refresh the bundled DwarfStar runtime to upstream `b6af0adf8ca9`, including
  session snapshot and native tool handling fixes. Preserve the DeepSeek V4
  Flash 0731 Q2 imatrix model pin and bundle the Iris decoder license.
- Laguna API requests now enable reasoning by default. Buffered streaming tool
  replies preserve `reasoning_content`, and buffered answers keep reasoning
  separate from visible message content.
- Qwen, Ornith, Laguna, Gemma 4, and Muse API conversations now pass assistant
  tool history to their native templates without injecting duplicate tool markup
  into message content.
- Streaming chat responses now send SSE keepalive comments while generation is
  buffered, preventing clients from timing out during long tool-call responses.

- Image generation and text chat preflights now report insufficient memory,
  disk headroom, and critical memory pressure as structured blockers alongside
  other request diagnostics. They no longer reserve inference permits or exit
  through the execution admission gate before producing their report.

- Publish the runtime libraries extracted from `MereRunCore`, `MereRunCLI`, and the
  audio targets as importable SwiftPM products: `MereRunModelKit`,
  `MereRunExecution`, `MereRunAdmission`, `MereRunResidency`, `MereRunTensor`,
  `MereRunDecode`, `MereRunKVCache`, `MereRunTextEncoder`, `MereRunGemmaModel`,
  `MereRunQwenModel`, `MereRunLagunaModel`, `MereRunLTXModel`, `MereRunH3Model`,
  `MereRunImageModels`, `MereRunAudioModels`, `AudioParakeetModel`,
  `AudioQwen3ASRModel`, `AudioQwen3TTSModel`, and `AudioSortformer`. Existing
  imports of `MereRunCore`, `MereRunCLI`, `AudioSTT`, and `AudioTTS` keep
  resolving these types through published re-exports.

## 0.51.1 - 2026-09-05

- fixed a `gate --all-installed` issue that rechecked required models only in
  the primary model store. Release smokes now use one verified inventory for
  planning and execution, including registered bindings, search roots, and
  compatible fallback models.
- fixed a Cosmos3-Edge issue that rejected its legacy
  `modular_model_index.json` file as an invalid Cosmos3-Super distilled
  configuration. The runtime decodes distilled scheduler metadata only when
  the typed `is_distilled` marker is `true`.

## 0.51.0 - 2026-09-05

This release rebuilds macOS Studio around persistent navigation, task, and
result workflows. It adds native FLUX.1, FLUX.2, and Cosmos3-Super image
generation, a Core ML provider for Parakeet transcription, resumable text LoRA
training, and offline guides for every managed model. It also hardens Qwen and
Ornith generation and expands the CLI's machine-readable contracts, progress,
and result receipts.

### Runtime

- fit Qwen-family vision inputs to the requested context by reserving text and
  generation tokens before image encoding. Oversized images are downsampled,
  and inputs that cannot fit are rejected instead of truncating image-token
  spans.
- fixed exact gathered Q4 expert execution for Qwen and Ornith, including
  Ornith's Q8 router gates. MTP prompt history is preserved in prefix-cache
  snapshots, and `model benchmark q38-verification` supports both managed Q4
  targets.
- fixed sampled Qwen-family requests retaining random state from another
  thread's GPU stream. Each request now owns its random state and applies its
  seed to both token sampling and MTP acceptance draws.
- upgraded the managed Ornith 1.5 Q4 bundle to Shisa's Ornith-distilled BF16
  MTP head, with higher measured draft acceptance and a 1.69 GB head component
  replacing the 4.38 GB shard. The target and vision weights are unchanged.
  Existing compact and legacy MTP indexes remain supported. Update an installed
  Q4 bundle with `mere.run model pull text-agent-ornith-35b-mlx-4bit --force`.
- stabilized repeated Qwen3.8 27B Q4 and Ornith 1.5 Q4 requests by keeping
  compiled activation graphs on each request's MLX stream. These managed
  targets also use asynchronous short decoder blocks and pipelined target
  decoding after permanent greedy MTP fallback. Draft-cost and block-size
  defaults are unchanged, and other models retain their scheduling defaults.
- fixed Gemma 4 full-attention cache growth for uneven prompt chunks. Growth
  now allocates space for the entire incoming chunk after trimming unused
  capacity, preventing MLX broadcast-shape crashes during prefill.

### CLI

- added `text train-lora --resume-from` for deterministic global-step
  continuation from matching
  optimizer-bearing checkpoints. Text checkpoints retain Adam moments in FP32,
  record the completed global step and recipe fingerprint, and reject model,
  dataset, configuration, layer-inventory, and tensor-shape mismatches. Legacy
  checkpoints require an explicit verified `--resume-step`.
- added `model list --json` with typed install inventory, usage terms, and
  declared context windows from installed model configurations. Human table
  output remains available by default.
- grouped all command capability options for Studio forms and assigned
  presentation tiers while preserving authored metadata.
- reconciled every capability's declared `output` with what the command
  actually writes, and gave the declaration two additive fields: `flag`, the
  option that carries the destination path, and `optional`, true when the
  artifact is written only if that flag is passed. `kind` now consistently
  describes a run that names no destination, so `speech transcribe`,
  `speech diarize`, `text embed`, `text anonymize`, `vision embed`,
  `vision ocr`, `vision face detect`/`embed`/`compare`/`batch`, `gate`,
  `eval run`, `eval promote`, `model optimize`, and `model benchmark vlm` read
  as the stdout runs they are, `vision pose` declares the JSON landmark file it
  always writes, `music realtime` declares the WAV it captures on request, and
  `image run-plan` declares the file the saved plan names rather than a run
  directory. `model optimize` also declares its `--output` option. The fields
  are additive, `mere.run catalog --json` omits them when unset, and contract
  and CLI tests prove every declared destination flag is one the command parses.
- added optional `default_value`, `group`, `tier`, `range`, and `depends_on`
  metadata to every option in the shared capability contract and populated it
  for the prompt-mode capabilities (`image.generate`, `text.chat`, `text.code`,
  `speech.synthesize`, `speech.transcribe`, `vision.inspect`, `vision.ocr`,
  `vision.caption`, `vision.ground`, `vision.segment`, `vision.track`,
  `music.generate`, `video.generate`, `sfx.generate`). The fields are additive,
  `mere.run catalog --json` omits them when unset, and a CLI test proves every
  declared default matches the ArgumentParser help.
- added `--receipt` to `image generate`, `video generate`, `music generate`,
  `sfx generate`, `speech synthesize`, `speech transcribe`, `vision ground`,
  `vision segment`, and `vision track`. It appends one final
  `{"event":"result","exit":0,"outputs":[{"path":…,"kind":…}]}` line to stdout
  after the unchanged human output, listing the primary artifact first and any
  sidecars (detections, masks, recipes, candidates, stems, timings) with a
  `role`. `--receipt` is rejected together with `--preflight`.
- extended `--progress-json` from `image generate` to `video generate`
  (MiniMax-H3 and Wan lanes), `music generate` (MiniMax Music 3 and Magenta
  RT2 lanes), `sfx generate`, and `speech synthesize`, using the same
  `{"event":"progress","stage":…,"step":…,"total_steps":…}` line under one
  convention: `step` is 0-based while a stage runs, every determinate stage
  ends with exactly one `step == total_steps` event, and `total_steps: 0`
  marks an indeterminate stage. The native LTX video lanes and the ACE-Step
  music pipeline expose no per-step callback and emit no events.

### macOS

- combined the sidebar toggle, task switcher, and panel controls in one header,
  preserving native window controls and adding Control-Command-S for the sidebar.
- added focused image inspection, linked comparison with changed settings,
  contextual continuation into another task, and source-run lineage.
- made task Command panels editable and preserved exact arguments through
  validation, execution, history, Rerun, and Vary, with fresh replay destinations.
- moved completion recording and serving monitoring to the app session;
  retained full task drafts and selected runs across navigation and relaunch,
  excluding credentials from saved session data.
- scoped Stop and Console logs to the selected job; restored per-turn model,
  system instruction, and preset when branching a conversation.
- added responsive specialist layouts, lazy result feeds, semantic text styles,
  and stronger secondary-text and selected-control contrast.
- stopped Analyze from showing stale results after input changes; labeled boxes
  when mask pixels are unavailable. Saved copies and Subjects tracking runs
  preserve earlier artifacts.

macOS Studio has been rebuilt around one navigation. Everything the CLI can do
now lives in a sidebar domain and a task inside it, reached the same way, and
nothing opens in a modal window on top of your work.

- replaced the sheets with **domains and tasks**. The sidebar lists fifteen
  domains in four groups — Create, Converse, Understand, System — and each
  domain's tasks sit in a segmented control at the top of the page. Models,
  Server, Runs, Plugins, Geospatial (now **Earth**), and every specialist lab
  are pages you navigate to rather than windows that cover the app, so you can
  leave one mid-run and come back to it. Go ▸ takes you to any domain with
  ⌘1–⌘9 and to any task of the one you are in.
- replaced the single result stage with a **feed**. Every run of a mode is a
  card, oldest at the top, newest above the composer: the prompt, the settings
  it ran with, its outputs, and Vary, Rerun, Use as input, Quick Look, Reveal,
  Copy, and Save to…. A run in flight has its own progress and Cancel on its
  own card, a queued run has Remove, and a finished run no longer yanks the
  selection away from whatever you were looking at — it shows a "New result"
  pill instead. A failure leads with the reason rather than a wall of stderr,
  and the log stays one click away.
- gave the input-first tasks their own layout. Vision ▸ Read, Find, Segment and
  Track and Audio ▸ Transcribe now show the answer beside the thing it is
  about: detection boxes drawn over the picture, masks composited on it, track
  spans under the video's scrubber, a timestamped transcript beside the
  waveform — with contextual next steps that carry your file into the next task.
- added the **inspector** (⌥⌘I) and removed the Options popover. Every setting
  is grouped into sections with a Reset each and a badge counting what you
  changed, with the rarely-used flags folded under Advanced. The two to four
  settings that matter most stay as chips under the prompt, and the two edit the
  same thing. Studio no longer shows CLI plumbing in either place.
- **saved generations where you can find them.** Runs now write to
  `~/Pictures/mere.run/<Domain>`, `~/Music/mere.run/<Domain>`, or
  `~/Documents/mere.run/<Domain>`, named after the prompt
  (`a-ceramic-coffee-mug-in-soft-morning-light-8812.png`) instead of into a
  hidden Application Support folder under a template id and a timestamp.
  Settings ▸ General takes one root that overrides all three. Existing library
  rows keep the paths they already recorded.
- made the **Library** browsable: a grid view beside the list, a kind filter
  (Images, Video, Audio, Text) and Favorites, real thumbnails per kind including
  video poster frames and audio waveforms, a hover star, rename in place, drag
  out to Finder, and ⌘/⇧ click to build a batch for Reveal, Save to…, and
  Delete. Delete now asks first and offers to move the run's files to the Trash.
- added the **Activity popover** on the status pill: every job running or queued
  anywhere in the app, with its progress and a stop control, so a model pull
  started in one domain is visible from another. The pill also reports how many
  jobs are running.
- gave every task a **Command view** (⌥⌘C): the exact command your settings
  build, option by option, with Copy, Open in Terminal, and Run. The Command
  Console window is now generated from the capability contract rather than
  hand-written per command, so it can run any `mere.run` command the CLI
  declares, and "Edit command…" on a library row reopens the exact command that
  run used.
- rebuilt **Chat** around a thread list of its own, with the model and system
  prompt on the thread header, Branch as well as truncate when you edit a turn,
  and each reply recording the model and speed it ran with. Code is a preset
  inside the same threads. Chat threads no longer clutter the media library.
- kept your work when you move: each prompt task remembers its own prompt and
  attachment, across task switches and across relaunches.
- **for CLI users:** the generation commands gained `--receipt`, which prints one
  final `{"event":"result",…}` line naming every file the run wrote and each
  sidecar's role, and `--progress-json` now covers video, music, sound effects,
  and speech as well as images. Studio uses both, so it stops guessing at output
  paths by polling the filesystem — and they are just as useful in a script.
- added `--lm-model` (music generate, analyze, and serve), `--h3-acceleration`,
  and `--audio-max-duration` (video generate) to the shared capability
  contract, so `mere.run catalog --json` and Studio agree with the CLI's
  ArgumentParser definitions. Studio's contract test now builds argv from
  maximal drafts and proves it reaches every flag the app can emit.

### Speech

- added a typed, opt-in Core ML provider for Parakeet file
  transcription and Mere-owned conversion tooling that pins the exact NVIDIA
  source revision, conversion environment, static input contract, and complete
  artifact closure. Schema v3 compiles the TDT decoder for the Neural Engine,
  preserves the 13 required tensors as a 69 MiB MLX fallback, and batches as
  many as 16 long-file windows per decoder call. The standalone package doesn't
  require the complete 2.3 GiB MLX checkpoint. MLX remains the default. The
  Core ML path is limited to non-streaming files and uses Mere's native
  Swift/Accelerate feature extractor.
- added `model benchmark parakeet-coreml`, which measures model load, feature
  extraction, encoder, decoder, alignment, merge, and total duration in one
  optimized resident process.

### Offline guides

- Added original recipes for 139 managed model IDs. Use
  `mere.run guide --model image-klein-9b` to read a guide or
  `mere.run guide --list-models` to list the model families.
- Added model search and variant selection to the Studio guide reader,
  alongside the command cookbooks. Each guide includes its sources and recipe
  validation status.
- Included the CLI guide resource bundle in packaged macOS apps. Reading guides
  doesn't depend on a development checkout or network connection.

### Image

- deduplicated Qwen Image Edit input and reference paths while preserving their
  first-seen order, so repeating the input with `--ref-image` doesn't apply the
  same conditioning image twice.
- added native Swift/MLX inference and resumable conversion tooling for
  NVIDIA Cosmos3-Super Text2Image 4-Step. The Q4 artifact pins the source
  revision, preserves the BF16 VAE and small projections, removes unused sound
  and language heads, records checksums and conversion provenance, and enforces
  the checkpoint's fixed stochastic four-step, no-CFG recipe.
- added the gated `image-flux1-dev` managed model with a separate Swift and MLX
  FLUX.1 runtime. The runtime loads the pinned BFL transformer, CLIP-L,
  T5-XXL, VAE, tokenizer, and scheduler components, uses the published
  28-step flow-matching profile, and requires explicit acceptance of the
  FLUX.1 dev Non-Commercial License v1.1.1.
- added ordered, independently scaled FLUX.1 LoRA stacks. The loader supports
  Diffusers and BFL target names and preserves FLUX.1 single-block projection
  targets, while incompatible FLUX.2 and Klein adapters fail shape validation.
- added the gated `image-flux2-dev` managed model for native Swift and MLX
  generation with FLUX.2-dev LoRAs. The install pins the authoritative BFL
  transformer, VAE, tokenizer, and scheduler, mounts a compatible 4-bit
  Mistral Small 3.2 text encoder, requires explicit acceptance of the FLUX
  Non-Commercial License and BFL Acceptable Use Policy, and uses the published
  embedded-guidance and empirical scheduler behavior.
- added ordered, independently scaled FLUX.2 LoRA stacks and the gated,
  checksum-pinned `flux2-dev-turbo-8step` adapter. Selecting the managed Turbo
  adapter applies its published eight-step sigma schedule and guidance default,
  so it can run alongside a local FLUX.2-dev style or subject LoRA.

### Release quality

- added exact Flash-Next verifier coverage for Q4 projection, QSA, PLE, and
  routed-MoE paths through widths 4, 8, 16, and 32. The production MTP default
  remains width 4.
- published Qwen and Ornith generation qualification reports with complete
  repetition ranges, serial and MTP comparisons, model and build provenance,
  and downloadable receipts. These reports separate shared-workstation
  observations from causal performance claims.

### Included pull requests

- exact release range: [#403](https://github.com/sawfwair/mere-run/pull/403),
  [#404](https://github.com/sawfwair/mere-run/pull/404),
  [#405](https://github.com/sawfwair/mere-run/pull/405),
  [#406](https://github.com/sawfwair/mere-run/pull/406),
  [#409](https://github.com/sawfwair/mere-run/pull/409),
  [#408](https://github.com/sawfwair/mere-run/pull/408),
  [#407](https://github.com/sawfwair/mere-run/pull/407),
  [#416](https://github.com/sawfwair/mere-run/pull/416),
  [#410](https://github.com/sawfwair/mere-run/pull/410),
  [#418](https://github.com/sawfwair/mere-run/pull/418),
  [#425](https://github.com/sawfwair/mere-run/pull/425),
  [#426](https://github.com/sawfwair/mere-run/pull/426),
  [#424](https://github.com/sawfwair/mere-run/pull/424),
  [#427](https://github.com/sawfwair/mere-run/pull/427),
  [#428](https://github.com/sawfwair/mere-run/pull/428),
  [#429](https://github.com/sawfwair/mere-run/pull/429),
  [#431](https://github.com/sawfwair/mere-run/pull/431),
  [#432](https://github.com/sawfwair/mere-run/pull/432),
  [#430](https://github.com/sawfwair/mere-run/pull/430),
  [#434](https://github.com/sawfwair/mere-run/pull/434),
  [#433](https://github.com/sawfwair/mere-run/pull/433),
  [#421](https://github.com/sawfwair/mere-run/pull/421),
  [#435](https://github.com/sawfwair/mere-run/pull/435),
  [#437](https://github.com/sawfwair/mere-run/pull/437),
  [#438](https://github.com/sawfwair/mere-run/pull/438),
  [#436](https://github.com/sawfwair/mere-run/pull/436),
  [#439](https://github.com/sawfwair/mere-run/pull/439),
  [#440](https://github.com/sawfwair/mere-run/pull/440),
  [#441](https://github.com/sawfwair/mere-run/pull/441),
  [#442](https://github.com/sawfwair/mere-run/pull/442),
  [#443](https://github.com/sawfwair/mere-run/pull/443),
  [#444](https://github.com/sawfwair/mere-run/pull/444), and
  [#445](https://github.com/sawfwair/mere-run/pull/445).

## 0.50.0 - 2026-09-01

This release adds native DiffusionGemma text generation and image-conditioned
Gemma 4 VLM LoRA training. It consolidates Ornith Q4 vision and MTP into one
managed bundle and moves Nemotron Omni to a standalone native checkpoint. It
also restores native Qwen Image Edit 2511 inference and fixes Studio video
playback and model-aware music admission.

### Runtime

- changed the managed Nemotron 3 Nano Omni BF16 installation to one standalone
  native MLX checkpoint. The published artifact stores every parameter once,
  includes a byte-level conversion receipt, and removes the first-run 58.75 GB
  expert-cache build while retaining compatibility with legacy local caches.
- made machine-wide music admission use managed checkpoint size: models at or
  below 16 GiB, including ACE-Step and Magenta RT2, now use the 6 GiB small-work
  headroom floor instead of the fixed 16 GiB standard floor. Larger music
  checkpoints and training retain their stricter admission classes.

### macOS

- linked AVKit explicitly into Studio so opening a generated or saved video no
  longer aborts while resolving `AVPlayerView`.

### Text

- consolidated the recommended Ornith 1.5 35B-A3B Q4 target, authoritative
  BF16 vision shard, and BF16 MTP draft head into one pinned
  `Sawfwair/Ornith-1.5-35B-A3B-MLX-4bit-Vision-MTP` snapshot. The Q4 managed
  pull no longer installs separate vision or MTP companions; validation now
  requires both embedded components.
- added image-conditioned LoRA training for `vision-chat-gemma4-12b` through
  `text train-lora`. The first target freezes the Gemma 4 vision stack and base
  language weights, then trains q/k/v/o language-attention adapters with
  assistant-token loss. Dataset-relative local images are decoded and included
  in the dataset fingerprint; the VLM path rejects remote, escaping, symbolic
  link, audio, video, multi-image, and batch-size-greater-than-one inputs.
- added native Swift/MLX text generation and OpenAI-compatible serving for the
  pinned DiffusionGemma 26B-A4B OptiQ snapshot. The dedicated runtime performs
  causal prompt caching and 48-step bidirectional block denoising, preserves
  the checkpoint's mixed 4-bit and 8-bit affine weights, and keeps image input
  disabled until the separate vision path receives real-checkpoint
  qualification. Diffusion generation now supports deterministic seeds,
  revision-aware progressive unmasking, denoising-step and work-throughput
  diagnostics, sorted expert routing, selected-token confidence without a full
  probability tensor, and resident graph warmup in API serving.

### Image

- fixed native `image-qwen-edit-2511-lightning` inference by admitting its
  manifest during image-generation preflight, aligning the Qwen 2.5 VL encoder
  with the checkpoint, removing duplicate vision-tower registration, and
  applying the required 1,000 timestep scale before sinusoidal embedding.

### Included pull requests

- exact release range: [#393](https://github.com/sawfwair/mere-run/pull/393),
  [#396](https://github.com/sawfwair/mere-run/pull/396),
  [#397](https://github.com/sawfwair/mere-run/pull/397),
  [#399](https://github.com/sawfwair/mere-run/pull/399),
  [#400](https://github.com/sawfwair/mere-run/pull/400), and
  [#401](https://github.com/sawfwair/mere-run/pull/401).

## 0.49.0 - 2026-08-31

This release adds native attention QLoRA training for LFM2.5, a complete
Flash-Next Q3 package with internal-SSD PLE staging, and 4-bit Ornith vision.
It also keeps Studio-managed CLI installations synchronized with their app
bundle.

### Runtime

- started Qwen3.8 Flash Next's disk-backed PLE row reads before the first
  decoder block and overlapped them with its nonblocking MLX evaluation. The
  activation-weighted Q3 profile keeps the same packed Q4 PLE rows,
  dequantization, model weights, activation precision, and vision input path.
- added `vision-chat-q38-flash-next-3bit-native-ple`, a complete immutable Q3
  checkpoint that requires no `model optimize` step. When its model store is
  external, mere.run verifies and stages only the 33 PLE-bearing safetensors on
  the internal SSD, then reuses that cache while all remaining files stay in
  the configured model store.

### Vision

- added vision support to `text-agent-ornith-35b-mlx-4bit` by combining its
  official 4-bit MLX target with the authoritative base checkpoint's 4.42 GiB
  vision shard and shared BF16 MTP companion. It is the recommended local lane
  for local image chat, API serving, agent use, and VLM, chat, and code
  benchmarks. Image requests remain target-only; text and code retain verified
  MTP speculation. The optional `vision-chat-ornith-35b` full-BF16 reference lane
  remains available. Both resize inputs to a watchdog-safe 65,536-pixel budget.

### Text training

- added attention-only QLoRA training and adapter loading for
  `text-chat-lfm25-a1b-8bit`, using a frozen affine 8-bit LFM2.5 base and the
  `mererun.lfm2.text-lora` manifest. The v1 target surface is limited to
  q/k/v/output attention projections and keeps convolution and MoE expert
  matrices frozen.

### macOS

- added versioned, fingerprinted receipts for Studio-managed CLI installations.
  Studio validates a staged payload before atomically activating it, preserves
  rollback behavior, and synchronizes owned installations at startup without
  replacing external or unowned CLI installations.

### Release quality

- let debug app-bundle builds reuse the Swift package build from the main gate.
  Release bundles retain checkout-path sanitization and private-path checks.

### Included pull requests

- exact release range: [#387](https://github.com/sawfwair/mere-run/pull/387),
  [#388](https://github.com/sawfwair/mere-run/pull/388),
  [#389](https://github.com/sawfwair/mere-run/pull/389),
  [#390](https://github.com/sawfwair/mere-run/pull/390), and
  [#391](https://github.com/sawfwair/mere-run/pull/391).

## 0.48.0 - 2026-08-31

This release makes every public CLI capability first class in macOS Studio,
including geospatial workflows, model-location management, benchmarks, live
transcription, vision serving, and signed-plugin operations. It also makes the
terminal CLI installer self-repairing for app releases whose runtime payload
was incomplete.

### macOS

- expanded Studio's exhaustive command contract from 101 to 127 commands and
  added dedicated surfaces for Geospatial Lab, model-store locations, the full
  benchmark family, Listen Live, Vision Grounding serving, and signed-plugin
  details, execution, and rollback. New diagnostics exports remain bounded and
  secret-safe, while local MetricKit crash capture is opt-in.
- fixed Studio's Install CLI action to copy the bundled ONNX Runtime dylib
  alongside `mere.run` and to replace an existing CLI install, so rerunning the
  action repairs incomplete terminal payloads from earlier app releases.

### CLI

- exposed the 26 newly cataloged commands through `mere.run catalog --json`
  and let `mere.run vision serve` read `MERERUN_API_KEY` when `--api-key` is
  omitted, while preserving explicit-argument precedence.

### Documentation and release quality

- moved version-specific release history out of the README and added a guard
  that keeps the project overview evergreen.
- generalized signed-plugin acceptance coverage to derive each test bundle
  from its verified release manifest, then install, relocate, run, and validate
  that bundle through the production plugin store.

### Included pull requests

- exact release range: [#382](https://github.com/sawfwair/mere-run/pull/382),
  [#383](https://github.com/sawfwair/mere-run/pull/383),
  [#384](https://github.com/sawfwair/mere-run/pull/384), and
  [#385](https://github.com/sawfwair/mere-run/pull/385).

## 0.47.0 - 2026-08-29

This release brings FastH3 VSA DataFree to Apple Silicon with a self-contained
managed Q8 package and a fused MLX Metal execution recipe. It also moves LTX
2.5 to immutable inference-only native packages and adds the pinned MiniMax-H3
LightX2V 8-step adapter with source-bound AdaLN caching.

### Video

- moved both managed LTX 2.5 downloads to immutable inference-only MLX
  distributions whose BF16 transformers are already stored in mere.run's
  native module-key layout. Distilled retains its bundled Q4 Gemma 4 text
  tower, while Full retains BF16 text and every full/dev parity component.
  Fresh installs no longer keep official transformer files beside generated
  native optimization copies, and `model optimize` treats a pre-keyed package
  as already optimized.
- added the checksum-pinned LightX2V MiniMax-H3 FL2VA Turbo 8-step v1.0
  768p adapter as `minimax-h3-lightx2v-8step-v1-768p`. The runtime selects
  eight model evaluations, video and audio shifts 6/3, and the artifact's
  embedded alpha 8. Refreshed compact BF16 and Q8 artifacts include an exact
  nine-point shifts-6/3 AdaLN table generated from the pinned official source
  on MLX Metal. The refresh receipt proves source-range and baseline-table
  tensor closure; custom schedules still disclose interpolation as not
  bit-exact.
- added native Metal execution for FastVideo FastH3 VSA DataFree, including its
  exact four-evaluation sampler, 64-token sparse video attention, compression
  gates, and source-bound AdaLN cache. The dedicated
  `video-minimax-h3-fasth3-vsa-datafree-mlx` model packages every supported
  inference asset behind one explicit license-accepting pull. Its published
  package premerges the student into an affine Q8/group-64 transformer and
  stores the compression gates in Q8. Prepared geometry and compact selected
  route tables reduce VSA traversal work on Metal without changing the released
  90% video-key sparsity contract. Managed affine Q8 FastH3 roots also select
  a combined Metal recipe that fuses attention AdaLN, the post-attention gate
  and AdaLN, Q/K normalization and rotary embedding, FC1 and SwiGLU, and FC2.
  The MLP kernels preserve the live Float32 activation stream with Float32
  SIMD-group matrices. At 89,188 rows on an M4 Max, an exploratory
  real-checkpoint run measured the FC1 and FC2 stages at 1.079x and 1.085x the
  correct chunked portable path. FC1 relative L2 was `3.82194e-8`, and FC2 was
  bit-identical. The fused FC1 avoids a 9.53 GiB intermediate that exceeds the
  portable path's 4 GiB addressing boundary. The compiled runner materializes
  the 4.76 GiB compact activation before FC2 when that activation exceeds
  4 GiB. The installed 50-block gate dispatched all five selected stages
  without fallback and stayed below `0.0012` relative L2 for both output
  modalities.

### Included pull requests

- exact release range: [#378](https://github.com/sawfwair/mere-run/pull/378),
  [#379](https://github.com/sawfwair/mere-run/pull/379), and
  [#380](https://github.com/sawfwair/mere-run/pull/380).

## 0.46.1 - 2026-08-29

This corrective release restores the advertised vision and video contracts
that the full installed-model release gate caught before v0.46.0 publication.

### Text

- fixed `vision-chat-q38-27b-4bit` image inference by mounting the pinned
  official Qwen3.8 vision configuration and first indexed weight shard under
  `vision/`. The optimized EigenLabs language target and its MTP companion
  remain unchanged.

### Video

- fixed LTX 2.3 text-to-video and audio-to-video checkpoint loading by matching
  that release's biased video feed-forward layers. LTX 2.5 retains its
  bias-free layer layout.

## 0.46.0 - 2026-08-29

This release expands Qwen3.8 Flash Next with long-context QSA, a smaller
activation-weighted Q3 profile, and memory and correctness hardening. It also
adds image-aware external evaluation packs, verified signed plugin-bundle
installation, and faster Qwen3.8 27B MTP decode.

### Evaluation

- added manifest-declared local image inputs and structured JSON object
  responses to external evaluation packs. Validation pins image bytes into the
  pack identity, rejects undeclared or unreferenced images, and rejects
  unsupported manifest and case fields instead of silently ignoring them.

### Text

- accelerated Qwen3.8 27B Q4 greedy decoding with an adaptive MTP companion,
  serial-exact affine-Q4 verification, and verification-state rollback. In a
  real-checkpoint run with 521 prompt tokens and 128 output tokens, adaptive
  decode measured 49.3979 tokens per second versus 24.8290 target-only, with
  exact greedy output parity. BF16 MTP remains opt-in.
- added an ungated activation-weighted Q3/group-64 Flash-Next profile from the
  pinned BF16 checkpoint. Eligible non-expert matrices remain Q4, including
  Q4/group-32 n-gram storage. The 89.67 GB managed pull requires explicit Qwen
  Community License 1.0 acceptance. On a 128 GiB Apple Silicon host, the
  candidate passed 58 of 61 bounded cases by exact expected output; the three
  misses matched the published Q4 control. Candidate and Q4 outputs matched on
  all 16 sealed holdout cases, including eight image and OCR cases. The holdout
  peak was 62.1 GB for Q3 and 77.2 GB for Q4, with no swap growth. These results
  don't establish general quality or BF16 parity.
- fixed Qwen vision loading for affine-quantized position embeddings and
  linear layers, including the Flash-Next Q4 checkpoint. Vision loading now
  reads only indexed vision tensors and skips language-only shards.
- fixed sharded model loading to use each tensor's file assignment in the
  safetensors index. Duplicate or unindexed tensors in another referenced
  shard no longer overwrite the selected weights.
- aligned Flash-Next GDN query/key normalization with the reference FP32
  sum-of-squares calculation, avoiding an intermediate BF16 rounding. Other
  Qwen architectures retain their existing normalization path.
- qualified the mixed Flash-Next checkpoint at 64k and 128k for retrieval,
  prompt-cache replay, follow-up isolation, and MTP/serial agreement on an
  M4 Max with 128 GiB. Observed peak footprints were 53.1 and 59.9 GiB with
  no swap growth. Exact OCR remains unqualified; these bounded checks do not
  establish general model quality or a throughput claim.
- fixed Flash-Next verification attention using different arithmetic from
  one-token decoding, including blocks crossing the dense/QSA boundary.
  Attention now follows each token's causal history while projections and
  expert work remain batched; added short-history and boundary regressions.
- moved Flash-Next's PLE n-gram table to read-only disk-backed lookup using
  existing model shards, keeping roughly 29.8 GiB out of persistent MLX
  allocations. Selected packed rows retain MLX's existing dequantization.
  QSA now caches completed pooled keys and processes only new blocks, with
  prefix-fork and rejected-draft rollback coverage. These changes do not by
  themselves qualify longer contexts or establish a decode-throughput claim.
- fixed affine KV-cache reconstruction for padded multi-head histories by
  materializing contiguous packed inputs before Metal dequantization. Added
  long-history round-trip and fork-content checks. Flash-Next expert routing
  now retains FP32 probabilities through selection and normalization before
  restoring the model dtype.
- fixed normal, static, and affine KV-cache forks sharing mutable MLX array
  wrappers after no-op dtype casts. Qwen's compiled delta-decay calculation
  also keeps head width dynamic when different model configurations share a process.
- added MTP-aware prompt-cache reuse for Flash-Next: target and draft history
  are checkpointed together, and draft priming proceeds in bounded blocks during
  prefill instead of retaining the entire prompt's hidden history. Restored its
  three-proposal default independently of dense Qwen3.8 27B. Flash-Next
  retains only final/semantic prefill checkpoints and reclaims disposable MLX
  buffers at 4 GiB during prefill, decode, and exact prompt replay without
  dropping live model or prompt-cache state. Fixed rejected drafts leaving Flash-Next's PLE
  n-gram and convolution histories ahead of the accepted prefix. Also fixed
  measured arithmetic differences in unaligned affine-Q4, Flash-Next BF16
  projections including its output head, and FP32 QSA scoring; full-checkpoint
  serial parity and 32k/64k/128k cached-turn qualification are separate opt-in checks.
- fixed Flash-Next vision patch-embedding bias initialization to match its
  checkpoint, and preserved original token IDs for PLE during image-embedding
  prefill. Vision rotary coefficients retain FP32 precision until Q/K rotation.
  Added opt-in installed-model checks for vision weight coverage,
  color/shape recognition, OCR, and image ordering.
- added native Qwen3.8-Flash-Next QSA selection beyond the former 2,048-token
  prompt-plus-generation cap. Learned compressed-block scoring selects causal
  history for both target attention and the bundled MTP head. Query tiling and
  chunked MTP priming bound temporary allocations; indexer state follows prefix
  forks, rejected-draft rollback, and ragged batching. Existing model packs
  already include the required weights. `--context-size` can use the checkpoint's
  262,144-token architectural limit, subject to memory; this is not a full-262k
  qualification on the 128 GB mixed-model profile.

### Plugins

- added verified installation, execution, and rollback for signed macOS Apple
  Silicon plugin bundles. Before atomic activation, the CLI validates the
  pinned Ed25519 publisher, package identity and expiry, archive size and hash,
  contained paths, Developer ID and notarization policy, and plugin manifests.
  Catalog URLs remain unchanged until compatible immutable bundles are
  published and tested end to end.

### Included pull requests

- exact release range: [#368](https://github.com/sawfwair/mere-run/pull/368),
  [#371](https://github.com/sawfwair/mere-run/pull/371),
  [#372](https://github.com/sawfwair/mere-run/pull/372),
  [#373](https://github.com/sawfwair/mere-run/pull/373),
  [#374](https://github.com/sawfwair/mere-run/pull/374), and
  [#375](https://github.com/sawfwair/mere-run/pull/375).

## 0.45.0 - 2026-08-26

This release adds native Qwen3.8 Flash Next inference with qualified mixed-Q2/Q4
and Q4 MLX distributions and verified MTP acceleration. It also makes LTX 2.5
generation substantially more memory-bounded and keeps model inventory fast on
large or externally linked stores.

### Text

- added pinned mixed Q2/Q4 and Q4 MLX distributions of
  Qwen3.8-Flash-Next. The native Qwen4Exp text path implements four-stream
  hyper-connections, PLE n-gram embeddings, grouped normalization, sigmoid
  gated-delta output, and exact short-context attention. The mixed artifact is
  the qualified 128 GB Mac profile; the larger Q4 artifact is cataloged for
  machines with more memory. Both pulls require explicit acknowledgement of
  the Qwen Community License 1.0, and `model pull` now accepts the clearer
  `--accept-license-terms` spelling as an alias for
  `--accept-model-license`. Until QSA selection is integrated, Qwen4Exp fails
  closed when prompt plus requested generation exceeds its 2,048-token indexer
  budget and image input remains unqualified. The bundled one-layer MTP path is
  enabled by default for greedy decode, preserves exact target verification,
  and measured 1.43–1.78x faster decode on the mixed checkpoint; set
  `MERERUN_Q35_MTP_SPECULATION=0` for a target-only comparison.

### API

- fixed `GET /v1/models` latency on large or externally linked model stores by
  sharing one shallow fast inventory across chat and companion discovery instead
  of repeatedly validating every installed runtime.

### Video

- reduced LTX-2.5 image-to-video memory pressure with a public, pinned,
  self-contained distilled distribution: the video pipeline remains BF16 while
  the bundled Gemma 4 language tower uses MLX affine Q4. One accepted model
  pull now installs every runtime component without downloading the original
  BF16 text tower or asking users to quantize locally. Runtime releases the text
  encoder and image VAE as soon as their conditioning tensors are materialized.
  Set `MERERUN_LTX_MEMORY_TRACE=1` to report MLX allocator use at the major
  generation phases.
- fixed LTX convolutional-VAE decode admission to account for the large
  temporary Metal working set of late 3D convolutions. Standard distilled
  generation now automatically decodes long or high-resolution clips in
  overlapped temporal tiles instead of attempting a full-frame decode that can
  exhaust unified memory.

### Included pull requests

- exact release range: [#365](https://github.com/sawfwair/mere-run/pull/365),
  [#366](https://github.com/sawfwair/mere-run/pull/366),
  [#367](https://github.com/sawfwair/mere-run/pull/367), and
  [#369](https://github.com/sawfwair/mere-run/pull/369).

## 0.44.0 - 2026-08-25

This release expands native text, image, and music inference with LFM2.5
DSpark acceleration and QAD models, SenseNova U1.5 generation, and a local
MiniMax Music 3 composer with mixed quantization. It also hardens tool calling,
text SFT schema parity, and long-running API inference.

### Audio

- added split MiniMax Music 3 quantization tiers: `q8-lm` and `q4-lm`
  quantize only the 8B global language model while retaining the residual-depth
  decoder in BF16. Legacy whole-autoregressive `q8` and `q4` remain available;
  profile schema 3 and recipe schema 7 record the resolved precision of both
  components.
- added an opt-in MiniMax Music 3 local composer that plans a bar-aware song
  timeline, writes lyrics and the structured three-part caption with native
  constrained-JSON chat models, preserves supplied lyrics, and saves typed
  composition and lyric-preflight provenance. Duration-aware lyric checks warn
  by default and can be made strict without silently forcing an EOS floor.
- added reproducible MiniMax Music 3 experiments for AB2 flow integration,
  autoregressive CFG cutoff, and flow CFG cutoff across the CLI and speech API.
  Euler and full CFG remain unchanged defaults, and recipes plus profiles record
  every experimental setting.
- fixed MiniMax Music 3 optimized, Q8, and Q4 lyric drift by preserving the
  released full-vocabulary categorical layout behind the compact semantic head
  and keeping the eight-token residual-depth decode on its seeded-parity path.
  Installed 250-frame vocal renders now transcribe the requested opening lyric
  across all three compact modes.

### Image

- added the official BF16 SenseNova U1.5 8B-MoT checkpoint as a pinned managed
  model. Its native Swift/MLX runtime implements the dual-expert Qwen3 stack,
  raw-pixel flow matching, resolution-scaled noise, shifted Euler sampling,
  text CFG, and multi-image instruction editing without Python or an external
  VAE.
- reduced SenseNova U1.5 denoising overhead by reusing invariant timestep and
  guidance tensors across the sampling loop without changing generated output.

### Text

- fixed tool-use SFT parity for Gemma 4, Laguna, and Inkling by carrying typed
  tool schemas into native training templates, training on typed assistant
  tool-call targets, fingerprinting complete messages and schemas, and
  deduplicating complete controller states instead of first-user text.
- fixed Nemotron 3.5 Lightning function calling across native chat and
  `api serve`: the runtime now parses the checkpoint's Qwen-style XML protocol,
  stops final-target and DSpark decoding after the first complete call when
  parallel calls are disabled, removes protocol markup from visible content,
  validates emitted calls against the advertised schema, and reports OpenAI
  `finish_reason: "tool_calls"`. Canonical managed-model IDs now resolve to the
  same installed path during real server startup that preflight reports, and
  native requests preserve `tool_choice` and `parallel_tool_calls` policy.
- fixed Gemma 4 Turbo API timeout behavior by warming its first graph before
  readiness, keeping serving KV full precision unless explicitly quantized,
  sorting large NVFP4 expert batches like the upstream sparse path, propagating
  client disconnect cancellation, keeping runtime status responsive during
  inference, and reporting startup, TTFT, prefill, decode, throughput, token,
  cancellation, and slot-release telemetry.
- added pinned LiquidAI DSpark companions for LFM2.5 1.2B Instruct, 2.6B,
  and 8B-A1B. The native Swift/MLX runtime captures five configured target-layer
  outputs, runs the non-causal diffusion draft block, drafts
  nine tokens, verifies them against one target forward,
  and uses target-authoritative verification with partial attention and
  recurrent-state rollback instead of replaying rejected blocks. Managed pulls install the
  matching licensed sidecar, while
  `text chat --stats` reports acceptance, verification, recovery, and adaptive
  fallback counters.
- added the exact BF16 `LiquidAI/LFM2.5-1.2B-Instruct`, `LFM2.5-2.6B`, and
  `LFM2.5-8B-A1B` targets required by their trained DSpark assistants. Existing
  4-bit and 8-bit LFM2.5 variants remain target-only so quantized hidden-state
  drift cannot silently reduce acceptance or change the intended pairing.
- added pinned QAD Q4_0 MLX models for LFM2.5 1.2B Instruct and 2.6B, including
  deterministic conversion tooling, managed pulls, validation, memory guidance,
  CLI documentation, and iOS Studio selection. QAD is presented as quantized
  accuracy recovery at a 4-bit footprint rather than a runtime speed claim.

### Maintenance

- removed stale implementation-roadmap documents after their shipped behavior
  moved into the codebase and maintained documentation.
- updated the GitHub Actions cache dependency from v4 to v6.

### Included pull requests

- exact release range: [#354](https://github.com/sawfwair/mere-run/pull/354),
  [#355](https://github.com/sawfwair/mere-run/pull/355),
  [#356](https://github.com/sawfwair/mere-run/pull/356),
  [#357](https://github.com/sawfwair/mere-run/pull/357),
  [#358](https://github.com/sawfwair/mere-run/pull/358),
  [#359](https://github.com/sawfwair/mere-run/pull/359),
  [#360](https://github.com/sawfwair/mere-run/pull/360),
  [#362](https://github.com/sawfwair/mere-run/pull/362),
  [#336](https://github.com/sawfwair/mere-run/pull/336),
  [#361](https://github.com/sawfwair/mere-run/pull/361), and
  [#363](https://github.com/sawfwair/mere-run/pull/363).

## 0.43.0 - 2026-08-20

This release adds native multimodal embeddings for shared text, image, and
mixed-media retrieval with Qwen3-VL. It also hardens optimized Parakeet live
streaming and removes private build roots from packaged diagnostics.

### Multimodal embeddings

- added `vision embed`, a generic native Swift/MLX Qwen3-VL embedding command
  for text, images, and mixed JSON records. The managed
  `vision-embed-qwen3-vl-2b` model pins the official BF16 checkpoint, emits
  normalized vectors with stable caller IDs, supports Matryoshka dimension
  truncation, and keeps indexing, match thresholds, reranking, and tracking in
  the consuming application.

### Parakeet live streaming

- constructed and evaluated Parakeet models inside task-safe MLX stream scopes,
  and kept prepared live decoding on explicit CPU and GPU streams across
  executor hops. Release and installed-model gates now exercise real Parakeet
  streaming, while packaged diagnostics remap private build roots and packaging
  rejects unexpected path leakage.

### Included pull requests

- exact release range: [#351](https://github.com/sawfwair/mere-run/pull/351)
  and [#353](https://github.com/sawfwair/mere-run/pull/353).

## 0.42.0 - 2026-08-20

This release expands mere.run's native model lineup with official Ornith 1.5,
Muse Glimmer DFlash2 acceleration, and multimodal Nemotron 3 Nano Omni. It also
adds portable external evaluation packs, publishes fused benchmark references,
hardens iOS Studio downloads and runtime residency, ships compact MiniMax-H3
BF16 and Q8 packages, and brings the Apple app sources under one `apps/`
layout.

### Apple app layout

- grouped the open-source macOS and iOS clients under `apps/`, with their
  platform sources, tests, assets, XcodeGen manifest, contributor documentation,
  package paths, build scripts, and CI references moving together. Maintainer-only
  signing, notarization, archive export, and upload automation remains in the
  private release-tools repository.

### Ornith 1.5

- added pinned official 4-bit, 6-bit, and 8-bit MLX targets alongside the
  existing BF16 target. `model capabilities` now reports explicit
  speed/balanced/quality choices for the machine's unified-memory tier.
- made every Ornith 1.5 MLX pull install one shared, pinned MTP head from the
  authoritative base checkpoint. The native runtime discovers that companion
  for verified speculative decoding instead of duplicating it per quant. Q4
  validation measured 52.5-63.2% draft acceptance and up to 41.95 decode tok/s,
  a 37% paired uplift, so Ornith enables verified MTP from short prompts while
  Qwen3.6 retains its separate long-context threshold.
- bounded fused routed-expert preparation to one decoder layer at a time and
  release the unfused gate/up arrays after each evaluated stack, preserving the
  fused fast path without a model-wide second resident copy.
- upgraded `text-agent-ornith-35b-mlx` from a local-only Ornith 1.0 Q4
  conversion target to Ornith's pinned public 1.5 35B-A3B BF16 MLX snapshot.
  Explicit `model pull` now installs the official 64.6 GiB checkpoint, while
  runtime auto-download remains disabled for this large model.
- updated the managed manifest, 262K context metadata, and machine guidance
  for the BF16 payload: 96 GB unified memory is the minimum and 128 GB is
  recommended.
- documented the MIT license declared by the authoritative
  `ornith-ai/Ornith-1.5-35B-A3B` base checkpoint for the official MLX
  conversion.
- restored MLX's core `dot.metal` kernels to the vendored AOT library and made
  metallib verification reject missing FP32, FP16, or BF16 dot-product symbols.
  This fixes the BF16 checkpoint's first-load Metal failure.

### External evaluation packs

- added the public `MereRunEvaluation` contract and `eval pack validate`,
  `eval run`, and `eval promote` lifecycle for content-addressed external
  text-chat evaluation packs. Runs support matched model, prompt, and adapter
  arms, repeated sampled and deterministic profiles, logprob calibration,
  exact-plan checkpoint/resume, typed gates, and promotion receipts.
- kept pack questions, prompts, scorers, and release criteria in their owning
  repositories. The public tree contains only a synthetic contract fixture,
  and its boundary check rejects other bundled packs while allowing private CI
  to inject organization-owned marker lists from outside the repository.
- pinned adjacent native text-LoRA training provenance without serializing
  training examples or machine-local paths. External scorers require explicit
  authorization, execute without a shell in a reduced environment, and are
  bounded by timeout and output validation.

### Fused benchmark references

- published completed Comprehensive reference results for Qwen3.8 low
  reasoning, Laguna XS 2.1, and Nemotron Lightning. The frozen receipts retain
  exact runner, model, plan, and content hashes; the documentation distinguishes
  strict passes from partial scores and does not present the local results as
  upstream leaderboard claims.

### Muse Glimmer DFlash2

- added native Swift/MLX support for Inco's Muse Glimmer DFlash2 companion:
  nested configuration decoding, two-phase grouped dynamic causal convolution
  around assistant attention and MLP blocks, predecessor-aware sparse candidate
  selection, exact sparse rejection correction for sampled decoding, and
  published checkpoint-key normalization.
- made the immutable 5.54 GB
  `z-lab/Muse-Glimmer-30B-DFlash2` revision the managed companion installed
  with Muse Glimmer; existing original Meta DFlash and local Q4 companions
  remain compatible fallbacks. A real selective-Q4 check reached 17.01 tok/s
  and 67.7% acceptance versus 7.54 tok/s target-only decode. Its 64-token
  greedy output was byte-identical to the existing DFlash v1 path. Both
  speculative paths share MLX's pre-existing quantized block-verification
  rounding at an observed near-tie, so the implementation does not claim
  bit-exact equivalence to one-token execution.

### Nemotron Omni

- added a native Swift/MLX execution engine for NVIDIA Nemotron 3 Nano Omni
  30B-A3B Reasoning BF16: BF16 Nemotron-H text generation, C-RADIO v4-H image
  and video understanding, Parakeet audio understanding, local video sampling,
  media-aware OpenAI chat completions, source-bound expert caching, installed
  inference smoke coverage, and first-class catalog/runtime-pool support.

### Speech

- established a fresh task-local MLX default stream at the prepared Parakeet
  decode boundary and routed file and in-memory transcription through the same
  guarded path, fixing detached-task and generator-actor decode failures.

### iOS Studio

- fixed verified artifact downloads on Apple platforms to use the iOS
  Keychain-backed relay credential, including refresh, instead of falling back
  to CLI token-file and environment authentication.
- made browserless device-code pairing persist directly to the Keychain, so
  the newly paired relay is usable immediately instead of only after a restart
  migrated the credential.
- split associated-domain entitlements by configuration: Debug keeps Apple's
  developer-mode origin lookup while Release uses the production AASA CDN.
  The widget now inherits the containing app's version, and CI regenerates and
  release-builds the iOS project while checking both contracts.
- added explicit on-device runtime residency management: chat warmup is evicted
  after two idle minutes, while model/lane changes, backgrounding, memory
  warnings, and model removal unload chat and image state without interrupting
  active inference.
- made runtime release a deterministic state transition that rejects new work
  while unloading, and added unit coverage for deferred release, repeated
  release requests, and inference completion.
- bounded Live Activity polling to one task per job with exponential failure
  backoff, terminal failure handling, and cancellation when the relay unpairs.
- made run-artifact refresh transactional: a complete verified refresh replaces
  the prior local result atomically, while a failed refresh preserves the last
  verified copy.
- made execution privacy text reflect the selected on-device, direct-machine,
  or hosted-relay lane instead of applying a local-only claim to every route.
- kept the unused llama.cpp binary dependency macOS-only, added a clean arm64
  Release-footprint audit, and set an 80 MiB CI ceiling for the main iOS
  executable, making growth in the broad `MereRunCore` dependency closure
  visible ahead of a narrower mobile-runtime extraction.

### Model downloads

- fixed Hub download progress freezing at zero on iOS: the Swift-concurrency
  `URLSession.download(for:)` convenience never delivers `didWriteData`
  there (macOS happens to), so multi-gigabyte pulls looked hung while bytes
  flowed. Downloads now run as classic delegate-driven download tasks, which
  report byte progress on every platform; behavior on macOS and Linux is
  unchanged. The iOS app surfaces failures in Chat's on-device row and shows
  absolute megabytes instead of a percent that rounds to zero for most of a
  large pull.
- moved iOS model payloads onto one fixed system background session, with
  deterministic task identities, durable completed-file staging, relaunch
  reattachment, app-container-relocatable destinations, cross-host credential
  stripping, and a persisted pending install queue. Background delivery returns
  through the application delegate; ordinary model pinning, byte-count checks,
  receipts, and final validation still gate installation. Abandoned staging is
  included in model-storage garbage collection after its safety grace period.
- made unmetered, unconstrained Wi-Fi the default for new iOS model downloads,
  with an explicit cellular/expensive/constrained-network opt-in persisted per
  pending install so relaunch reattachment preserves the user's choice.

### MiniMax-H3 compact BF16 and Q8

- replaced the FL2VA BF16 transformer's mounted third-party overlay with a
  single-root, official-source compact BF16 package and added the managed
  `video-minimax-h3-fl2va-8bit-mlx` affine Q8/group-64 quality fallback. The
  original Q4 ID remains available as an explicitly labeled legacy option.
- added source-bound exact AdaLN cache packs for all production schedules,
  evaluated by the native optimizer on MLX Metal and bound to official-source
  closure plus real 9-/21-point parity receipts. CUDA-built packs are rejected
  because BF16 GEMM reduction order is backend-specific. Activation-space dense
  and quantized LightX2V wrappers, global-slab QKV handling, and in-memory Larry
  AdaLN deltas avoid restoring the omitted projection weights. Compact BF16 and
  Q8 support FL2VA adapters; Q4 remains rejected and Ref2VA behavior is
  unchanged.
- added `model pull --cache-dir PATH`, source-revision freshness checks, and
  transactional managed replacement with rollback after final validation or
  alias-install failures. External cache use is explicit in preflight and
  reports that disconnecting the volume makes the model unavailable.

### Included pull requests

- exact release range: [#327](https://github.com/sawfwair/mere-run/pull/327),
  [#328](https://github.com/sawfwair/mere-run/pull/328),
  [#329](https://github.com/sawfwair/mere-run/pull/329),
  [#330](https://github.com/sawfwair/mere-run/pull/330),
  [#331](https://github.com/sawfwair/mere-run/pull/331),
  [#332](https://github.com/sawfwair/mere-run/pull/332),
  [#333](https://github.com/sawfwair/mere-run/pull/333),
  [#334](https://github.com/sawfwair/mere-run/pull/334),
  [#335](https://github.com/sawfwair/mere-run/pull/335),
  [#337](https://github.com/sawfwair/mere-run/pull/337),
  [#338](https://github.com/sawfwair/mere-run/pull/338),
  [#339](https://github.com/sawfwair/mere-run/pull/339),
  [#340](https://github.com/sawfwair/mere-run/pull/340),
  [#341](https://github.com/sawfwair/mere-run/pull/341),
  [#344](https://github.com/sawfwair/mere-run/pull/344),
  [#345](https://github.com/sawfwair/mere-run/pull/345),
  [#346](https://github.com/sawfwair/mere-run/pull/346),
  [#347](https://github.com/sawfwair/mere-run/pull/347), and
  [#348](https://github.com/sawfwair/mere-run/pull/348).

## 0.41.0 - 2026-08-18

This release puts mere.run on iPhone with a portable relay client, a full-width
creation surface, live chat and run activity, secure browser sign-in, direct
machine pairing, and the first on-device image and text model lineup. It also
accelerates native LTX 2.5, hardens Qwen3.8 and the MLX runtime, and introduces
reproducible fused evaluation with model-native confidence diagnostics.

### MLX v0.32.1 runtime refresh

- refreshed the maintained MLX and mlx-swift forks through upstream MLX
  v0.32.1. The Swift bridge now follows MLX's thread-local compile-cache API,
  preserves cross-executor compiled-function erasure, and no longer serializes
  unrelated compiled calls behind a process-wide lock.
- expanded the vendored Metal-library provenance contract to verify the exact
  mlx-swift revision, MLX fork revision, upstream release tag and revision,
  generated-kernel source digest, and bundled metallib digest before builds or
  runtime startup.

### LTX 2.5 video acceleration

- added source-bound native LTX 2.5 transformer and connector packs with
  streaming safetensors loading, resident video sessions, exact bounded Gemma
  connector prompt caching, and explicit timing reports.
- added shared compiled transformer execution, reusable positive-context
  guidance projections, and calibrated TeaCache controls with unified-memory
  admission and safe eager fallbacks. Exact eager execution remains the
  default wherever an optimization changes floating-point order or output.
- added a fused Metal DiffVAE 3D neighborhood-attention kernel with MLX
  fallback. The measured release proof retained sample-identical audio and
  reached 1.59x faster decode at 0.989548 video SSIM; a repeated resident
  prompt reused the exact cached connector result and completed 23.8x faster.

### Fused model evaluation and logprobs

- added versioned `model benchmark fused` Lite and Comprehensive suites. The
  Mere-owned manifest records source/version/original id, license and
  redistribution status, reference and content hashes, capability tags,
  difficulty, and selection rationale. Lite is a fixed 24-case stratified
  subset of every source family; Comprehensive contains 110 cases across 59
  chat/long-context, 21 code, 20 tool-use, and 10 vision cases. Chat includes
  explanation, rewriting, empathy, uncertainty, tradeoffs, planning,
  prompt-injection resistance, and constrained creativity—not only extraction.
  Reports expose lane, source, and capability breakdowns. A `fused-fixture`
  helper stamps and verifies canonical external-fixture hashes without loading
  a model.
- added a deterministic, license-aware importer and immutable source lock for
  the selected 35 HumanEval+, MBPP+, LiveCodeBench, BFCL, and LongBench cases.
  Normalized fixtures retain exact upstream revisions and source hashes while
  the datasets remain non-vendored. Typed scoring covers Plus tests,
  stdin/functional code, parallel and zero-call tools, QA-F1, ROUGE-L, and
  retrieval. Fixture work and fused dry-runs now bypass machine inference
  admission because they cannot load a model.
- made long fused runs interruption-safe: `--checkpoint` atomically records
  each completed case-trial, `--resume` requires an exact plan and installed
  model-manifest hash match, and `--case-trial-limit` yields cleanly after a
  bounded slice. Fused evaluation now refuses missing models instead of
  downloading them during a benchmark. Model preparation or generation
  failures preserve prior rows but leave the current row pending for retry,
  and reports expose explicit partial/complete progress. Receipt plans now bind
  the exact runner executable, host identity, resolved Python binary and
  sandbox backend, and preserve checkpoint creation/update timestamps.
- added 10 deterministic generated PNG vision fixtures and wired their image
  paths through the managed chat plan into the runtime request. OCR, chart,
  spatial, counting, document-layout, negative-evidence, multi-panel,
  dense-caption, and action-boundary cases now contain real image input. Exact
  image-byte hashes are included in provenance, and mutated image fixtures are
  rejected before any model loads.
- made fused quality runs sampled and model-native instead of greedy: Qwen3.8
  uses its published sampling across low/medium/xhigh reasoning tiers,
  Nemotron Lightning and Laguna use their published policies, and repeated
  trials are part of the suite contract. A separate opt-in native performance
  lane disables logprob capture and never contributes correctness scores.
- added opt-in final-target token diagnostics to native Qwen-family, Nemotron
  Lightning, and Laguna serial decode. Reports distinguish raw model and
  post-policy logprob, entropy, top-1/top-2 margin, low-confidence spans,
  calibration error, selective accuracy, fragile passes, and confident
  failures. Reasoning-token text is redacted from token capture.
- added OpenAI-compatible non-streaming chat logprob responses for those
  managed models, including standard token fields plus explicit raw/policy
  Mere diagnostics. Quality capture disables speculative decoding so MTP,
  DSpark, and DFlash draft distributions cannot be mistaken for target-model
  confidence.

### Workflow graphs

- workers now stream generation for `text.generate`: the node runs
  `text chat --stream` and emits throttled `node_output_delta` events whose
  message carries the accumulated text so far (added to the graph-event-v1
  schema), with reasoning stripped from the stored value to match the
  non-streamed contract. Serial execution only; deltas coalesce to the
  latest per node downstream.
- added `text.generate` to the built-in node catalog: single-turn text
  generation through `text chat` with prompt, optional system prompt,
  model, and sampling controls, returning the reply as a typed string
  output readable from the run manifest without artifact fetch.
- grew the built-in workflow node catalog across the batch-shaped command
  surface: `music.generate`, `sfx.generate`, `speech.synthesize`,
  `speech.transcribe`, `music.separate`, `music.transcribe`,
  `speech.diarize`, `vision.caption`, `vision.ocr`, `vision.geometry`,
  `vision.image-to-3d`, `audio.enhance`, `text.embed`, and
  `text.anonymize`, each mapping to its existing CLI command with typed
  inputs and digest-verified file or directory artifacts. Workers advertise
  the new kinds through the existing capability probe, so older workers
  reject jobs that use them at validation instead of at runtime.
  Interactive and resident surfaces (chat sessions, realtime music, live
  tracking, serving) stay outside the job vocabulary by design.

### iOS runtime enablement

- `MereRunCore` now builds for iOS: platform conditions gate the
  macOS-only Magenta RT2 binary and IOKit linkage, process-spawning paths
  (ffmpeg tools, the DS4 sidecar) compile out on iOS, the physical-footprint
  probe is scoped to macOS libproc, and the pinned mlx-swift revision
  advances to carry an iOS guard around the CPU JIT toolchain probe (Metal
  kernel sources unchanged; the vendored metallib stamp advances with the
  pin).

### Relay client and iOS

- added the direct lane: `mere.run relay serve` hosts the client-facing
  relay graph-job HTTP surface on the machine itself and runs submitted
  jobs there through the same worker runner — no broker, no cloud hop.
  Devices pair with a short-lived terminal code (bounded window, attempt
  limit, hashed token storage that survives restarts), jobs validate
  against the live capability probe at commit, and events, run manifests,
  and digest-verified artifacts serve from the run directory. The API is
  byte-identical to the hosted relay's, so `graph submit`, fetch, and the
  iOS app work unchanged over the LAN or a tailnet; the phone pairs
  through a new "Connect to a machine" lane and stores the bearer token
  in the Keychain.
- the iOS app signs in with the browser: Authorization Code + PKCE
  through `ASWebAuthenticationSession` against the broker's advertised
  `authorization_endpoint`, returning over an `https://mere.world`
  universal link, with tokens in the device Keychain
  (after-first-unlock, this-device-only) and a silent migration for
  existing file-stored device-grant credentials. The device-code flow
  stays available behind a footnote for browserless pairing.
  `MereRunRelayKit` gains `RelayAuthorizationCodeFlow`,
  a `RelayCredentialStorage` protocol with file and Keychain backends,
  and executor-level storage injection so refreshed tokens persist
  wherever the credential came from.
- restored the signed app's associated-domains and increased-memory
  entitlements, completing the `mere.world` universal-link/passkey binding and
  enabling the declared on-device Bonsai 27B chat memory budget.
- the on-device lane grows into a lineup: Bonsai 1-bit and Bonsai
  ternary image models join Klein nano behind a model picker in Create,
  and Chat gains a fully on-device option running Bonsai 27B 1-bit with
  streamed token deltas — download once, then prompts never leave the
  phone.
- artifact fetch streams downloads straight to disk on Darwin with
  post-transfer digest verification instead of buffering whole artifacts
  in memory.
- the iOS app renders generation live in Chat and run detail, starts a
  Live Activity for every submitted job (Dynamic Island progress,
  app-driven updates; push updates await relay APNs support), plays audio
  artifacts inline, speaks app-voice error copy, and gains an experimental
  on-device lane: FLUX.2 Klein nano installs through the managed store
  into the app sandbox and generates entirely on the phone.
- `RelayWorkflowExecutor` gains a public `manifest(jobID:)` accessor for
  run manifests, and the iOS app adds a Chat tab: multi-turn
  conversations threaded through stateless `text.generate` jobs with the
  same transcript rendering, character budgeting, and think-tag
  stripping as the macOS Studio.
- extracted the relay client into a new `MereRunRelayKit` library target:
  executor profiles and references, OAuth device-grant authentication, the
  relay graph-job and fleet HTTP client with digest-verified artifact fetch,
  the serialized workflow contract types, and shared SSE event-text
  normalization. The CLI consumes the library with unchanged commands,
  messages, and exit codes; job submission stays CLI-side with bundle
  materialization.
- added the iOS Studio scaffold under `ios/` — a relay client app (pairing
  via device grant, fleet view, run inbox, live run events, cancel/retry,
  verified artifact fetch) built on `MereRunRelayKit`, with the architecture
  and phasing documented in `docs/ios-studio.md`.

### Agents and Qwen3.8

- exposed Qwen3.8's native `low`, `medium`, and `xhigh` reasoning-effort
  profile through Pi, `text chat`, and the OpenAI-compatible API, including
  stable aliases for Pi's broader effort vocabulary.
- replaced delimiter/regex early stopping for Qwen XML tool calls with a
  bounded structural streaming parser. Literal closing-tag text inside
  parameter values no longer truncates a call, and adversarial streams cannot
  trigger unbounded reparsing.

### Qwen-family acceleration and serving

- added a macOS BF16 Metal kernel for the Qwen3.8 gated-delta prework used by
  MTP target verification. It is explicitly gated to target-verification
  forwards and sequence widths 3–9; decode and prefill retain the composed
  path. GPU parity is bit-exact at every claimed width.
- made Qwen-family decode routing request-aware: an eligible uncontended
  request may use MTP, while a request admitted alongside a waiting, running,
  or prefilling peer stays on continuous batching.
- made Qwen3.8 prefill live-headroom aware instead of selecting a wide chunk
  from total physical RAM. It retains the 1,024-token default and caps chunks
  at 512 below 16 GiB of reclaimable memory or under request contention; the
  explicit environment value remains a pressure-capped upper bound.
- made reusable MLX-buffer reclamation pressure-gated. Prefill clears only
  after a reclaimable cache crosses 90% of the MLX memory limit, and the API
  runtime clears reusable buffers before evicting a resident model.

### Attribution

- documented the Apache-2.0 provenance of the adapted Qwen GDN verification
  kernel in `THIRD_PARTY_NOTICES.md`.

### Included pull requests

- exact release range: [#316](https://github.com/sawfwair/mere-run/pull/316),
  [#317](https://github.com/sawfwair/mere-run/pull/317),
  [#318](https://github.com/sawfwair/mere-run/pull/318),
  [#319](https://github.com/sawfwair/mere-run/pull/319),
  [#320](https://github.com/sawfwair/mere-run/pull/320),
  [#321](https://github.com/sawfwair/mere-run/pull/321),
  [#322](https://github.com/sawfwair/mere-run/pull/322),
  [#323](https://github.com/sawfwair/mere-run/pull/323),
  [#324](https://github.com/sawfwair/mere-run/pull/324), and
  [#325](https://github.com/sawfwair/mere-run/pull/325).

## 0.40.1 - 2026-08-16

This patch release makes model health and discovery fast even when checkpoints
live in large or external stores. It separates availability from exact storage
accounting and keeps verification explicit.

### Model inventory

- split fast model availability from recursive storage accounting. `status` and
  `model list` now avoid referenced-size traversal by default, expose inventory
  completeness, duration, and verification state in status JSON, and reserve
  recursive referenced-size scans for `model list --measure-sizes` and the
  dedicated storage commands.

### Included pull requests

- exact release range: [#314](https://github.com/sawfwair/mere-run/pull/314).

## 0.40.0 - 2026-08-16

This release adds bounded native Falcon Perception batching, promotes the
Qwen3.8 MTP crown into the managed 4-bit runtime, and makes long-form MiniMax
Music 3 generation substantially more memory-bounded. It also refreshes the
owned MLX dependency chain and adds a guarded MiniMax-H3 Metal projection lab
without changing production H3 dispatch.

### Vision and API

- added bounded dense batching to the resident Falcon Perception vision
  service. The new endpoint performs one native MLX prefill/decode pass for up
  to 32 image-query pairs, returns ordered per-image hashes and detections, and
  preserves task-scoped CPU/GPU streams across asynchronous executor hops.

### Text runtime

- accelerated opt-in Qwen3.8 greedy MTP with committed target-history priming,
  a proposal-only compact vocabulary, fused draft-token selection, and
  acceptance-adaptive draft depth. Target logits remain authoritative for every
  emitted token, and sampled MTP retains its full-vocabulary probability path.
  A matched warm 256-token native run improved decode from 26.81 to 43.69
  tokens/second (`1.63x`) with identical visible output; a 64-token pair did not
  amortize MTP setup, so no short-generation speedup is claimed.
- aligned the managed Qwen3.8 27B 4-bit lane with the pinned MLX Fast reference
  target and its 4-bit/group-64 MTP head, while retaining Qwen's official
  Apache-2.0 license. Standalone bare-name MTP weights now load and normalize
  correctly instead of leaving an uninitialized proposal head.

### Music

- added an opt-in MiniMax Music 3 whole-song flow path that averages
  overlapping window velocities at every Euler step, bounded long-latent DAV
  decode, and a versioned stage-separated random recipe. Released sequential
  windowing and shared-stream seeded output remain the defaults.
- added mandatory MiniMax output-integrity validation for non-finite samples,
  silence, implausible peaks, and stereo-channel collapse. Schema 5 recipes
  record the measured peak, RMS, sample count, and collapse fraction.
- bounded optimized MiniMax autoregressive allocator growth by returning
  completed variable-length attention buffers every 64 frames. A matched
  forced 120-second Q8/draft render reduced peak physical footprint from
  110.20 GB to 23.78 GB with zero swaps and a byte-identical float32 WAV; the
  autoregressive stage changed from 144.75 to 151.05 seconds.
- accelerated bounded DAV decoding on the same 120-second fixture from 15.95
  to 9.43 seconds. The exact post-refresh replay remained byte-identical, while
  the full inference run was 6.8% slower, so no dependency-refresh speedup is
  claimed.

### Dependencies and research

- refreshed the owned MLX and mlx-swift revisions and rebuilt the vendored
  provenance-stamped Metal library from those immutable pins.
- added a lab-only BF16 MPP projection kernel candidate for MiniMax-H3 on
  current Metal 4 Macs. Production dispatch is unchanged; the practical-shape
  benchmark correctly refused a loaded host, so this release makes no H3
  performance claim from the candidate.

### Included pull requests

- exact release range: [#309](https://github.com/sawfwair/mere-run/pull/309),
  [#310](https://github.com/sawfwair/mere-run/pull/310),
  [#311](https://github.com/sawfwair/mere-run/pull/311), and
  [#312](https://github.com/sawfwair/mere-run/pull/312).

## 0.39.0 - 2026-08-15

This release completes Qwen3.8's native Pi-agent path, adds an inline Pi harness
for native hosts, and makes video preflight resolve managed adapters against an
explicit root. Together these changes make installed Qwen3.8 checkpoints
directly usable by `mere.run agent`, preserve typed tool calls end to end, and
keep packaged native-host lifecycles and adapter discovery deterministic.

### Agents and API

- registered the Qwen3.8 27B BF16 and MLX 4-bit lanes in the Pi agent catalog,
  using the native Qwen runtime and the existing tool-capable provider profile.
- added inline Pi launch, explicit working-directory selection, repeatable
  forwarded arguments, and native-host lifecycle handling. The harness registers
  the selected model directly, avoids catalog probes during startup, waits for
  actual admission before applying load timeouts, and terminates its API child
  when the parent exits.
- added native Qwen3.5/Qwen3.8 XML tool-call parsing with schema-aware JSON
  restoration for strings, arrays, booleans, numbers, and objects, plus early
  decode termination once a complete tool call is available.
- prevented parent and child agent/API commands from deadlocking on the same
  machine-inference admission permits.

### Video

- injected the managed-adapter root into video preflight analysis and resolved
  catalog adapter paths against that explicit root, including LTX 2.5 managed
  detailers.

### Included pull requests

- exact release range: [#305](https://github.com/sawfwair/mere-run/pull/305),
  [#306](https://github.com/sawfwair/mere-run/pull/306), and
  [#307](https://github.com/sawfwair/mere-run/pull/307).

## 0.38.0 - 2026-08-14

This release adds native Qwen3.8 27B vision, reasoning, coding, and experimental
multi-token-prediction lanes; substantially accelerates MiniMax Music 3; and
adds the published MiniMax-H3 Ref2VA Turbo adapter recipe. It also refreshes
mere.run's owned MLX dependency chain, centralizes served-model capability
metadata for the API and Pi agents, improves Studio model-download visibility,
and ships a redesigned documentation experience.

Large and restricted checkpoints remain explicit managed pulls with immutable
upstream revisions, license gates, and machine-admission guidance. Experimental
Qwen3.8 MTP stays opt-in; target-only decode remains the default.

### Studio

- enriched the Models browser with estimated checkpoint size, minimum unified
  memory, source publisher, current-machine compatibility, and determinate
  download progress from the existing CLI progress stream.

### Agents and API

- updated the Pi integration for the current `earendil-works/pi` packages and
  release feed, registered mere.run through Pi's native dynamic-provider API,
  and added a reusable package under `integrations/pi`.
- made `/v1/models` self-describing with additive task, tool-call, reasoning,
  modality, context/output-limit, and OpenAI-dialect metadata. Pi now exposes
  only models whose running API lane supports tools, maps model-specific
  thinking levels, and honors Muse reasoning effort.
- moved served-model capabilities into typed managed-model catalog profiles.
  API request validation, `/v1/models`, agent eligibility, and Pi's offline
  fallback now consume the same source of truth, with runtime limit settings
  applied only when describing the active server.

### Runtime

- added `vision-chat-q38-27b`, pinned to Qwen's official Apache-2.0
  Qwen3.8-27B BF16 checkpoint. The native Qwen-family runtime now exposes the
  dense 27B hybrid-attention model's text, code, and image understanding,
  published 262,144-token context, thinking and sampling defaults, complete
  generation EOS set, and Qwen3.8 image sizing. The 55.59 GB pull is explicit
  rather than an inference-time auto-download and is gated to 64 GB unified
  memory with 96 GB recommended. The coding benchmark accepts Qwen3.8 as an
  explicit model and scores only visible code after separating reasoning. The
  runtime can load the checkpoint's embedded dense MTP head for opt-in
  three-token greedy drafts. It remains experimental because BF16 multi-token
  verification can diverge from serial greedy decode; the default, sampled,
  and constrained requests retain the target-only path.
- added the separate `vision-chat-q38-27b-4bit` managed lane, pinned to LM
  Studio's 4-bit/group-64 MLX conversion. Its 19.47 GB composite pull mounts
  only Qwen's pinned final BF16 shard under `mtp/`, retaining the official MTP
  head and license without duplicating the 55.59 GB checkpoint. Target-only
  decode remains the default; `MERERUN_Q35_MTP_SPECULATION=1` enables the
  explicitly experimental fast path. A deterministic 24-task stride through
  the official HumanEval set scored 20/24 in both modes with the same failures;
  one failing case changed length by three tokens, so MTP remains opt-in rather
  than claiming exact greedy-output parity.
- refreshed the owned MLX and mlx-swift forks onto current upstream cutoffs,
  retained the scoped 1-bit, NVFP4, CUDA, stream-safety, and M4/H3 patches,
  made the generated NAX optimizations source-reproducible, and regenerated
  the provenance-locked Metal library from the new immutable revisions.

### Music

- accelerated MiniMax Music 3 on Apple Silicon with a reachable 16,385-row
  semantic head, fused QKV and gate/up projections, incremental residual-depth
  KV caches, cached rotary/zero conditioning, batched flow guidance, and fewer
  forced evaluations. The exact upstream graph remains available through
  `--performance-mode reference`; optimized BF16 is the default.
- added opt-in `q8` and `q4` group-64 affine turbo modes across the language
  and depth transformers. On an M4 Max, a matched 250-frame/30-step staged
  render measured 143.29 s in the 0.37.0 reference runtime, 105.46 s in optimized
  BF16 before the duration-floor correction, 52.66 s in Q8, and 51.40 s in Q4.
  A checkpoint gate measured Q8/Q4 semantic-logit cosine 0.99985/0.99166 and
  top-100 overlap 98/80 against optimized BF16. Whole-flow compilation and
  affine flow quantization were measured and rejected because both regressed;
  batched flow CFG beat the serial alternative by 6.0% on a matched probe. A
  strict three-minute Q8 render completed in 1,413.81 s with 4.50 GB process
  RSS (which excludes unified Metal footprint) and decoded to 180.268 s.
- verified `--performance-mode reference` end to end against a clean 0.37.0
  executable: matched 250-frame renders were byte-identical after PCM24 export,
  including deterministic dither.
- added `--minimum-duration` and `--min-frames` plus speech-request
  `minimum_audio_duration` and `min_new_tokens`. EOS remains masked through the
  requested floor, and second-based floors account for whole vocoder hops so a
  nominal 10-second request no longer decodes to 9.996 seconds.

### Video

- added the checksum-pinned LightX2V MiniMax-H3 Ref2VA Turbo 4-step v0.1
  adapter to `adapter pull`. The native Ref2VA path selects the published
  four-evaluation, video/audio shift 12/3, alpha-8 recipe and fuses its 312
  PEFT pairs after the managed INT8 transformer is admitted and expanded to
  resident BF16.

### Included pull requests

- exact release range: [#293](https://github.com/sawfwair/mere-run/pull/293),
  [#294](https://github.com/sawfwair/mere-run/pull/294),
  [#295](https://github.com/sawfwair/mere-run/pull/295),
  [#296](https://github.com/sawfwair/mere-run/pull/296),
  [#297](https://github.com/sawfwair/mere-run/pull/297),
  [#298](https://github.com/sawfwair/mere-run/pull/298),
  [#299](https://github.com/sawfwair/mere-run/pull/299),
  [#302](https://github.com/sawfwair/mere-run/pull/302), and
  [#303](https://github.com/sawfwair/mere-run/pull/303).

## 0.37.0 - 2026-08-13

This release adds two substantial native Apple Silicon runtimes: LiquidAI's
compact LFM2.5-VL 3B vision-language model and MiniMax Music 3 song generation.
It also completes the native Swift/MLX LTX 2.5 v1.2.0 inference family and fixes
fresh-checkout Dub-It loading against the official gated audio VAE and IC-LoRA.

The new managed checkpoints remain pinned to immutable upstream revisions and
retain their upstream license gates. MiniMax Music 3 and the full LTX 2.5 bundle
are intentionally staged for high-memory systems; neither silently downloads
at inference time.

### Vision

- added `vision-chat-lfm25-3b-8bit`, a pinned native Swift/MLX implementation of
  LiquidAI's LFM2.5-VL 3B 8-bit checkpoint. The existing `text chat --image`
  workflow now supports typed LFM2-VL configuration, SigLIP2 image encoding,
  smart resizing and patch packing, multimodal projection, visual-token
  prefill, model-aware defaults, capability reporting, and explicit LFM Open
  License acceptance without a Python or Transformers runtime.

### Video and audio

- added `music-minimax-music3`, a pinned selective MiniMax Music 3 checkpoint
  and native Swift/MLX song-generation runtime covering caption/lyric prompt
  normalization, Qwen3 semantic-code generation, residual RVQ depth decode,
  overlap-aware flow matching, and 44.1 kHz stereo vocoding. The approximately
  26.6 GiB managed pull is restricted, never auto-downloads at runtime, and
  requires explicit acknowledgement of the upstream community license.
- completed the MiniMax Music 3 public runtime contract with direct 25 Hz
  `--max-frames` limit control, staged or resident model loading, native 44.1 kHz or
  speech-compatible 32 kHz stereo WAV output, model-specific CLI guidance, and
  a non-streaming `/v1/audio/speech` endpoint. MiniMax invocations now reject
  ACE-Step-only flags instead of silently accepting controls the model ignores.
- expanded native Swift/MLX LTX 2.5 support to the complete pinned upstream
  v1.2.0 inference family: standalone distilled, full dev plus distilled-LoRA,
  HQ Res2s, dev one-stage, arbitrary timed images, generated keyframes,
  source-audio A2Vid, IC-LoRA references and masks, DFR spatial/temporal
  refinement, Retake, HDR/EXR and DiffVAE, Dub-It, and text-to-audio.
- added `video-ltx25-full-bf16`, a 123,751,083,670-byte immutable full bundle,
  plus the separately gated `ltx25-pixel-spatial-upscaler-x2` adapter. Managed
  LTX LoRA IDs now resolve through CLI and preflight with base-model checks.
- matched upstream model semantics for default DurationHead prediction,
  fractional frame rates, independent A2Vid audio windows, arbitrary finite
  LoRA weights, official seed/sampler/DFR recipes, and stacked IC-LoRA metadata.
  The local API and macOS Studio advertise and route the same native surfaces;
  no Python inference process or sidecar is used.

### Included pull requests

- exact release range: [#288](https://github.com/sawfwair/mere-run/pull/288),
  [#289](https://github.com/sawfwair/mere-run/pull/289),
  [#290](https://github.com/sawfwair/mere-run/pull/290), and
  [#291](https://github.com/sawfwair/mere-run/pull/291).

## 0.36.0 - 2026-08-12

This is a major capability and performance release spanning 19 merged pull
requests. It adds native LTX 2.5, Nemotron 3.5 Lightning with DSpark, Muse
Glimmer with DFlash, a humanitarian geospatial model stack, first-class
MiniMax-H3 Ref2VA and new LightX2V adapters, and a unified catalog for models
stored across internal and external volumes. It also restores ACE-Step's
upstream LM generation contract, expands portable vision workflows, and lands
the latest exact Laguna and measured diffusion-performance work.

Quality-sensitive MiniMax-H3 approximation research remains explicitly opt-in;
the dense quality path is still the default. Restricted checkpoints still
require explicit acceptance of their upstream terms, and registered external
model locations remain read-only unless the operator deliberately selects a
writable primary store.

### Model management

- added a unified, deterministic model catalog over one writable primary store
  plus ordered read-only search roots and explicit canonical-ID directory
  bindings. `model list`, `info`, pull/preflight, runtime resolution, agent and
  Open WebUI pulls now recognize external models without copying them. New
  `model location` commands manage registrations; remove, garbage collection,
  manifest repair, and forced pulls never mutate externally owned payloads.

### Text

- added `text-chat-nemotron-35-lightning`, a pinned native Swift/MLX runtime for
  NVIDIA Nemotron 3.5 Lightning 30B-A3B. The converter preserves released
  ModelOpt NVFP4 values and global scales without requantization, materializes
  the checkpoint's FP8 Mamba projections as BF16, emits exact source/output
  receipts, and retains OpenMDW-1.1 provenance. The runtime implements all 52
  hybrid Mamba-2, attention, and routed-MoE blocks, exposes CLI/API/benchmark
  routing, and installs the separate 967M DSpark conversion as its managed
  companion. Native target verification uses NVIDIA's three-token proposal
  recipe, reports acceptance and recovery telemetry, and adaptively returns to
  serial decode below the measured break-even threshold. In three-run warm
  release samples on Apple Silicon, the serial target averaged 95.67 decode
  tok/s on a 64-token profiling prompt. On a 100%-acceptance counting prompt,
  DSpark averaged 125.94 tok/s versus 87.47 serial (1.44x); a low-acceptance
  prompt fell back after two rounds. These are bounded local diagnostics, not
  NVIDIA's DGX Spark throughput claim.
- added `vision-chat-muse-glimmer-30b`, an exact-revision managed Sawfwair
  selective MLX Q4 conversion of Meta Muse Glimmer 30B with a fully native
  Swift/MLX text and perception stack,
  interleaved local image input, ATEM tool calls, controllable reasoning
  strength, CLI/API routing, and audited affine Q4/group-64 conversion. The
  converter now defaults to a selective 420-matrix layout that keeps the token
  embedding and vision tower in BF16; the previous 721-matrix compact layout
  remains available for explicit memory/speed experiments. The native loader
  discovers quantized modules from checkpoint scales and accepts both released
  and common MLX Hub key layouts. Vision preprocessing now reproduces the
  released uint8 Lanczos path, and float32 position interpolation is covered by
  exact upstream parity fixtures.
  Managed pulls also install the pinned official 2.56B-parameter assistant;
  native DFlash performs lossless target verification after text or image
  prefill, defaults to the measured 3-proposal MLX block, reports acceptance
  through `text chat --stats`, and falls back to serial target decode when
  acceptance is poor. A one-time load warmup materializes both the serial target
  cache and production DFlash verification graph before the first user-visible
  decode. Two interleaved 128-token M4 Max release diagnostics with
  the Q4 target improved from 14.73 to 20.07 tok/s on average (1.36x, 36.2%) at
  54.9% acceptance. In a paired 8,192-token WikiText-2 candidate check,
  selective Q4 measured 9.535 perplexity versus 9.554 for compact Q4 (mean NLL
  delta -0.0020, 95% bootstrap CI -0.0035 to -0.0004). This is a bounded local
  comparison, not full release-quality proof. A separately audited assistant-Q4
  converter is retained, but BF16 is preferred because assistant quantization
  was slower in that test.
  The 21.38 GB artifact carries an exact conversion receipt plus Meta's original
  license and usage policy; implicit download remains disabled and pulls require
  explicit acceptance.
- fixed `text chat --stream --quiet` so `--quiet` suppresses stderr diagnostics
  without disconnecting incremental generated text from stdout.

### Text performance

- completed the exact Laguna XS 2.1 crown stack on supported M4 Max and M5 Max
  systems. The runtime now certifies and reuses routed-down NVFP4 pair scales,
  selects the exact Active64 top-8 tournament, uses native attention affine
  side layouts, and enables fused RMSNorm/QKV, gate-aware output projection,
  decode staging, and specialized NVFP4 qdot paths where hardware-qualified.
  Every component retains a scoped `MERERUN_LAGUNA_*` rollback control.
- in a controlled installed-checkpoint M4 Max comparison, the complete Laguna
  stack improved decode from about 67.0 to 102.9-103.1 tok/s (about 54%) and
  prefill by 16-19%, with full-logit sampling and model output preserved. The
  Active64 router separately matched all 1,344 official correctness tokens with
  zero maximum absolute difference.

### Image

- accelerated high-resolution Z-Image generation with dynamic sparse attention.
  Sequences below 12,000 tokens remain dense; larger generations keep the first
  two transformer layers, the leading 20% of the denoise schedule, and the final
  step dense, and fail closed to dense attention when the numerical route gate
  does not pass. Set `MERERUN_DYNAMIC_SPARSE_ATTENTION=0` to disable the default.
- reduced a warm 1792x1792, four-step generation from 151.41 to 133.03 seconds
  (12.1%) with peak reported memory unchanged at approximately 109.8 GB. Because
  this path approximates distant-token attention, same-seed high-resolution
  output can differ from the dense path; smaller generations remain byte-identical.

### Video

- added native Swift/MLX generation for the official packed LTX 2.5 BF16
  checkpoint as `video-ltx25-distilled-bf16`, including its Gemma 4 text
  encoder requirements, immutable managed-model pin, explicit terms gate,
  checkpoint inventory, preflight, manifest repair, and external-location
  support. A release smoke produced a 25-frame H.264/AAC MP4 through the native
  runtime.
- improved sustained MiniMax-H3 inference and admission on Apple Silicon:
  resident BF16 weights are materialized truthfully, Q/K/V use contiguous
  head-major views, practical shapes use a measured 640-row attention schedule,
  the video VAE returns to a lower-memory 256-pixel tile, geo and benchmark jobs
  participate in shared machine admission, and macOS disk checks reconcile
  important-usage capacity with filesystem free space. A clean 768x448,
  124-frame quality render completed in 20:56.4 on the qualification machine.

- added immutable managed support for LightX2V MiniMax-H3 Turbo v1.0 in both
  its 544p eight-evaluation and 1344x768 four-evaluation recipes. Mere now
  selects each adapter's published schedule, video/audio shifts, and LoRA alpha
  instead of forcing every H3 adapter through the legacy four-step alpha-8 path.
- aligned native MiniMax-H3 conditioning and sampling with the pinned h3.c
  serving contract. Reference images now preserve their aspect ratio, never
  upscale, and are area-matched to the internal render canvas instead of being
  enlarged to a 2,048-pixel short edge. H3 target video/audio noise now uses
  the released independent seeded streams and latent layouts; standalone
  reference audio retains its complete 2-15 second span. The experimental
  `velocity-reuse-2` arm now linearly extrapolates skipped velocities from its
  two latest full evaluations rather than holding the last velocity constant.
- reduced the pinned 512x256 Ref2VA fixture's clean dense wall time from
  1,920.079 to 578.450 seconds (69.87%) and MLX peak from 88.59 to 41.14 GiB
  (53.56%) by correcting reference preprocessing, without skipping a denoise
  evaluation. A matched three-seed screen found another 31.5% to 36.0% from
  `velocity-reuse-2`, but rejected it as a default because every seed changed
  visual trajectory and one produced a conspicuous train-light artifact; the
  arm remains experimental.
- verified the selected LightX2V v1.0 8-step recipe at zero starting swap:
  960x544, 124 synchronized AV frames, 2,457.841 seconds wall, and 61.90 GiB
  MLX peak. The output was byte-identical to the prior screen and retained
  strong -23.2 dB mean / -5.6 dB maximum audio. The H3 bake-off harness now
  captures named phase profiling together with per-step timing for future
  clean load, denoise, video-VAE, and audio-VAE receipts.
- added explicit `--h3-render-width` and `--h3-render-height` controls for
  MiniMax-H3 reduced-canvas bake-offs. FL2VA and Ref2VA now run their target
  latent grid at the same-aspect internal geometry and upscale decoded RGB
  frames with h3.c-compatible high-quality vImage resampling. The mode remains
  opt-in and does not yet compose with continuation or sliding windows.
- hardened the MiniMax-H3 algorithm bake-off harness with generation-only wall
  timing, process peak RSS and footprint, MLX peak-memory extraction, thermal
  and swap provenance, exact output-geometry checks, and matched-seed
  SSIM/PSNR/VMAF plus decoded-audio correlation and relative-L2 diagnostics.
  The algorithm and kernel start gates now also reject concurrent Swift/Xcode
  builds and more than 1 GiB of existing swap. The algorithm runner records
  the exact prompt and ordered arguments and can verify every reference's
  order, type, size, and SHA-256 against a pinned manifest. Structural,
  provenance, or scoring failures preserve their outputs and receipts for
  inspection.
- added a resumable, repository-locked H3 exact-kernel suite. It runs the K1
  through K5 canaries and installed Ref2VA full-forward gate in evidence order,
  retains per-mode logs and clean-host receipts, stops immediately on a host
  rejection, and skips only modes with durable pass markers when resumed.
- added an isolated experimental MiniMax-H3 `token-reduction` arm. It preserves
  every prefix, condition, reference, and audio row; horizontally pairs only
  target-video tokens after block 3; restores before block 40 for the first ten
  evaluations and before block 30 thereafter; and reconstructs the full grid
  from the saved original tokens plus each reduced token's learned delta.
- added the explicit experimental MiniMax-H3 `velocity-reuse-2` acceleration
  arm for controlled h3.c transfer bake-offs. It preserves the quality schedule
  and full first/final evaluations, reuses complete video/audio velocities only
  on intervening odd steps, and does not compose with the other approximation
  policies or become a default without FL2VA and Ref2VA quality receipts.
- added isolated `layers-45` and `layers-40` MiniMax-H3 A/B arms that reproduce
  h3.c's cached AdaLN gate ranking while protecting blocks 0, 1, and 49. The
  current implementation skips execution but retains every loaded weight, so
  it makes no transformer-residency reduction claim.
- bundled Ref2VA's source-bound 31-point AdaLN cache in its pinned managed
  artifact, so a normal pull can omit the schedule-only AdaLN/time-embedding
  branch without a post-pull optimization step. Cache construction now
  preserves live three-modality batch semantics instead of projecting every
  schedule row together, and managed Ref2VA cache identity is bound to the
  immutable transformer SHA-256 rather than model-store symlink metadata.
- made managed Ref2VA pulls revision-aware. A stale installed manifest now
  triggers an update, while exact Git/LFS objects and verified files from the
  existing install are hard-linked into the new immutable Hub snapshot. Pull
  preflight reports only the content-addressed revision delta instead of
  requiring space for a duplicate 70.94 GB package.
- added `video-minimax-h3-ref2va-mlx` as a self-contained explicit managed
  pull from the immutable public `Sawfwair/MiniMax-H3-Ref2VA-MLX-8bit`
  artifact. Its transformer and conditioner use MLX affine INT8/group-64;
  8-bit is the supported Ref2VA quality floor.
- fixed the MiniMax-H3 ConvRot converter to honor each source tensor's embedded
  rotation group independently from MLX's output quantization group. The
  corrected release reverses group-256 transformer matrices and group-64 AdaLN
  matrices before requantizing to MLX affine INT8/group-64, and the managed
  model validates the pinned source/output receipt.
- added `minimax-h3-lightx2v-4step` as a second immutable, checksum-pinned
  MiniMax-H3 managed adapter. The native runtime reads LightX2V's published
  312-pair PEFT checkpoint directly, preserves its separate Q/K/V projections
  without an expanded converted copy, applies its published alpha/rank scale,
  fuses the deltas into BF16 weights once before denoising, and uses the
  existing exact four-evaluation FL2VA path without per-block LoRA matmuls.
- added an independently implemented MiniMax-H3 dynamic-sparse attention lane
  for Apple GPUs. Explicit `balanced` and `maximum` acceleration keep text,
  conditioning media, generated audio, neighboring video blocks, early layers,
  and schedule boundaries dense; route distant target-video blocks on the fly;
  and fail closed behind a once-per-shape dense-route numerical gate. Turbo
  adapters may use this attention-only lane while continuing to prohibit
  denoise-step cache reuse.
- accelerated a real 768x448, 124-frame LightX2V generation from 631.826 to
  444.216 seconds of denoising and from 736.285 to 535.386 seconds end to end.
  Both fixed-seed outputs retained all 124 H.264 frames, synchronized 32 kHz
  stereo audio, coherent actors and motion, and the complete two-line dialogue.

### Music

- restored ACE-Step 1.5's upstream two-phase 5 Hz LM contract: metadata planning
  now uses the model's semantic-token instruction with CFG disabled, while audio
  codes continue from the planned CoT in an open assistant turn with classifier-
  free guidance (`2.0` by default) and the training-aligned `NO USER INPUT`
  unconditional prompt. The DiT still receives the planner's detailed caption;
  the code phase correctly retains the user's original caption and lyrics.
- exposed `--lm-cfg-scale`, `--lm-negative-prompt`, and `--instrumental` across
  the CLI, resident API, recipes, and macOS Studio. Recipe schema 5 records the
  complete LM sampling contract. ACE-Step quality presets now keep upstream
  Euler and velocity-control defaults and generate one candidate unless
  `--candidates` explicitly opts into local technical ranking.
- added `--no-lm-caption-rewrite`, matching upstream's
  `use_cot_caption=false`, so LM metadata and semantic-code generation can stay
  active without replacing an arrangement-sensitive user caption.

### Geospatial inference

- added native TerraMind ImpactMesh Fire segmentation, with an immutable
  official-source pin, deterministic float32 safetensors conversion, managed
  model provenance, CLI preflight/JSON output, and an installed-model smoke.
- added hardware-scaled native TESSERA v2 time-series embeddings across Nano,
  Small, Medium, Large, and the full 2.06B Teacher. The runtime preserves the
  students' Matryoshka outputs, the Teacher's 1,024-dimensional output and
  distinct pooled Sentinel-1 normalization, and exact PyTorch/MLX parity.
- added hardware-scaled native OlmoEarth v1.2 Nano, Tiny, Small, and Base
  multisensor spatial embeddings for Sentinel-2 L2A, Sentinel-1 RTC, and
  Landsat. Managed pulls disclose and require acceptance of the upstream
  artifact license's prohibited-use terms.
- evaluated THOR and deferred a runtime until a Sentinel-3/native-resolution
  workflow supplies a distinct usefulness gate beyond the validated TESSERA
  and OlmoEarth embedding routes.

### Vision and portable workflows

- added `mere.run vision serve`, a resident loopback-first Falcon Perception
  service for repeated PNG, JPEG, and WebP frame grounding. It accepts binary
  frames plus repeatable text queries, returns normalized detections, hashes,
  model identity, request IDs, and timing, and requires an API key for
  non-loopback binds. A warm 256-pixel installed-model request completed in
  approximately 0.42 seconds during qualification.
- added `vision.segment` and `vision.track` as portable SAM 3.1 graph nodes with
  graph-safe preflight, quiet execution, structured JSON, annotated media, and
  durable per-object or per-frame PNG mask directories. SAM outputs remain
  candidate geometry until a downstream mission workflow accepts them.
- portable `vision.ground` graph nodes now retain Falcon Perception's native
  per-detection PNG masks as a verified `masks` artifact directory, matching
  the existing direct CLI capability without changing their candidate-only
  evidence boundary.

### Maintenance

- updated `pnpm/action-setup` from v4 to v6 so documentation CI runs on the
  maintained Node 24 action runtime while continuing to install the repository's
  package-manager-pinned pnpm release.

### Included pull requests

- exact release range: [#265](https://github.com/sawfwair/mere-run/pull/265),
  [#267](https://github.com/sawfwair/mere-run/pull/267),
  [#269](https://github.com/sawfwair/mere-run/pull/269),
  [#270](https://github.com/sawfwair/mere-run/pull/270),
  [#271](https://github.com/sawfwair/mere-run/pull/271),
  [#272](https://github.com/sawfwair/mere-run/pull/272),
  [#274](https://github.com/sawfwair/mere-run/pull/274),
  [#275](https://github.com/sawfwair/mere-run/pull/275),
  [#276](https://github.com/sawfwair/mere-run/pull/276),
  [#277](https://github.com/sawfwair/mere-run/pull/277),
  [#278](https://github.com/sawfwair/mere-run/pull/278),
  [#280](https://github.com/sawfwair/mere-run/pull/280),
  [#281](https://github.com/sawfwair/mere-run/pull/281),
  [#282](https://github.com/sawfwair/mere-run/pull/282),
  [#283](https://github.com/sawfwair/mere-run/pull/283),
  [#284](https://github.com/sawfwair/mere-run/pull/284),
  [#285](https://github.com/sawfwair/mere-run/pull/285), and
  [#286](https://github.com/sawfwair/mere-run/pull/286), plus dependency update
  [#257](https://github.com/sawfwair/mere-run/pull/257).

## 0.35.1 - 2026-08-06

This patch release adds a checksum-pinned four-step MiniMax-H3 Turbo path,
promotes an exact Laguna XS 2.1 prefill optimization, and completes the Linux
CUDA runtime-JIT dependency closure. The H3 adapter is first-class in the CLI
and uses the same managed-model, license, preflight, receipt, and native MLX
runtime contracts as the base BF16 model.

### Video

- added the immutable, checksum-pinned `minimax-h3-turbo-4step` managed
  adapter and first-class `video generate --h3-adapter` controls for the BF16
  FL2VA model. The native MLX runtime applies all 259 mixed-rank LoRA pairs in
  activation space, remaps fused QKV rows, includes AdaLN deltas in the exact
  schedule cache, and defaults to four denoise evaluations. Preflight resolves
  the managed path and rejects missing adapters, compact/Ref2VA bases,
  incompatible step counts, and compounded block-reuse acceleration. A real
  release-mode 1280x768, 124-frame generation completed in 60:59.420 wall time
  with 56:13.421 of denoising, 51.37 GiB peak reported Metal memory, zero
  swaps, and no spatial lattice in the accepted output.

### Text performance

- certified the loaded Laguna XS 2.1 routed gate/up NVFP4 group-16 scale
  planes at initialization and specialized the existing sorted prefill Metal
  kernel so adjacent SIMD lanes can reuse a certified-identical scale byte.
  The path preserves the quantizer's allowed first-pair exception, exact
  dequantization and MMA ordering, retains only a Boolean certificate, and
  fails closed to the stock MLX loader with
  `MERERUN_LAGUNA_PREFILL_EXPERT_PAIRWISE_SCALES=0` as an operator kill switch.
  All 39 sparse layers in the installed Poolside Laguna XS 2.1 checkpoint
  passed the certificate; forced release inference loaded all five shards and
  completed deterministically. The paired M5 Max promotion checked all 1,344
  tokens with `max_abs_diff=0` at score `2.5901857153934094`.

### Linux packaging

- added the matching CUDA runtime development-header package to CUDA 12 and 13
  Debian dependencies. MLX compiles specialized kernels with NVRTC during
  inference, so clean runtime installs now include headers such as
  `cuda_bf16.h` instead of failing when the first GPU kernel is compiled.

## 0.35.0 - 2026-08-06

This release makes MiniMax-H3 materially faster and more faithful on Apple
Silicon, adds native LFM2.5 text inference and TerraMind flood mapping, restores
ACE-Step planner parity, and hardens the documentation supply chain. Creative
capabilities retain first-class CLI and macOS Studio controls; the specialized
TerraMind tensor workflow is intentionally CLI-only in this release.

### Geospatial inference

- added the CLI-only `mere.run geo flood`, a native Swift/MLX TerraMind Flood
  runtime for four-timestep Sentinel-2, Sentinel-1, and DEM tiles, plus a
  checksum-pinned float32-only converter for the official ImpactMesh
  checkpoint. Real Helene parity preserves all 126 candidate pixels with mask
  Jaccard 1.0; unsafe FP16 conversions are rejected.

### Security

- hardened the documentation supply chain with pnpm 10.34.5, a three-day
  minimum release age, no-downgrade trust checks, exotic-subdependency
  blocking, and a strict build-script allowlist limited to the pinned esbuild
  package. The Pages workflow now grants write and OIDC permissions only to
  the deploy job and prevents checkout credentials from persisting.

### Text

- added the pinned `LiquidAI/LFM2.5-2.6B-MLX` 4-bit partition as
  `text-chat-lfm25-2.6b-4bit`, including dense `Lfm2ForCausalLM` config and
  `w1`/`w2`/`w3` MLP support in the native Swift LFM2 runtime, nested snapshot
  normalization, managed-model provenance, license acceptance, and real-model
  validation coverage; `text chat --stats` reports measured LFM2 prefill
  tokens/sec and user-visible TTFT alongside decode throughput. LFM2 API prefix
  reuse now retains exact prompts and semantic conversation prefixes without
  cloning every intermediate prefill chunk.

### Music

- aligned ACE-Step planner precedence with the upstream Python contract:
  explicit duration and vocal language now constrain planning, semantic-code
  generation, lyric formatting, recipes, and the resident API consistently.
  Planner diagnostics report effective metadata instead of displaying a
  discarded LM duration as though it controlled the render.
- added independently pullable `music-acestep-lm-1.7b` and
  `music-acestep-lm-4b` planner models plus `--lm-model` routing for generate,
  analyze, and serve. Any ACE-Step DiT can now pair with either planner without
  a model-store symlink; 1.7B is the upstream-compatible default and 4B remains
  an explicit option.
- exposed the upstream ACE-Step planner's `--lm-temperature` and
  `--lm-repetition-penalty` controls across the CLI, resident API, and macOS
  Studio. Recipe schema 4 persists the effective LM sampling policy so a
  supposedly reproducible render no longer hides hardcoded planner behavior.

### MiniMax-H3 performance

- fixed hissy H3 soundtracks by restoring the released audio VAE's
  `mean_proj`, `logs_proj`, and `dec_in_proj` biases during checkpoint
  conversion. A deterministic FP32 decode that previously diverged from the
  ComfyUI reference at `rel_l2=0.463` now reaches `rel_l2=0.0000194` with
  effectively unit cosine similarity. The release-mode kernel lab now carries
  a checkpoint-backed audio parity fixture so this cannot silently regress.
- added `video-minimax-h3-fl2va-bf16-mlx` as a first-class maximum-fidelity
  CLI, managed-model, and macOS Studio choice. The runtime consumes
  PipeNetwork's immutable 13-shard BF16 MLX checkpoint directly, streams one
  shard at a time, builds exact AdaLN values for the requested schedule before
  dropping 106 AdaLN/time tensors from live memory, and performs the released
  per-head QKV deinterleave in memory instead of
  publishing another derivative checkpoint. Pulls remain explicitly gated by
  the MiniMax-H3 Community License acknowledgement.
- enabled the faster resident-BF16 transformer path automatically on
  memory-qualified 96+ GiB MacBooks, while retaining compact Q4 defaults on
  lower-memory portable systems and preserving geometry-aware runtime reserve.
- added shape-aware compiled execution: full-step compilation for smaller
  sequences and staged blockwise compilation for larger packed sequences. The
  latter reduced a matched 14,958-row resident-BF16 denoise step from 201.2 s
  eager to 127.9 s on an M4 Max without changing the model or sampler.
- fused the video VAE decoder's released per-head-interleaved QKV projection
  into one global-QKV linear after exact load-time deinterleaving, removing two
  projection dispatches per decoder block while retaining tiled geometry.
- increased the H3 video VAE's default spatial tile from 256 to 320 pixels
  after fresh-process checkpoint sweeps. At 832x480 and 124 frames the matched
  decode fell from 96.091 s to 76.421 s (1.257x) while reported peak Metal
  memory fell from 9.85 to 8.91 GiB. The true 1344x768 lab shape completed in
  213.005 s; a 480-pixel candidate exceeded that boundary and was rejected.
  The accepted path retains the released decoder, precision, causal tiling,
  and overlap blending while reducing redundant overlap work.
- added non-perturbing per-step performance telemetry, made block profiling
  select a safe eager execution path instead of evaluating inside an MLX
  compile transform, and added exact H3 attention/projection shape benchmarks.
- tightened the true-768 fused-attention query schedule from 2,048 to 1,024
  tokens after a matched whole-block sweep measured an approximately 10%
  improvement with identical output. A subsequent order-balanced whole-block
  gate selected 768-query single-evaluation batches for 32,768+ row sequences;
  two fresh paired processes measured 1.015x and 1.019x with `rel_l2=0`. The
  pinned MLX fork also recognizes only
  H3's four large BF16 projection shapes on 32,768+ packed rows and selects the
  faster exact Steel GEMM schedule. Isolated projections improved by 10-20%,
  while an order-balanced full block improved from 7.892 s to 7.619 s (1.036x)
  with `rel_l2=0`; environment overrides remain available for reproducible
  kernel-lab controls. The mlx-swift dependency and bundled Metal library
  provenance are pinned to the public fork commits that carry this schedule.
  A fresh 37,794-row, 50-block BF16 evaluation then fell from 953.192 s to
  775.062 s (1.230x), and its complete 1344x768 generation boundary fell from
  1,253.425 s to 1,027.310 s. The resulting H.264/AAC artifact retained the
  exact prior SHA-256, proving the speed path did not change model output.
- added a separate exact attention schedule for 65,536+ packed rows after the
  true 73,470-row, 10.125-second geometry showed that attention consumed 74.6%
  of a production-width block. Splitting the 56 independent heads into
  eight-head submissions with 640 query rows per kernel reduced a complete
  attention pass from 22.088 s to 16.383 s. The order-balanced full-block gate
  then improved from 32.249 s to 25.173 s (1.281x) with bit-identical BF16
  output (`rel_l2=0`), moving the projected physical one-evaluation boundary
  from roughly 31-33 minutes to roughly 28 minutes including decode.
- added first-class `quality`, `balanced`, and `maximum` H3 denoise modes in
  both the CLI and macOS Studio. The speed modes reuse a bounded tail-block
  residual only across small adjacent sigma changes, run at least two complete
  evaluations before the first reuse, use mode-specific bounded refresh
  streaks, and keep the final schedule region native. On a matched warm-cache
  16-point, 1,216-row M4 Max loop, the initial `maximum` policy reduced denoise
  time from 112.413 s to 74.754 s (1.504x); `quality` remains the exact default.
- made H3 speed choices durable in `video generate --preflight --json`: the
  request and resolved plan report schedule points, transformer weight mode,
  and acceleration mode, and the declarative action preserves both H3 flags
  for automation and macOS Studio receipts.
- capped long-geometry automatic schedules at 21 points (20 model
  evaluations), matching the current H3 CUDA runtime default instead of
  spending 30 evaluations without an upstream quality requirement. Explicit
  `maximum` acceleration caps automatic schedules at 12 points (11 model
  evaluations), while `--steps` continues to override either policy. The
  accepted 12-point schedule executes 365 block calls instead of the old
  long-geometry policy's 1,500: 75.7% less transformer-block work. A matched
  512x320, 22-frame, same-seed acceptance pair measured 62.847 s of denoise
  and 73.07 s end to end in `quality`, versus 41.928 s and 51.45 s in
  `maximum` (1.499x denoise). The accepted artifact remained free of the
  spatial lattice produced by more aggressive cache schedules.
- added a checkpoint-free H3 AdaLN modulation lab inspired by contiguous-run
  CUDA implementations. At the full 29,018-row shape, run modulation was
  numerically exact and reduced that isolated operation from 10.4 ms to 5.7 ms
  (1.835x), but the absolute saving was too small to justify changing the
  production MLX graph.
- expanded the explicitly approximate `maximum` lane after a locked BF16 proxy
  acceptance run. A 20-point schedule now executes six full evaluations and 13
  nine-block cache evaluations (417 block calls versus 950 exact). On the
  matched 416x256, 107-frame M4 Max proxy, denoise fell from 674.031 s exact to
  203.805 s and end-to-end time from 703.423 s to 231.740 s; the accepted MP4
  retained coherent rain, character, levitating-bus, and dragon motion without
  the rejected spatial lattice. The real 832x480, 124-frame, 20-point BF16 run
  then completed in 1,653.711 s (27:33.711) end to end: 1,526.533 s denoise,
  119.544 s video decode, and 0.892 s audio decode. `quality` remains the exact
  default.

## 0.34.0 - 2026-08-04

This release advances the complete local creation stack across five first-class
surfaces: synchronized video and audio, vision and portable workflows, model
management and provenance, the macOS Studio and updater, and plugin operations.
Every path retains the same local CLI, model store, preflight, receipts, and
artifact contracts instead of becoming a model-specific sidecar.

### Video and synchronized audio

- added a native Swift/MLX MiniMax-H3 runtime for the released FL2VA and
  Ref2VA partitions: Qwen3-VL layer-50 multimodal conditioning, the dense 50
  layer joint video/audio transformer, causal tiled video VAE, DAC/causal
  audio encoder, BigVGAN decoder, shifted joint flow schedule, synchronized
  24 fps MP4 plus 32 kHz stereo output, and exact `17*n+5` frame geometry.
- added ordered Ref2VA `--reference image:path|video:path|audio:path` inputs,
  including 2 fps paired video presentation timestamps, video soundtrack
  conditioning, per-reference spatial grids, shared audio/video rotary clocks,
  and the released reference-count and modality constraints.
- added adaptive MiniMax-H3 9/16/31-point schedule tiers, explicit
  `--h3-weight-mode auto|quantized|resident-bf16`, chassis-aware compact Q4
  defaults for MacBooks, staged resident-BF16 expansion for desktop Macs, and
  coordinated 50-64 GiB MLX wired-memory residency. Large sequences reuse one
  staged compiled block runner and exact fused query-chunked attention without
  growing graph or Metal command-buffer state.
- fixed the released transformer's per-head-interleaved QKV layout by
  deinterleaving all 52 affected matrices into the global Q/K/V slabs consumed
  by the native runtime. The causal video VAE retains its own correct
  per-head-interleaved layout, eliminating tiled or garbled output without
  changing the converted transformer's contract.

### Vision and portable workflows

- added `vision.ground` as a first-class portable graph node across local, SSH,
  and Relay execution. It defaults to the managed Falcon Perception model,
  accepts an image plus typed query array, and emits verified annotated-image
  and structured-detection artifacts while explicitly treating candidate
  geometry as non-authoritative until corroborated.
- added model-aware `vision ground --preflight --json` and workflow-safe
  `--quiet` behavior so agents and graph runners can validate placement,
  inputs, and artifact paths without loading the model or parsing diagnostics.
- preserved TIFF provider outputs as portable `.tif` artifacts with
  `image/tiff` metadata throughout workflow materialization, run bundles, and
  fetched results instead of degrading geospatial rasters to generic binary
  files.

### Model management and provenance

- added an audited official-source FL2VA release converter that directly
  quantizes MiniMax's pinned BF16 transformer to MLX affine Q4/group-64 and its
  exact 50-layer Qwen3-VL conditioner to Q8/group-64, computes the AdaLN cache
  from the original projections, converts both official VAEs, and emits a full
  source manifest, conversion receipt, license disclosures, and bundle hashes
  without accepting third-party weight inputs. The converter deinterleaves all
  52 released per-head fused QKV matrices into the global Q/K/V slabs consumed
  by the native runtime before quantization.
- added a checksum-pinned ConvRot INT8 to MLX affine INT8/group-64 converter for
  the separate local Ref2VA lane, including conversion receipts, immutable
  upstream provenance, explicit license/territory documentation, focused
  architecture/layout tests, and a real synchronized installed-model gate.
- added `model optimize` for local MiniMax-H3 roots and bundled the managed
  FL2VA artifact's inference-only AdaLN cache at pull time. The native runtime
  can omit the 13B-parameter AdaLN/time-embedding branch at the released
  31-point schedule, resamples that exact modulation curve for arbitrary valid
  schedules, reuses invariant text and RoPE work, and retains eager, compiled,
  and cache parity coverage.
- added a streaming MiniMax-H3 affine INT8-to-INT4 transformer requantizer with
  source-bound cache provenance, per-layer error receipts, cache-covered weight
  omission, and a typed mixed-precision config that retains the conditioner at
  INT8.
- made every restricted model pull state the actual consent boundary in the
  CLI, preflight output, macOS Studio, Open WebUI setup, and agent onboarding:
  continuing with `--accept-model-license` confirms review and acceptance of
  the listed third-party terms and agreement to comply before transfer begins.
  The existing fail-closed download gate and typed manifest remain intact.

### Studio and distribution

- made MiniMax-H3 a native macOS Studio workflow instead of an Advanced-form
  afterthought. Video now switches controls by model family, aligns frames to
  the released cadence, exposes adaptive or explicit schedules and resident/Q4
  weight policy, preserves ordered Ref2VA image/video/audio references, and
  never emits LTX-only quality, output-mode, audio, FPS, or timing flags for H3.
- added a first-class Audio Lab for AP-BWE and UniverSR enhancement plus ViperX
  two-stem, four-stem, dereverb, and denoise RoFormer workflows. Native controls
  cover input bandwidth, ODE method and steps, guidance, chunking, overlap,
  compute mode, stem output, local playback, manifests, and durable Library
  artifacts.
- promoted Laguna XS and Inkling-Small to explicit chat and Training Studio
  families. Inkling reasoning effort is available in both workflows, and
  Training Studio no longer overrides Inkling's full attention, MLP, expert,
  shared-outer, and unembedding target defaults with an attention-only list.
- added native Sortformer speaker diarization to Voice Studio as **Who Spoke**,
  with recording/file input, local playback, JSON or RTTM timelines, activity
  threshold, minimum-segment and merge-gap controls, and Library-backed results.
- added streamed MiniMax-H3 optimize/rebuild actions to installed models and
  expanded the shared CLI/App contract to cover `audio enhance`,
  `music separate`, and `model optimize`. Inverse coverage tests now fail if a
  shared command ships without an App-owned typed surface or if Studio emits an
  option the CLI contract does not declare.
- kept Worlds at its intended product boundary: Diorama remains the first-class
  app for projects, navigation, exploration, routes, review, and `.diorama`
  bundles; Studio owns the typed local DreamX/Cosmos3 runtime endpoint, status,
  authentication, and handoff only.
- updated the macOS auto-updater to Sparkle 2.9.5 for current compatibility and
  security fixes, preserved Sparkle's signed helper/XPC layout during app
  assembly, and made packaging reject a stale embedded framework before the
  application is signed.

### Plugins and operations

- made `plugin list` and `plugin doctor` verify installed manifests and
  diagnose stale editable `pipx` installations with the missing source path
  and an exact forced-reinstall command instead of surfacing only a companion
  executable traceback. Human-readable diagnostics improve while the JSON
  contract remains stable.

## 0.33.0 - 2026-08-02

This release turns native DreamX into a product-grade local world-session
runtime: held and composed movement streams causal blocks, exact checkpoints
fork live history, geometry-guided memory improves revisits, and a pinned
learned/performance soak gate keeps camera closure separate from visual truth.

### Added

- added native multi-block DreamX AR rollouts to `world serve` with upstream
  `action_seq`/`action_speed_list` semantics, official 1280x704 defaults,
  63-latent/249-pixel-frame support, composed movement and rotation controls,
  per-block decoded MP4 emission, browser media endpoints, and CORS-enabled job
  polling for low-latency product clients. The admitted ceiling follows the
  current upstream one-minute recipe at 252 latent / 1,005 pixel frames.
- added exact live DreamX causal checkpoints with create, list, restore,
  terminal-frame media, and discard endpoints. Locks preserve bounded
  attention caches, clean latents, and global causal position so a restored
  state can generate a genuine alternate branch instead of restarting from a
  PNG. World artifacts use a separate collision-free sequence so reseeding or
  restoring a logical state cannot overwrite earlier job media.
- added a paper-reconstructed, geometry-guided DreamX scene memory for exact
  revisits. A separate global camera chain indexes bounded predicted-clean
  latents by pose, retrieves non-local frames using the paper's temporal-gap,
  2-degree yaw, and 0.1-distance gates, and applies a conservative residual
  anchor without changing released chunk-relative camera conditioning. Exact
  pose returns restore the first clean latent, deduplicate later generated
  evidence, and pin the canonical origin through capacity eviction so repeated
  loops cannot compound character-scale drift. Memory, pose, and telemetry
  fork with exact causal checkpoints. The API labels this path
  `paper_reconstructed_revisit_anchor`; it is not misrepresented as the
  unreleased memory-trained paper model.
- added a paper-aligned DreamX world evaluation manifest and runner covering
  5-second, exact 63-latent/249-frame upstream-versus-native, 30-second,
  D×3/A×3 out-and-back, translation/rotation, and rectangular-loop scenarios
  plus a 104-action / 13-return adversarial soak, with captured receipts, media
  probes, global-pose closure, per-step latency, scene-memory counts, and
  explicitly separated visual metrics.
- added a pinned learned DreamX revisit gate for LPIPS, DINO-Sim, MutualVPR,
  SuperPoint+LightGlue matching, and consecutive-frame CLIP-Video. Revisit
  metrics are scored as gains over a checked-in matched-duration non-revisit
  path, with exact source revisions and the MutualVPR weight hash recorded in
  the report; pose closure can no longer satisfy the perceptual gate.
- added explicit `world serve` controls for disabling or tuning bounded DreamX
  revisit memory, including recycling strength, capacity, temporal gap, yaw,
  translation, and exact-return thresholds, so quality experiments are
  reproducible instead of changing hard-coded runtime constants.

### Changed

- fixed Cosmos3 semantic camera controls to compile true frame-relative 9D
  pose deltas. Forward/backward and left/right now use explicit opposing
  camera-relative axes, hold and yaw no longer inherit translation from
  NVIDIA's arbitrary parity sample, rotations use constant per-frame deltas,
  and continued chunks no longer accumulate the previous relative delta as an
  absolute pose. This supersedes the now-conflicting camera-only change in
  #228.
- aligned semantic DreamX camera controls with the released fixed 1.5
  model-space rate instead of scaling trajectories from UI meters or degrees,
  eliminating oversized turns. Long-lived causal sessions now retain a
  bounded three-latent VAE decode window while preserving monotonic cache
  positions and the model's rolling 12-frame attention window.
- aligned source images with the released fixed-size Pillow/torchvision
  antialiased bilinear resize, including Pillow's per-axis 8-bit quantization,
  instead of applying an aspect-preserving center crop.
- matched DreamX's float64 trajectory accumulation, float32 absolute-pose
  record boundary, and float64 relative-pose inversion so the complete
  composed 249-frame camera fixture stays inside the strict parity tolerance.

### Tests

- promoted numeric output from the pinned Apache-2.0 DreamX AR camera source to
  an always-on composed-action and chunk-relative trajectory parity gate. The
  MIT model weights remain a separately pinned runtime artifact; upstream
  source is not imported by the native implementation.
- added byte-exact downsample and upsample gates against the released DreamX
  Pillow source-image preprocessing path.
- added global inverse-pose recovery, paper-threshold scene-memory retrieval,
  exact canonical-evidence retention, bounded-memory checkpoint restoration,
  and live loop-closure coverage.

## 0.32.2 - 2026-08-02

### Fixed

- fixed the exhaustive music-separation gate to require every declared stem to
  decode and match its manifest hash while requiring the separated set, rather
  than every individual stem, to contain audible signal. A source without
  drums can legitimately produce a silent `drums.wav`.

## 0.32.1 - 2026-08-02

### Fixed

- fixed the exhaustive installed-model release gate to validate each native
  RoFormer profile's actual stem set. Four-stem, dereverb, and denoise checks
  now verify every generated WAV for decodability, non-silence, manifest path,
  and SHA-256 instead of assuming the ViperX vocal/instrumental filenames.

## 0.32.0 - 2026-08-02

This release makes mixed local workloads safer and broadens native audio
production: machine-wide inference admission protects system headroom while
new separation, restoration, and super-resolution models join a durable
Raycast-to-Library handoff.

### Added

- added crash-safe machine-wide inference admission across direct CLI calls,
  Studio, launchers such as Raycast, scripts, agents, and API-server processes.
  A RAM-scaled weighted FIFO preserves concurrency for small and standard work
  while giving video, DeepSeek V4 Flash, and selected models of at least 48 GiB
  exclusive machine headroom. Admission refuses new allocation-heavy work below the
  swap-protecting disk floor, pauses behind memory pressure, removes cancelled
  or dead-process tickets, and is visible through `mere.run status` and
  `status --json`. API servers retain their existing resident model pools,
  prefix caches, continuous batching, and `--max-active-requests` concurrency
  inside the server's machine reservation.
- added native Swift/MLX two-stem music source separation through
  `music separate` and the managed `music-separate-bs-roformer-viperx-1297`
  model. The runtime pins the AEmotion Studio MIT license, model card, source
  config, revision, and exact 639 MB safetensors artifact; validates the
  699-tensor graph; preserves the published ViperX STFT, DC filtering, and
  overlapped chunk semantics; and writes vocal/instrumental WAVs plus a hashed
  provenance manifest.
- added the pinned MIT-licensed AEmotion four-stem BS-RoFormer checkpoint to
  the same native runtime. `music separate --model
  music-separate-bs-roformer-4stem` writes drums, bass, other, and vocal WAVs;
  its distinct 485,100-sample geometry, 1,355-tensor graph, source config,
  license, and 527 MB weights are admitted as an immutable model profile.
- added native MelBand RoFormer restoration with separately pinned AEmotion
  dereverb and denoise models. The shared Swift/MLX graph reproduces the
  upstream 60-band Slaney mel filter bank, overlapping-frequency mask
  averaging, 684-tensor checkpoint inventory, and published overlap defaults;
  outputs remain ordinary hashed stems in the separation manifest.
- added native AP-BWE speech bandwidth extension through `audio enhance` and
  the managed `audio-enhance-ap-bwe-16kto48k` model. The runtime admits the
  official MIT checkpoint only through an exact byte-identical public
  transport snapshot, verifies the checkpoint/config/code-license/weights-
  license hashes, reproduces the paired magnitude/phase ConvNeXt graph, and
  writes a 48 kHz mono float WAV plus a hashed provenance manifest.
- added native UniverSR general-audio super-resolution through the same
  `audio enhance` surface and the managed `audio-enhance-universr-audio`
  model. The port pins the MIT source and CC BY 4.0 official checkpoint
  independently, validates the exact 394-tensor ConvNeXt V2 U-Net, reproduces
  the published complex-STFT and flow-matching path for 8/12/16/24 kHz input,
  and records ODE, guidance, seed, license, and artifact provenance.
- added typed `mererun://library/import?receipt=…` ingestion for local
  launchers. MereRun validates the versioned receipt and referenced artifact,
  deduplicates repeated handoffs, records the completed result in Library, and
  opens the owning workspace with the imported row selected. The existing
  `mererun://preview` route remains a non-importing Quick Look path.

### Fixed

- made model validation, weight discovery, CLI inspection, and training-data
  discovery consistently traverse symlinked directory roots produced by
  managed Hub downloads, including Qwen3 TTS speech-tokenizer and
  speaker-encoder components.

## 0.31.0 - 2026-08-01

This release makes large local-agent workflows safer and Studio model
management faster: one-click managed downloads, a secure preview deep link,
native Inkling-Small adapter training, and the official DeepSeek V4 Flash
0731 Q2 runtime with bounded residency settings.

### Added

- added one-click managed model downloads to the macOS Studio Models panel,
  with live pull output, restricted-model terms acknowledgement, cancellable
  resumable transfers, and automatic inventory refresh after installation.
- added a `mererun://preview?path=…` macOS Studio deep link for Raycast and
  other local launchers. The app validates one percent-encoded absolute file
  path, activates MereRun, and opens the artifact in native Quick Look.
- added native `text train-lora` SFT and `text chat --lora` support for
  `text-chat-inkling-small`, including the released Inkling message format,
  configurable training-consistent reasoning effort, assistant-only loss,
  attention/MLP/shared-outer expert/unembedding adapters, held-out loss
  evaluation, and affine 2-bit routed-expert gradient coverage. Inkling
  adapters use the family-specific `mererun.inkling.text-lora` manifest format;
  a deterministic unseen-paraphrase receptivity gate is included.

### Changed

- pinned the DeepSeek V4 Flash premier tier to the official pure-Q2 0731
  imatrix GGUF and the matching DS4 MXFP4 runtime. Mere now keeps the model in
  one persistent full-resident server with a 32K operational context, a
  1,024-token prefill chunk, and an 8 GiB disk-KV budget; existing older
  imatrix installs remain discoverable.

## 0.30.0 - 2026-07-31

This release is the complete public product delta since `v0.29.1`: native
Laguna XS 2.1 inference and adapter training, a 128 GB Inkling-Small lane,
production-safe Laguna acceleration, corrected model-license policy, and a
persistent-world HTTP contract repair.

### Added

- added Poolside's released Laguna XS 2.1 NVFP4 model through its pinned
  MLX-native serialization as the opt-in managed model
  `text-chat-laguna-xs-2-1`, with variant-safe CLI/API resolution, no implicit
  Laguna S DFlash attachment, a 36 GB minimum / 48 GB recommended memory tier,
  and retained OpenMDW-1.1 license files.
- added native `text train-lora` SFT and `text chat --lora` support for
  `text-chat-laguna-xs-2-1`, including the released chat template,
  assistant-only loss, q/k/v/o attention adapters, family-specific manifests,
  task-scoped GPU streams, verified MLX Metal initialization, and
  correctness-safe invalidation of retained base-only projection layouts.
  `--eval` now measures held-out assistant-token loss before and after
  optimization instead of merely counting JSONL records.
- added Thinking Machines Lab's released Inkling-Small as the opt-in managed
  `text-chat-inkling-small` model through a pinned mixed-precision native MLX
  conversion. The routed experts use affine 2-bit/group-128 weights while
  attention, embeddings, routers, shared experts, and dense MLPs retain BF16.
  The validated 84.56 GB artifact is text-only in mere.run, requires an
  explicit pull, and defaults to a 32K operational context for 128 GB
  unified-memory Macs.

### Changed

- ported production-safe wins from the MLX Fast Laguna XS 2.1 challenge,
  where submission `493f1ee1` reached first place on July 30, 2026 with score
  `1.8435177465`, including the terminal-prefill row specialization and exact
  `[Q; gate]` / `[K; V]` projection banks as a backend-neutral MLX graph path
  that defaults on for M5 Max while retaining full-path fallbacks for DFlash
  captures, batches, and unsupported model shapes. A resident DGX Spark GB10
  CUDA A/B reduced the matched 568-token prefill from 2.102 to 1.689 seconds;
  Metal-native ranked kernels remain separately hardware-guarded.
- advanced the pinned `mlx-swift` fork and bundled metallib provenance to the
  exact revision carrying those production Laguna graph optimizations, while
  retaining startup refusal for stale or mismatched Metal kernel bundles.
- made live pulls and structured `model pull --preflight --json` reuse a
  complete immutable Hub snapshot without requiring enough free space for a
  redundant full download; `--force` continues to require full redownload
  headroom.
- audited managed-model acknowledgement policy and removed false-positive
  `--accept-model-license` gates from public Laguna S/XS 2.1, Z-Image Nano,
  Sortformer, Cosmos3-Edge, and the hidden Gemma 3 companion while retaining
  genuine access-gated, non-commercial, research-only, and revenue-limited
  gates.

### Fixed

- fixed live managed pulls redownloading complete externally reconstructed Hub
  snapshots when Hugging Face sidecar metadata was absent. Exact-size payloads
  are now adopted only after their pinned LFS SHA-256 or Git-blob SHA-1 ETag is
  verified, and the local metadata plus immutable receipt are rebuilt.
- fixed root `--models-root` handling so the parsed override initializes the
  model store deterministically instead of depending on lazy global access.
- fixed persistent-world HTTP transition decoding so documented snake-case
  overrides such as `num_frames`, `guidance_scale`, and
  `model_space_actions` reach the DreamX and Cosmos3 runtimes instead of
  silently falling back to session defaults.

## 0.29.1 - 2026-07-29

### Changed

- removed `vision-ocr-infinity-flash` from the managed catalog, model resolver,
  Studio defaults, documentation, and exhaustive release inventory; native
  Infinity OCR now defaults to the validated Pro int8 model.
- made the exhaustive Sortformer release check consume the same required real
  A → B → A speaker fixture used by the dedicated Metal and CUDA checkpoints,
  replacing the unreliable generated two-voice approximation.

### Fixed

- fixed the packaged macOS helper missing SwiftPM resource bundles required by
  Gemma-family inference.

## 0.29.0 - 2026-07-29

### Added

- added native MLX Streaming Sortformer speaker diarization on Apple Metal and
  NVIDIA CUDA, with managed model installation, JSON/RTTM output, runtime
  capability discovery, and a durable real-audio A → B → A checkpoint.
- added `gate --all-installed`, a fail-closed release smoke that discovers the
  exact installed catalog inventory and runs real inference for every text,
  code, image, speech, vision, SAM, grounding, face, geometry/depth, image-to-3D,
  music, SFX, video, and world model. Component checkpoints must be consumed by
  a named companion generation, and reports validate decoded artifacts,
  non-silent audio, and semantic outputs.
- added packaged-release JSON evidence and explicit quarantine reporting through
  `--skip-model`; quarantined entries remain visible as skips and are never
  counted as passes.
- added a macOS executor regression contract covering concurrent MLX CPU/GPU
  graphs and executor hops.

### Fixed

- fixed the gate subprocess runner so chatty Metal/compiler output cannot fill a
  pipe and deadlock, and fast child processes cannot race termination-handler
  registration.
- fixed managed inventory validation so missing or broken checkpoint weights
  cannot be reported as installed merely because a manifest exists.
- fixed exact managed MoGe model IDs being interpreted as filesystem paths.
- made ASR, audio, video, SCAIL, and component-checkpoint smokes exercise their
  real production inputs and reject undecodable, silent, or incomplete output.

## 0.28.1 - 2026-07-28

### Fixed

- fixed native LTX video generation on async Swift executors by carrying both
  CPU and GPU MLX streams across task suspension, preventing the
  `There is no Stream(cpu, ...) in current thread` crash introduced by the
  MLX 0.32.1 runtime refresh.
- scoped text-to-video, unified audio/video, and audio-to-video execution to the
  executor-safe MLX stream context while preserving validation-before-runtime
  CLI behavior.

## 0.28.0 - 2026-07-28

This release turns the optional macOS Studio into a complete, first-class
creative and operations client over the public `mere.run` CLI while preserving
the headless runtime and Relay/node ownership boundaries.

### Added

- added dedicated Studio workspaces for image editing, adapters, Magenta RT2
  realtime music, SCAIL-2 subject continuity, 3D creation, advanced vision,
  voice and voice cloning, SFX/Foley, model and adapter training, and structured
  text/image utility workflows. Each surface uses typed CLI contracts, durable
  Library jobs, artifact previews, and copyable commands instead of reimplementing
  inference in the app.
- added a complete SCAIL-2 subject workflow with multi-subject references and
  selectors, SAM preview/full-video tracking, immutable correction keyframes,
  before/after playback, continuity controls, and durable output inspection.
- added native 3D creation experiences for TripoSR, TRELLIS.2 PBR
  reconstruction, and ordered InstantMesh multiview input, including
  engine-specific controls, immutable run directories, manifest statistics,
  and embedded Quick Look model previews.
- added an Advanced Vision Lab for face and pose overlays, optical-flow vectors,
  live tracking and depth-video review, geometry point clouds, and preservation
  of JSON, EXR, mask, camera, and 3D sidecars.
- added production Voice, SFX, Training, Music Tools, and Utility labs with
  recording and reusable voice profiles, streaming feedback, transcription,
  Foley conditioning, CLAP scoring, waveform inspection, ACE-Step analysis,
  MuScriptor piano-roll review, LoRA/LoKr dataset previews and live metrics,
  vector comparison, and protected-PII review.
- added a top-level Serving & Agents console with API preflight and lifecycle,
  external-server reconnection, LAN/auth safety, model residency and runtime
  policy, memory/CPU/Metal/thermal telemetry, request/cache/batching activity,
  and typed Pi agent readiness, installation, configuration, and sessions.
- added a top-level Runs & Operations workspace for local durable runs and Relay
  jobs, including polling, inspection, artifact fetch, reveal, cancellation,
  immutable retry, Relay profile setup, and device sign-in.
- added a first-class Plugin Manager with catalog search, channel selection,
  installed version/path and manifest verification, copyable pinned commands,
  confirmed install/update, reveal, doctor, and custom catalog support.
- added Model Health & Repair with structured manifest audits, confirmed repair
  of missing known manifests, correctness/performance quality suites, and
  durable JSON reports.
- added structured CLI data needed by these thin clients: runtime process and
  model-pool telemetry, agent status, enriched `plugin list --json`
  installation/verification state, and `model repair-manifests --json`
  preview/apply reports.

### Changed

- expanded Studio command coverage and inverse contract tests so every public
  CLI capability has an app-owned typed or utility path and every Studio option
  remains accepted by ArgumentParser.
- expanded the VitePress workflow, plugin, model-management, serving, image,
  video, music, speech, SFX, text, and vision documentation to cover the new
  first-class paths and their CLI/runtime contracts.
- kept Studio creator-facing and local: Relay and its node app continue to own
  node identity, fleet placement and scheduling, worker lifecycle, model
  distribution, inventory, and hardware telemetry. World/Cosmos authoring
  remains in the separate Diorama product rather than being duplicated.
- expanded the packaged app's camera and microphone permission/entitlement
  coverage for first-class live vision, recording, transcription, and voice
  reference workflows.

## 0.27.1 - 2026-07-27

### Added

- added Sparkle 2.9.2 to the macOS Studio with a standard Check for Updates
  command and daily background discovery through the stable HTTPS appcast.
  Updates are Developer ID signed, notarized, verified with a pinned Ed25519
  key before extraction, and delivered through a signed feed.

### Fixed

- made SCAIL-2 fast-profile preflight return a structured blocked report when
  its managed four-step adapter is missing or fails byte-count/SHA-256
  verification. Generation still resolves the adapter strictly before loading.
- bundled and signed Sparkle's versioned framework and nested helpers
  inside-out while preserving the Downloader service entitlements and framework
  symlinks.

## 0.27.0 - 2026-07-27

This release brings the macOS Studio to full public CLI capability coverage,
adds the production ACE-Step music workflow, promotes Laguna S 2.1 to managed
chat and serving with validated DFlash acceleration, and refreshes the public
VitePress documentation.

### Added

- added a machine-readable, shared 89-command CLI capability contract emitted by
  `mere.run catalog --json`, plus executable CLI-help, App-to-contract, and
  inverse contract-to-App drift tests.
- expanded the macOS Studio into typed Text, Image, Video, Music, Speech, SFX,
  Vision/VFX, adapter, durable-run, world, setup, model, plugin, Open WebUI, and
  API workspaces. Graph Studio and Node remain explicit deep-linked product
  boundaries rather than duplicated orchestration surfaces.
- added first-class LTX text/image/audio-to-video and start/end-keyframe
  conditioning, Wan TI2V, SCAIL-2, Cosmos3, mask preparation, latent export,
  and resident video sessions to the macOS app.
- added production ACE-Step cover/repaint/flow-edit/retake, candidate ranking,
  stems, recipes, LRC/DAW export, adapter training, and resident serving controls
  to the macOS app, alongside full image LoRA/edit/3D, text JSON/LoRA/KV, and
  Vision/VFX workflows.
- added typed ACE-Step task and checkpoint capability routing for text-to-music,
  repaint, cover, cover-nofsq, extract, lego, and complete. Invalid tasks now
  fail during CLI parsing, and Base-only operations fail before checkpoint
  weights load on Turbo/SFT models.
- added native ACE-Step repaint ranges with upstream-compatible chunk masks,
  source-silence conditioning, per-step clean-source injection, latent boundary
  blending, and post-VAE original-waveform splicing. New controls expose edit
  start/end, chunk-mask mode, preservation mode, and balanced-mode strength.
- added immutable XL-SFT and XL-Base managed checkpoints, native continuous
  non-Turbo inference with CFG/APG/ADG and Euler/Heun integration, adaptive
  draft/song/final/edit presets, 4B LM planning, and automatic duration.
- added warm resident music sessions and API batching, deterministic best-of-N
  seed fanout, technical candidate scoring/ranking, retake interpolation, and
  upstream-style semantic flow editing.
- added full resident API control parity for inference, guidance, cover,
  repaint, flow edit, reference audio, LM planning, VAE tiling, and task
  instructions. Batch items keep independent best-of-N counts and responses
  include their final effective conditioning metadata.
- added native stacked PEFT LoRA and LyCORIS LoKr inference plus ACE-Step
  flow-matching training through `music train-adapter`. Both formats were
  train-save-reload tested against the installed XL-Turbo checkpoint.
- added synchronized LRC, exact checkpoint/adapter recipe provenance, PCM16,
  PCM24 and Float32 export, normalization/fade/dither controls, extracted
  stems, and portable DAW/REAPER bundles.
- added generation recipe schema 2 with the final effective BPM, duration,
  key/scale, vocal language, and time signature after LM planning and explicit
  overrides.
- added exact min-p sampling across native MLX and llama.cpp text generation,
  OpenAI-compatible `min_p` requests, per-model runtime defaults, and the chat,
  tool-call, and code benchmark lanes. Filtered tokens retain exactly zero
  probability, greedy output is unchanged, and Laguna DFlash applies the same
  normalized distribution to draft sampling and target rejection correction.
  Laguna uses the measured `0.02` default while retaining explicit
  `--min-p 0` control; other managed-model defaults are unchanged.
- added managed, opt-in Laguna S 2.1 chat and OpenAI-compatible serving with
  immutable official target and DFlash companion revisions, explicit
  OpenMDW-1.1 acceptance, checkpoint validation, and hardware support
  guidance. Pulling `text-chat-laguna-s-2-1` installs both checkpoints;
  `text chat` and `api serve --engine text-chat-laguna` enable the validated
  sampling recipe and automatic DFlash routing without making the 74 GB pair
  a setup or machine default.
- added complete macOS Studio access to Laguna: model-aware API and Open WebUI
  routing, first-class min-p controls in Chat and Code, persistent min-p runtime
  policy in both model editors, and a typed target/DFlash benchmark workspace
  with checkpoint, decode, fixture, concurrency, adaptive-routing, response-log,
  and JSON controls.
- added lossless Laguna target verification, ragged continuous batching, and
  machine-readable acceptance, recovery, batching, prefill, and decode
  metrics. A length-aware output-budget router bypasses DFlash work for short
  requests, uses the measured 12-token proposal default, and falls back
  losslessly after one clearly low-acceptance round or two sub-threshold
  rounds. Greedy verification keeps the anchor, proposals, and target
  verification GPU-lazy until one round-level readback. A resident-process
  target/DFlash crossover benchmark records exact decode lengths, mixed
  concurrency, output fingerprints, and MLX memory.

### Changed

- sorted Laguna routed-expert prefill and multi-token verification work by
  expert before the NVFP4 gather matmuls, with the reference routing order
  retained for small decode forwards and as a
  `MERERUN_LAGUNA_SORTED_MOE=0` rollback path.
- fused small-route gate/up gather-GEMV plus SwiGLU for the measured Laguna
  NVFP4 and LFM2 affine-8 decode layouts. Both paths preserve the native down
  projection, fall back on incompatible shapes, and retain explicit
  environment rollback controls. The pinned MLX fork exposes the required
  quantized Metal helper headers only to custom kernels that request them.
- fused Laguna's measured M4 Max sorted NVFP4 prefill gate/up projections and
  SwiGLU with expert-aligned scheduling and linear permutation inversion.
  Native down projection, weighting, and reduction remain unchanged, with
  explicit rollback controls and portable fallback on every other layout.
- established a task-local MLX default stream for LFM2 chat and preparation,
  matching the other native MLX engines and fixing first use from a new Swift
  task.
- refreshed the pinned MLX and mlx-swift forks to MLX 0.32.1 while preserving
  native affine 1-bit Metal/CUDA execution, the generation-17 NAX correctness
  gate, and the Linux/CUDA bridge. The runtime and local gate now reject Metal
  libraries whose exact mlx-swift revision or generated-kernel hash does not
  match the compiled binary.
- changed `--non-cover` into a compatibility alias for the explicit
  `cover-nofsq` task instead of a boolean that could silently erase task
  semantics.
- source-conditioned ACE-Step tasks now inherit source duration and require
  source audio explicitly. Non-Turbo checkpoints now use their native
  guidance and continuous schedule rather than the distilled Turbo sampler.
- ACE-Step LM vocal-language metadata now accepts only the exact supported
  upstream language codes, normalizes valid codes to lowercase, and discards
  malformed multi-value or non-vocal planner output.
- resident music API requests now reject a model other than the loaded model,
  reject unsupported response formats with actionable JSON errors, and honor
  per-item candidate counts in heterogeneous batches.

### Fixed

- fixed macOS packaging so the inner app is notarized, stapled, and
  Gatekeeper-validated before the DMG is assembled; a notarized outer image can
  no longer conceal an unstapled app.
- fixed the open Advanced Studio surface so switching creation modes also
  switches to the matching typed command and carries over its quick-composer
  values.
- fixed ACE-Step prompt, unconditional, and automatic repaint chunk masks to
  match upstream boolean-mask semantics. The runtime previously supplied
  `2.0` where upstream converts that value to boolean `true` (`1.0`), causing
  stationary broadband-noise output from otherwise parity-matched components.
- fixed text-to-music LM conditioning so generated 5 Hz audio codes reach the
  diffusion model, and made `--seed` cover both LM planning/code sampling and
  diffusion for repeatable recipes.
- strengthened best-of-N ranking and the listening regression with spectral
  structure and tail-continuity metrics, so non-silent broadband noise and
  prematurely dead endings no longer pass as high-quality candidates.

## 0.26.0 - 2026-07-22

This release contains every change merged since `v0.25.0`: the LTX 2.3
draft/final product contract, the refreshed DwarfStar runtime, and a broad
documentation and CLI-help accuracy pass.

### Changed

- separated LTX video checkpoint quality from output modality. `video generate`
  now uses `--quality draft|final` and `--output-mode
  video-only|audio-video`, defaults to fast draft video-only, and supports the
  full dev + distilled-LoRA final pipeline without forcing an audio stream.
  The former `--variant distilled|unified-av` selector remains compatible
  (#206).
- clarified the LTX product workflow around fast draft iteration and
  higher-quality final renders: audio suppression controls the deliverable,
  while checkpoint selection controls the meaningful speed/quality tradeoff
  (#206).
- refreshed the bundled DwarfStar runtime for the DeepSeek V4 Flash premier
  agent tier from upstream `be434773` to `efdadd41`, including the current
  Metal kernels, server request hardening, KV-cache fixes, and session/runtime
  improvements while preserving the existing Mere launch and OpenAI-compatible
  API contract (#204).
- corrected drift and expanded coverage across the public CLI and docs,
  including configuration, model runtime and benchmarking, API vision routes,
  image, speech, text, video, vision, agent workflows, and site navigation
  (#203).

### Fixed

- fixed canonical `video-ltx23-full-mlx` inspection and validation when an
  existing compatible install still carries the legacy
  `video-ltx23-a2vid-mlx` manifest ID. Component reporting now uses the
  requested full layout while retaining an explicit compatibility warning
  (#206).
- fixed bare and explicit `video generate --variant distilled` requests on
  LTX 2.3 split MLX roots. The CLI now routes those roots through the native V2
  standalone-distilled transformer, preserves the video-only MP4 contract,
  skips unnecessary audio VAE/vocoder loading and decoding, and exposes phase
  timings without changing legacy merged distilled or unified-AV output
  (#206).

## 0.25.0 - 2026-07-21

This release contains every change merged since `v0.24.0` across native
Cosmos3 Edge inference, persistent action-conditioned worlds, and the SCAIL-2
recast workflow.

### Added

- added a native Swift/MLX implementation of NVIDIA Cosmos3 Edge through
  `video cosmos3`, covering text-to-image, image editing, text/image/video
  generation, policy prediction, action-conditioned forward dynamics, inverse
  dynamics, and image/video reasoning (#200).
- added the managed `video-cosmos3-edge-mlx` model with an immutable official
  snapshot pin, complete generation and understanding checkpoint validation,
  published per-mode sampling defaults, and explicit OpenMDW-1.1 model-license
  acceptance (#200).
- added `world serve --backend cosmos3` with normalized `camera_pose`
  trajectories, semantic camera controls, direct `model_space_actions`, warm
  model reuse, autoregressive seed progression, pixel-stable public-frame
  handoffs, and exact inverse traversal of cached navigation edges without
  stochastic regeneration (#200).
- added native Cosmos3 packed SigLIP2 vision, multimodal reasoner, tokenizer,
  action packing for all 15 published domains, shifted-flow UniPC schedules,
  Wan VAE loading, and generation/understanding mixture-of-transformers
  execution (#200).
- added independently generated Cosmos3 checkpoint inventories and numerical
  parity fixtures against pinned NVIDIA sources. Runtime inference neither
  vendors nor invokes upstream Python, PyTorch, or Diffusers code (#200).
- added a checksum-pinned, remote-only Apache-2.0 LightX2V four-step adapter
  to the managed adapter catalog for native SCAIL-2 rendering (#199).
- added review-first SCAIL-2 recast preparation with dense painted-mask
  corrections, replacement reference matting, stable multi-subject tracking,
  palette validation, immutable manifests, previews, and quality reports
  (#199).

### Changed

- made the proven four-step SCAIL-2 adapter recipe the default for
  `video animate`, including its 832x480 geometry, no-CFG Euler schedule, and
  shift 5. The configurable 40-step UniPC recipe remains available through
  explicit `--profile quality` selection (#199).
- changed native SCAIL-2 attention execution to split the query axis across
  independently evaluated Metal command buffers while preserving global
  key/value attention, keeping full 81-frame windows below the macOS GPU
  watchdog without introducing local or sliding-window attention (#199).
- extended persistent-world session responses and transition receipts with an
  explicit backend identity, action space/domain, and normalized model-space
  trajectory. `raw_actions` remains a compatibility alias (#200).
- documented the Cosmos3 model-license boundary, immutable NVIDIA source pins,
  native implementation provenance, public CLI modes, and world-session
  behavior in the model registry, guides, and third-party notices (#200).

### Fixed

- fixed SCAIL-2 reference and driving mask-role semantics for animation versus
  replacement, including legal palette handling, dense correction encoding,
  aspect-fit replacement references, and canonical white review backgrounds
  (#199).
- fixed SCAIL-2 tracking across collapsed masks and visibility gaps so objects
  can re-anchor from their seeds without swapping stable multi-subject IDs
  (#199).
- fixed `video animate --preflight` on clean installations so the default
  managed adapter is reported as a missing pinned input instead of throwing
  before the preflight report; real renders still require checksum-verified
  adapter installation (#200).

## 0.24.0 - 2026-07-19

This release contains the complete `v0.23.0..v0.24.0` delta: 22 commits
changing 115 files across model storage, live speech, documentation, Graph
Studio contracts, native SCAIL-2 video, and workflow-graph authoring.

### Added

- added byte-exact `model storage --json` accounting and dry-run-first
  `model gc`, including shared-payload ownership, legacy-link preservation,
  stale partial/snapshot/blob collection, macOS Studio cleanup previews,
  cross-process locking, and an ownership recheck before deletion (#190).
- added revision-addressed Hub snapshots, ETag-addressed hard-linked blobs,
  paginated tree discovery, and zero-copy adoption of matching legacy
  payloads (#190).
- added resident Parakeet live transcription for raw PCM and streamed files,
  preserving the V1 ready, partial, commit, stats, final, cancellation,
  silence, and bounded-backpressure contract already used by Qwen live ASR
  (#191).
- added live ASR backend capabilities to `mere.run status` so local and remote
  schedulers can deliberately select Parakeet or Qwen (#191).
- added generated command inventories, CLI/documentation ownership and
  navigation contract tests, and
  `scripts/update-docs-command-reference.sh` so command or runtime-page drift
  fails the normal repository gate (#192).
- added dedicated public guides for plugins, persistent worlds, Graph Studio,
  and the Graph v2 runtime generation while preserving Workflow Graph
  `schema_version: 1` as the stable portable ABI (#192, #193).
- added native Swift/MLX SCAIL-2 14B subject animation and replacement through
  `video animate`, including exact seven-color mask packing, mixed-stream RoPE,
  OpenCLIP and UMT5 conditioning, Wan 2.1 VAE support, 81/5 segmented clean
  history, additional references, Flow-UniPC CFG sampling, typed preflight,
  MP4 output, and a managed model ID for the separately packaged MIT-licensed
  MLX checkpoint (#194).
- added `video prepare-masks`, a typed native SAM 3.1 preparation workflow for
  one to six SCAIL subjects with reference-seeded preview masks, bounded
  corrections, independent video tracking, seven-color palette encoding,
  quality reports, immutable manifests, and Apple ProRes or FFmpeg output
  (#196).
- added first-class creative material nodes for reusable text, numeric, boolean,
  JSON, seed, choice, join, template, enhancement, and image-description
  workflows, with native deterministic intrinsics, strict template validation,
  explicit installed-model execution, recursive typed catalog schemas, frozen
  seeds, presentation metadata, synchronized public schemas and fixtures, and
  source-correlated run provenance (#197).

### Changed

- changed `model remove` to report referenced and reclaimable bytes and delete
  unshared backing payloads by default while preserving shared, external, and
  legacy-linked data. `--keep-cache` retains link-only removal, and model
  listings now label per-model values as non-additive `Referenced` bytes
  (#190).
- changed live `--backend auto` policy to match batch ASR: transcription uses
  fast Parakeet while translation uses quality-first Qwen (#191).
- refreshed the documentation homepage, getting-started flow, CLI reference,
  navigation, model sources, speech, workflow, storage, testing, and
  development guidance around all 22 top-level commands and the current
  runtime surface (#192).
- documented Graph Studio's local-first security boundary: native authoring,
  persistence, catalogs, validation, preflight, and execution use Tauri
  IPC/Rust without Python, a loopback HTTP API, authentication, or network
  access. Direct SSH, Relay, hosted Authorization Code + PKCE, and Mere Node
  device authorization remain explicit opt-in boundaries (#195).
- pinned the public SCAIL-2 MLX snapshot and kept checkpoint conversion,
  upstream PyTorch exporters, and publication tooling outside the runtime.
  Multi-reference ordering, tail pad/trim behavior, and driving-audio
  preservation now flow through native animation and replacement (#194,
  #196).
- extended graph catalogs and public schemas with recursive value shapes and
  presentation metadata, and propagated source graph/input fingerprints
  through materialized jobs and `run.json`. Graphs using creative material
  nodes require a 0.24.0-or-newer worker (#197).
- removed the untrusted Homebrew tap step from the hosted macOS CI lane and
  kept platform-specific ProRes round-trip coverage off headless runners
  (#196).

### Fixed

- fixed model-size reporting that double-counted shared symlink targets and
  allowed repo-flat caches, obsolete revisions, and incomplete downloads to
  accumulate indefinitely (#190).
- fixed SCAIL mask correction propagation so edits stay bounded, aligned
  native mask semantics with the pinned upstream fixtures, accepted upstream
  H.264 mask backgrounds, and matched upstream codec boundary margins (#196).

## 0.23.0 - 2026-07-18

### Added

- added checksum-gated canonical Gemma 4 chat templates, typed assistant
  tool-call and tool-response history, and a deterministic
  `model benchmark tool-continuations` lane for validating grounded final
  answers after one- and two-tool chains against real checkpoints.
- added a pinned `mlx-vlm` conversion script for reproducing the current Gemma
  4 12B affine 4-bit MLX artifact directly from Google's verified dense
  checkpoint without modifying an installed managed model, published the
  audited conversion as `Sawfwair/gemma-4-12B-it-MLX-4bit@v1.0.0`, and pinned
  managed compact Gemma pulls to the exact hosted release commit.
- added real-time Qwen speech transcription through `speech listen` and raw
  PCM stdin streaming, with bounded ingestion, adaptive speech detection,
  incremental mel/FFT processing, partial and silence-commit events, session
  rollover, exactly-once terminal results, and discoverable streaming protocol
  support in `mere.run status`.
- expanded portable workflow graphs with deterministic stable-topological
  parallel scheduling, graph-level concurrency limits, node-level bounded
  retries and timeouts, and fail-fast cancellation of in-flight child work.
- added verified cross-run node caching with dependency, argument, model,
  provider, and input-artifact fingerprints plus explicit `auto`, `never`, and
  `refresh` cache policies.
- added typed resource requirements and named secret references, with
  preflight enforcement for accelerator and system memory, disk, CPU, network,
  configured secrets, provider versions, and worker compatibility. Newly
  materialized graph jobs require a `mere.run` 0.23.0 worker or newer.
- added reusable plugin-side workflow composition, provider output-port
  references, structured catalog metadata, and shared compatibility fixtures
  for consistent graph decoding across Swift, Python, TypeScript, and Rust.
- added repeatable `run fetch --artifact <name>` selection with verified reuse
  of already-downloaded artifacts, allowing interrupted and partial remote
  result retrieval without transferring the complete artifact set again.
- added `graph run-job` and `graph submit-job` so one verified immutable export
  can execute unchanged through local, SSH, and Relay while mutable run state
  remains in a separate directory.

### Fixed

- fixed graph cancellation, retry, timeout, and resume cleanup so every owned
  child process is terminated and reusable outputs remain digest-verified.
- suppressed harmless SSH archive metadata warnings without hiding transfer or
  integrity failures.
- fixed canonical `image-zimage-nano` resolution for valid managed installs
  created from the current mflux mirror's legacy `@main` manifest.

## 0.22.0 - 2026-07-17

### Added

- added native LTX phase timing reports and a typed JSONL `video session`
  worker for resident standalone-distilled and full dev + distilled-LoRA
  inference. Full sessions keep the transformer resident and install all 1,660
  official mixed-rank LoRA targets as reversible runtime layers, preserving
  the base weights for dev stage one and enabling the adapter only for
  distilled stage two. On an M4 Max, matched resident requests reduced
  end-to-end time from 103.447 to 29.947 seconds (3.45x) for the standalone
  lane and from 347.040 to 235.862 seconds (1.47x) for the full lane.

- added fully native LTX 2.3 source-audio-to-video generation through
  `video generate --audio`, including exact 16 kHz stereo mel conditioning,
  the audio VAE encoder, frozen-audio multimodal guidance, full/dev stage one,
  streaming distilled-LoRA stage two, the shared managed
  `video-ltx23-full-mlx` bundle for both unified AV and A2Vid, compatibility
  resolution for the former `video-ltx23-a2vid-mlx` ID, structured preflight
  reporting, and original source-segment MP4 muxing without a soundtrack-only
  fallback.

- added managed `text-chat-bonsai-27b-1bit` and
  `text-chat-bonsai-27b-2bit` support for Prism ML's packed binary and ternary
  dense Qwen3.6 27B vision/reasoning checkpoints, including exact revision
  pinning, native packed linear and embedding execution, the published 262K
  context and sampling defaults, OpenAI-compatible image inputs, and opt-in
  affine 4-bit or 8-bit KV caches for long-context memory control.

- added managed Buffalo-L face analysis through `vision face detect`, `embed`,
  `compare`, and warm-session `batch`, including RetinaFace-style boxes and five-point landmarks,
  normalized 512-dimensional ArcFace embeddings, CPU/CoreML execution-provider
  controls, machine-readable JSON, and exact checkpoint validation.

- added constrained `json_object` generation for native MLX Gemma and
  Qwen-family chat models through OpenAI `response_format` and the new
  `text chat --response-format json_object` option. The runtime now enforces a
  complete root-object JSON grammar token by token, disables thinking and
  speculative/batched/pipelined Qwen decoding for JSON requests, advertises
  structured JSON without strict JSON Schema support, and rejects the still
  unsupported llama.cpp/GGUF Q36 lane explicitly.
- added Workflow Graph V1 with typed LoRA, image, and video nodes; immutable
  content-addressed job bundles; local and resumable graph execution; the
  public graph worker protocol; SSH and direct relay executors; and unified
  inspect, watch, fetch, cancel, retry, and remote-list commands.
- added provider-qualified graph nodes backed by a versioned plugin process
  contract, exact provider catalog pinning, typed scalar/JSON/directory/
  collection ports, structured NDJSON node events, and provider capability
  reporting through local, SSH, and relay workers.
- added dependency-scoped node fingerprints, exact model/adapter/provider
  provenance, verified resume admission, typed artifact manifests, and stable
  canonical hashes for portable execution and reproducible retries.
- added durable mere.world relay sign-in with automatic refresh-token rotation,
  relay fleet inspection and node inventory refresh, typed no-eligible-node
  diagnostics, resumable artifact transfers, and per-job execution telemetry.
- added a checksum-pinned public adapter catalog and `mere.run adapter list`
  / `mere.run adapter pull` commands, beginning with the promoted Mere Platform
  Assistant v22 release for Gemma 4 12B 4-bit. Text chat and API serving now
  accept the catalog id `mere-platform-assistant` anywhere `--lora` accepts a
  local adapter path.

### Changed

- upgraded the shared Prism packed binary and ternary kernel stack used by the
  new Bonsai 27B text models and the existing `image-bonsai-binary` and
  `image-bonsai-ternary` generators. Matched M4 Max release runs measured 67.80
  and 45.04 decode tokens/s for the 1-bit and 2-bit text models, plus 9.91 and
  14.04 seconds for four-step 512x512 binary and ternary image generation.
- enabled Krea 2 LoRA-training and adapter-backed image graph stages on
  constrained CUDA workers through 4-bit bases, shape-scoped quantized
  fallbacks, sequential model phases, and Linux-package CUDA discovery.
- added CUDA 12.8-aware Debian metadata for Linux release artifacts, including
  Lambda Stack-compatible dependency alternatives alongside the CUDA 13.0
  dependency family. Packaging still derives the toolkit major from the linked
  `libcudart` SONAME and fails closed for unknown majors unless a maintainer
  supplies the complete dependency override.
- standardized restricted-model usage terms and explicit acceptance across
  model listing, information, pull, preflight, setup, Studio, and related
  command guidance while retaining upstream license and notice artifacts.
- refreshed the README capability map and CLI documentation around the current
  modality-first command surface, Relay/Nodes, portable workflows, adapters,
  and the official plugin ecosystem.

### Fixed

- added native affine 1-bit CUDA quantize, dequantize, and matrix-vector
  execution to the pinned MLX fork. Linux CUDA now keeps Prism Bonsai binary
  text and image projections packed during inference instead of materializing
  dense weights; 2-bit and wider models retain their existing dispatch paths.
  On an NVIDIA GB10, matched 32-token Bonsai 27B runs measured 16.74 decode
  tokens/s for native 1-bit versus 4.15 for the dense fallback and 14.71 for
  native 2-bit. One-step 512x512 binary and ternary image runs also completed
  through their respective native 1-bit and 2-bit transformer paths.
- updated the official plugin catalog default and bundled plugin guide to use
  the live `sawfwair/mere-run-plugins` repository after the old catalog path
  was retired.
- kept image-generation graph preflight declarative so it no longer initializes
  Metal merely to describe the selected backend, and included bounded stderr,
  stdout, and termination details when a child preflight fails.
- packaged the ONNX/CoreML face-analysis runtime correctly in the signed macOS
  app bundle.
- preserved Swift 6.0 Linux CLI compatibility for the pinned MLX Swift fork
  through a CPU-compatible base manifest while retaining the Swift 6.3
  CUDA/CGen package graph, and corrected literal quant-mode reporting in the
  DGX Spark e2e sweep.
- kept CUDA quant-kernel capability decisions isolated by bit width, group
  size, and quantization mode, and routed fused projections plus tied 1-bit/
  2-bit output embeddings through the dense fallback when the native CUDA
  matrix kernel cannot execute them.

## 0.21.0 - 2026-07-14

### Added

- added native Swift/MLX Microsoft TRELLIS.2-4B image-to-3D reconstruction at
  512 resolution, including direct official safetensors loading, pinned DINOv3
  ViT-L/16 conditioning, three 12-step flow stages, sparse ConvNeXt O-Voxel
  shape/PBR decoding, flexible-dual-grid mesh extraction, managed model pull,
  separate image/vision CLI commands, and hashed OBJ/PLY/GLB plus six-channel
  `.pbrvox` material artifacts. The DINOv3 dependency remains separately
  license-gated and requires user acceptance/authentication.
- added native Apple-platform VFX primitives through `vision pose` and
  `vision flow`, with body/hand/face landmark JSON and dense Middlebury `.flo`
  optical-flow output from the system Vision framework.
- added native Swift/MLX geometry and depth workflows: MoGe-2 single-image
  metric geometry, Video Depth Anything temporal depth, and Depth Anything 3
  multi-view camera solving and point geometry. The commands emit bounded,
  provenance-rich depth, confidence, camera, EXR, PLY, GLB, preview, and
  3DGS-initialization artifacts as appropriate to each model.
- added native TripoSR single-image and InstantMesh four/six-view object
  reconstruction, with managed converted checkpoints, deterministic input
  admission, native isosurface extraction, and hashed OBJ/PLY/GLB run
  artifacts. InstantMesh intentionally does not bundle or invoke Zero123++.
- added native Swift/MLX Wan 2.2 TI2V-5B image-to-video generation and reusable
  warm world sessions with first-frame conditioning, camera controls, terminal
  latent chaining, managed checkpoint verification, and MP4/PNG artifacts.
- added the native DreamX causal world runtime and `world` CLI, including the
  converted AR transformer, persistent block-causal and cross-attention caches,
  PRoPE camera conditioning, multi-transition session state, and a loopback
  `world serve` API with asynchronous jobs, progress, cancellation, reset, and
  unload. The converted causal checkpoint remains a local-only managed artifact
  because the public FP32 file is not the streamed BF16 MLX layout.
- added native MMAudio large 44.1 kHz text-to-audio and video-to-audio SFX
  generation, including managed pinned assets, DFN5B CLIP and Synchformer video
  conditioning, the joint/fused MMDiT flow model, magnitude-preserving VAE,
  BigVGAN-v2 decoding, negative prompts, preflight support, and explicit
  CC-BY-NC-4.0 checkpoint, Apple research-only CLIP, and MIT BigVGAN licensing
  metadata.
- added explicit affine 8-bit resident KV caches for Gemma4, Qwen-family, and
  LFM2 plus opt-in compressed-MLA and fused sparse-MoE execution for the native
  Psi/GLM runtime, with numerical, structural-memory, and policy tests. Affine
  8-bit is a memory control relative to full-precision KV; Gemma Turbo's default
  4-bit TurboQuant cache remains smaller.
- added `image generate --progress-json`, a machine-readable progress stream
  for wrappers: one JSON object per event on stderr
  (`{"event":"progress","stage":"denoising","step":2,"total_steps":4}`),
  replacing the human-readable progress text and taking precedence over
  `--quiet` for progress output.
- added native MuScriptor full-mix audio-to-MIDI transcription through
  `music transcribe`, with managed small/medium/large checkpoints, exact HTK
  mel preprocessing, MLX transformer inference, instrument conditioning,
  JSON/JSONL note events, and multi-track MIDI output.
- added native MuScriptor musical-context enrichment for MIDI output: tempo,
  beat phase, meter, and key detection with per-field confidence, reviewable
  beat-position JSON, and standard MIDI tempo/time/key meta events without
  quantizing source-relative note timing.
- added catalog-backed managed-model download size estimates so model listings,
  capabilities, Studio readiness, and pull preflights can show the expected
  local storage commitment before a checkpoint download begins.

### Changed

- upgraded TRELLIS.2 appearance and geometry export with glTF-spec linearized
  vertex colors, material-factor normalization, deterministic PBR texture-atlas
  baking into self-contained textured GLB, a watertight narrow-band remesh,
  closed-rim capping, morphological cavity sealing, and closest-surface color
  projection. `--texture-seed` can now re-roll appearance independently while
  preserving structure and shape from the base seed.
- polished the macOS Studio app: narrow windows keep an icon rail for mode
  navigation instead of hiding the sidebar; image generation shows a
  determinate per-step progress bar (parsing both the human `Generating (N/M)`
  stderr text and the `--progress-json` event stream); example prompt chips
  wrap instead of truncating; a blank chat no longer shows a duplicate
  "New chat" header; the composer's model pill shows a human-readable model
  name (exact id in the tooltip) and the paste button appears only when the
  clipboard holds an image; results cap to a readable width on wide windows;
  Listen uses a mic-badged waveform icon; sidebar footer controls use themed
  styling.
- overhauled the public docs theme with bundled typography, refreshed code
  presentation, and upgraded local search styling.
- reduced autoregressive prefill and decode work across shared Qwen, ACE-Step,
  ASR, TTS, OCR, VLM, MuScriptor, and Falcon paths with final-position output
  projection, pipelined GPU sampling, compact grouped-query caches, and true
  cached Falcon grounding.
- kept Qwen-VL caption prefill, deep-stack features, sampling, and decode inputs
  on device. A matched three-run M4 Max release gate measured a 2.54-second
  median versus 2.67 seconds (-4.9%) and 2.03 versus 2.13 GB RSS (-4.7%), with
  byte-identical captions.
- kept the shared autoregressive GPU queue saturated after first-token
  confirmation while preserving the final-token boundary fast path. A matched
  96-token LFM2 release A/B on an M4 Max 128 GB measured 63.25 versus 62.47
  decode tokens/s (+1.2%) and 9.61 versus 9.79 GB peak physical footprint
  (-1.8%).
- generalized batched MuScriptor decode across independent audio chunks and
  made `music transcribe --chunk-batch-size` a safety upper bound, adaptively
  clamped by current MLX unified-memory headroom, compute-type-scaled lane
  estimates, and a model-complexity live beam budget. Oversized requested beams
  retain their search width by microbatching forwards to the lane budget. Beam
  search preserves independent typed cache lanes throughout. In a
  matched warm M4 Max 128 GB large-model beam-4 run, the selected two-chunk
  group had a 3.69-second median and 50.38 GB peak footprint versus the
  pre-batching baseline's 22.38 seconds and 11.15 GB; all output hashes matched.
  One chunk took 4.70 seconds at 28.17 GB, while four chunks was dominated at
  6.16 seconds and 87.48 GB and is now capped for that model/beam combination.
- enabled compatible-row continuous decode batching automatically for Gemma4,
  Qwen-family, and LFM2 serving when `--max-active-requests` is above `1`.
  Engine-specific environment variables remain force-on/force-off overrides;
  LFM2 uses ragged row-offset-aware KV lanes, batched short-conv state, one
  sampling readback per step, immediate finished-row compaction, and exact
  serial fallback for incompatible caches. Two simultaneous matched 96-token
  LFM2 requests completed in 0.932 seconds versus a 1.148-second baseline tail,
  about 23% higher aggregate throughput.
- changed Linux CUDA quantized matmul selection to probe native
  `quantized_mm` and `GatherQMM` independently, retaining an automatic dense
  fallback for runtimes that do not provide either kernel; Linux native
  preparation also skips unused llama tools and server targets.
- generalized batched classifier-free guidance across Qwen Image Edit, Z-Image,
  FLUX.2 Klein, and HiDream O1, with a shared policy, model-specific overrides,
  an automatic estimated-MLX-allocation-headroom gate, and exact serial shape
  fallbacks. Forced batching bypasses the estimate and can increase peak memory
  or exhaust unified memory.
- moved LTX tiled VAE overlap blending from per-tile CPU readbacks and Swift
  pixel loops to device-side MLX accumulation and normalization.
- streamed LTX video frames directly to FFmpeg stdin or AVAssetWriter one frame
  at a time while overlapping the next device transfer, avoiding a monolithic
  host frame buffer or raw-video spool. LTX audio is transferred and written in
  aligned chunks, and float WAV output supports incremental writes without a
  second whole-file `Data` copy.
- enabled supported fused scaled-dot-product attention shapes by default for
  SAM 3.1, LightOn OCR, and selected vision encoders, with
  `MERERUN_FUSED_SDPA=0` as the portable fallback. Installed release checks
  measured about 3% lower SAM text-prompt latency with 13.2% lower peak
  footprint, and 1.46x LightOn OCR throughput with 55% lower peak footprint;
  RSS stayed effectively flat in both cases.
- removed Ideogram 4's redundant single-segment block mask by default. Custom
  Ideogram QKV-normalization, AdaLN, and residual kernels remain opt-in through
  `MERERUN_IDEOGRAM4_FUSED_KERNELS=1`: microbenchmarks improved, but the
  installed-checkpoint warm path was 1.65x slower with no MLX peak-memory win.
- kept the most recently used embedding, image, image-edit, TTS, and ASR
  sidecar runtimes resident in `api serve`; matching requests now reuse loaded
  model state, concurrent use of mutable generators is serialized, and
  switching models unloads the previous resident before loading its
  replacement. Cold sidecar work is exclusive across lanes, and catalog/path
  size estimates plus conservative working-set floors trigger proactive idle-resident eviction or reject a load
  projected to cross the configured hard memory guard. Sidecars use a
  bounded five-minute idle TTL with autonomous expiry, poll live managed-model
  `pinned` and `ttlSeconds` changes while idle, join memory-pressure eviction,
  and report residency/readiness/counters under `/runtime/status` and
  `mere.run status` without evicting active or queued work. The special
  `qwen-image-edit` repository lane is resident but currently uses default
  lifecycle settings because it is not configurable through `model runtime`.
- measured the resident API path with three matched release requests per lane:
  median latency fell from 2.10 to 1.23 seconds for TTS (-42%), 0.154 to 0.057
  seconds for ASR (-63%), 1.193 to 0.710 seconds for a one-step image request
  (-40%), and 0.021 to 0.013 seconds for embeddings (-38%). TTS and ASR outputs
  were byte-identical; retained models remain subject to the documented idle
  TTL and memory-pressure eviction policy.
- extended fair FIFO request admission to every local inference route, so the
  default `--max-active-requests 1` serializes chat and media activation peaks;
  explicit runtime model load/unload maintenance shares the same queue, and
  higher concurrency remains an explicit throughput and unified-memory choice.
- bounded API embedding requests to 256 texts and 2 MiB of UTF-8 content, then
  length-packed 8,192-token-capped rows into sequential batches with at most
  8,192 padded tokens while preserving response order.
- bounded OpenAI-compatible image generation and edit requests to dimensions
  divisible by 16 from 16 through 4,096 pixels and 4,194,304 total pixels, and
  return malformed image/TTS JSON as `400 invalid_request_error` responses
  rather than server errors.
- bounded explicit image inference to 100 steps, ASR decode to 4,096 tokens,
  and combined TTS input/voice instructions to 32 KiB of UTF-8 text so one API
  request cannot grow compute or prompt tensors without limit.
- switched Darwin memory-guard decisions to `ri_phys_footprint`, which accounts
  for unified-memory allocations that RSS can miss; status retains RSS for
  compatibility and other platforms continue to use it as the fallback.
- pinned the Linux CUDA CMake bridge to the exact `mlx-swift` checkout selected
  by SwiftPM under the active Linux Swift toolchain;
  `MLX_SWIFT_CUDA_COMMIT` remains an explicit diagnostic override.
- gated default CUDA `.deb` metadata on a linked CUDA 13 `libcudart` SONAME;
  other or unknown toolkit majors now fail closed unless a maintainer supplies
  the complete `MERERUN_PACKAGE_LINUX_DEPS` override. Tar packaging is unchanged.
- changed the default code-benchmark model set to the models supported and
  recommended for the current machine instead of a fixed cross-machine trio.

### Fixed

- fixed explicit `--models-root` and `MERERUN_MODELS_DIR` overrides so model
  pull preflight reports and follow-up actions keep the requested path even
  before that model-store directory exists.
- fixed DreamX camera compilation so the final aligned view reaches the
  requested translation or rotation magnitude instead of scaling motion by the
  full pixel-frame count.
- fixed Linux Swift 6 build compatibility across package manifests and the new
  MMAudio and TRELLIS.2 runtime paths.
- fixed repeat Linux packaging in an existing output directory so the
  regenerated checksum manifest does not include and invalidate its previous copy.

## 0.20.0 - 2026-07-07

### Added

- added `run list --json` and `run inspect --json`, typed readback reports for
  durable run directories, structured report JSON files, and saved run-plan JSON
  files. `run list` discovers existing artifacts under a workspace root and
  emits per-entry inspect actions; `run inspect` summarizes run status,
  manifests, events, actions, and artifacts without starting a workflow.
- added legacy/plugin run manifest readback to `run inspect --json`, so older
  runpod-backed run folders surface provider, GPU, dataset, recipe, command,
  status, and sample/artifact files as warning-level entries instead of opaque
  decode blockers.
- added compact run metrics to `run inspect --json`, including loss CSV summary,
  latest loss, step range, sample image count, checkpoint count, and adapter
  count for durable run directories.
- added `created_at` and `updated_at` fields to `run list --json` entries when
  known from native manifests, events, legacy/plugin manifests, reports, or
  saved plans, so wrappers can sort workspace run browsers without extra
  inspection passes.
- added optional per-candidate LoRA preflight commands to
  `image dataset discover --json` via `--training-output-root`,
  `--training-model`, and `--training-recipe`, so wrappers can turn discovered
  dataset leaves into concrete `image train-lora --preflight --json` actions.
- added `image generate --preflight --json`, a typed structured preflight report
  for local image generation. It checks model availability, input/reference
  files, LoRA files, structured-prompt paths, output overwrite risk, and emits
  declarative follow-up actions plus `result.run_plan` before loading the model
  or writing an image.
- added `image run-plan` support for saved `image.generate` plans, allowing
  generation plans emitted by preflight JSON to be preflighted, materialized into
  durable run directories, or executed later without reconstructing CLI
  arguments.
- added `model pull --preflight --json`, a typed structured preflight report for
  managed model downloads. It checks catalog source availability, machine
  support, installed state, model-store and hub-cache paths, disk headroom, and
  emits declarative pull/open actions before downloading.
- added `api serve --preflight --json`, a typed structured preflight report for
  the local OpenAI-compatible server. It checks host/port settings, non-loopback
  auth requirements, selected engine/model availability, LoRA paths, runtime
  limits, KV cache settings, companion models, and emits redacted start/status
  actions before starting the server or loading a model.
- added `video generate --preflight --json`, a typed structured preflight
  report for native LTX video generation. It checks prompt/options, model root
  availability, image and end-keyframe paths, output overwrite risk, resolved
  dimensions, resolved frame count/duration, unified AV fps warnings, and emits
  declarative start/pull/open/reveal actions before loading MLX or writing MP4s.
- added `vision track --preflight --json`, a typed structured preflight report
  for SAM 3.1 video tracking. It checks video path availability, prompt/box/point
  parsing, init/end frame options, threshold/resolution limits, model
  availability, output/json/mask destinations, and emits declarative start,
  pull, reveal, and open actions before loading SAM or extracting frames.
- added `sfx video generate --preflight --json`, a typed structured preflight
  report for Woosh video-to-audio generation. It checks raw-video versus `.npy`
  feature input mode, output WAV state, VFlow/DVFlow model availability, raw
  video Synchformer requirements, duration/steps/CFG/renoise options, and emits
  declarative start, pull, reveal, and open actions before loading MLX or
  generating audio.

### Changed

- clarified that NVIDIA GB10/DGX Spark remains a supported Linux arm64 CUDA
  package target when artifacts are built and smoke-tested on matching hardware.

### Removed

- removed GitHub Actions workflows that produced release artifacts from the
  public repository; local macOS and Linux packaging scripts remain available
  for reproducible builds.

## 0.19.0 - 2026-07-04

### Added

- added native `text train-lora` for reviewed chat-style SFT data, with
  Gemma4 LoRA injection, loss-masked training batches, JSONL dataset loading,
  training metrics, generated artifacts, and a loopback viewer through
  `--visualize`.
- added `image train-lora --preflight --json`, a typed structured preflight
  report for expensive LoRA runs. It checks dataset/caption shape, edit-pair
  mismatches, placeholder text, duplicate captions, model-family support,
  output overwrite risk, and emits follow-up actions instead of starting
  training blindly.
- added CoreMIDI steering for `music realtime` on macOS, including
  `--list-midi-inputs`, `--midi-input`, channel/note-offset filters, a robust
  MIDI 1.0 stream parser, note on/off handling, repeatable `--midi-cc`
  mappings, and `--midi-monitor`/MIDI logging flags for diagnosing live
  controller input before loading Magenta RT2.
- added `model benchmark code --thinking` for reasoning-enabled code evals.
  The benchmark keeps reasoning split away from scored code and disables
  HumanEval stop sequences that can fire inside a thinking block.
- added Ornith support to the `model benchmark q36-mtp` lane so MTP sidecar
  experiments can be measured against `text-agent-ornith-9b` and
  `text-agent-ornith-35b-mlx` with the existing counters.
- added an env-gated Q35 reference-parity harness:
  `MERERUN_Q35_DEBUG_LAYER_DUMP`, `MERERUN_Q35_DEBUG_PROMPT_TOKENS`, and
  matching mlx_lm dump/compare scripts under `scripts/reference-parity/`.
  Self-parity gates cannot catch defaults that are wrong the same way on both
  sides, so this compares against an independent implementation.
- added `scripts/build_mlx_metallib.sh`, a stamped MLX Metal kernel-library
  builder/verifier that records the mlx core version, mlx-swift pin, toolchain,
  and kernel-source hash next to `default.metallib`.
- added Linux CUDA package hardening for release artifacts: CUDA package
  suffixes, CUDA runtime/JIT `.deb` dependencies, CUDA CCCL discovery in the
  installed launcher, and an arm64 release guard that requires
  `MERERUN_LINUX_ACCEL=cuda` for meaningful arm64 packages.
- added docs for the mlx-swift fork policy, the measured compiled-call
  overhead cliff, and why the public repo stays on stock upstream mlx-swift
  until the fast-path lock removal is proven thread-safe.
- added image-generation docs for applying Klein LoRAs to reference images with
  `--ref-image`, including starting strength/LoRA-scale guidance.

### Changed

- shipped a large decode-performance train across Gemma4 and Q35. Measured
  highlights include Q35 MoE decode improving from 53.1 to 87.3 tok/s,
  Q35 prefill from 558-703 to 803-847 tok/s, Gemma4 sampled chat from
  26.0 to 30-35 tok/s, Gemma4 short-prompt TTFT from 5.4s to 2.7s, and
  quantized-KV long-context decode copy traffic dropping from about
  1.4 GB/token to zero.
- changed Q35 prefill chunking from 512 to 1024 tokens by default, with
  `MERERUN_Q35_PREFILL_CHUNK_TOKENS` for controlled overrides. Warm Ornith
  35B MLX prefill now reaches roughly 1350 tok/s in serve mode while keeping
  greedy output byte-identical across exact causal chunk sizes.
- optimized native text LoRA training with gathered lm_head loss,
  logSumExp-minus-gather cross entropy, async loss-readback cadence, a
  text-appropriate MLX buffer-cache cap, and mid-run partial checkpoints.
  Long 12B-4bit QLoRA steps improved from about 33.0 to 24.7 s/step while
  steady memory dropped from about 111 GB to 38 GB.
- optimized Q35 decode with fused q/k/v quantized projections, batched
  GPU-side sampling, stacked gate/up expert matmuls, and Q35 prefix/prefill
  plumbing that keeps sampling and prefill work on the GPU longer.
- optimized Gemma4 decode with pipelined sampled-token readback, top-p
  prefiltering, fused quantized projection loads, in-place quantized KV cache
  growth, single-query sliding-window cache reuse, final-position-only prefill
  logits, and MTP round batching for greedy verification.
- optimized LFM2 repeated-prompt serving with opt-in prefix-KV reuse and fork
  isolation for `KVCacheSimple`; local repeated-prompt TTFT moved from about
  11.7s to 0.3s in the measured lane.
- optimized Qwen3 TTS with GPU-side sampling and a depth-1 pipelined talker
  decode path, yielding roughly 20-25% faster local synthesis in the measured
  lane.
- optimized STT, OCR, embeddings, GLM-4.7 Flash, and ACEStep LM paths by
  reducing readbacks and batching decode/sampler operations; OCR throughput
  improved by roughly 17% in the measured lane.
- optimized FalconPerception decode with an O(T) KV cache and gated trace-only
  heads, replacing repeated full-prefix work in the vision-language path.
- tightened denoise-loop hygiene across HiDream, Klein, and Krea2 by
  precomputing sigma/control values, gating debug-only work, and hoisting
  repeated setup out of inner loops.
- made Magenta RT2 prompt swaps opt-in non-blocking, with a 1ms prompt-wait
  poll so realtime audio generation can keep moving while control state
  changes.
- Ornith lanes (`text-agent-ornith-9b`, `text-agent-ornith-35b-mlx`) now
  generate with thinking enabled by default in `text chat` and `api serve`,
  and default to the model's published sampling (temperature 1.0, top-p 0.95,
  top-k 20) when none is set explicitly. These R1-style tunes degenerate into
  repetition loops or signature echo without reasoning. `text chat` gains
  `--no-thinking` to disable reasoning generation and `--top-k` for explicit
  cutoff control; reasoning output stays hidden unless `--thinking` is passed.
  Other Qwen-family lanes keep the existing no-think default.
- improved the macOS Studio interface with a more polished command surface,
  clearer generated-media handling, and command-catalog coverage for the newer
  music, benchmark, plugin, and Open WebUI flows.
- refreshed release and Linux documentation around the supported public
  boundary: macOS app/DMG remain macOS-only, Linux artifacts stay headless
  CLI-only, x86_64 CPU/CUDA artifacts are the hosted release lanes, and arm64
  release packaging is CUDA/self-hosted only.
- bumped GitHub Actions dependencies, including checkout, upload-artifact, and
  action-gh-release, to the current major versions used by the release lanes.

### Fixed

- Qwen-family (Q35 runtime) MoE routing now renormalizes top-k router scores
  by default, matching the Qwen3.5 architecture default in HF transformers
  and mlx_lm. Checkpoints that omit `norm_topk_prob` (Ornith 35B, Qwen3.6
  nano) were previously routed with un-renormalized scores, dampening every
  MoE block's output by the top-k softmax mass and compounding into
  systematically repetition-biased logits, so reasoning models looped instead
  of terminating. Per-layer hidden states now match the mlx_lm reference to
  within quantized-kernel noise, and greedy decode openings match verbatim.
- `api serve` chat completions now report real `prompt_tokens` in the `usage`
  object for both streaming (`stream_options.include_usage`) and non-streaming
  responses, and `total_tokens` includes the prompt side. Previously
  `prompt_tokens` was always `0` and `total_tokens` only counted completion
  tokens.
- fixed stale MLX metallib handling. The runtime now detects unstamped or
  mismatched `default.metallib` resources, can replace stale libraries from a
  matching build product, fails loudly when no compatible metallib is
  available, and keeps the app bundle layout notarization-safe by flattening
  MLX resources under `Contents/Helpers`.
- fixed the Magenta RT2 engine failure caused by an unhydrated LFS metallib and
  removed the unsafe swap option that made the failure mode harder to reason
  about.
- fixed Linux CUDA Swift support linkage so hosted CUDA package builds can link
  against prepared native mlx-swift artifacts and explicit CUDA library paths.
- fixed macOS package bundle path capture in packaging scripts so release
  workflows inspect and sign the bundle that was actually built.
- fixed SAM 3.1 text-prompt tokenizer installation so segmentation prompts use
  the intended tokenizer assets.
- fixed strict-concurrency and stale test-support issues surfaced by Linux
  builds after the Qwen3 TTS pipelining work.
- fixed local generated artifacts by ignoring the root `live.wav` capture file
  without broadly ignoring audio fixtures.

### Removed

- removed public-repo maintainer release command wrappers; release orchestration
  now stays outside the public OSS distribution.

## 0.18.0 - 2026-07-01

### Added

- added `image train-lora --visualize` and `image visualize-run` for a
  loopback LoRA training dashboard that reads run manifests, loss CSVs,
  typed JSONL progress events, samples, checkpoints, and adapter artifacts.
- macOS Studio app: inline audio/video playback (AVKit / AVAudioPlayer) for
  generated speech, music, sound effects, and video; determinate download and
  generation progress with bytes, speed, and percentage; drag-and-drop file
  attachment; a searchable run library with rename and delete; and a first-run
  welcome flow.
- macOS Studio app: a `Sound FX` mode plus Advanced templates wrapping
  `sfx generate` and `sfx video`; voice-cloning controls for `speech synthesize`
  (mode / profile / reference audio / save-profile); a Hugging Face token field
  backed by `config set hf-token`; run-completion notifications; a real Run/Help
  menu; and an app↔CLI version display.
- macOS Studio app: hardened-runtime entitlements, Info.plist camera/microphone
  usage strings with a runtime camera-permission gate for `vision track-live`,
  a notarization-safe bundle layout (executable code moved out of
  `Contents/Resources`), and `scripts/package-macos.sh` plus a `macos-release`
  workflow that build, Developer ID-sign, notarize, staple, and publish the DMG.
- added `mere.run plugin { list, info, install, doctor }` for live official
  companion-plugin catalog discovery, `pipx` install previews, opt-in
  execution, and post-install manifest verification.
- added hosted Linux x86_64 CUDA release artifacts alongside the default
  x86_64/amd64 CPU tarball and Debian package lanes.
- added dedicated benchmarking docs plus local `model benchmark api-workload`
  and `model benchmark code` lanes for serving workloads and generated-code
  eval slices.
- added `vision caption --prompt-file`, `--focus`, and `--trigger-token` for
  domain-aware dataset captions and deterministic LoRA trigger prefixes.
- added FLUX.2 Klein support to `image train-lora` when `--model` resolves to a
  Klein base model, reusing the native Swift Klein LoRA trainer.
- added `image train-lora --checkpoint-interval` for FLUX.2 Klein so
  intermediate adapters can be compared instead of relying only on the final
  LoRA checkpoint.
- added the `image-klein-base-9b` managed model id for the undistilled BF16
  FLUX.2 Klein Base 9B LoRA-training target.
- added native `vision ocr --backend infinity` support for Infinity-Parser2,
  with managed `vision-ocr-infinity-flash` and explicit-pull
  `vision-ocr-infinity-pro` model IDs, plus `--infinity-runtime external` for
  upstream parser/vLLM parity checks.
- added `vision-ocr-infinity-pro-int8` as an explicit-pull native Infinity
  Pro OCR option for quality-focused evals while keeping LightOnOCR as the
  default `vision ocr` backend.
- added `text-code-north-mini` as a managed GGUF coding model target for Cohere
  Labs North Mini Code through the local `text-code` runtime.
- added `text-agent-ornith-9b` as an experimental native Qwen-family MLX/OptiQ
  coding-agent target backed by the pinned public Ornith 1.0 9B snapshot.
- added `text-agent-ornith-35b-mlx` as a local native Qwen-family MLX Q4
  coding-agent target for testing converted Ornith 1.0 35B snapshots.
- added `text-agent-ornith-35b` as a managed native GGUF coding-agent target
  for larger Ornith evals through the existing `text-code` runtime.

### Changed

- improved native Qwen-family and Gemma decode paths, including Q35 switch
  routing alignment with MLX-LM, dense-path MLXFast attention learnings, and
  faster Gemma4 greedy decode.
- locked fast Krea and Klein LoRA recipes to the proven local training step
  counts used for the current native image-training workflow.

### Fixed

- macOS Studio app: Read Image inspect/caption are no longer blocked (the CLI
  auto-downloads the vision-language model); child CLI processes (including a
  long-lived `api serve`) are terminated on app quit instead of orphaned;
  partial UTF-8 output split across pipe reads is no longer dropped; the invalid
  `finder` SF Symbol is replaced; a window minimum size prevents prompt-bar
  clipping; and library persistence failures are surfaced instead of swallowed.
- fixed `image generate --input` for FLUX.2 Klein by routing the input through
  Klein reference-image conditioning, and clarified `--ref-image` support in
  CLI help and docs.
- fixed mflux-format FLUX.2 Klein transformer loading by mapping
  `time_guidance_embed.linear_*` weights into the native Swift transformer's
  nested timestep embedder path.
- split `<think>...</think>` model output into preserved reasoning metadata and
  visible response text across native chat responses, API non-streaming output,
  and code benchmark reports, including reopened-reasoning diagnostics for
  loop-like model output.
- fixed code benchmark stop handling for generated-code eval slices.
- fixed Qwen3 Code GGUF pull validation so preferred nested hub files are
  accepted through symlinked managed install roots.
- fixed MLX CUDA BF16 sigmoid JIT smoke failures by patching the upstream CUDA
  unary kernel path during `scripts/prepare-linux-native.sh`.

## 0.17.0 - 2026-06-23

### Added

- added `mere.run image train-lora` for native Krea 2 Raw LoRA training,
  including managed `image-krea2-raw` pulls, Krea transformer LoRA injection,
  training manifests/metrics, and Krea 2 Turbo LoRA inference via
  `image generate --lora`.
- added native Krea 2 Turbo text-to-image support through the managed
  `image-krea2-turbo` model, including component-only Hugging Face pulls,
  split-transformer validation, Swift MLX MMDiT sampling, docs, and tests.
- added `mere.run video generate --end-image` and `--end-image-strength` for
  LTX start-to-end keyframe conditioning.

## 0.16.0 - 2026-06-16

### Added

- added native LTX 2.3 unified audio/video generation through the managed
  `video-ltx23-av-mlx` model, including the split MLX checkpoint layout,
  Gemma 3 prompt-conditioning companion model, separate video/audio VAE files,
  BWE vocoder, and LTX 2.3 upscaler components.
- added LTX 2.3 guidance across the CLI, runtime, model-source, and testing
  docs, with examples that pull `video-ltx23-av-mlx` and render synchronized
  audio/video at the trained 24 fps timing.
- added `scripts/compare-ltx-av-audio.py` to compare native unified-AV output
  against upstream LTX-2 media and inspect codec, sample-rate, loudness, and
  model-root hints when validating audio quality.

### Changed

- changed `video generate --duration` handling for LTX to resolve to valid
  frame counts and warn when unified-AV renders use timing that can stretch
  motion relative to audio.
- changed `model info --components` to render LTX 2.3 split-model components
  directly, including resolved symlink targets and companion text-encoder
  readiness, instead of forcing the layout through generic file enumeration.

### Fixed

- fixed LTX unified-AV MP4 assembly so native audio is written at the expected
  24 kHz path and muxed through the shared media I/O layer on both Apple and
  FFmpeg-backed platforms.
- fixed LTX model validation and managed-model metadata for the split LTX 2.3
  layout so pulls, model info, and video generation agree on the required files.

## 0.15.0 - 2026-06-13

### Added

- added native OpenAI-compatible `/v1/embeddings` to `mere.run api serve`,
  backed by `text-embed-qwen3-0.6b`, and documented Open WebUI as an optional
  companion UI with Docker and pip connection recipes.
- added OpenAI-ish `/v1/images/generations`, `/v1/images/edits`,
  `/v1/audio/speech`, and `/v1/audio/transcriptions` endpoints backed by
  native image, Qwen3-TTS, and ASR runtime paths, with installed-only sidecar
  model listing plus MP3/Opus/AAC/FLAC speech transcoding and SRT/VTT
  transcription output.
- added an Open WebUI smoke harness, native function-calling settings guidance,
  conservative model capability metadata, Open WebUI chat model filtering,
  per-model metadata wrapper import, and Open WebUI-style image edit multipart
  compatibility for `image[]` uploads plus optional masks.
- added `mere.run open-webui quickstart` to start a local mere.run API server,
  launch the official Open WebUI Docker image, and apply the same native
  chat/RAG/image/TTS/STT configuration used by the smoke harness.
- documented Docker Compose and `uvx` Open WebUI companion paths for longer-lived
  Linux/DGX Spark and same-host Python installs.

### Fixed

- fixed `scripts/install-local.sh` on macOS so local installs stage every built
  framework and SwiftPM bundle, including Magenta RT2, plus the vendored MLX
  shader bundle before invoking the packaged installer.

## 0.14.0 - 2026-06-08

### Added

- added `image generate --structured-prompt` / `--json-prompt`, an opt-in local
  text-chat adapter that expands short image prompts into typed structured JSON
  captions before generation, defaulting the adapter to
  `text-chat-gemma4-12b-4bit` with reviewable `--structured-prompt-output`
  artifacts and Ideogram-friendly prompt token budgeting.
- added Gemma structured-image JSON recovery so malformed local adapter output
  can be repaired and retried before image generation falls back.
- added runtime-pool TTL eviction so loaded API models with `ttlSeconds` unload
  after they sit idle, while pinned models stay protected from automatic
  TTL/LRU eviction.
- added runtime-pool memory-guard tiers (`off`, `safe`, `balanced`,
  `aggressive`, `custom`) so pressure LRU uses tiered soft/hard ceilings rather
  than fixed resident-memory ratios. Elevated pressure pauses extra concurrent
  admissions and evicts the least-recently-used idle unpinned model; critical
  pressure evicts every idle unpinned model.
- added API/runtime status details for active requests, admission pressure,
  cache summaries, loaded runtime entries, and per-model benchmark state so
  server health can be inspected without private tooling.
- added `music generate --source-audio` and `--reference-audio` so ACE-Step can
  run source-conditioned cover generation from regular audio files.
- added `music generate --analyze-source-audio` so ACE-Step covers can use
  5 Hz LM audio understanding to fill missing BPM, key/scale, language, and
  time-signature metadata from the source song before direct DiT generation.
- added `music analyze` so ACE-Step can inspect regular audio files and emit
  JSON metadata from the 5 Hz LM audio-understanding path before cover/remix
  workflows.
- added ACE-Step cover controls for source-latent noise, cover strength,
  reference audio, task routing, metadata hints, and lyrics-file workflows so
  covers can be tuned between faithful and style-transferred outputs.
- added ACE-Step Haar DCW sampler correction with upstream defaults for cleaner
  native diffusion output.
- added managed ACE-Step 1.5 XL Turbo pulls with `music-acestep-xl-turbo`, plus
  optional 4B 5 Hz LM installation through `music-acestep-xl-turbo-lm4b`.

### Changed

- changed ACE-Step cover prompting to preserve bracketed lyric sections and to
  let source-audio understanding fill only missing metadata, keeping user style
  prompts in control when direct values are supplied.
- changed structured image generation to keep generated JSON artifacts
  reviewable while retrying adapter output with a narrower repair prompt.

### Fixed

- fixed model-store size reporting for real directories that contain symlinked
  payload directories, and added `model info` storage layout details so wrapper
  directories no longer look like tiny installs.
- fixed native runtime backend diagnostics on stderr for text and image
  generation so MLX/Metal vs GGUF backend selection is visible during smoke
  tests.
- fixed runtime status after pressure eviction so models touched by settings or
  memory-guard state still appear even when they are no longer loaded locally.
- fixed SwiftPM target membership so the MagentaRT2 README stays out of CLI
  compilation.

## 0.13.1 - 2026-06-05

### Fixed

- fixed GGUF chat statistics so `text chat --stats` reports llama.cpp prefill
  and decode throughput when available, instead of only the CLI wrapper's
  end-to-end rate.
- fixed Linux arm64 CUDA Debian package portability by declaring the missing
  `libcufft-13-0` runtime dependency and covering it in the Linux package
  fixture.
- fixed the GB10/Spark smoke sweep so `text-chat-q36-nano-gguf` is exercised as
  its own text-chat row and no-pull speech-ASR checks do not download a TTS
  fixture by accident.

## 0.13.0 - 2026-06-05

### Added

- added native Gemma4 and Qwen-family MTP benchmarking support, including
  `--variant mtp` / `--variant no-mtp` controls, speedup reporting, JSON output,
  status surfacing, and guide coverage so decode acceleration can be compared
  from the public CLI instead of private notebooks.
- added Gemma4 MTP runtime wiring with typed draft-head loading, cache-aware
  generation, short-prompt gating, and tests around model decoding, manifest
  handling, and benchmark output.
- added Q36 MTP runtime support on the existing Qwen-family path, including
  draft-head resource discovery, benchmark coverage, and CLI guidance for when
  MTP is enabled or skipped.
- added `image-generate` support for Ideogram4 SDNQ checkpoints, including
  SDNQ quantized loaders, text-feature handling, scheduler support, VAE weight
  loading, model manifests, catalog metadata, validation, docs, and runtime
  tests.
- added native Magenta RT2 realtime music support through the new
  `music realtime` command, with prompt-conditioned streaming generation,
  playback controls, managed-model metadata, docs, and a vendored
  `magentart.xcframework` runtime.
- added `music generate` support for prompt audio controls that are shared with
  the realtime path, plus parser tests for duration, seed, temperature, guidance,
  and scheduler options.
- added richer model capability/status reporting for installed runtime support,
  recommended IDs, MTP availability, realtime music support, and SDNQ-backed
  image generation.

### Changed

- expanded the public docs, guides, and README model surface to include the new
  MTP benchmark path, Ideogram4 image runtime, and realtime music workflow.
- updated runtime model pooling so MTP-capable text runtimes and new media
  runtimes can expose their support cleanly through the CLI and API-facing
  status surfaces.
- extended managed model manifests and validators with SDNQ, Magenta RT2, and
  MTP metadata while keeping model installs typed and schema-checked.
- refreshed third-party notices for the newly bundled Magenta RT2 runtime
  artifact.

### Fixed

- fixed MLX CUDA JIT discovery so packaged Linux installs export the resolved
  CUDA CCCL include path and can find `cuda/std/*` during NVRTC compilation.
- fixed model pull and guide output around newly recommended runtime families
  so capability output, install guidance, and user-facing docs agree on the
  current public model IDs.

## 0.12.0 - 2026-06-04

### Added

- added `text-chat-gemma4-12b` and `vision-chat-gemma4-12b` managed model
  support for Google's dense Gemma 4 12B-it checkpoint, including native
  unified image preprocessing, catalog metadata, API serving, validation, and
  user-facing docs.
- added `model benchmark vlm`, a local VLM benchmark command with a tiny
  synthetic smoke suite plus an `lmms-eval` bridge for existing datasets such as
  MathVista testmini, MMMU validation, ChartQA, DocVQA validation, and MME.

### Fixed

- cleaned Gemma4 chat responses so completed or dangling hidden-thinking blocks
  do not leak into CLI or API output.

## 0.11.0 - 2026-05-31

### Changed

- the default `text chat` model is now Qwen3.6-35B-A3B, chosen hardware-aware
  via the machine's unified memory: `text-chat-q36-nano` (MLX) on Apple
  Silicon and `text-chat-q36-nano-gguf` (llama.cpp) on Linux CUDA, stepping
  down to `text-chat-gemma4-turbo` then the 4B `text-chat-gemma4-nano` on
  lower-memory machines. It replaces the gemma4-31B default, which was both the
  slowest (~1 tok/s on GB10, ~6 on M4 Max) and the largest download (62 GB);
  q36-nano is ~10x faster at comparable quality and a third of the size.
- `api serve` now defaults to a chat engine (serving `text-chat-q36-nano`)
  instead of `text-code`, so `mere.run api serve` is an OpenAI-compatible chat
  server out of the box.
- Q35 MTP speculative decode is now gated by prompt length instead of a blanket
  off-on-CUDA: it is used only above `MERERUN_Q35_MTP_MIN_PROMPT_TOKENS`
  (default 6144), where it is a ~1.5-2.5x decode win, and skipped at short
  prompts where it regresses. The env still forces it on/off.

### Added

- `text-chat-q36-nano` (Qwen3.6 35B-A3B OptiQ 4-bit MLX, with the MTP draft
  head), plus `text-chat-q36-nano-gguf` and `text-chat-q35-nano-gguf` GGUF
  variants for the llama.cpp engine.
- `text chat` now routes GGUF (`.codegenGGUF`) chat models through the
  llama.cpp engine — on Linux CUDA this uses the GB10-tuned quantized-MoE
  kernels MLX lacks (~68 tok/s on a GB10 vs ~13 for the MLX path).
- bundled `llama-server` in the Linux package for persistent GGUF serving.
- `scripts/e2e_gb10.sh`, a real per-category CUDA inference sweep that flags
  missing-kernel crashes smoke tests miss.
- `vision inspect --prompt`; `guide --list --markdown` (table with a
  Description column); model-card/voice-clone reference passage in the speech
  synthesize guide.

### Fixed

- `text-chat-q35`/`-nano` failed at chat time with "tokenizer does not have a
  chat template"; their catalog download patterns omitted `chat_template.jinja`.
- `vision caption`/`inspect` no longer claim to be "downloading" a model that
  is already cached.

### Removed

- the `text-chat-q35`, `text-chat-q35-nano`, and `text-chat-q35-nano-gguf`
  models. Qwen3.6-35B-A3B (q36-nano) supersedes the A3B tier at the same speed,
  and DeepSeek V4 Flash covers the 96-128 GB max-quality tier, so the
  Qwen3.5-122B flagship had no remaining niche. The Q35 *runtime* and the
  `text-chat-q35` serving-engine alias remain (they now serve q36-nano).

## 0.10.0 - 2026-05-29

### Fixed

- fixed managed pulls for canonical model IDs that share a Hugging Face repo by
  linking snapshot contents into per-model install roots and writing manifests
  there instead of mutating the shared Hub snapshot manifest.
- fixed Linux CUDA execution for several MLX quantized model paths by using
  dequantized matmul fallbacks when MLX CUDA lacks `quantized_matmul`,
  `GatherQMM`, or Metal-only packed binary kernels.
- fixed Linux CUDA `text code` runs by bundling the matching `llama-cli` and
  using it as an isolated subprocess on packaged Linux installs, avoiding the
  in-process llama.cpp/MLX CUDA loader collision seen on GB10 hosts.
- fixed Q35 hidden-thinking chat prompts so the runtime pre-fills an empty
  `<think>` block when `--thinking` is omitted, preventing short responses from
  spending their token budget on hidden reasoning.

## 0.9.1 - 2026-05-28

### Added

- added typed Gemma4 runtime KV cache modes (`default`, `polar2`, and `auto`)
  so runtime settings, API serving, status output, and benchmarking can promote
  decode-deferred PolarKV for longer Gemma4 prompts while keeping short prompts
  on the default cache path.

### Fixed

- fixed the Linux arm64 CUDA packaging source so CUDA `.deb` artifacts declare
  `cuda-cccl-13-0` and the MLX CUDA JIT include patch is applied after CMake
  materializes its `_deps/mlx-src` checkout.

## 0.9.0 - 2026-05-28

### Added

- added a Linux arm64 CUDA package lane to the GitHub Actions `linux-release`
  workflow for self-hosted arm64 CUDA runners, plus architecture-aware CUDA
  linker paths, cuDNN/NCCL provisioning, CUDA 13 CCCL runtime JIT include
  handling, CUDA CCCL/runtime `.deb` dependencies, and a combined checksum
  manifest for available Linux artifacts.

### Fixed

- fixed Linux patterned Hugging Face model pulls so nested files like
  `tokenizer/added_tokens.json` resolve through redirect URLs without double
  encoding and image nano models can install on Linux CUDA hosts.

## 0.8.0 - 2026-05-23

### Added

- added headless Linux release packaging for the `mere.run` CLI, including an
  x86_64 tarball, amd64 Debian package, GitHub Actions packaging workflow, and
  package manifest verification.

### Fixed

- fixed Linux tarball installs by wrapping `mere.run` with a launcher that
  resolves symlinks, sets `LD_LIBRARY_PATH` to colocated runtime libraries, and
  executes the real `mere.run-bin` payload.
- fixed Linux package runtime bundling so resolved OpenBLAS and Swift runtime
  libraries are copied as portable files instead of broken host symlinks.

## 0.7.0 - 2026-05-22

### Changed

- aligned ACE-Step music generation with the upstream `Ace-Step1.5` checkpoint
  layout by defaulting to `acestep-v15-turbo`, `acestep-5Hz-lm-1.7B`, and
  scheduler `shift=1.0` while preserving legacy turbo layout compatibility.
- changed custom ACE-Step turbo timesteps to map against the full reference
  timestep set instead of the current `fixNFE` slice.

### Fixed

- fixed managed ACE-Step pulls so upstream checkpoint directories are no longer
  renamed into the legacy `music-*` layout.
- fixed `text-chat-mebot` resolution so missing standalone MeBot installs fail
  clearly instead of falling back to Klein image models.
- fixed `demo-all-models.sh --only` so unsupported or missing model filters fail
  before the demo loop starts.

## 0.6.0 - 2026-05-20

### Added

- added `text-chat-gemma4-turbo`, a managed MLX NVFP4 Gemma 4 26B-A4B-it
  MoE tier for 32 GB Apple Silicon Macs, including catalog, manifest,
  validation, docs, and native Swift Gemma runtime wiring.
- added Gemma4 Turbo KV-cache defaults so `text-chat-gemma4-turbo` runs with
  4-bit TurboQuant KV cache from token 0 while preserving explicit KV override
  flags.
- added `demo-all-models.sh` for smoke-testing installed managed models.

### Changed

- bumped `github.com/huggingface/swift-transformers` from 1.3.2 to 1.3.3.

## 0.5.3 - 2026-05-16

### Added

- added `mere.run status` for a quick local snapshot of API health, the served
  model, the active model store, and installed managed models.

### Fixed

- fixed DeepSeek V4 Flash model resolution so existing imatrix GGUF symlinks
  are reused instead of triggering another 81 GB download.
- routed DS4 chat completions through a shared client adapter that repairs
  non-stream JSON responses containing literal control characters before they
  reach OpenAI-compatible clients.
- fixed the root CLI so `mere.run --version` reports the public release version.

## 0.5.2 - 2026-05-15

### Fixed

- fixed `mere.run model pull` so a zero-exit pull is rejected when the model is
  still not discoverable by `mere.run model list`.
- added disk-space preflight checks for managed Hugging Face pulls, including
  actionable cache/model-store relocation guidance for low-space volumes.

## 0.5.1 - 2026-05-15

### Fixed

- fixed the DS4 premier agent tier to pull the page-aligned DeepSeek V4 Flash
  imatrix GGUF and ship the matching refreshed `ds4` runtime binaries.

## 0.5.0 - 2026-05-13

### Added

- added the DS4 premier agent tier for 96 GB+ Apple Silicon Macs, including
  vendored `ds4` runtime packaging, setup readiness checks, and OpenAI-compatible
  local serving through `mere.run agent start`.
- added Pi agent installation and launch support so high-memory Macs can choose
  between the DS4 premier path and the Pi local agent runtime.
- expanded `mere.run api serve` Chat Completions compatibility with typed
  OpenAI request fields, per-engine capability validation, native function-tool
  mapping, and streaming usage chunks.

### Changed

- changed the macOS Studio first-launch behavior so dragging the app into
  Applications no longer auto-installs the terminal CLI; Settings now provides
  explicit buttons to install the bundled CLI and optional `use-mere-run` Codex
  skill.

## 0.4.13 - 2026-05-12

### Fixed

- fixed Image Nano (`image-zimage-nano`) generation from the public mflux Z-Image checkpoint by mapping mflux VAE wrapper keys onto the Swift VAE loader and aligning sigma shift values with mflux.

## 0.4.12 - 2026-05-12

### Added

- added native HiDream O1 image generation support with managed model IDs, validation, CLI reference-image options, tests, docs, and optional e2e smoke coverage.

### Changed

- bumped `github.com/huggingface/swift-transformers` from 1.3.0 to 1.3.2.

## 0.4.11 - 2026-05-11

### Fixed

- fixed public app release bundles so the packaged Studio app embeds a freshly built `mere.run` CLI payload and its runtime support assets from the same checkout.

## 0.4.10 - 2026-05-10

### Added

- added a Studio Models sheet for inspecting managed models, revealing their folders in Finder, opening the model store, and purging downloaded installs.

### Fixed

- fixed Image Nano (`image-zimage-nano`) to pull and load the public 4-bit mflux Z-Image Turbo quant layout.
- tightened Studio readiness handling so unsupported or unknown model states cannot be bypassed, model changes refresh capabilities, and preflight failures no longer leave stale running items.

## 0.4.9 - 2026-05-10

### Fixed

- fixed Studio model pulls so the missing-model overlay is replaced by download progress and readiness is rechecked after the pull completes.

## 0.4.8 - 2026-05-10

### Changed

- made Image Nano (`image-zimage-nano`) the default image model for CLI and Studio first-run workflows.

## 0.4.7 - 2026-05-10

### Changed

- updated Studio readiness so modes respect managed model capability support before offering pulls or runs

## 0.4.6 - 2026-05-09

### Fixed

- fixed app launch from `/Applications` when no custom CLI path is set by making package-root discovery stop reliably at the filesystem root

## 0.4.5 - 2026-05-09

### Fixed

- fixed Studio first-open previews so large media outputs are not read into memory as text and image previews are downsampled before display
- fixed duplicate Studio model-readiness checks from stacking during launch, mode changes, and model changes

## 0.4.4 - 2026-05-09

### Added

- added a site-matched MereRun app icon for the macOS Studio bundle

### Changed

- polished the public DMG into a drag-to-Applications layout with release support files hidden under `.mere-run`

## 0.4.3 - 2026-05-09

### Added

- added `mere.run guide`, an offline CLI cookbook reader with per-command guides across image, text, speech, vision, music, video, model management, API serving, setup, and agent workflows
- added public docs and Codex skills that point agents and users at the same guide material

## 0.4.2 - 2026-05-09

### Added

- added Hugging Face pull sources for `image-klein-nano`, `image-zimage-nano`, and `image-zimage-base`
- added Studio first-launch Terminal CLI bootstrap from the app-bundled payload

### Changed

- removed private archive/R2 model-source downloads; managed pulls now use cataloged Hugging Face snapshots only
- changed the DMG to a Studio-first layout with a separate `CLI/` payload folder and Applications shortcut
- taught `install.sh` to install from the DMG `CLI/` payload folder when present

## 0.4.0 - 2026-05-07

### Added

- third-party notices for vendored runtime artifacts
- GitHub issue templates, pull request template, Dependabot, and a lightweight security workflow
- MereRun Studio, a user-facing SwiftUI macOS app shell with a unified output canvas, mode-aware prompt bar, local Library, guided model readiness, and the technical command surface preserved behind Advanced
- Studio mode mapping for image, text chat/code, speech, vision, music, and video workflows backed by the public `mere.run` CLI
- persistent Studio library metadata under Application Support with local output previews for images, media, text, JSON, and generic files
- repeatable `MereRun.app` bundle creation through `scripts/build_mere_run_app.sh`
- streaming output support for `mere.run text chat --stream`, including live Studio canvas rendering for chat and code runs

### Changed

- clarified public contributor guidance and removed maintainer-specific workflow files from the repo surface
- documented local API serving safety defaults, advanced operator flags, and HTTPS-only remote artifact expectations
- hardened API request validation for generation parameters and operator-controlled LoRA selection
- kept `shell_exec` out of non-interactive tool auto-approval even when `--auto-approve-tools` is passed
- made signed model-source endpoint failures fail closed unless fallback is explicitly allowed
- hardened recoverable runtime construction and conditioning failures to throw typed errors instead of terminating the process
- default GUI launch instructions now use the app bundle path while keeping `swift run mere.run.app` as a contributor smoke path
- Studio CLI resolution now prefers local build products before installed binaries during development

### Fixed

- fixed DMG installs when the optional packaged model-source URL sidecar is absent
- fixed nested ASR managed-model root normalization so qwen3/parakeet alternates do not recurse indefinitely
