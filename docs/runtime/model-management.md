# Model management

Use the model-management commands to download, locate, inspect, and remove
models. `mere.run` keeps one writable model store, resolves every model by a
canonical ID, and checks whether the machine can run a model before it
downloads it. Storage reports count shared payloads once and identify data
that's safe to delete.

## Commands

| Command | What it does |
| --- | --- |
| `mere.run model capabilities` | Show which managed models this machine can run. |
| `mere.run model list` | List all known models with install status. |
| `mere.run model location` | Register read-only catalog roots and explicit model-directory bindings. |
| `mere.run model pull` | Download a managed model into the local model store. |
| `mere.run model info` | Print a model's manifest, validation status, and resolved component paths. |
| `mere.run model remove` | Remove a model from the local model store. |
| `mere.run model storage` | Inspect physical model storage, sharing, and reclaimable space. |
| `mere.run model gc` | Find or delete unreferenced model payloads and partial downloads. |
| `mere.run model optimize` | Build inference-only caches for a supported installed model. |
| `mere.run model repair-manifests` | Write missing manifest metadata for known models in the local store. |
| `mere.run model runtime` | Read and update per-model API runtime settings. |
| `mere.run model benchmark` | Run focused local model benchmarks. |
| `mere.run adapter list` | List cataloged LoRA adapters and their install state. |
| `mere.run adapter pull` | Download and verify a cataloged LoRA adapter. |
| `mere.run status` | Show local server, loaded model, and installed model status. |
| `mere.run setup` | Choose a guided, BYOA, or manual setup path. |

## Model ID aliases

Use the canonical ID in new commands. If your installed CLI predates a
rename, it might recognize only the **Previous ID** in the table below.
Run `mere.run model list` to check. If neither ID appears, check for an
update or [build the current source](../getting-started.md#build-the-package).

Current builds accept the old IDs. For example, `image-klein-max` and `image-flux2-klein-4b-bf16` both
select FLUX.2 Klein 4B BF16. Check `mere.run model capabilities --all --json`
for each listed model's `id`, display `title`, and optional `aliases`.

The catalog lists each model once. New installations use the canonical ID.
If you already have a model, leave its directory and manifest in place.
Within each model store, mere.run looks for the canonical directory first,
then the old name. Registered locations and saved runtime settings work
with either spelling.

`text-chat-gemma4` remains the automatic selector. Use a specific checkpoint
ID to pin a size and precision. `text-chat-glm-4.7-flash` still requires a
locally supplied checkpoint.

| Previous ID (still accepted) | Canonical ID |
| --- | --- |
| `image-klein-nano` | `image-flux2-klein-4b-4bit` |
| `image-klein-max` | `image-flux2-klein-4b-bf16` |
| `image-klein-9b` | `image-flux2-klein-9b-bf16` |
| `image-klein-base` | `image-flux2-klein-base-4b` |
| `image-klein-base-9b` | `image-flux2-klein-base-9b` |
| `image-klein-shared` | `image-flux2-klein-shared` |
| `image-zimage-nano` | `image-zimage-turbo-4bit` |
| `image-zimage-max` | `image-zimage-turbo` |
| `text-chat-psi-agent` | `text-chat-glm-4.7-flash` |
| `text-chat-gemma4-nano` | `text-chat-gemma4-e4b-bf16` |
| `text-chat-gemma4-max` | `text-chat-gemma4-31b-bf16` |
| `text-chat-gemma4-turbo` | `text-chat-gemma4-26b-a4b-nvfp4` |
| `text-chat-gemma4-turbo-acoustic-projector` | `text-chat-gemma4-26b-a4b-nvfp4-acoustic-projector` |
| `text-chat-q36-nano` | `text-chat-qwen36-35b-a3b-optiq-4bit` |
| `text-chat-q36-nano-gguf` | `text-chat-qwen36-35b-a3b-ud-q4-k-m-gguf` |
| `speech-tts-qwen3-nano` | `speech-tts-qwen3-1.7b-voicedesign` |
| `speech-tts-qwen3-customvoice` | `speech-tts-qwen3-1.7b-customvoice` |
| `speech-asr-qwen3` | `speech-asr-qwen3-1.7b-8bit` |
| `speech-asr-parakeet` | `speech-asr-parakeet-tdt-0.6b-v3` |
| `speech-diarization-sortformer` | `speech-diarization-sortformer-4spk-v2.1` |
| `text-code-qwen3` | `text-code-qwen3-coder-next-q4-k-m` |
| `vision-ocr-lighton` | `vision-ocr-lighton-3-1b` |
| `music-acestep` | `music-acestep-1.5-turbo` |
| `video-ltx-av` | `video-ltx2-distilled-bf16` |

## Default model store

By default:

```text
~/Library/Application Support/MereRun/models
```

Override with:

```bash
export MERERUN_MODELS_DIR=/path/to/models
```

or:

```bash
swift run mere.run --models-root /path/to/models model list
```

Explicit `MERERUN_MODELS_DIR` and `--models-root` overrides intentionally use
only that root. This keeps scripts, tests, and remote jobs reproducible. The
persisted primary store selected by the macOS app participates in the unified
catalog normally.

## Registered catalog locations

The primary store is the only writable location. Register existing model
collections on other disks without copying files or building a symbolic-link
facade:

```bash
# A canonical catalog root: /Volumes/Models/<model-id>/
mere.run model location add /Volumes/Models

# An arbitrary existing directory name
mere.run model location bind video-ltx23-full-mlx /Volumes/Archive/models/LTX-2.3 \
  --accept-model-license

mere.run model location list
mere.run model location list --json
```

Resolution order is deterministic:

1. the writable primary store
2. explicit bindings, in registration order
3. registered search roots, in registration order

If a removable disk is unavailable, resolution tries the next valid location.
Search-root models must live at `<root>/<canonical-model-id>/` and carry a
matching `mererun_model.json`. A binding supplies the canonical identity for an
arbitrarily named folder; mere.run validates it but does not write a manifest or
any other file into external storage. Registrations live in:

```text
~/Library/Application Support/MereRun/model_locations.json
```

To remove registrations, use `model location remove <root>` or
`model location unbind <id> [path]`. Omit the path to remove every binding for
that ID. Both commands preserve every payload byte.

## macOS Studio

Open **Models ▸ Installed** and use **Download…** to choose any model that isn't
installed and download it directly. Studio streams the underlying
`model pull` output, keeps canceled partial downloads resumable, and refreshes
the inventory after a successful install. Models with restricted third-party
terms show their source links and require an explicit acceptance
(**Accept and Download**, here or when a download starts from a
composer's readiness card) before transfer. Continuing confirms that you
reviewed and accept the listed terms and agree to comply. **Open model store in
Finder** opens the configured store; it does not start a download.

## Canonical model IDs

The following list shows representative canonical IDs by modality. For the
complete catalog, run `mere.run model list` or see
[Canonical managed model IDs](../model-sources.md#canonical-managed-model-ids).

- images: `image-flux1-dev`, `image-flux2-dev`, `image-flux2-klein-4b-4bit`, `image-bonsai-binary`, `image-bonsai-ternary`, `image-zimage-turbo-4bit`, `image-flux2-klein-4b-bf16`, `image-zimage-turbo`
- text, chat, and embeddings: `text-chat-gemma4`, `text-chat-laguna-s-2-1`, `text-chat-laguna-xs-2-1`, `text-chat-nemotron-35-lightning`, `vision-chat-nemotron-35-bolt-24gb`, `omni-chat-nemotron3-nano-30b-a3b-bf16`, `text-chat-qwen36-35b-a3b-optiq-4bit`, `vision-chat-q38-27b`, `vision-chat-q38-27b-4bit`, `vision-chat-q38-flash-next-mixed`, `vision-chat-q38-flash-next-3bit`, `vision-chat-q38-flash-next-3bit-native-ple`, `vision-chat-q38-flash-next-4bit`, `text-chat-bonsai-27b-1bit`, `text-chat-bonsai-27b-2bit`, `text-chat-lfm25-1.2b-bf16`, `text-chat-lfm25-1.2b-qad-4bit`, `text-chat-lfm25-2.6b-4bit`, `text-chat-lfm25-2.6b-bf16`, `text-chat-lfm25-2.6b-qad-4bit`, `text-chat-lfm25-a1b-8bit`, `text-chat-lfm25-a1b-bf16`, `text-chat-lfm25-24b-a2b-bf16`, `vision-chat-lfm25-3b-8bit`, `vision-chat-lfm25-3b-bf16`, `text-agent-deepseek-v4-flash`, `text-agent-qwen35-9b`, `text-agent-ornith-9b`, `text-agent-ornith-35b-mlx-4bit`, `text-agent-ornith-35b-mlx-6bit`, `text-agent-ornith-35b-mlx-8bit`, `text-agent-ornith-35b-mlx`, `vision-chat-ornith-35b`, `text-agent-ornith-35b`, `text-code-north-mini`, `text-code-qwen3-coder-next-q4-k-m`, `text-embed-qwen3-0.6b`, `vision-embed-qwen3-vl-2b`
- speech: `speech-tts-qwen3-1.7b-voicedesign`, `speech-tts-breeze-2`, `speech-tts-phonon-31m`, `speech-asr-parakeet-tdt-0.6b-v3`, `speech-asr-qwen3-1.7b-8bit`, `speech-asr-nemotron-35-transcribe`, `speech-diarization-nemotron3`
- vision: `vision-ocr-lighton-3-1b`, `vision-segment-sam31`, `vision-geometry-moge2-small`, `vision-depth-vda-small`
- music: `music-acestep-1.5-turbo`, `music-acestep-xl-turbo`, `music-acestep-xl-turbo-lm4b`, `music-acestep-xl-sft`, `music-acestep-xl-base`, `music-acestep-lm-1.7b`, `music-acestep-lm-4b`, `music-magenta-rt2-small`, `music-magenta-rt2-base`
- sfx: `sfx-woosh-dflow`, `sfx-woosh-flow`, `sfx-woosh-clap`, `sfx-woosh-synchformer`, `sfx-woosh-dvflow-8s`, `sfx-woosh-vflow-8s`, `sfx-mmaudio-large-44k-v2`
- video: `video-minimax-h3-fl2va-mlx`, `video-minimax-h3-fl2va-bf16-mlx`,
  `video-minimax-h3-ref2va-mlx`, `video-ltx2-distilled-bf16`, `video-ltx23-av-mlx`,
  `video-ltx23-full-mlx`, `video-ltx23-a2vid-mlx`,
  `video-ltx25-distilled-bf16`, `video-ltx25-full-bf16`,
  `video-wan22-ti2v-5b-mlx`, `video-scail2-14b-mlx`

The public runtime resolves these IDs directly. Documentation and examples must
use the canonical names shown by `mere.run model list`.

Pulling an exact BF16 LFM2.5 DSpark target also pulls its pinned `*-dspark`
companion after the same LFM Open License acknowledgement. Other targets, such
as Gemma 4 12B, Laguna S 2.1, Muse Glimmer, and Nemotron 3.5 Lightning, also
install hidden companions. Companions remain separately addressable for repair
and inspection but aren't standalone chat models. For the full list, see
[Companion checkpoints](../model-sources.md#companion-checkpoints).

## Library ownership

Use `MereRunModelKit` for canonical identities, manifest IO and provenance,
configured storage paths, registered locations, artifact verification, and
installed-only resolution. Its only package dependency is Crypto; it does not
compile the inference runtimes.

`InstalledModelResolver` accepts catalog descriptors and a required runtime
validator. It checks location policy and manifest identity before calling that
validator. Core supplies the catalog facts, fallback IDs, and family validators
through the existing `ModelResolver` API. Core also retains downloads, manifest
templates, and checkpoint loading.

To build the metadata library and its test module independently, run:

```bash
swift build --target MereRunModelKitTests
```

This command compiles the test module; run `swift test` to execute the package
tests. SwiftPM still resolves the package dependencies before a target build.

## Runtime entry points

- `Sources/MereRunModelKit/MereRunModelPaths.swift`
- `Sources/MereRunModelKit/MereRunModelManifest.swift`
- `Sources/MereRunModelKit/InstalledModelResolver.swift`
- `Sources/MereRunCore/ModelResolver.swift`
- `Sources/MereRunCore/MereRunModelManifest+Templates.swift`

## Command responsibilities

### `mere.run model list`

Shows the canonical managed model table and shallow availability without
recursively scanning payload files. Pass `--measure-sizes` when referenced
sizes are needed; those values follow symlinks and are not additive because
multiple models can share payload files.

### `mere.run model storage`

Reports physical application-support, Hub, model-store, and other bytes, plus
safe-to-collect partial/orphaned data. Per-model rows distinguish referenced,
reclaimable-on-removal, and shared bytes. Pass `--json` for byte-exact output.

### `mere.run model gc`

Builds a read-only cleanup plan by default. `--force` recomputes and validates
that plan under the cross-process storage lock before deleting unreferenced
cache units, stale payloads, partial downloads, dead revision references, and
unlinked blobs. Newly created unreferenced snapshots have a one-hour grace
period. Installed model links and legacy links under MereRun application support
keep their backing payloads live.

### `mere.run model optimize`

For compatible MiniMax-H3 or LTX 2.5 roots, the command builds the
model-specific native inference artifact. For Nemotron Omni or DRAMA-3,
`--output DIR` writes a standalone native checkpoint to that directory.

To optimize a local MiniMax-H3 root and an installed LTX 2.5 model, run:

```bash
mere.run model optimize ./MiniMax-H3-FL2VA-full-MLX
mere.run model optimize video-ltx25-full-bf16
```

For MiniMax-H3, the command writes a versioned cache pack beside the installed
model. The pack contains exact tables for 5, 9, 12, 16, 21, and 31 points at shifts 12/3 plus the
LightX2V 768p 5-point table at shifts 6/3. Custom schedules interpolate from
the densest compatible table and emit a visible non-bit-exact diagnostic. Full
legacy roots can synthesize the pack; pruned roots can validate an existing
complete pack but cannot recreate a missing exact table. Managed compact BF16,
Q8, legacy Q4, and Ref2VA packages already bundle source-bound caches.

The managed LTX 2.5 distilled pull is a public, self-contained Sawfwair
distribution accepted with `--accept-model-license`. It bundles an MLX affine
Q4/group-64 Gemma language tower plus the BF16 LTX projection and tokenizer;
users do not download the original BF16 text tower or quantize anything. The
video transformer and every non-text model component remain BF16.

Managed LTX 2.5 Distilled and Full downloads already contain BF16 transformers
in the exact native module namespace, so no post-install optimization copy is
created. For official or offline roots, `model optimize` can still stream the
source transformer payloads into `.mere-run/ltx25-native-v1` without changing
precision. `--text-encoder-only` builds the self-contained text pack under
`.mere-run/ltx25-text-q4-v1`. Compatible loads validate the pinned source
receipt and prefer a valid bundled/local Q4 pack, falling back to the official
BF16 text tower when it is absent. Use `--force` for an explicit rebuild when
source transformers are present.

### `mere.run status`

Combines the model inventory with a local API probe. It reports the active
model-store path/source, installed managed models, and whether the configured
API server answers `/health`. When the server exposes `/runtime/status`, that
snapshot (active models, admission, batching, KV reuse, cache/memory stats) is
the primary readout; the model IDs from `/v1/models` are the fallback.

### `mere.run model capabilities`

Summarizes this machine, the managed models it can run, the preferred
setup-agent tier, chat winners by RAM band, and cross-modality starter coverage.
Pass `--all` to include models that are blocked by platform or memory
requirements. With `--json`, each model’s `blockedOnlyByMemory` field indicates
whether the unified memory estimate is the only reason it is unsupported.

In macOS Studio, **Settings → Models → Memory** lets you try models above the
catalog minimum. This experimental option is off by default. It applies to
individual downloads and runs when the CLI reports only a memory shortfall.
Automatic selection, platform requirements, license checks and runtime resource
limits still apply. A large model can slow down the Mac or fail during generation.

### `mere.run model info`

Shows the resolved install, source, ownership, and catalog root for one
canonical model ID. Explicit bindings without an on-disk manifest are validated
using the identity and terms acknowledgement stored in the registry.

### `mere.run model pull`

Downloads a managed model from its cataloged Hugging Face source. Pulls are
checked against the managed capability catalog before download so low-memory
machines do not fetch models they cannot run. Pass `--allow-unsupported` only
when you intentionally accept that risk or are using external hardware.

`mere.run model pull --all --preflight --json` reports the catalog-wide
plan, including components, without installing anything. See
[restricted downloads](../model-sources.md#restricted-model-downloads)
for the terms and skip reasons. Dropping `--preflight --json` starts a
batch download that can require terabytes of storage.

A valid model in a registered location satisfies a normal pull and prevents a
duplicate download. `--force` always installs or replaces the primary-store
copy; it never modifies the external payload.

For a restricted model already installed in the primary model store whose
receipt does not record term acceptance, review its terms with
`mere.run model info MODEL`, then run
`mere.run model pull MODEL --accept-model-license`. The command prints the same
terms notice and confirmation on stderr as a download, unless `--quiet` is set.
It then records the current component terms and your acceptance in the
installed `mererun_model.json` without downloading the model again. A copy in a
registered external location is read-only; record acceptance for it with
`mere.run model location bind MODEL PATH --accept-model-license`.

Pass `--cache-dir PATH` to put one pull's content-addressed payload on a
specific volume. Preflight, disk estimates, downloads, and the installed links
all use that path. Disconnecting an external cache volume makes the model
unavailable. Managed replacement is transactional: the complete staged root is
validated before the old root is renamed, and a failed final validation or
alias installation restores the old root.

Access-gated models and models with material non-commercial, research-only, or
revenue-limited terms require `--accept-model-license` for restricted downloads and
never auto-download at runtime. A custom license alone does not trigger the
flag. The CLI and macOS app show the
applicable model/component terms before acceptance. Passing the flag or choosing
**Accept and Download** confirms that you reviewed and accept those terms and
agree to comply. Schema 3 of the installed `mererun_model.json` records the
immutable source revisions, term URLs, and acceptance confirmation. mere.run
does not determine whether your intended use is
permitted. The complete inventory is in
[`model-sources.md`](../model-sources.md#restricted-model-downloads).

For example, the FLUX.1-dev package is gated and noncommercial. To keep its
approximately 34 GB payload on an external volume, provide both acceptance and
the cache directory:

```bash
mere.run model pull image-flux1-dev \
  --accept-model-license \
  --cache-dir /Volumes/Models/mere-run-cache
```

Laguna XS 2.1 is released under the permissive OpenMDW-1.1 license, and its
public Hugging Face repository is not gated. It therefore installs without a
separate acceptance flag while retaining the upstream license file:

```bash
mere.run model pull text-chat-laguna-xs-2-1
mere.run text chat --model text-chat-laguna-xs-2-1 --prompt "Hello"
```

Nemotron 3.5 Lightning is also an explicit, non-automatic managed pull. Its
target and DSpark companion retain NVIDIA's OpenMDW-1.1 license files and exact
source revisions:

```bash
mere.run model pull text-chat-nemotron-35-lightning
mere.run text chat --model text-chat-nemotron-35-lightning --stats --prompt "Hello"
```

Nemotron 3 Nano Omni is a native Swift/MLX omni runtime for 112+ GB Apple
Silicon machines. It pins the official 66.05 GB BF16 snapshot and accepts text,
images, local audio, and local video, producing text. PDF documents are rendered
to page images before prompting, matching the model's actual input contract.
The explicit licensed pull and first run are:

```bash
mere.run model pull omni-chat-nemotron3-nano-30b-a3b-bf16 \
  --accept-model-license
mere.run text chat \
  --model omni-chat-nemotron3-nano-30b-a3b-bf16 \
  --image page.png \
  --prompt "Read and summarize this page."
```

The model is also available from `api serve --engine
text-chat-nemotron-omni`. OpenAI-compatible message content may contain
`image_url`, `audio_url`, and `video_url` parts. Media stays local: use local
paths or `file:` URLs for image/video payloads.

### `mere.run adapter list` and `mere.run adapter pull`

Adapters use a separate checksum-pinned catalog and install under:

```text
~/Library/Application Support/MereRun/adapters/<adapter-id>/<version>/
```

Catalog entries include the promoted Mere Platform Assistant v22 and the
gated FLUX.2-dev Turbo and remote-only Apache-2.0 LightX2V Wan 2.1 I2V
adapters:

```bash
mere.run model pull text-chat-gemma4-12b-4bit
mere.run adapter list
mere.run adapter pull mere-platform-assistant
mere.run adapter pull flux2-dev-turbo-8step --accept-license
mere.run adapter pull scail2-lightx2v-4step
mere.run adapter pull minimax-h3-lightx2v-ref2v-4step-v0.1
mere.run text chat \
  --model text-chat-gemma4-12b-4bit \
  --lora mere-platform-assistant \
  --prompt "What can you help me with in Mere?"
```

`adapter pull` downloads the immutable upstream artifact, verifies its exact
byte count and SHA-256, and prints the installed adapter path on stdout.
Catalog IDs are accepted by `text chat --lora`, `api serve --lora`, and the
compatible image and SCAIL video adapter surfaces; local paths remain
supported. `image generate --lora flux2-dev-turbo-8step` applies its published
eight-step FLUX.2-dev recipe and can be combined with repeated local
`--lora PATH[=SCALE]` values. The default `video animate --profile fast`
selects the SCAIL adapter ID and its published four-step schedule automatically.

#### Run Pi with the Qwen3.8-27B adapter

Pull the Qwen3.8-27B base and the Harness Hub LoRA, then start Pi.

```bash
mere.run model pull vision-chat-q38-27b-4bit
mere.run adapter pull qwen38-27b-pi
mere.run agent start --model vision-chat-q38-27b-4bit --lora qwen38-27b-pi --inline
```

For the BF16 base, use `vision-chat-q38-27b` in both model commands. The
publisher trained the adapter on BF16 and recommends disabling thinking for
Pi. With the cataloged adapter, mere.run defaults to thinking off, temperature
`0.8`, and top-p `1.0`.
[Harness Hub model card](https://huggingface.co/harness-hub/Qwen3.8-27B-pi-adapted)

The adapter also works with `text chat --lora` and `api serve --lora` on either
base. To use a local PEFT weights file, keep `adapter_config.json` beside it.

<a name="mere-run-setup"></a>
### `mere.run setup`

Guided onboarding for the shared model store and first local agent. The command
offers a Pi-powered Mere agent, a BYOA prompt for Claude/Codex, or manual
commands. The small local agent model is the tool-capable
`text-agent-ornith-9b`; hardware-tier setup can select Gemma 4, Qwen3.6 35B-A3B GGUF on
Linux, or DeepSeek V4 Flash. On 96 GB+
Apple Silicon Macs, `text-agent-deepseek-v4-flash` is the preferred managed
setup-agent tier; smaller tool-capable native agents are alternatives, not
upgrades.
`text-code-north-mini` can be pulled, inspected, and run through the native
GGUF code runtime for direct coding comparisons against `text-code-qwen3-coder-next-q4-k-m`.
The `text-code` API lane rejects tool calls, so these models are not Pi setup
agents.
`text-agent-ornith-9b` can be pulled, inspected, and run through the native
Qwen-family MLX/OptiQ runtime for coding-agent comparisons.
Ornith 1.5 35B-A3B has four native MLX targets:
`text-agent-ornith-35b-mlx-4bit`, `text-agent-ornith-35b-mlx-6bit`,
`text-agent-ornith-35b-mlx-8bit`, and the unquantized BF16 compatibility id
`text-agent-ornith-35b-mlx`. All require an explicit `model pull`. Q6, Q8, and
BF16 pulls also install one shared, pinned BF16 MTP head from the authoritative
base checkpoint. Q4 pulls one Sawfwair packaging snapshot with its target,
vision shard, and MTP head embedded. Use `model capabilities` for the current machine's explicit
speed/balanced/quality choices. The conservative tiers are Q4 at 32 GB, Q6 at
48 GB, Q8 at 64 GB, and BF16 at 96 GB; 128 GB is recommended for BF16.
The recommended `text-agent-ornith-35b-mlx-4bit` explicit-pull lane installs
its Q4 target, authoritative base vision shard, and MTP head from one pinned
snapshot. It has a 32 GB minimum and 48 GB recommendation. The full
`vision-chat-ornith-35b` BF16 quality reference has a 96 GB minimum and
128 GB recommendation.

`text-agent-ornith-35b` is the larger GGUF Ornith eval target and runs through
the native `text-code`/llama.cpp path.

### `mere.run model remove`

Removes a managed install and its unshared backing payloads, while preserving
files referenced by another managed or legacy consumer. Confirmation and output
show referenced versus reclaimable bytes. Pass `--keep-cache` to remove only the
install links, or `--force --json` for structured automation.

For an explicit external binding, the same command unregisters the binding and
reports that the payload was preserved. Models found through an external search
root cannot be deleted individually by mere.run; unregister the root with
`model location remove`. `model storage`, `model gc`, and manifest repair own
only the primary store and Mere's Hub cache.

### `mere.run model repair-manifests`

Repairs missing manifest metadata for known models in the local store. Preview
the exact writes and consume a typed report with:

```bash
mere.run model repair-manifests --dry-run --json
mere.run model repair-manifests --json
mere.run model repair-manifests --model video-minimax-h3-fl2va-bf16-mlx \
  --accept-model-license --json
```

The report identifies healthy manifests, proposed or completed writes, absent
model directories, and write errors without treating models that were never
installed as damaged.

In macOS Studio, open **Models ▸ Health**. The page presents the structured
manifest audit, confirms repair before writing, and runs `mere.run gate` suites
as durable Library jobs. Correctness suites can be selected independently,
strict performance thresholds are opt-in, and baseline replacement requires a
separate warning confirmation. Every gate writes a JSON report.

### `mere.run model runtime`

Reads and updates typed per-model API runtime settings that control how a model
behaves when served by `mere.run api serve`. `get` prints the stored settings
for one managed model ID or configured alias; `set` updates them.

The macOS Studio's **Server ▸ API ▸ Models** view uses these
same settings for both text models and managed sidecars. Text rows additionally
support explicit HTTP load/unload. Sidecars load on first request and expose
their lifecycle, readiness, queue, replacement, failure, and eviction state;
their managed pin/TTL controls continue to go through `model runtime set`.

```bash
mere.run model runtime get text-chat-gemma4
mere.run model runtime set text-chat-gemma4 \
  --alias gemma --pinned --ttl-seconds 600 \
  --max-context-tokens 8192 --temperature 0.7
```

`set` accepts `--alias` (request-facing alias), `--pinned`/`--unpinned` (keep
the model loaded across automatic TTL/LRU eviction), `--ttl-seconds` (unload
TTL), `--max-context-tokens`, `--max-tokens`, `--temperature`, `--top-p`,
`--min-p`, `--engine` (engine override, validated against catalog
compatibility), and
`--kv-cache-mode` (`default`, `affine4`, or `affine8`, where `affine8` applies
to Gemma4, Qwen-family, and LFM2 models, plus Gemma4-only `polar2` and `auto`). Each option has a
matching clear flag (`--clear-alias`, `--clear-ttl`,
`--clear-max-context-tokens`, `--clear-max-tokens`,
`--clear-temperature`, `--clear-top-p`, `--clear-min-p`, `--clear-engine`,
`--clear-kv-cache-mode`) to remove the stored value. Both subcommands accept
`--json`. Only models with configurable API residency are accepted.

### `mere.run model benchmark`

Runs focused local model benchmarks. This is a developer and performance tool,
not part of the everyday inference workflow. Lanes:

- `chat`: runs a small grounded-chat eval slice against local assistant models.
- `fused`: runs the versioned 24-case Lite or 110-case Comprehensive
  chat/code/tools/long-context/vision quality suite with native sampled
  profiles, repeated trials, provenance, and optional final-target logprob
  calibration diagnostics.
- `fused-fixture`: stamps or verifies normalized pinned-fixture content hashes
  without loading a model. The external source material remains non-vendored;
  `scripts/import-fused-benchmark-fixtures.py` regenerates the selected cases
  from the revision- and hash-locked source manifest.
- `tool-calls`: runs a small tool-call selection eval against local chat models.
- `tool-continuations`: evaluates Gemma 4 continuation after completed tool
  calls.
- `code`: runs a real coding-eval slice against local coding models.
- `gemma4-kv`: compares Gemma4 default key-value (KV) cache decode against
  packed PolarKV.
- `gemma4-mtp`: compares Gemma4 serial decode against verified MTP speculative
  decode.
- `q36-mtp`: compares supported Qwen-family serial decode against warmed
  adaptive and forced MTP speculative decode.
- `q38-verification`: measures target-only linear verification and checks
  greedy output parity. Flash-Next supports widths through 32; Qwen3.8 27B and
  Ornith 1.5 Q4 support widths through nine.
- `kolibri-logprobs`: scores fixed token sequences with native Kolibri and
  exports raw logits.
- `laguna-dflash`: measures Laguna target-only and DFlash decode in one
  resident process.
- `asr` measures [prepared transcription](../benchmarking.md#native-asr-timing)
  on a set of recordings with a chosen backend.
- `sov` profiles the SOV encoder, projector, and transcription with optional DFlash.
- `h3-image` compares [cold and warm renders](../benchmarking.md#h3-image-timing)
  with a fixed prompt and seed.
- `parakeet-coreml` measures the resident Parakeet Core ML pipeline by stage.
- `api-workload`: replays a chat workload against a running API server and
  measures runtime cache counters.
- `vlm`: compares vision-language chat models on synthetic or lmms-eval
  datasets.

For lane-specific flags, run `mere.run model benchmark <lane> --help`.

## Related docs

- [Model sources](../model-sources.md)
- [Configuration](../configuration.md)
- [Testing guide](../testing.md)
