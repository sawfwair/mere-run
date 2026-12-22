# Configuration

Use `mere.run config` to save settings across shell sessions. To change
a setting for one command, set an environment variable when you run it.
Check which settings contain secrets before you share a configuration.

## Persisted settings: `mere.run config`

`mere.run config` writes persisted settings to
`~/Library/Application Support/MereRun/config.json`. Because the file can
contain secrets, `mere.run` writes it with `0600` permissions. Use the `set`,
`get`, `unset`, `list`, and `path` subcommands. The `path` subcommand prints the
configuration file path.

The following keys are available:

- `hf-token`: Hugging Face access token for pulling gated models, such as
  `image-flux1-dev`. The `get` and `list` commands mask this secret. To print
  the full token, pass `--reveal` to `get`.
- `hf-endpoint`: alternative Hugging Face endpoint for managed downloads.

To store a token from Terminal on macOS, run the first line, enter your
token at the hidden prompt, and press Return. Then run the remaining lines.
The final check shows a masked value.

```bash
read -rs MERERUN_CONFIG_VALUE
export MERERUN_CONFIG_VALUE
mere.run config set hf-token --from-env MERERUN_CONFIG_VALUE
unset MERERUN_CONFIG_VALUE
mere.run config get hf-token
```

If a launcher already provides a token in `HF_TOKEN`, you can use
`mere.run config set hf-token --from-env HF_TOKEN`. Studio also uses an
environment variable to pass the token to `config set`. To stop using the
saved token, run `mere.run config unset hf-token`.

Environment variables take precedence over the configuration file. The Hugging
Face token resolves from `HF_TOKEN`, then `HUGGING_FACE_HUB_TOKEN`, and then the
stored `hf-token`. The endpoint resolves from `HF_ENDPOINT`, then the stored
`hf-endpoint`, and finally defaults to `https://huggingface.co`.

## Model store

### `MERERUN_MODELS_DIR`

Overrides the directory that holds model links and model-local files. Large
managed Hub payloads live under `MERERUN_HUB_CACHE`, so moving only this
directory doesn't move most downloaded bytes. The global `--models-root` option
has the same effect for one command.

```bash
export MERERUN_MODELS_DIR=/Volumes/Models/mere.run
swift run mere.run status
```

Default:

```text
~/Library/Application Support/MereRun/models
```

## Managed model downloads

### `MERERUN_HUB_CACHE`

Overrides the physical payload store for managed model pulls. Move this
location when large downloaded weights must live on another disk. To place a
single pull's payload elsewhere, pass `model pull --cache-dir PATH` instead.

```bash
export MERERUN_HUB_CACHE=/Volumes/Models/huggingface
swift run mere.run model pull image-zimage-turbo-4bit
```

Managed pulls use cataloged Hugging Face repositories only.

## Adapter store

Checksum-pinned public adapter releases install under:

```text
~/Library/Application Support/MereRun/adapters
```

`mere.run adapter pull` downloads from public HTTPS URLs and verifies each
file's byte count and SHA-256. When you pass a catalog ID to `text chat --lora`
or `api serve --lora`, it resolves from this verified local store.

## Specialized model roots

### `MERERUN_VIDEO_LTX_MODEL_ROOT`

Sets the default root used by `mere.run video generate` and
`mere.run video export-latents` when you omit `--model-root`.

### `MERERUN_VIDEO_LTX_TEXT_ENCODER_ROOT`

Points LTX 2.3 prompt conditioning at an external
`mlx-community/gemma-3-12b-it-4bit` checkout instead of the managed
`text-encoder-ltx-gemma3-12b-4bit` companion.

### `MERERUN_MUSIC_ACESTEP_ROOT`

Sets the default checkpoint root used by `mere.run music generate` and
`mere.run music analyze` when the command does not resolve a model from the
shared model store.

## External tools

`MERERUN_FFMPEG` and `MERERUN_FFPROBE` set the `ffmpeg` and `ffprobe`
executables that media commands run. When unset, `mere.run` looks up `ffmpeg`
and `ffprobe` on `PATH`. On macOS, MP4 writing falls back to the native writer
when `ffmpeg` is missing and `MERERUN_FFMPEG` is unset.

## API server security

### `MERERUN_API_KEY`

Provides the bearer token that `mere.run api serve` requires on every route
except `/health`, including the `/v1/*` and `/runtime/*` routes. The
`--api-key` option takes precedence.

The key is optional for a loopback-only server and required for a non-loopback
bind. `mere.run status` also reads it when it probes `/v1/models`.

The [Open WebUI quickstart](./runtime/api-server.md#open-webui-companion)
generates a random API key when it starts both services on loopback and
you haven't supplied one. Set a private, single-line key without semicolons
when reusing either service or binding the API outside loopback.

### `MERERUN_OPEN_WEBUI_ADMIN_PASSWORD`

Sets the password for the first Open WebUI admin and signs in to configure
the model connection. The default account is `admin@example.com`. Supply
the existing password when reusing a volume. Changing the environment
variable doesn't reset a stored password. The CLI needs the password unless
you skip both Docker startup and configuration, or only preview the plan.
`--admin-password` takes precedence. Prefer the environment to keep the
password out of shell history and process arguments.

## Runtime experiments

### `MERERUN_GEMMA4_PREFIX_KV_CACHE`

Gemma4 in-memory prefix key-value (KV) reuse is enabled by default in
`mere.run api serve`.
Set this to `0`, `false`, `no`, or `off` to disable it for a baseline run. The
runtime stores bounded, forked Gemma4 prompt-prefix cache state for matching
token prefixes and reports entries, hits, and reused tokens through
`/runtime/status`. When the final chat message changes but the earlier
system/tool/chat prefix is identical, Gemma4 stores that semantic prefix as an
extra checkpoint before continuing normal prefill chunks. The bounded cache
keeps semantic checkpoints ahead of ordinary chunk checkpoints when pruning.

Continuous batching and SSD KV cache are not enabled by this flag.

### `MERERUN_LFM3_METAL`

On a Mac with Apple GPU family 10 and macOS 26 or later, LFM3 uses Metal
tensor operations for verification. Set this to `0` to use the portable MLX
implementation while keeping DFlash2 enabled. Older Macs use MLX automatically.
Restart a resident model to change this setting.

### `MERERUN_LFM3_DFLASH2`

[LFM3 and LFM3-VL](./runtime/text.md#lfm3-with-dflash2) enable DFlash2 by
default. Set this to `0` to load only the target for a comparison. The
vision projector still loads on the first image.

### `MERERUN_LFM3_DFLASH2_TREE_NODES`

Choose 1 through 15 proposed nodes per verification round. The default is
15, in addition to the confirmed root. This changes draft work and the
number of rows checked together. Restart a resident model to change it.

<a name="mererun-lfm3-frequency-table"></a>
### `MERERUN_LFM3_FREQUENCY_TABLE`

Set this to the local path of Liquid's
[`token_freq_mix.npy`](https://github.com/Liquid4All/lfm3-metal/blob/18ba8fc8eec73050854254702af37084de235d28/token_freq_mix.npy)
to choose the draft vocabulary by frequency for either LFM3 model. With
`METAL` set to the directory containing the table, run

```sh
MERERUN_LFM3_FREQUENCY_TABLE="$METAL/token_freq_mix.npy" \
  mere.run text chat --model text-chat-lfm3-1.7b-qad-4bit \
  --prompt "Explain binary search with an example." --stats
```

The override takes precedence over `dflash2/token_freq_mix.npy` in the
bundle. If neither is present, the drafter uses BPE rank. An explicit missing or invalid table
fails when the drafter loads. Restart resident models to change the table.
Check `ranking=frequency`, `ranking=bpe`, or `ranking=off` in `--stats`.

### `MERERUN_LFM2_PREFIX_KV_CACHE`

In-memory prompt-prefix reuse for the LFM2 chat runtime is enabled by default
in `mere.run api serve`. Set `0`, `false`, or `off` to disable it. One-shot CLI
invocations keep it off because a prefix cache cannot outlive the process. The
implementation mirrors the Qwen-family implementation. Forked layer caches
(attention KV and short-convolution states both support forking) retain exact
prompts plus the stable conversation prefix before the final message. The longest matching
token prefix seeds later requests, so a repeated or extended prompt re-prefills
only its tail. Intermediate prefill chunks are not cloned. The cache is bounded
to 4 entries with the shared retention planner, which keeps semantic
conversation checkpoints ahead of exact-prompt entries when pruning.

### `MERERUN_INKLING2_PREFIX_KV_CACHE`

In-memory prompt-prefix reuse for the Inkling 2 chat runtime is enabled by
default in `mere.run api serve`. Set `0`, `false`, or `off` to disable it.
One-shot CLI invocations keep it off. Like LFM2, the runtime retains exact
prompts plus the stable conversation prefix before the final message, bounded
to 4 entries. Both kinds rank equally, so pruning drops the least recently used
entry and keeps the latest exact prompt, which an agent's next turn extends. Inkling 2 Mini runs its middle layers more than once, so a
checkpoint copies the attention KV and short-convolution state of each pass.
When DSpark prefilled the prompt, the checkpoint also holds the draft's KV and
last target features, and only a DSpark request reuses it. A reused prefix ends
before the first image, because image positions hold placeholder tokens.

<a name="mererun-nemochonk-prefix-kv-cache"></a>
### `MERERUN_NEMOCHONK_PREFIX_KV_CACHE`

Native NemoChonk Metal reuses the last long text prompt by default in
`mere.run api serve`. Set `0`, `false`, or `off` to disable reuse. One-shot
commands leave it off by default. MLX, image prompts and requests with
an explicit cache scope bypass this cache.

A resident model keeps one text prefix in memory. For prompts of at least
4,096 tokens it saves up to five restart points, including two near the end.
A follow-up resumes from the latest point with identical token IDs, then
processes the remaining text. Speculative decoding also checks the token
after that point. Keeping the document in its own unchanged message lets
the server reuse its tokenization too. If only the final question changes,
the tokenizer can often re-encode just the ending.

A different document, a short request or an image request can replace or
clear the cached prefix. Unloading the model releases the cache. The server
keeps this cache in memory only.
`/runtime/status` shows how many tokens were reused. Prefill throughput
counts only the tokens processed on that request.

### Continuous batching

Use `MERERUN_GEMMA4_CONTINUOUS_BATCHING`,
`MERERUN_LAGUNA_CONTINUOUS_BATCHING`, `MERERUN_Q35_CONTINUOUS_BATCHING`, or
`MERERUN_LFM2_CONTINUOUS_BATCHING` to override continuous batching for an
individual engine.

Decode batching for concurrent requests engages automatically when
`mere.run api serve` runs with `--max-active-requests` above 1. The concurrency
flag is the primary switch. The per-engine environment variables
remain as explicit overrides in both directions (`1` forces batching on even
at concurrency 1, `0` forces the serial path). `/runtime/status` reports
engagement under `decodeBatching` (`batchedDecodeSteps`, `maxBatchSize`);
per-model stats include `recentDecodeTokensPerSecond`, a rolling last-10
window that surfaces mid-flight throughput regressions that lifetime averages
can hide.

Laguna follows the same switch through
`MERERUN_LAGUNA_CONTINUOUS_BATCHING`. The target supports ragged decode rows;
automatic DFlash uses its acceptance-aware serial coordinator, while forced
DFlash batching remains available in the dedicated benchmark lane.

LFM2 follows the same `--max-active-requests` switch and exposes
`MERERUN_LFM2_CONTINUOUS_BATCHING` as an explicit override. Its attention cache
supports row-offset-aware ragged batches and its short-convolution state has a
fixed decode shape, so compatible requests can share a forward even when their
prompt lengths differ. The generator samples all rows with one device readback,
splits typed cache lanes after each step, and immediately removes EOS or
token-budget-complete rows. `0` keeps the serial pipelined decoder.

### Machine-wide inference admission

Every allocation-heavy direct `mere.run` command joins a crash-safe, weighted
FIFO shared by Studio, terminals, launchers, scripts, and agents. API-server
processes hold a reservation while preserving their own model-pool and request
concurrency. Lightweight inspection and management commands such as `status`,
`model list`, and `--help` do not consume permits.

Capacity scales with physical memory: one permit below 48 GiB, two below 96
GiB, four below 192 GiB, and six on larger hosts. Speech, lightweight audio,
and managed music models estimated at 16 GiB or smaller use one permit and
require 6 GiB of reclaimable memory. Ordinary image, text, vision, and larger
music models use two permits and require 16 GiB. Video, world generation, model
training/benchmarks, geometry/3D, and DeepSeek V4 Flash use the entire capacity
and require 32 GiB. Any selected catalog model estimated at 48 GiB or larger,
and an explicit local model file of that size, is also promoted to the exclusive
class. FIFO ordering prevents a stream of small jobs from starving an earlier
large job.

Before it registers and admits a command, the coordinator checks reclaimable
memory and preserves free disk for swap and temporary files. The disk floor is one
eighth of physical memory, clamped from 8 to 32 GiB. A command below that floor
fails before loading a model. Cancelled waiters remove their tickets, and the
coordinator automatically prunes dead processes. `mere.run status` shows active and queued
entries, and the typed ledger lives under
`~/Library/Application Support/MereRun/admission/` without prompts or content.

### `MERERUN_MUSE_GLIMMER_DFLASH`

Muse Glimmer uses DFlash by default when the matching assistant is installed.
Set this to `0`, `false`, `no`, or `off` to force target-only decoding.
The runtime can use the assistant after both text and image prefill. The
target checks every proposed token. Constrained generation uses the target
alone.

### `MERERUN_MUSE_GLIMMER_DFLASH_TOKENS`

Overrides the number of proposals the target verifies per round. The
[Glimmer 1.5 INT4](./runtime/text.md#glimmer-1-5-int4) default is `7`. The
original affine-Q4 default is `3`. The runtime clamps the override to the
active assistant's supported range, up to `15`.

### `MERERUN_MUSE_GLIMMER_DFLASH_MIN_OUTPUT`

Minimum requested output budget before Muse Glimmer loads DFlash prompt
context and enters speculative decode. Defaults to `32` tokens.

### `MERERUN_MUSE_GLIMMER_DFLASH_MIN_ACCEPTANCE`

Minimum cumulative draft acceptance after the first two DFlash rounds.
The default is `0` for Glimmer 1.5 INT4 and `0.4` for the original Glimmer.
A positive threshold allows the runtime to switch to target-only decoding
when acceptance is low.

### `MERERUN_MUSE_GLIMMER_DFLASH_PATH`

Selects a local Muse Glimmer assistant directory. Glimmer 1.5 INT4 requires
the matching packed assistant and looks for the managed
`vision-chat-muse-glimmer-1.5-30b-int4-dflash2` when this variable is unset.
The original Glimmer prefers managed DFlash2, then managed original DFlash,
then the optional local `vision-chat-muse-glimmer-30b-assistant-q4` conversion.

### DSpark and DFlash speculation

The LFM2.5, Nemotron 3.5 Lightning, and Laguna S 2.1 runtimes use their managed
draft companions automatically. The following variables tune or disable that
speculation. Set an enable switch to `0`, `false`, `no`, or `off` to force
target-only decode.

| Variable | Default | Effect |
| --- | --- | --- |
| `MERERUN_LFM25_DSPARK` | Enabled | LFM2.5 DSpark switch |
| `MERERUN_LFM25_DSPARK_MIN_OUTPUT` | `16` | Minimum requested output tokens before DSpark starts |
| `MERERUN_LFM25_DSPARK_MIN_ACCEPTANCE` | `0.2` | Acceptance rate, from 0 to 1, below which the request falls back to the target |
| `MERERUN_LFM25_DSPARK_PATH` | Managed companion | Explicit DSpark checkpoint directory |
| `MERERUN_NEMOTRON35_DSPARK` | Enabled | Nemotron 3.5 Lightning DSpark switch |
| `MERERUN_NEMOTRON35_DSPARK_MIN_OUTPUT` | `16` | Minimum requested output tokens before DSpark starts |
| `MERERUN_NEMOTRON35_DSPARK_MIN_ACCEPTANCE` | Two-thirds | Acceptance rate, from 0 to 1, below which the request falls back to the target |
| `MERERUN_NEMOTRON35_DSPARK_PATH` | Managed companion | Explicit DSpark checkpoint directory |
| `MERERUN_LAGUNA_DFLASH_TOKENS` | `12` | Proposals per Laguna DFlash round |
| `MERERUN_LAGUNA_DFLASH_MIN_TOKENS` | `32` | Minimum requested output tokens before DFlash starts |
| `MERERUN_LAGUNA_DFLASH_PATH` | Managed companion | Explicit DFlash checkpoint directory |

### `MERERUN_GEMMA4_MTP`

Gemma 4 12B MTP is enabled by default when the managed
`text-chat-gemma4-12b-mtp` assistant companion is installed. Set this to `0`,
`false`, or `off` to force baseline decode. The runtime only uses Gemma MTP for
greedy serial decode after the main Gemma 12B model has prefetched the prompt and
exposed hidden state plus shared KV; sampled requests, continuous batching, raw
local model paths, and prefix-KV seeded requests stay on baseline decode.

### `MERERUN_GEMMA4_MTP_MIN_PROMPT_TOKENS`

Minimum effective prompt length before Gemma 4 12B MTP is considered. Defaults
to `2048`.

### `MERERUN_GEMMA4_MTP_BLOCK_SIZE`

Override the Gemma 4 12B assistant draft block size. Defaults to the assistant
configuration value, which is `4`, and is clamped to the native runtime's supported
range.

### `MERERUN_GEMMA4_MTP_SAMPLED`

Opt-in (`1`, `true`, or `on`) Gemma 4 12B MTP for sampled (temperature > 0)
requests. The verify loop samples the target model at every drafted position
and emits either the matching draft token or the target's own sample, so
sampled outputs remain true target-model samples; drafts run greedily to
maximize the match rate. This mode is disabled by default because the selected assistant's
acceptance economics measured below the pipelined sampled decode path at long
context.

<a name="mererun-gemma4-prompt-lookup"></a>
### `MERERUN_GEMMA4_PROMPT_LOOKUP`

Draft-model-free speculation for Gemma 4 12B greedy (temperature 0)
requests when no MTP assistant is active. Enabled by default; set to `0`,
`false`, or `off` to disable. When the trailing token 3-gram (2-gram
fallback) of the generated context recurs earlier in the context, the
pipelined decode loop runs a burst: the continuation of that earlier
occurrence is drafted and verified in one batched forward, exactly like an
MTP draft, so outputs are token-identical to plain greedy decode. A
no-match token costs one host-side scan and no GPU work. Decode speed on
non-repetitive text is unchanged. Echo-heavy generation, such as quoted
documents, retrieval answers, code edits, and tool loops, measured 1.9× on an
echo workload. Three consecutive zero-accept rounds stop further lookups
for the request. MTP takes precedence when its assistant is active;
JSON-constrained requests do not use lookup.

### `MERERUN_GEMMA4_PROMPT_LOOKUP_BLOCK`

Draft length for prompt-lookup speculation (default `8`, range 1–64). Lookup
drafts cost nothing to produce, so they run longer than assistant-model draft
blocks.

### `MERERUN_Q35_FUSED_SWITCH_GLU`

Qwen-family MoE blocks stack the gate and up expert weights so each
`SwitchGLU` issues one gather matmul instead of two. Enabled by default; set
to `0`, `false`, or `off` to fall back to separate gate/up gathers. The stack
keeps a second resident copy of the gate/up expert weights.

### `MERERUN_Q35_FUSED_QKV`

Qwen-family attention concatenates the q/k/v quantized projection weights so
each attention call issues one fused matmul instead of three. Quantized
packing is per-output-row, so results are bit-identical to the separate
projections (greedy outputs verified byte-equal). Enabled by default; set to
`0`, `false`, or `off` to fall back. On the 35B MoE this measured +1% decode
throughput for roughly 130 MB of additional resident weight copies. In this case,
attention is a small slice of a MoE's per-token weights, unlike the dense
Gemma case where the same fusion bought +17%.

### `MERERUN_Q35_PREFILL_CHUNK_TOKENS`

Prefill chunk length for Qwen-family models, accepted range 64–8192, default
1024. Qwen3.8 uses live host-memory headroom rather than total physical RAM: it
caps the active chunk at 512 below 16 GiB of reclaimable headroom. The same cap
applies when another request is admitted so a decoder is not stalled behind a
wide prefill. An explicit value remains an upper bound and is still reduced
under memory pressure or contention. On the Ornith 35B MoE (M4 Max), a
6.8K-token prefill measured 1116 tok/s at 512, 1238 tok/s at 1024, and regressed
at 2048. Chunked causal prefill is exact, so the setting trades throughput
against progress-report granularity and per-chunk activation memory.

Qwen3.8-Flash-Next additionally tiles sparse attention in 16-query groups and
primes MTP history in 256-token chunks. Those internal bounds do not truncate
context: retained KV and MTP history still scale with `--context-size`. The QSA
long-context path is available in version 0.46.0 and later.

### `MERERUN_Q35_BATCHED_GPU_SAMPLING`

Qwen-family continuous-batching decode samples every active request's row on
GPU (the same sampler the serial pipelined path uses, including the on-GPU
repetition window) and reads the whole batch back in a single sync per step.
The legacy path sampled per row on the host, with one blocking GPU-to-CPU readback
per request per token, scaling linearly with serve concurrency. Enabled by
default; set to `0`, `false`, or `off` to restore per-row host sampling.

### `MERERUN_GEMMA4_FUSED_PROJ`

Gemma4 concatenates the q/k/v and gate/up quantized projection weights after
load so decode issues one fused matmul instead of two or three per group
(measured +17% decode throughput on the 12B MTP long-context path). Enabled by
default; set to `0`, `false`, or `off` to fall back to separate projections.
Fusion trades roughly 4 GB of additional resident weight copies for the fused
matmuls on the 12B and is skipped automatically while a text LoRA adapter
wraps the affected projection modules.

### `MERERUN_GEMMA4_SHARED_PROJECTION_STORAGE`

Set to `1` to try sharing packed Q4 weights between the fused and separate
projections of the managed Gemma 4 12B 4-bit text model. The runtime prepares
the shared buffers when it loads the model and uses its existing fused
matmuls. This option is off by default. It requires projection fusion to
be enabled. See the [recorded voice replay](./runtime/sov-omni-validation.md#share-the-fused-projection-weights)
for measured memory and latency.

### `MERERUN_GEMMA4_FUSED_DECODE_KERNELS`

Opt-in (`1`, `true`, or `on`) custom fused Metal kernels for the elementwise
chains between matmuls on Gemma4 single-token decode (QKV head split plus
q/k/v norms, post-attention norm plus residual plus pre-FFN norm, gelu·up over
the fused gate/up buffer, and post-FFN norm plus residual plus layer scalar).
Off by default: throughput is neutral on an idle GPU and the kernels' float32
single-rounding numerics reduce Gemma MTP speculative acceptance at long
context. They cut per-token kernel dispatches roughly in half, which helps
when the GPU is shared with other heavy work (for example concurrent
training). Enable the kernels explicitly for that scenario.

### `MERERUN_GEMMA4_COMPILED_SEGMENTS`

Opt-in (`1`, `true`, or `on`) MLX-compiled per-layer decode segments. Off by
default pending a full-model quality and throughput requalification. The pinned
mlx-swift fork no longer serializes unrelated compiled functions on the global
eval lock; its concurrency benchmark is documented in
[`mlx-swift-fork.md`](./mlx-swift-fork.md).

### Magenta RT2 prompt swaps (no switch)

Magenta RT2 mid-session prompt swaps block the render loop for the engine's
prompt encode (1 ms status poll). This is a hard engine constraint, not a
tunable: overlapping `mrt2_engine_generate_frame` with the asynchronous
encode segfaults, verified live against the engine by the gated
`MagentaRT2PromptSwapTests`. Stall-free swaps require the engine's threaded
`mrt2_runner_*` API with its buffered audio ring.

### Magenta assets in source checkouts

Source checkouts store the Metal libraries for the bundled RT2 and RT3 runtime
in Git LFS. To populate these files before building from source, run
`git lfs install --local && git lfs pull`. The distributed CLI and app include
the Metal libraries.

### `MERERUN_SAMPLER_TOP_P_PREFILTER`

GPU-side top-p sampling prefilters to this many top-logit candidates (via
argPartition) before running the softmax/sort/cumsum chain, replacing a
full-vocabulary sort per sampled token. Defaults to `256`; set `0` for the
exact full-vocabulary sort. The truncation only affects requests whose top-p
nucleus would span more than this many tokens, which does not occur at
practical temperatures.

### `MERERUN_LORA_TRAIN_GRAD_CHECKPOINT`

Gradient checkpointing applies to image LoRA training for Krea 2 and FLUX.2 Klein.
Transformer blocks recompute their activations during backward instead of
retaining every intermediate. Unset, the default is resolution-aware: it
engages when the peak training resolution (after `--max-resolution` capping)
reaches 768×768-equivalent pixels, and stays off below that. Activation memory
scales with the token count, so capped-resolution recipes (for example
`klein-fast-style` at 512, or 768×416 runs) fit without the recompute
overhead, while a single full-injection step at 1024×1024 peaks
around 159 GB on the Krea 2 backbone and crashes outright on Klein base
(183 GB peak observed) on 128 GB machines. Set `1` to force checkpointing on
everywhere, or `0`/`false`/`off` to force it off. The explicit
`--gradient-checkpointing` CLI flag still forces it on regardless of the
environment. Checkpointed training runs the step uncompiled. Each trainer
prints its decision at startup (`grad_checkpoint=` on stderr).

### `MERERUN_LORA_TRAIN_CACHE_LIMIT_GB`

MLX buffer-cache cap during image-LoRA training, in gigabytes (default `16`;
`0` leaves the cache unlimited). The cache grows to the transient high-water
mark and does not shrink, so without a cap the process footprint stays pinned at
the worst spike of the run. Applies to both image-LoRA trainers.

### `MERERUN_LORA_TRAIN_SYNC_EVAL`

Set to `1` to evaluate each image-LoRA training step synchronously. The
default overlapped evaluation lets the next step's graph (and its full
activation set) go live while the active step executes, which can nearly
double the peak memory footprint at training-sized activations. Synchronous
mode caps in-flight activations at one step's worth at the cost of graph-build
overlap, which is negligible next to a training step.

### `MERERUN_LORA_TRAIN_SAVE_EVERY`

Adapter checkpoint cadence, in optimizer steps, for image-LoRA training
(default `100`; `0` disables). A `<name>.partial.safetensors` file is written
next to the output and removed after the final save succeeds, so a run that
stops mid-training, for example under memory pressure, retains its partial
work.
The trainer also logs `step_s` and `footprint_gb` diagnostics at the metrics
cadence.

### `MERERUN_TEXT_LORA_TRAIN_GATHERED_LOSS`

Native text LoRA training (`text train-lora`) projects only loss-masked
target positions through the model's vocabulary head and computes cross
entropy as logSumExp-minus-gather instead of materializing full-sequence
logits plus a second full-vocabulary log-probability tensor. Gradients are
identical to the full path. Prompt and padding rows do not contribute loss, so
this optimization is on by default. Set `0`, `false`, or `off` to restore the
full-logits loss. The trainer prints its decision at startup
(`gathered_loss=` on stderr).

### `MERERUN_TEXT_LORA_TRAIN_LOG_EVERY`

Loss-readback cadence for text LoRA training, in optimizer steps (default
`10`). Between boundaries steps are scheduled with asyncEval and the loop
continues without a GPU→CPU sync, so the next step's graph construction
overlaps execution. Boundary steps read the loss, update the metrics CSV and
progress, and print `[text-lora-train] step= loss= step_s= footprint_gb=` to
stderr. Set `1` for the legacy per-step synchronous readback. The shared
image/text training knobs (`MERERUN_LORA_TRAIN_CACHE_LIMIT_GB`,
`MERERUN_LORA_TRAIN_SAVE_EVERY`, `MERERUN_LORA_TRAIN_SYNC_EVAL`) also apply:
the buffer-cache cap defaults to 32 GB for text training (a sub-working-set
cap doubles step time at ~900-token sequences, while uncapped the cache
balloons past 100 GB), and a `<name>.partial.safetensors` adapter checkpoint
is written every 100 steps and removed after the final save.

### `MERERUN_STT_DECODE_WINDOW`

Parakeet transducer decoding (TDT and RNN-T) evaluates the joint network for
this many contiguous encoder frames per batched call (default `16`). The
decoder state changes only when a token is emitted, so the host scans blank
frames from a single readback instead of one RNN-T or
two (TDT) scalar readbacks per frame. Greedy semantics are identical to the
per-frame loop. Set `1` to restore the legacy per-frame readback cadence.

### `MERERUN_STT_PIPELINED_DECODE`

Qwen3 ASR token decoding samples on GPU and pipelines the loop at depth 1:
the sampled token feeds the next forward as a GPU array and the previous
step's token is read back while the active step executes (the legacy loop
synchronized twice per token). Enabled by default; set `0`, `false`, or
`off` to restore the legacy loop.

### `MERERUN_TTS_PIPELINED_DECODE`

Qwen3 TTS talker decoding samples on GPU and pipelines the loop at depth 1:
the sampled token and all codec sub-tokens stay on GPU (the legacy loop reads
each back with `.item()`, roughly nine GPU→CPU round trips per emitted
frame), the ~1k-entry suppress list becomes a mask built once per generation
instead of a per-token upload, top-k uses argPartition instead of a
full-vocabulary sort, and the previous step's token is read back while the
active step executes. EOS therefore costs one speculative frame of discarded
GPU work. Enabled by default; set `0`, `false`, or `off` to restore the
legacy synchronous loop.

### `MERERUN_GEMMA4_DECODE_TRACE`

Set to `1` to log a per-decode summary to stderr splitting each token's wall
time into graph build, sampling, and eval scheduling, plus the readback wait.
Useful for locating whether decode is CPU-, schedule-, or GPU-bound.

### `MERERUN_Q35_MTP_SPECULATION`

Controls the Qwen-family MTP path used by `text-chat-qwen36-35b-a3b-optiq-4bit` and
the `vision-chat-q38-27b` BF16 and 4-bit lanes, plus both managed
Qwen3.8-Flash-Next profiles. Set this to
`1`, `true`, `yes`, or `on` to force consideration when the effective context
window is large enough; set it to `0`, `false`, or `no` to disable MTP. Any other
value, including unset, uses the model-specific policy. Qwen3.8's dense head is
embedded in the BF16 checkpoint; `vision-chat-q38-27b-4bit` mounts the matching
4-bit/group-64 MLX Fast proposal head with a 2-bit shortlist readout and mounts
its pinned official vision tower separately under `vision/`. The Q4 target
enables serial-exact MTP by default; BF16 remains opt-in. Qwen3.6 hybrid MoE
retains its adaptive default. Bonsai 2.5 27B loads its bundled MTP v2 head
when explicitly enabled and proposes one draft token per round by default.
Image and single-tool requests use the target decoder. Flash-Next uses its bundled
one-layer head by default for greedy short-prompt decode after exact target
verification and real-checkpoint speed qualification. When continuous batching is enabled, an eligible
MTP request takes the speculative lane only if no peer is already admitted. A
contended request uses ordinary continuous batching; a late peer does not
migrate an MTP request that is already running.

The `Q35` name is an internal compatibility prefix for the Qwen-family runtime;
the public managed model IDs retain their Qwen release names.

<a name="mererun-q35-packed-greedy-verification"></a>
### `MERERUN_Q35_PACKED_GREEDY_VERIFICATION`

Set to `1`, `true`, or `on` to batch draft and target token IDs into one
readback and reuse the next verified token choice. Unset by default because
[matched measurements](benchmarks/qwen38-dflash2-and-greedy-readback-2026-11-08.md)
didn't establish a consistent throughput gain. Other values retain per-token
greedy MTP verification readbacks.
This switch preserves target weights, verification arithmetic, draft depth,
and the sampled path. The generation collector accepts
`--packed-greedy-verification 0` or `1` and records the override in each receipt.

### `MERERUN_Q38_EXACT_Q4_HEAD_OUTPUT_ROWS`

Experimental exact Q4 layout for eight-row Qwen 27B verification. The default
`0` uses two groups of four inputs. Set `4` to share weights across all eight
inputs with four output rows per SIMD group; `2` and `1` select smaller output
tiles. This affects only the BF16 affine-Q4/group-64 vocabulary-head geometry
with 5,120 input and 248,320 output dimensions. Other shapes keep their existing
dispatch. Disabling exact Q4 with `MERERUN_Q38_EXACT_WIDE_Q4=0` also disables
this experiment.

The layout preserves serial arithmetic in synthetic GPU tests. Full-model
output and throughput qualification remain pending; the default is unchanged.
See the [component results](benchmarks/qwen38-exact-q4-verification-2026-11-08.md).

<a name="mererun-q38-m5-verification"></a>
### `MERERUN_Q38_M5_VERIFICATION`

The Metal 4 matrix backend is automatic for eligible DFlash 2 text requests on
`vision-chat-q38-27b-4bit` when the draft is installed, the Mac has at least 64 GiB
of memory, and macOS 26 or later exposes an Apple10 GPU. Other request types use
reference projections. Set to `0` to retain DFlash 2 with reference kernels, or
`1`, `true`, `yes`, or `on` to force the matrix backend for experiments.
Unsupported devices, dtypes, layouts, and shapes retain existing dispatch.

Selected BF16 affine-Q4/group-64 target projections stage FP16 weight tiles from
the existing packed buffers and accumulate in FP32. Serial and verification
calls use the same eight-row geometry and split policy. This defines a different
arithmetic reference from the existing QMV kernels; greedy continuations can
change. Independent draft layers retain their existing backend. The target
output head is also used to score draft proposals and follows the target policy.
Keep `MERERUN_Q38_EXACT_WIDE_Q4` enabled for fallback projections.

See the [M5 component results and token checks](benchmarks/qwen38-m5-verification-2026-11-08.md)
and [sampled throughput measurements](benchmarks/qwen38-sampled-dflash2-2026-11-08.md).
The default accepts the measured non-thinking prose slowdown in exchange for
the code and thinking-mode gains. Sampling parameters are unchanged.

### `MERERUN_Q38_M5_PROJECTIONS`

With the M5 backend enabled, `all` (the default) selects its
supported target projection shapes. Set to `head` to select only the target
vocabulary head, including its use in scoring draft proposals. Target body
projections and independent draft layers then retain the reference backend.
Other values select no M5 projections. This switch has no effect when
`MERERUN_Q38_M5_VERIFICATION` is disabled.

### `MERERUN_Q38_M5_FUSED_FFN`

The M5 backend combines compatible gate/up projections and SwiGLU
in one dispatch by default, reading the original weight buffers. Set to `0`,
`false`, or `off` to compare separate matrix projections and the existing compiled
activation. This switch has no effect when the M5 backend is disabled.

### `MERERUN_Q38_M5_TILED_WEIGHTS`

Tile-major Q4 codes and metadata with 32-channel matrix stages are enabled by
default when the M5 backend is selected. Set to `0`, `false`, `no`, or `off` to
compare the earlier row-major layout. It retains additional packed buffers alongside the original parameters,
which remain available to prefill and fallback dispatch. Eligible projections
prepare their buffers once per source array identity. Fused feed-forward layers
interleave gate and up at each K step. Serial and verification calls use the
same tiled arithmetic. The `17408 → 5120` and `6144 → 5120` projections use two
K partitions; other supported shapes use one. Results can differ from the
original M5 experiment and from the earlier unpartitioned tiled revision.
GPU numerical tests and two real-checkpoint parity prompts passed. Full-model
greedy DFlash 2 tests show a qualified throughput gain with the partitioned
schedule; see the [benchmark results](benchmarks/qwen38-m5-verification-2026-11-08.md).
Packed buffers increase active allocations. These gains apply to the
DFlash 2 route; its serial calls use the same padded matrix tile and
have not been tuned for standalone throughput. The repository gate passed;
broader quality evaluation remains pending.

<a name="mererun-q35-dflash2"></a>
### `MERERUN_Q35_DFLASH2`

Qwen3.8 27B Q4 automatically uses the installed `dflash2/` companion for eligible
text requests on Apple10 GPU Macs with macOS 26 or later and at least 64 GiB of
memory. Thinking and non-thinking requests both use it; there is no prose
classifier or adaptive routing gate. Set `MERERUN_Q35_DFLASH2=0` to disable the
draft and restore the existing runtime policy, including MTP where eligible.

The managed Q4 pull includes the pinned draft, adding about 3.85 GB to the
download. Refresh an older install with:

```bash
mere.run model pull vision-chat-q38-27b-4bit --force
```

### `MERERUN_Q35_DFLASH2_LORA`

Set this variable to `1` to try DFlash 2 with a LoRA on `vision-chat-q38-27b-4bit`,
including text tool-call requests from Pi. This experiment uses the existing
draft with MLX verification against the adapted model. It requires the installed
draft component or an explicit `MERERUN_Q35_DFLASH2_PATH`. Pi uses up to 4,096
output tokens per model turn and can make multiple turns per task. Use
`MERERUN_Q35_DFLASH2=0` to compare with target-only decoding.

### `MERERUN_Q35_DFLASH2_PREFIX_CACHE`

With a LoRA loaded, DFlash 2 reuses matching prompt prefixes by default when
the server's Qwen prefix cache is enabled and the request uses default KV
storage. The cache stores both target and draft state. Set this variable to
`0` to disable DFlash 2 prefix reuse or to `1` to enable it for the base model.

### `MERERUN_Q38_SAMPLED_TREE`

The tuned Qwen3.8 27B Q4 runtime selects the vocabulary-indexed sampled tree for
eligible xhigh text requests, including the default reasoning effort. Set this
variable to `0` to restore the previous sampler. Changing the sampler can
change seeded output. See [Qwen3.8](./runtime/text.md#qwen3-8) for eligibility.

### `MERERUN_Q38_THINKING_TOKEN_LIMIT`

The automatic fast profile reserves 2,048 tokens for the answer transition and
generation when a 16,384-token output budget fits in context. Other output
budgets keep model-directed reasoning. Set this variable to `0` to disable
the automatic limit or a positive integer to choose a thinking limit on the
vocabulary tree. The transition and answer use the request's total token budget.

### `MERERUN_Q35_DFLASH2_PATH`

Override the local DFlash 2 checkpoint directory for
`vision-chat-q38-27b-4bit`. The directory must contain
`config.json` and the published BF16 `model.safetensors`. The loader checks the
draft geometry against the target and converts draft linear projections to
affine 4-bit/group-64 in memory. Norms, convolution bases, and selector codebooks
retain BF16. Source files are unchanged.

To prepare the pinned [Inco Qwen3.8 27B draft](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2),
download it explicitly:

```bash
hf download incoai/Qwen3.8-27B-DFlash2 \
  --revision 015e795645c74b1a0eeef3b570031fb62e769bc5 \
  --include config.json model.safetensors \
  --local-dir /path/to/qwen38-dflash2

MERERUN_Q35_DFLASH2_PATH=/path/to/qwen38-dflash2 \
  swift run -c release mere.run text chat \
  --model vision-chat-q38-27b-4bit \
  --prompt "Write a Python LRU cache with get and put methods."
```

This selection replaces MTP loading. DFlash 2 supports sampled text requests,
including top-k, top-p, min-p, repetition, presence and frequency penalties, and
banned tokens. Greedy requests remain eligible without penalties or banned
tokens. Both paths require more than one output token and exclude images,
tools, JSON constraints, log-probability capture, and continuous batching. Other
requests use target-only decoding. Eligible requests compute fresh prompt
state; prefix cache reuse is excluded. Acceleration diagnostics report
`dflash2`, drafted tokens, accepted tokens, and verification rounds.

Sampled verification accepts proposals with probability `min(1, p / q)`. After
rejection it samples the positive residual of the target distribution minus the
draft distribution, including vocabulary entries outside the draft shortlist.
Penalties use the prompt and confirmed generated prefix at each position.
The request seed controls the random stream; sampled speculation consumes
different draws from serial decoding, so equal seeds do not imply equal output.
These changes have local distribution and cache tests. Qualified code timings
for both recommended presets are in the
[sampled throughput report](benchmarks/qwen38-sampled-dflash2-2026-11-08.md).
Code and prose measurements are complete for both presets. Non-thinking prose
regresses against target-only decoding, and broader real-checkpoint quality
evaluation is pending. The earlier greedy TPS results do not measure either
recommended Qwen sampling preset.

The benchmark accepts the complete sampling policy and records it in each JSON
scenario. With the DFlash directory set above, compare target-only and DFlash
at the non-thinking preset with:

```bash
mere.run model benchmark q36-mtp --model vision-chat-q38-27b-4bit \
  --model-root /path/to/installed-qwen38-q4 --variants baseline,forced \
  --prompt "Write a Python LRU cache with get and put methods." \
  --temperature 0.7 --top-p 0.8 --top-k 20 --min-p 0 \
  --presence-penalty 1.5 --frequency-penalty 0 --repetition-penalty 1 \
  --seed 42 --decode-tokens 512 --stop-on-eos --repetitions 3 --json
```

For the thinking preset, add `--thinking` and use temperature 1.0, top-p 0.95,
and presence penalty 0. The baseline excludes DFlash even when its checkpoint
directory is set in the environment. Compare actual acceleration routes and
several prompts and seeds before drawing performance or quality conclusions.

Set `MERERUN_Q35_MTP_PROFILE=1` to record synchronized DFlash 2 phase timings in
`speculationProfile`. Draft and target verification each receive a separate
synchronization boundary; the repair phase includes confirmed-context updates.
Profiling changes scheduling, so exclude these runs from throughput comparisons.
The `model benchmark q36-mtp` command accepts `--thinking` and a continuous
`--reasoning-effort` from zero to one; `0.5` selects Qwen3.8's medium level. Its
JSON scenarios record both controls for matched runtime comparisons.
Add `--stop-on-eos` to treat `--decode-tokens` as an upper bound instead of
forcing continuation after the model's natural stop.

The implementation proposes up to seven tokens per round and stores only the
draft's 2,048-token context window. The
[M5 Max measurements](benchmarks/qwen38-dflash2-and-greedy-readback-2026-11-08.md)
preserved greedy output hashes on code and prose, with a code throughput gain
and a prose regression against MTP. Synthetic tests alone don't establish
checkpoint parity or throughput. To qualify another checkpoint or machine,
run the installed parity check with explicit target and draft paths:

```bash
MERERUN_TEST_MLX_DEVICE=gpu \
MERERUN_TEST_Q35_DFLASH2=1 \
MERERUN_TEST_Q35_DFLASH2_TARGET_ROOT=/path/to/installed-qwen38-q4 \
MERERUN_TEST_Q35_DFLASH2_DRAFT_ROOT=/path/to/qwen38-dflash2 \
  swift test --filter Q35DFlash2PolicyTests/testInstalledGreedyParityAndRepeat
```

### `MERERUN_Q35_MTP_MIN_PROMPT_TOKENS`

Minimum effective prompt length before Qwen-family MTP is considered. Hybrid
Qwen3.6 MoE models default to `6144`; managed Ornith 1.5 targets default to `0`
after their shared MTP companion showed a verified short-prompt decode win. An
explicitly enabled dense embedded head also defaults to `0`. The effective
request context must be at least the selected threshold.

### `MERERUN_Q35_MTP_BLOCK_SIZE`

Override the Qwen-family greedy MTP verification block size. Dense Qwen3.8 27B
defaults to `8` (one committed token plus up to seven proposals). Flash-Next
retains its measured `4`-token block (one committed token plus up to three
proposals), as do the other Qwen-family targets. Qwen3.8 27B Q4 is capped at its
serial-exact width of `9`; other targets retain the native maximum of `16`.
Wider Flash-Next overrides are not qualified for serial-greedy parity.

### `MERERUN_Q35_PREFIX_KV_CACHE`

Qwen-family text-only prefix KV reuse is enabled by default in
`mere.run api serve`. Set this to `0`, `false`, `no`, or `off` to disable it for
a baseline run. Vision prompts are excluded because image embeddings change the
effective prefix even when the token ids match. Runtime status uses the same
prefix KV counters as Gemma4. Text-only Qwen-family requests also store the
stable chat prefix before the final message as an extra checkpoint when it is an
exact token prefix of the full prompt, and the bounded cache gives those
semantic checkpoints the same pruning priority as Gemma4.

Flash-Next greedy MTP requests retain a forked draft-history checkpoint beside
each target KV checkpoint. Matching follow-up prompts reuse both histories;
requests never mutate the stored snapshot. Draft history is primed in aligned
256-token blocks during prefill, retaining only the incomplete block of target
hidden states rather than the entire prompt. The existing four-entry bound,
model/cache-mode identity checks, and cache-disable switch still apply. A
target-only checkpoint without draft history is not used to seed greedy MTP.
Flash-Next saves final prompts and semantic conversation boundaries, not every
prefill chunk. Reusable MLX buffers are reclaimed at 4 GiB during prefill,
decode, and new requests (including exact cache hits); live model weights and
target/draft checkpoints are not evicted.

### `affine8` runtime KV cache mode

`mere.run model runtime set <model> --kv-cache-mode affine8` selects resident
groupwise affine 8-bit attention K/V for Gemma4, Qwen-family, and LFM2 serving.
Qwen linear-attention state and LFM2 convolution state remain native. The cache
supports prefix forks and compatible same-offset batching, but dequantizes for
attention; use it as an explicit long-context memory control relative to a
full-precision KV cache, not an assumed speed win. In particular,
`text-chat-gemma4-26b-a4b-nvfp4` already defaults to a smaller 4-bit TurboQuant cache,
so forcing `affine8` can increase its KV residency. `default` restores the
engine/model/server default, which is not necessarily full precision. `polar2`
and `auto` remain Gemma4-only modes.

### Batched classifier-free guidance

`MERERUN_IMAGE_BATCHED_CFG` selects CFG execution across Qwen Image Edit,
Z-Image, FLUX.2 Klein, and HiDream O1. Values `1`, `true`, `yes`, `on`, `batch`,
or `batched` force the paired transformer batch; `0`, `false`, `no`, `off`, or
`serial` force two lower-peak-memory passes. `auto`, an unset variable, or an
unrecognized value uses the automatic policy.

The model-specific `MERERUN_QWEN_IMAGE_BATCHED_CFG`,
`MERERUN_ZIMAGE_BATCHED_CFG`, `MERERUN_FLUX2_BATCHED_CFG`, and
`MERERUN_HIDREAM_BATCHED_CFG` variables take precedence over the shared setting.
Automatic batching requires Apple unified memory, at least 24 GiB of physical
memory, compatible conditioning shapes, and enough estimated MLX allocation
headroom for the requested resolution. The estimate subtracts MLX active and
cache allocations from physical memory; it is not an operating-system
available-memory or pressure signal. A forced batched mode bypasses that
headroom estimate and can increase peak memory or exhaust unified memory.
Incompatible conditioning shapes still use serial execution. The
memory-constrained FLUX.2 iOS path always remains serial.

### `MERERUN_FUSED_SDPA`

Supported SAM 3.1, LightOn OCR, and selected vision-encoder attention shapes use
MLX fused scaled-dot-product attention by default. Set `0`, `false`, or `off` to
force the portable graph as an emergency compatibility or A/B fallback. Shapes
that do not meet the fused path's contract continue to use their existing
implementation.

### `MERERUN_IDEOGRAM4_FUSED_KERNELS`

Set `1`, `true`, or `on` to opt into custom Ideogram 4 QKV-normalization,
AdaLN, and residual Metal kernels. The portable MLX graph remains the default:
although the individual kernels benchmarked faster, a fixed installed-checkpoint
warm inference was 1.65x slower with no measured MLX peak-memory improvement.
The exact single-segment mask elimination is independent of this switch and
remains enabled by default.

### `MERERUN_PSI_COMPRESSED_MLA`

Opt-in compressed latent-attention cache for the native GLM-4.7-Flash runtime. Set
`1`, `true`, `yes`, or `on` to force it. Set `auto` to engage only at the
threshold selected by `MERERUN_PSI_COMPRESSED_MLA_MIN_PROMPT_TOKENS` (default
`2048`). Unset and false-like values keep expanded per-head K/V. Even `auto` is
operator-selected: weight absorption changes floating-point operation order,
so the runtime does not promote this path without checkpoint quality evidence.

### `MERERUN_PSI_FUSED_MOE`

Set to `1`, `true`, `yes`, or `on` to stack GLM-4.7-Flash gate and up expert weights
and issue one quantized gather matmul instead of two. Long prefill routes are
sorted by expert regardless of this flag. Fusion retains a second resident copy
of gate/up weights and is therefore off by default pending real-checkpoint
throughput measurements.

### `MERERUN_GEMMA4_CONTINUOUS_BATCHING`

When unset, `mere.run api serve` enables Gemma4 same-offset decode batching when
`--max-active-requests` is above `1`. Set `1` to force it on even at concurrency
`1`, or `0` to force the serial path. It packs overlapping Gemma4 decode rows
with equal KV offsets into typed batched KV caches, splits the cache rows back
after each step, and reports same-position batched decode steps, queued rows,
and max observed batch size through `/runtime/status`. Gemma4 variable-position
decode batching is not enabled because its attention path applies RoPE
with scalar cache offsets.

### `MERERUN_Q35_CONTINUOUS_BATCHING`

When unset, `mere.run api serve` enables Qwen-family decode batching when
`--max-active-requests` is above `1`. Set `1` to force it on even at concurrency
`1`, or `0` to force the serial path. It uses the runtime's typed full-attention
and linear-attention cache states. Full attention can batch different decode
positions through row-offset-aware ragged KV caches, and linear attention can
batch different decode positions through typed recurrent state when cache
shapes are compatible. Runtime status reports same-position and
variable-position batched decode steps.

This is deliberately narrower than arbitrary continuous batching: prefill still
runs as cancellable per-request chunks, and cache rows batch only when their
typed state proves compatibility. Gemma4 full-attention rows remain
same-position because that engine still uses scalar cache offsets. The scheduler
services the earliest decode position first by batching compatible rows there or
advancing one lower-offset row until it can join a compatible batch. The feature
still needs `--max-active-requests` above `1` before requests can overlap, even
when an environment override forces the batching implementation on.

### `MERERUN_LFM2_CONTINUOUS_BATCHING`

Set to `1` to force the LFM2 generator into compatible-row decode batching, or
set to `0` to force serial decode. When unset, `api serve` enables it whenever
`--max-active-requests` is above `1`.
Unlike Gemma4, LFM2 can pack different decode positions: full-attention layers
use ragged typed KV lanes with row-specific RoPE and masks, while short-conv
layers concatenate their fixed-size recurrent windows. The scheduler preserves
earliest-position fairness, compacts finished rows every step, and falls back
to an independent forward if cache types or shapes do not prove compatibility.

### `MERERUN_PARAKEET_ENCODER_EVALUATION_INTERVAL`

Set to `4` to evaluate native MLX Parakeet encoder layers in groups of
four and reduce temporary allocations. The encoder still processes the
entire recording at each layer. A positive number sets the group size.
Zero or a negative value uses the default evaluation schedule. Core ML
uses its own schedule. See the [transcription memory measurements](./runtime/sov-omni-validation.md#isolate-the-peak-during-transcription-and-routing).

## Debug toggles

These toggles are off by default. Use them to troubleshoot deeper runtime paths.

- `MERERUN_FLUX2_DEBUG=1`
- `MERERUN_FLUX2_TIMING=1` prints prompt encoding, per-stage first-step,
  denoising, and decode timings for FLUX.2 Klein runs.
- `MERERUN_FLUX2_STAGED_FIRST_STEP=0|1` overrides the Linux GPU default that
  evaluates the first FLUX.2 Klein denoising step one transformer stage at a
  time and reports stages slower than one second. See the cold CUDA start
  notes in the [Linux quickstart](./linux-quickstart.md).
- `MERERUN_ZIMAGE_DEBUG=1`
- `MERERUN_OCR_DEBUG=1`
- `MERERUN_LORA_DEBUG=1`
- `MERERUN_VIDEO_LTX_DEBUG_DENOISE=1`
- `MERERUN_VIDEO_LTX_DEBUG_SAVE_PREFIX=/tmp/mererun-ltx`
- `MERERUN_VIDEO_LTX_A2VID_STAGE1_NOISE_PATH=/tmp/stage1-noise.npy`
- `MERERUN_VIDEO_LTX_A2VID_STAGE2_NOISE_PATH=/tmp/stage2-noise.npy`

For native LTX 2.3 A2Vid parity work, `MERERUN_VIDEO_LTX_DEBUG_SAVE_PREFIX`
also writes the encoded audio latents, injected noise, Stage-1 output, upscaled
latents, Stage-2 input/output, representative post-LoRA weights, and per-forward
AdaLN/RoPE plus first-block sublayer tensors. Set both
`MERERUN_VIDEO_LTX_A2VID_*_NOISE_PATH` variables to replay `.npy` noise tensors
exported by the pinned upstream MLX pipeline.

## Environment variable validation and status reporting

Every recognized `MERERUN_*` variable is registered in `MereRunEnvironmentRegistry`
(`Sources/MereRunContract/`). At CLI startup, `mere.run` checks active `MERERUN_*`
variables and prints a non-fatal warning on `stderr` when a name looks like a typo of
a registered variable (with the closest match as a suggestion) or when a value does
not match the syntax its reader honors. Names that resemble no registered variable
are left alone, since build, release, and benchmark scripts use their own `MERERUN_*`
settings. Warnings stay off `stdout` and are suppressed under
`--quiet`, `--help`, and `--version`.

Every on/off switch reads its value the same way: `1`, `true`, `yes`, and `on` turn it
on, and `0`, `false`, `no`, and `off` turn it off, ignoring case and surrounding spaces.
Any other value leaves the switch at its default and prints a warning. Variables that
select a mode or a number, such as `MERERUN_Q35_PRISM_FUSION=shared`, keep their own
values, and the warning names them.

When any `MERERUN_*` overrides are set, `mere.run status`, `mere.run status --json`,
and the API server's `/runtime/status` payload report the active overrides and any
validation warnings. `mere.run status` prints its warnings once, in its own output.
Sensitive variables (`MERERUN_API_KEY`, `MERERUN_RELAY_TOKEN`, `MERERUN_CONFIG_VALUE`,
`MERERUN_OPEN_WEBUI_ADMIN_PASSWORD`, and `MERERUN_SECRET_*`) are always reported as
`[redacted]`. `/runtime/status` also redacts path and free-form string values, which
often contain local usernames, and keeps switch and numeric values for tuning
diagnostics.
