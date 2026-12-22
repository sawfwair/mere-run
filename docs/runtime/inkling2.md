# Native Inkling 2

`mere.run` runs text and image chat with Inkling 2 Mini and Small through
Swift/MLX. The native runtime reads the original mixed NVFP4/MXFP8
checkpoints. Mini Base continues raw prompts. The chat checkpoints also
support reasoning and tool calls.

| Model | Managed ID | Parameters | Checkpoint disk space |
| --- | --- | --- | --- |
| Mini Speed (default) | `vision-chat-inkling-2-mini` | 26.4B total, 5.4B effective active per token | About 18.4 GB |
| Mini Base | `vision-chat-inkling-2-mini-base` | 26.4B total, 5.4B effective active per token | About 19.6 GB |
| Mini Official | `vision-chat-inkling-2-mini-official` | 26.4B total, 5.4B effective active per token | About 20 GB |
| Mini Q8 Head | `vision-chat-inkling-2-mini-q8-head` | 26.4B total, 5.4B effective active per token | About 19.8 GB |
| Small | `vision-chat-inkling-2-small` | 594B total, 17B active per token | About 394 GB |

On macOS, Mini keeps its packed experts resident on Metal when the checkpoint
fits within three quarters of unified memory. Small uses a reference path
that streams selected experts from disk. Mini also uses that path on other
devices, on smaller memory configurations, or when launched with
`MERERUN_INKLING2_PACKED_EXPERTS=0`.

## Complete a prompt with Mini Base

[Inkling 2 Mini Base](https://thinkingmachines.ai/news/inkling-2-mini-base/)
predicts what comes next. Give it a passage to continue. A question may
produce another question. The checkpoint has no assistant or safety
post-training.

```bash
mere.run model pull vision-chat-inkling-2-mini-base
mere.run text chat --model vision-chat-inkling-2-mini-base \
  --prompt "The first sign of spring was" --max-tokens 64 --seed 42
```

The CLI sends the prompt verbatim. With `--image ./photo.png`, the image
precedes the text. You can also pass the original checkpoint directory to
`--model`. The native decoder uses the checkpoint's end-of-text token,
preserves whitespace in the continuation and applies no chat template.
Prompt and output share 8,192 tokens by default, up to 524,288 with
`--context-size`. Temperature and top-p both default to 1.

For the local API, start `mere.run api serve --engine text-chat-inkling2 --model vision-chat-inkling-2-mini-base`.
Send one user message to `/v1/chat/completions`. Its content supplies the
raw prompt. Base accepts no system message, conversation history, reasoning
controls, tools or chat LoRA adapters. It uses standard autoregressive decoding
without a DSpark draft. The chat controls and training examples below apply
to the post-trained checkpoints.

`POST /v1/completions` takes the prompt as a plain string and returns up to
eight sibling continuations decoded as one batch, with streamed per-token
alternatives and entropy. It adds natural and fork stop modes, a loop pass
count for new tokens, and each earlier pass's view of every token. See
[Raw text completions](api-server.md#raw-text-completions).

### Write with Mini Base in macOS Studio

[The next word](https://mere.run/showcase/#next-word) shows how
two words change the ending of a story. Compare the recorded choices in your
browser or download the [Studio draft](https://mere.run/showcase/annual/last-wash-studio.zip).
The draft includes all 12 endings. To open it in Write, follow the instructions
in the archive. Keep the original filename so Studio can find the draft.

Studio's **Write** page is a branching writer for Mini Base. Type an opening
and press ⌘↩ to generate several continuations. They appear side by
side under the draft. Use ← and → to compare them, ↓ to continue from one,
and ↑ to step back. If you edit a passage that has continuations, Studio
adds a branch and keeps the original.

Click any generated word to see the words the model almost chose and branch
from one of them. **Odds** tints words by how unlikely they were. With
**Record each pass** on, **Loops** tints words where an earlier loop pass
preferred a different word, and the inspector compares each pass's top
choices for the clicked word. Drafts are JSON files in
`~/Library/Application Support/MereRun/Writing`, and the page exports the
current path as Markdown. The page sends requests to the local server, which
it can start; the server loads Mini Base on the first request.

## Install and chat

Pull the default Speed checkpoint before starting chat. Its single snapshot
includes affine 8-bit attention and output projections, the original packed
experts and vision weights, and the DSpark draft assets. [Inkling 2 Mini Speed checkpoint](https://huggingface.co/Sawfwair/Inkling-2-Mini-Speed)

```bash
mere.run model pull vision-chat-inkling-2-mini
mere.run text chat --model vision-chat-inkling-2-mini \
  --prompt "Explain block attention residuals." \
  --reasoning-effort 0.2 --max-tokens 512
```

To describe an image, add `--image ./diagram.png`. If you installed Mini before
the default changed, run `mere.run model pull vision-chat-inkling-2-mini` to
install Speed. To keep using the original checkpoint, pull
`vision-chat-inkling-2-mini-official` or pass an existing checkpoint directory
to `--model`.

The runtime reads the checkpoint's SafeTensors index and recognizes
`model_type` values `inkling2_loop` for fixed-pass Mini and `inkling2` for
Small, including the original Small MXFP8 checkpoint.

### Mini with a prepacked Q8 output head

The managed `vision-chat-inkling-2-mini-q8-head` checkpoint keeps the original
expert and vision weights and adds an MLX affine 8-bit output head. Pull it
from the public Sawfwair repository. [Inkling 2 Mini Q8 Head checkpoint](https://huggingface.co/Sawfwair/Inkling-2-Mini-Q8-Head)

```bash
mere.run model pull vision-chat-inkling-2-mini-q8-head
mere.run text chat --model vision-chat-inkling-2-mini-q8-head \
  --prompt "Explain why the Moon changes phases." --stats
```

The same snapshot contains the tokenizer, image processor, chat template,
and DSpark weights.

The target and draft use the same packed output head. Precomputed DSpark
projections let the draft load directly from the snapshot. The original Mini
checkpoint continues to use its BF16 output head for target verification.

## Speculative decoding on Mini

Mini defaults to temperature `1` with unrestricted sampling. For text and
image chat on Metal, Mini uses DSpark by default when the packed experts are
resident, the draft weights are installed, and the request uses unrestricted
sampling. Speed uses three proposals per round. The other Mini checkpoints use
adaptive depth. With the original checkpoint, DSpark uses 8-bit
copies of the draft vocabulary projections and the target verifies with its
BF16 head.

```bash
mere.run text chat --model vision-chat-inkling-2-mini \
  --prompt "Explain why the Moon looks different throughout the month." \
  --max-tokens 256 --stats
```

Set `MERERUN_INKLING2_DSPARK=0` to disable drafting. Set it to `1` to
enable drafting for eligible requests with greedy or filtered sampling,
or when Mini uses the reference path.

Adaptive DSpark starts with three proposals per round and adjusts the depth
using the accepted prefixes from recent rounds. With resident Metal experts,
it can also propose up to 16 tokens at a time from repeated sequences in
the generated text. The target verifies these proposals using the request's
sampling settings. The `inkling_dspark` stats line reports
proposed and accepted tokens and how many rounds ran at each depth. To keep
the depth fixed, set `MERERUN_INKLING2_DSPARK_TOKENS` to a value from 1 to 7.
DSpark requires default penalties and requests without custom stop sequences
or logprob capture. Batched verification can change greedy tokens because
floating-point rounding differs from single-token decode. Sampled runs can
produce different output with the same seed because speculation consumes a
different sequence of random draws.

Mini's managed download includes `mtp.safetensors`. Older checkpoints without
this file use standard decoding. To enable drafting for an older checkpoint,
add the draft weights to its directory. [Official Mini draft weights](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/ed40e7da625f594fc9c4990f5f66be24873c22d7/mtp.safetensors)

For eligible text and image requests, Speed uses a compiled verifier for
contexts up to 131,072 tokens on M5 Max with 128 GiB of unified memory and up
to 16,384 tokens on other hosts. The limit includes the prompt and the
generation budget. Set `MERERUN_INKLING2_LONG_DSPARK` to `0`, `1`, or
`131072` to select a limit of 16,384, 49,152, or 131,072 tokens. Requests
beyond the active limit use the dynamic verifier.

### Try experimental LoopCD guidance

Set `MERERUN_INKLING2_LOOPCD_STRENGTH=0.25` when you start `mere.run text chat`
or `mere.run api serve` with Inkling 2 Mini. LoopCD-Hidden uses the first core
pass as a reference to extrapolate the final core residual state before the
coda. Mini runs all three core passes. Guidance can change the model's answers
and how many DSpark proposals it accepts. Leave the variable unset or set it
to `0` to use standard decoding. [LoopCD paper](https://arxiv.org/abs/2610.02185)

## Serve the local API

```bash
mere.run api serve --engine text-chat-inkling2 \
  --model vision-chat-inkling-2-mini
```

The API accepts text, local image files, base64 image data, tool declarations,
stop sequences, seeds, and sampling penalties. The runtime doesn't fetch remote
image URLs. Channel parsing separates reasoning, visible text, and validated
tool calls. Output is buffered until channel parsing finishes.

## Use Mini with Pi

On an Apple Silicon Mac with at least 32 GB of unified memory, start Pi with
the managed Mini checkpoint.

```bash
mere.run agent start --model vision-chat-inkling-2-mini
```

The launcher starts the local API server and configures Pi for text, images,
and tool calls. Pass `--no-bootstrap` to use an existing checkpoint and Pi
installation.

## Runtime behavior

Chat uses an 8,192-token context by default. Prompt and output share the limit.
Oversized prompts fail without truncating history. The maximum
`--context-size` is 524,288 for Mini Base and 1,048,576 for the chat checkpoints.
Global attention cache and attention workspace grow with context. The
catalog lists an estimated 32 GB minimum for both checkpoints and recommends
64 GB for Small. Full-checkpoint memory fit remains unmeasured.

`--reasoning-effort` accepts values from zero through 0.99. The default is 0.9.
The released template supplies the effort message and intentionally appends
no assistant generation prefix. Display controls determine whether reasoning
appears in terminal output.

Images keep their original dimensions. The processor composites transparency
over an eight-pixel checkerboard, pads to 40-pixel token boundaries, and
normalizes pixels. The vision tower encodes 20-pixel native patches and merges
each two-by-two group into one language token.

The decoder uses BF16 attention caches, learned sinks, clipped query and key
heads, relative-position bias, static and dynamic short convolutions, and
attention over residual blocks. Experts use corrected sigmoid routing, eight
selected experts, interleaved gate/up weights, and separate activation softcaps.
Mini runs the middle 12 layers three times with shared weights. Each pass
keeps its own attention and short convolution state. Learned controllers
inject messages from the previous pass into the query, key, value, and expert
inputs. On Metal, Mini batches the query, key, and value controller
projections and fuses controller gating with input normalization. Small runs
its 48 layers once.

The Metal path gathers selected NVFP4/MXFP8 experts directly from their packed
weights. It submits the decoder and its cache updates together and fuses short
convolution taps into one kernel. It also combines projections that read the
same query input. Single-token decode fuses query, key, value, and relative
head normalization, and uses fused kernels for attention over up to 1,024
cached keys per layer and for depth residuals. The Metal path also fuses
top-eight expert routing and combines scaling with the activation and
weighted reduction around the expert matmuls. The reference path dequantizes
one selected expert at a time.
Both use BF16 activations and FP32 routing and accumulation.
On M5 Max, packed Mini Base processes prompts of at least 256 tokens in
chunks of up to 1,024 tokens. MLX groups routes by expert so more tokens
share the same weight reads. Both sliding-window and global attention use
tiles for chunks of at least 256 tokens. Global attention also uses tiles
for smaller chunks above eight tokens once the history exceeds 8,192 keys.
Mini Base skips the vocabulary projection on intermediate chunks.
Set `MERERUN_INKLING2_NAX_LOCAL_PREFILL=0` to disable sliding-window tiling
or `MERERUN_INKLING2_NAX_PREFILL=0` to disable both.

Mini chat uses 256-token chunks for prompts from 1,025 through 131,072
tokens on M5 Max. For benchmarks, `MERERUN_INKLING2_PREFILL_CHUNK` accepts
8 through 512 tokens, or up to 1,024 for tiled Mini Base. Chunk size and
kernel rounding can change sampled tokens.

On M5 Max, packed Mini Base also uses Metal matrix operations for expert
projections on chunks of at least 256 tokens. Each layer groups sorted
routes into tiles and reuses that grouping for the gate, up and down
projections. The kernel unpacks NVFP4 or MXFP8 weights a block at a time
and accumulates in FP32. Set `MERERUN_INKLING2_NAX_EXPERT_PREFILL=0` to
use MLX's sorted gather for these projections. This switch leaves attention,
short chunks and single-token generation unchanged.

During packed Mini Base inference, the runtime limits unused MLX buffers
to 4 GiB or the previous limit if lower. Active weights and KV tensors
are separate. The last session restores the earlier allocator limit.

For repeated prompts in one long-lived generator, enable
`MERERUN_INKLING2_PREFIX_KV_CACHE=1`. Mini Base keeps the final next-token
scores alongside the prompt KV state. An exact match can sample again
without running the prompt through the model. An extension reuses only
the matching KV state and processes the new tokens. The cache holds up
to four entries and can increase memory use for long prompts. A fresh
CLI process starts with an empty cache.

Set `MERERUN_INKLING2_NAX_PREFILL=1` to try tiled global attention during
Inkling 2 Mini Speed prefill on M5 Max. This experimental path computes the
relative bias and causal mask inside the Metal kernel.
With global NAX enabled, set `MERERUN_INKLING2_NAX_LOCAL_PREFILL=1` to try
the same kernel on sliding-window layers.
Constrained JSON output, quantized attention caches, audio, and video are unavailable.

A sampled request with tools resamples a reply that has neither text nor a
tool call, up to twice. Inkling 2 sometimes ends its turn right after its
reasoning, which an agent would read as the end of its task. Set
`MERERUN_INKLING2_EMPTY_REPLY_RETRIES` from 0 through 5 to change the count.

## Fine-tune Inkling 2 Mini

Train an output-head LoRA from a chat JSONL file. Each record lists its sources, starts with a system message, and ends with the
assistant reply to learn. The trainer uses Mini’s chat template and scores
the final assistant turn, including its end-of-sampling token.

```json
{"sources":["project-handbook"],"messages":[{"role":"system","content":"Answer project questions."},{"role":"user","content":"What is the project codename?"},{"role":"assistant","content":"Juniper."}]}
```

```bash
mere.run text train-lora --model vision-chat-inkling-2-mini \
  --data train.jsonl --output mini.safetensors --training-steps 100

mere.run text chat --model vision-chat-inkling-2-mini \
  --lora mini.safetensors --prompt "What is the project codename?"
```

The Speed, Official, and Q8-Head Mini checkpoints support text-only training
with the `unembed` target. The decoder and experts stay frozen. Use the same
base checkpoint for chat. Adapter requests use ordinary autoregressive decoding.

## Validation and provenance

`Inkling2RuntimeTests` compares the decoder and vision tower against independent
FP64 NumPy fixtures. The decoder checks one-shot, token-by-token, and chunked
execution across convolution, residual-block, and sliding-window boundaries.
Tests also cover Mini's cross-pass messages, packed formats, image padding
and transparency, indexed expert reads, and the 1,244 Mini and 1,770 Small
checkpoint tensor headers.

Metal tests compare packed gathers, short convolution, head normalization,
grouped decode attention, depth residuals, expert routing, and expert
activation and reduction against the reference arithmetic.
Core and CLI tests cover model identification, native serving selection,
the released chat template, tool-call filtering, and local paths with mixed
case. Short text and image prompts have been smoke-tested with the original
Mini and Mini Base checkpoints on an Apple M5 Max. For Mini Base, the CLI and
local API produced identical greedy continuations for text and image prompts.
With the same question and two 512×512 photos, the model identified the camera
top as gold in one image and blue in the other.

To run the Metal tests with the same FP32 reference precision as the repository
checks, use

```bash
MLX_ENABLE_TF32=0 MERERUN_TEST_MLX_DEVICE=gpu swift test \
  --filter 'Inkling2RuntimeTests|Inkling2MiniBaseTests|Inkling2CommandTests'
```

### Reproduce the Mini Base checks

Point the tests at an installed checkpoint. These checks never pull weights.
The long test places a fact at the beginning of the prompt, leaves two tokens
for the answer and requests three to exercise the context limit. Select
8,192, 32,768, 131,072, 262,144 or 524,288 tokens. Longer runs can take
considerable time and memory.

```bash
export MERERUN_TEST_INKLING2_BASE_CHECKPOINT="$HOME/Library/Application Support/MereRun/models/vision-chat-inkling-2-mini-base"
export MERERUN_TEST_MLX_DEVICE=gpu
MERERUN_TEST_INKLING2_BASE_CONTEXT=8192 swift test --filter Inkling2BaseCheckpointTests
```

For an independent reference, use Transformers 5.26.0, PyTorch 2.15.0,
torchvision and Pillow on a machine with enough memory for about 53 GB of
BF16 weights plus temporary buffers. The Python script reads the installed
checkpoint on CPU. The Metal test uses the same input IDs and normalized
image patches. It checks the top token, root-mean-square error and KL
divergence across all 200,058 vocabulary entries on three text and two image
prompts. The longer lighthouse text exercises packed expert prefill. Regenerate
older reference directories to include it. The native runtime itself has no
Python dependency.

```bash
export MERERUN_TEST_INKLING2_BASE_REFERENCE="$(mktemp -d)"
HF_DEACTIVATE_ASYNC_LOAD=1 python3 scripts/inkling2-base-reference.py \
  "$MERERUN_TEST_INKLING2_BASE_CHECKPOINT" "$MERERUN_TEST_INKLING2_BASE_REFERENCE"
swift test --filter Inkling2BaseReferenceTests
```

The [model source list](../model-sources.md#inkling-2) records the pinned
Apache-2.0 checkpoints. The architecture follows the Transformers
[Small implementation](https://github.com/huggingface/transformers/tree/main/src/transformers/models/inkling2)
and the [Mini implementation](https://github.com/huggingface/transformers/pull/51050).
