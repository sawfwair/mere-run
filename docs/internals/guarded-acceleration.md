# Guarded acceleration audit

This audit separates acceleration paths that preserve model semantics from
paths that change numerical precision, require checkpoint metadata, or only
move work around. A path is not promoted automatically merely because it is
theoretically faster.

## Shippable paths

### Fused small-route quantized MoE decode

`RoutedMoERouting` fuses the gate and up gather-GEMVs with SwiGLU for two
measured decode layouts: Laguna NVFP4 (group 16, 4-bit) and LFM2 affine
(group 64, 8-bit). The input token is read directly for each route, so the
kernel avoids materializing the repeated top-k activation tensor. Laguna XS
on M5 Max then uses its paired-ranked one-row SIMD kernel to combine routed
and shared down projections, the ordered BF16 reduction, fixed routed scale,
and residual add; other layouts keep the native MLX down operations.

Laguna's separate prefill specialization first creates expert-aligned 16-row
tiles, then runs both sorted NVFP4 projections and SwiGLU in one matrix kernel.
Separate gate/up threadgroup tiles halve the projection synchronization
barriers. The sorted down projection reuses that expert-aligned schedule;
route weighting and top-k reduction retain their original arithmetic and
dispatches.

The decode path is enabled by default only when running on an Apple GPU with
BF16/FP16 activations, input width divisible by 512, output width divisible by
8, matching gate/up shapes, and the specified quantization contract. The
prefill path is narrower: macOS 26, M4 Max `applegpu_g16s` or M5 Max
`applegpu_g17s`, BF16, group-16 NVFP4, aligned projection dimensions, and at
least 64 sequence tokens. A failed guard returns to the portable path. The
explicit rollback controls are:

```bash
MERERUN_LAGUNA_FUSED_NVFP4_MOE=0
MERERUN_LAGUNA_FUSED_SORTED_NVFP4_MOE=0
MERERUN_LAGUNA_FUSED_SORTED_NVFP4_DOWN=0
MERERUN_LAGUNA_FAST_SORTED_INVERSE=0
MERERUN_LAGUNA_RANKED_PREFILL_ROUTE_STAGING=0
MERERUN_LAGUNA_FUSED_ROUTED_SHARED_DOWN_RESIDUAL=0
MERERUN_LAGUNA_NATIVE_AFFINE_QKV=0
MERERUN_LAGUNA_NATIVE_AFFINE_QKV_LAYERS=28
MERERUN_LAGUNA_SHARED_ATTENTION_MASKS=0
MERERUN_LAGUNA_PREFILL_ASYNC_LADDER=0
MERERUN_LAGUNA_PREFILL_FUSED_RESIDUAL_RMSNORM=0
MERERUN_LAGUNA_PREFILL_QK_NORM_ROPE=0
MERERUN_LFM2_FUSED_AFFINE8_MOE=0
```

The shared-mask graph and eight-layer evaluation ladder are architecture-
independent defaults. The exact residual/RMSNorm and QK-norm/RoPE fusions are
M5 Max defaults and remain explicit opt-ins on M4 Max. Final-position slicing
before the output norm and language-model head avoids projecting prompt rows
that generation does not consume.

The M5 Max default also prepares a decode-only group-32 affine INT8 Q/K/V side
layout for the first 28 Laguna XS layers. It leaves checkpoint parameters,
prefill, multi-token verification, and batched decode on their original BF16
paths. This changes projection precision, so it is promoted only on the exact
28-layer slice that passed paired M5 public, hidden, semantic, and token gates;
other Apple GPU generations require an explicit opt-in. The XS layer pattern
retains a bounded 598.5 MiB for that side layout. Preparation is idempotent,
and repeated one-token calls do not retain per-token MLX buffers.

On an AC-powered M4 Max with 128 GB unified memory and no thermal warning, the
official Laguna target's resident eight-token decode median moved from about
0.319 seconds (25.1 tok/s) to 0.252 seconds (31.8 tok/s), about 21% faster,
while retaining output fingerprint `6fe878c90faf26e8`. Its DFlash row improved
from about 0.097 to 0.092 seconds. The managed LFM2 checkpoint produced
byte-identical greedy output; warmed 128-token release runs measured
184.74-185.16 tok/s portable versus 188.27-189.54 tok/s fused. A 512-token
control averaged about 185.2 versus 187.6 tok/s.

On the official 1,183-token Laguna fixture, the prefill specialization
reproduced 515 and 505 tok/s warm target medians in separate complete release
runs, versus about 430 tok/s before this kernel. Target and DFlash rows retained
the exact `842e1f47e005b09c` fingerprint. Background display/GPU contention
produced slower outliers, so these are controlled-run medians rather than a
claim of continuous physical saturation.

On the Laguna XS checkpoint, shared masks plus the evaluation ladder improved
clean local prompt prefills by about 7-9%. Enabling the expert-aligned down
projection on top produced 2.8-5.4% on two resolved prompts; a tiny third case
was below timing resolution and varied by -1.8%. Decode time was flat and all
three generated outputs were byte-identical. These M4 Max measurements are
directional for the M5 defaults and do not substitute for a paired target-
hardware run.

The generic-tail NVFP4/GELU experiment on Gemma 4 26B-A4B NVFP4, custom counting sort,
fused down projection plus weighted reduction, schedule packing, alternate
route/output tiles, and full fused-MoE kernel were removed after neutral or
regressive real-checkpoint measurements. These results establish a measured
runtime/checkpoint win, not a claim that shader ALUs or unified-memory
bandwidth are at their physical limit.

### Laguna XS 2.1 portability matrix

The ranked Laguna XS work contains both reusable execution ideas and kernels
whose correctness depends on that checkpoint's exact shapes. Promotion across
the catalog follows the portability matrix; sharing an operator name is not enough.

This work originated in the public [MLX Fast Laguna XS 2.1
challenge](https://mlx.fast/). Submission
[`493f1ee1-38d8-4152-86a4-d8489d082727`](https://github.com/Layr-Labs/mlxfast-challenge/commit/612df0387708114f6cc625dbdad270f7ea9d68b3)
was promoted on July 30, 2026 with score `1.8435177465`, decode
`7.089954 ms/token`, and prefill `0.240295 ms/token`, taking first place at
the time of promotion under the official paired M5 Max validation. The
production port retains only mechanisms compatible with `mere.run`'s broader
sampling, serving, capture, and concurrency contracts.

| Ranked mechanism | Production status | Portability boundary |
| --- | --- | --- |
| Last-position terminal prefill | Shipped for guarded Laguna XS M5 execution | The graph idea can apply to decoder-only models whose caller consumes only the final logit row. Each engine must separately preserve every K/V row, cache offset, batch behavior, multimodal inputs, speculative/DFlash captures, and requested hidden states. |
| Exact `[Q; gate]` and `[K; V]` projection banks | Shipped for the terminal Laguna XS BF16 layer | Combining independent output rows is generally valid for bias-free projections, but the existing side banks require Laguna's 2,048-wide input, per-head gate, 128 head dimension, eight K/V heads, and 48/64 query-head layouts. Other engines need their own retained-memory and kernel-selection measurements. |
| Retained affine INT8 Q/K/V side layout | Shipped for the officially validated first 28 XS decode layers on M5 Max | This changes projection precision and retains about 598.5 MiB. It is not an automatic catalog-wide optimization. Each additional checkpoint, layer mask, and hardware generation needs token and behavior gates, quality evidence, bounded-memory proof, and paired timing. |
| Fused routed/shared down projection and residual | Shipped only behind exact XS shape, dtype, quantization, scaling, and M5-default guards | The implementation assumes hidden width 2,048, expert intermediate width 512, top-8 routing, group-16 NVFP4, 256 experts, fixed 2.5 scaling, and the existing BF16 reduction order. Other MoE models need model-specific kernels rather than relaxed guards. |
| Fused NVFP4 gate/up plus SwiGLU | Shipped for guarded Laguna layouts; LFM2 has a separate affine-8 implementation | The reusable idea is avoiding repeated routed activations. Quantization codes, scales, group size, tile geometry, activation dtype, and output alignment remain engine-specific. |
| Sorted expert routing, fast inverse scatter, and expert-aligned prefill tiles | Shipped for Laguna with portable fallbacks | The ordering/locality idea is reusable across MoE runtimes. It must be benchmarked per route count and expert geometry; short verification and concurrent decode can lose more to sorting than they gain from locality. |
| Shared masks, bounded asynchronous evaluation, residual/RMSNorm, and QK-norm/RoPE fusion | Shipped within Laguna under independent controls | These are the broadest graph-level candidates. A cross-engine port still must preserve mask semantics, RoPE offsets, materialization/cast boundaries, capture behavior, and the engine's own scheduling break-even point. |
| Retained base-weight layouts with runtime adapters | Laguna invalidates native affine QKV and terminal projection banks when a text LoRA loads | This lifecycle rule applies across model families: any cached, fused, packed, or requantized weight representation must be rebuilt from the wrapped module or discarded when an adapter replaces its source projection. Gemma's fused projection cache already keys reuse to source-module identity; additional retained layouts need an equivalent contract before adapter support ships. |
| Challenge expert-gather threadgroup expansion | Not transplanted literally | Production Laguna already assigns actual sorted expert tiles independently. The ranked change lived in the challenge's pinned MLX/vendor path; this repository does not modify vendored runtime code merely to copy its launch constant. |
| Certified/approximate lm-head pruning and packing | Deliberately excluded | The challenge only had to preserve the greedy winner. `mere.run` exposes temperature, top-k, min-p, structured output, and DFlash paths that consume the logit distribution. Approximating non-winning logits would change public sampling semantics. |

An additional rollout is allowed only after the same revision, prompt corpus,
seed, and token budget pass the portable fallback and candidate paths with:

1. exact intermediate parity where the transformation claims arithmetic
   identity, or an explicitly bounded and quality-gated numerical contract;
2. greedy token and sampled-distribution/quality evaluation;
3. cache, batch, capture, multimodal, speculation, and server-concurrency tests;
4. idempotent preparation plus no per-forward retained-memory growth;
5. release-mode, thermally controlled prefill/decode/TTFT measurements on the
   target hardware; and
6. the repository's complete `./scripts/check.sh` gate and rollback control.

This is why the catalog addition makes Laguna XS selectable without enabling
its M5-ranked paths on unrelated models or hardware. Catalog support and
acceleration promotion are separate decisions.

### Shared autoregressive pipeline saturation

The shared decode loop confirms the first sampled token before opening its
deeper steady-state pipeline, then queues the next dependent model forward
before the host confirms the preceding token. The final token-budget boundary
samples without scheduling an unused forward. This keeps immediate EOS and
short budgets bounded without draining the GPU queue between ordinary tokens.

A matched release-mode gate on July 11, 2026, used the managed
`LiquidAI/LFM2.5-8B-A1B-MLX-8bit@984aa3f` checkpoint, a fixed prompt, greedy
sampling, and 96 output tokens on an M4 Max with 128 GB unified memory. The
three-run median was 63.25 decode tokens/s versus 62.47 for the pre-change
baseline (+1.2%). Peak physical footprint was 9.61 GB versus 9.79 GB (-1.8%),
and generated output was identical.

### Broader resident KV compression

`RuntimeKVCacheMode.affine8` selects groupwise affine 8-bit attention K/V for
Gemma4, Qwen-family full-attention layers, and LFM2 full-attention layers. Gemma
uses its existing model-specific quantized cache path. Qwen hybrid
linear-attention state and LFM2 convolution state keep their native
representations.

The generic Qwen/LFM2 cache supports prefix-cache forks, same-offset decode
batching, and row splitting. It dequantizes for attention because those engines
do not have a packed KV-attention kernel. Consequently affine 8-bit is an
explicit memory/quality control relative to full-precision KV, not an automatic
speed policy. Structural tests compare materialized packed bytes with BF16 and
numerical tests bound the 8-bit round-trip error.

For the generic Qwen/LFM2 cache, BF16 K/V with group size 64 versus packed
weights plus affine scales and biases yields 53.125% of the full-precision
resident bytes at equal allocation capacity: a 46.875% persistent-cache
reduction. Temporary dequantized attention inputs are not counted as resident
cache savings. This ratio does not apply to `text-chat-gemma4-26b-a4b-nvfp4`: its
engine default is already a smaller 4-bit TurboQuant cache, so forcing affine
8-bit can increase KV residency.

```bash
swift run mere.run model runtime set text-chat-qwen36-35b-a3b-optiq-4bit \
  --kv-cache-mode affine8
```

Use `default` for the selected engine/model/server baseline; it does not promise
native full precision.

Real-checkpoint gate (2026-07-11, M4 Max 128 GB,
`LiquidAI/LFM2.5-8B-A1B-MLX-8bit@984aa3f`): after one warmup per mode, a
450-token prompt plus 24 greedy decode tokens was byte-identical. Default versus
affine-8 measured 0.629-0.692s versus 0.644-0.698s prefill and 0.369-0.397s
versus 0.407-0.457s decode across two gated post-warmup debug runs. This
supports the memory-control positioning, not a speed default: prefill was
effectively neutral and affine-8 decode was 10-15% slower on this short-context
case.

The same gate passed on
`mlx-community/Qwen3.6-35B-A3B-OptiQ-4bit@63d5206`: 477 prompt tokens and 24
greedy tokens were byte-identical after per-mode warmups. Across two runs,
default versus affine-8 measured 0.383s versus 0.339-0.346s prefill and
0.898-0.918s versus 0.956-0.978s decode. That mixed result likewise argues for
an explicit memory mode: prefill improved 10-12% while decode was 6-7% slower.

### GLM-4.7-Flash compressed MLA

The native GLM-4.7-Flash attention path produces a shared KV latent, but the baseline
expands that latent into per-head keys and values before caching it. The guarded
path absorbs the key projection into queries and applies the value projection
after latent attention, retaining only the shared latent and decoupled RoPE key.

For representative dimensions (32 heads, rank 512, 128 no-PE dimensions, 64
RoPE dimensions, and 128 value dimensions), resident elements per token per
layer fall from 10,240 to 1,088, a 9.4-times structural reduction. Weight absorption
reassociates floating-point operations and keeps dequantized projection weights
resident, so the default remains off pending a real-checkpoint quality corpus.

```bash
# Force a comparison run.
MERERUN_PSI_COMPRESSED_MLA=1 swift run mere.run text chat \
  --model text-chat-glm-4.7-flash --temperature 0 --prompt "..."

# Explicit adaptive mode; still operator-selected.
MERERUN_PSI_COMPRESSED_MLA=auto \
MERERUN_PSI_COMPRESSED_MLA_MIN_PROMPT_TOKENS=2048 \
  swift run mere.run text chat --model text-chat-glm-4.7-flash --prompt "..."
```

### GLM-4.7-Flash sparse-MoE dispatch

The GLM-4.7-Flash expert loader starts with packed placeholder tensors instead of
constructing enormous dense random expert tensors that are immediately
replaced by quantized checkpoint arrays. Long routed batches sort expert rows
before gather matmul. `MERERUN_PSI_FUSED_MOE=1` additionally stacks gate/up
expert rows so each block issues one gather matmul instead of two. Stacking is
numerically equivalent for per-row affine quantization, but retains a second
gate/up weight copy, so it is opt-in until a real checkpoint shows a worthwhile
end-to-end gain.

### Qwen3.8 runtime applicability review

The relevant Qwen3.8 runtime techniques were reviewed against the native Swift
implementation:

| Technique | `mere.run` disposition |
| --- | --- |
| Structural streamed XML tool parsing | Adopted with bounded reparsing and adversarial literal-tag tests. |
| Native Qwen3.8 reasoning effort | Adopted as `low`, `medium`, and `xhigh`, with explicit Pi aliases. |
| GDN target-verification prework | Ported to a macOS BF16 Metal kernel, explicitly marked by the verifier and bit-exact at sequence widths 3, 4, 5, 7, and 9. |
| 4096-token Qwen hybrid prefill floor | Not auto-promoted. Qwen3.8 retains 1024 and shrinks to 512 under low live headroom or contention; a configured wider value remains a pressure-capped upper bound. |
| MTP versus batching admission | Adopted: MTP is selected only without an admitted peer; contended requests remain batchable. |
| Conv3d vision weight conversion | Already present for both MLX and PyTorch layouts. |
| Embedded and mounted MTP weights | Already present for official `mtp.*` shards and the managed `mtp/model.safetensors` component. |
| One-block scaled dot-product attention | Already present through one `MLXFast.scaledDotProductAttention` call per full-attention layer. |
| Private ANE/GPU hybrid prefill | Research only. It depends on a private fixed-shape ANE runtime and a separate native extension, so production `mere.run` does not depend on or advertise it. |

The ANE path may be reconsidered only with a public supported runtime contract,
fixed-shape parity, failure fallback, and matched end-to-end measurements. Its
existence upstream is not production evidence here.

The fused GDN prework has an opt-in, post-warmup GPU microbenchmark:

```bash
MERERUN_TEST_MLX_DEVICE=gpu \
MERERUN_TEST_Q35_GDN_BENCHMARK=1 \
  swift test --filter Q35ConfigDecodingTests/testQ35GDNVerifyPreworkBenchmarkWhenEnabled
```

On an M4 Max, 50 iterations per width measured 0.4106 ms composed versus
0.2406 ms fused at width 4 (1.706x), and 0.3954 ms versus 0.2221 ms at width 9
(1.780x). The separate GPU parity gate remained bit-exact at every claimed
width.

The installed Qwen3.8 BF16 long-context safety gate did not justify the wider
default. With MTP disabled, the deterministic 6,463-token / one-output-token
baseline at a 1,024-token chunk completed with `load=0.60s`,
`prefill=551.41s`, and `time=552.25s`, returning `READY`. The matched 4,096
attempt reached the final prefill checkpoint but destabilized an already busy
host before returning a stats line. That attempt is a failed safety gate, not a
performance result; no speedup is claimed. A clean post-reboot rerun is required
before any automatic wide-chunk promotion.

## Already covered

- Gemma4 12B uses a managed verifier-compatible MTP assistant and falls back to
  exact prompt-lookup speculation for repetitive greedy generation.
- Qwen3.6 35B-A3B OptiQ 4-bit consumes its checkpoint MTP head only past the measured
  long-context break-even threshold.
- FLUX.2 Klein, HiDream O1, Z-Image Turbo, ACE-Step Turbo, Woosh DFlow, and LTX
  select distilled schedules from checkpoint or manifest variants. Base
  checkpoints retain their base schedules.

## Not honestly promotable

| Candidate | Blocker |
| --- | --- |
| Activation quantization | MLX exposes quantized weight matmul, not a native activation-quantized attention/MoE contract. Quantize-then-dequantize would add kernels and quality loss without reducing the following operation. |
| MTP on every text model | Speculation requires a compatible draft head/model and verifier integration. Model metadata such as a next-token-layer count is not sufficient; unrecognized draft weights are not silently loaded. |
| Distilled steps on base diffusion checkpoints | Step distillation is checkpoint training, not a scheduler shortcut. Applying four-step schedules to base weights is a quality regression. |
| Compressed MLA outside GLM-4.7-Flash | Qwen and Gemma use GQA/hybrid attention rather than an MLA latent. The DeepSeek V4 Flash managed lane is an external native binary, so its internal cache cannot be changed in this Swift runtime. |
| Automatic GLM-4.7-Flash MLA/fused-MoE | Structural and algebraic tests pass, but no public GLM-4.7-Flash checkpoint is managed for repeatable output-quality and throughput comparisons. Both controls remain explicit. |

## Promotion gate

Run greedy output parity and sampled distribution/quality evaluation on the
same model revision, prompt corpus, seed, and token budget. Report resident
memory, prefill tokens/s, decode tokens/s, and time to first token in release
mode. A structural reduction alone is not evidence of an end-to-end speedup.

Focused structural and numerical checks:

```bash
swift test --filter 'AffineQuantizedKVCacheTests|GLM47AccelerationTests'
```

When the managed LFM2 checkpoint is installed, run the gated real-checkpoint
greedy parity comparison on a GPU device:

```bash
MERERUN_TEST_GUARDED_ACCELERATION_CHECKPOINTS=1 \
MERERUN_TEST_MLX_DEVICE=gpu \
  swift test --filter GuardedAccelerationCheckpointTests
```
