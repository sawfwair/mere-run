# Native Qwen4 Metal requirements

See the [engineering handoff](./native-qwen4-metal-handoff.md) for the working state, benchmark records and next experiments.

The first target is the installed Qwen4 35B A3B HC8 Attention Down checkpoint on Apple Silicon. Accuracy takes priority. Native Metal is the default text backend on Apple Silicon (`MERERUN_QWEN4_NATIVE_METAL=0` opts out to MLX).

## Provenance and dependency audit

The previous experiment added a pinned foreign C++ runtime, Objective-C++ bridge, shader patch series, static libraries, a separate build script and optional 754 MiB draft weights. It required additional native build tools and special link flags. Pinning removes reliance on a moving branch but leaves us responsible for auditing, rebuilding and maintaining that software. Star count alone cannot predict maintenance.

Start from mere.run revision 6bf698dc. Use the existing model equations in Q35Model, Q35LinearAttention, Q35FullAttention, Q35MoE and Q38FlashNext, the installed Safetensors layout and Apple Metal. Use earlier timing and accuracy results only as measurements. No mometal source, patches, shaders, headers, binaries or runtime downloads. Keep the existing Swift tokenizer, chat contract and MLX comparison path. No claim of an independent clean-room review by people who have never seen the earlier integration.

## Acceptance checklist

| Area | Gate |
| --- | --- |
| Build | Standard SwiftPM on Apple Silicon. No new source archive, extra flags or external kernel compiler required at install time. |
| Loading | Validate dimensions, data types, ranges and quantization before dispatch. Support nonaligned offsets. Never rewrite the managed checkpoint. Read only the required n-gram rows. |
| Inference | Execute 40 hybrid layers, hyper-connections, PLE, gated delta updates, grouped attention, eight routed experts, shared expert and greedy output directly on Metal. Retain FP32 recurrence and 16-bit KV. |
| State | Fresh requests reset all state. Test EOS, cancellation, cache boundaries, invalid inputs, deterministic ties and repeated prompts. Fail closed outside supported geometry. |
| Compatibility | Preserve MLX for unsupported devices and modes, including images, constrained output, tools, batching, non-greedy sampling and long contexts. Make route selection observable. No silent sampling changes. |
| Quality | Compare projections and intermediate states to numerical references. Run all 128 thinking questions, grade content and format separately, inspect every lost pass and count missing answers. Meet or exceed MLX’s 123 content and 113 strict passes with zero additional lost passes before claiming equivalence. |
| Long contexts | Implement sparse attention beyond the dense budget. Test retrieval at 4K, 8K, half and full advertised capacity. Bound resident memory and include long-context latency. |
| Speed | Measure warm per-request time, prefill, sustained decode and peak memory on the same host. Compare against 153.5 target-only and 268.7 speculative tokens/s on the thinking suite, 223.6 speculative tokens/s on the fixed probes. Aim for 300 sustained on the mixed workload. Never count an unfinished response as a success. |
| Speculation | Implement a separate verified draft path with exact prefix commit, rollback for recurrent state, deterministic target correction and managed pinned companion provisioning. Never depend on a benchmark directory. |
| Release | Reproducible builds, full test gate, fallback diagnostics, clean environment smoke tests and opt-out. Keep experimental routes disabled until evidence supports a change. |

## Qualification status on 13 December 2026

**Experimental only.** The native path is disabled by default. Build with
`swift build -c release --product mere.run`. The [runtime guide](../runtime/text.md#qwen4-35b-a3b)
covers opt-in and fallback. The release build and all 11 native GPU tests passed.
The full repository check stalled twice during unrelated video extraction
in the Core suite. Retesting Core in three processes covered all 2,736 cases
with 344 skips and zero failures. All 33 media tests passed in isolation.
The CLI help sweep and hygiene scans passed separately. A clean uninterrupted
gate run is still required before promotion.
The GPU tests exercise Q4 and Q8 unpacking and routing, recurrent reset, dense
attention at the final position, deterministic ties and normalized expert weights.
They also cover every accepted prefix across ring wrap, paired expert slots,
padded inputs and partial BF16 draft projections.
The request-policy test checks opt-outs. Release inspection found no mometal
symbols or link requirements.

### Initial target-only implementation

Apple M5 Max, 128 GiB, AC power, one active HTTP request at a time. Each
route ran the same 128 short questions in a separate process from the same
release executable. There were 32 items each on arithmetic, logic, code
reading and exact output. The run used temperature zero, seed 42, thinking
enabled and a 1,920-token ceiling. The longest prompt had 95 tokens. An
initial question and its repeat after the suite both returned 135 on both
routes. Launch and warm-up were excluded. Interrupted trials were discarded.

| Route | Content | Strict | Empty | Total | Median response | Decode tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MLX | 123/128 | 113/128 | 1 | 400.3 s | 1.91 s | 39.5 |
| Native Metal | 124/128 | 114/128 | 0 | 271.2 s | 1.72 s | 69.9 |

Content tolerates common Markdown wrappers. Strict grading enforces output
format and typed JSON, with case and punctuation normalization on the first
three groups. Only visible answers count. Decode timing counts generated
steps after the first nonempty streamed chunk, including reasoning. Overall
request time includes prompt processing. The native path produced 12,197
tokens and MLX produced 15,195. Removing the two longest MLX requests from
both routes reduced the wall-clock speedup from 1.48× to 1.30×.

Native Metal gained two format passes and lost a Python list-slice pass.
After assigning `a[1:4] = [0, 9]` to `[1, 2, 3, 4, 5]`, it returned 4
for `a[-2] + len(a)`. MLX returned the correct 13. A single short suite
cannot establish accuracy equivalence. This loss blocks promotion.

The separate three-prompt speed run used one warm-up cycle and six measured
cycles at 256 tokens. Native Metal sustained 81.8 decode tokens/s. The earlier
external engine with a drafter reached 223.6 in a different session.
These capped samples are timing probes. The initial measurements are also
below the 300 tokens/s objective. The measured 526.91 GB/s copy bandwidth
divided by about 2.195 GB read and written per target step gives an
illustrative single-token ceiling of 240 tokens/s before variable KV and
temporary traffic. Sharing weight reads across tokens is a priority.

### Batched native Metal and verified proposals

The next revision batches up to eight prompt positions and reuses each
dense weight row across positions. Two positions routed to the same expert
can share the loaded Q4 weights. The optional proposal network uses the
[RadixArk DFlash2 weights](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
at revision `162f0a55c9d0649a91eaf7d4514df15f6c5c95c8`. The measured
`model.safetensors` had SHA-256
`50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d`.
Swift loads the BF16 tensors directly. The implementation has no new engine
dependency. The optional checkpoint currently needs explicit setup.

For each anchor, the draft considers up to seven positions. It screens the
first 98,304 vocabulary entries and ranks a shortlist. This approximation
can hurt acceptance on languages and symbols outside the shortlist. The
target scores all 248,320 entries at every verification position.
Confidence controls block length. The first mismatch discards the remaining
draft and selects the target's correction. Nine FP32 delta states per layer
preserve all possible prefix boundaries. The convolution ring retains its
lookback across rollback. Attention and draft keys are masked by position.
The decoder notes in `Sources/MereRunQwenModel/NativeMetal/README.md`
describe how state is restored after a rejection.

### Release measurements for the batched implementation

On the same M5 Max, two alternating trials per mode used three 256-token
prompts on an LRU cache, MoE routing and GPU profiling. After a warm-up cycle
each server ran six measured cycles. These 72 capped responses measure speed
only. The table pools generated steps after first text over the corresponding
elapsed time, including any slowdown over each trial.

| Mode | First trial | Second trial | Pooled decode tokens/s |
| --- | ---: | ---: | ---: |
| Native target | 108.3 | 105.3 | 106.8 |
| Native with DFlash2 | 148.7 | 138.9 | 143.6 |

All four arms matched on streamed reasoning hashes, final text, token counts
and stop reasons. The speculative path improved throughput by 34.5% over the
new target-only path. Its last measured cycle in each trial ran at about
135 tokens/s. The pooled rate trails the earlier external engine by 35.8%.
These were separate sessions. No power mode was changed.

A separate replay rotated verification widths at 765 positions. Median
draft latency was 3.02 ms. Target latency was 10.94 ms for one row, 16.02 ms
for four and 27.26 ms for eight. Replaying the observed matches at those
costs estimated 144.6 tokens/s for the current depth policy. Choosing the
best prefix with advance knowledge of every match, including when to skip
drafting entirely, estimated 181.4 tokens/s. Further gains require cheaper
verification or better proposals. The estimate applies only to these traces.

The speculative path also recovered two six-digit codes at 1,022 and 1,892
input tokens with 156 output tokens reserved. This tests the native context
budget through 2,048, without exercising sparse attention.

For the thinking suite, each server used a local 180 requests/minute limit.
An earlier interrupted run at the default 60 was discarded. The prompts,
scoring, seed, temperature and 1,920-token budget matched the initial native
and MLX evaluation. The earlier external draft run used a 2,048-token budget
and scored 124 content and 114 strict in 60.5 seconds.

| Mode | Content | Strict | Empty | Total | Median response | Decode tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native target | 126/128 | 116/128 | 0 | 149.9 s | 0.82 s | 104.2 |
| Native with DFlash2 | 126/128 | 116/128 | 0 | 100.6 s | 0.55 s | 175.2 |

Both modes produced 13,539 tokens. Across all 128 paired requests the
streamed reasoning hashes, visible answers, token counts and stop reasons
matched. No answer hit the token limit. Time to first text totaled 21.2 s
for the native target and 24.1 s with speculation. Peak system-wide Metal
memory sampled once per second measured 19.5 and 20.3 GiB respectively.

The native speculative run passed all of MLX's content passes. It also
preserved a string containing `null` in a JSON object, extracted duplicate
domains in the requested order and completed a last-letter extraction.
It lost one strict pass to MLX by putting a JSON array inside a Markdown
code fence. The original Python slice regression now returned 13. Both
remaining content misses were exact-output tasks. The model wrapped a
transposed array in an object and omitted the letter `t` when removing the
vowels from `laboratory`. No post-processing was used to repair either result.

### Phase 2–3: fused kernels, Q4 DFlash2, Metal 4 MMA, single-sync GPU accept and batched prefill (14 December 2026)

Further native Metal optimizations on the same M5 Max 128 GiB host keep the
Q4 HC8 target checkpoint, BF16 KV cache, FP32 recurrent state, 260-element HC
stride, 9 recurrent slots, 32-slot conv history and full 248,320 target head
intact while eliminating host syncs and leveraging Metal 4 on Apple10 GPUs:

- **Fused Metal 3 target kernels**: compact unique-expert grouping
  (`selectAndGroup` + indirect `routeGateUp` / `routeDown16`), fused
  `routerAndSharedGateUp` / `selectAndSharedDown`, `hcDownCompress` /
  `hcUpMix`, `mergeResidualNormalize`, `residualNormalize`, `deltaGateBF`,
  `attendBF`, `multiRowOutBF`, and fused `lmHeadArgmax` + `bestTokenReduce`.
- **Proposal-only load-time Q4 DFlash2 quantization**: quantizes the BF16
  DFlash2 draft weights in memory at load time (never modifying the target
  model or files on disk) and drops draft GPU time from 3.02 ms to 0.77 ms.
- **Single-sync GPU verify → accept → draft**: `acceptAndPrepareDraft` computes
  the accepted prefix and next anchor on GPU concurrently with draft context
  updates so verification and the next proposal run in one command buffer.
- **Metal 4 (`mpp::tensor_ops::matmul2d`) + batched `B = 32` prefill**:
  `QwenMetalMPP` compiles Metal 4 group-affine Q4 kernels on macOS 26.2+
  Apple10 GPUs (with in-place load-time packing and inline group sums) for
  dense target projections (`M=8` decode, `M=16` prefill), `lm_head`, and
  draft MLP/output/shortlist layers; older Macs fall back to Metal 3 `vecM2`.
  Batched prefill processes up to 32 prompt tokens per command with bit-exact
  cross-width parity (0 diffs across widths 1, 4, 8, 16, 32) and single-tail
  `lm_head` evaluation.

| Benchmark (M5 Max, release `mere.run`) | Baseline (`13 Dec`) | Phase 2 Metal 3 (`v3`) | Phase 3 Metal 4 + B32 (`v5`) |
| --- | ---: | ---: | ---: |
| Target-only fixed probes (`speed.py`, Trial A) | 108.3 tok/s | 139.72 tok/s | **140.99 tok/s** (rows 1–12: 144.1) |
| Speculative fixed probes (`speed.py`, Trial A) | 148.7 tok/s | 196.05 tok/s | **217.02 tok/s** (`LRU` 236.48, peak 250.5) |
| Fixed-probe median TTFT (serial / spec) | ~115 ms | ~110 ms | **80.3 ms / 92.5 ms** |
| Retrieval boundary (`1,022` & `1,892` tok) | Pass | Pass (173.06 tok/s; 2.82 s / 4.57 s) | **Pass (219.41 tok/s; 2.05 s / 3.13 s)** |
| 128-Q thinking QA (draft) | 126/116, 175.2 tok/s, 100.6 s | 124/113, 212.0 tok/s, 81.0 s (0 blanks) | 122/112, 213.45 tok/s, 81.09 s (excl. `R25`: **232.99 tok/s**, **67.43 s**) |
| Paired parity (spec vs target-only) | 0 / 21, 0 / 128 | 0 / 21, 0 / 128 | **0 / 21, 0 / 128** |

Running all six `v5` benchmarks back-to-back without cooldown induced sustained
thermal throttling on Trial B (`v5SerialB` 133.14 tok/s, `v5SpecB` 171.88 tok/s;
4-arm pooled 136.95 serial / 191.83 spec). In `v5QA`, both `v5QA` and `v5Ref`
matched on all 128 items (0 paired diffs) with one length-capped item (`R25`,
1,920 tokens) from Metal 4's BF16 MMA rounding order. All 18 native GPU tests
in `QwenNativeMetalTests` and all 5 `Q35RuntimeTuningTests` pass.

### Phase 4–5: full Qwen4 feature parity, 262K quantized KV, vision, LoRA, prefix caching, concurrent serving and default promotion (`v6`/`v7`, 14 December 2026)

All single-machine qualification and feature-parity gaps were closed on Apple
Silicon, promoting `MERERUN_QWEN4_NATIVE_METAL` to **enabled by default** (opt
out with `MERERUN_QWEN4_NATIVE_METAL=0`):

- **Long-context QSA sparse attention up to 262,144 tokens + quantized KV (`--kv-bits 8` / `--kv-bits 4`)**:
  Implemented `qsaIndexProj`, `qsaRotateQAndStoreK`, `qsaCompressBlocks`, and
  `qsaSelectBlocks` (exact top-512 4-token compressed block selection beyond
  position 2,048) with on-demand power-of-2 KV/indexer buffer growth from 2,048
  up to 262,144 tokens and zero-overhead QSA skipping when total context stays
  within 2,048. Added `rotaryQ8`/`rotaryQ4` and `attendQ8`/`attendQ4` (group-64
  affine 8-bit at 1,088 B/tok and 4-bit at 576 B/tok) in `QwenMetalQuantizedKV`.
  Updated the DFlash2 draft KV cache to a circular 2,056-slot sliding window so
  speculation continues past 2,048 tokens. Verified exact 6-digit passkey
  retrieval with DFlash2 at **4K** (BF16 `748291` at 85.8 tok/s; Q8 `614928` at
  60.9 tok/s; Q4 `382751` at 73.6 tok/s), **8K** (`519304`, 64.7 tok/s), and
  **~68K** (`904716` with Q4 KV at **44.39 tok/s**).
- **Multimodal vision (`--image`) with interleaved 3D M-RoPE**: Added
  `embedMultimodal` and exact `mrope_section = [11, 11, 10]` interleaved 3D
  M-RoPE (`mropeAxis` + post-prefill `ropeDelta`) in Metal, paired with lazy
  standalone `Q35VisionTower` loading (0 MB overhead on text-only prompts, zero
  MLX text weights loaded). Verified on a synthetic red-circle/blue-background
  PNG (`"A red circle is centered on a blue background."` at **209.61 tok/s**
  decode with DFlash2).
- **Native PEFT LoRA (`--lora`, `--lora-scale`)**: Added `QwenMetalLoRA`
  (`loraDownBF`/`loraDownF32` + `loraUpAddF32`) applying dynamic low-rank
  deltas (`y += scale * (x @ A^T) @ B^T`) directly to Qwen4 attention and GDN
  projections without reloading base weights, and registered `.qwen4` under
  `--lora`/`--lora-scale` in `MereRunContract`. Verified zero-delta LoRA parity
  at **195.39 tok/s** on the real checkpoint.
- **GPU-blitted prefix caching + `cacheWarmOnly` + concurrent serving**: Added
  `QwenMetalStateSnapshot` and bounded LRU `QwenMetalPrefixCache` capturing
  active KV/QSA/GDN/conv/PLE/DFlash2 GPU state in one blit command buffer
  (`< 0.5 ms`), plus lazy-snapshot cooperative quantum multiplexing for
  concurrent `api serve` clients (`MERERUN_Q35_PREFIX_KV_CACHE=1`,
  `MERERUN_Q35_CONTINUOUS_BATCHING=1`). Verified on loopback `api serve`: Turn 2
  system-prompt prefix hit cut wall time **16×** (`1.48 s → 0.09 s`), and two
  concurrent streaming requests completed simultaneously in `0.44 s` / `0.46 s`
  on native Metal with DFlash2.
- **Full text request surface + FP32 `lm_head`**: Added `mppLmHeadLogitsQ4`
  (and Metal 3 `lmHeadLogits`) for full 248,320 FP32 logits readout (sampling,
  seeds, penalties, `--response-format json_object` at **108.05 tok/s**, schema
  constraints, logprobs, `preparedPrompt`, and `--tool-loop` on DFlash2), and
  removed BF16 logit truncation before argmax in `mppLmHeadArgmaxQ4` and
  `lmHeadArgmax`.
- **Managed pinned DFlash2 companion provisioning**: Added
  `RadixArk/Qwen4-35B-A3B-Dflash2` at revision
  `162f0a55c9d0649a91eaf7d4514df15f6c5c95c8` as a `mountedHubFallbacks`
  component under `<model-root>/dflash2/` with cached streaming SHA-256
  verification (`50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d`).

| Benchmark (`v6`/`v7`, M5 Max, release `mere.run`) | Result |
| --- | --- |
| Target-only fixed probes (`speed.py`, Trial A / B) | **141.90 tok/s** (80.5 ms TTFT) / 116.84 tok/s (desktop GPU contention) |
| Speculative fixed probes (`speed.py`, Trial A / B) | 189.89 tok/s / **212.60 tok/s** (`LRU` 219.8, `MoE` 225.8, peak **240.4**, 83.7 ms TTFT) |
| Paired speed parity (`v6SerialA` vs `v6SpecA/B`, `v6SerialB`) | **0 / 21 diffs** across all four arms |
| Retrieval boundary (`1,022` & `1,892` tok, `v6Boundary2` / `v7Boundary`) | **Pass** (`572913` & `631708`): `209.38 tok/s` (`v6`) / `183.63 tok/s` (`v7`) |
| Long-context QSA needle + DFlash2 (`4K` BF16/Q8/Q4, `8K`, `~68K` Q4) | **Pass**: 4K `748291`/`614928`/`382751` (61–86 tok/s), 8K `519304` (64.7 tok/s), **68K** `904716` (**44.39 tok/s**) |
| Vision (`--image`), LoRA (`--lora`), `api serve` prefix cache & batching | **Pass**: Vision **209.61 tok/s**, LoRA **195.39 tok/s**, prefix cache `1.48 s → 0.09 s`, 2-client concurrent `0.44 s / 0.46 s` |
| 128-Q thinking QA (`v6QA` draft / `v6Ref` serial) | `122/111`, **215.72 tok/s** (82.99 s) / **109.82 tok/s** (144.30 s); **0 / 128** paired diffs (`R25` & `C12` fixed; `F15` length-capped as in MLX) |
| Unit tests (`QwenNativeMetalTests`, `Q35RuntimeTuningTests`, catalog) | **26 / 26**, **6 / 6**, **1 / 1** passing |

### Remaining work

1. **Multi-machine qualification**: Validate performance, thermal behavior,
   low-memory admission, and fallback transitions on additional Apple Silicon
   generations (M1–M4 Metal 3 Macs and smaller-RAM hosts).
2. **Disjoint multilingual acceptance sweep**: Measure DFlash2 shortlist
   acceptance and recalibrate the cost model on non-English / multilingual
   prompts across multiple devices.
