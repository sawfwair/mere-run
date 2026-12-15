# Qwen4 native Metal decoder

The macOS arm64 decoder in `MereRunQwenModel` is the default text backend for
`vision-chat-qwen4-35b-4bit` on Apple Silicon (`MERERUN_QWEN4_NATIVE_METAL=0`
opts out to MLX). Its [requirements](../../../docs/internals/native-qwen4-metal.md)
describe the release gates and measured benchmarks.

## Ownership and data flow

- `QwenMetalWeights` validates the indexed tensor dimensions and types,
  maps the source files and copies each GPU tensor into aligned storage.
  The disk-backed n-gram tables retain only read-only mappings.
- `QwenMetalPlan` binds each layer to the kernels once. Its ordered operations
  hold the buffers alive. The first 40 layers run for every input position.
  The final projection and greedy selection run only for requested predictions.
- `QwenMetalAlgebra` contains affine matrix-vector products, four-stream
  mixing, compact unique-expert grouping (`routeGateUp`/`routeDown16`),
  fused router/shared-expert dispatches, nonlinearities, batched prefill
  variants and the Metal 3 greedy head.
- `QwenMetalMPP` contains optional Metal 4 (`mpp::tensor_ops::matmul2d`)
  register-operand group-affine Q4 kernels compiled only on macOS 26.2+
  Apple10 GPUs, with load-time in-place packing, inline group sums, `M=8`
  decode tiles, `M=16` prefill tiles, and quantized DFlash2 draft kernels.
  Older Macs fall back to Metal 3 kernels in `QwenMetalAlgebra` and
  `QwenMetalSource`.
- `QwenMetalAttention` and `QwenMetalQuantizedKV` contain recurrent updates,
  dense causal grouped attention (positions `< 2048`), QSA sparse attention
  indexer kernels (`qsaIndexProj`, `qsaRotateQAndStoreK`, `qsaCompressBlocks`,
  `qsaSelectBlocks` up to 262,144 tokens), BF16 / affine 8-bit (`rotaryQ8`/
  `attendQ8`) / affine 4-bit (`rotaryQ4`/`attendQ4`) KV storage, interleaved 3D
  M-RoPE (`mrope_section = [11, 11, 10]`), `embedMultimodal` for vision
  embeddings, dilated convolution, PLE gating, and two-stage PEFT LoRA kernels.
- `QwenMetalPrefixCache` captures and restores complete GPU-resident session
  state (KV, QSA, active GDN delta slot, conv rings, PLE history, DFlash2 KV
  and proposals) via a single `MTLBlitCommandEncoder`, powering both LRU prefix
  caching (`cacheWarmOnly` and multi-turn hits) and lazy-snapshot cooperative
  multi-client serving.
- `QwenMetalLoRA` loads Hugging Face PEFT LoRA adapters (`adapter_config.json`
  + `.safetensors`) and attaches dynamic GPU delta dispatches without reloading
  the 20 GB base weights.
- `QwenMetalDraft` and `QwenMetalSource` implement the optional DFlash2
  proposal network (load-time quantized to Q4 in memory, proposal-only, with
  SHA-256 integrity validation for managed `<model-root>/dflash2/` installs
  and a 2,056-slot circular sliding KV window for contexts past 2,048).
  It observes five target layers and computes GPU prefix acceptance via
  `acceptAndPrepareDraft` so target verification and the next proposal
  execute in a single command buffer. The restricted vocabulary shortlist
  and confidence heuristic affect proposal quality and cost only.
- `QwenMetalDecoder` owns one queue. It prefills up to 32 prompt positions
  per command on Apple10 (up to 8 on Metal 3), grows KV/QSA buffers on demand
  from 2,048 up to 262,144 tokens (skipping QSA dispatches when total context
  stays within 2,048), verifies up to 8 positions per speculative greedy step,
  and exposes full 248,320 FP32 logits readout (`prefillLogits` /
  `decodeNextLogits`) for sampled, constrained, and logprob-capturing requests.
  Position zero ignores prior recurrent state; prefix snapshots and concurrent
  request slots restore exact GPU state via `QwenMetalStateSnapshot`.

## Verification invariants

The target scores the anchor and up to seven proposals in a causal block.
The first differing target prediction becomes the next anchor. On a full
match the last target prediction supplies a bonus token. Every emitted ID
must pass through the full target vocabulary head. Keep the target's
accumulation order independent of the number of rows, including when two
rows share an expert.

A block can write eight positions past a committed prefix. Nine recurrent
slots preserve the preceding state and every possible commit boundary.
Convolution history also includes the lookback before that boundary. KV and
draft features use absolute positions. After a rejection the history cursor
moves back, and attention masks the discarded suffix until it is overwritten.
Increasing the block size requires revisiting all four storage layouts.

## Checking changes

Run `swift test --filter QwenNativeMetalTests` on an Apple Silicon Mac.
Run `swift test --filter Q35RuntimeTuningTests` to check routing eligibility.
Use the [CLI example](../../../docs/runtime/text.md#qwen4-35b-a3b) for a
managed-checkpoint smoke test. Check the native loading message or the
`qwen4-native-metal` or `qwen4-native-metal-dflash2` acceleration route
before attributing a timing result.
