# Qwen4 native Metal decoder

The macOS arm64 decoder is an experiment in the existing MereRunQwenModel
target. Its [requirements](../../../docs/internals/native-qwen4-metal.md)
describe the release gates. The MLX backend remains available for comparison.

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
- `QwenMetalAttention` contains recurrent updates, causal grouped attention,
  partial rotary embedding, dilated convolution and PLE gating.
- `QwenMetalDraft` and `QwenMetalSource` implement the optional DFlash2
  proposal network (load-time quantized to Q4 in memory, proposal-only).
  It observes five target layers and computes GPU prefix acceptance via
  `acceptAndPrepareDraft` so target verification and the next proposal
  execute in a single command buffer. The restricted vocabulary shortlist
  and confidence heuristic affect proposal quality and cost only.
- `QwenMetalDecoder` owns one queue. It prefills up to 32 prompt positions
  per command on Apple10 (up to 8 on Metal 3) and verifies up to 8 positions
  per speculative step. Never share this mutable session across actors.
  Position zero ignores prior recurrent state. No prefix snapshot is reusable.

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
