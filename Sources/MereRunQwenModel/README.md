# Native Qwen model layers

This library owns Qwen 3.5, 3.6, and 3.8 configurations, attention and expert
layers, hybrid caches, MTP heads and committed draft history, Flash-Next PLE
row lookup, and the vision tower. It depends on MLX and the shared tensor,
attention-cache, and text-encoder libraries. Qwen4 35B-A3B reuses the
Flash-Next architecture. Its MLX-LM pack stores the residual injection weights
in the tail of each mix-down projection and partitions the n-gram table by head.
Qwen4 uses FP32 for the router projection, selected-expert softmax, and routed
expert sum. The sum returns to the activation dtype before adding the shared
expert output.
Its recurrent attention retains the activation dtype when normalizing queries
and keys and scales the epsilon for MLX RMS normalization.

Released Qwen4 keeps the attention and expert quantized projections separate
to match the reference Metal tiling. Its graph selects the qualified
generation-17 affine NAX kernels. The vision tower rounds the inverse square
root to FP32 after the division, matching MLX-LM.

The experimental `NativeMetal/` decoder implements the dense-context Qwen4
text path in Swift and Metal Shading Language. Prefill and optional DFlash2
verification process up to eight positions per command. The CPU looks up PLE
rows, schedules GPU work and commits the prefix matching the target. See the
[decoder notes](NativeMetal/README.md) for state ownership and rollback.
The native path uses the same Safetensors metadata reader
and hash multipliers as the existing Qwen implementation. See the
[requirements and qualification gates](../../docs/internals/native-qwen4-metal.md).

MIRAGE uses the Qwen3.5 backbone with one-frame vision patches and parallel
cross-attention in the full-attention layers. The Gated DeltaNet layers receive
image tokens, while full-attention layers store only text in their KV caches.
`MereRunCore/Mirage` owns frame preprocessing, tokenization, and session state.

Core owns managed-model selection, resource resolution, checkpoint policies,
tokenizers, prompts, generation scheduling, and request cleanup. It re-exports
this library's public API. The vision loader in Core selects checkpoint shards
and passes mapped arrays to the model for installation.

`ClefJointHead` and `ClefJointLayers` own Clef's evidence routing, joint schema
decoder, and lexical-prior computation over Qwen3.5 states. Core's `Clef`
operation owns request encoding, media, loading, and answer decoding. The head
has no tokenizer, checkpoint I/O, model-download, or command dependency.
Clef opts into checkpoint-dtype learned-position interpolation in the vision
tower; independently exported BF16 fixtures cover the arithmetic. Other
vision callers retain their FP32 interpolation policy; Prism selects FP16 below.

Preserve serial/verification arithmetic, hybrid-cache rollback, independent
fork wrappers, QSA pooling state, PLE token history, and request-scoped compiled
graph ownership. MTP proposals never authorize output: target verification
remains in the Core generator.

Runtime hooks use package access. `Q35SwitchLinear` and its call method are open
so Core's Inkling LoRA adapter can retain its subclass; construction remains
package-scoped. Run the independent `QwenRuntimeTests` target before the full
repository gate. See [Qwen runtime boundaries](../../docs/internals/qwen-runtime-boundaries.md)
for the generator stages and validation limits.

Core selects the M5 backend by default for eligible Qwen3.8 27B Q4 DFlash text
on supported hardware with sufficient memory. `MERERUN_Q38_M5_VERIFICATION`
retains explicit overrides. Compatible portable projections use the shared
Metal 4 matrix backend. Dense FFNs fuse gate/up and SwiGLU without extra weight
copies; `MERERUN_Q38_M5_FUSED_FFN=0` retains separate matrix projections for
comparison. The backend's serial and verification calls share an eight-row tile
and split policy. Its FP16 weight staging defines a new numerical reference;
canonical agreement is checked within that backend. Other geometries, devices,
and independent draft layers keep their existing path. The target output head
also scores DFlash proposals and follows the target policy.
Reference request scopes suppress M5 without changing stored module policy.

`Q35DFlash2Config`, `Q35DFlash2Model`, `Q35DFlash2Cache`, and
`Q35DFlash2Decoder` implement the experimental Qwen3.8 27B DFlash 2 path.
The draft captures zero-based target layer outputs before final normalization,
projects their concatenation once, and retains only its sliding context window.
Draft attention reads confirmed KV without appending proposals. Target
verification forks the hybrid caches and commits only an accepted prefix;
caches without prefix rollback replay confirmed tokens on the original state.
Core owns checkpoint discovery and loading, request admission, and streaming.
Quantized draft attention prepares fused Q/K/V and context K/V projections at
load time; replacement modules invalidate their use. These fusions retain extra
packed weight copies. The draft shares one block
mask across its layers and uses the request's compiled SwiGLU. Proposals feed
target verification on the GPU, and each ordinary verification round reads
proposal and target token IDs together. Confirmed context updates stay lazy
until the next draft; prefill evaluates all draft caches together per chunk.
The verification result supplies the next anchor without another argmax or
logit synchronization. Quantized-KV recovery retains its separate target read.
An optional phase observer lets Core collect synchronized draft, verification,
acceptance, and cache-update timings with `MERERUN_Q35_MTP_PROFILE=1`. Ordinary
decode has no observer; profiled runs are excluded from throughput comparisons.
`Q35DFlash2Tests` covers the upstream config, block mask, history bounds, fork
isolation, greedy acceptance and rejection, quantized-KV recovery, EOS, and
cancellation. Real-checkpoint parity and throughput require separate validation.

`Q35DFlash2Sampling` adds sampled verification using sparse selector proposal
probabilities. Core supplies the target distribution with the request's filters,
penalties, bans, and history. Acceptance uses `min(1, p/q)`; a rejected proposal
is replaced from normalized `max(p-q, 0)` over the full vocabulary. Each position
uses its proposed prefix, and only accepted history survives the round. All
acceptance and replacement draws share the request's random stream and one
packed readback. Quantized-KV recovery retains the verified replacement rather
than drawing again. Synthetic tests enumerate the output probability law and
exercise accepted blocks, rejection, EOS, and history isolation. They do not
qualify checkpoint quality or sampled throughput.

Bonsai 2 uses `Q35PrismConfiguration` and the packed Prism projection and
embedding modules. Schema-2 module records bind each transformed tensor to its
explicit sign vector and block size. Projections apply the signed normalized
Hadamard transform before affine 2-bit matmul; embeddings apply the inverse
transform after row lookup. GDN activations are already grouped in the pack.
Do not permute them or fuse rotated projections through the ordinary affine
projection path. Core validates complete text parameter coverage and preserves
the pack's FP16 vision weights. Prism norms use the checkpoint's ordinary RMS
scales directly. Its vision path preserves Conv3d patch projection and FP16
learned-position interpolation, with MLX linspace coordinates, and the upstream
FP32 power/reciprocal vision-frequency expression. Metal power explicitly uses
the precise intrinsic to preserve checkpoint rounding. Small-pack
image preprocessing uses Pillow-compatible bicubic RGB resizing and explicit
FP32 rescaling. `Bonsai2Tests` and `Bonsai2SmallTests` cover structural math and
independent processor/position fixtures. The opt-in
`Bonsai2SmallReferenceTests` compares real packed rows and exports full-model
conditional logits for the [upstream parity check](../../docs/benchmarks/bonsai2-small-upstream-parity-2026-10-16.md).

`Q35PrismFusion` shares the signed transform across attention Q/K/V,
linear-attention QKV/Z, and dense MLP gate/up projections when their block
sizes and sign vectors match. The cache stays outside the parameter tree and
invalidates on module replacement. Set `MERERUN_Q35_PRISM_FUSION=0` for the
reference separate-projection path, or `MERERUN_Q35_PRISM_FUSION=1` to also
combine each group into one row-concatenated packed matmul. The latter retains
about 4.35 GiB of additional packed weights for Bonsai 2. The default shares
transforms without copying weights. `Bonsai2FusionTests` checks numerical
agreement, incompatible rotations, and cache invalidation.

On Metal, the 1024-element Prism transform uses one FP32 butterfly kernel that
also applies the sign vector and activation casts. The 512-element
Small-pack transform uses this kernel for at most eight activation rows;
larger prefills and CPU execution retain the reference MLX operations. The
4096-element path retains the reference transform after whole-model controls
showed a throughput regression from its fused variant. The
normalization coefficient uses the same host Float bit pattern as the
reference expression. Metal tests check exact equality in FP16, BF16, and
FP32, in both directions and across multiple activation widths. Set
`MERERUN_Q35_PRISM_METAL=0` to select the reference transform for comparison.
Run `Bonsai2FusionTests` with `MERERUN_TEST_MLX_DEVICE=gpu` for exact transform
comparisons in both directions and all supported floating-point dtypes.
`Bonsai2PerformanceTests` is an opt-in, normally admitted component profile
for the installed pack’s block geometry and tied or untied output head: set
`MERERUN_BONSAI2_PROFILE` to the installed checkpoint directory and select the
GPU test device. Its synchronized timings include launch overhead and are not
full-model decode throughput.

`Qwen3OmniThinker` owns Clef Omni's causal Q/K-normalized attention,
interleaved multimodal RoPE, and top-k MoE computation. Its norms use ordinary
RMS weights, without Qwen3.5's zero-centered offset or attention output gates.
`Qwen3OmniVision` retains all deep-stack features; the thinker adds them at the
visual positions after its first decoder layers. Core owns checkpoint mapping,
local media, request spans, and the shared Clef joint head. The option lexical
prior uses the untied thinker output embedding, never its input embedding.

`PPLXEmbedV2Encoder` reuses the Qwen3.5 attention, gated delta, MLP, and norm
modules for noncausal full-attention embedding passes. Each layer registers
only its active attention family. Rows have no padding or generation caches.
Core owns tokenization, checkpoint loading, projection selection, chunk spans,
and image processing. Transformers 5.4 FP32 fixtures exercise the hybrid path.

`PPLXEmbedV2QuantizationConfig` owns explicit per-module affine Q4/Q8 packing.
It installs packed embeddings/linear layers with strict key coverage, geometry,
and dtype checks. Recurrent gates, convolution, norms and output heads stay
FP32. CPU and Metal fixtures compare packed execution with independently
dequantized tensors; full 9B native proofs are linked from the runtime guide.

Bonsai 2 Small adds 512-element transforms and tied packed output embeddings
for the 2B and 4B packs. `Q35PrismEmbedding.asLinear` applies the forward
transform before packed matmul, while lookup retains the inverse transform.
The 9B pack uses 4096-element transforms and a separate packed output head.
`Bonsai2SmallTests` compares tied logits with independently reconstructed dense
embedding rows and checks the three pinned configuration fixtures. The bounded
upstream check passes every text and vision gate for all three packs; see the
report above. Performance requires separate evidence for each executable.

Single-request Qwen3.8 27B affine Q4/group-64 text with the installed DFlash2
companion and default KV uses the tuned Swift path on M5 machines with at least
64 GiB of unified memory. Prefill uses repaired GDN projections and group-affine
weights. Greedy verification uses the native adaptive tree and state commits.
For a single text request using xhigh thinking (the template default), temperature 1,
top-p 0.95, top-k 20, min-p 0 and no penalties or banned tokens, sampled verification
uses the vocabulary-indexed native tree. The target verifies the proposed tokens.
Switching samplers can change the output for a given seed. Set
`MERERUN_Q38_SAMPLED_TREE=0` to use the previous sampler.

When the requested and available output budgets are both 16,384 tokens, the
tree limits the open thinking block to 14,336 tokens and reserves the remaining
2,048 for the transition and answer. Requests with other output budgets let
the model finish thinking naturally. Set `MERERUN_Q38_THINKING_TOKEN_LIMIT=0`
to disable the automatic transition, or use a positive integer to specify a limit.
The cue, closing token and paragraph break count toward the total output budget.
