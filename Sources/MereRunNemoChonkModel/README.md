# Native NemoChonk Nano Preview

This target reads the original four consolidated shards. The layer schedule
indexes checkpoint names directly. An E slot belongs to the preceding mixer,
while a dash owns a separate dense FFN. The shortcut router and latent input
read the streams before the mixer. The shared expert reads them after it.

The decoder keeps recurrent state in FP32 and attention caches in BF16.
Routed experts stay in packed E2M1 with one E8M0 scale per 32 values.
The expert up projection (`w1`) uses the checkpoint bytes directly. Apply
`relu(16 * tanh(x / 16))²` in FP32 before casting back to the input dtype
for `w2`. Additional quantization of `w1` can amplify errors at this step.
The separate latent projections around the routed experts remain BF16.
Other projections use their supplied BF16 tensors directly. This skips
vLLM's optional requantization of those tensors and activations for FP8 GEMMs.

## Dedicated Metal decoder

On arm64 macOS with Apple GPU family 9 or later, eligible text requests
use direct Metal by default. Set `MERERUN_NEMOCHONK_NATIVE_METAL=0` for
MLX. Images and requests whose prompt plus permitted generation exceeds
32,768 tokens always use MLX. Changing backends releases the resident
weights before loading the other representation. One-token proposals
from the bundled head require `MERERUN_NEMOCHONK_MTP=1` and a Metal request.

`NemoMetalPlan` binds the weights once per load. Prefill processes up to
64 tokens per submission. Each SIMD group handles a 4 × 4 projection
tile, reusing input rows and weights in the same accumulation order as
decode. The last few tokens use four-, two- or one-row projections so
padding never advances the recurrent state.

`NemoMetalExperts` groups routes on the GPU. Up to four routes share
each unpacked block of expert weights. Both projections scatter results
back to the original slots, preserving the weighted reduction order.
The GPU determines the number of threadgroups for each projection.
Decode and two-row verification use the direct expert kernel.

`NemoMetalAttention` holds three recurrent states per layer, a convolution
ring with four history slots beyond the largest batch, and BF16 KV.
Absolute positions select the live prefix. Prefill resets position zero
and ignores the previous request’s storage.

The first 2,048 positions use dense causal attention. Each sparse mixer
stores BF16 index keys from position zero. Beyond the dense prefix, four
learned query heads rank every visible key. A radix selection keeps the
top 2,048, breaking ties by earlier position. Attention gathers their KV
in chronological order. Each row uses its own causal length, including
prefill and verification batches that straddle the boundary.

MTP position i pairs the normalized target readout at i with the embedding
at i+1. During prefill only the draft KV projections run. For decoding the
head predicts one ID, then the backbone evaluates two causal rows in one
submission. The shared sampler consumes the first row. If the resulting ID
matches the proposal, the next step can return the second row directly.
Otherwise it overwrites the speculative state, KV and index keys at that
position. No draft logits enter sampling, penalties or logprob reporting.

## Validation

Set `MERERUN_NEMOCHONK_CHECKPOINT_ROOT` to check the pinned layout. The
optional `MERERUN_TEST_NEMOCHONK_METAL=1` test loads the original checkpoint
and compares six greedy generations with speculation between two target-only
controls. Set `MERERUN_TEST_NEMOCHONK_MLX=1` for the same prompts on MLX.
Run `swift test --filter NemoMetalTests` with sufficient unified memory.
`swift test --filter NemoMetalSparseTests` checks the sparse selector,
causality and KV gather on a supported GPU without a checkpoint.
`swift test --filter NemoMetalPrefillTests` compares tiled and grouped
projections with the direct kernels and exercises convolution wraparound
and speculative rejection.

See [Mistral's implementation](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia).
Core owns Tekken v15, chat formatting, image decoding and generation.

### Local text qualification

On an M5 Max with 128 GiB, the Qwen4 suite ran against the pinned Nano
checkpoint via the streaming chat API. Requests used temperature 0, seed
42, low reasoning effort and no prompt cache. The 128 questions allowed
1,920 output tokens each. They cover arithmetic, logic, code reading and
formatting in equal proportions. Unfinished answers fail both grades.

| Backend | Content | Strict | Fixed-probe decode |
| --- | ---: | ---: | ---: |
| MLX (debug control) | 127/128 | 127/128 | — |
| Metal (release default) | 127/128 | 127/128 | 37.7 tok/s |
| Metal + MTP (release) | 127/128 | 127/128 | 43.8 tok/s |

All three missed the same vowel-removal task. MLX differed from Metal in
one answer’s JSON spacing and 52 reasoning hashes. The two Metal modes
matched in answer bytes, reasoning hashes, token counts and finish reasons
on all questions, all 21 speed probes and all seven retrieval prompts.
These measurements cover greedy text generation on this checkpoint.

Speed counts decode steps after the first streamed chunk, aggregated over
21 warm requests of 256 tokens each on a shared desktop. Both Metal modes
retrieved a six-digit code from prompts of 1,009, 1,892, 2,047, 3,940,
8,036, 16,228 and 32,612 tokens. The last prompt reserved 156 tokens for
generation.

| Warm input | Four-row Metal | Tiled Metal | Tiled Metal + MTP |
| --- | ---: | ---: | ---: |
| 8,036 tokens | 81.6 s | 29.3 s | 30.9 s |
| 16,228 tokens | 165.6 s | 60.1 s | 61.5 s |
| 32,612 tokens | 332.5 s | 122.6 s | 110.3 s |

Times run from request submission to the first streamed reasoning or
answer chunk. Each cell is one run on a shared desktop. The four-row
column comes from the previous release build. Prompt content and routing
affect expert reuse. The retrieval prompts repeat a filler token.
A separate 3,723-token technical document went from 36.7 s to 14.8 s
with identical output. Repeating the four-row control after the tiled
runs gave 340.9 s at 32,612 tokens and 37.9 tok/s on the decode probes.
