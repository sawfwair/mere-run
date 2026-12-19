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

`NemoMetalPlan` binds the weights once per load. On Apple GPU family 10
or later with macOS 26.2 or later, `NemoMetalPrefill` processes up to
512 tokens per submission. Batches of 128 or more tokens use Metal 4
matrix operations on BF16 inputs with FP32 accumulation. Dense projections
reuse a packed input buffer. Routed expert projections expand only the
current tile from the original MXFP4 weights in threadgroup memory.
Attention reuses each selected key across eight heads and each value
across four heads. The causal mask and the number of selected keys stay
the same. Matrix operations change the summation order, so long prompts
can produce different logits and continuations.

Older devices and small batches use up to 64 rows and a 4 × 4 SIMD tile.
The final few tokens use four-, two- or one-row projections. No padding
advances the recurrent state.

`NemoMetalExperts` groups routes on the GPU. Up to 32 routes share each
tile in the matrix kernels, or four in the SIMD kernels. Both projections
scatter results back to the original slots, preserving the weighted
reduction order. The GPU determines the number of threadgroups for each
projection. Decode and two-row verification use the direct expert kernel.

`NemoMetalAttention` holds three recurrent states per layer, a 68-slot
convolution ring and BF16 KV. Each batch saves just its last four samples.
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
and speculative rejection. On Apple10 it also compares both matrix
projections on exactly representable inputs and checks attention head
sharing across the dense-to-sparse transition.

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
| Metal (release default) | 127/128 | 127/128 | 42.6 tok/s |
| Metal + MTP (release) | 127/128 | 127/128 | 49.2 tok/s |

All three missed the same vowel-removal task. The two Metal modes
matched in answer bytes, reasoning hashes, token counts and finish reasons
on all questions, all 21 speed probes and all seven retrieval prompts.
Speed counts decode steps after the first streamed chunk, aggregated over
21 warm requests of 256 tokens each.

The original questions are shorter than 128 tokens. A second pass
prepended a neutral passage to reach 245–296 tokens per question and
exercise matrix prefill.
The 64-row control and the new default again scored 127/128 on both
grades. All 128 final answers matched. Reasoning hashes differed on 33
questions and generation lengths differed on 29. These measurements
cover greedy text generation on this checkpoint.

Both Metal modes retrieved the exact six-digit code from prompts of
1,009, 1,892, 2,047, 3,940, 8,036, 16,228 and 32,612 tokens. The last
prompt reserved 156 tokens for generation. The retrieval prompts repeat
a filler token. A second long test inserted a code a third of the way
through a mix of repository documentation. Both modes found that code too.

| Warm input | 64-row Metal | Matrix Metal | Matrix Metal + MTP |
| --- | ---: | ---: | ---: |
| 8,036 tokens | 29.3 s | 6.3 s | 6.5 s |
| 16,228 tokens | 60.1 s | 12.8 s | 12.7 s |
| 32,612 tokens | 122.6 s | 26.7 s | 26.7 s |
| 32,603 tokens of documentation | 112.7 s | 30.1 s | 31.6 s |

Times run from submission to the first streamed reasoning or answer
chunk with weights already loaded. Each cell is a single release API
request on a shared desktop. Prompt content and routing affect expert
reuse. The 64-row control used commit `6d2372fb`.

Repeating the 64-row control after the matrix runs gave 111.8 s for the
32,612-token prompt. Decode rates varied between sessions. The table
below uses the repeat controls. The long decode probe requested a Python
LRU cache implementation after 31,541 input tokens and stopped at 256
generated tokens.

| Decode measurement (tok/s) | 64-row | Matrix | 64-row + MTP | Matrix + MTP |
| --- | ---: | ---: | ---: | ---: |
| Median of 21 short-prompt probes | 41.7 | 42.5 | 42.0 | 48.4 |
| Aggregate over those probes | 41.9 | 42.6 | 42.4 | 49.2 |
| Single long-prompt probe | 33.8 | 33.8 | 39.2 | 45.6 |

These figures check for decode regressions. The matrix kernels run only
during prefill. Changes in desktop load and the generated sequence can
affect throughput, especially with speculation.
