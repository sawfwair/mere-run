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

On arm64 macOS with Apple GPU family 9 or later, set
`MERERUN_NEMOCHONK_NATIVE_METAL=1` for direct Metal text inference. Add
`MERERUN_NEMOCHONK_MTP=1` for one-token proposals from the bundled head.
Both switches default off. The MLX implementation handles images and
requests whose prompt plus permitted generation exceeds 2,048 tokens.
That boundary is the checkpoint’s dense attention budget. Beyond it the
MLX implementation ranks keys with the sparse indexer. Changing backends
releases the resident weights before loading the other representation.

`NemoMetalPlan` binds the weights once per load. Each session executes
four-, two- or one-row projections with the same accumulation order.
`NemoMetalAttention` holds three recurrent states per layer, an eight-row
convolution ring and BF16 KV. Absolute positions select the live prefix.
Prefill resets position zero and ignores the previous request’s storage.

MTP position i pairs the normalized target readout at i with the embedding
at i+1. During prefill only the draft KV projections run. For decoding the
head predicts one ID, then the backbone evaluates two causal rows in one
submission. The shared sampler consumes the first row. If the resulting ID
matches the proposal, the next step can return the second row directly.
Otherwise it overwrites the speculative state and KV at that position.
No draft logits enter sampling, penalties or logprob reporting.

## Validation

Set `MERERUN_NEMOCHONK_CHECKPOINT_ROOT` to check the pinned layout. The
optional `MERERUN_TEST_NEMOCHONK_METAL=1` test loads the original checkpoint
and compares six greedy generations with speculation between two target-only
controls. Set `MERERUN_TEST_NEMOCHONK_MLX=1` for the same prompts on MLX.
Run `swift test --filter NemoMetalTests` with sufficient unified memory.


See [Mistral's implementation](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia).
Core owns Tekken v15, chat formatting, image decoding and generation.
