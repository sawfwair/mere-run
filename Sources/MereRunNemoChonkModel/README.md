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
The target decoder ignores the speculative MTP head.

See [Mistral's implementation](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia).
Core owns Tekken v15, chat formatting, image decoding and generation.
