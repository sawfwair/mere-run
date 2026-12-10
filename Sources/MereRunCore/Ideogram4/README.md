# Ideogram4

Checkpoint loading and generation for the SDNQ uint4 Ideogram 4 stack and
the BF16 and MLX 8-bit Ideogram 4.6 Dev checkpoints. Shared transformer and latent
operations live in `MereRunImageModels/Ideogram`.

This module owns:

- managed-resource layout for `image-ideogram4-sdnq-uint4`
- Diffusers transformer and Qwen3-VL config decoding
- SDNQ linear, embedding, and Conv2d loading through `SDNQWeightsLoader`
- Qwen3-VL raw activation feature concatenation
- packed text/image sample construction with Ideogram role indicators and MRoPE
  position ids
- the Ideogram 4 flow transformer topology
- experimental Apple-Silicon fused QKV/AdaLN kernels, opt-in with
  `MERERUN_IDEOGRAM4_FUSED_KERNELS=1`; the exact portable graph remains the
  default until checkpoint-level end-to-end performance clears the release gate
- uniform-segment attention that avoids the redundant quadratic mask emitted
  by the supported single-sample packer
- positive/unconditional CFG denoising, scheduler presets, latent normalization,
  and Flux2-style VAE decode for `image generate`

Ideogram 4.6 Dev accepts ordered references and uses the distilled 12-step
sampler. The BF16 loader fuses the published split Q/K/V projections. The MLX
8-bit loader reads the packed group-64 transformer and uses the same BF16
Qwen3-VL text encoder and VAE. The older SDNQ checkpoint supports text-to-image.
