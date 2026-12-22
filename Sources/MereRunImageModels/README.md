# MereRunImageModels

Image model layers, typed checkpoint configuration, and the shared VAE.

- `Flux2/Transformer/` owns FLUX.2 model computation and position embeddings.
- `Flux2/Flux2KleinConfigs.swift` owns typed checkpoint configuration.
- `ZImage/Transformer/` owns ZImage blocks, caches, and coordinate handling.
- `ZImage/` owns typed configuration and the sparse-attention admission policy.
- `QwenImage21/` owns the single-stream transformer, prefix cache, and RGBA VAE.
- `KandinskyImageSR/` owns the baked image upscaling transformer and tiled inference.
- `Idol/` owns native image-to-Gaussian computation and the shared DINOv3 tower.
- `VAE/` owns shared image encoding and decoding tensors.

This library depends on MLX and `MereRunTensor`. Core owns model loading,
tokenization, generation stages, LoRA orchestration, and image-file output.
Keep filesystem and CLI concerns outside the model layers.
