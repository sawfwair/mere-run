# Ideogram transformer

This module owns the shared Ideogram transformer, rotary positions, latent
normalization, and timestep schedule. Ideogram 4 uses conditional and
unconditional passes. Ideogram 4.6 Dev uses a single pass per step and packs
text, reference, and output image tokens into one attention sequence. The 4.6
path projects text and references once, reuses rotary embeddings, and uses
MLX scaled dot-product attention without a dense segment mask.

Model installation and generation live in `Sources/MereRunCore/Ideogram4`.
