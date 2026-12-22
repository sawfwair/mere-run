# LFM3 chat adapter

This directory binds LiquidAI's LFM3-1.7B and LFM3-VL-2B QAD releases to
the managed model store and the shared native chat interface. Each installation
mounts the matching target and DFlash2 GGUFs beside the root tokenizer and
configuration. The vision model also mounts a projector under `target/`.

Keep prompt formatting, media decoding and chat transport semantics here.
`MereRunLFM3Model` owns checkpoint parsing, inference, speculative verification
and sampling. The two releases share tokenizer behavior with LFM2, including
the whole-token lookup before BPE merges.
