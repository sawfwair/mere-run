# Ming Image 0.2 Design Layer

This runtime takes one flat image and a front-to-back layer plan. The first
decoded frame is the model composite. Each later frame is an independent
straight-alpha RGBA layer with the source image's aspect ratio.

- `MingVision.swift` prepares reference patches for the shared Qwen vision tower.
- `MingConditioner.swift`, `MingMLLM.swift`, and `MingConnector.swift` form the
  BailingMM2 image and language conditioning. The MLLM uses the shared routed
  expert projection.
- `MingTransformer.swift` and `MingLayerPipeline.swift` denoise the composite
  and layer latents together, conditioned on the reference latent.
- `MingVAE.swift` and `MingImageIO.swift` handle RGBA conversion and PNG encoding.
- `MingWeights.swift` applies typed configuration, checkpoint remapping, and
  strict parameter loading. The managed snapshot uses 4-bit MLLM projections
  and 8-bit connector and transformer projections.

The CLI owns argument parsing and bundle publication. Core owns the pinned
checkpoint and installation checks. See the [user guide](../../docs/runtime/image.md#decompose-an-image-into-layers)
for the command and Studio workflow.

The installation smoke route is `image decompose`. The offline gate covers
the request and Studio contracts. Model quality and peak memory need a
separate run with the real checkpoint on Apple silicon.
