# FLiTo image-to-3D inference

The CLI and macOS Studio use `FLiToGenerator.generate` in `MereRun3D`. The
runtime consumes the [three released FLiTo students](https://huggingface.co/apple/FLiTo)
directly with Swift and MLX. It requires no Python installation or checkpoint
conversion. Apple licenses the weights for research use. See
[the model license](https://huggingface.co/apple/FLiTo/blob/main/LICENSE)
before installing. No checkpoint is included here.

## Weights and admission

`FLiToResources` in `MereRunCore` resolves a managed ID, a local root with
one generator, or the path to a specific generator in a multi-student root.
Managed downloads require `--accept-model-license`. Inference never pulls
missing files. All four files must match the pinned sizes and SHA-256 digests.

```text
root/
  flito_1step.ckpt           (or flito_4step_mfinit.ckpt or flito_4step_dmdinit.ckpt)
  LICENSE                    (from apple/FLiTo)
  dependencies/dinov2/model.safetensors
  dependencies/trellis-image-large/ckpts/ss_dec_conv3d_16l8_fp16.safetensors
```

The restricted PyTorch archive reader interprets the Lightning `state_dict`
as tensor records. It accepts inert training metadata without executing pickle
globals. Execution uses the pinned variant's architecture. Each stage loads
only its own tensors and materializes the result before releasing its weights.

## Pipeline

1. Snapshot the input, orient it, then use supplied alpha or an on-device
   Apple Vision mask. The crop keeps the original optical axis and aims for
   80% fill. `--already-framed` skips masking and cropping. Area resampling
   produces a 518 × 518 premultiplied RGBA tensor and a straight-alpha preview.
2. Concatenate DINOv2-L/14 register-model blocks 4, 11, 17 and 23, normalize
   their combined output, then append the learned RGBA patch features.
   All 1,374 tokens, including CLS and four registers, condition the sampler.
3. Sample 8,192 × 32 tokens from a seeded MLX normal draw. One-step and
   four-step MF use the EMA mean-flow transformer with 96 time tokens.
   Four-step DMD uses the EMA flow-matching network with adaptive normalization
   and cross-attention. Transformer weights run in FP16. RMS normalization
   applies its scale in FP32 before casting back. Euler updates stay in FP32.
4. LiTo's voxel queries predict a 16³ structure latent. The shared TRELLIS
   decoder yields 64³ logits. Select occupied cells in XYZ order from the ZYX
   volume. Both point heads alternate regular and shifted local attention.
5. Decode 64 Gaussians per cell. Emit chunked little-endian 3DGS PLY, quantized
   gzip SPZ v3, or both. LiTo conditions from +X with Z up. The exporter
   maps (X, Y, Z) to (Y, Z, X) for the Y-up viewer, rotates each covariance
   and transforms the degree-three spherical harmonics to the same frame.
   Studio reads the PLY comments or SPZ flags,
   evaluates directional color in Metal and applies LiTo's antialiasing
   filter with opacity compensation for subpixel Gaussians.
6. With `--mesh`, run the generator's mesh head and two sparse subdivision
   stages. Process one sparse kernel row at a time to limit memory use on
   large fields. Average shared SDF corners and displacements at resolution 256.
   Add a one-cell exterior layer to close surfaces at the volume boundaries.
   Extract triangles in the same export frame with `Asset3D/MarchingTetrahedra`.
   Color each vertex from the eight closest Gaussians weighted by opacity
   and inverse distance.
7. Hash the artifacts, write the manifest and publish the staged directory.
   Existing destinations are never overwritten.

## Scope and validation

The [reference implementation](https://github.com/apple-aiml-research/ml-flito)
uses a different foreground model for opaque images. The optional GLB uses
the generator's own occupancy grid and native surface extraction. The demo's
fine-tuned mesh occupancy checkpoint, FlexiCubes, experimental PBR path,
teachers and training are outside this runtime.

`swift test --filter FLiTo` runs synthetic numerical, storage, export, CLI and
Studio checks without model downloads. For the shared Metal preview, also run
`swift test --filter StudioGaussianSplatRendererTests`. The
[checkpoint comparison](../../../docs/qualification/flito-native-20261219/README.md)
includes held-out views, timings and memory measurements for all three
released students. See [the CLI workflow](../../../docs/runtime/vision.md#flito-object-splats).
