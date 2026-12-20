# Native FLiTo Image to 3D

## Purpose

Use `mere.run vision image-to-3d-flito` to turn one object photo into a
view-dependent 3D Gaussian splat. Use a new output directory for each run.

## Example to adapt

Review [Apple's research license](https://huggingface.co/apple/FLiTo/blob/main/LICENSE)
before installing the model. If you accept its terms, install the one-step
checkpoint and its two dependencies, then run locally.

```bash
mere.run model pull image-3d-flito-1step --accept-model-license
mere.run vision image-to-3d-flito ./chair.png --output ./chair-flito --format both --mesh --seed 42 --json
```

## Controls and variants

Transparent PNGs give you control over the silhouette. On opaque photos,
Apple Vision selects the foreground. Use `--already-framed` to skip selection
and cropping. The runtime pads the image to a square and resizes it to 518 pixels.

The default model is `image-3d-flito-1step`. For a four-step sample, install
`image-3d-flito-4step-mfinit` or `image-3d-flito-4step-dmdinit` and pass the
same ID to `--model`. Each checkpoint fixes the step count and network.
`--seed` selects the MLX noise stream. Add `--dry-run` to verify the image
header and checkpoint files and print a JSON plan without running inference.

The default `--format ply` writes full-precision `object.ply`. Use `--format spz`
for the smaller, quantized `object.spz` or `--format both` for both files.
Both store third-degree spherical harmonics. In macOS Studio, select
**3D ▸ From image ▸ FLiTo Gaussian splats** and drag the result to orbit.

Add `--mesh` for a vertex-colored `object.glb`. It uses the generator's voxel
and mesh decoders and native marching tetrahedra. Topology can differ from
the reference demo's fine-tuned voxel decoder and FlexiCubes.

Check `input.png` for the framing used by the encoder. The run records
the input, model and output hashes in `manifest.json`.
Without `--json`, the command prints the path to that manifest.

## Sources and validation

All three released checkpoints have been tested on an M5 Max. Compare
the back and sides as well as the input view. A model may repeat a front
detail on an unseen surface.

- [FLiTo project](https://apple-aiml-research.github.io/ml-flito/)
- [Apple checkpoints](https://huggingface.co/apple/FLiTo)
- [Reference implementation](https://github.com/apple-aiml-research/ml-flito)
