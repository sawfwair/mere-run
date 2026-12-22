# Kandinsky ImageSR 2.0 (Kandinsky Lab)

## Purpose

Enhance or enlarge an image with native Swift and MLX.

The `image-kandinsky-imagesr-2` checkpoint takes about 8.1 GB on disk.

## Example to adapt

Double the width and height of a photo and save the result as a PNG.

```bash
mere.run model pull image-kandinsky-imagesr-2
mere.run image upscale ./photo.png --scale 2 --output ./photo-2x.png
```

In macOS Studio, select **Upscale image** in the Command Console.

## Controls and variants

Use `--scale 1` to keep the original dimensions, `--scale 2` to double them, or
`--scale 4` to quadruple them. The default is `4`. Set `--creativity` from
`0` through `8` to change the amount of detail the model adds. Start at the
default of `4` and compare the result with the source image at the same zoom.

Use `--model-path` to load a local copy of the published BF16 snapshot. The
command prints the output path and dimensions as JSON. Use `--quiet` to
suppress tile progress on stderr.

## Sources and validation

The managed model uses the official baked BF16 transformer and the FLUX.1-schnell
VAE. Synthetic tests cover transformer math and tile blending. Image quality
and memory use with the released checkpoint remain unverified.
[Pinned Kandinsky ImageSR 2.0 snapshot](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0/tree/124c46dec91d01085e2f13cb791bb8ca04ff5722)
