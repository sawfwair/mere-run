# Ming Image 0.2 Design Layer (inclusionAI)

Use `image-ming-design-layer` to separate a flat image into transparent PNG
layers. The managed checkpoint downloads about 20.5 GB. It runs locally on
Apple silicon.

## Example to adapt

```bash
mere.run model pull image-ming-design-layer
mere.run image decompose poster.png --num-layers 4 --output-dir poster-layers
```

## Controls and variants

For a precise split, use `--prompt` to describe each layer in front-to-back
order. Number each entry, for example `Layer 1: Logo, Layer 2: Background`.
Separate the entries with commas or line breaks. For character rigging, list
visible parts such as front hair, face, hands, clothing, and background in the
order they overlap. To extract
specific objects, pass one `--box x1,y1,x2,y2,label` per foreground layer.
Ming gets a final layer for the remaining background. Coordinates range from
0 through 999, with the origin at the top left.

The output directory contains the model's composite, a numbered PNG for
each layer, and a JSON manifest. Start at 512 resolution and switch to 1024
when you need more detail. The output keeps the input image's aspect ratio.

### macOS Studio

Open **Image > Layers**. Attach a source image, set a layer count, write a
plan, or use **Draw boxes**. In the result, switch between the source,
composite, and layer stack. In Layer stack, drag a visible part of a layer to
move it, including past the canvas edge. Studio saves layer positions with
the run. Drag a layer thumbnail into Finder or another app to copy the PNG.
Choose **Export > PNG** to flatten the visible layers at their edited positions.
Choose **Export > Photoshop (PSD)** to keep the pixel layers editable, including
hidden layers and content beyond the canvas edge.

## Sources and validation

The managed snapshot uses MLX affine quantization with 4-bit language
projections and 8-bit connector and diffusion projections. On a 128 GiB M5
Max, the managed checkpoint reproduced the six layers in inclusionAI’s
poster example at the 512 bucket and seed 42. The run took 120 seconds and
peaked at 21.7 GiB of process memory footprint. Larger buckets and more
layers can change the memory and time required.
[Original weights](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design-Layer) ·
[Managed MLX checkpoint](https://huggingface.co/mlx-community/Ming-Image-0.2-Design-Layer-4bit)
