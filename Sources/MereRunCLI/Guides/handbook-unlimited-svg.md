# Unlimited-SVG (Baidu)

Use `vision-vectorize-unlimited-svg` to redraw one raster image as editable SVG.
The model runs locally in Swift and MLX with the original BF16 weights.

## Example to adapt

```bash
mere.run model pull vision-vectorize-unlimited-svg
mere.run vision vectorize drawing.png --output drawing.svg
```

With `--output`, the command prints the saved file's path. Without that flag,
it prints the SVG to stdout. It checks the generated XML before writing output.

## Controls and variants

Pass `--model /path/to/checkpoint` to use a local original BF16 snapshot.
The runtime resizes the image to fit a 2048 × 2048 square and composites
transparency onto white before padding with gray.

The default temperature of zero selects greedy decoding. Set `--temperature`
above zero to sample. Set `--max-tokens` to choose a budget between one and
30,000 generated tokens.

## Sources and validation

mere.run pins checkpoint revision `b639846504cd82058351bd2db65da17c4a848b6c`.
The native loader checks tensor names, dimensions, and BF16 dtypes against the
released checkpoint. [Baidu Unlimited-SVG model card](https://huggingface.co/baidu/Unlimited-SVG)
