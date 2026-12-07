# Unlimited-SVG

Run `vision vectorize` to convert one raster image to an editable SVG. mere.run
runs the original 6.7 GB BF16 checkpoint locally in Swift and MLX.
[Baidu Unlimited-SVG model card](https://huggingface.co/baidu/Unlimited-SVG)

```bash
mere.run model pull vision-vectorize-unlimited-svg
mere.run vision vectorize drawing.png --output drawing.svg
```

In macOS Studio, choose **Vectorize image** in the Command Console.

Pass `--model /path/to/checkpoint` to use a local Hugging Face snapshot. The
managed download pins the model weights and tokenizer to
`b639846504cd82058351bd2db65da17c4a848b6c`.

Without `--output`, the command prints the SVG to stdout. With `--output`, it
writes the file and prints its path. The command checks that the model generated
a complete SVG element with well-formed XML before it writes any output.

The runtime preserves the image aspect ratio on a gray 2048 × 2048 canvas and
composites transparency onto white. The SVG coordinates describe that canvas.
The default temperature is zero for greedy decoding. Use `--temperature` to
sample, or `--max-tokens` to reduce the output budget from the 30,000-token default.

The implementation uses a single global view with 1,024 patches, 32 learned
row separators, and one view separator. The decoder attends to all earlier
positions over a context of up to 32,768 tokens.
