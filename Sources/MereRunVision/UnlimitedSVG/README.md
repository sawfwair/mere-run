# Unlimited-SVG inference

`UnlimitedSVGGenerator` decodes one raster image, composites transparency onto
white, and centers a bicubic resize on a gray 2048 × 2048 canvas. On macOS, it
applies the source image's EXIF orientation first. The generator passes the
image and the model's ` SVG:` instruction to the native MLX runtime.

The command extracts a complete SVG element and parses its XML before writing
it. The output preserves the markup the model generated.
