# Ideogram 4.6 Dev (Ideogram)

Use `image-ideogram4-6-dev` or `image-ideogram4-6-dev-mlx-8bit` to generate an image from text or edit a set of
ordered references on Apple Silicon. The native Swift runtime loads the
publisher's BF16 checkpoint and runs 12 denoising steps at CFG 1.

## Install

Accept the model agreement on Hugging Face and configure an access token before
downloading. [Ideogram 4.6 Dev model agreement](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev)

```bash
mere.run model pull image-ideogram4-6-dev --accept-model-license
```

The managed download uses about 35 GB of disk space.

## Example to adapt

For lettering, quote the exact words and describe where they appear.

```bash
mere.run image generate --model image-ideogram4-6-dev \
  --prompt 'A cream railway poster with the title "ATLANTIC" above a navy locomotive' \
  --width 1024 --height 1024 --seed 42 --output poster.png
```

For an edit, name the change and state which details to keep. When you supply
`--input`, that file is image 1. Subsequent `--ref-image` options follow in
command-line order.

```bash
mere.run image generate --model image-ideogram4-6-dev \
  --input poster.png --ref-image palette.png \
  --prompt "Recolor image 1 using image 2. Keep the ATLANTIC title and the layout." \
  --width 1024 --height 1024 --seed 42 --output recolored.png
```

## Controls and variants

The width and height set the output canvas. Each side must be a multiple of 16
and between 256 and 8192 pixels. The canvas can have up to 16,777,216 pixels and
an aspect ratio of up to 6:1. References share a 20,480-token budget after
resizing to a 32-pixel grid.

## Sources and validation

The BF16 runtime is experimental. Full-checkpoint image quality and latency
still need validation. The publisher's Magic Prompt LoRA and Snapback
compositing are pending. [Ideogram reference implementation](https://github.com/ideogram-oss/ideogram4.6)
