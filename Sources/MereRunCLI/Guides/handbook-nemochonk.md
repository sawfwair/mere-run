# Mistral NemoChonk Nano 95B-A7B Preview

## Purpose

Run local text and image chat with the original Mistral checkpoint in Swift and MLX.

## Start here

Review [Mistral’s license](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/734979ee6f2e51b194a223139ce58b00f7a6dde2/LICENSE.md) before passing the acceptance flag. Plan for a 63.4 GB download. The catalog estimates an 80 GB memory floor
and recommends 96 GB of unified memory. The runtime keeps the packed
experts resident. Memory use increases with prompt length.

## Example to adapt

```bash
mere.run model pull vision-chat-nemochonk-nano-95b-a7b --accept-model-license
mere.run text chat --model vision-chat-nemochonk-nano-95b-a7b --prompt "Explain the phases of the Moon." --reasoning-effort 0
```

## Controls and variants

Add `--image photo.jpg` to include a local image. Use `--reasoning-effort`
with 0 for low, 0.5 for high (default), or 1 for max. The default context
is 8,192 tokens. Increase `--context-size` when needed. The architecture
allows 1,048,576 tokens. Full-context memory use and speed remain untested.
LoRA, constrained JSON and speculative decoding are unavailable.

## Iterate and review

Start with a short prompt and check the response before increasing the context.
Review tool calls before approving them.

## Read this guide offline

```bash
mere.run guide --model vision-chat-nemochonk-nano-95b-a7b
```

## Covered models

- `vision-chat-nemochonk-nano-95b-a7b`

## Sources and validation

Read the [model card and license](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
before downloading. A short local text generation passed on a 128 GB Mac.
Output parity and the minimum memory requirement remain unverified.
