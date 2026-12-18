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
LoRA and constrained JSON are unavailable.

## Native Metal and speculative decoding

For short text requests on Apple GPU family 9 or newer, try the experimental
Metal decoder and the checkpoint’s built-in multi-token prediction head.

```bash
MERERUN_NEMOCHONK_NATIVE_METAL=1 MERERUN_NEMOCHONK_MTP=1 \
  mere.run text chat --model vision-chat-nemochonk-nano-95b-a7b \
  --prompt "Explain tides." --max-tokens 256 --temperature 0 --stats
```

Set `MERERUN_NEMOCHONK_MTP=0` for the target alone. Both switches default off.
The CLI defaults to 2,048 new tokens. Use a smaller `--max-tokens` value
or set `--context-size 2048` to leave room for the prompt.
Images and requests with a combined prompt and generation budget
above 2,048 tokens use MLX. Switching backends reloads the model.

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
