# Mistral NemoChonk Nano 95B-A7B Preview

## Purpose

Run local text and image chat with the original Mistral checkpoint in Swift with Metal or MLX.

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

Text and image requests on arm64 macOS with Apple GPU family 9 or newer
use Metal by default for up to 1,048,576 tokens, including image grids and
the output budget. Set `--context-size 1048576` to allow the full window.
The attention cache grows with the prompt and requested output. At the
full window it needs 11.25 GiB with MTP enabled, in addition to weights
and working memory. After 2,048 tokens each sparse attention layer selects
2,048 keys from the entire visible prefix. Scoring that prefix for every
query makes very long prompts expensive to process.

The first image request loads the vision encoder alongside the text decoder.
Each image contributes one token per 28 × 28 pixel cell after resizing,
plus one separator per row. The API preserves the order of text and images.

Metal enables speculative decoding by default. The built-in multi-token
prediction (MTP) head proposes up to two tokens per pass from a shortlist.
The target sampler checks each proposal against the full vocabulary.
Speed depends on the prompt and sampling settings.

Set `MERERUN_NEMOCHONK_MTP=0` to keep Metal and disable speculation.

```bash
MERERUN_NEMOCHONK_MTP=0 \
  mere.run text chat --model vision-chat-nemochonk-nano-95b-a7b \
  --prompt "Explain tides." --max-tokens 256 --stats
```

Set `MERERUN_NEMOCHONK_NATIVE_METAL=0` to force MLX. Older GPUs
use MLX automatically. Switching backends reloads
the weights. The loading message identifies the active backend.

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
