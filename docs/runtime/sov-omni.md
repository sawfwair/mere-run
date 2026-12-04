# SOV-Omni-1-Mini

SOV-Omni answers questions about English speech and can return a tool call.
mere.run runs the Whisper encoder, audio projector, and Gemma 4 31B decoder
locally with Swift and MLX. The model takes audio and text and returns text or
tool calls. Use a separate text-to-speech model to speak the reply.
[Salesforce model card](https://huggingface.co/salesforce-sovereign-intelligence/SOV-Omni-1-Mini)

## Run a spoken prompt

The original checkpoint contains 62.8 GB of BF16 weights. Install it explicitly.

```bash
mere.run model pull omni-chat-sov-omni-1-mini
mere.run text chat --model omni-chat-sov-omni-1-mini \
  --audio question.wav --prompt "Answer the question in the recording."
```

Add `--thinking` for questions that need extended reasoning. The default
context limit is 32,768 tokens for audio, text, and the reply together.

## Convert the weights to MLX

Use the installed BF16 checkpoint directory as the source. The converter
writes a separate checkpoint directory. Budget additional memory for the KV
cache and temporary arrays when you run it.

```bash
uv run scripts/convert-sov-omni-mlx.py \
  /path/to/sov-omni-bf16 /path/to/sov-omni-mixed
mere.run text chat --model /path/to/sov-omni-mixed \
  --audio question.wav --prompt "Answer the question in the recording."
```

All recipes preserve BF16 Whisper, the audio projector, and normalization
weights. The decoder uses affine groups of 64 weights. Sizes are estimated
from the released tensor index and include packed scales and biases.

| Recipe | Gemma precision | Weight storage |
| --- | --- | ---: |
| `mixed` (default) | Q8 tied embedding and output head, Q6 attention and FFNs in the first and last two blocks, Q4 middle FFNs | 21.8 GB |
| `q6` | Q8 tied embedding and output head, Q6 decoder projections | 26.7 GB |
| `q4` | Q4 tied embedding and output head and decoder projections | 18.6 GB |

Use `--recipe q6` or `--recipe q4` to convert another candidate. Measure
actual memory and speed at your intended context length. To compare speech
quality against BF16, use the same recordings, prompt, reasoning setting, and
greedy sampling with `--temperature 0`. Check spoken identifiers and
corrections, multi-turn recall, multi-step answers, and exact tool arguments.
Record time to first token and decode throughput separately.

Whisper and the projector account for about 1.4 GB of the released weights.
Salesforce trained the projector on its adapted Whisper encoder. A different
encoder produces a different representation and needs a retrained projector
and a fresh speech evaluation. Preserve that pair for decoder comparisons.
[Ultravox training code](https://github.com/fixie-ai/ultravox)

## Serve the chat API

```bash
mere.run api serve --engine text-chat-gemma4 --model /path/to/sov-omni-mixed
```

Use model `omni-chat-sov-omni-1-mini` in a request to
`/v1/chat/completions`. Send one audio part per message. Use
`input_audio` with base64 WAV or MP3 data, or use `audio_url` with a file URL
on the server's machine. Include prior turns and tool results in the
conversation to continue it.
