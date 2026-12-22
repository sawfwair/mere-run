# LFM3-1.7B with DFlash2 (Liquid AI)

Use `text-chat-lfm3-1.7b-qad-4bit` for text and function calls. The managed
bundle includes the tokenizer, QAD 4-bit target and matching DFlash2 drafter.
Review the [LFM Open License](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/LICENSE)
before accepting the terms for the model and drafter.

## Example to adapt

Start with a task whose result you can test. For this example, check the
function with an empty list, duplicate values and an already sorted list.

```bash
mere.run model pull text-chat-lfm3-1.7b-qad-4bit --accept-model-license
mere.run text chat --model text-chat-lfm3-1.7b-qad-4bit \
  --prompt "Write a Python function for merge sort and explain its time complexity." \
  --no-thinking --seed 42 --max-tokens 1024 --stream --stats
```

## Controls and variants

Thinking starts enabled. Remove `--no-thinking` and increase the output budget
to leave room for reasoning. For reproducible comparisons, keep the model,
prompt, seed and sampling settings fixed. Use `--temperature 0` for greedy
decoding. Check tool names and arguments before approving actions.

The target verifies up to 15 draft tokens in one pass. Only confirmed tokens
reach the stream. `--stats` reports the backend, verification rounds and
accepted proposals on stderr. Repeat the command with
`MERERUN_LFM3_DFLASH2=0` to measure the target alone. To reproduce Liquid's
draft shortlist, set `MERERUN_LFM3_FREQUENCY_TABLE` to your local
`token_freq_mix.npy` path and check for `ranking=frequency` in `--stats`.

For tools, use a separate argument for each field. Document any required
command syntax and leave room for reasoning. This local check uses synthetic
tools and never executes a proposed command.

```sh
mere.run model benchmark tool-calls --models text-chat-lfm3-1.7b-qad-4bit \
  --prompt-profile documented --thinking --max-tokens 4096 --json
```

The model supports up to 262,144 tokens. When prompt plus requested output
exceeds 32,768 tokens, the runtime uses the target alone. For image input,
see `mere.run guide --model vision-chat-lfm3-2b-qad-4bit`.

## Sources and validation

Local tests on an Apple M5 Max compared seeded generation with and without
drafting, retrieved values from long documents and checked a tool round trip.
Acceptance and speed depend on the prompt.

- [LFM3-1.7B model card](https://huggingface.co/LiquidAI/LFM3-1.7B)
- [Text draft weights](https://huggingface.co/LiquidAI/LFM3-1.7B-DFlash2-GGUF)
- [Liquid AI's DFlash2 explanation](https://www.liquid.ai/blog/lfm3-dflash2)
