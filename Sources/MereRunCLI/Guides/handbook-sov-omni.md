# SOV-Omni-1-Mini (Salesforce)

`omni-chat-sov-omni-1-mini` answers questions about English speech and returns
text or tool calls. Its Whisper encoder and Gemma 4 decoder run locally.

## Example to adapt

```bash
mere.run model pull omni-chat-sov-omni-1-mini
mere.run text chat --model omni-chat-sov-omni-1-mini \
  --audio question.wav --prompt "Answer the question in the recording."
```

## Controls and variants

Use `--thinking` for multi-step reasoning and `--temperature 0` for repeatable
comparisons. The original BF16 weights occupy 62.8 GB. To use a locally
converted checkpoint, pass its folder to `--model`.

## Sources and validation

- [Salesforce model card](https://huggingface.co/salesforce-sovereign-intelligence/SOV-Omni-1-Mini)
- [Native runtime and quantization recipes](https://github.com/sawfwair/mere-run/blob/main/docs/runtime/sov-omni.md)
