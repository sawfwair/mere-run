# SOV-Omni-1-Mini (Salesforce)

`omni-chat-sov-omni-1-mini-mixed` answers questions about English speech and returns
text or tool calls. Its Whisper encoder and Gemma 4 decoder run locally.

## Example to adapt

```bash
mere.run model pull omni-chat-sov-omni-1-mini-mixed
mere.run text chat --model omni-chat-sov-omni-1-mini-mixed \
  --audio question.wav --prompt "Answer the question in the recording."
```

## Controls and variants

With `--audio`, Apple Silicon Macs with at least 64 GiB of unified memory
select the mixed checkpoint when you omit `--model`.

Use `--thinking` for multi-step reasoning and `--temperature 0` for repeatable
comparisons. The managed mixed weights occupy 21.82 GB. Select
`omni-chat-sov-omni-1-mini` for the original 62.8 GB BF16 weights. To use
a locally converted checkpoint, pass its folder to `--model`.

## Sources and validation

- [Salesforce model card](https://huggingface.co/salesforce-sovereign-intelligence/SOV-Omni-1-Mini)
- [Sawfwair mixed checkpoint](https://huggingface.co/Sawfwair/SOV-Omni-1-Mini-MLX-Mixed)
- [Native runtime and quantization recipes](https://github.com/sawfwair/mere-run/blob/main/docs/runtime/sov-omni.md)
