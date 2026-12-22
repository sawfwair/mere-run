# Dialog-DCN-1 1.7B (Core ML)

`speech-dialog-dcn-1-7b-coreml` (`faithful`, 2.7 GB) and
`speech-dialog-dcn-1-7b-coreml-small` (`imperceptible`, 2.2 GB) run PolyAI's
audio-native multiple-choice decision model entirely on the Apple Neural Engine
with zero Metal GPU contention.

## Example to adapt

```bash
mere.run model pull speech-dialog-dcn-1-7b-coreml
mere.run speech decide caller.wav --voice-turn --pretty

mere.run speech decide caller.wav \
  --question "Has the caller finished their turn?" \
  --option "The caller has finished; the agent should respond." \
  --option "The caller is still speaking or will continue."
```

## Controls and variants

Use `--voice-turn` to evaluate turn completion, addressee (agent vs bystander),
and vocal tone in a single ~90 ms Apple Neural Engine forward pass. Pass
`--input request.json` for multi-turn conversation history and custom question
batches, or `--preflight` to inspect token budgets without loading weights.

Use `--resident` to keep the model warm on the Apple Neural Engine and answer
one NDJSON request per stdin line (used by macOS Studio's **Chat ▸ Voice Router**
for live bystander and non-turn filtering). Pass `--decision-model
speech-dialog-dcn-1-7b-coreml` to `mere.run speech route` to enrich routed turns
with ANE tone and turn analysis alongside `SoundAnalysis`.

## Sources and validation

Apache 2.0. Converted from [PolyAI/Dialog-DCN-1-1.7B](https://huggingface.co/PolyAI/Dialog-DCN-1-1.7B)
by [typealias/Dialog-DCN-1-1.7B-CoreML](https://huggingface.co/typealias/Dialog-DCN-1-1.7B-CoreML).
Requires Apple silicon running macOS 15 or later; the first load compiles Core ML
artifacts for the local Neural Engine and caches them for fast subsequent starts.
