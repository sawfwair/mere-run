# Fish Realtime1-Mini

`speech-fish-realtime1-mini-atd` detects speech turns and interruptions.
`speech-fish-realtime1-mini-thinker` answers a spoken question with text.
You can install either checkpoint independently.

## Example to adapt

```bash
mere.run model pull speech-fish-realtime1-mini-atd --accept-model-license
mere.run speech realtime --input conversation.wav

mere.run model pull speech-fish-realtime1-mini-thinker --accept-model-license
mere.run speech realtime --model speech-fish-realtime1-mini-thinker --input question.wav
```

## Controls and variants

ATD emits JSON lines every 320 ms of audio. Use `--live` for the macOS
microphone. Set `--playing` for a clip recorded entirely during playback.
Thinker accepts `--system`, `--temperature` and `--max-tokens`. Add
`--atd-model speech-fish-realtime1-mini-atd` for one reply per committed
turn. Include a pause after the last question so the detector can commit it.

Use `--resident` instead of `--input` to keep the selected models loaded.
After the `ready` line, send one JSON line such as `{"input":"call.wav"}`
per recording. Each recording has independent history and ends with
`done` or `error`. Close stdin to unload. With both models, detection runs
while Thinker answers. Use `--paced` for real-time file replay or `--live`
for microphone questions on macOS.

## Sources and validation

Built with Fish Audio. Review the Fish Audio Community License 1.1 for
[ATD](https://huggingface.co/fishaudio/realtime1-mini-atd) and
[Thinker](https://huggingface.co/fishaudio/realtime1-mini-thinker).
Downloads are about 9.73 GB and 72.36 GB respectively. The Swift runtime
packs Thinker's routed experts to four bits. Use `--expert-cache DIR`
to reuse them across launches. Allow about 18.1 GB of extra disk space.
Keep the original checkpoints available. Ordinary file mode scans the
whole recording before loading Thinker to reduce memory use.
