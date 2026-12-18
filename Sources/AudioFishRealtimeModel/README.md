# Fish Audio Realtime1-Mini

Built with Fish Audio. The native Swift/MLX runtime consumes the ATD and
Thinker safetensors directly. Both use the Qwen hybrid backbone shared with
DRAMA-3. ATD uses its dense feed-forward path and tied embeddings. Thinker
packs the routed expert banks to affine Q4/group 64 or reads a verified
bank from the optional disk cache. It uses its own output head. The
optional MTP draft head is unused.

The two frontends deliberately differ. ATD retains PCM overlap, a rolling
300-frame calibrated mel window, and a persistent language cache. Thinker
uses clip-relative normalization and a causal sliding window. See the
[speech runtime](../../docs/runtime/speech.md) for invocation and limits.

The resident CLI keeps the weights while resetting detector state and
Thinker history between recordings. In paired mode `FishTurnWorker`
owns ATD and its MLX streams. It sends complete segments to one ordered
reply loop. During paced and microphone input, only the synchronous
detector step holds the frame lock. Thinker checks that lock between
prompt chunks and generated tokens.

## Reference checks

Run `swift test --filter FishRealtimeTests` for synthetic CPU coverage. For
`FishMetadataProbeTests`, set `FISH_REALTIME_REFERENCE_ROOT` to a directory
with two subdirectories named `atd` and `thinker`. From the revisions in
`FishRealtimeResources.swift`, place the config and safetensors index in each,
plus `examples/reference_chunks_preroll4.jsonl` in ATD and `tokenizer.json` and
`tokenizer_config.json` in Thinker. The checks compare parameter names, replay
the reference probabilities, and round-trip a ChatML turn without weights.
