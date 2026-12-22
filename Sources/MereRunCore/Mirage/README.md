# MIRAGE streaming inference

`MirageSession` accepts RGB frames with timestamps and an optional user message
per frame. It renders Kyutai's stream format, preprocesses frames, and greedily
generates a decision and optional reply. The session owns its text history and
Gated DeltaNet state.

`MereRunQwenModel` loads the released Qwen3.5 text and vision weights and runs the
parallel windowed cross-attention. Frame tokens enter the recurrent layers.
Full-attention layers cache only text and release the current frame's
cross-attention keys and values after each response.

The 4B checkpoint test checks silence before an event, a reply on the event
frame, and a forced follow-up about earlier frames.

```bash
hf download kyutai/mirage-Qwen3.5-4B \
  --revision 333be340a9ab7c27ec750ea2d8f3c0ad7b0d1ad6 --local-dir ./mirage-4b
MERERUN_MIRAGE_4B_CHECKPOINT=./mirage-4b swift test --filter MirageInstalledTests
```

Set `MERERUN_TEST_MLX_DEVICE=gpu` to run the test on Metal. The simpler
current-frame test uses the local checkpoint in `MERERUN_MIRAGE_CHECKPOINT`.

See [the CLI guide](../../../docs/runtime/vision.md#mirage-video-understanding) for supported checkpoints and usage.
