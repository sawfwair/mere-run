# MereRunLFM3Model

This internal target runs Liquid's LFM3-1.7B and LFM3-VL-2B QAD checkpoints
and the matching Q4_0 DFlash2 drafters. Core owns installation, tokenization,
chat formatting, image decoding and streaming. This target owns tensor layout,
the hybrid language stack, the vision tower, draft selection and per-request
verification state.

The verification tree has a confirmed root. A node can see its own path and
the committed prefix. Attention, position indices, the short convolution,
sampling penalties and cache commits must all use that same path. Only the
target chooses output tokens. A proposed child is reusable when its token
equals the target's choice. A miss starts the next block with that choice.

MLX handles prefill on every device. On supported M5 Macs the same packed
Q4 matrices back the Metal decode loop. Its Q6_K output projection uses the
same rounded weights as the target embedding. The draft shortlist can be
requantized because the target always scores the full vocabulary. The
portable MLX verifier also handles sampling that needs full distributions.

## Run the checkpoint tests

Point these variables at complete local bundles after accepting the model
license. The regular tests skip checkpoint-dependent cases without them.

```bash
export MERERUN_TEST_LFM3_ROOT=/path/to/LFM3-1.7B
export MERERUN_TEST_LFM3_VL_ROOT=/path/to/LFM3-VL-2B
export MERERUN_TEST_MLX_DEVICE=gpu
swift test --filter LFM3
MERERUN_TEST_LFM3_LONG=1 swift test --filter LFM3CheckpointTests/testLongDocumentRetrieval
```

Use `MERERUN_TEST_LFM3_LONG=full` for the two larger target-only contexts.
The 262k case requires substantially more memory. For a warm decode
comparison, run `MERERUN_TEST_LFM3_BENCH=6 swift test -c release --filter
LFM3CheckpointTests/testDecodeThroughput`. Sample zero warms both paths.
The test alternates tree and serial verification on the same loaded
weights. It reports matching token prefixes, rounds and decode time.
For separate process startup and target-only loading costs, compare the
CLI's `--stats` output with and without `MERERUN_LFM3_DFLASH2=0`.
