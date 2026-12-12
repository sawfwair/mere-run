# Clef 2 native Q4 qualification

On December 11, 2026, the custom 39.70 GB pack scored **210/220 (95.45%)**
on the labeled validation set. Native BF16 scored **209/220 (95.00%)**.
There was no aggregate accuracy loss on this set. The one-question difference
is too small to establish a general advantage. The models agreed on 217
of 220 validation decisions and all 20 separate local probes.

| Suite | BF16 correct | Q4 correct | Same decision |
|---|---:|---:|---:|
| COPA | 99/100 | 100/100 | 99/100 |
| CB | 51/56 | 51/56 | 56/56 |
| BoolQ sample | 59/64 | 59/64 | 62/64 |
| Structured fields | 12/12 | 12/12 | 12/12 |
| Image colors | 4/4 | 4/4 | 4/4 |
| Video colors | 4/4 | 4/4 | 4/4 |

Q4 corrected BoolQ 1631 and COPA 48. It changed BoolQ 394 from correct to
incorrect. Validation log loss increased from 0.1300 to 0.1329. Mean total
variation was 0.00994, with a maximum of 0.2431 on COPA 48. Applications
using probability thresholds should check them on representative inputs.
The [measurement receipt](./receipts/clef-2-q4-qualification-2026-12-11.json)
includes probabilities for all three changed decisions.

## Footprint

An Apple M5 Max with 128 GiB of unified memory ran the checkpoints serially
using Metal and a Swift debug build. Each run processed 232 requests and
52,277 input tokens. Two complete Q4 runs produced identical API responses
across all requests, including their rounded probabilities.

| Measurement | BF16 | Q4 |
|---|---:|---:|
| Checkpoint payload | 113.87 GB | 39.70 GB |
| Peak process physical footprint | 75.39 GB | 30.93 GB |
| Peak MLX allocation | 71.74 GB | 27.47 GB |
| Suite including load | 285.2 s | 153.4 s |

Sizes are decimal GB. The process peaks come from macOS
`ri_lifetime_max_phys_footprint`. They include temporary allocations during
loading. These measurements do not establish minimum RAM requirements.
The two timings exclude time waiting for the scheduler and include disk I/O.
They are single runs with potentially different filesystem cache states.

## Method

Both runs use the native Swift/MLX `ClefDecisionOperation` and the same
[Cloudflare checkpoint](https://huggingface.co/Cloudflare/clef-2/tree/0fe0dd34811ce7402715d7f37ea48ae3147394df).
The baseline uses the original BF16 weights. This comparison isolates the
effect of packing in the native runtime. It does not establish parity with
the upstream Python implementation. Both runs apply the Transformers
RMSNorm offset in float32, including grouped residual streams. The gated
linear-attention norm has a direct scale.

The [converter](../runtime/clef.md#local-clef-2-q4-conversion) fits each
32-weight group independently. It compares standard MLX affine Q4 with
solutions initialized from that same assignment, the full min/max range,
and a 94% range centered on the midpoint. It alternates rounding the codes
and least-squares fitting of the scale and bias. The lowest squared error
wins after BF16 rounding. No evaluation inputs or labels enter this fit.

The original payload is 113,870,096,937 bytes and the converted payload
is 39,700,498,607 bytes, including the head, vision encoder, tokenizer and
configuration. Both counts exclude download caches and the local conversion
receipt. Of the original weights, 64.42 GB of routed experts and 40.96 GB of
n-gram rows use four-bit codes in the pack. Each group also has a BF16 scale
and bias. Unused multi-token prediction weights are omitted. Across 4,096
sampled rows per packed tensor (822,083,584 values), squared reconstruction
error fell 24.0% compared with MLX affine Q4 at the same group size. That
comparison measures weights only.

The [SuperGLUE validation splits](https://huggingface.co/datasets/aps/super_glue/tree/3de24cf8022e94f4ee4b9d55a6f539891524d646)
supply all 100 COPA and 56 CB examples plus the first 64 BoolQ examples
ordered by SHA-256 of the decimal example index. Each has one question.
COPA asks for the more plausible cause or effect. CB asks for entailment,
contradiction or neutrality. BoolQ uses the supplied passage and question.
These are custom prompts. The 220-question result is a pooled count, not
an official SuperGLUE score.

The separate probes use four structured requests with three questions
each, four solid-color images and four videos of four repeated frames each.
The media probes check color recognition and the input pipeline. They
do not test motion understanding. The scoring script uses the returned
choice, a 0.5 threshold on the true probability for `noul`, and the most
probable level for `score`. Total variation is half the sum of absolute
option-probability differences. Log loss uses natural logs and floors
probabilities at 0.00005 because the API rounds to four decimals. Timing
includes model loading and receipt writes. Peak MLX allocation excludes
memory-mapped files and other process memory.

## Reproduce

Follow the [conversion instructions](../runtime/clef.md#local-clef-2-q4-conversion)
first. From the repository root, run the following with the two checkpoints
available. The qualification test loads one checkpoint at a time.

```bash
study=$(mktemp -d)
hf download aps/super_glue --type dataset --revision 3de24cf8022e94f4ee4b9d55a6f539891524d646 \
  {copa,cb,boolq}/validation-00000-of-00001.parquet --local-dir "$study/data"
uv run --no-project --python 3.13 --with pyarrow --with pillow python \
  scripts/reference-parity/qualify_clef2.py prepare "$study"
swift test --filter Clef2Tests
for precision in q4 bf16; do
  checkpoint="$PWD/clef-2-mlx-q4"
  if [ "$precision" = bf16 ]; then checkpoint="$PWD/clef-2-bf16"; fi
  MERERUN_TEST_MLX_DEVICE=gpu MERERUN_TEST_CLEF2_ROOT="$checkpoint" \
    MERERUN_TEST_CLEF2_REQUESTS="$study/requests" MERERUN_TEST_CLEF2_OUTPUT="$study/$precision.json" \
    xcrun xctest -XCTest MereRunCoreTests.Clef2CheckpointTests/testDecisionSuiteOnGPUWhenProvided \
    .build/debug/MereRunCoreTests.xctest
done
python3 scripts/reference-parity/qualify_clef2.py compare "$study"
```
