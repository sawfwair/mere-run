# Nemotron Decision 8B on Apple M5 Max

This comparison uses the pinned NVIDIA Nemotron 3.5 Decision 8B NVFP4 checkpoint
at revision `ef1a265d1bb1cf78685ef48cf249a9e3e0b28535`. The Apple M5 Max had a
40-core GPU and 128 GiB of unified memory. It ran macOS 27.2.1 on AC power. Both
versions used Swift release optimization, MLX 0.32.4, the same requests
and the same weights. We measured the native implementation in a working tree
based on `3e90ca34`. The results below describe that build. The JSON record
includes the Swift source hashes and the exact MLX and Metal library revisions. The full checkpoint matched the SHA-256 digest of the pinned
model file. The benchmark verified the vendored MLX Metal library before each run.
A preliminary comparison using a SwiftPM-generated shader was excluded because its
probabilities differed from the archived native responses.

A decision is one answered question. The runtime generates no output tokens. The
warm table reports questions per request divided by median request time. Each row
compares the earlier native implementation to the optimized one within the
**same** attention layout. The [JSON results](./receipts/nemotron-decision-m5-max-2026-12-17.json) include paired
timings, source and checkpoint hashes, memory and accuracy checks.

## Warm throughput

The three-question invoice request improved by **52.5% in independent mode** and
**21.6% in shared mode**. The highest median rates across the tested requests were
8.29 decisions/s in independent mode (8 questions) and 15.38 decisions/s in shared
mode (32 questions).

| Request | Questions | Layout | Input tokens | Before, decisions/s | After, decisions/s | Speedup | After, ms/request |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Invoice | 3 | Independent | 421 | 5.37 | 8.19 | 1.52× | 366.3 |
| Invoice | 3 | Shared | 287 | 9.53 | 11.60 | 1.22× | 258.7 |
| One yes/no check | 1 | Independent | 140 | 5.38 | 7.41 | 1.38× | 135.0 |
| One yes/no check | 1 | Shared | 140 | 5.39 | 7.29 | 1.35× | 137.1 |
| Eight questions | 8 | Independent | 1,144 | 5.20 | 7.94 | 1.53× | 1,007.2 |
| Eight questions | 8 | Shared | 675 | 10.66 | 13.25 | 1.24× | 603.8 |
| Longer ticket | 3 | Independent | 1,789 | 1.46 | 1.73 | 1.19× | 1,736.1 |
| Longer ticket | 3 | Shared | 743 | 3.33 | 4.17 | 1.25× | 719.2 |
| Delivery checks | 8 | Independent | 1,150 | 5.24 | 8.29 | 1.58× | 964.5 |
| Delivery checks | 8 | Shared | 646 | 11.08 | 14.18 | 1.28× | 564.2 |
| Delivery checks | 16 | Independent | 2,302 | 5.24 | 8.29 | 1.58× | 1,929.1 |
| Delivery checks | 16 | Shared | 1,222 | 12.57 | 15.32 | 1.22× | 1,044.1 |
| Delivery checks | 32 | Independent | 4,616 | 5.14 | 7.56 | 1.47× | 4,233.6 |
| Delivery checks | 32 | Shared | 2,384 | 12.92 | 15.38 | 1.19× | 2,080.0 |
| Delivery checks | 64 | Independent | 9,242 | 5.06 | 7.30 | 1.44× | 8,765.9 |
| Delivery checks | 64 | Shared | 4,706 | 12.42 | 14.57 | 1.17× | 4,392.7 |

The earlier standalone benchmark recorded 4.97 decisions/s independent and 8.70
shared on the invoice case. The speedups here use fresh, interleaved measurements
of the earlier implementation on the same machine.

The invoice case combines a routing choice, an invoice check and an urgency score.
The single check uses the same ticket. The eight-question request adds five
checks. The longer ticket uses the original three questions with 523 state tokens.
The four delivery requests share a 72-token state. Each larger panel keeps the
earlier questions and adds new yes/no checks.

In the independent layout each question has its own state and can affect that
state. In the shared layout the state attends only to itself. The layouts can give
different answers, even for one question. See the [runtime guide](../runtime/nemotron-decision.md) for input format and layout selection.

The number of rows can affect rounding even when questions cannot attend to one
another. In both builds, expanding the delivery panel from 16 to 32 questions
changed 14 of the first 16 shared probabilities. The largest shift was 0.035 and
none crossed the 0.5 threshold. All 16 independent probabilities stayed the same.
Each speed comparison uses identical inputs within a layout.

For the three-question invoice request, the runtime reached 89.1% of a local
matrix-only estimate of 9.19 decisions/s independent and 86.1% of the 13.47
decisions/s shared estimate. The estimate applies the measured rates of
4096-square multiplications (15.66 TFLOP/s with SIMD staging and 58.63 TFLOP/s
with accelerated BF16) to the corresponding projection weights, allowing for the
rows skipped in the last layer. Attention, activation rounding, tokenization and
dispatch costs are excluded. Larger or smaller matrices can have different rates.
The estimates describe the arithmetic used here and do not set a hardware limit.

## Sustained throughput

The 32-question delivery request reached **7.38 decisions/s independent** and
**14.38 shared**. At 64 questions the rates were 7.37 and 13.87. The
three-question invoice request sustained 7.32 and 10.53, respectively. For
planning a continuous workload, use the results in this section.

A separate run kept just the optimized operation loaded. After two warmups, one
caller sent identical requests back to back for at least 60 seconds, finishing the
last request. Each rate divides all answered questions by the full elapsed time.
The 654 requests produced 6,250 answers. Every encoded response matched the
earlier implementation. These rates include that comparison and exclude load time.
Both layouts use the same delivery state and question counts. Other clients had to
account for at most 1% of the sampled Metal time in each run. We applied this
extra criterion after the initial four cases exposed activity between the idle
checks. We kept the first qualifying run for each row, regardless of its speed.

| Request | Layout | Questions per request | Requests | Decisions | Seconds | Decisions/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Invoice | Independent | 3 | 147 | 441 | 60.24 | 7.32 |
| Invoice | Shared | 3 | 211 | 633 | 60.09 | 10.53 |
| Delivery checks | Independent | 8 | 55 | 440 | 60.71 | 7.25 |
| Delivery checks | Shared | 8 | 98 | 784 | 60.09 | 13.05 |
| Delivery checks | Independent | 16 | 28 | 448 | 60.72 | 7.38 |
| Delivery checks | Shared | 16 | 53 | 848 | 60.19 | 14.09 |
| Delivery checks | Independent | 32 | 14 | 448 | 60.72 | 7.38 |
| Delivery checks | Shared | 32 | 27 | 864 | 60.07 | 14.38 |
| Delivery checks | Independent | 64 | 7 | 448 | 60.77 | 7.37 |
| Delivery checks | Shared | 64 | 14 | 896 | 64.62 | 13.87 |

The runner excluded 7 one-minute intervals from this table. This includes the two
initial measurements that exceeded the one percent limit despite passing the
checks at the start and end. CPU and GPU activity had to meet the same limits
before and after each interval. Across the ten accepted intervals, other clients
accounted for 0.01% to 0.32% of the cumulative Metal time measured in samples
inside the timer boundaries. This counter is separate from the system GPU
utilization reading. Each row represents one uninterrupted interval. Weights stay
resident and the runtime repeats tokenization and inference on every call.

## What was timed

One caller issued one JSON request at a time. The timer covered request decoding,
prompt construction and tokenization, model evaluation, reading the probabilities
back from the GPU, and sorted JSON response encoding. It excluded file reads for
the request, process startup and model loading. The operation reused its weights
and recomputed every decision. The paired benchmark kept two operations resident
for alternating comparisons.

In a separate run the optimized operation alone peaked at 8.89 GiB of active MLX
allocations across the four original workloads. The earlier standalone benchmark
peaked at 7.54 GiB. Both measurements exclude the reusable MLX buffer cache.

After two warmups per build, workload and layout, the runner alternated both the
build order and the layout order. Each of the four original workloads has 12
measured pairs per layout. Each delivery panel has six. The runner required six
GPU utilization readings below 10%, at least 80% idle CPU and AC power. It checked
idle conditions between timing blocks and repeated blocks that failed the load
checks. The runner retained 288 timed requests in 40 blocks and excluded 5 blocks.
Other clients accounted for at most 0.949% of the sampled Metal counter deltas in
any retained block. macOS reported nominal thermal state for 272 retained timed
requests and fair for 16. Each timed block also required other clients to account
for at most 1% of accumulated Metal counter changes, including samples taken
during inference. Short background tasks may still affect a measurement.

The preliminary paired test used idle checks at both ends of each block. On the
64-question independent test its median was 6.03 decisions/s, below the later
one-minute rate. We repeated the full timing panel with the in-run counter check
and use only that repeat in the warm table. Each output also had to match the
first pass.

Fresh CLI processes took a median of 1.34 s independent and 1.28 s shared for the
three-question invoice request. The earlier executable took 3.03 s and 2.29 s,
respectively. These six paired samples per layout include process startup, model
loading and file I/O with a warm filesystem cache.

## Numerical checks

Across 100 request and layout combinations, all 562 answers and 1,664 reported
probability values matched the original Swift runtime exactly. The comparison also
checked scores, confidence, legends and usage. Cases included multilingual and
escaped text, ambiguous choices, 256 options and inputs on both sides of matrix
dispatch thresholds.

### Labeled ticket check

The comparison includes 24 synthetic support tickets with answer keys written
before inference. Each ticket asks for a team, whether the sender wants a refund,
whether they request a phone call, and the number of attachments. The tickets
include negation, French and Spanish. The check uses the selected team, a 0.5
threshold for yes/no questions and the nearest integer to the expected score for
the attachment count.

| Layout | Team | Refund | Call | File count | Total, before | Total, after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Independent | 24/24 | 24/24 | 24/24 | 24/24 | 96/96 | 96/96 |
| Shared | 23/24 | 24/24 | 24/24 | 24/24 | 95/96 | 95/96 |

For example, a customer reports an empty box and asks for a refund. The answer key
assigns the missing parcel contents to delivery. Independent mode selected
delivery and shared mode selected billing. Both builds made the same choices. The
scores apply only to this small synthetic set.

### Long-context retrieval

A synthetic archive placed a fact about a purple kite in the middle of repeated
filing records. Both layouts selected purple at 65,536 tokens. At 131,072 tokens
both selected red, with probabilities of 0.282 in independent mode and 0.293 in
shared mode. The original implementation returned exactly the same answers and
probabilities on this full-length case. Peak active MLX allocations fell from
44.82 to 16.03 GiB in independent mode and from 44.82 to 18.62 GiB in shared mode.

A second 131,072-token archive replaced the repeated sentence with 4,664 distinct
warehouse records and kept the same question and answer key. Both layouts
correctly selected purple. These retrieval runs used a separate 8 GiB reusable
buffer cache limit. They are excluded from the timing table and the main
comparison counts.

This comparison measures agreement between the native implementations. Accuracy on
a representative production dataset and numerical agreement with NVIDIA GPU
inference remain unverified.

## Why it is faster

- Independent reads can share projection dispatches up to 1,365 rows. Each
  keeps its own state, position origin and attention slice. The bound keeps
  the FP8 key and value projections on the same MLX reduction algorithm.
- The Metal projection kernel stages packed NVFP4 groups with their original
  scales. It uses the same BF16 staging and FP32 accumulation order. Smaller
  final tiles avoid work on rows beyond the end of the input.
- FP8 weights are decoded once. Matching projections reuse rounded input
  activations. The last layer skips unused rows after full attention, with
  enough padding to preserve the original matrix multiplication algorithm.
- The loader reads only 256 candidate rows from the output head. The tokenizer
  uses the released vocabulary to recover byte-pair ranks. A checkpoint test
  checks every rank against the supplied merge table.

A faster dense BF16 substitution for the NVFP4 projections changed individual
values after rounding. The optimized path keeps the original accumulation order.
