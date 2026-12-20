# Glimmer 1.5 INT4 on an M5 Max

At 512 input tokens, **mere.run decoded 23.3% faster** than Meta’s
muse-inference server on the same Mac. Both used seven DFlash-2 proposals
per round. Across the six tasks, the native server had the higher median
on five. On the Swift cache task, Meta led by 0.34%.

Every request in this 512-token comparison reached its generation limit
during reasoning. The separate [checked-answer test](#time-to-a-correct-answer)
measures how long it took to get an actual answer. See the
[model setup](../runtime/text.md#glimmer-1-5-int4) and
[per-request results](./glimmer-1.5-m5-max-summary.json).

| 512 input, 512 output | Meta | mere.run | Change |
|---|---:|---:|---:|
| Median decode, tokens/s | 64.59 | 79.62 | +23.3% |
| Median prefill, tokens/s | 1,173 | 1,312 | +11.8% |
| Median first token, ms | 441 | 391 | −11.3% |
| End-to-end, tokens/s | 60.03 | 70.45 | +17.4% |

Each engine handled 18 requests. In the first set of three runs, Meta
measured 60.60 tokens/s, mere.run 79.20 and Meta 66.94. In reverse order,
mere.run measured 83.45, Meta 63.50 and mere.run 74.57. Removing any one of
the six tasks left a native decode advantage between 16.1% and 22.9%.

[Meta’s published M5 Max results](https://research.meta.ai/blog/muse-glimmer-1-5)
give 54.8 tokens/s for decode and about 1,500 tokens/s for prefill at 512
input tokens. The native rates here exceed that decode figure and fall short
of that prefill figure. The workloads differ. All percentage changes in the
tables compare the two servers measured here.

### Where the speed difference comes from

The native server spent about 55–56 ms per verification round on all
six tasks. It committed 3.16 tokens per round on the Swift cache question
and 5.35 on the probability question. That difference in how many draft
tokens survived helps explain why the same model decoded so much faster
on one task than the other.

Decode rates are medians of three requests per engine and task. The last
three columns describe mere.run. They show the pooled fraction of proposed
tokens accepted, total generated tokens divided by verification rounds and
the median of each request’s decode time divided by its round count.

| Task at 512 tokens | Meta tok/s | Native tok/s | Accepted | Tokens/round | ms/round |
|---|---:|---:|---:|---:|---:|
| Python intervals | 51.71 | 67.00 | 39.3% | 3.74 | 55.8 |
| Probability | 89.72 | 96.98 | 62.6% | 5.35 | 55.4 |
| Swift LRU cache | 56.36 | 56.17 | 31.1% | 3.16 | 55.9 |
| Water jugs | 68.06 | 84.81 | 54.1% | 4.77 | 55.6 |
| SQL sessions | 58.70 | 73.73 | 44.6% | 4.11 | 55.6 |
| Counting digits | 66.45 | 84.67 | 52.3% | 4.65 | 55.2 |

## Speed across input lengths

The next three tables use high reasoning effort, temperature 1, top-p 0.95 and
top-k 64, with a 512-token output budget. Each server handles one request
at a time. Rates are in tokens per second. Paired counts and paired times
list Meta first and mere.run second.

| Input tokens | Requests | Meta decode | Native decode | Change | Meta end-to-end | Native end-to-end |
|---|---:|---:|---:|---:|---:|---:|
| 181–212 | 6 / 12 | 65.65 | 71.77 | +9.3% | 59.79 | 69.84 |
| 512 | 18 / 18 | 64.59 | 79.62 | +23.3% | 60.03 | 70.45 |
| 2,048 | 12 / 6 | 66.83 | 81.20 | +21.5% | 51.46 | 63.25 |

Rows with unequal request counts have just one qualifying run order.
Treat these as provisional. They give one server two runs and the other
a single run, so the time of the run can influence the result more.

| Input tokens | Meta prefill | Native prefill | Change | Meta first token (s) | Native first token (s) |
|---|---:|---:|---:|---:|---:|
| 181–212 | 812 | 915 | +12.7% | 0.255 | 0.215 |
| 512 | 1,173 | 1,312 | +11.8% | 0.441 | 0.391 |
| 2,048 | 1,296 | 1,422 | +9.7% | 1.587 | 1.442 |

The task counts show how often mere.run had a higher median decode
rate. The range shows how the lead changes when one task at a time is
omitted. Acceptance and round statistics come from the native server.
A finished answer requires visible text and a normal stop.

| Input tokens | Tasks faster | Omit one task | Accepted | Tokens/round | ms/round | Finished |
|---|---:|---:|---:|---:|---:|---:|
| 181–212 | 4/6 | -0.4% to +19.7% | 42.8% | 3.98 | 55.0 | 0 / 0 |
| 512 | 5/6 | +16.1% to +22.9% | 45.5% | 4.17 | 55.6 | 0 / 0 |
| 2,048 | 6/6 | +11.4% to +37.2% | 49.1% | 4.42 | 56.0 | 0 / 0 |

## Time to a correct answer

Both servers got all 18 answers right in a six-question suite repeated
three times. Native median latency was 7.1% lower. The means were within
1%, and each server won three of the six tasks. Meta decoded these short
responses slightly faster. Native generation began sooner. Different amounts
of reasoning contributed to how long the user waited.

| Metric | Meta | mere.run |
|---|---:|---:|
| Finished answers | 18/18 | 18/18 |
| Median request, s | 1.786 | 1.659 |
| Mean request, s | 1.772 | 1.760 |
| Median first token, ms | 290 | 206 |
| Median decode, tokens/s | 107.07 | 106.11 |
| Generated tokens | 2,886 | 2,976 |

## DFlash-2 and output checks

For a greedy control, we ran six prompts with 512 input tokens and a
128-token generation cap. The same release ran with seven drafts, then
with speculation disabled, then with seven drafts again. **Every response
digest matched**, including both text channels, tool calls and finish
reason. The speculative server decoded at a pooled median of 120.63
tokens/s against 25.60 serially, a **4.71×** speedup. This is a short
greedy test, separate from the sampled comparison above.

We also checked the release against the tuning build. All six greedy
digests matched at 512 input tokens and a 192-token cap. The tuning build
measured 107.47 tokens/s between two release runs at 102.93 and 107.15.

On the unpadded tasks at temperature zero with a 256-token cap, eleven
drafts reached 93.11 tokens/s against 84.83 pooled for the seven-draft
controls. All six digests matched. Wider proposals change the random draws
in sampled generation. Seven remains the default and the width used for
the comparison with Meta.

The installed launchers passed an arithmetic CLI smoke check and all
16 server checks. Coverage included streamed UTF-8, distinct reasoning
and answer channels, both orderings of two images, a tool round trip,
constrained JSON and prompt reuse on the Messages endpoint. Caching was
disabled for the comparative speed tests.

We repeated those 16 checks on the integrated debug build at `df5b9620`.
All passed. The repository check passed with 6,318 XCTest passes, 650
skips and 207 Swift Testing passes. The head-to-head comparison uses
the separately pinned release.

The Metal validation run passed 19 tests. With the official checkpoints,
the verifier matched serial logits at 64 positions for each of two prefix
lengths, 192 and 2,048 tokens. Teacher-forced scoring on 32,768 held-out
WikiText-2 positions yielded mean negative log likelihood 1.87898 and
perplexity 6.54682. The top choice was correct 19,012 times. Every loss
and top choice matched the earlier native implementation.

### Retrieval

The target and drafter ran with the same caches used in the speed suite.
Each request had 512 tokens reserved for generation and returned the exact
identifier. These checks establish recall on a specific synthetic archive.
They do not establish general long-context accuracy or throughput.

| Configured window | Input tokens | Generated tokens | Exact answers |
|---|---:|---:|---:|
| 131,072 | 65,536 | 46 | 1/1 |
| 131,072 | 111,411 | 77 | 1/1 |
| 131,072 | 130,560 | 60 | 1/1 |
| 262,144 | 261,632 | 60 | 1/1 |

### Streaming a coding response

We asked for an incremental JSON parser, tests and analysis. In a
single high-effort stream per engine, the first 30 seconds after the
first text contained 1,290 reasoning tokens from Meta and 1,595 from
mere.run. Neither stream had delivered visible answer text in that
window. Both later began showing an answer and reached the default
16,384-token limit. The first windows passed the load and thermal
checks. The device warmed during the longer generations, so we omit
full-run rates.

We repeated the coding prompt at low reasoning effort with the same
output budget. The client discarded one native response as empty or
repetitive. It retained no output text, so the cause of that rejection
is unknown. These are completion checks only. We did not execute or
assess the generated code.

| Server | Attempt | Generated | Visible answer | Result |
|---|---:|---:|---:|---:|
| Meta | 1 | 6,645 | Yes | stop |
| mere.run | 1 | — | — | client rejected |
| Meta | 2 | 6,934 | Yes | stop |
| mere.run | 2 | 7,406 | Yes | stop |
| Meta | 3 | 6,426 | Yes | stop |
| mere.run | 3 | 6,709 | Yes | stop |

## Measurement controls

Every timed group used three fresh server runs, alternating engines.
Each run issued two warmups and then the same six tasks in a fixed order.
When both orders passed, each engine contributed three runs. Each comparison
uses all qualified samples from its groups. The summary file includes the
sample data, server order, median rates by task and observed hardware load.

| Suite or input tokens | Cooldown (s) | Pause per request (s) | Server runs |
|---|---:|---:|---:|
| 512 | 120 | 32 | 6 |
| Short answers | 105 | 24 | 6 |
| 181–212 | 120 | 32 | 3 |
| 2,048 | 120 | 40 | 3 |

The servers shared an exclusive lock. Runs required AC power, High Power
mode, low power mode off, a quiet GPU and no builds before launch. We sampled
the system roughly once a second. A run failed the timing check if macOS left
the nominal thermal state, a build competed for resources, renderer use
exceeded 25% or averaged 4% or more, or other CPU use averaged at least 25%
across five consecutive observations. We also watched memory and hardware
activity. All 3,767 thermal readings in the matched results were nominal.

We discarded 25 comparison groups in full, including any valid runs
that preceded a failed check in the same group. The measurement file records
why each group was excluded. After unrelated builds became frequent, we
required a continuous minute of idle readings before starting the server.
We later extended that check to four minutes before opening a new group.
We also stopped issuing requests after a run failed a timing check.
The client, workloads and exclusion thresholds stayed the same. The data
record each server’s preflight interval where applicable.

System GPU memory counts include other applications. The process tree
includes the reference worker and server or the native server. Adding
driver bytes and resident bytes can double-count shared allocations. These
figures help size a test machine and can miss short-lived peaks.

| Server | Peak system GPU (GiB) | Peak process tree (GiB) | Peak sum (GiB) |
|---|---:|---:|---:|
| Meta | 18.1 | 17.7 | 35.8 |
| mere.run | 20.5 | 16.5 | 37.1 |

## What the two comparisons mean

[Meta’s Glimmer 1.5 release](https://research.meta.ai/blog/muse-glimmer-1-5)
reports batch-one rates on an M5 Max with seven proposals plus the anchor.
The published curve uses acceptance rates from reasoning and agent traces.
Our six prompts exercise Python, probability, Swift, a shortest-path puzzle,
SQL and combinatorics. Differences in accepted tokens per round can change
decode speed considerably. The published figures give context. The measured
comparison uses both servers on the same Mac with the same requests.

The native server reads the [official target and companion](../model-sources.md)
directly from their indexed safetensors shards. Our reference uses Meta’s
[muse-inference 0.1.0rc5](https://github.com/meta-models/muse-inference/tree/v0.1.0rc5)
with its [Glimmer 1.5 Metal INT4 text export](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-ExecuTorch/tree/e290bb1556dce9ffc4d90b19ee819ea3b5ad89f9/metal-int4-text).
The reference runs with its default Helion attention and device-optimized
linear layers enabled. We check those settings and the drafter’s block and
proposal counts in the startup log. The reference package’s draft-acceptance
logging option applies to its `.ptn` backend. The Metal `.pte` export used here
does not report those counts through the same option. We report per-round
statistics only for mere.run.

Python runs the benchmark client and the reference server. Native inference
uses Swift, MLX and Metal.

## How to reproduce the measurements

Use the [model installation instructions](../runtime/text.md#glimmer-1-5-int4)
and build the release CLI. Run each server separately on the same machine
with other inference workloads stopped. Wait for the model list to appear at
`/v1/models`. The commands assume a shell at the root of this repository.

The measured binary came from `a9f06c50` and the comparison client from
`5e2e043c`. These revisions predate the integration of NemoChonk and DeFormer.
The data file records full revisions, the executable digest, server commands
with portable paths and SHA-256 hashes of the original per-run measurements,
resource samples and server logs.

```bash
python3 scripts/prepare_mlx.py
swift build -c release --product mere.run
.build/release/mere.run api serve --engine text-chat-muse-glimmer \
  --model vision-chat-muse-glimmer-1.5-30b-int4 --port 19542 --context-size 131072
```

In another terminal, use the standard-library client with Python 3.12.

```bash
python3 scripts/benchmark-glimmer15.py mere --port 19542 \
  --prompt-tokens 512 --max-tokens 512 --pause-seconds 32 > mere-512.jsonl
```

Use the same pause after each warmup and between requests on both servers
with `--pause-seconds`. The measurement data record the actual pauses and
cooldowns for each series. The client excludes these pauses from every
duration. Restart each server for each run.

The default comparison uses seven proposals. To try a different width,
set `MERERUN_MUSE_GLIMMER_DFLASH_TOKENS` on the native server and pass
the same integer to the client with `--proposals`. This option checks the
reported proposal counts. Changing the client alone cannot tune the server.

For the reference, set `MODEL_PATH` to the pinned export’s
`metal-int4-text/model.pte` with its accompanying files.

```bash
muse-inference serve --model "$MODEL_PATH" --concurrency 1 \
  --prefix-cache-entries 0 --dflash --dflash-n-draft 7 --port 19541
```

```bash
python3 scripts/benchmark-glimmer15.py meta --port 19541 \
  --prompt-tokens 512 --max-tokens 512 --pause-seconds 32 > meta-512.jsonl
```

Each run checks a greedy arithmetic answer, warms the requested sampler and
issues one request at a time. The main suite uses high reasoning, temperature
1.0, top-p 0.95 and top-k 64. Sampling can produce different answers between
runs.

For single-turn input, omit `--prompt-tokens`. The same six questions then
take 181 to 212 tokens with high effort. To test longer answers, omit
`--prompt-tokens` and use `--effort low --max-tokens 2048 --pause-seconds 72`.
For fixed lengths, pass the exact number of input tokens and select the
corresponding pause from [Measurement controls](#measurement-controls).

For fixed input lengths, a previous user asks for test data for a parser,
and the previous assistant supplies deterministic three-digit numbers.
The numbers come from a pseudorandom stream seeded by task index.
The current question is identical to the single-turn version. The client
computes the history length for the pinned tokenizer and chat template,
including the date and effort, then checks each server's prompt count.
This synthetic history exercises the attention caches. It does not measure
the ability to use the entire history. We check retrieval separately.

In a pilot, four greedy responses copied 253 of 256 tokens directly from
records placed next to the question. The model also transcribed long
instructions when we moved the records to an earlier user message. We
discarded the pilot timings. The client rejects any output containing
12 consecutive three-digit numbers, including reflowed rows. For responses
with at least 96 whitespace-separated words it records the fraction of
nonoverlapping 12-word spans found verbatim in the input after normalizing
whitespace. It rejects a fraction of 60% or more. It also rejects empty
or looping output and reported cache hits. Samples contain metrics and
finish reasons. The client omits the generated text and reasoning.

- **Decode** uses the median per-request rate in generated tokens per second.
  Meta’s server reports `decode_tok_s` in the `x-muse-inference-timings`
  response header. For mere.run, divide the completion token count by the
  decode interval in the HTTP `Server-Timing` trailer.
- **Prefill** uses the median prompt-token rate. **TTFT** is the median
  server-side time to the first generated token. Reasoning can begin before
  any text appears in the answer.
- **End-to-end** divides the sum of completion tokens by the sum of client
  request durations. This includes input processing and the loopback HTTP
  exchange. The servers are already running. The client waits for the whole
  non-streaming response.
- **Completion** requires a stop finish and a visible answer. Reasoning counts
  toward the generation budget and throughput. A token-limited run measures
  decoding speed and may stop during reasoning.

To see how much any one task affects the outcome, remove one of the six tasks
from both engines at a time and recompute the percentage difference in median
decode rate. The range of those six results measures sensitivity to the task
mix. Repetitions of the same prompts do not establish how the model performs
on an unseen workload.

### Reproduce the checked answers

Use `--short-answers` to run six fixed questions about intervals, conditional
probability, least-recently-used cache state, pouring water, event grouping
and a Python slice. The client sets low reasoning effort and greedy decoding
on both servers. It requires a normal stop and the exact target string after
trimming outer whitespace. The reported latency is the median wall time for
a complete response. The request includes the model’s reasoning tokens.

```bash
python3 scripts/benchmark-glimmer15.py mere --port 19542 --short-answers --max-tokens 1024 --pause-seconds 24
python3 scripts/benchmark-glimmer15.py meta --port 19541 --short-answers --max-tokens 1024 --pause-seconds 24
```

### Greedy verification against the serial target

Use the same prompt and output limits with temperature zero. Start the
native server normally, run the first command, then restart the same
server with `MERERUN_MUSE_GLIMMER_DFLASH=0` and run the second command.
The client checks the cache type, verifies whether DFlash-2 was active,
and hashes both text channels, tool calls and the finish reason.

```bash
python3 scripts/benchmark-glimmer15.py mere --port 19542 --fingerprint \
  --temperature 0 --prompt-tokens 512 --max-tokens 128 > speculative.jsonl
python3 scripts/benchmark-glimmer15.py serial --port 19542 --fingerprint \
  --temperature 0 --prompt-tokens 512 --max-tokens 128 > serial.jsonl
python3 - <<'CHECK'
import json

def results(path):
    with open(path) as stream:
        return [(row["task"], row["completion_tokens"], row["digest"])
                for row in map(json.loads, stream) if row["kind"] == "sample"]

speculative = results("speculative.jsonl")
assert len(speculative) == 6 and speculative == results("serial.jsonl")
CHECK
```

### Long coding stream

The optional streaming test uses the target’s `tokenizer.json` and the Python
`tokenizers` package (0.23.3 in this run). It asks for an incremental JSON
parser and tests. Run it once for each server, using the same tokenizer.

```bash
python3 scripts/benchmark-glimmer15.py mere --port 19542 --stream-code "$TARGET/tokenizer.json" --pause-seconds 32
python3 scripts/benchmark-glimmer15.py meta --port 19541 --stream-code "$TARGET/tokenizer.json" --pause-seconds 32
```

The client omits the output cap unless you supply `--max-tokens`. It starts
the 30-second window on the first delivered reasoning or answer text,
then drains the response, including the usage event. It concatenates the
deltas in each channel and re-encodes the first 30 seconds with no special
tokens. It subtracts the initial token and divides by 30. Re-encoding may
differ from the original sequence of token IDs. A shorter stream receives
no rate for this window. The record also reports time to the first visible
answer, total request time and whether the server exhausted the output
budget. Repeat with `--effort low` for the low-effort check. The benchmark
does not run model-generated code.

### Long-context recall

The retrieval check places a random identifier one third of the way through
a synthetic archive with two similar distractors. It requires a normal stop
and the correct identifier as the entire visible answer. The 130,560-token case
reserves 512 tokens for generation within a 131,072-token window.

```bash
for length in 65536 111411 130560; do
  python3 scripts/benchmark-glimmer15.py mere --port 19542 --retrieval \
    --prompt-tokens "$length" --max-tokens 512
done
```

For a larger window, restart the native server with `--context-size` set to
the first column of the [retrieval table](#retrieval). Pass the corresponding
input count to `--prompt-tokens`, keeping the same 512-token output budget.
For example, use `--context-size 262144` with `--prompt-tokens 261632`.
Large prompts can take many minutes to process.

### Hardware and limits

This Mac has a 40-core M5 Max GPU, 18 CPU cores and 128 GiB of unified
memory. It ran macOS 27.2.1 on AC with High Power mode already enabled.
The release build used Swift 6.4.4. The [measurement data](./glimmer-1.5-m5-max-summary.json)
include the build and client hashes, MLX revisions, shader digest and
checkpoint sizes and hashes.

A 512 MiB Metal copy measured 503.4 GB/s counting reads and writes.
A verification round reads about 13.67 GB of target projections and output
weights, 1.54 GB for the assistant and another 0.69 GB for its shared output
head. Streaming 15.90 GB once at that rate would take 31.6 ms. This is a
bandwidth estimate. It excludes attention, caches, activation quantization,
sampling, synchronization and repeated reads. At a given acceptance rate the
corresponding estimate in tokens per second is the **mean committed tokens
per round** divided by 0.0316. Full acceptance of all seven proposals
would yield eight tokens per round.

A standalone signed INT8 by INT4 Metal matrix multiply reached 111.37 TOPS
at 4,096 × 4,096 × 4,096 and 107.95 TOPS at 2,048 × 6,656 × 19,968. The
target’s 25.16 billion decoder projection weights cost two operations each
per input token. At 111.37 TOPS this suggests about 2,213 input tokens per
second for those projections alone. Attention accounts for a growing share
of the work as the prompt gets longer.

The 13 global attention layers each store two K/V heads with 128 entries
per key or value. Each group of 32 uses 16 bytes of codes and four bytes
of FP16 metadata. The global K/V payload therefore grows by 4,160 bytes
per token, reaching 520 MiB at 131,072 tokens and 4,160 MiB at 1,048,576.
The 39 target and five assistant sliding layers retain 2,048 tokens in BF16,
about 78 and 40 MiB respectively. These calculations exclude model weights,
working memory, allocation granularity, cache forks and transient expanded
K/V arrays. The measurement data include peak system-wide GPU bytes in use
and peak resident memory for the server process tree. These can overlap on
unified memory. Their sum served as a conservative 80 GiB watchdog limit.

## What the native path does

The target projects one anchor and seven proposed tokens together. At load
time the M5 path toggles the sign bit of each four-bit linear code. At run
time it compensates in the floating-point group offset. This lets Metal
multiply signed INT8 activations by signed INT4 weights without replacing
Meta’s quantization grid. The drafter uses the same packed weight format
with BF16 activations. The vision tower uses its own INT4 and INT8 formats.

For sampling, the target accepts a draft token with probability
`min(1, p / q)`, where `p` is its target probability and `q` is its draft
probability. On rejection, the decoder samples a replacement from the
normalized positive part of the difference between the two distributions.
Only the accepted prefix of the speculative cache survives.
The client verifies the global and sliding cache types and reads the numbers
of proposals, accepted tokens and verification rounds from mere.run’s trailers.
Meta’s reference worker logs its block and proposal sizes at startup.

## Check the implementation

The default packed-kernel tests use synthetic tensors. To exercise the real tokenizer,
causal verification and speculative cache commits on an installed pair, set
`TARGET` and `ASSISTANT` to the two snapshot directories. The opt-in test
changes the last four tokens of an eight-token block, then compares the early
logits and the next block after a partial commit. It also compares the target
and the single-token path with the same preceding tokens.

```bash
MERERUN_TEST_MLX_DEVICE=gpu \
MERERUN_GLIMMER_QUALIFICATION_ROOT="$TARGET" \
MERERUN_GLIMMER_QUALIFICATION_ASSISTANT="$ASSISTANT" \
swift test --filter 'MuseGlimmerPackedTests|testPackedVerificationUsesOnlyAcceptedHistory|testPackedTemplateMatchesOfficialTokenizerAcrossEfforts'
```

### Held-out target scores

For the native regression test, use the [WikiText-2 raw test
split](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1).
Join the 4,358 values of the `text` column in file order with two newline
characters. Keep empty rows and existing whitespace. The resulting UTF-8
file has SHA-256 `696cca6b65a171b0a358a4be6732cdfdf2dd6164a32e20fd70e3c13fc4dfae83`.
Set `WIKI` to that file. Use a new output file for each build.

```bash
MERERUN_TEST_MLX_DEVICE=gpu \
MERERUN_GLIMMER_QUALIFICATION_ROOT="$TARGET" \
MERERUN_GLIMMER_QUALIFICATION_TEXT="$WIKI" \
MERERUN_GLIMMER_QUALIFICATION_OUTPUT="$PWD/.build/glimmer-lookup.jsonl" \
swift test --filter testTeacherForcedLikelihood
```

The test takes 16 evenly spaced windows of 2,049 tokens. It starts each
window with an empty cache and scores the next token in chunks of 128.
These 32,768 teacher-forced predictions test the target path independently
of proposal acceptance. The comparison uses native implementations of the
same checkpoint. This sample does not measure task accuracy or the quality
of Meta’s serving package.
