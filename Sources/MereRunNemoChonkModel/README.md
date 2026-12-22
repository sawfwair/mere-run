# Native NemoChonk Nano Preview

This target reads the original four consolidated shards. The layer schedule
indexes checkpoint names directly. An E slot belongs to the preceding mixer,
while a dash owns a separate dense FFN. The shortcut router and latent input
read the streams before the mixer. The shared expert reads them after it.

The decoder keeps recurrent state in FP32 and attention caches in BF16.
Routed experts stay in packed E2M1 with one E8M0 scale per 32 values.
The expert up projection (`w1`) uses the checkpoint bytes directly. Apply
`relu(16 * tanh(x / 16))²` in FP32 before casting back to the input dtype
for `w2`. Additional quantization of `w1` can amplify errors at this step.
The separate latent projections around the routed experts remain BF16.
Other projections use their supplied BF16 tensors directly. This skips
vLLM's optional requantization of those tensors and activations for FP8 GEMMs.

## Dedicated Metal decoder

On arm64 macOS with Apple GPU family 9 or later, text and image requests
use direct Metal by default. Set `MERERUN_NEMOCHONK_NATIVE_METAL=0` for
MLX. The 1,048,576-token limit includes image grids and the output
budget. Changing backends releases the resident
weights before loading the other representation. Metal uses the bundled MTP
head by default. Set `MERERUN_NEMOCHONK_MTP=0` for target-only Metal.

`NemoMetalPlan` binds the weights once per load. On Apple GPU family 10
or later with macOS 26.2 or later, `NemoMetalPrefill` processes up to
4,096 tokens per batch. A wide batch passes through the model in smaller
submissions so cancellation stays responsive. The Metal 4 kernels use matrix
operations on BF16 inputs with FP32 accumulation. Dense projections reuse
a packed input buffer. Each attention SIMD group scores eight keys against
four heads. The value kernel uses the same softmax reduction as the direct
path and accumulates two adjacent columns per thread.

Older devices and batches below 128 tokens use up to 64 rows and a 4 × 4
SIMD tile. The final few tokens use four-, two- or one-row projections.
The matrix and SIMD paths sum products in different orders, so a trailing
64-row batch from the previous 512-token schedule stays on the SIMD path.
No padding advances the recurrent state.

`NemoMetalExperts` groups routes on the GPU. Up to 32 routes share each
matrix job. The first projection gathers BF16 latent inputs once per job
and keeps the squared activations in job order. Both projections expand
only the current tile from the original MXFP4 weights in threadgroup
memory. The second scatters results back to the original slots so the
weighted reduction runs in the original order. SIMD tiles handle four
routes at a time. Decode and verification use the direct expert kernel.

`NemoMetalAttention` holds three recurrent states per layer, a 68-slot
convolution ring and BF16 KV. Each batch saves up to its last four samples.
Absolute positions select the live prefix. A fresh prefill starts at zero.
The decoder rounds the sum of prompt tokens and output budget up to a
multiple of 8,192. If that allocation changes, it resizes one table at a
time and copies only the matched rows. Each sparse layer stores
256 keys, 256 values and 128 index features per token in BF16. Eight
target layers and one MTP layer use 11.25 GiB at the full window.

The first 2,048 positions use dense causal attention. Each sparse mixer
stores BF16 index keys from position zero. Beyond the dense prefix, four
learned query heads rank every visible key. A radix selection keeps the
top 2,048, breaking ties by earlier position. Attention gathers their KV
in chronological order. Each row uses its own causal length, including
prefill and verification batches that straddle the boundary.

The indexer borrows the expert buffers between feed-forward steps. On
Apple10 with Metal 4 matrix support, ranks reuse the 512 MiB attention
score buffer. This fits 128 queries at the full context. The fallback uses
64 MiB and fits 16 queries. Every query still sees its entire causal history.

For short prompts and partial batches, a SIMD group can score eight queries
against four keys. Above 32,768 tokens, groups rank 4,096-key stripes.
The first two radix passes read the high halves of the sortable FP32 words.
Each lane keeps its maximum over 16 positions. Only groups that can still
reach the cutoff need another read. Bit masks identify higher scores and
ties that require the low bits to decide. Prefix counts give each stripe
its chronological output slots. On Apple10
the wide prompt kernel scores 16 queries against 64 keys at a time using
BF16 inputs and FP32 accumulation. Matrix summation order can affect near
ties. Decode retains the SIMD dot product.

MTP position i pairs the normalized target readout at i with the embedding
at i+1. Each prompt block fills draft KV before reusing a 4,096-row hidden
ring. Wrapped rows are also written contiguously for the verification
head. During decode, the bundled head proposes up to two tokens. The
second proposal uses the first draft readout in place of the unavailable
next target readout.

Only the draft scores a shortlist. From the last target pass it takes
the highest-scoring ID in each of 8,192 strided vocabulary buckets,
plus the first 8,192 IDs and up to 1,024 recent tokens. The target
scores all 262,144 IDs for each of up to three causal rows in one pass.
The shared sampler, including penalties and logprob handling, decides
every token. A matching token makes the next target row available
without a GPU submission. A mismatch discards the remaining proposals.

The three-state ring keeps every possible committed prefix. The next
pass rewrites rejected target KV and refreshes draft KV from committed
target states before predicting again. No draft logits enter sampling.

## Reusing a document

`mere.run api serve` enables native text prefix reuse by default. Set
`MERERUN_NEMOCHONK_PREFIX_KV_CACHE=0` for an uncached baseline. A decoder
retains one prompt of at least 4,096 tokens. Its ID, KV and index tables
remain in place. The generator can also reuse the longest text block's
tokenization after a byte-for-byte UTF-8 comparison. When a question
changes at the end of that block, the v15 tokenizer can re-encode the
suffix at a verified piece boundary. Earlier edits use full tokenization.

`NemoMetalPrefix` saves the last delta state and three convolution samples
per layer, 30.2 MiB per checkpoint. It keeps two checkpoints near the end
and up to three earlier ones for edits. One stays near the end of the
document as the conversation grows. Checkpoints fall on 512-token
boundaries so replay preserves the matrix and SIMD reduction paths. At
least one prompt token is always recomputed for the final target readout.
The MTP head needs the first token after a checkpoint to match as well.
The verifier, sampler and generated history start fresh every time.

A request publishes its checkpoints only after a successful prefill.
An interrupted prefill, a short prompt or an image request discards them.
A separately scoped cache policy bypasses this reuse. Unloading the model
releases the document and its state.

## Metal vision

The first image request loads the BF16 vision weights from the pinned
shards. Text-only sessions skip these reads. The 30-layer image encoder
uses native Metal for alpha compositing, bicubic resizing, 14 × 14 patch
projection, two-dimensional rotary positions, attention and the gated
feed-forward layers. Bidirectional attention streams 32 keys at a time
through an FP32 online softmax. Only real patches enter its denominator.

The merger groups two rows and two columns of patches per image token.
The adapter writes each 3,072-element feature into a temporary prompt
table. Text, row breaks and end markers retain their original embeddings.
Both the target and the MTP head use this table for prefill, including
across batch boundaries. Decode uses the vocabulary table and the original
token history. Scratch space is reused across layers and released between
images. The encoder weights stay resident until the decoder unloads.

## Validation

Set `MERERUN_NEMOCHONK_CHECKPOINT_ROOT` to check the pinned layout. The
optional `MERERUN_TEST_NEMOCHONK_METAL=1` test loads the original checkpoint
and compares six greedy generations with speculation between two target-only
controls. Set `MERERUN_TEST_NEMOCHONK_MLX=1` for the same prompts on MLX.
Run `swift test --filter NemoMetalTests` with sufficient unified memory.
`swift test --filter NemoMetalSparseTests` checks the sparse selector,
causality and KV gather on a supported GPU without a checkpoint.
`swift test --filter NemoMetalPrefixTests` checks checkpoint selection and
ring restores. With the installed-model flags it compares all logits across
edits, page changes and decode steps.
`swift test --filter NemoMetalContextTests` checks the workspace limits,
wrapped verifier rows, ties resolved by low score bits across stripes,
agreement with the single-group selector and causal selection at the last
position of a million-token window.
`swift test --filter NemoMetalPrefillTests` compares tiled and grouped
projections with the direct kernels and exercises convolution wraparound
and speculative rejection. On Apple10 it also compares both matrix
projections on exactly representable inputs, checks the job layout, and
compares each visible attention score and output across the dense-to-sparse
transition. Run
`swift test --filter NemoMetalDraftTests` to check the shortlist, draft
scores, rejection and recovery of each committed prefix.

Run `swift test --filter NemoMetalVisionTests` to check pixel processing,
projection tiles, attention masking and ordered feature placement. With
the checkpoint root and `MERERUN_TEST_NEMOCHONK_METAL=1`, the vision
suite also compares projected features against MLX. Run
`swift test --filter testInstalledMetalVisionChangesAnswerWithImage`
with the same settings to check two image answers in one session.

See [Mistral's implementation](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia).
Core owns Tekken v15, chat formatting, image decoding and generation.

### Local image qualification

On the 128 GiB M5 Max, the release streaming API served nine image
requests per backend from the original checkpoint. Each session began
and ended with the same text-only request. Eight image requests used
the default sampler with high reasoning and seed 42. The final request
repeated OCR at temperature 0. Prompt caching was off.

| Input | Expected response |
| --- | --- |
| Red and blue circles, separately | Red, then Blue |
| Printed digits, sampled and greedy | 84725 |
| Three black squares | 3 |
| Two circles, both image orders | red blue, then blue red |
| 1,024 × 1,024 camera JPEG, foreground object and cup color | Camera, then Blue |

All three backends returned the nine expected answers. Target-only Metal
and Metal with MTP also matched reasoning hashes, lengths and finish
reasons. MLX differed in reasoning hashes and output lengths on four
requests. Each session repeated its initial text result after the images.

| Release API | First image | Median first output on next 8 images | Pooled decode |
| --- | ---: | ---: | ---: |
| MLX | 5.17 s | 4.42 s | 23.6 tok/s |
| Metal, target only | 10.27 s | 1.05 s | 37.2 tok/s |
| Metal with MTP | 6.32 s | 0.90 s | 65.9 tok/s |

The first Metal image includes loading the encoder. Each mode ran once.
Decode rates count steps after the first streamed output and cover short
answers, including reasoning. These checks do not measure general vision
accuracy or sustained long-form throughput.

### Local text qualification

On an M5 Max with 128 GiB, the Qwen4 suite ran against the pinned Nano
checkpoint via the streaming chat API. Requests used temperature 0, seed
42, low reasoning effort and no prompt cache. The 128 questions allowed
1,920 output tokens each. They cover arithmetic, logic, code reading and
formatting in equal proportions. Unfinished answers fail both grades.

The following tables compare the prefill implementations through commit
`58f51750`. They use the original one-proposal MTP implementation.

| Backend | Content | Strict | Fixed-probe decode |
| --- | ---: | ---: | ---: |
| MLX (debug control) | 127/128 | 127/128 | — |
| Metal (target only) | 127/128 | 127/128 | 42.6 tok/s |
| Metal + MTP (release) | 127/128 | 127/128 | 49.2 tok/s |

All three missed the same vowel-removal task. The two Metal modes
matched in answer bytes, reasoning hashes, token counts and finish reasons
on all questions, all 21 speed probes and all seven retrieval prompts.
Speed counts decode steps after the first streamed chunk, aggregated over
21 warm requests of 256 tokens each.

The original questions are shorter than 128 tokens. A second pass
prepended a neutral passage to reach 245–296 tokens per question and
exercise matrix prefill.
The 64-row control and the matrix path again scored 127/128 on both
grades. All 128 final answers matched. Reasoning hashes differed on 33
questions and generation lengths differed on 29. These measurements
cover greedy text generation on this checkpoint.

Both Metal modes retrieved the exact six-digit code from prompts of
1,009, 1,892, 2,047, 3,940, 8,036, 16,228 and 32,612 tokens. The last
prompt reserved 156 tokens for generation. The retrieval prompts repeat
a filler token. A second long test inserted a code a third of the way
through a mix of repository documentation. Both modes found that code too.

| Warm input | 64-row Metal | Matrix Metal | Matrix Metal + MTP |
| --- | ---: | ---: | ---: |
| 8,036 tokens | 29.3 s | 6.3 s | 6.5 s |
| 16,228 tokens | 60.1 s | 12.8 s | 12.7 s |
| 32,612 tokens | 122.6 s | 26.7 s | 26.7 s |
| 32,603 tokens of documentation | 112.7 s | 30.1 s | 31.6 s |

Times run from submission to the first streamed reasoning or answer
chunk with weights already loaded. Each cell is a single release API
request on a shared desktop. Prompt content and routing affect expert
reuse. The 64-row control used commit `6d2372fb`.

Repeating the 64-row control after the matrix runs gave 111.8 s for the
32,612-token prompt. Decode rates varied between sessions. The table
below uses the repeat controls. The long decode probe requested a Python
LRU cache implementation after 31,541 input tokens and stopped at 256
generated tokens.

| Decode measurement (tok/s) | 64-row | Matrix | 64-row + MTP | Matrix + MTP |
| --- | ---: | ---: | ---: | ---: |
| Median of 21 short-prompt probes | 41.7 | 42.5 | 42.0 | 48.4 |
| Aggregate over those probes | 41.9 | 42.6 | 42.4 | 49.2 |
| Single long-prompt probe | 33.8 | 33.8 | 39.2 | 45.6 |

These figures check for decode regressions. The matrix kernels run only
during prefill. Changes in desktop load and the generated sequence can
affect throughput, especially with speculation.

### Two-proposal decode qualification

On the same M5 Max, the previous one-proposal binary and the new
two-proposal binary used the same warm streaming API and greedy settings.
Each run used seven rounds of three 256-token requests covering Python
code, an MoE explanation and a profiling guide. Aggregate rate divides
total decode steps by elapsed time after the first streamed chunk.
The two controls ran before and after the first two candidate runs.
A third candidate run checked repeatability.

| Implementation | Aggregate by run (tok/s) | All requests pooled | Median request |
| --- | ---: | ---: | ---: |
| One proposal, 42 requests | 47.6, 48.7 | 48.1 | 48.0 |
| Two proposals, 63 requests | 57.6, 60.7, 61.5 | 59.9 | 57.8 |

Throughput depends on the prompt. Pooled rates for the new verifier
were 70.3 tok/s on code, 57.0 on the explanation and 54.7 on the guide.
Two continuations after 31,541 input tokens ran at 60.2 and 57.0 tok/s.
With two proposals enabled the 32,612-token retrieval prompt took
28.3 seconds to first output and the 32,603-token document took 36.8.

Both target-only and speculative builds scored 127/128 on both grades.
All 128 standard questions, all speed probes, the seven retrieval prompts
and the document checks matched the earlier target's answers, reasoning
hashes, token counts and finish reasons. The two-proposal run also
matched those fields on all 128 extended questions. These checks do not
establish equivalence for every prompt or sampling policy.

### Default sampling with two proposals

On the same M5 Max, the release API used temperature 1, top-p 1, min-p
0.005 and high reasoning effort with prompt caching off. Each of the three
256-token prompts ran with seeds 42 through 48. The remaining requests
used seed 42. Rates exclude time to first output.

| Measurement | Target only | Metal + MTP (default) |
| --- | ---: | ---: |
| 21 fixed-length requests | 44.0 tok/s | 54.0 tok/s |
| Qwen4 suite, variable output length | 42.3 tok/s | 72.3 tok/s |
| 256-token continuation after 31,541 tokens | 31.3 tok/s | 51.5 tok/s |
| First output on 32,612-token retrieval | 29.9 s | 26.4 s |
| First output on 32,603-token document | 30.6 s | 29.4 s |

Both modes scored 128/128 on both grades and retrieved all seven codes
and both document identifiers. Answers, reasoning hashes, token counts
and finish reasons matched across all 159 pairs. The variable-length
timings include two MTP requests that overlapped other host activity.
Each long-context measurement is a single request per mode.

### Full-window retrieval with 512-token batches

The release API ran on a 128 GiB M5 Max with Metal and MTP enabled,
a 1,048,576-token context, temperature 1, top-p 1, min-p 0.005, high
reasoning effort, seed 42 and no prompt caching. Each request reserved
156 output tokens. A different six-digit code appeared one third of the
way through repeated filler. All four answers contained exactly the code.

| Input tokens | Generated tokens | Time to first output | Decode (tok/s) | Peak system memory |
| ---: | ---: | ---: | ---: | ---: |
| 130,916 | 71 | 114.9 s | 48.9 | 106.9 GiB |
| 261,988 | 98 | 241.7 s | 41.2 | 110.4 GiB |
| 524,132 | 106 | 480.5 s | 40.9 | 117.4 GiB |
| 1,048,420 | 120 | 1,166.9 s | 39.4 | 117.2 GiB |

The same process then repeated a 29-token prompt with the same answer,
reasoning hash and output length as before the long requests. These are
single-request smoke tests. Other host work overlapped the longer runs.
System memory includes other applications. The results establish retrieval
on these prompts and leave general long-document quality unmeasured.

Three 32,612-token controls matched the earlier sampled run on answer,
reasoning hash, output length and stop reason. Their median time to first
output was 27.3 s (range 26.5–30.8 s), with median decode of 53.5 tok/s.
A separate image check placed a printed number after 33,000 filler tokens.
The 33,195-token request returned all five digits correctly.

### Document reuse measurements

An intermediate 4,096-row release on the M5 Max used a resident API server
with Metal and MTP, temperature 1, top-p 1, min-p 0.005 and high reasoning
effort. Each document placed three four-digit codes near 7%, 51% and 94%
of the input. Fresh requests read zero cached tokens. Follow-ups sent the
same document, its three-code answer and a question about one code. Times
start at the HTTP request and end at the first streamed reasoning or text
chunk. They exclude loading the checkpoint.

| Input tokens | Fresh | Median of six follow-ups | Tokens reused per follow-up | Follow-ups answered correctly |
| ---: | ---: | ---: | ---: | ---: |
| 32,137 | 22.42 s | 0.53 s | 31,744 | 6/6 |
| 130,636 | 93.11 s | 0.51 s | 130,560 | 6/6 |
| 1,048,137 | 971.43 s | 0.55 s | 1,048,064 | 5/6 |

All three fresh requests returned all three codes. A compiler overlapped
part of the million-token fresh request. Its time is a single observation.
One million-token follow-up, a separate reordered question at that length
and a 130,636-token edit used all 320 output tokens on reasoning before
answering. The measurements predate the final changes to index selection,
edit checkpoints and suffix tokenization. They do not establish a speedup
for those changes.
