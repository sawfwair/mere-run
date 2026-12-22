# LFM3 DFlash2 on Apple M5 Max

The release build of mere.run reached **874.6 tokens/s** with sampled
DFlash2, **3.39×** its sampled target alone and **68.0%** of the
Liquid Metal engine on this Mac. This comparison covers **148 matched
prompts** from Liquid's 2,320-prompt SpecForge benchmark. It uses their
frequency table, Q4_0 target and Q4_0 DFlash2 drafter. The
[measurement record](./receipts/lfm3-dflash2-m5-max-2026-12-22.json) contains
the rates, counts, revisions and input hashes. We measured the local
release build based on `3e90ca34` before porting the implementation to
the current model registry.

Liquid's engine on this Mac reached 95.1% of its published sampled speed
on the smaller slice. The Swift build reached 64.6% of the published
figure. Pooled across prompts, a Swift round took 39.9% longer and
produced 2.8% fewer tokens than a Liquid round. On the original tool
prompts, the two engines generated the same token IDs and made the
same six mistakes.

## Text throughput

All rates are decode tokens per second, including EOS when generated.
The first generated token belongs to prefill. The last two columns count
tokens per target verification, including the target token.

| Run | Sampled target | Greedy tree | Sampled tree | Greedy tokens/verify | Sampled tokens/verify |
| --- | ---: | ---: | ---: | ---: | ---: |
| Liquid published, full, equal-set mean | 400.0 | 1,596.0 | 1,353.0 | 5.88 | 5.09 |
| Liquid local, slice, equal-set mean | 410.3 | 1,455.2 | 1,287.1 | 5.75 | 5.08 |
| mere.run, slice, equal-set mean | 258.1 | 1,027.1 | 874.6 | 5.66 | 4.89 |
| Liquid local, slice, pooled | 406.7 | 1,511.6 | 1,310.6 | 6.02 | 5.28 |
| mere.run, slice, pooled | 256.8 | 1,066.8 | 910.7 | 5.92 | 5.13 |

The [article](https://www.liquid.ai/blog/lfm3-dflash2) gives each set equal
weight. Within a set, divide total timed tokens by total seconds or by total
verification cycles. The pooled rows sum across every prompt before dividing.
Use the local rows with the same weighting to compare engines. Only the
sampled target and sampled tree use the same sampling policy.

| Set | Prompts | Liquid target | mere.run target | Liquid greedy | mere.run greedy | Liquid sampled | mere.run sampled |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MT-Bench | 5 | 415.2 | 263.1 | 1,281.3 | 902.9 | 1,181.6 | 764.1 |
| GSM8K | 83 | 398.7 | 260.9 | 1,516.0 | 1,104.1 | 1,242.7 | 904.6 |
| HumanEval | 11 | 413.2 | 263.2 | 1,407.3 | 1,022.1 | 1,289.8 | 865.6 |
| MATH-500 | 32 | 409.9 | 252.2 | 1,578.6 | 1,094.2 | 1,402.8 | 959.8 |
| MBPP | 17 | 414.3 | 251.1 | 1,492.7 | 1,012.2 | 1,318.6 | 879.0 |

The original [text driver](https://github.com/Liquid4All/lfm3-metal/blob/d281fd9dc549313a01cc20923a027bd9743a9082/bench/run.py)
took the first prompt in each set and every sixteenth after it
(`--slice 0/16`). Each engine generated 444 replies. We checked all 12,398
input token IDs in this slice. The full input pack matched Liquid's chat
template on all 2,320 prompts. The headline mean gives the five
MT-Bench prompts as much weight as the 83 GSM8K prompts. With a
single timed pass per engine and different samples in the published run,
use the article figures as context.

All replies count, including those that reached the 8,192-token limit.
Liquid hit the limit on 17 target, 11 greedy tree and 12 sampled tree
responses. The corresponding counts for mere.run were 15, 11 and 15.
In the sampled Swift tree run, 15 replies hit the limit before
closing their reasoning block. As a sensitivity check, removing pairs
where either sampled route hit the limit leaves
133 Swift prompts. The sampled speedup on those prompts was
3.61× using the same equal-set weighting.

## Why the engines differ

The [reference engine](https://github.com/Liquid4All/lfm3-metal/tree/18ba8fc8eec73050854254702af37084de235d28)
[queues two verification rounds](https://github.com/Liquid4All/lfm3-metal/blob/18ba8fc8eec73050854254702af37084de235d28/lfm.mm#L1030-L1058)
on the GPU and builds the draft tree there. It can screen the vocabulary
with a 4-bit output projection and rescore candidates at higher precision
or use the full projection for sampling. The Swift implementation uses
MLX for prefill and Metal for decode. It scores all
128,000 target tokens with the weights derived from the Q6_K embedding
and builds the draft tree on the CPU between Metal submissions. Its
decode clock includes moving the prompt state into the verifier.
Liquid starts a fresh process for each response and reports its internal
decode time. The Swift adapter keeps the model resident. Both clocks
exclude model loading, chat rendering, image encoding and streaming.
The measurements cover whole decode runs, so they cannot isolate the
cost of any one implementation choice.

Across the pooled sampled tree run, a Swift verification round took
5.63 ms on average and yielded 5.13 tokens.
A Liquid round took 4.03 ms and yielded
5.28 tokens. These are full decode times divided by the number
of rounds, including drafting and sampling.

Swift uses a single random draw per sampled token along the chosen path.
All 148 Swift target and sampled tree pairs matched token for token
(334,064 generated IDs including EOS). Liquid's sampler
uses separate random draws in its plain and tree paths. At seed 1,
10/148 of its sampled pairs matched. Matching seeds across different
samplers tells us little about agreement between distributions. In the greedy tree comparison
between engines, 78/148 full replies matched.

Greedy token decisions can change with small differences in numerical
precision and reduction order. In a separate check on the 50-prompt
quick set, both engines reproduced the next two greedy decisions at all
182 common prefix positions tested. This checks local agreement. Longer
replies can still diverge after a single different choice.

### How the frequency table changes verification

The official shortlist selects 49,152 text IDs and 98,304 vision IDs.
Both include the model's special tokens. The target still scores the entire
vocabulary. A separate sampled comparison on Liquid's 50-prompt
quick set measured 27,263 verification rounds with the default BPE vocabulary
and 23,693 with the frequency table. That is **13.1% fewer rounds**
for the same 112,836 generated IDs including EOS. Tokens per verification
rose from 4.14 to 4.76. Five quick prompts overlap the larger slice.

Set [`MERERUN_LFM3_FREQUENCY_TABLE`](../configuration.md#mererun-lfm3-frequency-table)
to the local path of Liquid's [`token_freq_mix.npy`](https://github.com/Liquid4All/lfm3-metal/blob/18ba8fc8eec73050854254702af37084de235d28/token_freq_mix.npy).
Check for `ranking=frequency` in `text chat --stats`. This setting applies
when loading the drafter. The default managed install uses BPE ranking.
No frequency table or model weights are bundled with these results.

## Tool calls

We used the ten synthetic [MereTool cases](../benchmarking.md#tool-calls)
and the same Swift XML parser, schema validation and grader for every
engine. The reference Metal program accepts token IDs. We supplied the
tool definitions through the official chat template and scored its raw
continuations. This isolates generation under a shared parser. Other
servers may handle the same output differently. We executed no generated
commands or calls.

| Engine and weights | Original, 192 | Thinking, 4,096 | Thinking and documented prompt, 4,096 |
| --- | ---: | ---: | ---: |
| mere.run Metal Q4 target | 4/10 | 7/10 | 10/10 |
| mere.run Metal Q4 tree | 4/10 | 7/10 | 10/10 |
| Liquid Metal Q4 target | 4/10 | 7/10 | Unmeasured |
| Liquid Metal Q4 tree | 4/10 | 7/10 | 10/10 |
| llama.cpp Q4 target | 4/10 | 7/10 | 9/10 |
| MLX-VLM 4-bit target | 5/10 | 8/10 | 9/10 |
| Transformers BF16 target | 5/10 | 8/10 | Unmeasured |

All columns use greedy decoding. We tested all three prompt settings with
the release CLI. Across 30 paired Swift cases the target and drafter routes
returned identical visible responses, tool calls, scores and token counts.
All 60 completions stopped before the token limit.

The ten original case prompts contained 2,352 tokens. Their IDs matched
the official template. Both Metal engines, with and without the drafter,
and llama.cpp returned the same **327 output IDs**. They failed the same six cases. The model put a status in a query
field, omitted an app filter, produced two invalid command plans, used
a case ID as the workspace, and proposed a plan despite missing confirmation.

Enabling thinking and raising the token limit resolved three cases. Six of the ten Swift responses needed
more than 192 tokens. The documented profile removes the benchmark
ID, title and category from the user turn and describes the command
grammar and preview flag in the tool description. It keeps the task,
required arguments and grading unchanged. With thinking, removing labels
alone scored 8/10 and adding syntax alone scored 7/10. With both changes,
we also checked the two workspace-specific dry runs and the request for
confirmation on the last case.

This is an in-sample prompt improvement. Across seeds 1–5 at the
[model card](https://huggingface.co/LiquidAI/LFM3-1.7B) sampling settings,
Swift with thinking averaged **8.2/10** for the documented profile
(range 7–10) and **6.4/10** for the original profile (5–8). The grader
checks argument fragments. The no-call case only requires no parsed call.
MLX-VLM hit the original limit three times, including one no-call pass.
The MLX weights use Liquid's separate 4-bit conversion. We also tested
the unquantized BF16 model in Transformers on MPS. For that model and the
Liquid target without a drafter, we tested only the first two columns.

A separate loopback API check used three read-only tools for transfer
previews, mail search and project listing. We gave each parameter a type and constrained allowed values
where possible. On eight new requests, the Swift tree returned the exact
function and arguments **8/8** with thinking off at 192 tokens and **8/8**
with thinking on at 4,096. These are small, different tasks. They show
that typed requests can work well without a long reasoning budget.

For the unconfirmed deletion case, the caller set `tool_choice` to
`"none"`. All four responses requested confirmation without issuing a call,
covering streaming and ordinary responses at both budgets. Keep approval
in the caller and withhold mutating tools until it has been granted.

The multi-turn renderer now joins adjacent tool responses sharing a
nonempty call ID, preserves line breaks between result parts and groups
references to tools available on the request. Those fixes align with
both official templates. The ten single-turn cases never exercised
that branch.

## Vision reference

Liquid's engine completed the full
[MMSpec test split](https://github.com/killthefullmoon/MMSpec/tree/290486861eabd746075ca776adb66175636c1fc0)
of 600 images and 723 turns. The equal-topic means were 391.1 target,
1,193.5 greedy and 1,102.0 sampled tokens/s. The corresponding published
rates are 426, 1,389 and 1,283. Greedy and sampled verification lengths
matched the published 5.00 and 4.66, including each of the six topics
rounded to two decimals. The runs used each setup's own previous replies.
The 1,024-token limit capped 443, 431 and 439 turns respectively.
In 353 sampled tree turns, the model never closed its reasoning block
before the limit. This is a speed measurement. The matched comparison
was limited to text, so there is no Swift MMSpec rate here.

## Reproduce the comparison

Use the [adapter and pinned inputs](https://github.com/sawfwair/mere-run/tree/main/scripts/lfm3-qualification)
with the two text commands below after building and preparing the models.
The test machine had a 40-core M5 Max GPU, 128 GiB unified memory,
macOS 27.2.1 and AC power mode 2. We serialized GPU jobs. Swift used
release optimization. The [vision driver](https://github.com/Liquid4All/lfm3-metal/blob/d281fd9dc549313a01cc20923a027bd9743a9082/runtimes/apple-m5-max/lfm3-vl/experiments/tools/mmbench.py)
uses the adapter's compatibility settings for the newer engine interface.

```sh
for engine in liquid mere; do
  "$PY" "$Q/benchmark.py" --engine "$engine" --runtime "$METAL" \
    --driver "$ARCHIVE/bench/run.py" --checkpoint "$TEXT" \
    --slice 0/16 --out "$OUT/$engine-148.jsonl"
done
"$PY" "$Q/report.py" "$OUT/liquid-148.jsonl"
"$PY" "$Q/report.py" --require-equal "$OUT/mere-148.jsonl"
```

Use thinking, an 8,192-token response limit, seed 1, temperature 0.1,
top-k 50 and a 1.1 repetition penalty over 64 tokens for both sampled
routes. Greedy tree decoding uses no repetition penalty. Both tree runs
use 15 draft nodes. The report checks the case IDs independently of
generation order.

To compare tool behavior, run the original profile, add thinking with
a 4,096-token budget, then add the documented prompt profile. Repeat
with `MERERUN_LFM3_DFLASH2=0` to check the target alone.

```sh
export MERERUN_LFM3_FREQUENCY_TABLE="$METAL/token_freq_mix.npy"
model=text-chat-lfm3-1.7b-qad-4bit
mere.run model benchmark tool-calls --models "$model" --json
mere.run model benchmark tool-calls --models "$model" --thinking --max-tokens 4096 --seed 1 --json
mere.run model benchmark tool-calls --models "$model" --thinking --max-tokens 4096 --seed 1 \
  --prompt-profile documented --json
```
