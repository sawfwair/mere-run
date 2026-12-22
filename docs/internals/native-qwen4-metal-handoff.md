# Qwen4 native Metal engineering handoff

**13 December 2026 · Experimental · MLX remains the default**

The first-party Swift and Metal decoder now runs Qwen4 35B A3B with thinking enabled and optional DFlash2 verification. It scored **126/128 on content and 116/128 on strict output**. Adding speculation preserved every observed response and cut the suite from 149.9 to 100.6 seconds. Sustained throughput on the fixed prompts is **143.6 tokens/s**. The next milestone is **223.6**, followed by **300 sustained**.

**Start with the four-row verification path.** Profile it against the current build, then reduce its median cost from 16.02 ms to below 12 ms. This is a proposed engineering milestone. Only end-to-end measurements establish whether we have closed the speed gap.

## Preserve the working state first

- Work in the existing `codex/native-qwen4-metal` worktree based on `6bf698dc`. Use `git worktree list` to locate it. The implementation is uncommitted. Run `git status -sb -uall` and include untracked Swift files, tests and documentation when preparing a review. Checking out the base revision alone will omit the engine.
- Preserve the local benchmark directory `.build/climb/release/`, the earlier comparison in `.build/native-qa/` and the depth replay in `.build/climb/depth*` before cleaning the build. These artifacts are local and disposable to SwiftPM. Keep machine-specific paths, raw logs and weights out of Git.
- The release directory contains `report.md`, `PLAN.md`, `summary.json`, `answers.json`, the prompt sets, run configurations and Python harnesses. Use `verified2` for the completed draft run and `reference` for its control. The first `verified` attempt hit HTTP 429 after 59 cases and was discarded.
- The separate `.build/qwen4-dflash2/` directory contains optional BF16 model weights. The [runtime guide](../runtime/text.md#qwen4-35b-a3b) gives the pinned download command. The [requirements](./native-qwen4-metal.md) record the checksum and release criteria.

## What the measurements establish

Apple M5 Max, 128 GiB, AC power, one streamed loopback request at a time. Thinking was enabled with temperature zero and seed 42. The native and MLX question runs allowed 1,920 output tokens. The earlier external comparison allowed 2,048. Loading and warm-up are excluded.

| 128-question run | Content | Strict | Total time | Decode tokens/s |
| --- | ---: | ---: | ---: | ---: |
| MLX, earlier session | 123 | 113 | 400.3 s | 39.5 |
| mometal with DFlash2, earlier session | 124 | 114 | 60.5 s | 268.7 |
| First native implementation | 124 | 114 | 271.2 s | 69.9 |
| Current native target | 126 | 116 | 149.9 s | 104.2 |
| Current native with DFlash2 | 126 | 116 | 100.6 s | 175.2 |

Both current modes produced 13,539 tokens. Visible answers, reasoning hashes, lengths and stop reasons matched on all 128 requests. No answers were blank or truncated. Peak system-wide Metal memory rose from 19.5 to 20.3 GiB with speculation. Total time to first text across the suite rose from 21.2 to 24.1 seconds.

**Keep the fixed speed test separate.** Three 256-token prompts cover an LRU cache, MoE routing and GPU profiling. Across 72 measured requests, the current target averaged 106.8 tokens/s and speculation averaged 143.6, up from 81.8 on the original native build. The speculative trials averaged 148.7 and 138.9 and finished near 135. The pooled rate is 35.8% below the earlier external result of 223.6. Keep the late slowdown in the results. Its cause remains open.

**Accuracy still needs independent validation.** Native retained every MLX content pass. R21 now gives the correct Python slice result of 13. R28 lost a strict pass to MLX because the JSON array had a Markdown fence. F06 returned an object around a transposed matrix and F21 dropped a consonant from `laboratory`. Both were content failures. Preserve these cases and add unseen multilingual, code and exact-format tasks before claiming general parity.

## Where to change the engine

The implementation lives in `Sources/MereRunQwenModel/NativeMetal/`. It uses the existing mere.run model equations, tokenizer and checkpoint layout. Keep mometal code, binaries, headers and build hooks out of this path. DFlash2 supplies an optional checkpoint. The inference implementation belongs to mere.run.

| Files | Responsibility |
| --- | --- |
| `QwenMetalWeights.swift`, `QwenMetalPlan.swift` | Validate tensor layouts, bind GPU buffers and schedule the 40 hybrid layers. |
| `QwenMetalAlgebra.swift` | Q4 and Q8 projections, stream mixing, routed expert pairing and full target head. Start profiling here. |
| `QwenMetalAttention.swift` | Recurrent updates, convolution history, dense attention and positional encoding. |
| `QwenMetalDraft.swift`, `QwenMetalSource.swift` | Five-layer BF16 proposal model, target observations and candidate selection. |
| `QwenMetalDecoder.swift` | Eight-position prefill, adaptive depth, exact prefix verification and rollback. |
| `Sources/MereRunCore/Q35/Q35Generator+NativeText.swift` | Request eligibility, loading, session ownership, streaming and route reporting. |

Keep the Q4 HC8 target, BF16 KV and FP32 recurrent state fixed. The draft screens 98,304 entries. The target scores all 248,320. Commit only the matching prefix and use the target correction at the first mismatch. A full match yields a target bonus token. Preserve the 260-element input stride, nine recurrent slots and 32-slot convolution history. Changes to block width must also account for KV and draft positions. Keep target accumulation order stable across widths.

## Next work in priority order

1. **Reduce verification cost.** Collect GPU timings for the narrow hyper-connection down projections, routed Q4 expert projections and remaining dense work at widths 1, 4 and 8. Change one layout or kernel at a time. The baseline medians are 10.94, 16.02 and 27.26 ms respectively. Keep a change only after checking token parity and repeated sustained speed.
2. **Improve proposal acceptance and cost.** Drafting costs 3.02 ms per block. Measure proposed and accepted lengths by language and prompt type. Test the shortlist and selector before changing the confidence heuristic. A 765-position replay modeled 144.6 tokens/s for the current policy and 181.4 with perfect foresight. Depth tuning alone looks insufficient. Smaller workgroups and two matrix-based target variants already failed to give consistent gains.
3. **Protect quality.** Require exact paired native outputs, no new lost passes, no blank answers and no regressions from 126 content and 116 strict on the current suite. Check intermediate activations, PLE and recurrent state against references. Investigate R28 on fresh prompts. Do not lower precision or disable thinking to meet the speed target.
4. **Make installation reliable.** Add managed provisioning of the pinned companion with integrity checks, clear diagnostics and tests for missing, corrupt and incompatible files. Today an explicit bad draft path fails loading. Omitting the path selects native target-only decoding.
5. **Qualify broader use.** Native supports single-request greedy text through 2,048 combined prompt and requested output tokens. Retrieval passed at 1,022 and 1,892 input tokens with 156 reserved for output. Implement sparse attention and test 4K, 8K, half and full advertised context. Exercise cancellation, memory pressure, repeated sessions and fallback on additional Apple Silicon devices. Keep MLX available for sampling, long context, vision, tools, constraints, prefix caching and batching.

## Resume and validate

From the native worktree on Apple Silicon, use the installed managed target and the pinned draft directory.

```bash
swift build -c release --product mere.run
swift test --filter QwenNativeMetalTests
swift test --filter Q35RuntimeTuningTests

MERERUN_QWEN4_NATIVE_METAL=1 \
MERERUN_QWEN4_NATIVE_DFLASH2_PATH="$PWD/.build/qwen4-dflash2" \
  .build/release/mere.run text chat --model vision-chat-qwen4-35b-4bit \
  --temperature 0 --max-tokens 512 --stats \
  --prompt "What is the smallest positive multiple of 15 and 24?"
```

Expect 120 and confirm the `qwen4-native-metal-dflash2` route or the loading message naming DFlash2. Omit the draft variable for `qwen4-native-metal`. Remove both overrides for MLX. For API comparisons, disable prefix caching and continuous batching, use a fresh server per arm and set `--rate-limit-per-minute 180` on loopback for the question suite.

Follow the local `PLAN.md` with fresh run names. Check the harness model root and analysis input names first. Run one GPU job at a time. Alternate target and draft twice, exclude one warm-up cycle per server, then measure six cycles per server. Divide total generated steps after first text by total elapsed decode time. Report both trials and the pooled rate. Grade completed answers separately and count unfinished requests as failures.

**Release remains blocked.** The release build, 11 native GPU tests, routing test, lint, docs checks, CLI help sweep and hygiene scans passed. Two full runs stalled in Core video extraction. Split Core runs covered all 2,736 cases with 344 skips and zero failures, including 33 passing media tests. The logs are in `.build/native-gate{2,3}.log` and `.build/gate-*.log`. Recheck the media wait and obtain a clean uninterrupted `./scripts/check.sh` before promotion. Review the separate `Package.swift` fast path for MediaIO source discovery, which retains recursive lookup as a fallback after metadata lookups stalled during the build.
