# NVIDIA Nemotron 3.5 Decision 8B

Use `text decide` to select from named options, assign a score, or estimate a
yes/no probability. The Swift/MLX runtime loads the original
[NVIDIA NVFP4 checkpoint](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4/tree/ef1a265d1bb1cf78685ef48cf249a9e3e0b28535).
It needs an MLX GPU and about 7.11 GB of storage. The managed pull includes the
OpenMDW-1.1 license and NOTICE.

## Route a ticket

Save the following as `ticket.json`. Keep the options in the order you want the
model to see them.

```json
{
  "state": {"ticket": "Please send another copy of my invoice."},
  "questions": {
    "team": {
      "type": "choice",
      "instructions": "Which team handles the request?",
      "criteria": {"billing": "Invoices or payments", "technical": "Product issues"}
    },
    "refund": {"type": "noul", "instructions": "Does the customer want a refund?"}
  }
}
```

```bash
mere.run model pull text-decide-nemotron-3.5-8b-nvfp4
mere.run text decide --model text-decide-nemotron-3.5-8b-nvfp4 --input ticket.json --preflight --pretty
mere.run text decide --model text-decide-nemotron-3.5-8b-nvfp4 --input ticket.json --pretty
```

You can also pass an original snapshot directory to `--model`. Preflight reports
the layout, number of reads, token counts, candidate order and zero-based readout
positions without loading weights. The CLI never downloads weights during a
decision. Laya remains the default model.

| Question type | `criteria` | Answer |
| --- | --- | --- |
| `choice` | Object with 2–256 named options | Selected key, confidence and option probabilities |
| `score` | Array with 2–256 levels from lowest to highest | Expected zero-based level, legend, confidence and probabilities |
| `noul` | Optional object with `false` and `true` descriptions | Probability of true |

For choice, confidence measures how far the winning probability exceeds a
uniform guess. For score, confidence measures how tightly the probabilities
cluster around the most likely level. The model scores only the supplied
options. It generates zero output tokens.

## Share the state across questions

By default, each question and the state attend to each other in an independent
read. Usage counts the state once per question. To encode the state once for
the whole request, add `"read_kwargs": {"decision_attention_layout": "state_sees_no_questions"}`
alongside `state` and `questions`.

In this layout, the state sees only itself. Each question sees itself and the
state, with its positions starting immediately after the state. Predictions can
change, even for one question. Compare both layouts on your own examples.

The CLI accepts up to 2 MiB of JSON and 512 questions. Each read is limited to
131,072 tokens including template and options. Shared reads have a total limit
of 1,024 options. The runtime rejects oversized inputs without truncation.
Available memory can limit practical read length. Media and API serving are
unsupported for this model.

## Reuse the model in Swift

For repeated requests, keep one `NemotronDecisionOperation` and call
`predict` serially. The first call loads the weights. Later calls reuse
the weights and recompute every decision. Each standalone CLI invocation
starts a new process.

```swift
import Foundation
import MereRunTextUtilities

func decide(snapshot: URL, requests: [Data]) throws -> [NemotronDecisionResponse] {
    let operation = try NemotronDecisionOperation(root: snapshot)
    defer { operation.unload() }
    return try requests.map { data in
        let request = try NemotronDecisionRequest.decode(data)
        return try operation.predict(request)
    }
}
```

## Implementation and tests

`MereRunTextUtilities/NemotronDecision` runs 34 bidirectional Ministral 3
layers with grouped-query attention, YaRN rotary positions and SwiGLU.
MLX consumes the 139 packed NVFP4 projections with E4M3 block scales and
per-tensor global scales. The other 99 projections round activations to FP8
and multiply decoded E4M3 values in BF16. Embeddings, norms and the output
head use BF16. The loader reads only the 256 candidate rows of the head.

On the M5 Max, the optimized path decodes FP8 weights once per loaded model.
The Metal kernel keeps NVFP4 weights packed until it stages a tile for
multiplication. Independent reads can share a projection batch while each
retains a private state, its own positions and a separate attention call.
The plan still reports logical reads and counts each copy of the state.
The runtime never switches attention layouts automatically.

The specialized kernels require macOS 26.2 or later, MLX GPU architecture
`applegpu_g17s` and an MLX memory limit of at least 16 GiB. Other supported
GPUs use the standard MLX path. For reproducible results in a Swift host,
use the MLX Metal library that matches the CLI build. Each benchmark
records the library hash for that build.

The loader pins the configuration, tokenizer, decision template, tensor
header and file length. These checks do not verify a local file's entire
weight payload. To exercise the original snapshot in the Swift tests, set
`MERERUN_TEST_NEMOTRON_DECISION` to its directory and run
`MERERUN_TEST_MLX_DEVICE=gpu swift test --filter NemotronDecision`.

## Performance and limits

In the December 17, 2026 benchmark with MLX 0.32.4, one loaded operation
processed repeated requests for at least a minute per workload on an
Apple M5 Max with a 40-core GPU and 128 GiB. A decision
counts as one answered question.

| Request | Independent decisions/s | Shared decisions/s |
| --- | ---: | ---: |
| Three invoice questions | 7.32 | 10.53 |
| 32 delivery checks | 7.38 | 14.38 |

The three invoice questions used 421 input tokens in independent mode
and 287 in shared mode. Both selected `billing`. See the
[paired benchmark](../benchmarks/nemotron-decision-m5-max-2026-12-17.md)
for warm request latency, CLI startup cost, longer requests and accuracy checks.

Both layouts found a fact in the middle of a repetitive 65,536-token
archive and missed it at 131,072 tokens. Both found it at 131,072 tokens
when the archive contained varied warehouse records. Test representative
inputs before relying on long-context decisions. Numerical agreement
with NVIDIA GPU inference remains unverified.
