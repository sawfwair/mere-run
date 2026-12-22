# NVIDIA Nemotron 3.5 Decision 8B

`text-decide-nemotron-3.5-8b-nvfp4` scores named questions about text or JSON.
The Swift/MLX runtime reads NVIDIA’s original mixed NVFP4 and FP8 checkpoint.
It returns JSON with zero generated tokens.

## Example to adapt

Save this request as `ticket.json`.

```json
{
  "state": {"ticket": "Please resend the invoice for order 412."},
  "questions": {
    "team": {
      "type": "choice",
      "instructions": "Who should handle the request?",
      "criteria": {"billing": "Payments and invoices", "support": "Product issues"}
    },
    "refund": {"type": "noul", "instructions": "Is the customer asking for a refund?"},
    "priority": {
      "type": "score",
      "instructions": "How urgent is the issue?",
      "criteria": ["routine", "time sensitive", "critical"]
    }
  }
}
```

```bash
mere.run model pull text-decide-nemotron-3.5-8b-nvfp4
mere.run text decide --model text-decide-nemotron-3.5-8b-nvfp4 --input ticket.json --preflight --pretty
mere.run text decide --model text-decide-nemotron-3.5-8b-nvfp4 --input ticket.json --pretty
```

Read `answers.team.choice` for the selected key, `answers.refund.noul` for
the probability of true, and `answers.priority.score` for the expected
zero-based level. Choice and score include option probabilities and confidence.

## Controls and variants

Use an original local snapshot directory with `--model` or pull the managed ID
explicitly. Preflight counts tokens before loading weights. Inference requires
an MLX GPU. The model runs through the CLI only.

Each question gets an independent bidirectional read by default. To reuse
the state, add `"read_kwargs":{"decision_attention_layout":"state_sees_no_questions"}`
to the top-level object. This can change predictions. The state then attends
only to itself and each question sees only itself and the state.

Requests may contain up to 512 questions and 2 MiB of JSON. Choices and
scores accept 2–256 options each. A shared read allows 1,024 candidates
in total. Each read must fit within 131,072 tokens including the template.
Long reads may require substantially more memory. Oversized reads fail
without truncation. Media inputs are unsupported.

## Sources and validation

See the [pinned NVIDIA release](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4/tree/ef1a265d1bb1cf78685ef48cf249a9e3e0b28535)
for the OpenMDW-1.1 license, attribution, and decision conventions. Preflight
checks the original configuration, template, and tokenizer. Loading also checks
the tensor header and file size. Evaluate both layouts on representative
examples before using confidence thresholds.
