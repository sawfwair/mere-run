# Local Messages API

`mere.run api serve` exposes native Messages routes alongside its OpenAI routes.
Claude Code owns the agent loop and executes its tools. The server runs local
inference and local tool-catalog searches; it does not execute client shell,
MCP, browser, or desktop tools.

Protocol contracts and model task outcomes have separate qualification. The
[qualification record](../internals/messages-qualification.md) includes the
passing unlocked gate and repeated native Glimmer Q8 coding and desktop cases.

## Endpoints

| Route | Purpose |
| --- | --- |
| `POST /v1/messages` | Buffered or content-block SSE generation |
| `POST /v1/messages/count_tokens` | Exact prepared prompt tokens without decoding output |
| `GET /v1/models` | OpenAI discovery with display names, effective limits, local capabilities, and pagination |
| `GET /v1/models/:id` | Individual served model metadata |
| `HEAD /api/hello` | Connection probe |

The Messages routes accept `?beta=true`. The `anthropic-version` header accepts
`2023-06-01` and `2026-10-21`; omission selects `2023-06-01`. The latter rejects
`temperature`, `top_p`, and `top_k`, assistant document blocks, and user text
citations, as specified by the [API migration guide](https://platform.claude.com/docs/en/api/migration-2026-10-21).

Use `x-api-key` or `Authorization: Bearer` with the server's configured key.
Both headers can carry the same key. Conflicting or duplicate credentials fail.
Non-loopback serving retains the existing API-key requirement.

Messages errors contain `type`, `error`, and `request_id`. Responses also include
`request-id`. Streaming errors terminate the SSE stream without a successful
terminal event. Messages streams never use the OpenAI completion sentinel.

## Adapter capabilities

Inspect each model's `local_capabilities` before sending advanced options.
Capability metadata describes implemented adapter behavior, not task success.

| Feature | Native Glimmer adapter | Qwen and Gemma adapters | Other native text adapters |
| --- | --- | --- | --- |
| Buffered text | Implemented | Implemented | Implemented |
| Messages SSE text and thinking | Implemented | Implemented | Explicit unsupported error |
| Exact text counting | Implemented | Implemented | Explicit unsupported error |
| Ordered multiple images | Implemented, including image-token expansion | Explicit unsupported error | Explicit unsupported error |
| Custom tools and typed arguments | Implemented | Implemented | Explicit unsupported error |
| Adaptive thinking and effort | Low, medium, high, xhigh | Adaptive; declared Qwen effort presets | Explicit unsupported error |
| Exact thinking-token budgets | Explicit unsupported error | Explicit unsupported error | Explicit unsupported error |
| Local tool search and deferred references | Regex and BM25 | Regex and BM25 | Explicit unsupported error |
| Tool-result and thinking clearing | Implemented | Implemented | Explicit unsupported error |
| Native prefix reuse | Bounded marked text and image prefixes | Zero Messages cache accounting | Zero Messages cache accounting |
| Text documents and text PDFs | Implemented | Implemented | Implemented |
| Strict tools and constrained JSON schema | Native recipient/ATEM grammar; bounded schema subset | Switchable-thinking adapters; bounded schema subset | Explicit unsupported error |
| Generated citations | Explicit unsupported error | Explicit unsupported error | Explicit unsupported error |
| PDF page images, including scans | PDFKit rendering on macOS | Text extraction only | Text extraction only |

Effort selects the model's coarse reasoning strength. It does not promise an
exact reasoning-token budget. Fixed-reasoning Qwen variants accept their single
`high` effort preset; other effort requests fail explicitly. Switchable Qwen and Gemma adapters also accept
`thinking.type: "disabled"`; fixed-reasoning adapters reject it explicitly.
Glimmer does not advertise a mode that disables
internal reasoning. Returned thinking uses `mere.v1.` continuity tokens,
authenticated with the installation key at `~/.mere/api/reasoning.key`. Replay
must preserve the exact thinking text and token. Foreign or modified tokens
fail explicitly.

Tool schemas retain nested JSON values and local references. Completed calls
are checked before the server releases executable tool blocks. Unsupported
strict enforcement or schema constraints fail before generation. Tool names and IDs exposed to the
client remain unchanged. `local_capabilities.tool_schema_subset` lists supported
schema keywords. It includes local references, nested objects and arrays, enums,
constant values, unions, schema alternatives, bounded value constraints, and
the `uri` string format used by client tools. Unsupported schema keywords and
formats fail before generation.

Regex search accepts patterns up to 200 characters and runs with bounded
matching time. BM25 accepts queries up to 500 characters. Catalogs support up to
10,000 deferred tools, results default to five, and explicit limits range from
1 through 10,000. Results have deterministic ordering. Internal rounds share
one admission lease, cancellation, and output budget.

Context clearing applies before counting and generation. Tool results retain
their matching IDs, exclusions, and recent results. Responses report applied
edits and tokens cleared. Cache markers remain attached to their content after
edits, and internal search rounds do not report the same clearing twice.
Markers inside tool-result content and on non-deferred tools retain their
boundaries when later content or tool definitions change.
Moving a marker earlier also limits reuse of existing cached entries.
Server-side compaction strategies fail explicitly;
client-side conversation replacement remains available.

Glimmer's native prefix cache retains at most two entries and 65,536 tokens in
total, with five-minute or one-hour expiry refreshed on actual reuse. Identity
includes authentication scope, resident model, template revision, adapter
settings, prepared tokens, and the resized pixels of covered images. Target KV
and projected draft context are retained together, so speculative decoding
remains available after a hit. Changed tokens or covered images invalidate
reuse; later screenshots can change without invalidating an earlier causal
prefix. Model unloading releases the cache through the residency policy.

A separate scoped cache retains at most eight images and 8,192 image-feature
tokens with five-minute expiry. Feature reuse does not count as a protocol
cache read. Prefix usage reports actual retained KV reads and writes, including
covered image expansion. Cache warming requires `max_tokens: 0` and a supported
cache breakpoint; counting and generation apply the same prepared boundaries.

Documents accept inline text and base64 text or PDF data. On macOS, text-only
adapters use PDFKit text extraction with page boundaries. Glimmer receives both
extracted text and rendered page images, including image-only scans and diagrams.
Page images stay inside their document's ordered page boundaries. Preparation,
counting, generation, and cache identity include their actual image expansion.
Document identity, title, and context remain attached to the canonical input.

Limits are 20 MiB of input, 100 pages, 64 Mi pixels, and 64 MiB of rendered PNG
data across the request. Input bytes and page count apply per document. Each raster has a maximum edge of 1,536 pixels, at up to two
pixels per PDF point. Encrypted, unreadable, oversized, and incompatible documents
fail explicitly. Image-only PDFs require the Glimmer vision adapter; text-only
adapters reject them. Remote document URLs, hosted web search, hosted code
execution, remote MCP hosting, Files, Batches, account services, and billing are
outside this API.

## Constrained output

Native Glimmer and switchable-thinking Qwen and Gemma adapters accept
`strict: true` custom tools and `output_config.format` with `type: "json_schema"` and an object-valued
`schema`. Inspect `strict_tools`, `json_schema`, and `constrained_schema_subset`
in model discovery. Fixed-reasoning Qwen and Gemma adapters reject these options.

The adapter compiles the schema into a grammar and checks candidate tokens before
committing them. Final-target decoding retains the request's sampling controls;
MTP, DFlash, and continuous batching do not run for constrained responses.
Generation fails explicitly if its output budget ends before completion or no
admissible token exists. After 256 rejected candidate draws, native Glimmer
builds an exact admissible-token mask and applies the same sampling controls.
Qwen and Gemma return an explicit error after 256 rejected candidates. The server never
returns a malformed executable tool as a successful response. These bounds do
not guarantee task accuracy or a particular decode rate.

Supported constraints include basic JSON types, nullable type unions, nested
objects and arrays, `required`, `enum`, `const`, `anyOf`, and nonrecursive local
references through `$defs` or `definitions`. Objects require
`additionalProperties: false` and support up to 64 properties. Array bounds
support integers from zero through 128. Grammar nesting is limited to 32 levels,
with additional compiled-size limits. Object keys follow alphabetical order.
Unsupported constraints, including numeric ranges, string patterns and formats,
`oneOf`, `allOf`, and recursive references, fail during preparation. Ordinary
non-strict tools retain their broader validation subset.

Qwen and Gemma constrained requests require thinking to be omitted or disabled.
Glimmer keeps its native reasoning channels and accepts adaptive thinking with
constrained output. All constrained requests reject stop sequences, deferred
loading, tool search, and simultaneous JSON-schema output and tools. Strict tools support automatic or required selection, a named
tool, and up to 16 parallel calls; single-call mode permits one. When any active
tool is strict, the grammar enforces the schemas of all active tools.
Client-visible tool names and argument types remain unchanged. Tool calls are
buffered until the turn is complete and validated. Qwen and Gemma automatic text answers stream from the text branch without exposing their JSON
envelope or tool arguments. JSON-schema text streams without interpreting text
inside JSON strings as reasoning or tool markup.

Glimmer constrains native channel headers separately from their bodies. Its
`to=self` reasoning streams separately; its `to=user` answer follows the requested
schema. Strict tools use an internal JSON envelope with typed arguments and up to
16 calls when parallel calls are enabled. Object keys appear in alphabetical
order. The adapter validates the complete native turn before publishing calls;
the internal envelope never appears as visible text. Automatic text answers
stream from the envelope's text branch. The adapter explains that the `text`
branch is a user-facing answer and `tool_calls` requests client execution.

Strict tool arguments use JSON escaping throughout. Literal tags, entity text
such as `&amp;`, Unicode, and quoted strings retain their values. The server does
not HTML-decode arguments. Ordinary requests retain the released ATEM format,
whose parameter values also preserve literal entity text.

Strict tools require a closed object parameter schema. Parameters can contain
nullable type unions, `anyOf`, arrays, enums, constants, and nonrecursive local
references within the declared subset. Generated tool names are JSON data in strict mode;
output does not use them as native channel recipients. JSON escapes represent control
characters. Unsupported schemas and combinations fail during preparation.

The final-target Glimmer decoder advances grammar state with exact tokenizer
bytes. It retains unfinished UTF-8 scalars and rejects invalid sequences or
partial scalars that cannot match a reachable grammar symbol. Rejected
candidates cannot publish reasoning, text, or executable calls. An incomplete native turn fails even if an inner JSON value completed.
DFlash is disabled for constrained requests until speculative matcher rollback
is qualified. The [Glimmer Q8 qualification record](../benchmarks/glimmer-constrained-messages-2026-11-20.md)
reports initial checkpoint outcomes, failures, and per-phase timing. The
[tool-string follow-up](../benchmarks/glimmer-tool-strings-2026-11-20.md) records
JSON-envelope validation and exact literal-value checks alongside synthetic model
and SDK coverage. This evidence covers the recorded requests and artifact.

The additional schema instructions enter shared prompt preparation, so token
counts include them. Changing a schema changes the prepared prefix. Desktop
trials in these records use ordinary tool decoding. Constrained-output
qualification does not qualify untested adapters or every combination of options.

Thinking progress updates (`display: "updates"`) are unsupported. Claude Code
2.1.316 retries without that display option; native thinking remains available.
The connection preview reports this boundary. The same client requests
`output_config.effort.high` by default. For adapters without effort control,
including Gemma, the connection command configures
`CLAUDE_CODE_EFFORT_LEVEL=auto` in the selected settings scope. Claude Code omits
the effort field and retains adaptive thinking. This uses the client's
[documented effort omission](https://code.claude.com/docs/en/model-config#send-no-effort-level).
Explicit effort requests to those adapters still fail before generation.
Effort caps in other client settings can force a level even with `auto`; remove
an incompatible cap or choose an adapter supporting effort.

Switching from this omission setting to an effort-capable model removes the
old model's `auto` override, restoring client effort selection. A `null` in the
connection preview's environment patch means that key will be removed. Existing
supported effort preferences are preserved.

Initial Messages usage includes confirmed input and cache accounting. During
prefill, out-of-band ping events can arrive before `message_start`. Text and
thinking stream after prefill; completed tool inputs are published only after
validation.

## Connect Claude Code

The example below uses the original Glimmer 30B. To use
[Glimmer 1.5 INT4](./text.md#glimmer-1-5-int4), install its matching pair and
use `vision-chat-muse-glimmer-1.5-30b-int4` as the model ID in both the
server and client. Constrained requests use the target alone.

Start the server explicitly with an installed model:

```sh
mere.run api serve --engine text-chat-muse-glimmer \
  --model vision-chat-muse-glimmer-30b --context-size 65536
```

Then preview the client configuration:

```sh
mere.run api connect claude-code \
  --base-url http://127.0.0.1:8080 \
  --model vision-chat-muse-glimmer-30b
```

The preview warns about small contexts. The default tool catalog can cause
frequent client compaction at 32k. Use a larger context where the local model
supports it, then rerun the connection command to copy the actual server limit.

The default destination is `.claude/settings.local.json` in the working
project. Add `--write` to apply the merge. Use `--scope user` explicitly for
`~/.claude/settings.json`, or `--json` for a machine-readable preview. The
command preserves unrelated settings and MCP registrations, and refuses to
replace a different credential helper without an explicit settings edit.

The helper reads `MERERUN_API_KEY`; `--api-key-env NAME` selects another variable.
Set that variable in the environment used to launch Claude Code. The command
never writes or prints its value. Existing `ANTHROPIC_API_KEY` or
`ANTHROPIC_AUTH_TOKEN` settings must be resolved explicitly because they can
override the helper. Active Bedrock, Vertex, or Foundry provider selectors also
fail with instructions to remove the conflicting selector.

The qualification candidate is Claude Code **2.1.316**. Qualification applies to
the models, modes, and task cases in the qualification record.
Other installed versions are reported as unqualified. The connection command
does not install models, start services, alter permissions, impersonate Claude
model identities, or disable advanced features to hide adapter gaps.

For manual configuration, merge the following into
`.claude/settings.local.json`. Replace the example limits with the effective
values from `GET /v1/models/:id`; this example uses Glimmer's served limits.
Keep existing permission and MCP settings.

For an adapter with no effort control, add
`"CLAUDE_CODE_EFFORT_LEVEL": "auto"` to that project's `env` object. The generated
connection settings include it automatically for those adapters.

```json
{
  "model": "vision-chat-muse-glimmer-30b",
  "apiKeyHelper": "printenv MERERUN_API_KEY",
  "env": {
    "ANTHROPIC_BASE_URL": "http://127.0.0.1:8080",
    "ANTHROPIC_MODEL": "vision-chat-muse-glimmer-30b",
    "ANTHROPIC_DEFAULT_OPUS_MODEL": "vision-chat-muse-glimmer-30b",
    "ANTHROPIC_DEFAULT_SONNET_MODEL": "vision-chat-muse-glimmer-30b",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL": "vision-chat-muse-glimmer-30b",
    "ANTHROPIC_DEFAULT_FABLE_MODEL": "vision-chat-muse-glimmer-30b",
    "ANTHROPIC_SMALL_FAST_MODEL": "vision-chat-muse-glimmer-30b",
    "CLAUDE_CODE_SUBAGENT_MODEL": "vision-chat-muse-glimmer-30b",
    "ANTHROPIC_CUSTOM_MODEL_OPTION": "vision-chat-muse-glimmer-30b",
    "CLAUDE_CODE_MAX_CONTEXT_TOKENS": "65536",
    "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "4096"
  }
}
```

All model inference stays local. Claude Code can independently make optional
network requests, including fast-mode checks, WebFetch safety checks, and
telemetry. See the [Claude Code gateway compatibility guide](https://code.claude.com/docs/en/llm-gateway-protocol)
for client behavior and optional network configuration.

## Qualify advanced combinations

With a capable local model already served and the official Anthropic Python SDK
installed in your test environment, run:

```sh
python scripts/qualify-messages-native.py \
  --base-url http://127.0.0.1:8080 \
  --model vision-chat-muse-glimmer-30b --search regex \
  --output /tmp/messages-native-qualification.json
```

The harness checks real prepared counts, cache warming or explicit rejection,
deferred discovery, streaming, context edits, a synthetic two-page PDF, and
signed reasoning replay. It compares usage with independently counted internal
rounds. Use `--search bm25` for that search variant. It reads credentials from
`MERERUN_API_KEY`, or the variable named by `--api-key-env`, and never includes
their values in the report. Without a value, it uses a placeholder credential for an
unkeyed loopback server; a keyed server rejects that credential.

`--cache-only` selects warming, reuse, and moving-marker checks, using a real
signed-thinking seed. Reports identify the selected checks; a passing report
qualifies that selection.

This opt-in check requires installed assets and makes inference requests. It
does not start services, install models, or execute client tools. The scripted
prior tool exchange and generated lookup request qualify API combinations;
coding and desktop task evidence remains separate. See the
[qualification record](../internals/messages-qualification.md) for tested SDK
versions, native results, and remaining gaps.

For ordered-image checks, supply two labeled PNG or JPEG fixtures with
`--vision-images first.png second.png --vision-labels ALPHA BETA`. The harness
swaps their order and checks each generated first-image label against your
fixture labels, exact input usage, covered-image cache identity, and text
prefix reuse across changed images when the adapter supports caching.
Add `--vision-only` to run those checks. By default, the label task requests low
effort where the adapter advertises it and keeps adaptive thinking enabled.
Use `--effort high --max-tokens 2048` to apply the declared high effort and full
output budget to both counting and generation. Unsupported effort fails before
generation with the supported levels or instructions to omit the option.
