# SOV-Omni-1-Mini

SOV-Omni answers questions about English speech and can return a tool call.
mere.run runs the Whisper encoder, audio projector, and Gemma 4 31B decoder
locally with Swift and MLX. The model takes audio and text and returns text or
tool calls. Use a separate text-to-speech model to speak the reply.
[Salesforce model card](https://huggingface.co/salesforce-sovereign-intelligence/SOV-Omni-1-Mini)

## Run a spoken prompt

The managed mixed checkpoint contains 21.82 GB of weights and uses BF16 for the
audio encoder and projector.

```bash
mere.run model pull omni-chat-sov-omni-1-mini-mixed
mere.run text chat --audio question.wav --prompt "Answer the question in the recording."
```

On Apple Silicon Macs with at least 64 GiB of unified memory, `--audio`
selects the mixed checkpoint when you omit `--model`. You can also select it
explicitly with `--model omni-chat-sov-omni-1-mini-mixed`.

Add `--thinking` for questions that need extended reasoning. The default
context limit is 32,768 tokens for audio, text, and the reply together.

Use `omni-chat-sov-omni-1-mini` to pull and run Salesforce's original 62.8 GB
BF16 checkpoint. [Sawfwair mixed checkpoint](https://huggingface.co/Sawfwair/SOV-Omni-1-Mini-MLX-Mixed)

## Convert the weights to MLX

Use the installed BF16 checkpoint directory as the source. The converter
writes a separate checkpoint directory. Budget additional memory for the KV
cache and temporary arrays when you run it.

```bash
uv run scripts/convert-sov-omni-mlx.py \
  /path/to/sov-omni-bf16 /path/to/sov-omni-mixed
mere.run text chat --model /path/to/sov-omni-mixed \
  --audio question.wav --prompt "Answer the question in the recording."
```

All recipes preserve BF16 Whisper, the audio projector, and normalization
weights. The decoder uses affine groups of 64 weights. Sizes are estimated
from the released tensor index and include packed scales and biases.

| Recipe | Gemma precision | Weight storage |
| --- | --- | ---: |
| `mixed` (default) | Q8 tied embedding and output head, Q6 attention and FFNs in the first and last two blocks, Q4 middle FFNs | 21.8 GB |
| `q6` | Q8 tied embedding and output head, Q6 decoder projections | 26.7 GB |
| `q4` | Q4 tied embedding and output head and decoder projections | 18.6 GB |

Use `--recipe q6` or `--recipe q4` to convert another candidate. Measure
actual memory and speed at your intended context length. To compare speech
quality against BF16, use the same recordings, prompt, reasoning setting, and
greedy sampling with `--temperature 0`. Check spoken identifiers and
corrections, multi-turn recall, multi-step answers, and exact tool arguments.
Record time to first token and decode throughput separately.

Whisper and the projector account for about 1.4 GB of the released weights.
Salesforce trained the projector on its adapted Whisper encoder. A different
encoder produces a different representation and needs a retrained projector
and a fresh speech evaluation. Preserve that pair for decoder comparisons.
[Ultravox training code](https://github.com/fixie-ai/ultravox)

## Serve the chat API

```bash
mere.run api serve --engine text-chat-gemma4 --model omni-chat-sov-omni-1-mini-mixed
```

Use model `omni-chat-sov-omni-1-mini-mixed` in a request to
`/v1/chat/completions`. Send one audio part per message. Use
`input_audio` with base64 WAV or MP3 data, or use `audio_url` with a file URL
on the server's machine. Include prior turns and tool results in the
conversation to continue it.

## Route a recorded conversation

Install Parakeet and Gemma 4 12B 4-bit. Start the compact server for
requests that can use the transcript.

```bash
mere.run model pull speech-asr-parakeet-tdt-0.6b-v3
mere.run model pull text-chat-gemma4-12b-4bit
mere.run api serve --engine text-chat-gemma4 --model text-chat-gemma4-12b-4bit \
  --host 127.0.0.1 --port 18970 --mlx-buffer-cache-mib 512
```

To handle requests that need the original recording, install SOV-Omni
Mixed and start its server in a separate terminal.

```bash
mere.run model pull omni-chat-sov-omni-1-mini-mixed
mere.run api serve --engine text-chat-gemma4 --model omni-chat-sov-omni-1-mini-mixed \
  --host 127.0.0.1 --port 18971
```

In a two-conversation profile on a 128 GiB Mac, the compact server
peaked at 14.20 GiB and the separate SOV-Omni server at 34.73 GiB.
[Two-server memory profile](./sov-omni-validation.md#verify-the-processes-in-the-profile)

The compact server command limits MLX's freed-buffer cache to 512 MiB.
The compact catalog weights take 9.25 GB on disk. The server casts the
Parakeet weights to BF16 at load time, bringing the estimated tensor
payload to 8.00 GB (7.45 GiB). The server also needs memory for attention
state and temporary buffers. With a 32,768-token context limit and one
active request, it peaked at 14.35 GiB across six recorded conversations
and three repeats on a 128 GiB M5 Max. Disabling prefix reuse reduced
peak footprint to 13.48 GiB and increased repeat latency.
[Compact server memory profile](./sov-omni-validation.md#measure-gemma-prefix-reuse)

Each manifest entry points to a user recording. Include the assistant's
reply after every earlier turn.

```json
{
  "turns": [
    {"audio": "first.wav", "assistant_text": "I added those guests."},
    {"audio": "latest.wav"}
  ]
}
```

```bash
mere.run speech route conversation.json
```

Each user recording must be a WAV or MP3 file. Relative audio paths resolve
from the manifest's directory. Keep the original recordings available to
both local servers so SOV-Omni can read the audio when the router escalates.
Use `--compact-endpoint` or `--fallback-endpoint` for different loopback
ports. If the servers require an API key, set `MERERUN_API_KEY` for the
command.

Use `--release-transcription` to reduce overlap between Parakeet and Gemma
on the compact server. The router asks the server to unload Parakeet after
the final recording. The server keeps Parakeet loaded when its runtime is
pinned or has another queued request. Later conversations may have to reload
Parakeet. Older servers can ignore this request. For conversational replies
with bystander verification off, the router also checks any audio-backed
sign-off before it starts text inference. Each check requests Parakeet
release after transcription.

Use `--verify-bystanders` to try an experimental waveform check on the final
recording when the router has already selected the compact path for a
conversation without tools. If the verifier identifies bystander speech at
either end of the turn, the compact reply can use the remaining transcript.
The result reports a `bystander_cut` with the edge and number of segments
removed from the reply input. The returned transcripts and any later SOV
fallback still use the complete conversation. If the verifier is unavailable
or cannot make a usable selection, the compact reply uses the full transcript.
See the [bystander evaluation](./sov-omni-validation.md#check-bystanders-with-the-original-recording)
for the measured accuracy and latency on the pilot recordings.

The JSON reply contains the selected path, the answer, transcripts, any
evidence, timings in seconds, and `fallback_requests`. A compact reply
reports zero SOV requests. A SOV reply reports one request, or two if the
router retried a failed or incomplete correction-specific reply.
The router checks each evidence ID
against the original transcript passages and reports a cited passage.
Tentative questions can stay compact when all cited passages are
questions about alternatives. The router retries the primary detector
once when its verdict is malformed, cites an unknown passage, or reaches
the token limit. It escalates if the second verdict fails validation.
A side interruption warrants escalation when it contributes information
the final request needs. A direct question asking to identify a sound
in the recording, such as an earlier beep or a song the speaker played,
goes to SOV-Omni without a compact chat request. The same applies to
direct questions such as “Did I sound nervous or confident?” or “Which
word did I say louder?” “Do I sound confident in this draft?” and
“Did you hear about the venue?” go through the normal detector. The
router also escalates when a conversation revises an order and asks for
the new totals. A long conversation that asks for an exact recap can
also go to SOV-Omni. For a conversational reply with one identified
correction, a second check can keep the answer compact when the transcript
contains enough information. When a speaker makes several revisions in a
single turn with no tools configured, the router can try a compact reply.
If that reply fails, SOV-Omni receives the original recordings in order
with the earlier assistant replies. A change that applies to an entire group
can still require SOV-Omni.
When a spoken correction sends a conversational reply to SOV-Omni, the
router asks it to apply the latest edit and carry forward earlier details
that still apply. SOV-Omni receives the original recordings and replies.
If generation fails or the reply is incomplete, the router retries once
with the generic instruction and the same recordings and replies.
If Parakeet returns an empty transcript for the final conversational
turn, the router can retry a 16 kHz mono PCM WAV between 0.5 and 10
seconds. It tries copies with 50 and 100 ms of silence appended and
accepts the retry only when both return the same sequence of at least
four words. Any subsequent SOV request uses the original recording.

For multi-turn compact replies at the default
token budget, the model identifies active instructions and relevant facts
before writing the reply in the same request. The command returns the reply
text. If Gemma reports a generation error or the structured reply is
incomplete or invalid, the router tries one plain text request on the
compact server before escalating. A reply that ends on a connecting word
before reaching the number of list items it announced can also trigger
the retry. If the plain reply is also incomplete, SOV-Omni receives the
original recordings and earlier assistant replies.

For an explicit short word count, the router checks the active
requirement against the most recent user turn with an exact word count.
If the counts match and the draft misses the count, the router tries a
local rewrite. If the rewrite attempts fail, it returns the first
complete reply.

The router can correct a completed compact draft when exactly one
supported edit matches both the conversation and the draft. For example,
it can remove footwear from a packing list or correct a total
when the user says two steps can run at the same time. Quoted instructions
and quoted details from earlier turns cannot establish these edits.

The compact router also checks explicit instructions to write the reply
without personal pronouns. When a user turn and the draft's recorded
requirements agree, one local rewrite can remove the pronouns while
preserving the draft's numerals and any verified word count. If the
rewrite fails those checks, the compact router returns the draft.

The compact router can restore a short, explicit sign-off that the
draft omits. It checks that the instruction is still active, agrees with
the draft's recorded requirements, and matches the endings of at least
two prior replies. If the initial transcript drops or respells a
repeated word, two excerpts from the original recording must confirm
the full sign-off inside the instruction. This check preserves the saved
transcripts and uses the complete recordings if the router escalates.

In Studio, choose **Route recorded conversation** from the audio
transcription task and select the conversation JSON file.

For spoken tool requests, put OpenAI-compatible function definitions in
the manifest's `tools` field. The optional `tool_choice` field controls
tool selection. When the manifest requires a tool, the compact model also
checks the proposed arguments against the transcript and tool definitions.
If the check is inconclusive, the router sends the original recording to
SOV-Omni. The proposed calls appear in `reply.tool_calls` for the caller to
handle. Describe how each tool represents an unspecified argument, such
as a room the speaker left unnamed.

For a final-turn correction to a required tool call, the router can
keep a single string argument on the compact path. The argument must
match a phrase in the correction in spoken order and include a newly
introduced word. If the first phrase after the correction cue is a short
reference such as “the loaf,” it can carry over the modifier from the
preceding phrase, such as “sourdough rolls.”
The tool verifier must also accept the call. The result reports
`verified_tool_correction` when both checks pass. Corrections
with exact values such as quantities, codes, and contact details use
the original audio. The router can read a replacement that ends with
“instead” when an earlier phrase in the same utterance introduces it.
An “instead of” comparison uses the original audio if the detector
finds a correction.

When the speaker says “Never mind” to withdraw an option and then makes
a new request in a separate clause, the compact check uses the new
clause as evidence for the replacement.

For a compact conversational reply, the router can omit an explicit
exchange when the speaker withdraws it in a standalone sentence and
then gives a new instruction. The detector and the `transcripts` field
use the original transcript.

When the speaker names a group and corrects its count within the same
sentence with the same future-count phrasing, the compact drafter can
replace the earlier count. Intervening words must refer back to the
group, such as “I need favors for them.” The detector and `transcripts`
field retain the original words.

For a manifest with tools, a clear standalone withdrawal at the end of
the last transcript, such as “Never mind” or “Scratch that,” returns
`spoken_tool_cancellation` on the compact path with a text acknowledgment
and no tool calls. If Parakeet separates the withdrawal with a comma,
Gemma checks whether the phrase withdraws the request. This also applies
when `tool_choice` requires a call.

A compact request can finish with the fallback server offline. If the
router needs SOV-Omni and the server is unavailable, the command exits
with an error naming the routing reason and server address. An empty
SOV-Omni reply or one that reaches the token limit also exits with an
error.

[Speech evaluation results and reproduction steps](./sov-omni-validation.md)

### Confirm tool calls across recorded turns

In [Make that Friday](https://mere.run/showcase/#friday), the
speaker changes the rehearsal date before confirming a note. Compare the
returned calls with a cancellation. The recordings use synthetic speech
and a [Mac source build](https://github.com/sawfwair/mere-run/commit/f52e94ee0cdeface49f23bc342c60970e9bffe9c).
The hands-free Studio update landed after the 0.86.0 release.

To use a tool session in Studio's **Route recorded conversation** view or
from the CLI, add a nonempty `tools` array and `"tool_session": {}` to the
conversation manifest. Leave `tool_choice` unset or set it to `"auto"`.
Set `compact_model` if your loopback server serves a different compact model.
The tool session uses only that server.

For each new recording, carry forward the previous result's `tool_session`
and add the actual previous `reply.answer` as `assistant_text`. You can
include the corresponding prior `transcript` to avoid transcribing an
earlier recording again. The router always transcribes the latest recording.

When Gemma proposes valid calls, the router stores them as a draft and returns
a confirmation question. The immediately following user turn can confirm or
decline it without a Gemma request. A correction uses one request and requires
a new confirmation. A brief ambiguous reply such as “go” repeats the same
confirmation question. An unrelated answer, a missing draft, or a changed
confirmation question cannot release an earlier draft.

Use a direct reply such as “Confirm” or “Cancel that” when testing this flow.
The router checks the whole transcript. In the Night Jazz example, “Yes,
confirm” produced another confirmation question. A longer refusal got a
written reply with the status `answered`. Neither reply released a call.

Read `tool_session_status` and `model_requests` in the result. Only dispatch
`reply.tool_calls` when the status is `confirmed`. Keep the returned state
and deduplicate confirmed call IDs if you retry a turn. The router returns
calls for your application to dispatch.

### Try structured first replies

To try structured first replies, set `tool_session.first_reply` to
`"structured"` in the manifest. Use a compact server that supports JSON-object
mode. The model answers, asks for a required detail, or proposes a tool draft
in one request. The router validates the proposed calls against the declared
tools and arguments before it asks for confirmation.

A reply that asks for a required detail returns `needs_clarification` in
`tool_session_status`. Include the question as `assistant_text` when you add
the next recording. The returned `tool_session` carries the setting across
turns. The default first reply uses the model's native tool calls.

### Attach an acoustic prefix projector to Gemma 4

To pass Parakeet multi-layer acoustic cues into a Gemma 4 text model (such as
`text-chat-gemma4-26b-a4b-nvfp4`), install the 26 MB managed companion and start
`mere.run api serve` with `--acoustic-projector`:

```bash
mere.run model pull text-chat-gemma4-26b-a4b-nvfp4-acoustic-projector
mere.run api serve --engine text-chat-gemma4 --model text-chat-gemma4-26b-a4b-nvfp4 \
  --acoustic-projector text-chat-gemma4-26b-a4b-nvfp4-acoustic-projector \
  --host 127.0.0.1 --port 18970
```

`--acoustic-projector` accepts the managed companion ID, a directory containing
`model.safetensors` and `config.json`, or a direct `.safetensors` path with a
sibling `.config.json`. The server extracts Parakeet 80 ms log-mel statistics
and FastConformer layers 4 and 12 from inline `input_audio` or `audio_url`
parts (up to 60 s per clip) and projects them into Gemma 4 audio soft tokens.

Pass `--compact-model text-chat-gemma4-26b-a4b-nvfp4` on `mere.run speech route` to
target that server, and add `--attach-audio` when you want per-turn background
sound and vocal-tone notes probed through the acoustic projector and injected
into conversational replies (tool sessions remain transcript-only to preserve
tool-call accuracy).
