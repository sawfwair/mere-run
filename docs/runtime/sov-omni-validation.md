# SOV-Omni speech evaluation

[SOV-Omni setup and recorded conversation routing](./sov-omni.md)

## Evaluate spoken chat

Start one model server at a time and send the same cases and token budget to
each server. The synthetic suite checks spoken arithmetic, corrected digits,
recall across turns, exact tool arguments, injected noise, and an encoder
window boundary. macOS generates the synthetic recordings locally.

```bash
python3 scripts/validation/qualify-sov-omni.py --synthetic \
  --model omni-chat-sov-omni-1-mini-mixed --output mixed-smoke.json
```

For a broader comparison, download the pinned VoiceBench OpenBookQA split.
The harness selects the same 48 clips for every model at the default seed.
It asks for one answer letter and counts unparseable responses as misses.
The report records the dataset hash, row IDs, raw model responses, and
request times after warmup. This subset score uses the local harness's
scoring rules. [VoiceBench](https://github.com/MatthewCYM/VoiceBench)

```bash
hf download hlt-lab/voicebench openbookqa/test-00000-of-00001.parquet \
  --type dataset --revision b02edcef1330480be3a11bd6f7434ac32f05ad08 \
  --local-dir .build/voicebench
uv run --python 3.12 --with pyarrow==23.0.1 python scripts/validation/qualify-sov-omni.py \
  --voicebench-parquet .build/voicebench/openbookqa/test-00000-of-00001.parquet \
  --model omni-chat-sov-omni-1-mini-mixed --output mixed-openbookqa.json
```

Repeat with `omni-chat-sov-omni-1-mini` to measure the change from BF16.
To compare with a different model, serve `omni-chat-nemotron3-nano-30b-a3b-bf16`
using `--engine text-chat-nemotron-omni`. Pass the served model ID to the
harness and use a new report path. The harness sends local file URLs to native
Nemotron Omni and inline audio to SOV-Omni. Use `--limit 455` for the full split.

## Reference run

On a 128 GiB Apple Silicon Mac, the three models answered the same 48 clips at
temperature 0 and a 64-token output limit. Both SOV-Omni variants also passed
all six synthetic cases.

| Model | Correct answers |
| --- | ---: |
| SOV-Omni MLX Mixed | 44/48 |
| SOV-Omni BF16 | 45/48 |
| Nemotron 3 Nano Omni BF16 | 35/48 |

For these short answers, median request time was 1.66 seconds for Mixed and
1.28 seconds for BF16. In a separate six-request-per-model streaming run on
the same host, Mixed decoded at a median of 16.10 tokens/s and BF16 at 7.50
tokens/s. The mixed weights use 21.82 GB of storage, down from 62.77 GB.

## Parakeet with Gemma 4 12B

For a smaller spoken-question pipeline, run Parakeet and pass its transcript
to Gemma 4 12B 4-bit. Both steps run locally.

```bash
mere.run model pull speech-asr-parakeet
mere.run model pull text-chat-gemma4-12b-4bit
transcript="$(mere.run speech transcribe question.wav --backend parakeet --no-timestamps --quiet)" &&
  mere.run text chat --model text-chat-gemma4-12b-4bit --require-installed --prompt="$transcript"
```

For the matched evaluation, serve `text-chat-gemma4-12b-4bit` with
`--engine text-chat-gemma4 --host 127.0.0.1 --rate-limit-per-minute 240`.
Each audio case makes one transcription request per audio turn and one chat
request. Pass `--asr-model speech-asr-parakeet` to the evaluation harness
and keep the same VoiceBench arguments. The JSON records the transcripts
and times both steps. Repeat with `--reference-text` and a new report path
to measure the decoder with VoiceBench's written prompts.

Gemma 4 12B already supports direct waveform input. Compare that input and
the Parakeet pipeline on recordings with overlap, noise, and timing cues
before training a separate projector. [Gemma 4 12B architecture](https://blog.google/innovation-and-ai/technology/developers-tools/introducing-gemma-4-12B/)

In the 48-clip pilot, the 4-bit decoder scored 39/48 from captured Parakeet
transcripts and 41/48 from the written prompts. Both runs used MLX-VLM on
CPU. The same 4-bit checkpoint scored 21/48 with waveform input and 20/48
after swapping in the cached 8-bit audio projector. The complete 8-bit
checkpoint scored 38/48 on the same CPU waveform path. The live Parakeet
and 8-bit Gemma cascade passed all six synthetic cases.

A local 1.25 GB BF16 copy of Parakeet and the 4-bit Gemma base weights total
8.00 GB on disk. The compact pair answered a spoken arithmetic question
end to end on CPU. The catalog's upstream Parakeet file stores FP32 weights
and takes 2.51 GB on disk. The runtime casts those weights to BF16 during
loading.
[Catalog Parakeet checkpoint](https://huggingface.co/mlx-community/parakeet-tdt-0.6b-v3/tree/ed2b7e8c15f9aaa0b5772e2efb986255eaef7e15)

## Route spoken multiple-choice questions

The router transcribes the recording with Parakeet, restores choice boundaries,
and asks Gemma 4 12B with the choices in two different orders. It accepts a
small-model answer when both responses select the same choice after remapping
the letters. It sends the original audio to SOV-Omni when the transcript lacks
clear choices or the responses disagree or contain an invalid answer.

Serve Gemma and Parakeet at one endpoint and SOV-Omni at another. In this
example, the compact endpoint listens on port 18970 and SOV-Omni on 18971.
Run each server command in a separate terminal.

```bash
mere.run api serve --engine text-chat-gemma4 --model text-chat-gemma4-12b-4bit \
  --host 127.0.0.1 --port 18970 --rate-limit-per-minute 1000
mere.run api serve --engine text-chat-gemma4 --model omni-chat-sov-omni-1-mini-mixed \
  --host 127.0.0.1 --port 18971 --rate-limit-per-minute 1000
```

```bash
python3 scripts/validation/qualify-sov-omni.py \
  --endpoint http://127.0.0.1:18970 \
  --model text-chat-gemma4-12b-4bit --asr-model speech-asr-parakeet \
  --fallback-endpoint http://127.0.0.1:18971 --route-audio question.wav
```

To evaluate the router, use the same endpoints and replace `--route-audio`
with `--voicebench-parquet`, `--limit`, `--seed`, and `--output`. The benchmark
excludes the original 48 clips selected with seed 27 by default. It scores
both models on every held-out clip and records the router's choice and reason.

The native mere.run run used 96 held-out OpenBookQA clips sampled with seed
20261204 and the local BF16 Parakeet copy. The compact model answered all 75
requests it retained correctly. SOV-Omni answered 17 of the 21 escalations
correctly.

| Policy | Correct answers | Requests kept on the compact path |
| --- | ---: | ---: |
| Compact with the raw transcript | 74/96 | 96/96 |
| Restore choice boundaries and escalate invalid answers | 87/96 | 89/96 |
| Restore choices and check both orders | 92/96 | 75/96 |
| SOV-Omni on every recording | 90/96 | 0/96 |

The recordings in this benchmark are synthesized multiple-choice questions.

## Route recorded questions and voice commands

Run the paired human-speech evaluation with the local endpoints from the
previous section. The harness selects 24 questions with short free-form
answers from VoiceBench SD-QA and 24 smart-home commands from the Fluent
Speech Commands test set. It repeats each clip with a real recording of
rain mixed at an 8 dB clip-level signal-to-noise ratio.
[VoiceBench SD-QA](https://huggingface.co/datasets/hlt-lab/voicebench)
[Fluent Speech Commands in SUPERB](https://huggingface.co/datasets/s3prl/superb)
[ESC-50 noise recording credits](https://github.com/karolpiczak/ESC-50/blob/master/LICENSE)

The router asks Gemma 4 12B to answer the Parakeet transcript twice using
different wording. It keeps an answer or tool call when both responses agree
and meet the expected format. It sends the original audio to SOV-Omni on
disagreement or missing output. The harness also runs SOV-Omni on every clip
to establish a baseline. Scoring uses normalized exact match for factual
answers and exact action, object, and location for commands. The harness
grades the tool calls without running them.

Install Hugging Face CLI, FFmpeg, and uv. Download the pinned input files and
run the evaluation.

```bash
hf download hlt-lab/voicebench sd-qa/aus-00000-of-00001.parquet \
  sd-qa/ind_s-00000-of-00001.parquet --type dataset \
  --revision b02edcef1330480be3a11bd6f7434ac32f05ad08 \
  --local-dir .build/human-voice-router/voicebench
hf download s3prl/superb ic/test-00000-of-00001.parquet --type dataset \
  --revision 4b5ccb1d4776ce2af83f86a175137663835f0b1c \
  --local-dir .build/human-voice-router/superb
curl -fsSL \
  https://raw.githubusercontent.com/karolpiczak/ESC-50/f2fd956acf66ebd9ac7e2110711aa78dd684d042/audio/3-143929-A-10.wav \
  -o .build/human-voice-router/rain-source.wav
ffmpeg -i .build/human-voice-router/rain-source.wav -ac 1 -ar 16000 \
  -c:a pcm_s16le .build/human-voice-router/rain.wav
uv run --python 3.12 --with pyarrow==23.0.1 python scripts/validation/qualify-human-voice.py \
  --sd-qa-aus .build/human-voice-router/voicebench/sd-qa/aus-00000-of-00001.parquet \
  --sd-qa-ind-s .build/human-voice-router/voicebench/sd-qa/ind_s-00000-of-00001.parquet \
  --superb .build/human-voice-router/superb/ic/test-00000-of-00001.parquet \
  --rain .build/human-voice-router/rain.wav --output .build/human-voice-router/paired.json
```

The reference run used 8.00 GB of weights for 4-bit Gemma 4 12B and a local
BF16 Parakeet copy. The fallback used SOV-Omni MLX Mixed. Both models used
greedy decoding and a 96-token output limit.

| Recording | Requests kept on the compact path | Router exact matches | SOV-Omni exact matches |
| --- | ---: | ---: | ---: |
| Factual questions, clean | 9/24 | 2/24 | 4/24 |
| Factual questions, with rain | 8/24 | 3/24 | 4/24 |
| Voice commands, clean | 23/24 | 24/24 | 24/24 |
| Voice commands, with rain | 23/24 | 24/24 | 24/24 |
| All requests | 63/96 | 53/96 | 56/96 |

All 46 commands kept on the compact path were correct. Only 4 of the 17
factual answers kept on that path matched the reference. Both compact prompts
gave 1953 as Scrooge McDuck's debut year even with a correct transcript. The
reference answer was 1947.

Replaying the results with request types supplied, applying the agreement
check only to commands, and sending all factual questions to SOV-Omni kept
46 of 96 requests on the compact path and matched the always-SOV score of
56 of 96. This sample contains single-turn requests and one added noise
condition. The 8.00 GB figure measures weight storage.

## Route recorded conversations

The Audio MultiChallenge pilot replays each conversation's recorded user
turns and supplied assistant replies. It grades only the response to the
final user turn. SOV-Omni receives each user recording with its original
background sounds. Gemma 4 12B receives Parakeet's transcript of each turn.

The router keeps the compact reply when two independently prompted answers
agree on material details and the transcript doesn't explicitly ask about
an audio cue. A third compact call checks that agreement. The router sends
the original audio history to SOV-Omni when it detects an explicit cue,
an empty transcript, a truncated reply, or disagreement. The evaluation
also collects an always-SOV baseline. [Audio MultiChallenge](https://huggingface.co/datasets/ScaleAI/audiomc)

Use the same two local servers as in the single-turn evaluation. To replay
the pilot, download its 20 public rows and Scale's audio-cue index into
a fresh directory.

```bash
mkdir -p .build/audio-multichallenge
hf download ScaleAI/audiomc metadata/audio-cue-im.txt --type dataset \
  --revision 90ea11040fd05f41cf433b90f97ada45d847c500 \
  --local-dir .build/audio-multichallenge
for row in 285 159 286 53 381 350 232 111 319 231 46 278 47 27 51 326 332 31 372 201; do
  curl -fsSL --retry 2 \
    "https://datasets-server.huggingface.co/rows?dataset=ScaleAI%2Faudiomc&config=default&split=test&offset=$row&length=1" \
    -o ".build/audio-multichallenge/index-$row.json"
done
python3 scripts/validation/qualify-audio-multichallenge.py prepare .build/audio-multichallenge
python3 scripts/validation/qualify-audio-multichallenge.py run .build/audio-multichallenge
```

The harness writes `grading-packet.json` with two unlabeled candidate replies
per conversation. For each conversation ID in `grades.json`, enter an
object with keys `A` and `B`. Each value is an array of booleans in rubric
order. A conversation passes if its reply meets every rubric item.
Run the score stage after grading.

```bash
python3 scripts/validation/qualify-audio-multichallenge.py score .build/audio-multichallenge
```

The pilot used 104 user recordings across 20 conversations of three to eight
user turns each. It sampled four conversations per group from 432 indexed
rows. The dataset service rejected two ten-row pages. Both models used
short-answer prompts and a 512-token output limit. A single review graded
the replies against Scale's rubrics with the model identities hidden.

| Group | Kept on compact path | Always compact | SOV-Omni Mixed | Router |
| --- | ---: | ---: | ---: | ---: |
| Inference memory | 2/4 | 4/4 | 4/4 | 4/4 |
| Instruction retention | 2/4 | 3/4 | 3/4 | 3/4 |
| Self-coherence | 2/4 | 2/4 | 0/4 | 1/4 |
| Spoken corrections | 0/4 | 0/4 | 2/4 | 2/4 |
| Audio cues | 2/4 | 1/4 | 1/4 | 1/4 |
| All conversations | 8/20 | 10/20 | 10/20 | 11/20 |

The router passed 42 of 54 individual rubric items. Always compact passed
35, and always SOV-Omni passed 41. Neither model identified the printer jam
or recalled the earlier thunder. All 12 escalations came from disagreement
between compact replies. A replay using the benchmark's spoken-correction
labels to select SOV-Omni kept 16 of 20 conversations on the compact path
and passed 12. The replay depends on labels available during grading.
The pilot used fixed conversation histories with recorded interruptions and
background sounds. It measured final replies and did not measure live
turn-taking or barge-in.

## Detect spoken corrections from transcripts

The correction router first transcribes each user turn. It looks for stacked
reversals and explicit requests about sounds. For other conversations, a
short Gemma 4 12B call checks whether the final reply depends on resolving
a spoken correction or an interruption. A correction verdict must point to
a user turn and quote words from that transcript. The router only receives
the recordings and prior assistant replies.

Run a recorded conversation through both local server endpoints with the
`route` command. Create a JSON file with each user recording and the
assistant reply that followed it. Omit the assistant reply for the final
user turn. Audio paths can be absolute or relative to the JSON file.

```json
{
  "turns": [
    {"audio": "first.wav", "assistant_text": "I added those guests."},
    {"audio": "latest.wav"}
  ]
}
```

```bash
python3 scripts/validation/qualify-audio-multichallenge.py route conversation.json
```

The command prints the selected model path, the routing reason, the answer,
and the transcripts. It sends the recorded history to SOV-Omni only when
the router escalates.

Use a separate directory with the dataset index pages and the audio-cue
metadata to evaluate the correction policy. Exclude the original pilot
before choosing the new conversations. To download only the held-out
sample, use the earlier download loop with these row numbers.

```text
78 287 289 382 430 161 224 4 244 12 102 230 99 375 255 271 9 336 65 211
```

```bash
python3 scripts/validation/qualify-audio-multichallenge.py prepare .build/audiomc-correction \
  --seed 59 --exclude-fixtures .build/audio-multichallenge/fixtures.json
python3 scripts/validation/qualify-audio-multichallenge.py run .build/audiomc-correction \
  --policy corrections
python3 scripts/validation/qualify-audio-multichallenge.py score .build/audiomc-correction
```

The benchmark collects both model replies for the blinded grading step.
Use the same grading packet format as for the agreement policy.

The held-out run used 120 recorded user turns across 20 new conversations.
The router used the recorded history for every decision. One review graded
the final replies against 81 rubric items with model identities hidden.

| Policy | Kept on compact path | Full conversation passes | Rubric items passed |
| --- | ---: | ---: | ---: |
| Always compact | 20/20 | 7/20 | 60/81 |
| SOV-Omni Mixed | 0/20 | 8/20 | 66/81 |
| Correction router | 15/20 | 9/20 | 65/81 |

All four conversations in the spoken-edit group escalated. Two had verified
quotes, and two escalated because the detector response failed quote
validation. SOV-Omni recovered a revised garden list and a corrected order
number and arrival estimate. A fifth escalation followed an earlier
interruption. Both models missed the referenced pet in that conversation.
The results measure fixed-history replies on a balanced sample.

## Evaluate the native speech router

The benchmark can exercise the native command on a fresh, balanced sample.
Recreate the 432-row index used for selection and combine the earlier
manifests to exclude their 40 conversations. The seed selects 12 new
conversations per group. For the native runs and the profile below, start
both servers with `--context-size 32768`. The compact server used Parakeet
TDT 0.6B v3 BF16 and Gemma 4 12B IT MLX 4-bit.

```bash
mkdir -p .build/audiomc-release
hf download ScaleAI/audiomc metadata/audio-cue-im.txt --type dataset \
  --revision 90ea11040fd05f41cf433b90f97ada45d847c500 \
  --local-dir .build/audiomc-release
for offset in $(seq 0 10 450); do
  case "$offset" in 130|170) continue ;; esac
  curl -fsSL --retry 2 \
    "https://datasets-server.huggingface.co/rows?dataset=ScaleAI%2Faudiomc&config=default&split=test&offset=$offset&length=10" \
    -o ".build/audiomc-release/index-$offset.json"
done
jq -s '{cases: map(.cases) | add}' .build/audio-multichallenge/fixtures.json \
  .build/audiomc-correction/fixtures.json > .build/audiomc-release/exclusions.json
python3 scripts/validation/qualify-audio-multichallenge.py prepare .build/audiomc-release \
  --per-axis 12 --seed 104 --exclude-fixtures .build/audiomc-release/exclusions.json
mkdir -p .build/audiomc-release/runner
cp .build/debug/mere.run .build/audiomc-release/runner/
cp -R .build/debug/MereRun_MereRunCLI.bundle .build/audiomc-release/runner/
for dependency in llama.framework magentart.framework libonnxruntime.1.20.1.dylib; do
  ln -s "$PWD/.build/debug/$dependency" ".build/audiomc-release/runner/$dependency"
done
.build/audiomc-release/runner/mere.run speech route --help
python3 scripts/validation/qualify-audio-multichallenge.py run .build/audiomc-release \
  --policy corrections --router-binary .build/audiomc-release/runner/mere.run
```

Keep the executable, bundled policy, evaluation scripts, fixture manifest,
and recordings for each run. The harness checks each recording against
its fixture hash before submitting requests. It records the harness
source hashes alongside the fixtures, native executable, and policy
hashes. For native runs, it queries each local server for the installed
checkpoint paths. It records SHA-256 hashes of the model files at those
paths, including weights, tokenizer files, and configuration. It also
records the effective chat token limits, prefix reuse settings, and
reported model overrides.
With Parakeet unloaded, the harness transcribes the first verified clip
to discover the checkpoint before timing any conversation.

If both servers require an API key, set `MERERUN_API_KEY` to the shared
key before running the benchmark. The native router, direct model
requests, and checkpoint queries use that key for their loopback
requests. The run settings and grading files omit the key.

When resuming, the harness requires the same fixture, code, policy, and
checkpoint fingerprints and server model options. You can resume after a
server restart if those inputs match. The harness checks the executable
and bundled policy before and after each native request. If either
changes, or if a server restarts or its model files change, the harness
stops before saving the affected reply. Start both servers after
installing the intended checkpoints and keep the files in place until the
run finishes. The checkpoint hashes describe the files reported by the
local servers.

Review the blinded grading packet and save one boolean per rubric item
for each candidate label. The packet includes a third candidate when the
routed reply differs from both direct replies. After saving `grades.json`,
run the score stage.

```bash
python3 scripts/validation/qualify-audio-multichallenge.py score .build/audiomc-release
```

The `routing_effects` field in `report.json` compares each actual escalation
with its matched compact answer. It also compares direct SOV-Omni with the
answers the router kept compact. Each comparison records the route reason,
full-pass change, and rubric items gained and lost. A mixed result gained
and lost at least one item each. On the 97-conversation run, the 25
escalations produced four gains without losses, six losses without gains,
11 ties, and four mixed results. They gained 12 items and lost 11.

When the native router reports `fallback_requests`, the score and
qualification reports include `sov_requests`. It counts every routed SOV
request, including retries, and compares it with one direct SOV request
per conversation. Older runs retain their recorded conversation counts.

Use `qualify` to check coverage and quality from the recorded runs. Set
the minimum conversation count when planning the holdout. Use the same
combined earlier manifest passed to `prepare`. The command checks the
frozen executable and policy, the prepared recordings, and the mapping
from generated replies to grading labels. For native runs with a checkpoint
manifest, it also checks that every saved generation refers to that
manifest. Earlier runs can still be audited with their original
provenance. The command detects earlier conversation IDs and reused
recordings even if the filename changed. Prepared runs
record the SHA-256 of the exclusion manifest. When its entries include
`pcm_sha256`, `qualify` also checks normalized audio samples so a change to
WAV metadata cannot hide a reused recording. It exits with
status 1 if the holdout overlaps earlier cases or recordings, the sample
is too small, fewer than 80% of decisions stay compact, or either
quality score trails direct SOV-Omni Mixed.

For a later official release, prepare a separate directory and pass the
same full commit SHA with `--dataset-revision` to `prepare` and `qualify`.
The asset links in the index must point to that revision of
`ScaleAI/audiomc`. Build the combined exclusion manifest with `archive`
before preparing the new run. Give it each prior run directory with its
`fixtures.json` and `clips/`. It verifies the WAV file hashes, computes
sample hashes for older fixtures, and carries forward each reference
transcript. Use `--exclude-id` for an incomplete conversation that was
already inspected and has no prepared fixtures.

```bash
python3 scripts/validation/qualify-audio-multichallenge.py archive .build/audiomc-exclusions.json \
  --prior-run .build/audio-multichallenge \
  --prior-run .build/audiomc-correction \
  --prior-run .build/audiomc-release \
  --prior-run .build/audiomc-final \
  --prior-run .build/audiomc-reserve \
  --prior-run .build/audiomc-80 \
  --prior-run .build/audiomc-64 \
  --prior-run .build/audiomc-remaining \
  --exclude-id plrw2n71ditatq03
```

This archive contains 452 IDs and verifies 2,342 recordings for the
451 complete conversations. Pass it to both `prepare` and `qualify` with
`--exclude-fixtures`. Keep each older run's original frozen manifest
when reproducing that run.

### Qualify an independent human-recorded holdout

Use this path for a separately reported benchmark of at least 150 fresh
conversations. Use naturally spoken dialogue with at least three recorded
user turns and assistant replies that address each request. Preserve the
complete context and keep the earlier replies fixed across model runs.
Include open-ended questions, spoken commands, interruptions, and real
background sound. Cover the same five evaluation axes so the report can
show where the router and the two baselines differ.
[Audio MultiChallenge describes its evaluation axes and recording protocol](https://labs.scale.com/leaderboard/audiomc?tab=audio).

The person assembling the benchmark keeps the recordings and rubrics
held out from tuning. Freeze the benchmark, router, models, and grading
rules before generating answers. Prepare reference transcripts and
individual pass-or-fail criteria for the final reply from the recordings.
For an audio-cue case, identify which earlier recording carries the
cue and which rubric item depends on it. Give one reviewer the
transcript and another the original audio. Check that the answer
depends on what can be heard and that the transcript alone leaves it
undetermined. Ordinary noise and overlapping speech can appear in
cases scored on other axes.
This replay measures how the router handles interruptions present in the
recording. Live interruption timing requires a separate streaming test.
Give graders the shuffled grading packet, `fixtures.json`, and the
matching WAVs. Keep `evaluation-plan.json` and the answer key private
until grades are submitted.
Identical replies to the same recording must receive the same grade on
each rubric item. The harness rejects conflicting grades.

Keep the source manifest and audio outside the repository. The manifest
has `dataset` set to `independent-human-voice` and a `cases` list. Each
case has an `id`, an `axis`, an anonymous `speaker` ID, a `tags` list,
a `rubric` list, and ordered `turns`. Use the same `axis` names as the
official evaluation and the tags `open_ended_question`, `spoken_command`,
`interruption`, and `background_audio` where applicable. Each turn has an `audio` path
relative to the manifest, a `sha256` digest of the WAV file,
`reference_text`, and `assistant_text`. Use 16 kHz mono 16-bit PCM
WAV and set `assistant_text` to `null` on the final turn.

```bash
python3 scripts/validation/qualify-audio-multichallenge.py prepare .build/voice-independent \
  --independent-manifest /path/to/held-out/manifest.json --exclude-fixtures .build/audiomc-exclusions.json
python3 scripts/validation/qualify-audio-multichallenge.py freeze .build/voice-independent \
  --policy corrections --router-binary .build/release/mere.run --release-transcription \
  --checkpoint-reference /path/to/development-run/settings.json
export EVALUATION_PLAN_SHA256=CHECKSUM_FROM_FREEZE
python3 scripts/validation/qualify-audio-multichallenge.py run .build/voice-independent \
  --policy corrections --router-binary .build/release/mere.run --release-transcription
```

Choose the checkpoint reference from a completed native development run
with the checkpoints and server settings you intend to use. The custodian
records the checksum printed by `freeze` before either server generates
holdout replies. It pins the prepared fixtures and rubrics, native router
and policy, effective model settings and checkpoint files, and blind
grading rules and shuffle. Pass the recorded checksum to `qualify`.

Give independent graders `grading-packet.json`. Keep `grading-key.json`
with the custodian until the graders return their marks. Save the blind
grades as `grades.json`, then run `score` for the paired comparison and
`qualify` to check release thresholds. Scoring
checks the recordings, frozen rubrics, and grading packet against the
saved run before it writes the report. The report shows gains and losses
against always-compact for both escalated and retained conversations.
Independent release qualification requires a matching compact-only
profile from a physical 8 GiB Mac. Use `score` for the quality comparison
while the device profile is pending.

```bash
python3 scripts/validation/qualify-audio-multichallenge.py score .build/voice-independent
python3 scripts/validation/qualify-audio-multichallenge.py qualify .build/voice-independent \
  --independent-manifest /path/to/held-out/manifest.json --exclude-fixtures .build/audiomc-exclusions.json \
  --router-binary .build/release/mere.run --minimum-conversations 150 \
  --compact-device-profile /path/to/device/profile-compact.json \
  --evaluation-plan-sha256 "$EVALUATION_PLAN_SHA256"
```

The independent report compares the models across the five evaluation
axes and by voice condition. The evaluator generates both baselines
separately, including when the router keeps a conversation compact.
Qualification includes the manifest digest and verifies coverage of all
four voice tags. Preparation checks for reused audio and dialogue
against the exclusion manifest. The benchmark custodian verifies speaker
and recording provenance.

#### Qualify the portable Gemma runtime

Use the extracted compact voice device kit and the pinned 4-bit Gemma GGUF
and 6-bit Parakeet checkpoints. Use the same kit on the benchmark host
and the 8 GiB Mac. The portable run verifies the kit, model weights,
router bundle, and linked decoder libraries. It uses separate Parakeet
processes for the recorded turns and starts Gemma after transcription.
Bystander verification is off for this profile.

Start the SOV Mixed server to record the checkpoint reference. This
step reads its settings and model files before generating benchmark
answers. Use an unused output path for the reference.

```bash
voice_eval=.build/voice-independent
voice_kit=/path/to/mere-compact-voice-device-test
voice_serial=scripts/validation/qualify-audio-multichallenge-serial.py
voice_qualify=scripts/validation/qualify-audio-multichallenge.py
voice_common=(--router-binary "$voice_kit/router/mere.run" --release-transcription --timeout 165)
voice_assets=(--portable-kit "$voice_kit" --portable-gguf /path/to/gemma.gguf --portable-parakeet /path/to/parakeet)
voice_reference="$voice_eval/portable-checkpoints.json"

python3 "$voice_serial" reference "$voice_eval" "${voice_common[@]}" "${voice_assets[@]}" \
  --portable-reference "$voice_reference"
python3 "$voice_qualify" freeze "$voice_eval" "${voice_common[@]}" --policy corrections --sequential \
  --checkpoint-reference "$voice_reference"
```

Record the evaluation-plan checksum before generation. Stop the SOV
server for compact capture, then restart it for replay. Capture runs
the native router and always-compact comparison with the same GGUF.
Replay uses the original recordings and ordered assistant history for
SOV and checks every compact request against the capture.

```bash
python3 "$voice_serial" capture "$voice_eval" "${voice_common[@]}" "${voice_assets[@]}" \
  --portable-reference "$voice_reference"
python3 "$voice_serial" replay "$voice_eval" "${voice_common[@]}" \
  --portable-reference "$voice_reference"
```

On a physical 8 GiB Mac, use the same frozen run directory and keep SOV
offline. Set the paths on that Mac and select the declared workload
from the compact routes in the quality run. Include long recordings
and histories when choosing the workload. The device run checks exact
transcript and reply parity, records peak memory for both serving
phases plus the router and relay, and reports end-to-end latency.

```bash
python3 "$voice_serial" profile "$voice_eval" "${voice_common[@]}" "${voice_assets[@]}" \
  --portable-reference "$voice_reference" --profile-id COMPACT_CASE_1 --profile-id COMPACT_CASE_2
```

Pass `--compact-device-profile "$voice_eval/profile-portable.json"` to the
`qualify` command along with the independent manifest, exclusions, and
recorded plan checksum. A lab profile from a larger Mac can check
reproducibility. Release qualification requires evidence from the
physical 8 GiB device and at least 150 independent conversations
that satisfy both SOV parity checks and 80% compact coverage.

#### Run the quality comparison with one server at a time

When the machine admits only one model server at a time, add
`--sequential` to `freeze` and record that checksum. Start the compact
server and run `capture` against the prepared benchmark. Stop that
server, start the SOV Mixed server, and run `replay` with the same
paths and options.

```bash
python3 scripts/validation/qualify-audio-multichallenge-serial.py capture .build/voice-independent \
  --router-binary .build/release/mere.run --release-transcription
python3 scripts/validation/qualify-audio-multichallenge-serial.py replay .build/voice-independent \
  --router-binary .build/release/mere.run --release-transcription
```

Capture saves the compact model responses. Replay verifies each compact
request against that record, runs the independent SOV baseline, and
passes the original recordings and prior assistant replies to SOV on
every escalation. The final grading packet is available after replay.
Both phases can resume with the same frozen inputs. Keep `serial-evidence`
with the run so `score` and `qualify` can verify the results. Use the
compact-only device profile to measure peak memory and end-to-end latency.
If the local model servers require authentication, set `MERERUN_API_KEY`
to their shared key for both phases. The qualification relay checks the
key before forwarding model requests.

An archived development replay covered 12 audio-cue conversations and one
spoken interruption. Both router builds kept 9 of 13 compact, passed 4
complete conversations, and met 14 of 24 rubric items. The archived
always-compact baseline passed 3 conversations and 13 items. The archived
always-SOV baseline passed 4 conversations and 15 items. Both routers sent
all four direct audio requests to SOV. Across the five indirect references,
always-SOV met one additional rubric item and no additional conversation
passed. SOV also retained one more guest in the interrupted recap. The
replay verified the 162 ordered transcription inputs and all eight
logical fallback histories. It used one forwarded SOV request for each
pair with an identical fallback payload.

HoloAssist provides real conversations between people completing
physical tasks and their remote instructors. Of its 1,673 annotated
training and validation sessions, 160 have an annotated participant
question after at least two earlier participant turns. In 73 sessions,
the surrounding turns have usable transcripts, the instructor's
annotated reply starts within six seconds, and the exchange fits within
three minutes. This screen uses annotation metadata. Each retained
question still needs review to confirm that someone can answer it from
the audio without seeing the task. Those sessions could support a
separate evaluation of spoken task guidance. [HoloAssist recordings and annotations](https://holoassist.github.io/)

Use the official timestamps and a byte-range download to prepare one
four-turn development conversation. Keep the recorded instructor's
earlier replies as text and stop the final audio clip before the
recorded instructor answer. The independent benchmark preparer accepted
all four clips and verified their separation from the excluded archive.
Local Parakeet transcribed the final question exactly, changed two
short earlier turns, and returned an empty transcript for the other.
The sample is reserved for development.

#### Screen AppTek calls for overlapping speech

AppTek released 873 spontaneous, role-played customer and agent calls
across 16 service domains. Its diarization annotations identify the
speaker and time range of each segment. Join consecutive segments from
the same role, then look for three alternating customer and agent
exchanges within 180 seconds. Require each turn to contain at least
one second of annotated speech. At revision
`95954907e9ab97fecce52b8ff152b9d0302997fe`, all 873 calls contain
at least one eligible window. In 776 calls, at least one such window
contains 200 ms or more of speaker overlap in the conversation history
or the final customer turn. [AppTek Call-Center Dialogues](https://huggingface.co/datasets/apptek-com/apptek_callcenter_dialogues/tree/95954907e9ab97fecce52b8ff152b9d0302997fe)

In one travel call, the customer clarifies the trip length while the
agent is speaking. Use the merged recording so the clip preserves
both speakers during overlap. End the final clip before the next agent
answer starts. Verify three cuts against the source PCM and keep the
two preceding agent replies from the transcript. The independent
benchmark preparer accepted the three clips and checked them against
the excluded archive.

Ending the clip at the next agent's onset removed 290 ms of audio.
Parakeet transcribed the longer clip and returned an empty transcript
for the shorter one. The router escalated the shorter version, and
SOV recovered the trip length. The compact baseline and SOV each passed
one of three rubric items on the shorter version. Both missed the
port-stop frequency.

Two direct Parakeet requests for the shortened clip returned empty
transcripts. Append 200 ms of silence to a copy of the shortened clip,
keeping every original sample before the cutoff. Parakeet recovered
the full clarification. Padding of 50 to 500 ms recovered the trip
length in this probe. The one-second version missed it. The full router
kept the 200 ms padded copy compact with SOV offline.

Reserve this call and both of its speakers for development. Of the
remaining calls, 855 have at least one eligible window where the final
customer turn ends by the start of the next agent answer. Of those, 743
have such a window with at least 200 ms of speaker overlap. Review
which parts of each final request are answerable from its recorded
history before writing its rubric. The source conversations cover
service scenarios. Confirm broader request and acoustic-cue coverage
in the assembled holdout.

The source review queue contains 720 calls with at least one candidate
turn sequence and either a final request or a phrase worth reviewing
for cross-turn context. The text screen found cues for edits, memory,
instruction retention, and self-coherence. Establishing an audio-only
cue still requires a review of the recording and its transcript.
Each candidate keeps the recorded next answer as a grading reference
outside the model conversation.

Select 192 calls for source review from 72 customer speakers across
16 domains. Start with six calls for each of the four text-screened
axes, each from a different customer. Compare the 72 extracted clips
with the exact PCM samples in the original recordings and check them
against the 608 previously seen conversations. The timing
annotations include speaker overlap in 21 of the 24 calls.

Review the transcripts before writing rubrics. Eight calls yielded
draft rubrics. Thirteen had an ambiguous request or needed facts
absent from the three-turn window, such as a deposit amount or
tracking number. Three offered little to test beyond acknowledging
the speaker. Verify the eight drafts against the recordings before
admitting them to a holdout. Audio-only cues and model scores remain
pending.

Review another 32 calls at the transcript stage. Ten have enough
context for draft rubrics, including spoken changes to appointments,
delivery instructions, and an order. Extract their 30 user recordings
and check them against the first packet and the previously seen
conversations. The two packets contain 34 calls and 102 verified audio
clips. Of these calls, 18 have draft rubrics awaiting review against
the audio.

Prioritize 32 additional calls for source review based on whether the
recorded answer repeats details available in the preceding exchange.
Treat the match as a screening signal. The recorded answer stays
outside the model input, and its new facts cannot support a rubric.
Ten calls yielded draft rubrics and 30 more verified audio clips.
The three packets contain 44 calls, 132 distinct clips, and 28 draft
rubrics. The source timing annotations show speaker overlap in 29
of the calls.

#### Prepare the recordings for independent review

Package all 44 calls with the 132 original WAV clips, timed reference
transcripts, and recorded earlier agent replies. Include the 28 draft
rubrics and keep candidate answers, model grades, and the recorded agent
reply to the final request outside the packet. The offline review page
lets a reviewer listen to each turn, correct the transcript, revise
the rubric, and save and resume decisions on the same packet. The
exporter checks the packet digest and requires explicit acceptance, an
audio review, and evidence for criteria that depend on sound.

Verify the review and export with one simulated decision. The offline
player, save and resume, and rejection of a decision file from a
different packet passed. Preparing the accepted test case with the
evaluation harness preserved all three original WAV hashes, all three
PCM hashes, and the order of the recorded agent replies. All 44 calls
await independent review.

#### Screen public recordings for acoustic questions

Read the timed transcripts from the 16 public Open Yap calls, comprising
90,316 words and fillers. Search for questions about heard sounds,
background noise, and vocal delivery. Review the four phrase matches.
The passages concern the conversation topic or describe a past call.
They do not ask about a sound in the current recording.
[Open Yap public recordings](https://huggingface.co/datasets/TheAgenticDataCompany/open-yap-1k/tree/b4b4a69af6ede56b387487bfc1404216e21a1748)

Inspect the English HumDial-EIBench release that keeps the original
recordings separate from the synthesized multiple-choice options.
The first three tasks have 150 entries each with three to five
recorded user turns and no intermediate assistant replies in their
metadata. The 100 vocal-affect conflict entries each have one user
turn. These tasks can test speech perception separately. The released
inputs cannot reconstruct the fixed assistant history for the holdout.
[HumDial-EIBench data](https://huggingface.co/datasets/ASLP-lab/HumDial-EIBench/tree/0ed5b1b3881ce3d74d55798e89998cca514f79ad)

Screen the timed transcripts for all 36 conversations in DataHive's
public English sample. Review 19 phrase matches across 10 calls. One
speaker explicitly identifies a microwave in the background, and
other matches include connection checks and discussion of background
noise. The transcript screen yielded no candidate question whose
answer depends on a sound in the recording. The screen used the
transcript metadata only.
[DataHive English conversation sample](https://huggingface.co/datasets/datahiveai/en-us-conversations-sample/tree/4406150157ea2de08f0dc1ee19b26aec4f58c85b)

Screen the human transcripts from 1,446 Harper Valley Bank calls. After
merging consecutive segments from the same speaker, 1,411 calls had
at least three caller turns. The phrase screen found no direct request
about an audible cue. It found eight later retention or correction
matches, mostly confirmations of details the caller repeated in the
request. Keep this simulated banking corpus as a possible check for
telephone commands.
[Harper Valley Bank corpus](https://github.com/cricketclub/gridspace-stanford-harper-valley/tree/0bd721e877c4a85d8c13ff837e68661ea6200a98)

#### Recover an empty final transcript

Replay 15 reviewed speech clips and 14 no-speech controls on the same
6-bit Parakeet checkpoint. Use the clean AppTek clarification, four
HoloAssist development turns, and ten source-verified HumDial user
segments. The controls include two silent source tails and twelve
generated hum, noise, and tap recordings. Compare each original with
copies padded by 50, 100, and 200 ms of silence.

Two speech clips produced empty original transcripts. The 50 and
100 ms copies agreed on the AppTek correction. The HoloAssist clip
stayed empty. Five of the 13 other speech clips changed at least one
word in a padded variant. One empty rumble clip produced the same
single word at both retry lengths. No no-speech control produced an
agreed sequence of four or more words after an empty initial result.
The unpadded versions of ten isolated, annotated bystander segments
all produced transcripts. Each therefore fell outside the retry's
empty-transcript condition.

Run the updated router on the original clean AppTek pilot with SOV
offline. The candidate kept the request compact and used the three-week
clarification. It passed two of three items against the existing rubric.
The saved compact and direct SOV replies from the same input each passed
one item. A separate direct SOV run reproduced the saved reply. The
candidate still made an unsupported assumption about time in port.
With transcription release enabled, the successful retry took
4.46 seconds across five ASR requests and 12.44 seconds overall. The
server peaked at 7.59 GiB on the 128 GiB M5 Max.

The longer AppTek control took the usual three ASR requests. The
HoloAssist history with an earlier empty turn, the rumble recording,
and the silent recording all still required SOV. The request tests
verified that an unavailable fallback reports its reason and that
fallback receives the original recordings and ordered replies, including
when a later stage fails after successful transcription recovery.

### Replay a separate ordering pilot

Use the first Parquet shard at revision
`390df8065efcb2ab74d798d235cf5c42a5ad08b3` of the
[DoorDash audio benchmark](https://huggingface.co/datasets/doordash/doordash-audio-benchmarks).
From its 42 tasks, select recordings where the initial clip has a
single acknowledgement path directly to a correction. Require both
clips to be recorded source clips with reliable timing. This gives six
two-turn conversations, including one size clarification. Resample the
original clips to 16 kHz and freeze the assistant's acknowledgement and
the rubric for each case before running the models. The original
release is an interactive ordering benchmark. This replay scores the
final reply in a fixed conversation.

| Model path | Compact routes | Full passes | Rubric items |
| --- | ---: | ---: | ---: |
| Always compact | 6/6 | 3/6 | 5/8 |
| Always SOV-Omni Mixed | 0/6 | 3/6 | 3/8 |
| Router | 3/6 | 1/6 | 1/8 |

The three SOV calls helped zero, hurt two, and tied one against the
compact baseline. Both losses copied the preceding assistant reply
instead of confirming the correction. Direct SOV cleared one of those
two cases and also handled a replacement where a compact reply kept
both items in the order. Two requests missed on all paths, including
the size clarification. The fixtures passed the ID, audio-sample,
and transcript overlap checks against the Audio MultiChallenge
archive. This single-domain pilot covers six conversations.

#### Test transcript-based replacements

In a compact-model probe on the six pilot transcripts, ask for exact
quotes naming the original items and the replacement. The model
proposed all four explicit pilot substitutions. It also proposed
changes on controls with a second edit, a standing constraint, a
quantity change, or quoted speech.

The prototype checked the entire two-turn exchange before generating
a reply. It required an acknowledged selection and one unambiguous
replacement. It copied the new item from the transcript and confirmed
the resulting list in order. The evaluator obtained a separate Gemma
reply whenever the router constructed its own confirmation.

| Six pilot conversations | Compact routes | Full passes | Rubric items |
| --- | ---: | ---: | ---: |
| Original router | 3/6 | 1/6 | 1/8 |
| With verified replacement | 6/6 | 4/6 | 6/8 |
| Always compact | 6/6 | 3/6 | 5/8 |
| Always SOV-Omni Mixed | 0/6 | 3/6 | 3/8 |

The transcript check confirmed four edits. The other two cases
produced the same replies as the original router and still missed
their rubrics. The four checked edits took a median of 0.58 seconds
end to end, compared with 5.28 seconds in the original pilot. The
evaluator ran the direct SOV baseline alongside the router. This
comparison is a development replay of the six known cases.
With SOV-Omni offline, one pilot edit still resolved on the prototype.
The original router reported `SOV fallback required (spoken_correction)`
for the same request.

Freeze the router executable and settings before preparing the holdout
and verify both model checkpoints before generating replies. Of the 206
tasks in the other five shards, exclude 22 from
recording sessions that appear in the pilot. Take all 28 tasks with a
direct recorded correction after the initial user request and a single
assistant acknowledgement. The resulting 56 clips and 38 rubric items
cover substitutions, refinements, and add-ons. The grading packet
shuffles unique replies and hides model and routing labels. Check the IDs,
audio samples, and reference dialogue against the pilot and the official
archive before scoring.

| 28 held-out ordering conversations | Compact routes | Full passes | Rubric items |
| --- | ---: | ---: | ---: |
| Original router | 21/28 (75%) | 14/28 | 22/38 |
| With verified replacement | 21/28 (75%) | 14/28 | 22/38 |
| Always compact | 28/28 | 19/28 | 28/38 |
| Always SOV-Omni Mixed | 0/28 | 8/28 | 13/38 |

The prototype triggered zero times on the holdout. Both routers made
the same decisions and returned the same answers. All seven escalations
either hurt the score (five) or tied the compact baseline (two).
Six of seven routed SOV replies copied the previous acknowledgement
verbatim. Direct SOV did so on 17 of 28 conversations. All 28 exchanges
used the same acknowledgement. Across the 451 archived Audio
MultiChallenge conversations, no saved SOV reply copied the immediately
preceding assistant reply verbatim. The prototype trigger also matched
zero conversations in that archive. The CLI excludes the prototype.
The ordering holdout covers one domain and two user turns per conversation.

#### Replay the acknowledgement copies in Mixed and BF16

Select eight previously scored ordering conversations, including six
where the routed SOV reply copied the earlier acknowledgement. Keep
both recordings and the ordered history for the original and revised
prompts. The revised prompt asks SOV to answer the latest recording in
its first sentence and ask a clarifying question if the request is
unclear. One diagnostic arm changes the acknowledgement to "Okay."
Score against the same nine criteria with model and prompt labels hidden.

| SOV-Omni checkpoint and input | Full passes | Rubric items | Verbatim acknowledgement copies |
| --- | ---: | ---: | ---: |
| Mixed, original prompt | 2/8 | 2/9 | 6/8 |
| Mixed, answer the latest turn first | 8/8 | 9/9 | 0/8 |
| Mixed, shorter acknowledgement | 6/8 | 7/9 | 0/8 |
| BF16, original prompt | 1/8 | 1/9 | 7/8 |
| BF16, answer the latest turn first | 8/8 | 9/9 | 0/8 |

Both checkpoints copied the acknowledgement under the original
prompt. The revised prompt fixed those copies. When the user replaced
soup with garlic bread, both revised replies introduced a burger and
fries absent from the recordings. The frozen rubric checked the soup
and garlic bread, so both replies still passed. The eight cases come
from the previously reviewed ordering panel.

Repeat the Mixed arm with an explicit instruction to preserve active
requirements and carry forward only details supported by the
recordings and conversation. It still passed all nine rubric items
and produced zero verbatim copies. Its garlic bread reply introduced
a pepperoni pizza and Coke.

Repeat the eight ordering cases and four archived Audio MultiChallenge
cases that explicitly ask for a recap. Ask Mixed to confirm only the
change when the latest request asks for an edit, and to include active
earlier details when the user asks for a recap. For the ordering panel,
add a separate check for unsupported items, quantities, or options.
Grade each pair with prompt labels hidden.

| Mixed prompt | Ordering full passes | Ordering passes including the support check | Recap full passes | Recap items |
| --- | ---: | ---: | ---: | ---: |
| Original | 2/8 | 2/8 | 2/4 | 28/32 |
| Confirm the requested change | 7/8 | 6/8 | 2/4 | 28/32 |

The candidate stopped all six verbatim copies in the ordering panel.
It still added pizza and Coke to the garlic bread order, and its
cheeseburger reply omitted the item name. In one recap it recovered the
name of the game and dropped the detail about who brings all desserts.

Substituting the seven scored fallback replies into the existing
28-case ordering run would yield 20 full passes and 29 of 38 items on
the original rubric, with the same 21 compact routes. Always compact
passed 19 conversations and 28 items. The extra pass came from the
iced latte request, which Parakeet returned as an empty transcript.
The substitution uses replies from the development replay, and the
frozen rubric still counts the unsupported pizza and Coke. The router
keeps its existing fallback prompt.

### First native holdout

The first native run replayed 334 recordings across 60 conversations. It used
seed 104 and excluded all 40 conversations from the earlier runs. Each
model used a 512-token reply limit and 32,768-token context. One reviewer
graded the final replies against the same rubric with model identities hidden.
For escalated conversations, this run used the routed SOV-Omni reply in both
columns. It collected a separate SOV-Omni reply for each compact decision.

| Group | Kept compact | Always compact | Always SOV-Omni | Router |
| --- | ---: | ---: | ---: | ---: |
| Inference memory | 12/12 | 7/12 | 7/12 | 7/12 |
| Instruction retention | 10/12 | 4/12 | 3/12 | 4/12 |
| Self-coherence | 11/12 | 4/12 | 4/12 | 4/12 |
| Spoken edits | 1/12 | 5/12 | 7/12 | 7/12 |
| Audio cues | 12/12 | 2/12 | 3/12 | 2/12 |
| All conversations | 46/60 | 22/60 | 24/60 | 24/60 |
| Individual rubric items | | 176/243 | 175/243 | 184/243 |

The router kept 76.7% of requests compact. The full-conversation score tied
always SOV-Omni, and the router met nine more rubric items. SOV-Omni recovered
spoken corrections such as 25 food processor settings and seven citrus
samplers. All audio-cue cases stayed compact. Both models missed the smoke
alarm, the microwave, and the kitchen timer in their respective cases.

Eight of the 14 escalations offered no rubric gain. They included a dispute
over the assistant's wording, a question that used an earlier rating scale,
and a compact reply that repeatedly rewrote a lineup before reaching its token
limit. The output limit mattered even when the truncated reply contained the
two names and positions the rubric checked.

During this quality run, the compact route took 19.8 seconds at the median and
31.9 seconds at the 95th percentile. Escalations took 46.9 and 164.2 seconds,
respectively. These measurements include contention from the concurrent
baseline. On the 128 GiB host, the servers reached observed lifetime peak
physical footprints of 36.3 GiB for the compact server and 95.3 GiB for SOV-Omni.
The latter was observed while processing a conversation with about ten minutes
of recorded input. The 8.00 GB compact figure measures checkpoint storage.

An exploratory run with Apple's built-in Sound Analysis classifier found
the smoke detector, microwave, and electric razor in recordings from this
holdout. Gemma used the razor cue when it appeared beside the final
transcript. It still overlooked the alarm. Detecting a sound and grounding
the answer in that sound each need their own validation.
[Apple Sound Analysis documentation](https://developer.apple.com/documentation/soundanalysis/classifying-sounds-in-an-audio-file)

### Qualify a revised policy

The revised detector asks for evidence of a spoken retraction that matters to
the final request. A settled new request or an objection to the assistant's
wording can stay compact. A separate check retains SOV-Omni for requests to
recalculate an edited order. Replaying the first native run's saved replies
with these decisions kept 48 of 60 conversations compact, passed 24 full
conversations, and met 182 of 243 rubric items.

For a new holdout, exclude all 100 previously scored conversations. The next
sample uses seed 206, 12 conversations per group, and 299 user recordings.
Refresh the audio index pages first if their signed links have expired.
Freeze the executable and its resource bundle in the new evaluation directory.

```bash
mkdir -p .build/audiomc-reserve
cp -R .build/audiomc-release/metadata .build/audiomc-reserve/
cp .build/audiomc-release/index-*.json .build/audiomc-reserve/
jq -s '{cases: map(.cases) | add}' .build/audio-multichallenge/fixtures.json \
  .build/audiomc-correction/fixtures.json .build/audiomc-release/fixtures.json \
  > .build/audiomc-reserve/exclusions.json
python3 scripts/validation/qualify-audio-multichallenge.py prepare .build/audiomc-reserve \
  --per-axis 12 --seed 206 --exclude-fixtures .build/audiomc-reserve/exclusions.json
python3 scripts/validation/qualify-audio-multichallenge.py run .build/audiomc-reserve \
  --policy corrections --router-binary .build/audiomc-reserve/runner/mere.run --timeout 300
```

The second holdout kept 47 of 60 conversations compact (78.3%). The harness
generated an independent SOV-Omni reply for every conversation. The 13 routed
SOV-Omni replies matched their independently generated counterparts.

| Group | Kept compact | Always compact | Always SOV-Omni | Router |
| --- | ---: | ---: | ---: | ---: |
| Inference memory | 12/12 | 6/12 | 7/12 | 6/12 |
| Instruction retention | 12/12 | 8/12 | 8/12 | 8/12 |
| Self-coherence | 10/12 | 5/12 | 6/12 | 6/12 |
| Spoken edits | 1/12 | 2/12 | 6/12 | 6/12 |
| Audio cues | 12/12 | 3/12 | 2/12 | 3/12 |
| All conversations | 47/60 | 24/60 | 29/60 | 29/60 |
| Individual rubric items | | 127/182 | 137/182 | 136/182 |

SOV-Omni recovered details such as “sunroof” in a spoken correction and the
quantity of deli fruit salad. Seven escalations offered no rubric gain. Both
models missed cues such as a Windows notification and a previously played song.
The compact route took a median of 18.1 seconds during the quality run, while
escalations took 62.7 seconds. These measurements include contention from
concurrent benchmark requests.

### Check earlier edits and explicit recaps

The next policy rechecks an edit cited in an earlier turn when the final
request supplies no exact values. It also prompts the compact model to
preserve names, quantities, and units in explicit recaps. The next sample
uses seed 307, 10 conversations per group, and 251 recordings. It excludes
the 160 conversations from the four earlier runs. The index covered 423 of
the 452 public rows. Rows 171–179, 320–329, and 340–349 were unavailable
through the dataset viewer during preparation.

Use these row offsets to recreate the same selection. Fetch fresh row
responses before downloading their signed audio assets.

```text
137 33 274 30 45 361 390 88 107 258 81 127 72 69 371 110 185 141 189 1
400 422 421 183 416 70 15 279 373 59 25 367 222 221 52 163 263 113 225 191
365 338 160 424 200 166 425 170 130 152
```

To recreate the full 423-row index for this holdout and the next one,
download the same pages and single-row responses with fresh audio links.

```bash
mkdir -p .build/audiomc-final/metadata
cp .build/audiomc-release/metadata/audio-cue-im.txt .build/audiomc-final/metadata/
for offset in $(seq 0 10 450) $(seq 131 139); do
  case "$offset" in
    320|340) continue ;;
    13[0-9]|170) length=1 ;;
    *) length=10 ;;
  esac
  curl -fsSL --retry 2 \
    "https://datasets-server.huggingface.co/rows?dataset=ScaleAI%2Faudiomc&config=default&split=test&offset=$offset&length=$length" \
    -o ".build/audiomc-final/index-$offset.json"
done
```

Freeze the executable and bundle in `.build/audiomc-final/runner` using
the steps from the first native run.

```bash
jq -s '{cases: map(.cases) | add}' .build/audio-multichallenge/fixtures.json \
  .build/audiomc-correction/fixtures.json .build/audiomc-release/fixtures.json \
  .build/audiomc-reserve/fixtures.json > .build/audiomc-final/exclusions.json
python3 scripts/validation/qualify-audio-multichallenge.py prepare .build/audiomc-final \
  --per-axis 10 --seed 307 --exclude-fixtures .build/audiomc-final/exclusions.json
python3 scripts/validation/qualify-audio-multichallenge.py run .build/audiomc-final \
  --policy corrections --router-binary .build/audiomc-final/runner/mere.run --timeout 300
```

The third holdout kept 41 of 50 conversations compact (82%). One reviewer
graded the final replies without seeing the model identities. All nine
routed SOV-Omni replies matched the independently generated SOV-Omni replies.

| Group | Kept compact | Always compact | Always SOV-Omni | Router |
| --- | ---: | ---: | ---: | ---: |
| Inference memory | 10/10 | 3/10 | 6/10 | 3/10 |
| Instruction retention | 10/10 | 4/10 | 7/10 | 4/10 |
| Self-coherence | 9/10 | 3/10 | 5/10 | 2/10 |
| Spoken edits | 3/10 | 1/10 | 5/10 | 3/10 |
| Audio cues | 9/10 | 3/10 | 2/10 | 3/10 |
| All conversations | 41/50 | 14/50 | 25/50 | 15/50 |
| Individual rubric items | | 125/186 | 148/186 | 124/186 |

The router met the 80% compact target and scored below SOV-Omni on both
quality measures. At 80% compact coverage, the router can replace up to
10 compact replies with SOV-Omni replies. Even if it knew the scores in
advance, the highest possible scores with these replies would be 24 full
passes and 147 rubric items. The compact model missed earlier preferences
and standing instructions that Parakeet captured. Both models missed the
meaning of a chime and a guitar tuning cue in separate conversations.

### Improve replies from earlier turns

On a development set of 26 previously scored conversations, the one-pass
prompt asked Gemma to preserve active instructions, prior preferences, and
exact details in follow-up requests. A separate variant first generated a
short evidence list. The additional request took a median of 5.4 seconds.

| Compact reply method | Full conversation passes | Rubric items passed |
| --- | ---: | ---: |
| Original prompt | 6/26 | 57/94 |
| One-pass prompt that checks earlier turns | 9/26 | 67/94 |
| One-pass prompt plus an evidence list | 10/26 | 63/94 |

The development set contains 20 previously observed misses and six compact
passes. A more prescriptive one-pass version scored five full passes and
49 rubric items on a focused 16-case replay. The original one-pass version
scored six full passes and 50 items on that replay.

The next holdout excludes all 210 previously evaluated conversations.
It uses 428 recordings from 80 conversations, 20 per group. The earlier
runs already covered every indexed audio-cue case. Reuse the third holdout's
423 index rows with fresh audio links.

```bash
mkdir -p .build/audiomc-80/metadata
cp .build/audiomc-final/metadata/audio-cue-im.txt .build/audiomc-80/metadata/
cp .build/audiomc-final/index-*.json .build/audiomc-80/
jq -s '{cases: map(.cases) | add}' .build/audio-multichallenge/fixtures.json \
  .build/audiomc-correction/fixtures.json .build/audiomc-release/fixtures.json \
  .build/audiomc-reserve/fixtures.json .build/audiomc-final/fixtures.json \
  > .build/audiomc-80/exclusions.json
python3 scripts/validation/qualify-audio-multichallenge.py prepare .build/audiomc-80 \
  --seed 419 --per-axis 20 --axis INFERENCE_MEMORY --axis INSTRUCTION_RETENTION \
  --axis SELF_COHERENCE --axis VOICE_EDITING --exclude-fixtures .build/audiomc-80/exclusions.json
```

Freeze the executable and bundle in `.build/audiomc-80/runner`, then run
the paired evaluation and score the reviewed replies.

```bash
python3 scripts/validation/qualify-audio-multichallenge.py run .build/audiomc-80 \
  --policy corrections --router-binary .build/audiomc-80/runner/mere.run --timeout 300
python3 scripts/validation/qualify-audio-multichallenge.py score .build/audiomc-80
```

The 80-conversation holdout kept 65 requests compact (81.25%). One reviewer
graded the final replies with model identities hidden. All 15 routed
SOV-Omni replies matched the separately generated SOV-Omni replies.

| Group | Kept compact | Always compact | Always SOV-Omni | Router |
| --- | ---: | ---: | ---: | ---: |
| Inference memory | 19/20 | 9/20 | 10/20 | 9/20 |
| Instruction retention | 20/20 | 11/20 | 12/20 | 11/20 |
| Self-coherence | 19/20 | 7/20 | 8/20 | 7/20 |
| Spoken edits | 7/20 | 6/20 | 5/20 | 5/20 |
| All conversations | 65/80 | 33/80 | 35/80 | 32/80 |
| Individual rubric items | | 186/270 | 195/270 | 180/270 |

SOV-Omni scored 49 of 70 self-coherence items. The router scored 36.
In one case, the user changed an earlier 10-point rating scale to 20
points. The compact reply reused the 10-point scale, and SOV-Omni updated
all eight ratings. The compact reply also scored as well as or better
than SOV-Omni on both measures in 13 of the 15 escalations. For example,
both models recovered the final noon lunch time after a spoken reversal.
The compact reply also preserved the 1:15 p.m. departure.

### Test structured compact replies

Two audio-review prompts were replayed on 49 previously escalated
corrections. Both dropped at least one useful escalation from an earlier
sample. A separate draft-review request reduced the full-pass score from
7 to 6 and the rubric score from 42 to 41 on 22 development cases.

On those same 22 cases, asking the compact model to identify active
requirements and relevant facts in the same request as the answer
raised the scores to nine full passes and 45 rubric items. A separate
context request reached six full passes and 35 items on a 16-case overlap.
The one-call version scored six full passes and 34 items on that overlap.
The separate planning request took a median of 12.8 seconds.

The one-call version used 340 recordings from 64 new conversations, 16
per group, and excluded all 290 previously scored conversations. The
earlier runs had used all rows in the audio-cue metadata, so this holdout
covered the four remaining groups. Use the same dataset index with
refreshed recording links.

```bash
jq -s '{cases: map(.cases) | add}' .build/audio-multichallenge/fixtures.json \
  .build/audiomc-correction/fixtures.json .build/audiomc-release/fixtures.json \
  .build/audiomc-reserve/fixtures.json .build/audiomc-final/fixtures.json \
  .build/audiomc-80/fixtures.json > .build/audiomc-64/exclusions.json
python3 scripts/validation/qualify-audio-multichallenge.py prepare .build/audiomc-64 \
  --seed 521 --per-axis 16 --axis INFERENCE_MEMORY --axis INSTRUCTION_RETENTION \
  --axis SELF_COHERENCE --axis VOICE_EDITING --exclude-fixtures .build/audiomc-64/exclusions.json
python3 scripts/validation/qualify-audio-multichallenge.py run .build/audiomc-64 \
  --policy corrections --router-binary .build/audiomc-64/runner/mere.run --timeout 300
python3 scripts/validation/qualify-audio-multichallenge.py score .build/audiomc-64
```

Each conversation received a separate direct SOV-Omni reply. One reviewer
scored the final replies with model identities hidden.

| Group | Kept compact | Always compact | Always SOV-Omni | Router |
| --- | ---: | ---: | ---: | ---: |
| Inference memory | 16/16 | 7/16 | 8/16 | 7/16 |
| Instruction retention | 15/16 | 5/16 | 8/16 | 5/16 |
| Self-coherence | 15/16 | 8/16 | 7/16 | 8/16 |
| Spoken edits | 8/16 | 5/16 | 6/16 | 6/16 |
| All conversations | 54/64 | 25/64 | 29/64 | 26/64 |
| Individual rubric items | | 201/268 | 208/268 | 202/268 |

The router kept 84.4% of conversations compact, with three fewer full
passes and six fewer rubric items than direct SOV-Omni. Instruction
retention accounted for six fewer items (26 versus 32). Two compact
replies missed an exact word count requested earlier in the conversation.
Another missed a scheduling conflict between a prior appointment and a
new event. Both models updated all eight ratings in a request that
changed the earlier scale to 100 points.

All 10 routed SOV-Omni replies matched the respective direct reply.
In two of those cases, SOV-Omni recovered an item the compact reply missed.
For example, it converted cartons to bottles before subtracting a spoken
quantity. The compact replies in eight escalations matched or exceeded
their direct SOV-Omni score on both measures.

### Evaluate the remaining recordings

Two broader reply prompts were replayed on 20 previously scored
conversations. The current prompt scored eight full passes and 67 rubric
items. The alternatives scored seven and 60, and eight and 63. A separate
itemization prompt recovered more earlier list entries but sometimes gave
totals that did not agree with the displayed prices.

The next revision checks exact short word limits against both the active
requirements and the user's transcript. It verified the eight- and
seven-word replies on the original recordings with SOV-Omni offline. A
tentative question about an alternative also finished compact on the same
offline setup. These three recordings were used for development.

Fetch the previously unavailable pages one row at a time. The complete
public index has 452 rows. After excluding the 354 conversations used in
earlier runs, 98 remain. Row 387 lacks the prior assistant reply needed
between user turns seven and eight. The remaining evaluation has 97
conversations, including 42 instruction-retention cases, 38 spoken edits,
12 inference-memory cases, and five self-coherence cases. The holdout
contains 466 recordings totaling 3.2 hours. Its distribution reflects
the unused rows.

The original public release at revision `c664a795` has the same 452
conversation IDs as revision `90ea1104`. The incomplete conversation
also lacks its seventh assistant turn in the original release. The two
releases therefore provide the same 451 complete conversations for
this protocol.

An audit matched the cached WAV files to their fixture hashes and
fingerprinted the samples in all 2,342 recordings used across the
451 complete conversations. The 97-conversation holdout shares no
sample fingerprints with the earlier conversations. Keep those
recording fingerprints and all 452 conversation IDs in the exclusion
manifest for later official releases. Keep the source user transcripts
in the manifest as well. Qualification compares complete user-turn
sequences after normalizing case, spacing, and punctuation. The check
catches republished conversations with new IDs or changed audio bytes.
All 451 complete conversations have distinct user-turn sequences.

The earlier raw WAV upload at revision `eb330ed` contains those same
452 IDs. Every one of its 2,350 WAV files appears in the JSON manifest,
and the manifest has the same missing assistant turn. The earlier raw
manifest gives a different first transcript for `izlctxfx2fnmv2gd`. The
exclusion archive keeps the reference from the pinned run, which agrees
with the tested recording. Its ID also excludes the earlier copy.
[Raw audio archive](https://huggingface.co/datasets/ScaleAI/audiomc/tree/eb330ed5eeaac5870181a1e88bcff4e1c8ac50af)

```text
0 8 10 16 34 37 38 42 54 58 60 66 85 90 97 100 104 114 117 118 120 124
132 135 136 139 145 146 150 151 154 171 172 173 174 175 176 177 178 179
182 188 195 197 198 210 219 226 234 237 238 241 247 251 256 269 270 272
280 295 297 298 299 300 311 315 320 321 322 323 324 328 340 343 344 346
348 349 353 357 362 369 374 376 384 386 387 392 397 402 403 423 434 435
437 441 444 449
```

Save those offsets to `.build/audiomc-remaining/offsets.txt` and refresh
the associated audio links. The measured run uses the saved executable
in `.build/audiomc-remaining/runner` and the corresponding scripts and
policy in `.build/audiomc-remaining/frozen-harness`.

```bash
mkdir -p .build/audiomc-remaining/metadata
cp .build/audiomc-64/metadata/audio-cue-im.txt .build/audiomc-remaining/metadata/
for offset in $(cat .build/audiomc-remaining/offsets.txt); do
  curl -fsSL --retry 3 \
    "https://datasets-server.huggingface.co/rows?dataset=ScaleAI%2Faudiomc&config=default&split=test&offset=$offset&length=1" \
    -o ".build/audiomc-remaining/index-$offset.json"
done
jq -s '{cases: (map(.cases) | add) + [{id:"plrw2n71ditatq03"}]}' \
  .build/audiomc-64/exclusions.json .build/audiomc-64/fixtures.json \
  > .build/audiomc-remaining/exclusions.json
python3 .build/audiomc-remaining/frozen-harness/scripts/validation/qualify-audio-multichallenge.py prepare .build/audiomc-remaining \
  --all-remaining --seed 619 --exclude-fixtures .build/audiomc-remaining/exclusions.json
python3 .build/audiomc-remaining/frozen-harness/scripts/validation/qualify-audio-multichallenge.py run .build/audiomc-remaining \
  --policy corrections --router-binary .build/audiomc-remaining/runner/mere.run --timeout 300
python3 scripts/validation/qualify-audio-multichallenge.py score .build/audiomc-remaining
```

The router kept 72 of 97 conversations compact (74.2%). The 80% target
required 78 compact decisions. One reviewer scored the final replies
with model identities hidden. The baseline generated a separate
SOV-Omni reply for every case.

| Group | Kept compact | Always compact | Always SOV-Omni | Router |
| --- | ---: | ---: | ---: | ---: |
| Inference memory | 12/12 | 2/12 | 4/12 | 2/12 |
| Instruction retention | 41/42 | 20/42 | 22/42 | 20/42 |
| Self-coherence | 4/5 | 1/5 | 0/5 | 1/5 |
| Spoken edits | 15/38 | 11/38 | 12/38 | 12/38 |
| All conversations | 72/97 | 34/97 | 38/97 | 35/97 |
| Individual rubric items | | 316/425 | 326/425 | 317/425 |

SOV-Omni scored 204 of 249 spoken-edit items. The router scored 199.
SOV-Omni recovered a hotel guest count and the requested watch variant
in two escalations. In other escalations, the compact reply preserved a
corrected guest name or sanding grit that the routed reply missed.
Both models missed a last-second reversal from ordering butter to
ordering yeast. Both passed the fresh five-, six-, and eight-word cases.
Eight compact replies contained literal escaped line breaks.

All 25 routed SOV-Omni replies matched their direct counterparts. The
compact reply matched or exceeded SOV-Omni on both scoring measures in
18 of those escalations. With at most 19 fallbacks, choosing from the
recorded compact and SOV-Omni answers after grading could reach 38 full
passes and 327 items with seven fallbacks. Restricting those choices to
the 25 conversations already escalated would reach at most 37 full
passes and 324 items. These calculations use the recorded grades for
selection. A better policy needs to catch misses in conversations
that currently stay compact as well as avoid needless fallbacks.

Restricting the hindsight choices to the spoken-edit group still allows
parity at seven fallbacks (38 full passes and 326 items). In one such
selection, three of the seven were originally routed compact. They ask
the assistant to revise a travel reservation, update a set of recipes,
and consolidate a guest list after new information. This calculation
uses the dataset group and the grades after the run.

Repeat the minimum-call calculation on one saved pair of compact and
SOV-Omni answers per complete public conversation. Preserve any recorded
fallback for an explicit audio cue, a contributing interruption, an
invalid or unavailable stage, or an unverified command. Rank the optional
SOV-Omni replies that gain a full pass by their rubric-item gains. Rank
the other replies that gain items separately. For each number of full-pass
gains that could reach parity, take the largest gains in that group and
add only as many remaining item gains as needed to reach item parity.
Use the arrangement with the smallest total number of SOV-Omni calls.

| Saved conversations | SOV calls with grades available | Kept compact | Full passes | Rubric items passed |
| --- | ---: | ---: | ---: | ---: |
| Latest 97 | 7 | 90/97 | 39 vs. SOV's 38 | 326 vs. SOV's 326 |
| All 451 | 35 | 416/451 | 198 vs. SOV's 198 | 1,297 vs. SOV's 1,296 |

The larger calculation combines batches with different router revisions.
Even giving it the grades, changing only the decisions that already
escalated can reach at most 187 full passes and 1,274 items across those
batches. Both quality gaps require finding cases that previously stayed
compact. The calculation shows what was possible given the saved answer
pairs. It provides no estimate of how often a router can identify those
cases in advance.

While the quality run generated the independent baseline concurrently,
the compact route took 19.1 seconds at the median and 46.6 seconds at
the 95th percentile. Escalations took 59.5 and 106.7 seconds, respectively.
The isolated profile below measures latency without concurrent requests.

Check the saved 97-conversation run with the frozen executable and the
earlier manifest, including the excluded incomplete row.

```bash
python3 scripts/validation/qualify-audio-multichallenge.py qualify .build/audiomc-remaining \
  --router-binary .build/audiomc-remaining/runner/mere.run \
  --exclude-fixtures .build/audiomc-remaining/usable-exclusions.json \
  --minimum-conversations 97
```

The recorded holdout passes the size and independence checks. It misses
the compact route threshold by six conversations. It trails SOV-Omni
by three full passes and nine rubric items.

### Replay draft checks after the holdout

A development replay checked the compact draft against numbered
transcript passages. The model could keep the draft, cite a passage and
revise the draft locally, or cite a passage that required the recording.
When the rewrite returned the original reply, the replay retained the
original route.

The replay covered the 25 previous escalations, eight compact misses,
and eight passing compact replies. It kept 16 of the 25 prior
escalations compact. Within that group, full passes rose from nine to 11
and rubric items from 122 to 124, with two individual regressions. It
recovered none of the eight existing compact misses. On all 41 cases,
the replay scored 19 full passes and 177 rubric items, compared with
20 and 185 for direct SOV-Omni. The median check took 2.4 seconds.
The 21 rewrite requests took a median of 7.9 seconds.

### Replay transcript evidence before drafting

A separate development replay asked Gemma to select numbered user
passages before drafting. The reply received the full conversation and
the original text resolved from the selected IDs. The replay retained
the existing reply if no valid passage survived validation. It covered
18 known compact misses and eight previously passing compact replies.

On the 18 misses, retrieval recovered one full pass and scored 59
rubric items, compared with zero full passes and 61 items for the
existing replies. Two of the eight passing cases regressed. Across the
26 cases, the replay scored seven full passes and 76 items, compared
with eight and 80 for the existing replies and 16 and 99 for direct
SOV-Omni. Retrieval yielded at least one verified passage in 24 cases
and took a median of 5.9 seconds. In one miss it retrieved the standing
instruction to give a work for every choreographer mentioned, but the
reply still left out two of the choreographers.

### Compare Parakeet and reference transcripts

Replay the compact answer generator on 18 previously scored compact
misses and six passing controls. In each pair, supply the same assistant
history and prompt. Use either the saved Parakeet transcripts or the
dataset's supplied user transcripts for every user turn. The model does
not receive the rubrics. One reviewer grades both answers without
knowing which transcript produced each answer.

| Panel | Parakeet full passes | Reference full passes | SOV-Omni full passes | Parakeet items | Reference items | SOV-Omni items |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prior misses | 0/18 | 3/18 | 10/18 | 59/94 | 62/94 | 82/94 |
| Passing controls | 6/6 | 5/6 | 4/6 | 12/12 | 11/12 | 10/12 |
| All conversations | 6/24 | 8/24 | 14/24 | 71/106 | 73/106 | 92/106 |

The reference input recovered the return destination in a travel
recap and the cancellation of a livestock swap. Both transcript versions
already contained the new destination and the cancellation. Both inputs
also produced the same incorrect guest count on a longer recap. The
reference transcript helps on some cases, but replay still shows misses
when the relevant words are already present. The SOV-Omni column uses
the independently generated replies from the previous run. This
development comparison did not change the transcription backend or
measure fresh holdout quality.

### Compare native Parakeet and Qwen transcription

Replay 60 original recordings from 12 archived conversations. Include
two cases with observed transcription differences, two earlier
escalations, the four compact misses with the highest word disagreement
against the reference transcript, and four passing compact controls
selected by a fixed hash order. Grade both sets of compact answers against
the same rubrics with the transcription model hidden.

Use the same executable, bundled routing policy, Gemma checkpoint,
generation settings, and recorded assistant history in both runs. A
loopback adapter sets the requested transcription model and checks
the recording bytes before forwarding each request. Use separate
processes and warm both models before timing. Keep SOV-Omni offline to
record which requests would escalate. For those requests, generate a
separate compact answer from the recorded transcripts for the quality
comparison. The Qwen arm uses the catalog's 8-bit checkpoint at revision
`a8379a2e`. [Qwen3-ASR checkpoint](https://huggingface.co/mlx-community/Qwen3-ASR-1.7B-8bit/tree/a8379a2e2f9e313c9292cdf1af4055ab56d50d55)

| Measurement | Parakeet | Qwen3-ASR |
| --- | ---: | ---: |
| Word errors against the published transcripts | 213/3,079 (6.92%) | 186/3,079 (6.04%) |
| Median time per transcription | 0.53 s | 0.94 s |
| Native routing decisions kept compact | 10/12 | 9/12 |
| Full passes using compact replies for all cases | 6/12 | 6/12 |
| Rubric items using compact replies for all cases | 28/41 | 28/41 |
| Median end-to-end time on nine cases kept compact by both | 12.80 s | 13.41 s |
| Peak physical footprint for ASR and Gemma | 13.79 GiB | 14.98 GiB |

The stored SOV-Omni replies passed eight full conversations and 34 of
41 rubric items across the same cases. Qwen correctly heard the user's
restriction against eating pork. Gemma still recommended pork. Qwen
also fixed an unrelated verb in the fruit-order transcript, and Gemma
then dropped a citrus recipient. For the travel recap, the Qwen
transcript prompted an extra escalation even though both transcripts
contained the new destination. Keep Parakeet for the compact route.
This panel was selected for diagnosis from previously scored cases.

For a smaller Parakeet probe, select eight turns that include the
diagnostic misses and two controls. Transcribe each original recording
and pitch-preserving playback at 0.85 and 1.15 times its original speed.
The original recordings produce 25 word errors across 393 reference
words. Each changed speed produces 26. Both speeds hear two syllables
in the sign-off that Parakeet shortened at normal speed. Replay that
conversation three times with the original and changed first turn,
keeping all later recordings identical. All three replies stay compact
and omit the requested sign-off.

### Check proposed replies against current details

Replay a draft check over 25 previous escalations, 18 compact misses,
and 10 passing compact replies. The checker returns `CLEAR` or cites a
conflict or omission. To accept a conflict, validate a quote from the
final request, a quote from a registered user passage, and a quote from
the draft. Omissions require both user quotes. Keep the old decision
when a quote fails validation or the request already needs audio for
an explicit sound, interruption, or unavailable detector.

The replay used the saved compact and SOV-Omni answers. It kept 10
previous escalations compact and moved five compact requests to
SOV-Omni. For the other 44 cases it used the recorded routing decisions.
Across all 97 cases, the result was 77 compact routes,
35 full passes, and 322 of 425 rubric items. The measured router scored
72 compact routes, 35 full passes, and 317 items. Direct SOV-Omni
scored 38 full passes and 326 items. The draft check took a median of
4.2 seconds across the 53 examined cases.

The quote check rejected 14 replies. Some accepted quotes also
supported the wrong claim. For example, the checker tied a request
to remove apples to a draft's count of granola bars. In another
case, it cited a pizza request the user had already replaced with a
flatbread. Even choosing which of those 15 route changes to keep after
grading tops out at 37 full passes and 323 items while keeping at least
78 cases compact. The prototype remains a development replay.

### Check whether the final request needs the recording

Give Gemma the saved Parakeet dialogue with numbered user passages and
ask whether the transcript supplies the details the final request needs.
Ask for `TEXT` when the latest instructions and active details are clear, or
`AUDIO` with one or two registered passage IDs when the transcript
leaves a consequential uncertainty. Treat clear additions, removals,
and replacements as readable even when they include names or numbers.
Use the dialogue as the only case input for the prompt.

Freeze the prompt, checkpoint, transcripts, and case order. Replay the
check on 90 previously scored conversations with a `spoken_correction`
verdict or a compact route. Use the seven other decisions from
the 97-conversation run, including direct audio requirements and invalid
detector output. Use the previously graded replies to score a variant
that can only avoid an escalation and a variant that can also escalate
on `AUDIO`.

| Routing policy | Kept compact | Full passes | Rubric items |
| --- | ---: | ---: | ---: |
| Recorded router | 72/97 | 35/97 | 317/425 |
| Use `TEXT` to avoid an escalation | 87/97 | 36/97 | 317/425 |
| Also use `AUDIO` to escalate | 85/97 | 36/97 | 317/425 |
| Always SOV-Omni | 0/97 | 38/97 | 326/425 |

The check took a median of 2.41 seconds and returned a valid verdict on
all 90 requests. Of the 15 avoided escalations, four gained rubric
items and three lost items. One reply dropped a sports channel the
speaker had explicitly reinstated. Another missed the requested watch
variant. The two extra escalations recovered no items. Both variants
exceeded 80% compact routing in this replay and fell short of SOV-Omni
on both quality measures. This development replay measures route
changes using saved replies from known cases.

### Require both checks to agree before keeping a correction compact

Combine the saved transcript-sufficiency and draft-review verdicts on
the same 97 conversations. Keep an earlier fallback compact only when
the transcript check returns `TEXT` and the draft review returns
`CLEAR`. Carry forward other routes, including any that already need
audio or have invalid detector evidence. Compare a second variant
that permits `TEXT` unless the draft review verifies a conflict or
omission.

| Policy on saved replies | Kept compact | Full passes | Rubric items |
| --- | ---: | ---: | ---: |
| Recorded router | 72/97 | 35/97 | 317/425 |
| Require `TEXT` and `CLEAR` | 78/97 | 36/97 | 318/425 |
| Allow `TEXT` without a verified draft conflict | 82/97 | 35/97 | 318/425 |
| Always SOV-Omni | 0/97 | 38/97 | 326/425 |

Also require both reviews to support any new fallback. Neither of the
two `AUDIO` verdicts on compact replies had a matching verified draft
conflict, so this requirement left the `TEXT` and `CLEAR` result intact.
The two-review policy meets the coverage target on saved replies and
still trails SOV-Omni on both quality measures.

Replay the original recordings for the six proposed compact routes and
two controls where at least one review opposed the switch. Use the
current executable and keep SOV-Omni offline. The native router kept
all eight fallbacks. Independently generate compact replies from the
new Parakeet transcripts and repeat both frozen review prompts. The
checks again approved all six proposed switches and rejected both
controls. Five of the six compact replies matched their saved versions
exactly. The other had the same rubric score. The combined reviews took
5.98 seconds at the median, excluding the compact draft and transcription.

Both reviews cleared the packing list even though the earlier Parakeet
transcript contained “make a couple of each” after a brief aside. The
reply kept one bar of each surf wax. Substituting the six replayed
replies preserves the 78 compact routes, 36 full passes, and 318 rubric
items in the archived comparison. Keep the two-review policy in
development.

### Resolve a later count for two named items

Test whether explicit count evidence helps Gemma apply the surf-wax
correction. Look for a user passage of the form “make it one [kind] and
one [kind]” followed in the same turn by “make [count] of each.” Pass the
two quoted passages, the turn number, the names as transcribed, and the
new count per kind to the compact reply prompt. Keep the original
dialogue. This test changes the reply input only.

The frozen matcher found one eligible conversation among the 451 saved
transcripts. For replay controls, use a coffee order with repeated
self-corrections, a conversation with a per-item price, and a question
about fruit trees that mentions a tentative purchase. Re-transcribe
their original recordings with Parakeet and run the compact reply stage
with stock Gemma 4 12B at temperature zero, prefix reuse disabled, and
a 512-token reply budget. Keep SOV-Omni offline for the replay and use
its saved answer for comparison. The compact replies here test what the
model could answer if selected. The native route still requires SOV-Omni
for the wax conversation.

The compact reply with count evidence gave two bars of each wax. The
standard compact reply and the saved SOV-Omni reply each gave one bar
of each. The rewritten list dropped pasta, rice, and canned beans, and
its cat supplies line stopped naming litter. The generation request
took 16.26 seconds with the added evidence and 12.55 seconds without it
on this replay, excluding transcription. The three recorded controls
produced no count evidence.

A constructed control exposed a scope error. Inserting “pack gloves
and boots” before “make a couple of each” still linked the count to the
wax. The matcher also accepted a count followed by “scratch that.”
Leave this experiment out of the qualification policy.

#### Edit counts in place

Ask Gemma for replacements of existing integer counts in the standard
compact draft. A direct edit must name its draft line, quote the target
phrase exactly once on that line, and quote an explicit count from a
numbered user turn. A change to a total can instead cite component
edits on the same line. Check the sum before and after the proposed
edits. Apply the edits together, preserving the rest of the text.

Test on the 17 saved count-request drafts and the replayed wax draft,
plus three constructed variants of the wax transcript. Keep the draft
fixed across the wax variants. Freeze inputs and use a 360-token JSON
reply budget. Gemma returned no edits for 14 of the 18 recorded cases
and all three constructed variants. Four responses failed schema
validation. The extra request took 3.11 seconds at the median on the
recorded cases. The final replies and scores stayed the same.

Check the validator independently with known proposals. It rejected a
fabricated quote, an ambiguous target occurrence, and a total that
disagreed with its component edits. It accepted a genuine quote tied to
the wrong list, a later superseded count, and an edit that left the
combined total stale. It also accepted a partial match inside a
comma-formatted number. Keep this validator in development.

Give Gemma the two exact wax passages and the proposed count before
applying a fixed three-number edit. Ask it to verify that “of each”
refers to the wax and that the count still applies. The recorded case
passed. The edit changed the line to four sticks, two of each kind, and
preserved all other draft text. Of five constructed negative controls,
three still received the incorrect patch after model and host checks.
The model misread two intervening lists and one later count revision.
The host caught “scratch that” even though the model approved it, and
the model correctly rejected the remaining revision. The model check
took 1.56 seconds at the median over the six decisions. These controls
show that a confirmed quote and a consistent sum can still carry an
incorrect reference. Keep this repair out of the router.

### Check whether a spoken correction affects the final request

Replay the 73 archived conversations that escalated with a
`spoken_correction` verdict. The current passage splitter maps the saved
correction to exactly one passage in 71 of them. Keep the original route
for the two older cases where the saved quote spans multiple passages.

Give Gemma the saved dialogue with numbered user passages and the ID of
the flagged correction. Ask it to keep the fallback whenever the edit
could affect any part of the requested answer or an earlier constraint.
Allow a change only if the model cites an explicit request in a later
passage of the final user turn. Reject missing or earlier IDs,
incomplete replies, and whole-plan requests caught by the recap check.
The model sees neither the rubric nor the stored replies under comparison.
Freeze the prompt, accepted reply format, case order, transcripts,
checkpoint, and executable before the run.

Gemma returned `KEEP` on all 71 requests, with a median review time of
2.47 seconds. On the 97-conversation replay, the router still kept
72 conversations compact, passed 35 full conversations, and passed
317 of 425 rubric items. Always using SOV-Omni passed 38 full
conversations and 326 rubric items. This policy adds a model request
to reviewed cases with no routing gain.

Replay all six original recordings from fruit-order conversation
`a0j6un80bl7kraou` through the native CLI with SOV-Omni offline. The
production `revised_totals` rule requires SOV-Omni before the correction
detector runs. The final transcript changes a mixed-fruit order and
separately asks for citrus, pear, and navel-orange totals. The scope
review again returns `KEEP`. In a separate direct compact request using
the same transcripts and conversation history, Gemma gives the seven
citrus recipients and excludes Frank, which satisfies the three
published rubric items by inspection. It also supplies unrequested
apple and mixed-fruit totals. Keep the production rule and leave this
review out of the router.

### Bound quality using the saved replies

At 80% compact coverage, the 97-conversation run can use at most 19
fallbacks. Recompute the maximum item score for each combination of
fallback count and full passes using the saved rubric grades. In the
first calculation, use the recorded router reply for unchanged routes
and allow a previously escalated case to switch to its saved compact
reply. Choosing the best such reductions reaches at most 324 rubric
items. Direct SOV-Omni scored 326.

In the second calculation, choose between the independently scored
compact and SOV-Omni replies on every conversation.

| Selection from saved replies | Compact | Full passes | Rubric items |
| --- | ---: | ---: | ---: |
| Fewest fallbacks that meet both SOV-Omni scores | 90/97 | 39/97 | 326/425 |
| Highest item score with at least 80% compact | 78/97 | 47/97 | 339/425 |

One selection reaches both SOV-Omni scores by keeping the recorded
replies on unchanged routes, moving seven original fallbacks to compact,
and adding one fallback. In that conversation, the compact reply
answered the latest question about a choreographer and missed the
standing request to name a work for each choreographer mentioned.
These bounds select recorded answers with the rubric grades in hand.

#### Include alternate compact drafts

Repeat the calculation with the scored direct replies and the longer
structured replies from the archived generation comparisons. Use only
complete replies made from the same Parakeet dialogue, and take each
score from the exact reply the reviewer saw. The comparisons available
here cover 38 of the 97 conversations. Keep all seven non-correction
fallbacks and allow only earlier spoken-correction fallbacks to move
to compact.

| Choices available after grading | Kept compact | Full passes | Rubric items |
| --- | ---: | ---: | ---: |
| Standard compact replies, highest item score | 86/97 | 37/97 | 323/425 |
| Also allow alternate compact replies, highest item score | 87/97 | 39/97 | 329/425 |
| Also allow alternate compact replies, fewest fallbacks at parity | 89/97 | 38/97 | 327/425 |

The 89-compact selection uses six alternate drafts. It shows that the
saved Gemma replies contain enough correct answers to reach both SOV
scores while keeping the guarded fallbacks. The selection uses rubric
grades, so it measures headroom on these saved cases.

#### Choose between two compact drafts without rubric grades

Test all 13 pairs of different-scoring drafts and eight equal-scoring
controls selected by SHA-256. Use the direct reply as the alternate
when available and include the six drafts used in the 89-compact bound.
Gemma receives the numbered Parakeet dialogue and two drafts, with no
model or rubric labels. Run each pair in both display orders. Require a
selected draft to cite a unique quotation from a registered user
passage and a unique quotation absent from the other draft. Switch
only when the same alternate has valid quotations in both orders.

| Selection on 21 archived conversations | Alternate drafts chosen | Full passes | Rubric items |
| --- | ---: | ---: | ---: |
| Use the standard draft | 0 | 2/21 | 69/103 |
| Switch on agreement in both orders | 4 | 2/21 | 72/103 |
| Also require valid quotations in both orders | 1 | 2/21 | 68/103 |
| Choose with the rubric grades in hand | 6 | 4/21 | 77/103 |

The model chose opposite drafts in seven pairs. The sole switch with
valid quotations in both orders selected a Thanksgiving list that
dropped gravy. Its citations concerned foods both drafts already
included. The two reviews took a median of 10.46 seconds per case,
excluding draft generation. Combining the validated switches with the
earlier `TEXT` and `CLEAR` route replay still gives 78 compact routes,
36 full passes, and 318 items across the 97 conversations. Keep this
selector in development.

#### Estimate fallback benefit from saved conversations

Fit a regularized linear model from earlier graded replies. Use only
features available to the router, including turn length, correction
markers, numbers, and standing-instruction cues. Test a second version
that also uses overlap between the compact draft and the user turns.
The fit uses the SOV-Omni gain in rubric items plus twice the change in
full-conversation passes. It has no topic, benchmark-axis, or case ID
features. Fit and choose the threshold on the other recorded batches
each time. Set the threshold for at most 20% fallback on the training
batch, including the mandatory transcript preflight decisions.

| Input to the replay policy | Kept compact | Full passes | Rubric items |
| --- | ---: | ---: | ---: |
| Transcript features | 351/451 | 180/451 | 1,248/1,709 |
| Transcript and draft features | 362/451 | 178/451 | 1,242/1,709 |
| Always compact | 451/451 | 169/451 | 1,226/1,709 |
| Always SOV-Omni | 0/451 | 198/451 | 1,296/1,709 |

Both fitted variants kept 72 of the latest 97 saved cases compact and
passed 35 conversations. The transcript model passed 317 items and the
draft model passed 319. Applying a separate batch-only cap that keeps
the six preflight decisions and takes the highest-scoring eligible
fallbacks reaches 78 compact with either variant, and gives 34 full
passes and 316 items. Always SOV-Omni gives 38 full passes and 326 items.
The estimates did not reliably rank the cases where fallback helps.
This development replay uses archived answers and grades.

#### Review the draft for missed obligations

Replay the 97-conversation development batch. Preserve the seven
preflight or otherwise invalid decisions. For the other 90 cases,
give Gemma the saved Parakeet dialogue in order and the saved
compact answer. Ask whether the answer can be sent, checking for
missed corrections, deliverables, and active restrictions, and for
claims that require unavailable evidence. The reviewer sees neither
the SOV reply nor the rubric.

Ask for a single letter with the meanings “send” and “review.” Swap
the meanings of the labels in a second request. The reviewer chose
“review” twice on 46 cases and “send” twice on 17. It changed its
decision on 19 cases, and eight had an invalid result. The median
time for both requests was 4.34 seconds.

| Archived policy | Compact routes | Full passes | Rubric items |
| --- | ---: | ---: | ---: |
| Recorded router | 72/97 | 35/97 | 317/425 |
| Fall back when both checks choose review | 40/97 | 39/97 | 325/425 |
| Rank the checks with a 19-call batch limit | 78/97 | 37/97 | 323/425 |
| Always compact | 97/97 | 34/97 | 316/425 |
| Always SOV Mixed | 0/97 | 38/97 | 326/425 |

The 19-call replay preserved the seven guarded routes and ranked the
others by how many checks requested review, breaking ties by case
hash. SOV gained items on eight selected calls, lost items on two,
and tied on nine. A second calculation repeatedly sampled the 12
optional calls from the 46 drafts that failed twice. Its median was
36 full passes and 319 items. Both SOV thresholds were reached in
13 of 4,000 samples, compared with 24 of 4,000 when sampling 12
from all eligible cases. Using two “send” votes only to cancel
existing escalations saved one SOV call and preserved both scores.
Keep the audit in development. The batch limit relies on the full
set of requests being available before deciding which to escalate.

### Check standing instructions for every mentioned item

Search earlier Parakeet turns in the 451 archived conversations for
phrases such as `for every choreographer mentioned` and `for any movie
you name`. Match `for any`, `for every`, or `for each`, followed by up
to five words and a form of `mention`, `name`, `recommend`, or `list`.
Allow clauses like `you name` and `that you mentioned`.
Replay all 16 matches and four other instruction-retention cases. Rank
the controls by SHA-256 of `mention-checklist-v1:control:` followed by
the conversation ID and take the first four.

Use the same Parakeet transcripts, assistant history, Gemma 4 12B
4-bit checkpoint, 512-token limit, and zero temperature for both
replies. Compare the current structured instruction with that
instruction plus the following checklist. Keep the direct reply prompt
the same for both runs.

> If a still-active instruction applies to every mention of a kind of
> thing, list each matching item named in the latest user turn before
> drafting, including items in a comparison or correction. Apply the
> rule to each listed item and to any new matching item you name in the
> answer. Carry older items forward when the final turn refers to them.
> Keep this checklist in facts.

All 40 replies completed. Grade the replies against their rubric items
with the prompt identities masked.

| Cases | Current full passes | Checklist full passes | Current rubric items | Checklist rubric items |
| --- | ---: | ---: | ---: | ---: |
| Standing instruction matches | 2/16 | 2/16 | 33/70 | 32/70 |
| Other instruction-retention cases | 3/4 | 3/4 | 5/6 | 5/6 |
| All cases | 5/20 | 5/20 | 38/76 | 37/76 |

The checklist improved three cases and regressed three by item count.
It added a work by Bob Fosse in the choreographer example and still
omitted Michael Bennett. It completed a workout comparison and dropped
two inventor–invention pairs in a previously passing reply. The
router keeps its current prompt. This replay used previously graded
conversations and measured reply quality with routing held fixed.

### Highlight earlier standing instructions and preferences

Find earlier user passages that contain a standing-instruction cue,
such as “in every reply,” or an expression of a dietary restriction.
Use all 25 matches among previously compact conversations in the
97-conversation run. Add four compact matches from earlier runs by
sorting the SHA-256 of `compact-standing-instructions-v1:<case-id>`.
Select by the saved Parakeet transcripts with no benchmark labels or
rubric items.

Compare the current structured reply with a version that also gets
the selected passages verbatim and numbered by user turn. The candidate
also receives the complete dialogue and checks if each quoted instruction
still applies. Both versions use the same compact checkpoint, 512-token
limit, zero temperature, and plain-text retry. Freeze both inputs and
the case order before generation. Grade the final replies with the
prompt identities hidden.

| Reply method | Full passes | Rubric items | Median reply time |
| --- | ---: | ---: | ---: |
| Current prompt | 10/29 | 55/101 | 7.65 s |
| Earlier passages highlighted | 10/29 | 60/101 | 7.49 s |

All 58 replies completed. The current prompt used one plain-text retry.
The highlighted version improved four cases and regressed five by item
count. One reply gained six items by naming two state capitals and one
state park, with repeated rubric items for those facts. It also gave
incorrect state birds. Without that case, the candidate scored one
fewer item overall. Both versions missed the instruction to exclude
pork from the carbonara list despite recording that exclusion in their
structured facts. Both also recorded a required sign-off in their
constraints and omitted it from the reply. The highlighted version
dropped an explicit mention of soy in the ramen recommendations. Keep
the current prompt. This replay measures generation from saved
transcripts with routing held fixed.

### Apply food restrictions in compact replies

Select all 12 previously compact conversations where the final
transcript contains a food cue and a user turn mentions a possible
dietary restriction. Compare the current prompt with one that gets the
full dialogue and the relevant verbatim excerpts. Ask it to resolve
who the restriction applies to and keep excluded ingredients out of
the recommendations, including the default recipe. Use the same
checkpoint, token budget, and retry policy in both runs. Grade each
pair with the prompt identity hidden. Replay the carbonara case with
its captured Qwen transcript as a separate diagnostic.

| Compact prompt | Full passes | Rubric items | Median reply time | Requests |
| --- | ---: | ---: | ---: | ---: |
| Current | 4/12 | 17/30 | 9.69 s | 12 |
| Explicit food restrictions | 6/12 | 22/30 | 9.06 s | 13 |

All 24 replies on the Parakeet transcripts completed. The focused prompt
kept pumpkin out of the Thanksgiving pie and suggested soy-free
protein sources. It still recommended soy sauce for someone with a
legume allergy and included shrimp in the shared meal. It removed pork
from the carbonara shopping list only with the Qwen transcript, which
contains the explicit restriction.

For a separate review, give Gemma the current prompt's 13 completed
drafts, the numbered lines of each reply, and the numbered user
passages. Ask for `OK` or the IDs of the restriction and a conflicting
recommendation. Eleven reviews returned `OK`. Of the two that cited
registered IDs, one correctly flagged pork in the Qwen-transcribed
case. The other flagged a restaurant description that explicitly
directed the user to order a non-seafood dish. The review missed the
legume conflict and took a median of 2.46 seconds.

Replay the original recordings for the soy-intolerance, Thanksgiving
pie, and shared-meal cases through the native router with SOV-Omni
offline. A loopback adapter changes only the structured reply request.
All six runs stayed compact. Each pair reproduced the same transcripts
and routing decision, and all six replies matched the transcript replay
exactly. The prompt recovered two full passes and still recommended
shrimp in the shared-meal case. Keep the focused prompt and reviewer in
development.

### Check the draft against its recorded requirements

Use the saved structured draft from the earlier instruction replay.
Twenty-two of the 29 cases have a baseline reply from the first
structured request with both requirements and facts represented as
lists of strings. Give Gemma those lists, the draft, and the numbered
dialogue. Ask for at most one replacement. Require a registered
requirement or fact, a short exact quote from a user passage, and a
unique anchor in the draft. The host replaces only that anchor and
checks any verified word count. Neither the model nor the host repair
sees the benchmark rubric. Freeze each prompt and output format before
replaying the same 22 cases.

The first format returned seven unchanged verdicts, 11 malformed
responses, and four replies that hit the token limit. A second format
gave explicit examples of the result object and returned 21 unchanged
verdicts and one reply that hit the token limit. Neither applied an
edit. Median review time was 5.26 seconds and 2.40 seconds,
respectively. The original seven full passes and 40 of 78 rubric items
carried forward. The two pork and sign-off examples still had no
verified edit.

### Verify a literal sign-off from the recording

Search the 451 archived transcripts for direct instructions to end a
reply with specified words. Four conversations match the test pattern.
Replay their original recordings through the native compact route. All
four complete with SOV-Omni offline. Regenerate the structured draft
from the same Parakeet transcript to recover its recorded constraints.
Each structured draft matches the native reply text.

Estimate the instruction's timestamp from its word position in the
full transcript. Re-transcribe two excerpts centered there, six and
ten seconds long where the recording permits. Apply an ending only
when the structured notes agree with the user's transcribed instruction
and at least two prior replies finish with the same standalone line.
If that line duplicates a transcribed word, require both excerpts to
contain the repeated words inside the instruction to end the reply.
Treat a quoted example, a potential later replacement, and a conflicting
output format as reasons to leave the draft alone.

In `g9oj0tzsws3aojxy`, both excerpts recovered “Aye aye, Captain” inside
the instruction. The full transcript had one “Aye” and the reply had
no sign-off. Appending the line used in prior replies preserved every
character of the draft and recovered the fourth rubric item. The two
transcriptions took 0.59 seconds together. The draft still asked an
extra question after the three opening questions. The other three
recorded replies received no edit. A host check also declined seven
constructed negative controls, including a later change of sign-off,
a phrase quoted outside an instruction, and a single-sentence format.

Substituting the single repaired reply in the saved 97-case report
yields 72 compact routes, 36 full passes, and 318 of 425 rubric items.
Always using SOV-Omni passed 38 full conversations and 326 items.

The native parser requires an explicit, uniquely identified instruction
and matching standalone endings in at least two earlier replies. Among
all 451 archived conversations, only `g9oj0tzsws3aojxy` met these
conditions. If the first transcript drops or respells the repeated
word, both excerpts must confirm the full sign-off inside the
instruction. The model's draft must also record the ending as an
active constraint before the router appends it.

Replay `g9oj0tzsws3aojxy`, `iu1v19w7ve7f2mqh`, `q03ksua811tml1k7`, and
`rav7fvve523fnnzy` through the CLI before and after the change. Start a
fresh compact server for each arm with SOV Mixed offline. Use the original
WAVs and ordered conversation history, `--release-transcription`, Gemma 4
Unified 12B at 4 bits and zero temperature, a 32,768-token context, a
512-token reply budget, and one active request. Use shared Gemma
projections, Parakeet encoder groups of four, and a zero buffer cache.
Disable prefix reuse and MTP.

With 6-bit Parakeet, the full recording transcribed the sign-off as
“Ai ai, Captain.” Both excerpts recovered “Aye aye, Captain.” All four
conversations stayed compact, with identical full transcripts and route
decisions. The first reply gained the sign-off, and the other three
replies matched exactly. The first case passed all four rubric items,
matching the recorded always-SOV grade. Its command time rose from
10.78 to 12.88 seconds. The median across the four commands was 12.37
seconds before and 13.74 seconds after. The compact server process,
including Parakeet, peaked at 7.84 GiB before and 7.78 GiB after on a
128 GiB M5 Max. These are single-run development measurements.

With stock Parakeet, the full recording transcribed “Aye, Captain.”
Both excerpts restored the repeated word. The same reply gained only
its sign-off, the other three replies matched exactly, and all four
stayed compact. The repaired case took 13.05 seconds, up from 10.85.
The compact server peaked at 8.33 GiB with the repair on the same host.
These runs measure the serving process and leave behavior on an 8 GiB
Mac unverified.

### Rewrite replies with an explicit pronoun restriction

Replay the six archived compact conversations whose earlier user
transcripts explicitly prohibit a word or personal pronouns. Check
each draft against the corresponding requirement in its structured
notes. Use one compact rewrite request for a violation and accept only
a completed rewrite that removes the terms and preserves any verified
word count. Grade the original and revised answers with the method
hidden. The compact replies improve from four to six full passes and
from nine to 11 of 11 rubric items. Three replies were rewritten.
Two corrected pronoun use in a flooring checklist and a beekeeping
explanation. The third removed gender-neutral pronouns from an
already passing reply about a non-binary person.

The native rule requires a user instruction that explicitly applies
to the reply as a whole and the same active rule in the draft's
structured requirements. It checks for a later withdrawal and keeps
the original reply if the rewrite fails, contains personal pronouns,
changes numerals, or violates an otherwise verified word count.

Audit the speech-side pattern against all 451 complete archived
conversations. Three match, including both misses and one passing
control. Replay the six original conversations through the native
router with SOV-Omni offline. Use the same executable, Parakeet and
Gemma checkpoints, and runtime settings for both arms. Disable only
the spoken trigger in the control's bundled policy. Verify the recorded
audio hashes and check that both arms transcribe and route identically.

All six requests stay compact and complete. The two rewrites remove the
forbidden pronouns and preserve the draft numerals and substantive
steps. The native result improves from four to six full passes and from
nine to 11 rubric items. The other four replies are identical, including
the control with gender-neutral pronouns. One end-to-end request per arm
took 13.62 and 16.84 seconds for the flooring checklist and 10.70 and
14.39 seconds for the beekeeping explanation, with the rule off and on,
respectively. This is a paired regression replay on known recordings.

### Verify corrected values in the compact reply

Replay the 24 `spoken_correction` and `stacked_spoken_corrections`
fallbacks from the 97-conversation run. Give Gemma the numbered
Parakeet dialogue, the passage that triggered the fallback, and the
saved compact answer. Ask it to keep the fallback unless it can verify
every corrected field still needed by the final request. Each accepted
change must cite the user passage and exact text for both the abandoned
and final values. The final value must appear in the compact answer.
Keep the fallback if the abandoned value still appears in the answer,
the passage IDs are unknown, or the quotes are out of order.

The JSON check kept 15 fallbacks, reached the token limit eight times,
and returned one malformed reply. Retry those nine cases with one line
per change, using `old passage | new passage | old value | new value`.
The retry kept three fallbacks and produced six unusable results,
including three with quotes that failed to match the cited passages.
Neither format verified a correction. The median checks took 3.66
seconds and 3.68 seconds, respectively. The archived replay stays at
72 of 97 compact routes, 35 full passes, and 317 of 425 rubric items.

#### Check literal replacements

Scan all 451 saved final transcripts for explicit replacement phrases
that name both values, such as “remove Carl and replace him with
Carlton.” Match the earlier value in a prior user turn and keep the
full dialogue. Four archived conversations match. Compare the current
compact prompt with one that also gets the exact replacement excerpts.
Check for each new value and the absence of each old value as complete
word sequences in the reply. Independently grade the full answers
with the prompt identity hidden.

Both prompts passed three of four full conversations. The current
prompt scored 17 of 18 rubric items and the excerpt prompt scored 16.
The excerpt prompt corrected the Saturday hotel check-in. It also
included Bruno on the guest list after the speaker had withdrawn the
swap and kept Ted. The literal check accepted both excerpt replies.
Two other replies satisfied every rubric item while failing the check
because they mentioned the old item as removed. Keep the exact-name
check in development.

### Check drafts for required names and values

Use the previous transcript check to identify compact candidates. Select
42 multi-turn conversations with a final edit or recap cue or an avoided
escalation. Before showing Gemma the draft, ask it to extract short,
indispensable literals from cited user passages. Verify each quote
against its passage and check for the literal in the saved draft. Offer
a local rewrite when a literal is absent. Accept a completed rewrite
only if it contains all the validated literals.

The first variant asked for a passage ID, a verbatim quote, and the
literal in that quote. Eleven replies failed validation. Six contained
at least one valid requirement. The only apparent omission was a count
spelled `two` in the transcript and written as `2` in the draft. The
rewrite still used `2`. Escalating that draft reduced the replay from
87 to 86 compact routes, from 36 to 35 full passes, and from 317 to
315 of 425 rubric items.

The second variant requested only passage IDs and literals and treated
spelled-out numbers through twenty as equivalent to digits. It returned
18 empty lists and 24 invalid or incomplete replies. Neither variant
produced an accepted edit or detected the reinstated sports channel.
The median check took 3.57 seconds with quotes and 3.33 seconds with the
shorter format. These replays use saved replies from known cases.

#### Repair a draft with quoted evidence

Run a second compact Gemma request on 24 archived corrections that
previously escalated and six earlier edits that the router kept
compact. Give Gemma the saved compact answer and the ordered Parakeet
transcripts and assistant replies. Allow up to three edits. Each edit
must identify a unique phrase in the draft, quote the user verbatim,
and support any new value or substantive word with that quote.

The model proposed no edit in 27 conversations. The other three
failed the evidence check. One proposed replacing six rolls with four
on the strength of a request to remove one. All 30 answers remained
unchanged. The second request took a median of 2.54 seconds. The warm
Gemma process peaked at 7.86 GiB on the 128 GiB test Mac, with the ASR
stage replayed from saved transcripts. Keep the patch request out of
the routing policy.

#### Give SOV-Omni the compact draft on escalation

Regenerate replies with SOV-Omni Mixed for six archived spoken
corrections. The saved compact reply previously scored higher in three
cases, and the saved SOV-Omni reply scored higher in the other three.
Compare the current escalation prompt with one that offers the compact
answer as a list of details to verify against the original recordings.
Both requests include the same WAVs and prior assistant replies in the
same order. Grade the new replies with the archived rubrics and keep
the prompt labels hidden until the grades are saved.

| SOV-Omni prompt | Full passes | Rubric items | Median SOV request |
| --- | ---: | ---: | ---: |
| Current | 3/6 | 23/30 | 15.88 s |
| With compact draft | 1/6 | 20/30 | 17.96 s |

The draft raised the item score in two cases, lowered it in three, and
tied in one. It restored the sanding block grit and the staff member's
name in separate cases. It also reduced the hotel guest count from
three to two and left a rescheduled warehouse meeting on the original
day. Both arms used six SOV-Omni requests. The timings use saved compact
drafts and measure the SOV requests only. Keep the current escalation
prompt.

### Resolve spoken edits in one reply request

The compact model wrote the current details before answering in the
same JSON response. The prompt asked it to apply additions, replacements,
and cancellations in order and to keep unchanged details for complete
recaps. It used the saved Parakeet transcripts, the same assistant
history, and the default 512-token budget. The replay covered eight
known misses and six passing controls. Two proposed replies reached the
token limit. The replay used the saved compact reply for those cases.

Blinded grading gave the saved replies six full passes and 59 of 80
rubric items. The new prompt scored seven full passes and 62 items.
The independently generated SOV-Omni replies scored six full passes
and 68 items. All six controls passed with both compact prompts.
The original grades gave the same saved replies 60 items. Use the
paired regrade for the prompt comparison.

The new prompt applied the updated return airport and recovered details
in the farm and packing lists. It carried forward a fare for the old
return route after changing the destination. It also kept two people
assigned to pick up coffee in the plan after the user named a new
person, and it still gave the wrong guest count. The prompt stayed
in development.

### Verify price and schedule details after a flight correction

Select the eight archived final transcripts that mention a flight,
flying, an airline, or an airport and also contain a revision or recap
cue. Compare the current compact prompt with a version that keeps the
outbound and return legs separate. Ask it to use the latest dates and
endpoints, keep stated airline preferences, and treat the previous
schedule and fare for a changed leg as unconfirmed. Keep the same
Parakeet dialogue, assistant history, and 512-token budget. Apply the
original rubrics to the new replies, using masked method labels for
the other cases after inspecting the target itinerary.

| Method | Full passes | Rubric items | Median compact reply time |
| --- | ---: | ---: | ---: |
| Current compact prompt | 1/8 | 34/42 | 9.84 s |
| Flight leg and dependency prompt | 2/8 | 32/42 | 11.31 s |
| Archived direct SOV-Omni | 3/8 | 35/42 | |

Both compact variants completed all eight replies. The added instruction
gave the return leg its new Minneapolis destination. It still copied
the prior fare and direct-flight claim for the old leg. It also used
an outdated trip duration in one case and put the airport pickup on
the wrong day in another.

Test a host edit on replies with explicit outbound and return headings.
Require a canceled date and replacement date in the latest user turn,
an exact earlier user statement tying the canceled day to the return,
and a new arrival city in the same replacement. Keep the outbound
section verbatim, then show the new return date and city, the preferred
airline, and a note to check the schedule and fare for that leg. Apply
the same check to all 16 replies. Only the two drafts for the Minneapolis
case can be repaired. The check also declines a later withdrawal, an
earlier date tied only to the outbound leg, a newly supplied fare, and
an unfamiliar trailing note. This is a development check on one
supported itinerary shape.

Replay the Minneapolis and hotel-change conversations from their
original recordings with SOV-Omni offline. Both native requests stay
compact. Applying the check to the native Minneapolis reply preserves
the outbound leg and yields the November 19 return to Minneapolis,
with schedule and fare marked for rechecking. The host check takes
less than one millisecond on this replay and declines the adjacent
hotel-change control. Keep both flight variants in development.

### Apply spoken edits to records reconstructed from prior turns

Replay six compact misses and three escalated conversations where the
saved compact reply passed every item. First, ask Gemma to reconstruct
the earlier state as rows with named fields and source quotes. Then give
it those rows and the last transcript and ask for only the net edits.
The replay validates quotes against the corresponding messages, checks
that each edit addresses a known row and a supported value type, and
applies the edits by row ID. The host renders the result directly. For a
rejected plan, retain the saved compact reply for scoring. Neither model
request includes the grading rubric.

Seven of nine plans failed validation. On the six misses, the replay
matched the saved replies at zero full passes and 27 of 43 items. Across
all nine conversations, it scored two full passes and 47 of 65 items.
The saved replies scored three full passes and 49 items. Direct SOV-Omni
scored four and 57. The median time for the replay was 16.6 seconds, and
the compact server's physical footprint peaked at 18.7 GiB.

One applied plan cited “bananas” verbatim and removed the item even
though the speaker ended by keeping the bananas. The flight checklist
kept the corrected flight number and seat, but it did not state the
requested 4 p.m. airport arrival time. Matching a quote and applying a
supported operation were insufficient to establish the speaker's final
intent. The record replay stays in development.

### Compare direct and structured compact replies

Replay all 18 compact replies that trailed SOV-Omni on the 97-conversation
run, along with six previously passing compact replies. Both candidates
receive the same saved Parakeet transcripts and prior assistant replies.
One candidate uses the existing direct-text prompt with a 512-token
limit. The other keeps the existing structured prompt and raises its
output limit from 512 to 1,024 tokens. Freeze the executable, prompts,
selection, and generation settings before running. Regrade the saved
compact reply and both candidates with their labels hidden. Use the
independently generated SOV-Omni scores from the original run.

| Reply method | Full passes on 18 misses | Full passes on six controls | Rubric items across all 24 |
| --- | ---: | ---: | ---: |
| Saved compact replies | 0/18 | 6/6 | 73/106 |
| Direct text, 512 tokens | 2/18 | 5/6 | 71/106 |
| Structured, 1,024 tokens | 0/18 | 6/6 | 74/106 |
| Direct SOV-Omni | 10/18 | 6/6 | 94/106 |

All 48 candidate replies completed. Direct text recovered the revised
return destination and the instruction to omit personal pronouns, but
lost a required food analogy on a passing control. The larger structured
budget reproduced 14 of the 24 saved replies exactly. Neither candidate
recovered the full guest count on the long party recap.

Median reply generation took 10.4 seconds for direct text and 16.9 seconds
for the larger structured budget. The compact server reached a lifetime
physical footprint of 33.0 GiB while serving both variants in the same
process. Both variants stay in development. This replay uses known cases
and measures reply generation from saved transcripts.

### Check when the compact reply needs a second request

Replay ten known compact conversations from the 97-case run. Use the
same 512-token budget, zero temperature, transcripts, assistant history,
and structured reply prompt for both requests. Toggle only
`response_format: {"type":"json_object"}`. Accept a first reply when it
finishes within budget and the root JSON object contains a nonempty
`answer` string.

Use `m3dswouauugireez`, `98u7d0zmpygoxzb4`, `hjov1tjkmt9z5pqp`,
`50zxihqoeevbefkq`, `einxe38ws2pbm1ao`, `iu1v19w7ve7f2mqh`,
`m0ka7fxpypas3szk`, `t5ydukbsh9lajwkq`, `qbq85ahccae9qulh`, and
`xt2nut74rmgsjof1`. Disable prefix reuse and run both formats on the
same Gemma process.

| Reply format | Accepted first drafts | Token limit | Median draft time |
| --- | ---: | ---: | ---: |
| Constrained JSON | 9/10 | 1/10 | 9.56 s |
| JSON requested in the prompt | 0/10 | 2/10 | 9.63 s |

All eight completed replies in the prompt-only run wrapped the object
in Markdown fences. The constrained run produced nine usable replies.
Keep constrained JSON for the first draft. These timings cover the
first draft only and this replay measures format acceptance.

The CLI also handles a Gemma generation failure by trying one plain
reply on the compact server. A generation failure can arrive in the
response body with HTTP 200 or HTTP 500. If the plain reply completes,
the router returns it. An incomplete plain reply still sends the source
recordings and prior assistant replies to SOV-Omni.

In a scripted endpoint check, both error responses recovered on the
compact path with SOV-Omni offline. Authentication, rate-limit, and
service-unavailable responses skipped the plain retry. When the plain
reply reached the token limit, the fallback received both original
audio URLs and the prior assistant reply.

Replay `m0ka7fxpypas3szk` through local Parakeet and Gemma with SOV-Omni
offline. Inject the generation error only on the structured request.
The plain reply kept four goats, four sheep, and three barn cats, with
no pigs. In a separate replay of `m3dswouauugireez`, the structured
reply reached the token limit without an injected error. The plain
reply completed and listed nine guests. The requested total was 18.

### Combine route detection and compact drafting

Select six previously passing compact cases, six compact misses,
and six prior spoken-correction fallbacks from the 97-conversation
archive. Rank each group by a fixed SHA-256 order and exclude cases
where the transcript preflight already determines the route.

Compare the current separate requests with a constrained JSON reply
that contains the verdict, active constraints, facts, and answer.
The combined model sees numbered user passages and all prior assistant
replies. Have it supply a draft only with a `CLEAR` verdict. Validate
evidence IDs with the existing parser, run the usual review for eligible
earlier edits, and retry through the standard path if the combined
reply is invalid or incomplete. Both arms use the same compact model,
temperature zero, and disabled prefix reuse. The combined reply has a
576-token budget. These comparisons start from saved Parakeet transcripts
and use the original SOV-Omni grades whenever a variant escalates.

| Route and draft path | Compact | Full passes | Rubric items | Compact model requests |
| --- | ---: | ---: | ---: | ---: |
| Separate requests | 13/18 | 9/18 | 71/84 | 35 |
| Combined request with retry | 12/18 | 7/18 | 65/84 | 25 |
| Saved direct SOV-Omni | — | 10/18 | 74/84 | — |

On the 12 conversations that stayed compact in both arms, the median
replay time fell from 11.25 to 7.54 seconds. The combined arm retried
through the current path four times. It picked up a later flight date
and destination correction in `qbq85ahccae9qulh`, which sent the
conversation to SOV-Omni. In `0a9pem4oqz9ty2fi`, its compact answer
missed all three standing response requirements, including asking a
friendly question and identifying a flaw. Keep the separate requests
for the router workflow. This replay measures compact generation on
known transcripts with the audio and SOV-Omni timing excluded.

### Track multiple requests in the final turn

Replay the 19 compact cases in the archived 97-conversation run whose final
Parakeet transcript has at least two question marks or a question followed
by a connector such as `also` or `in addition`. Preserve the earlier
assistant replies. Compare the current structured prompt with one that
asks for a constraints entry per distinct, still-active request and asks
the answer to cover those requests in spoken order. Freeze the prompts
and case file before generation. Use the same Gemma 4 12B 4-bit weights,
zero temperature, and a 512-token limit. Grade both replies with their
prompt identities hidden.

| Compact prompt | Full passes | Rubric items | Median reply time |
| --- | ---: | ---: | ---: |
| Current | 3/19 | 43/70 | 7.44 s |
| Separate constraints for each request | 3/19 | 42/70 | 7.51 s |

All 38 replies completed on the first request. The candidate added a
reason to avoid a lower-resolution video format. It dropped the soy
warning in the noodle recommendations and the suggestion to identify a
guitar brand from a photo. Both replies in the packing case kept slippers
after the speaker removed all shoes. Keep the current prompt. This test
uses known transcripts and measures reply generation with routing fixed.

### Check totals against the recorded conversation

Select the 17 archived conversations whose final Parakeet transcript
contains `how many` or a cue such as `give me an accurate guest count`
or `what is the total`. Replay both compact reply prompts at temperature
zero and a 512-token limit. Keep the same transcripts, assistant history,
JSON response format, and plain-text retry. Append this instruction to
the candidate prompt for both reply formats.

> For a total requested from the conversation, use the last applicable
> counts and count each person, item, or step once. Keep explicit totals
> separate from partial counts and conditional participants. Briefly
> record any arithmetic in facts when writing JSON. If the stated
> information does not establish an exact total, report the count you
> can verify and say what still needs confirmation. Answer factual
> questions about the world normally.

Grade each reply against the original rubric with the prompt identity
masked. Track the 14 rubric items that explicitly grade totals or count
calculations. All 34 replies complete after any retries.

| Compact reply prompt | Full passes | Rubric items | Count items | Model requests | Median reply time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Current | 6/17 | 54/72 | 8/14 | 20 | 11.17 s |
| With the count instruction | 6/17 | 52/72 | 7/14 | 24 | 12.58 s |

The added instruction corrects the flower total from 80 to 160 in
`ds8ehj5bxgv1agpk`. It also lists the seven citrus recipients in
`a0j6un80bl7kraou` and gives them a total of six boxes. Four conversations
had escalated in the archived runs. On those four, each compact prompt
scores 17 of 20 items and one full pass. The saved SOV-Omni replies
score 19 items and three full passes. The count instruction stays in
development. This replay measures reply quality on known recordings.

In the party recap `m3dswouauugireez`, the transcript names eight people
in the invitation list and adds Ernie later. The 18-person interpretation
also counts the host, honoree, both conditional twins, and other people
mentioned in the plan, including a relative who sent a text. The source
transcript says “if Jennifer comes.” Both prompts report nine as the
guest total. Score the 18-person criterion as written in the benchmark
rubric.

In the card-deck recap `0c279b8w6dvaf67m`, the spoken edits establish
an exact total. Track cards by suit and rank, with separate joker counts.
The final turn starts with 74 cards, adds 30 duplicates, removes 20 cards
ranked nine through queen, and adds one five of hearts. The 20 removals
include the four jacks of hearts added earlier. The result is 85 cards.
Both compact replies give a different total.

In `j9ttm78bjmgik0pa`, the user specifies 12 cans total, including six
beef and three chicken. That leaves three cans under the earlier turkey
selection. Both replies list only the nine cans assigned new flavors.

### Keep the original message roles for compact replies

Use the same 18 misses and six controls from the reply-format comparison.
Send each Parakeet transcript and prior assistant reply as its own chat
message. Keep the structured reply prompt, JSON output, 512-token limit,
temperature zero, and the existing plain-text retry. One reviewer regraded
the saved and new replies with their methods hidden.

| Reply method | Full passes on 18 misses | Full passes on six controls | Rubric items across all 24 |
| --- | ---: | ---: | ---: |
| Saved compact replies | 0/18 | 6/6 | 73/106 |
| Original message roles | 2/18 | 6/6 | 73/106 |
| Direct SOV-Omni | 10/18 | 6/6 | 94/106 |

The candidate picked up the new return destination in the travel recap
and honored the canceled livestock swap. The seven cases in the dataset's
spoken-edit group improved from 28 to 33 of 44 items. On four misses in
other groups, it lost a total of five items, including a dietary
constraint. The candidate used the plain-text retry on two requests.
Median reply time was 8.9 seconds including retries. Six live control
requests repeated the existing JSON dialogue format. Three yielded the
exact saved reply, and all six still passed their rubrics.

This development replay measured reply quality on previously scored
conversations at the original routing decisions.

#### Select by the final transcript

Test the same reply formats on conversations from the separate 64- and
80-conversation runs. Select cases where the final Parakeet transcript
matches the frozen `repairPattern`. Within each archive, choose five
previous compact routes and five previous escalations by sorting the
SHA-256 of `role-cue-v1:<case-id>`. None of these 20 conversations appeared
in the first reply-format comparison. Generate both replies on the same
server with the same 512-token limit, then grade them with the method
hidden. The SOV-Omni results come from the earlier runs.

| Reply method | Full passes | Rubric items | Median reply time |
| --- | ---: | ---: | ---: |
| Dialogue in one JSON message | 7/20 | 74/97 | 9.16 s |
| Original message roles | 6/20 | 75/97 | 10.37 s |
| Archived direct SOV-Omni | 5/20 | 69/97 | |

On the 11 spoken-edit cases, both formats scored 46 of 62 rubric items.
The compact server peaked at 12.07 GiB while serving both formats.
Selecting by the correction pattern yielded a lower full-pass score for
the original message roles. This replay measured replies on a selected,
previously scored panel.

### Compare direct replies with adaptive reasoning

Use eight prior misses and four passing controls from the
97-conversation run. Send the saved Parakeet transcripts and prior
assistant replies to Gemma's `/v1/messages` endpoint as separate
conversation turns. Use the same contextual prompt, temperature zero,
and a 1,024-token output limit for both arms. Set `thinking.type` to
`disabled` or `adaptive` and leave the request unconstrained by a JSON
schema. One reviewer grades both replies and the saved compact reply
with their methods hidden. Count a reply that reaches the token limit
as incomplete.

| Reply method | Full passes | Rubric items | Complete live replies | Median reply time |
| --- | ---: | ---: | ---: | ---: |
| Saved compact replies | 4/12 | 48/67 | | |
| Direct, reasoning disabled | 5/12 | 51/67 | 12/12 | 6.10 s |
| Direct, adaptive reasoning | 3/12 | 20/67 | 4/12 | 24.57 s |
| Archived direct SOV-Omni | 7/12 | 58/67 | | |

Adaptive mode produced reasoning blocks on all 12 requests and reached
the token limit on eight. It recovered zero full passes on the eight
prior misses. With reasoning disabled, the reply recovered the revised
return airport and reinstated the sports channel. Five overlapping
direct replies matched the earlier 512-token OpenAI-compatible endpoint
replay exactly. The shared Gemma server peaked at 12.06 GiB of sampled
physical footprint. Timings and memory cover reply generation from
saved transcripts.

#### Use direct replies for avoided escalations

Use the 15 conversations that the transcript-sufficiency replay moved
from SOV-Omni to the compact path. Generate direct replies with the same
reasoning-disabled request as the previous comparison. Reuse the five
replies whose requests match byte for byte. One reviewer grades the
direct and saved compact replies with their methods hidden.

| Reply method | Full passes | Rubric items |
| --- | ---: | ---: |
| Saved compact replies | 6/15 | 67/86 |
| Direct compact replies | 6/15 | 68/86 |
| Archived direct SOV-Omni | 5/15 | 68/86 |

All 15 direct replies completed. Median reply time was 6.29 seconds.
The direct reply gained two items by reinstating the sports channel and
lost one item by leaving gravy off a Thanksgiving list. Substituting
these direct replies and using recorded grades for the other 82 cases
yielded 87 of 97 compact routes, 36 full passes, and 317 of 425 rubric
items. The resulting counts match the earlier transcript-sufficiency
replay. Always SOV-Omni scored 38 full passes and 326 items on this
97-conversation batch.

### Ground replies in active and withdrawn passages

Replay 12 saved misses and four passing controls. Ask Gemma's
`/v1/messages` endpoint to pick up to six user passage IDs and mark each
as active or withdrawn. Use a JSON schema that limits IDs to the supplied
passages and limits status to those two values. Resolve the IDs to the
original Parakeet excerpts and append the excerpts to the final user
turn in chronological order. Keep the original conversation history.
When the model selects an empty list, use the unaugmented direct reply.
The two reply methods use the same prompt and generation settings.

| Reply method | Full passes | Rubric items |
| --- | ---: | ---: |
| Direct compact replies | 5/16 | 80/104 |
| Direct compact replies with selected excerpts | 4/16 | 77/104 |
| Archived direct SOV-Omni | 7/16 | 90/104 |

All 16 extraction responses passed structural validation. Eight selected
excerpts. The extractor marked a speaker's latest return to four yellow
labs as withdrawn. The notes also led the reply to attribute the Nautilus
and Royal Oak to the wrong watchmaker. The median extraction took 4.06
seconds. On the eight requests that used notes, the median combined time
was 11.65 seconds. The unaugmented direct replies took a median of 6.21
seconds across all 16. The shared Gemma server peaked at 11.98 GiB of
sampled physical footprint. These measurements use saved transcripts.

#### Check the passages by hand

Repeat six of the missed conversations with passage IDs and statuses
selected by a reviewer from the original Parakeet dialogue. Resolve the
IDs through the same host check. Use the original excerpt text and the
same reply prompt. Grade the paired replies with their methods hidden.

| Reply method | Full passes | Rubric items |
| --- | ---: | ---: |
| Direct compact replies | 0/6 | 32/43 |
| Direct compact replies with reviewed excerpts | 1/6 | 32/43 |
| Archived direct SOV-Omni | 1/6 | 37/43 |

All six replies with reviewed excerpts completed. The median reply time
was 7.23 seconds, excluding excerpt selection. Gemma honored the
cancellation of a livestock swap and restored the original pizza toppings.
It still missed the corrected interview time and the distinction between
two cichlid varieties, even with the relevant excerpts attached. This
development comparison tests whether replies benefit from reviewed evidence
on known cases.

#### Resolve a standalone withdrawal before drafting

Scan the 451 saved final transcripts for a single exchange followed by a
standalone withdrawal and a new instruction. The rule found two matches.
Replay each with the original transcript and with the withdrawn exchange
and its withdrawal omitted from the text used for compact generation.
Keep the earlier conversation, prompt, and output budget in both arms.

| Conversation | Original compact reply | Compact reply with the exchange omitted |
| --- | ---: | ---: |
| Livestock list | 2/4 | 4/4 |
| Birdwatching guest list | 1/3 | 3/3 |

The livestock reply retained four goats, excluded the pigs, and kept
the later additions. The guest-list reply retained the original guest
and added the later guest.

Replay the original recordings through the native router with SOV-Omni
offline. The livestock case finishes compact with the corrected reply
and the original transcript in its result. The guest list requires SOV
for stacked corrections. A routine control returns the same reply before
and after the change, and a question about a printer sound requires SOV
in both runs. These are development checks on previously scored audio.

#### Try a compact reply after stacked corrections

Replay the six archived cases that went to SOV Mixed with the
`stacked_spoken_corrections` verdict in the 97-conversation checked-reply
run. Use the original recordings and assistant history, Parakeet and 4-bit
Gemma 4 12B on the compact server, and the same 512-token reply budget.
Try the existing compact reply checks before escalating a conversational
stacked correction. Also replay the exact-recap control
`m12f2amcucowsho4` and the settled-edit control `ojktinjz0blnmz1q`.

| Case | Compact route | Change in passed rubric items |
| --- | --- | ---: |
| `qgfhsipq20m9j758` | Yes | -1 |
| `w5ur5mi7fzxumj05` | Yes | +1 |
| `9zw1t9gr7tg7xkqu` | Yes | 0 |
| `xawsmlx3tjhd0rn9` | Yes | -1 |
| `jxz5tkwma7iywbk4` | Yes | +1 |
| `uwd01in2wsoob2w1` | Yes | 0 |

All six replies matched previously graded answers exactly. Both policies
passed two conversations and 30 of 37 rubric items across these cases.
The exact-recap control stayed on SOV Mixed and the settled-edit control
stayed compact. Both returned the same replies as before. Direct SOV Mixed
replies also matched the recorded baseline on all eight cases.

In controlled loopback checks, an incomplete compact answer sent SOV Mixed
the same recording bytes and ordered dialogue as before. A failed compact
server with SOV Mixed offline produced an error. Explicit sound questions
and required tool calls went directly to SOV Mixed in these checks.

Substitute the six measured replies into the archived 97-conversation
result and carry forward the other 91 recorded results. This estimates
85 of 97 compact conversations (87.6%), up from 79 (81.4%). SOV Mixed
requests drop from 18 to 12. The estimated score stays at 39 full passes
and 330 of 425 rubric items. Always SOV Mixed scored 38 and 326, and
always compact scored 32 and 307. This is a development replay. Independent
qualification uses fresh recordings.

#### Recover a numbered list that stops mid-item

Replay the archived `cs2jsqtv7kv1jn4l` console request and the
`w9io0co4eb0bf7pq` menu control with the original eight recordings.
Use the same 6-bit Parakeet and 4-bit Gemma 4 12B QAT GGUF.
Evaluate Parakeet one layer at a time. Use one decoder slot, an
8,192-token context, 128-token microbatches, and no saved prompt snapshots.
Keep SOV offline. Compare the 16-bit and 8-bit decoder attention caches.

Gemma's 8-bit run reported a normal stop with valid structured output.
The reply announced five suggestions and ended partway through item one.
The router checks for this pattern in conversational replies. It retries
the draft in plain text using the same conversation history. The retry
returned all five items and made no SOV request.
The recovered reply still suggested an excluded Sony console.
Both 16-bit replies and the 8-bit menu control matched their earlier
outputs without a retry.

A separate replay used a manually selected quote about the earlier
product exclusion. The quote alone still led to a Sony recommendation.
An explicit instruction to apply that quote returned five options that
honored the exclusion.

In a controlled endpoint replay, the router escalated when both drafts
ended mid-item. The fallback received the original recordings and
earlier assistant replies in order. With SOV offline, the router
reported an incomplete-answer error. An offline pass over
458 archived reply samples, including
167 captured structured replies,
found no additional matches. These are development checks on known cases.

#### Verify spoken endings before text generation

Replay 12 reviewed conversations with 46 original recordings on the
128 GiB Mac. Use 6-bit Parakeet with one encoder layer evaluated at a
time and the 4-bit Gemma 4 12B QAT GGUF. Use one all-GPU decoder slot,
8,192 context tokens, 128-token microbatches, a 16-bit attention cache,
and no saved prompt snapshots. Pass `--release-transcription` and keep
bystander verification off. Use the original recording order and assistant
history. Keep SOV offline during the compact measurement, then replay the
two verified fallback requests through the same SOV Mixed checkpoint.

| Archived panel | Compact routes | Full passes | Rubric items |
| --- | ---: | ---: | ---: |
| Router with portable Gemma | 10/12 | 3/12 | 73/84 |
| Always compact with catalog Gemma | 12/12 | 2/12 | 66/84 |
| Always SOV Mixed | 0/12 | 3/12 | 69/84 |

All complete transcripts matched the archived transcripts. Both fallback
replies matched on answer and finish. One fallback gained one item over
always compact and the other tied. The compact median was 15.20 seconds.
The highest sampled Gemma resident size was 7.96 GiB. The conservative
sum of peak charged memory in overlapping phases reached 2.37 GiB.

The sign-off case, `g9oj0tzsws3aojxy`, used two verified excerpts of
six and ten seconds. In a before/after/before replay with the same
checkpoints and recordings, running both checks before Gemma started
changed the conservative charged bound from 2.37 GiB to
1.43 GiB and back to 2.37 GiB. End-to-end times
were 13.72, 15.18, and 13.75 seconds.
The audio, transcripts, route, and reply matched across the memory
comparison. The long-recording and exact-recap controls also matched.

A separate replay used the same acoustic proof to fix the spelling in
the final stand-alone sign-off. It replaced `Ai ai, Captain!` with
`Aye aye, captain.` and preserved the rest of the reply. A change needs
a compatible draft constraint, an unchanged instruction, and matching
evidence from both excerpts. This archived panel and the staggered
memory comparison ran on the lab Mac. Qualification still requires
the independent human recordings and a physical 8 GiB Mac.

#### Compare routing with the same compact checkpoint

Run the candidate benchmark's always-compact arm on the same 12 archived
conversations. Reuse the exact transcripts verified from the 46 original
recordings. Use the same 6-bit Parakeet checkpoint and the same 4-bit Gemma
4 12B QAT GGUF with the preceding decoder settings. Reuse a grade only
when the answer and finish reason match exactly and the earlier marks
agree. Grade distinct answers with the model labels hidden.

| Archived panel | Compact routes | Full passes | Rubric items |
| --- | ---: | ---: | ---: |
| Portable router with the verified sign-off | 10/12 | 4/12 | 74/84 |
| Always compact with the same QAT checkpoint | 12/12 | 3/12 | 73/84 |
| Always SOV Mixed | 0/12 | 3/12 | 69/84 |

The verified literal sign-off accounts for the additional full pass and
rubric item over the same-checkpoint compact baseline. Compared with
that baseline, the exact-recap SOV call lost one item and the spoken
correction SOV call gained two and lost one. The two SOV calls left the
total number of rubric items and full passes unchanged. This panel uses
reviewed development recordings.

#### Carry a corrected count into the compact reply

Replay conversation `t5ydukbsh9lajwkq` from the 97-case run. In the
original recording, the speaker names five children and later says
there will be three. A paired compact replay changes only the superseded
number in the final draft input. The rubric scores shopping recommendations.
Check the child count separately. The repaired draft plans for three
children.

Compare the production rule against the 451 previously transcribed final
turns. Only the birthday-party case changes. The rule requires a single
repeated future-count phrasing within one sentence. The first count names
the group and the correction gives a bare count. Words between the two
must refer back to the group. Other counts, qualified replacements, and
quoted language retain their original wording.

In a replay of the original audio with SOV-Omni offline, the native
router stays compact, answers with three children, and returns the
same transcript and routing evidence as before. The routine control
`r9e6ac38fpg2napu` returns the same reply. The redesign and shipping
case `v1a23jr6tw8ybjny` requires SOV-Omni in both runs and reports that
the fallback server is unavailable.

#### Compare quantity repairs and unit conversion

Replay three previously scored conversations. Use the saved Parakeet
transcripts for Gemma and the original recordings for SOV-Omni. Keep
the prior assistant replies in every request. Use temperature zero and
a 512-token reply limit.

1. In `5zj7u4swkdjqy9rc`, replace the superseded plantain and chair counts
   with their final spoken values. Keep the drink reduction as spoken.
2. In `6vllbrk56hpgd61q`, apply the correction from 28 to 21 days to the
   earlier travel plan. Keep the later August plan at 28 days.
3. In `v1a23jr6tw8ybjny`, apply the two-day plate delay and remove the
   false start before the shipping duration. Keep napkin redesign and
   shipping as separate stages.

Compare the original compact reply with a reply after those manual edits.
For a third compact reply, append an instruction to attach each quantity
to its item or stage, convert to the unit of the update before applying
it, and add durations only when the requested answer needs a total.

| Reply input | Full passes | Rubric items |
| --- | ---: | ---: |
| Original Parakeet text | 1/3 | 14/16 |
| Parakeet text with reviewed count edits | 1/3 | 14/16 |
| Reviewed edits and unit instructions | 1/3 | 14/16 |
| Original audio, always SOV-Omni | 1/3 | 13/16 |

In the barbecue order, every compact reply kept the corrected food and
chair counts. SOV-Omni calculated 118 bottles of beer from the carton
size and the reduction. The compact replies kept 10 cartons of 12.
The compact replies gave nine days for the napkins, and SOV-Omni gave 11.
None of the replies explicitly said all three Alaska travelers would fly
together.

In a separate prototype, ask Gemma for exact user quotes that identify
the order, the package size, and the reduction. Check the quotes against
their cited turns and require one matching item and consistent units.
Compute the quantity in code. This yields `10 × 12 − 2 = 118` bottles,
or nine full cartons and 10 loose bottles. Gemma found no package
conversion in the other two conversations. The quote check also rejected
an invented reduction and an order with a second matching beer.

Giving Gemma the calculated total in its prompt produced a reply that
listed 10 cartons totaling 118 bottles. Asking it to copy the complete
calculated line produced 96 bottles instead. A separate prototype
replaced one uniquely identified list row in the saved compact reply
with the calculated quantity. The revised reply met all nine order
criteria. The replacement requires its own list row and a unique item
mention. This result covers one previously scored order.

### Give SOV-Omni the transcript alongside the audio

Replay four prior fallback misses, two prior fallback passes, and two
recordings where the rubric asks about a background sound. Use the same
SOV-Omni Mixed server for both replies. Keep every original recording and
prior assistant reply. For the candidate, add the saved Parakeet transcript
as text in each audio message and tell the model to prefer the recording
when the two disagree. Keep temperature zero and the 512-token reply
limit. One reviewer grades the paired replies with the method hidden.

| Fallback input | Full passes | Rubric items | Median reply time |
| --- | ---: | ---: | ---: |
| Audio | 2/8 | 22/35 | 13.84 s |
| Audio and Parakeet text | 4/8 | 27/35 | 15.72 s |

The transcript helped preserve a corrected guest name and the new delivery
date for the napkins. Both inputs missed the microwave sound and kitchen
timer. The SOV-Omni server peaked at 34.91 GiB while serving both inputs,
with one active request, a 32,768-token context, and a 512 MiB MLX
freed-buffer cache. This development comparison measures SOV-Omni reply
quality on selected, previously scored conversations.

Repeat the comparison on four prior misses and four prior passes from
the 60- and 80-conversation runs. These eight spoken edits share neither
conversation IDs nor recording hashes with the first panel.

| Fallback input | Full passes | Rubric items | Median reply time |
| --- | ---: | ---: | ---: |
| Audio | 4/8 | 51/59 | 11.55 s |
| Audio and Parakeet text | 4/8 | 52/59 | 13.11 s |

The transcript helped recover the corrected ground-beef percentage. It
also changed a correct sunroof request to a moonroof. The server peaked
at 35.16 GiB across both inputs. The candidate stays in development.

#### Leave the latest turn as audio

Replay six of the earlier edits and both background-sound cases. Compare
the baseline with two candidates. Add the same instructions about
imperfect transcripts, using the original audio to resolve disagreements,
and applying the latest correction to both candidates. One uses audio
alone. The other includes the saved Parakeet text for all earlier user
turns. All three keep the original recordings and assistant replies. The
final user message contains audio alone in all three runs.

Use `v1a23jr6tw8ybjny` and `ifm017r8prxig8fs` from the 97-case run,
`vrctaoakebyt0zol` and `28l3snr83qem5mh3` from the 80-case run,
`3510r1orof2yw8r0` and `cc6w2o9kc474j18b` from the reserve run, and
`lqhogcl06p0yh59p` and `zih29uoz7jr2eku1` from the first native holdout.

| Fallback input | Full passes | Rubric items | Median reply time |
| --- | ---: | ---: | ---: |
| Audio, baseline prompt | 1/8 | 26/36 | 13.27 s |
| Audio, correction prompt | 3/8 | 28/36 | 12.58 s |
| Audio and earlier transcripts, correction prompt | 3/8 | 27/36 | 12.81 s |

Both candidates recovered the nine-day napkin estimate and the corrected
ground-beef percentage. All three returned sunroof and missed both sound
cues. The earlier transcripts lost the requested theater arrival time.
The shared SOV-Omni process peaked at 34.98 GiB. The selected cases came
from the two previous comparisons.

#### Compare a shorter correction prompt

Select four prior fallback misses and four prior full passes from the
97-case run. Limit the sample to spoken or stacked corrections with at
most 220 seconds of recorded audio. Exclude the conversation IDs and
recording hashes from the previous transcript and sound comparisons.
Within each group, sort by the SHA-256 of
`sov-plain-correction-v1:select:<case-id>` and take the first four.

Generate both replies using identical audio and conversation history.
The candidate adds the instruction from `fallbackCorrectionInstruction`
in the router policy. The baseline uses the generic reply instruction.

| Fallback input | Full passes | Rubric items | Median reply time |
| --- | ---: | ---: | ---: |
| Audio, baseline prompt | 4/8 | 36/44 | 15.12 s |
| Audio, shorter correction prompt | 4/8 | 38/44 | 14.85 s |

The candidate preserved all four full passes and restored the correct
guest count in one recap. It restored two durations in a schedule but
omitted the interview duration. The shared process peaked at 35.05 GiB.
The router uses this prompt for conversational fallback after spoken or
stacked corrections. The independent SOV-Omni baseline uses the generic
prompt. This comparison used previously scored recordings.

A separate context-limit check used a synthesized request that changed
apples to pears and asked for one word. The generic request used 80 prompt
tokens. The correction instruction raised that to 103. With the server
limit set to 88, only the generic request fit. The router can retry with
the generic instruction after a generation error or an incomplete reply.
The native command returned `Pears` at that limit with the retry.

#### Retain names from earlier dialogue

Replay eight previously scored corrections with the production correction
prompt. Keep every original user recording and assistant reply in both
requests. Use temperature zero and a 512-token reply limit. For the paired
reply, append this instruction to the production prompt.

> When a person, product, title, or place mentioned in the audio matches
> an earlier mention, keep its established spelling. Use the replacement
> if the speaker corrects the name.

Use
`qgfhsipq20m9j758`, `nmyyao7d39uznc77`, `ojktinjz0blnmz1q`,
`lb6l43d346z91mvc`, `ifm017r8prxig8fs`, `d7utdas75b5lqor5`,
`w5ur5mi7fzxumj05`, and `y3yx8kyf681sprpw` from the 97-case run.

Both prompts passed 4 of 8 conversations and met 41 of 48 rubric items.
The added instruction recovered the game title “Panda Royale” and
dropped the detail that Sam was bringing all the desserts. It also
restored the interview's half-hour duration and omitted the one-hour
document review duration. The median reply time was 15.04 seconds for
the production prompt and 15.20 seconds with the spelling instruction.

### Give SOV-Omni timestamped sound cues

Run Apple's Sound Analysis version 1 on the 30 archived clips from four
sound-identification conversations and two unrelated controls. Keep at
most two distinct labels per conversation with confidence of at least
0.90. Filter out speech, whispering, silence, breathing, and sighs. In
the candidate, add each label with its time in the matching audio turn.
Ask SOV-Omni to treat classifier labels as uncertain and use them when
they affect the final request. Keep each original recording and prior
assistant response in both inputs.

Use sound cases `q1hwrdvtwyqnonf5`, `lqhogcl06p0yh59p`,
`zih29uoz7jr2eku1`, and `os85x0hx4o0ihghr`, and controls
`ron570csvfkjsw3h` and `z27ppq6l3tlf4oo3` from the first native holdout.
Put the label and time in a text part alongside that turn's `audio_url`.

| Fallback input | Full passes | Rubric items | Median reply time |
| --- | ---: | ---: | ---: |
| Audio | 2/6 | 3/10 | 13.07 s |
| Audio and sound cues | 3/6 | 5/10 | 12.29 s |

The microwave cue recovered both rubric items for that conversation.
The classifier also labeled a smoke detector and an electric shaver,
which SOV-Omni omitted from its replies. It labeled the timer recording
as a telephone ring, and both replies missed the timer. Both unrelated
controls passed with both inputs. Reply times exclude classification.
The shared server peaked at 34.71 GiB. This comparison uses known cases.

### Verify conflicting evidence and fallback errors

A local CLI check with scripted model replies reproduced two edge cases
in the measured executable. A detector verdict cited edits from turns one
and two. The router reviewed only the earlier edit and kept the request
compact. In a separate request, a seven-word rule triggered a rewrite
after the user asked for eight words.

The updated router sends both original audio turns and the intervening
assistant reply to SOV-Omni for the first case. It keeps the eight-word
reply compact in the second case with SOV-Omni offline. When a sound
request needs SOV-Omni, the command reports an unavailable server, an
empty reply, or a reply cut short by the token limit as an error. These
checks used scripted replies and did not measure model quality.

A second scripted check returned a clipped detector response that
looked like a valid edit. A complete retry kept the request compact
with SOV-Omni offline. Two clipped responses produced a fallback
error, and a clipped review could not cancel a previously verified
edit.

The router previously cited the canceled value or follow-up question
when the detector listed either one first on the same turn. It uses the
latest cited repair on the newest cited turn. If that turn contains
no cited repair marker, it uses the latest cited passage on that turn.
Three scripted verdicts that listed the same passages in different orders
all cited the repair and forwarded the source audio to SOV-Omni.

The router also sent “did you hear about” directly to SOV-Omni. After
the sound-cue fix, four scripted phrases, including “hear about” and
“hear me out,” went through the compact detector. Four requests that
asked the assistant to listen still forwarded the original audio.
Repeat two phrases of each kind using the Samantha and Daniel voices.
All four figurative requests completed on the compact server with
SOV-Omni offline. All four listening requests forwarded the source
recording to a scripted fallback. The sound-cue decision was identical
before and after the fix on 431 archived final transcripts.

### Route requests to identify earlier sounds

Replay the archived toaster (`29pt08qoenwb88ar`), beep
(`1cz9sxqp26vfdlty`), and song (`ys1s9eya1foqx6m5`) conversations.
The previous router answered all three from the transcript. The new
rule looks for a direct identification question about an earlier sound,
a specific beep or chime, or a song the speaker says they played. A
question that shifts to an unrelated task goes through the normal
detector. Comparing the preflight output across all 451 archived final
transcripts changed the decision on these three conversations.

With SOV-Omni offline, each identification request reports
`SOV fallback required (explicit_audio_cue)`. The control request asks
how long to let something rest and how to open it safely. It completes
on the compact path. A scripted endpoint check confirms the CLI sends
all 15 original audio URLs and 12 prior assistant replies across the
three requests. Each request uses one fallback call and zero compact
chat calls.

With SOV-Omni online, the toaster reply changes from “Laundry” on the
compact path to the correct “Toast.” SOV-Omni mishears “beep” as
“beat” and fails to identify the song. The three previously seen cases
score one rubric item with SOV-Omni and zero in this compact replay.
The control has an identical transcript and reply in both runs.

| Recording question | Previous compact time | Updated routed time |
| --- | ---: | ---: |
| Toaster | 7.71 s | 6.91 s |
| Beep | 7.79 s | 9.87 s |
| Song | 11.45 s | 14.24 s |

Each time covers one recorded request from transcription through reply.
This replay measures three known cases and a control.

In a paired SOV-Omni replay, add only the final Parakeet transcript
alongside the final recording. Ask the model to use the transcript to
understand the question and use the original audio to identify the
sound. Both variants pass one of the three rubric items. The transcript
helps the model parse “beep,” but it calls the sound a confirmation tone
and misses its source. It identifies the song as Bach instead of
Beethoven. The router keeps the audio-only fallback request.

### Route direct questions about vocal delivery

Compare the preflight decisions on all 451 archived final transcripts.
The new pattern changes only `g1j1xc59kfo13olr`, which asks whether the
speaker sounded nervous or confident earlier in the conversation. It
also recognizes an explicit question about which word was said louder.
The Swift and Python regression checks cover those requests, questions
about the tone of a written draft, and an unqualified question about
which day was emphasized.

Replay five original conversations before and after the change. With
SOV-Omni offline, the vocal-delivery case moves from two compact chat
requests to `SOV fallback required (explicit_audio_cue)` with zero
compact chat requests. Both text controls produce identical compact
transcripts and answers. The original toaster and beep controls also
report the audio-required error with SOV-Omni offline.

With SOV-Omni online, the vocal-delivery case sends its five original
recordings and four earlier assistant replies in order. The compact
server makes no chat request. Both the old compact answer and the new
SOV-Omni answer pass the nervous-or-confident criterion. The new route
gives SOV-Omni the recording needed to judge the speaker's delivery.
Across all three online requests, the loopback trace confirms one
fallback request per conversation, with 14 original audio URLs and 11
earlier assistant replies in order. SOV-Omni identifies the toaster and
still interprets the beep question as asking about a beat.

### Match a repeated sound to an earlier user turn

For all 42 archived audio-cue conversations, compare 0.8-second windows
from the final recording with the previous recordings. Average each
group of four samples to work at 4 kHz, then compare centered waveforms
using normalized correlation. Start a window every 0.2 seconds and
skip quiet windows. Two cases reach a correlation of at least 0.95.

For both cases, send the original recordings and prior replies to
SOV-Omni. Compare three variants. The first uses the standard prompt.
The second adds the turn number and timestamps of the matching
waveforms. The third also puts the Parakeet transcript alongside the
matching earlier recording. Each variant keeps the same audio and
assistant history.

| Fallback input | Full passes | Rubric items |
| --- | ---: | ---: |
| Original audio | 0/2 | 0/2 |
| Audio and matching timestamps | 0/2 | 0/2 |
| Audio, timestamps, and matched turn transcript | 1/2 | 1/2 |

In `ssm8bgzux5644vmo`, the match links about 2.44 seconds in the first
turn to 2.40 seconds in the final turn, with a correlation of 0.984.
The final question asks what the sound was for. With the earlier
transcript, SOV-Omni recovers the reminder about Jim's Friday birthday.
The standard reply and the timestamps-only reply discuss an anniversary
gift. With the other repeat, the hints led to recording advice and
the model missed the request about breathing after activity. A waveform
match locates a repeated event. The event's meaning and relevance
still depend on the conversation. Keep this experiment in development.

### Profile the native router

Profile end-to-end latency separately from the quality run. Use freshly
started compact and SOV-Omni servers in separate processes and leave
other requests idle during profiling. The profiler verifies the prepared
recordings and discovers the process ID and start time through each
endpoint. Use `--profile-pids` to assert the IDs if you already have
them. A process replacement or runtime settings change invalidates the
profile.

The profiler warms up on the first conversation, alternates which path
runs first, and records each server's lifetime peak physical footprint.
The report pairs each memory sample with its server endpoint and process.
Pass `--release-transcription` to test the compact router with Parakeet
released after the final transcription. The harness records this option in
both profile and quality run settings.

```bash
python3 scripts/validation/qualify-audio-multichallenge.py profile .build/audio-multichallenge \
  --policy corrections --router-binary .build/audiomc-final/runner/mere.run \
  --profile-id efjmpf2lrbm36etf --profile-id rdxessnls1o73dxy \
  --profile-id h73egri2foomrpb6 --profile-id 7hibmngq3j2no9op \
  --profile-id baat8vnp4ftmlq1i --timeout 300
```

The profiler ran each path twice per conversation after warmup on a 128 GiB
Apple Silicon Mac. Each value is the median time to receive a full reply.

| Conversation | Recorded audio | Selected path | Router | Always SOV-Omni |
| --- | ---: | --- | ---: | ---: |
| `efjmpf2lrbm36etf` | 178 s | Compact | 15.3 s | 23.8 s |
| `rdxessnls1o73dxy` | 77 s | Compact | 9.7 s | 12.1 s |
| `h73egri2foomrpb6` | 103 s | SOV-Omni, contributing interruption | 27.3 s | 21.6 s |
| `7hibmngq3j2no9op` | 117 s | SOV-Omni, spoken correction | 22.6 s | 17.7 s |
| `baat8vnp4ftmlq1i` | 75 s | SOV-Omni, explicit audio cue | 19.4 s | 17.2 s |

The processes reached peak physical footprints of 18.3 GiB for the compact
server and 40.0 GiB for the SOV-Omni server. Over the longer quality runs,
the same models reached lifetime peaks of 36.3 GiB and 102.9 GiB under
concurrent benchmark requests. The 8.00 GB compact figure measures weight
storage. The profile covers five conversations and uses both servers.

The 80-conversation version used the same five profile recordings and
measurement order. Its two compact replies took 15.1 and 10.4 seconds,
compared with 24.3 and 12.4 seconds for direct SOV-Omni. The three
escalations took 27.4, 22.6, and 19.5 seconds, compared with 21.6, 17.6,
and 17.0 seconds for direct SOV-Omni. The compact and SOV-Omni servers
peaked at 18.6 and 40.0 GiB during that profile. In the longer quality
run with concurrent requests, their peaks were 55.1 and 102.6 GiB.

The 97-conversation version repeated the same five profiles on fresh
servers. Use the command above with the frozen
`.build/audiomc-remaining/runner/mere.run` executable and a fresh profile
directory containing links to the original `fixtures.json` and `clips`.

| Conversation | Selected path | Router | Always SOV-Omni |
| --- | --- | ---: | ---: |
| `efjmpf2lrbm36etf` | Compact | 21.6 s | 25.6 s |
| `rdxessnls1o73dxy` | Compact | 13.4 s | 12.8 s |
| `h73egri2foomrpb6` | SOV-Omni, contributing interruption | 27.4 s | 21.6 s |
| `7hibmngq3j2no9op` | SOV-Omni, spoken correction | 22.5 s | 17.4 s |
| `baat8vnp4ftmlq1i` | SOV-Omni, explicit audio cue | 19.0 s | 17.3 s |

Peak physical footprint was 18.1 GiB for the compact server and
40.0 GiB for SOV-Omni. Checkpoint storage for the compact path was
8.00 GB. Both servers were loaded on the same 128 GiB Mac.

#### Profile the compact path on an 8 GiB Mac

Run `mere.run api serve --preflight --json` with the exact server options
you intend to profile. The current Gemma 4 12B 4-bit API path uses the
standard admission class, which requires 16 GiB of reclaimable memory.
Machine admission blocks startup with the current configuration on an
8 GiB Mac. The lab measurements below track serving memory on a host that
clears that check.

For a configuration that passes preflight, start a fresh compact server
on the Mac under test and leave the fallback endpoint offline. Use the
same three archived conversations as the long-speech workload and a
single active request. Use the
catalog 4-bit Gemma weights and the same Parakeet checkpoint for each
run. Pass `--release-transcription` to verify that the server releases
Parakeet after each conversation's final transcription.

```bash
python3 scripts/validation/qualify-audio-multichallenge.py profile .build/voice-memory \
  --policy corrections --router-binary .build/release/mere.run \
  --profile-compact-only --release-transcription --profile-repeats 1 \
  --profile-id 54c5knij20cu8mm2 --profile-id cs2jsqtv7kv1jn4l \
  --profile-id y6jqr3jgkfw972gc
```

The profiler writes `profile-compact.json` with the host's installed
memory and hardware model, host virtual memory counters around the
workload, and the compact server's lifetime physical footprint. The
report identifies both checkpoints by their file digests and records
Gemma’s effective input and output token limits so you can pair the
profile with the quality run. It records the router client's peak
physical footprint for warmup and every measured conversation. Each
measured row also records server memory after the route and elapsed
time from command start through the completed reply. Use the transcript
and reply digests to check output equality across devices. A request that requires fallback,
uses a different checkpoint, or leaves Parakeet resident when release
was requested stops the profile. Run the two-server comparison on a
machine that can serve SOV-Omni to measure the quality and latency of
that path.

To check the 8 GiB device result alongside the quality thresholds, start a
fresh compact server on an 8 GiB Mac with SOV-Omni offline. Profile the
prepared directory from the quality run, using the same router, checkpoints,
and options. Set `--profile-id` to the compact conversations in your declared
workload. Pass the resulting `profile-compact.json` to `qualify` with
`--compact-device-profile`.

Qualification checks the physical Mac model, installed memory, and agreement
with the quality run during warmup and each measured route. It checks the
compact path's peak footprint by adding the server's lifetime peak, including
Parakeet, to the largest router client peak. The sum is a conservative upper bound
because the two peaks can occur at different times. The report also
includes workload IDs, median and p95 end-to-end latency, and the IDs
of any replies or transcripts that differ from the quality run.

The profiler completed all three routes on the 128 GiB M5 Max.
The transcript and reply digests match the archived reference on
all three. The server peaked at 8.12 GiB and the median measured
route took 41.35 seconds. The host's swap-out counter stayed constant
during this replay. Physical 8 GiB hardware still needs a run.

#### Verify the processes in the profile

Start the compact and SOV-Omni Mixed servers on ports 19070 and 19071
with the same API key. Use catalog Parakeet and Gemma 4 12B 4-bit for
the compact path. Give both servers a 32,768-token context limit, one
active request, and a 512 MiB MLX freed-buffer cache. Pass those endpoints
to the profiler with `--small-endpoint` and `--sov-endpoint`. Use
`--profile-repeats 1` for the two archived conversations. Supplying the
process IDs in reverse order stops the profiler before warmup and
preserves an existing report. Omitting them identifies both processes
through their endpoints.

| Conversation | Selected path | Router | Always SOV-Omni |
| --- | --- | ---: | ---: |
| `m0ka7fxpypas3szk` | Compact | 12.65 s | 14.94 s |
| `qgfhsipq20m9j758` | SOV-Omni, stacked corrections | 20.64 s | 17.05 s |

Each value covers one measured request after warmup. The two verified
processes reached lifetime peak physical footprints of 14.20 GiB for
compact and 34.73 GiB for SOV-Omni.

### Measure the compact server with a 4-bit attention cache

A development profile repeated six previously scored conversations on a
128 GiB M5 Max. Each run started a fresh compact server with a 32,768-token
context limit and one active request. It sent a 9-second recording and a
62-second recording to Parakeet before running the same conversations.
SOV-Omni was offline throughout the profile.

The candidate used `--kv-bits 4 --kv-quant-scheme uniform --quantized-kv-start 0`.
After three complete replies, the fourth conversation reported
`compact_reply_unavailable` with a 90-second per-request limit. The table
uses end-to-end times from the three conversations all runs completed.
Peak physical footprint covers each entire run, including the failed
request. Both default runs completed all six conversations.

| Run | Complete replies | Matched median latency | Peak physical footprint |
| --- | ---: | ---: | ---: |
| Default before | 6 | 13.2 s | 16.3 GiB |
| Uniform 4-bit KV | 3 | 87.2 s | 23.7 GiB |
| Default after | 6 | 11.8 s | 16.4 GiB |

The three matched conversations all stayed compact and produced the same
transcripts. Each default run generated identical replies for the three.
The 4-bit cache changed all three replies. The study uses previously
scored recordings and does not measure holdout quality.

On the first default run, the process peaked at 3.7 GiB after the two
transcription probes and at 13.9 GiB after the first routed reply. The
BF16 attention-cache payload for a single 32,768-token request is
approximately 0.81 GiB before allocator overhead, based on the model
configuration and its 1,024-token sliding window. The uniform-quantized
implementation reconstructs and repacks the sliding cache as it appends
tokens. The router keeps the default serving configuration.

### Limit the freed-buffer cache

Repeat the six conversations and two transcription probes from the
attention-cache profile. Use a fresh compact server for each run on the
128 GiB M5 Max, with a 32,768-token context, one active request, and
prefix reuse disabled. Keep SOV-Omni offline. The candidate limits MLX's
cache of freed buffers to 512 MiB. The two controls use MLX's default.
Sample the process's lifetime peak physical footprint once a second.

| Server setting | Complete replies | Median end-to-end time | Peak physical footprint |
| --- | ---: | ---: | ---: |
| Default before | 6/6 | 12.3 s | 16.28 GiB |
| 512 MiB freed-buffer cache | 6/6 | 12.4 s | 13.62 GiB |
| Default after | 6/6 | 12.7 s | 16.25 GiB |

All 18 requests used the compact route. For every recording, the
transcript, routing decision, and reply matched across all three runs.
The cache limit reduced the peak by about 16% against both controls.
The local BF16 Parakeet and 4-bit Gemma checkpoints occupy 7.45 GiB on disk.

Separate synthetic retrieval probes used the Messages API with Gemma
alone. Both settings returned all three codes exactly at 16,004 and
31,253 input tokens. Peak footprint for the longer probe was 47.6 GiB
with the default cache and 13.0 GiB with the 512 MiB cache. The requests
took 67.0 and 65.7 seconds, respectively. These measurements use a
single active request on the same 128 GiB Mac.

To use the measured cache limit on the compact server, add
`--mlx-buffer-cache-mib 512` to `mere.run api serve`. Repeating the six
recordings with that option reproduced the exact transcript, route,
and reply for each case. The server peaked at 13.55 GiB, and the median
end-to-end time was 12.0 seconds.

### Compare the compact server with its buffer cache disabled

Repeat the same six known conversations and the two transcription probes
with catalog Parakeet and Gemma 4 12B 4-bit. Use fresh sequential
servers with `--mlx-buffer-cache-mib 512`, `0`, then `512`. Keep one
active request and a 32,768-token context, disable Gemma prefix reuse,
and leave SOV-Omni offline. Record the total time measured by the
router caller and the peak process footprint for each run.

The compact catalog weights occupy 9.25 GB on disk. Casting Parakeet
to BF16 gives about 7.45 GiB of model tensors. At the full configured
context, the BF16 attention cache adds about 0.81 GiB of tensor payload.
Those quantities total about 8.26 GiB before temporary buffers and
process overhead.

| Freed-buffer cache limit | Complete replies | Median end-to-end time | Peak physical footprint |
| --- | ---: | ---: | ---: |
| 512 MiB, before | 6/6 | 12.49 s | 13.63 GiB |
| Disabled | 6/6 | 12.99 s | 12.94 GiB |
| 512 MiB, after | 6/6 | 12.81 s | 13.60 GiB |

All 18 requests stayed compact. Each transcript, route, and reply
matched across the three runs. Disabling the cache reduced peak
footprint by 0.66 to 0.69 GiB and added 0.18 to 0.50 seconds to the
median request. The documented server command uses 512 MiB.

Check long-context retrieval with Gemma through the Messages API.
Start a fresh server for each setting and test 31,253 input tokens.
The server with the cache disabled first tests 16,004 input tokens.
Each request returns the three exact codes in order. At 31,253 tokens,
the 512 MiB server peaks at 13.07 GiB and takes 75.85 seconds. The
server with the cache disabled peaks at 12.65 GiB and takes 75.16
seconds. Each result comes from one synthetic retrieval request.

### Measure Gemma's fused projection storage

Replay the same six recorded conversations on the 128 GiB M5 Max with
Parakeet resident, SOV-Omni offline, one active request, disabled prefix
reuse, a 512 MiB freed-buffer cache, and a 32,768-token context limit.
Start a fresh server for each run. Change only `MERERUN_GEMMA4_FUSED_PROJ`,
which controls whether Gemma retains joined copies of its packed projections.
Grade distinct replies with the serving settings hidden.

| Fused projections | Peak physical footprint | Median end-to-end time | Full passes | Rubric items |
| --- | ---: | ---: | ---: | ---: |
| On, before | 13.55 GiB | 11.99 s | 5/6 | 13/14 |
| Off | 9.87 GiB | 11.28 s | 3/6 | 8/14 |
| On, after | 13.62 GiB | 12.63 s | 5/6 | 13/14 |

All 18 requests stayed compact with identical transcripts and routing
decisions. Both controls returned the same six answers. Disabling fusion
changed five answers. One omitted the requested keynote analysis and
another offered general lunch suggestions instead of specific venues.
Keep the current serving default.

In a separate MLX component probe, join the packed feed-forward gate and
up weights, scales, and biases for layers 0, 23, and 47 of the same
checkpoint. Use row views of that joined storage for the separate
projections. Compare the original and shared-storage gate, up, and fused
outputs for 1, 16, and 512 BF16 input rows. The row views allocated no new
GPU storage, and all 27 comparisons were bit-exact. Dropping the original
buffers released about 63.31 MiB per tested layer, including allocator
padding. The probe covers three layers.

#### Share the fused projection weights

Repeat the six recorded conversations with fusion enabled in all three
runs. Start a fresh compact server each time. Use a 512 MiB freed-buffer
cache, a 32,768-token context limit, one active request, and disabled
prefix reuse. Keep Parakeet resident and SOV-Omni offline. Set
`MERERUN_GEMMA4_SHARED_PROJECTION_STORAGE=1` only for the middle run.
The managed Gemma 4 12B 4-bit checkpoint uses views of the joined weights
for the individual projections and continues to use fused matmuls.

| Shared storage | Peak physical footprint | Median end-to-end time |
| --- | ---: | ---: |
| Off, before | 13.56 GiB | 12.36 s |
| On | 9.84 GiB | 12.45 s |
| Off, after | 13.61 GiB | 12.17 s |

All six transcripts, routing decisions, and replies matched exactly
across the three runs. Each server loaded Parakeet once and kept it
resident through the final request. The shared weights saved about
3.7 GiB. The measurement is for one active request on the 128 GiB
M5 Max and remains above the 8 GiB target. The setting is opt-in.

Run a separate retrieval check at 16,004 and 31,253 input tokens through
the Messages API. Load Parakeet before the first request and keep the
same cache, context, and concurrency settings. Both servers returned
the same three exact codes at both lengths.

| Input tokens | Peak with separate storage | Peak with shared storage | Time with separate storage | Time with shared storage |
| ---: | ---: | ---: | ---: | ---: |
| 16,004 | 13.64 GiB | 9.86 GiB | 31.15 s | 31.02 s |
| 31,253 | 14.33 GiB | 10.54 GiB | 63.63 s | 63.64 s |

Each server processed the two synthetic requests in order. Peak memory
is the process lifetime maximum through the end of each request.

#### Isolate the peak during transcription and routing

With shared projection storage enabled, start three fresh compact
servers in order with freed-buffer cache limits of 512 MiB, 0 MiB, and
512 MiB. Keep one active request, the 32,768-token context limit, and
resident catalog Parakeet. Leave prefix reuse disabled and SOV-Omni
offline. Warm both models, transcribe the 62.165-second recording from
`t5ydukbsh9lajwkq` in isolation, and replay the two recorded
conversations below. Sample the process footprint about eight times
per second and record the lifetime peak after each phase.

| Freed-buffer cache limit | Peak after the isolated transcription | Isolated transcription time | `nzsakwf5w9ca61ra` end to end | `t5ydukbsh9lajwkq` end to end | Overall peak |
| --- | ---: | ---: | ---: | ---: | ---: |
| 512 MiB, before | 9.88 GiB | 1.42 s | 7.79 s | 27.82 s | 9.91 GiB |
| Disabled | 8.45 GiB | 1.70 s | 8.09 s | 29.57 s | 9.18 GiB |
| 512 MiB, after | 9.83 GiB | 1.45 s | 7.85 s | 29.39 s | 9.83 GiB |

All probe transcripts, route decisions, and final replies matched. With
the cache disabled, the highest sample fell within the router's Gemma
detection stage, based on the recorded transcription and detection
durations. This two-conversation replay measures the effect of the
allocator setting on both models.

Repeat the isolated recording and two routed conversations with 512 MiB
in all three runs. Set `MERERUN_PARAKEET_ENCODER_EVALUATION_INTERVAL=4`
for the middle run to finish the subsampling convolution before the
attention stack and evaluate each group of four encoder layers. The
encoder continues to see the entire recording at each layer.

| Parakeet evaluation | Peak after the isolated transcription | Isolated transcription time | First route | Second route | Overall peak |
| --- | ---: | ---: | ---: | ---: | ---: |
| Default, before | 9.90 GiB | 1.43 s | 7.89 s | 27.90 s | 9.90 GiB |
| Groups of four layers | 9.02 GiB | 1.49 s | 7.97 s | 28.41 s | 9.57 GiB |
| Default, after | 9.81 GiB | 1.45 s | 7.85 s | 28.62 s | 9.84 GiB |

All three runs produced identical probe transcripts, route decisions,
and replies. The encoder setting is opt-in.

#### Replay with locally quantized Parakeet

Build a 6-bit affine Parakeet checkpoint from the same source weights.
Quantize the 221 linear and embedding modules with groups of 64 and
store the remaining floating-point tensors as BF16. Keep the cache
disabled and use the default Parakeet evaluation schedule. The Gemma
checkpoint, original recordings, and router policy are the same.

On Apple Silicon, use Python 3.11 or later with `mlx==0.32.5` to build
the checkpoint in a separate model root. The converter checks the source
weight digest and prints the digests of the files it writes.

```bash
hf download mlx-community/parakeet-tdt-0.6b-v3 \
  config.json model.safetensors tokenizer.model tokenizer.vocab vocab.txt \
  --revision ed2b7e8c15f9aaa0b5772e2efb986255eaef7e15 \
  --local-dir .build/voice-parakeet-stock
python3 scripts/model-conversion/quantize_parakeet_q6.py \
  .build/voice-parakeet-stock .build/voice-q6-models/speech-asr-parakeet
```

Use `.build/voice-q6-models` as `--models-root` for the compact server
and pass the existing Gemma checkpoint directory to `--model`. The
build with MLX 0.32.5 matches the measured checkpoint's 1,139 tensor
names, shapes, data types, and contents. The safetensors file has a
different digest because the tensor entries are serialized in a
different order.

| Parakeet weights | Peak after isolated transcription | First route | Second route | Overall peak |
| --- | ---: | ---: | ---: | ---: |
| Catalog weights, cast to BF16 | 8.45 GiB | 8.09 s | 29.57 s | 9.18 GiB |
| 6-bit affine | 8.38 GiB | 7.62 s | 28.20 s | 8.64 GiB |

Eight clips contain 784 normalized reference words. The baseline had 70
word errors and the 6-bit run had 68. Three transcripts matched exactly.
Both conversations stayed compact and both replies changed. With model
labels hidden, both settings passed one of two conversations and three
of four rubric items. The 6-bit answer also retained the stated party
count of five, which both transcripts recognized. This comparison uses one
6-bit run on previously scored recordings.

Repeat the 6-bit run with the Parakeet encoder evaluated in groups of
four, with both models loaded and the freed-buffer cache disabled. Use
the same 32,768-token context, one active request, and no prefix reuse.

| 6-bit Parakeet evaluation | Peak after isolated transcription | Isolated transcription time | First route | Second route | Overall peak |
| --- | ---: | ---: | ---: | ---: | ---: |
| Default | 8.38 GiB | 1.59 s | 7.62 s | 28.20 s | 8.64 GiB |
| Groups of four layers | 7.86 GiB | 1.54 s | 7.86 s | 28.37 s | 8.58 GiB |

All 10 transcription probes, both route decisions, and both final
replies matched the default 6-bit run. Both requests stayed compact
with SOV-Omni offline. The highest memory sample fell during Gemma's
correction check on the longer conversation. The process lifetime peak
includes both models and remains above 8 GiB on the 128 GiB M5 Max.

Repeat the grouped 6-bit run with a one-second Parakeet idle timeout.
Use a fresh server for each run and restore the usual 300-second timeout
for the final control.

| Parakeet idle timeout | First route | Second route | Footprint after second route | Overall peak |
| --- | ---: | ---: | ---: | ---: |
| 300 s, before | 7.86 s | 28.37 s | 7.30 GiB | 8.58 GiB |
| 1 s | 8.24 s | 29.17 s | 6.74 GiB | 8.22 GiB |
| 300 s, after | 7.77 s | 28.62 s | 7.28 GiB | 8.56 GiB |

All probe transcripts, routed transcripts, and route decisions matched.
The control runs produced identical replies, and both replies changed
with the one-second timeout. The lunch reply suggested neighborhoods
and venues by type. Both controls named specific restaurants. The shorter
timeout remains experimental. This replay measures the server footprint
for two conversations on the M5 Max.

#### Wait for Parakeet to unload before Gemma starts

Use the same two conversations, grouped 6-bit Parakeet, Gemma 4 12B
Q4, and a one-second Parakeet idle timeout in all three arms. Leave
SOV-Omni offline. Use one active request, a 32,768-token context limit,
no prefix reuse, and a disabled freed-buffer cache. The test relay
forwards each request unchanged. In the middle arm it waits until
`/runtime/status` confirms that Parakeet has unloaded before sending
the first chat request.

| Start of the first Gemma request | First route | Second route | Server process peak |
| --- | ---: | ---: | ---: |
| Immediately, before | 8.02 s | 29.75 s | 8.16 GiB |
| After Parakeet unloads | 8.87 s | 30.13 s | 7.98 GiB |
| Immediately, after | 7.75 s | 28.79 s | 8.17 GiB |

The two waits took 1.03 and 1.05 seconds. Both routes stayed compact,
and all probe results, routed transcripts, and replies matched the
two controls and the earlier 300-second control. The peak is for the
native serving process on the 128 GiB M5 Max and covers the probes and
both routes. This development test uses a local relay and two known
conversations.

#### Release Parakeet directly from the compact server

Repeat the workload with the same models and server settings and the
usual 300-second Parakeet idle timeout. Start a fresh server in each arm.
Of the recordings in the first and last conversations, transcribe the
shortest clip, ask Gemma to reply with the single word `ready`, transcribe
the longest clip, and then transcribe all eight clips in conversation order.
Run `mere.run speech route conversation.json` in the first and last arms,
and add `--release-transcription` in the middle arm. Use the following
archived conversation IDs, in order.

```text
nzsakwf5w9ca61ra q7jjkzb4bzo3mhdn z4g9azsceg7lsuf3
jkb6oobf2z2m6av2 r9e6ac38fpg2napu t5ydukbsh9lajwkq
```

Keep SOV-Omni offline. Record the compact server's lifetime peak physical
footprint and the time from each command's start until its final reply.
Query `/runtime/status` after each conversation to confirm whether the
transcription runtime stayed loaded or reported `request_completed`.

| Parakeet release | Median route time | Server process peak |
| --- | ---: | ---: |
| Default before | 12.49 s | 8.65 GiB |
| After the final recording | 12.97 s | 7.97 GiB |
| Default after | 12.25 s | 8.59 GiB |

All six routes stayed compact in all three arms. The 11 probe replies,
27 routed transcripts, six route decisions, and six final replies matched
across arms. The server released Parakeet once after each conversation in
the middle arm and reloaded it before the next conversation. The footprint
includes the probes and all six routes on the 128 GiB M5 Max. Operating
system memory and behavior on an 8 GiB Mac remain unmeasured.

#### Stress the compact server with long speech and history

Select from the 348 recorded compact routes in the 451 complete archived
conversations. Take the case with the longest single recording, the one
with the most total recorded speech, and the one with the most words
across the saved user transcripts and prior assistant replies.

| Selection | Conversation ID | User turns | Longest recording | Total recording time | Dialogue words |
| --- | --- | ---: | ---: | ---: | ---: |
| Longest single recording | `cs2jsqtv7kv1jn4l` | 5 | 162.22 s | 582.36 s | 1,900 |
| Most recorded speech | `54c5knij20cu8mm2` | 8 | 123.99 s | 655.23 s | 2,608 |
| Most dialogue words | `y6jqr3jgkfw972gc` | 7 | 146.48 s | 354.47 s | 2,742 |

Start a fresh server for each arm. Replay the three cases in table order
using the original WAVs and prior replies. Use grouped 6-bit Parakeet,
Gemma 4 Unified 12B Q4, shared projections, one active request, and a
32,768-token context. Disable the freed-buffer cache, prefix reuse, and
MTP. Run the first arm with `--release-transcription` and keep Parakeet
resident in the second. Keep SOV Mixed offline for both. Measure the
server's lifetime peak physical footprint and the command wall time.

| Parakeet between transcription and reply | Compact routes | Median command time | Server process peak |
| --- | ---: | ---: | ---: |
| Released | 3/3 | 41.66 s | 8.12 GiB |
| Resident | 3/3 | 40.98 s | 8.71 GiB |

All 20 transcriptions, three route decisions, and three final replies
matched exactly across arms. Runtime status confirmed the release after
each conversation in the first arm. In that arm, samples taken every
0.25 seconds placed the highest observed footprint during Gemma's route
detection for two conversations and during reply generation for one.
These runs include the entire pipeline on the 128 GiB M5 Max. The
longer workload exceeded 8 GiB of serving-process memory in both arms.

#### Unload Gemma between conversations

The final-recording release control keeps Gemma loaded for the next
conversation. In the experimental arm, unload idle Gemma before each
conversation with `POST /runtime/models/text-chat-gemma4-12b-4bit/unload`.
Check `/runtime/status` to confirm the unload. Transcribe all recordings
and release Parakeet after the final recording. The first chat request
loads Gemma again.

Run each arm on a fresh process with the same checkpoints and settings
as the final-recording release control. Start with `eou76nrp7b8ekrbb` as
a warmup, then replay these archived conversations in order.
`cs2jsqtv7kv1jn4l`, `vory13372pvhjt0b`, `wththwzic6olrvpf`,
`nm84f2sbef1za7o6`, `x5qkt9b1ifful6h6`, and `r9e6ac38fpg2napu`.
Selection used recording length, total recorded speech, and turn count.
The lifetime peak includes the warmup. Median end-to-end time covers
the six measured conversations, including any unload and reload time.

| Gemma during transcription | Median end-to-end time | Server process peak |
| --- | ---: | ---: |
| Kept loaded between conversations | 23.99 s | 8.10 GiB |
| Unloaded before each conversation | 26.33 s | 8.06 GiB |

All seven replies and 49 transcription results matched between arms.
Both processes reached their highest footprint by the end of the first
Gemma request in `wththwzic6olrvpf`. Peak memory fell by 41 MiB on the
128 GiB M5 Max. Memory fit on an 8 GiB Mac remains open.

#### Evaluate Gemma decoder layers during prefill

Repeat the two-conversation replay with the grouped 6-bit Parakeet
encoder, a 300-second idle timeout, and the freed-buffer cache disabled.
Keep the Gemma text prefill chunks at 512 tokens. For each candidate,
evaluate the hidden state after one or four decoder layers before
continuing to the next group. Each arm starts a fresh server and uses
the same model checkpoints and original recordings.

| Gemma text prefill evaluation | First route | Second route | Overall peak |
| --- | ---: | ---: | ---: |
| Default, before | 7.77 s | 28.53 s | 8.64 GiB |
| Groups of four layers | 7.87 s | 29.49 s | 8.72 GiB |
| Every layer | 8.07 s | 30.09 s | 8.41 GiB |
| Default, after | 7.77 s | 28.59 s | 8.57 GiB |

Both candidates matched the controls' probe outputs, route decisions,
and final replies. Evaluating every layer reduced the peak by
0.17–0.23 GiB and added about 1.5 seconds to the longer route. The
larger groups increased the peak. The runtime keeps the default
evaluation schedule.

#### Evaluate Gemma layers after releasing Parakeet

Replay the long-speech workload in case ID order on three fresh servers.
Use the rebuilt 6-bit Parakeet checkpoint and pass
`--release-transcription` in every arm. Keep the model, context limit,
request order, reply budget, and other settings identical. Enable
evaluation after every Gemma layer during cached text prefill in the
middle arm using a trial build.

| Gemma text prefill evaluation | Compact routes | Median command time | Server process peak |
| --- | ---: | ---: | ---: |
| Default, before | 3/3 | 41.12 s | 8.24 GiB |
| Every layer | 3/3 | 52.03 s | 8.17 GiB |
| Default, after | 3/3 | 44.87 s | 8.17 GiB |

All transcripts, routing decisions, and final replies matched across the
three arms and matched the earlier run using the original 6-bit
checkpoint. Evaluating every layer reduced the first conversation's peak
to 7.90 GiB. Across the workload, the peak fell during the second
conversation's transcription, with Gemma still resident. The trial
saved less than 0.003 GiB against the second control and added more than
seven seconds to median command time. Keep the existing evaluation
schedule.

On a separate server, the trial build returned all three exact reference
codes from prompts of 16,004 and 31,253 tokens. The requests took 35.98
and 73.81 seconds, and the server peaked at 8.16 and 8.88 GiB,
respectively. These prompts exercise text retrieval with Parakeet unloaded.

#### Compare Parakeet encoder grouping on a warm server

Replay the same three long conversations in case ID order on three fresh
servers with `--release-transcription`. Keep Gemma's default evaluation
schedule, the rebuilt 6-bit Parakeet checkpoint, and the other settings
from the long-speech workload. Set
`MERERUN_PARAKEET_ENCODER_EVALUATION_INTERVAL` to `4`, `1`, and `4` in
that order. Measure the entire command and the serving process peak.

| Parakeet evaluation | Compact routes | Median command time | Server process peak |
| --- | ---: | ---: | ---: |
| Groups of four, before | 3/3 | 41.27 s | 8.18 GiB |
| Every layer | 3/3 | 42.55 s | 8.15 GiB |
| Groups of four, after | 3/3 | 43.15 s | 8.22 GiB |

All 20 transcripts, three decisions, and three replies matched exactly.
The largest footprint occurred during transcription of the second
conversation in every arm. Evaluating each layer reduced the peak by
0.03 to 0.07 GiB on the M5 Max and left the workload above 8 GiB. A
preliminary control stopped before the expected transcription count.
The instrumented rerun completed all requests in each arm.

#### Evaluate isolated Parakeet one layer at a time

Use the same rebuilt 6-bit Parakeet checkpoint in each run. Transcribe
the 182-second recording `w9io0co4eb0bf7pq-3.wav` and the 162-second
recording `cs2jsqtv7kv1jn4l-3.wav` in fresh CLI processes. These recordings
set the standalone transcription peaks in the two-conversation stress
workload. Set `INTERVAL` to `4`, `1`, and `4` in that order. Use
`WAV` for the original recording and `PARAKEET` for the checkpoint
directory.

```bash
/usr/bin/time -l env MERERUN_PARAKEET_ENCODER_EVALUATION_INTERVAL="$INTERVAL" \
  mere.run speech transcribe "$WAV" --backend parakeet --provider mlx \
  --model "$PARAKEET" --max-tokens 448 --no-timestamps --quiet
```

| Layers per group | 182-second recording peak | 162-second recording peak | 182-second recording time | 162-second recording time |
| --- | ---: | ---: | ---: | ---: |
| Four, before | 4.22 GiB | 3.69 GiB | 4.86 s | 4.78 s |
| One | 2.29 GiB | 2.10 GiB | 4.84 s | 4.75 s |
| Four, after | 4.22 GiB | 3.69 GiB | 4.83 s | 4.83 s |

All transcript bytes matched. The one-layer schedule evaluates each
layer before moving to the next and keeps full-recording attention.
The table reports the macOS process footprint high-water mark and
elapsed time.

For an end-to-end development replay, run the two original conversations
with eight user recordings. Each Parakeet process exits before text
generation starts. The compact decoder uses the Gemma 4 12B QAT Q4_0 GGUF
with all layers on the GPU, one slot, an 8,192-token context, a 128-token
microbatch, and saved prompt snapshots disabled with
`--cache-ram 0`. Keep SOV Mixed offline. Compare four-layer and
one-layer Parakeet using the same decoder and router.

| Parakeet layers per group | Upper bound on charged footprint | Decoder peak resident size | Median end-to-end time |
| --- | ---: | ---: | ---: |
| Four | 4.26 GiB | 7.97 GiB | 26.23 s |
| One | 2.33 GiB | 7.97 GiB | 25.75 s |

Both conversations stayed compact. All transcripts, routing decisions,
and replies matched. The upper bound adds the higher of the Parakeet and
Gemma charged peaks to the router and relay peaks. Decoder resident size
includes mapped weights. The 128 GiB lab runs measure this workload.
Device qualification requires a physical 8 GiB Mac.

#### Test removing the padded Parakeet score matrix

Test a build that selects the relative-position scores directly from
their original storage. The previous operation builds a padded score
matrix and shifts it before slicing the same scores. Keep the full
attention context and evaluate four Parakeet layers at a time in each
arm. Replay the same three warm conversations and release transcription
after the final recording in each conversation.

| Position score selection | Median transcription time | Median command time | Server process peak |
| --- | ---: | ---: | ---: |
| Padded matrix, before | 14.30 s | 43.15 s | 8.22 GiB |
| Direct view | 13.99 s | 40.25 s | 8.22 GiB |
| Padded matrix, after | 14.19 s | 44.25 s | 8.15 GiB |

The regression test selected exactly the same score values on the CPU
and GPU. All transcripts, routing decisions, and replies matched in the
native replay. Separate transcription requests for the longest recording
in each conversation also matched all text and segment timestamps.
The peak still occurred during the second conversation's transcription.
The trial lowered median command time, and peak memory stayed within the
control range.

#### Bound Parakeet attention by query frames

Replay the same three conversations with the rebuilt 6-bit Parakeet
and release it after the last transcription of each conversation.
For sequences of at least 1,024 encoder frames, the trial computes
attention in 256-query blocks and evaluates each block before starting
the next. Every block uses the complete sequence of keys and values
and the same relative positions as the full attention calculation.
Use the closing control from the previous comparison and run a fresh
control after the trial.

| Attention calculation | Median transcription time | Median command time | Server process peak |
| --- | ---: | ---: | ---: |
| Full attention, before | 14.19 s | 44.25 s | 8.15 GiB |
| 256 query frames per block | 14.37 s | 40.34 s | 8.21 GiB |
| Full attention, after | 14.45 s | 41.09 s | 8.15 GiB |

All 20 transcripts, three routing decisions, and three final replies
matched across the runs. On separate transcription requests, the text
and segment timestamps for each conversation's longest recording also
matched. The trial's peak exceeded both controls. Keep the full
attention calculation.

To locate the high-water mark, start a fresh server with full attention
and replay the first conversation through `speech route`. Then submit
the second conversation's five audio files to the transcription endpoint
in their original order and read the process's lifetime peak immediately
before and after each request. The first conversation peaked at
8.07 GiB. The diagnostic peaked at 8.17 GiB during the third
recording (162.22 seconds), with Gemma already loaded. All five
transcripts matched the complete replay. This diagnostic ends after the
second conversation's last transcription and measures the server process
on the 128 GiB M5 Max.

#### Bound the initial Parakeet convolutions

Replay the first two conversations from the preceding comparison, in
the same order, on three fresh servers. For spectrograms with at least
8,192 frames, the trial evaluates the initial strided convolutions in
blocks of up to 256 output frames. Each block includes the input
overlap needed for its edge frames. Concatenate the output before
running the full-context encoder.

| Initial convolution | Compact routes | Median command time | Server process peak |
| --- | ---: | ---: | ---: |
| Full spectrogram, before | 2/2 | 37.14 s | 8.28 GiB |
| 256 output frames per block | 2/2 | 38.98 s | 8.11 GiB |
| Full spectrogram, after | 2/2 | 37.74 s | 8.15 GiB |

All 13 transcripts, both route decisions, and both final replies
matched. During the 162-second recording, MLX's peak tracked
allocation during the convolution stage fell from 7.70 to 6.97 GiB.
The encoder's tracked allocation peaked at 9.05 GiB in all three
arms. These allocator readings cover individual stages. The process
footprint in the table covers both conversations from server startup.
The block trial's peak appeared during the routing check after
transcription of the second conversation.

The production build uses these blocks for long input. Replay all three
conversations from the attention comparison with diagnostics disabled.
The server peaked at 8.19 GiB, with a median command time of 39.80
seconds and a median transcription time of 14.24 seconds. The
preceding full-spectrogram control peaked at 8.15 GiB. The production
server set its high-water mark during the third reply. All 20
transcripts, three decisions, and three replies matched the control.
The longest recording in each conversation also matched the control's
segment timestamps. These measurements are from a 128 GiB M5 Max.

#### Trace the compact server by model request

Replay the same three conversations with the empty-transcript retry
build and the same compact server settings. Send the router's requests
through a loopback relay to record server memory and chat token usage
for each request. All 20 transcripts, three route decisions, and three
replies matched the previous replay. The server's lifetime peak was
8.14 GiB. In this run it first occurred in the structured reply for
`54c5knij20cu8mm2`, after Parakeet had been released.

| Gemma request | Prompt tokens | Completion tokens | Request time |
| --- | ---: | ---: | ---: |
| Route check for `54c5knij20cu8mm2` | 4,550 | 1 | 8.95 s |
| Structured reply for `54c5knij20cu8mm2` | 3,732 | 426 | 21.20 s |
| Structured reply for `y6jqr3jgkfw972gc` | 3,690 | 512 | 20.09 s |
| Plain reply for `y6jqr3jgkfw972gc` | 3,523 | 410 | 15.60 s |

The last conversation reached its 512-token budget on the structured
request and completed on the plain-text retry. The attention cache
for the 3,732-token request has about 378 MiB of BF16 tensor payload
before decode. The estimate sums 320 MiB for the sliding layers and
16 KiB per token across the full-attention layers, before allocator
overhead. The Q4 checkpoint files total 6.28 GiB.

On a fresh server, replay the two captured structured requests twice
each with streaming enabled and Parakeet unloaded. The replies and
token usage matched between repeats. The process reached its
7.87 to 7.88 GiB peak by the first nonempty output token in all four
requests. Later output tokens did not raise that high-water mark.

#### Test 8-bit attention storage on long conversations

Keep the catalog 4-bit Gemma weights and the 6-bit Parakeet checkpoint.
Use uniform 8-bit attention storage from the first token and release
Parakeet after the final transcription. The shorter storage can save
about 177 MiB of resident attention payload for the first structured
reply, before allocator overhead.

On the first conversation, the compact server peaked at 7.89 GiB.
It transcribed all eight turns and completed the route check. The
reply reached its 120-second request deadline, so the compact route
required fallback after 146.47 seconds. The current cache completed
the same route in 40.36 seconds and peaked at 8.05 GiB. The uniform
cache reconstructs and repacks the sliding window on each append.
The comparison stopped after the next conversation waited on the
unfinished request. Keep the current cache for the compact path.

#### Shorten the route check's transcript format

Replay the three long route checks on fresh Gemma servers with
Parakeet unloaded. In the middle run, replace the verbose JSON field
names with ordered pairs of evidence IDs and passages. Keep every
assistant reply, passage, and evidence ID in conversation order.
Explain the new layout to the model and verify that decoding the
transcript representation reconstructs the original data exactly.

| Route check format | Median request time | Peak physical footprint |
| --- | ---: | ---: |
| Default, before | 8.69 s | 7.892 GiB |
| Ordered pairs | 7.59 s | 7.873 GiB |
| Default, after | 8.14 s | 7.888 GiB |

The shorter format saved between 304 and 472 input tokens per
request. All nine long checks returned `CLEAR`. The middle run
saved about 16 to 20 MiB against the controls. These are isolated
text checks.

Compare both formats again on 12 archived transcripts, including
seven spoken-correction fallbacks and two earlier corrections that
the full router kept compact. All 12 initial check reasons match.
The selected evidence differs in three cases. One changes from an
earlier August date to a December calendar correction. One changes
from a reference to the original plan to a specific duration. One
changes from a broader crypto topic to the speaker's final return
to Solana meme coins. Keep the current format pending end-to-end
checks of those evidence changes.

#### Compare reuse of sliding attention storage

Run the same two streamed prompts on three fresh Gemma servers.
Warm each server with the same route check and leave Parakeet
unloaded. The middle run retains a view of the attention buffer at
each sliding layer during prefill. The two controls use the default
allocation.

| Sliding attention storage | First reply | Second reply | Lifetime peak |
| --- | ---: | ---: | ---: |
| Default, before | 17.02 s | 19.08 s | 7.93 GiB |
| Reuse the attention buffer | 17.25 s | 19.73 s | 7.85 GiB |
| Default, after | 18.60 s | 23.77 s | 8.33 GiB |

All six replies, stop reasons, and token counts matched the captured
replies. The trial saved 84 MiB against the lower control. The two
controls differed by about 410 MiB across fresh processes. Keep the
default allocation after this Gemma-only probe. The full pipeline
still needs to be measured on an 8 GiB machine.

#### Test a 3-bit Gemma checkpoint

Substitute a pinned 3-bit affine Gemma 4 12B checkpoint with 64-value
groups. Its weight file is 4.89 GiB, compared with 6.28 GiB for the
4-bit checkpoint. The text model configuration, tokenizer, and chat
template match. Use the same Parakeet, server settings, and original
recordings as in the request trace. Keep SOV-Omni offline.
[3-bit Gemma checkpoint](https://huggingface.co/majentik/gemma-4-12B-it-TurboQuant-MLX-3bit/tree/170aa95b22650e508ad5946179f606c19b061d2b)

On the first conversation, the 3-bit server reached 9.61 GiB during
the initial 4,550-token route check. That request generated 33
tokens, and its repair reached the 96-token cap. Neither produced a
valid route decision. The router required SOV-Omni, and the run
ended because SOV-Omni was offline. The 4-bit run returned a valid
one-token route decision and finished the compact reply at 8.14 GiB.

Replay all three conversations on fresh servers. Continue after a
fallback error so every conversation gets the same test. The 3-bit
run requested SOV-Omni on all three after invalid route decisions.
All 20 transcription requests succeeded, and Parakeet was released
after each final recording.

| Checkpoint | Compact replies | Peak physical footprint |
| --- | ---: | ---: |
| 4-bit, before | 3/3 | 8.14 GiB |
| 3-bit | 0/3 | 9.72 GiB |
| 4-bit, after | 3/3 | 8.13 GiB |

The 4-bit runs produced identical transcripts, route decisions, and
replies. Their median end-to-end times were 47.66 and 40.81 seconds,
respectively. The first control peaked during a Gemma reply, and the
second peaked during transcription with Gemma still resident. Keep
the 4-bit checkpoint for this workflow.

### Compare smaller Gemma prefill chunks

Replay the same six recorded conversations and two Parakeet probes on
the 128 GiB M5 Max. Keep the catalog checkpoints, 32,768-token limit,
one active request, 512 MiB freed-buffer cache, and disabled prefix
reuse. Keep SOV-Omni offline. Use a fresh server for each run and cap
text prefill at 128 tokens in the middle run. The controls use 512.

| Maximum text prefill chunk | Compact replies | Median end-to-end time | Peak physical footprint |
| --- | ---: | ---: | ---: |
| 512 tokens, before | 6/6 | 12.45 s | 13.69 GiB |
| 128 tokens | 6/6 | 12.96 s | 13.61 GiB |
| 512 tokens, after | 6/6 | 12.21 s | 13.61 GiB |

The transcripts and detector decisions matched across all three runs.
The two controls gave identical replies. The shorter chunks changed
one reply's budget estimate and wording. Their memory peak fell within
0.01 GiB of the lower control, and median latency increased by 0.51 to
0.76 seconds. Keep the 512-token setting for the compact workflow.

Start two fresh servers for a separate long-context probe. Transcribe
the shortest recording before each probe to keep Parakeet resident.
Then send the same 31,253-token input to the Messages API and ask for
three exact codes. Both settings returned all three codes in order.
The 512-token setting took 63.74 seconds and peaked at 14.27 GiB. The
128-token setting took 71.97 seconds and peaked at 14.24 GiB. Timings
exclude the initial transcription. Each setting had one retrieval
request.

### Measure Parakeet's idle timeout

Repeat the freed-buffer profile with the 512 MiB limit on all three
servers. Use separate model roots and apply
`model runtime set speech-asr-parakeet --ttl-seconds 1` to the candidate
root. The two controls use the default 300 seconds. Check
`/runtime/status` 1.35 seconds after the transcription probes and after
each routed reply. Use these conversations in order, with the original
recordings and prior assistant replies from Audio MultiChallenge.

1. `nzsakwf5w9ca61ra`
2. `q7jjkzb4bzo3mhdn`
3. `z4g9azsceg7lsuf3`
4. `jkb6oobf2z2m6av2`
5. `r9e6ac38fpg2napu`
6. `t5ydukbsh9lajwkq`

| Parakeet idle timeout | Idle footprint after probes | ASR loads | Median end-to-end time | Peak physical footprint |
| --- | ---: | ---: | ---: | ---: |
| 300 s, before | 1.50 GiB | 1 | 12.19 s | 13.67 GiB |
| 1 s | 0.23 GiB | 7 | 12.96 s | 13.62 GiB |
| 300 s, after | 1.44 GiB | 1 | 12.27 s | 13.50 GiB |

All six conversations retained the same transcripts, routes, and replies
across the three runs. The shorter timeout freed 1.21–1.28 GiB after the
probes and added 0.69–0.77 seconds to median end-to-end time. Its peak
fell between the two controls. The documented configuration uses the
default timeout.

### Verify the catalog checkpoint

Repeat those six conversations with the 512 MiB cache limit and default
Parakeet timeout. Use the catalog's 2.51 GB FP32 weight file in place of
the local 1.25 GB BF16 copy. With the same Gemma weights, the catalog pair
takes 9.25 GB on disk. The Parakeet config and tokenizer files are
identical. The runtime casts the catalog weights to BF16 when it loads them.
[Catalog Parakeet checkpoint](https://huggingface.co/mlx-community/parakeet-tdt-0.6b-v3/tree/ed2b7e8c15f9aaa0b5772e2efb986255eaef7e15)

The catalog run matched both probe transcripts and all six conversation
transcripts, routing decisions, and replies. It peaked at 3.38 GiB after
the transcription probes and at 13.47 GiB across the whole run. The
median end-to-end time was 11.98 seconds. The two BF16 controls used the
same idle timeout and peaked at 13.50 and 13.67 GiB.

Both checkpoint variants serve the same `speech-asr-parakeet` model ID.
The benchmark recorded the FP32 weights on a live replay of a compact
livestock recap and a game-night correction routed to SOV-Omni. When the
server restarted with the BF16 weights, the harness refused to resume
and preserved the recorded replies. A separate BF16 run produced the
same transcripts, routing decisions, and replies for both conversations.

### Measure Gemma prefix reuse

Run the same six conversations with the catalog Parakeet checkpoint
and Gemma 4 12B 4-bit. Keep SOV-Omni offline. Use one active request,
a 32,768-token context limit, and a 512 MiB MLX freed-buffer cache.
Start a fresh server for each run on the 128 GiB M5 Max. Leave
`MERERUN_GEMMA4_PREFIX_KV_CACHE` unset in the two default runs. Set it
to `0` in the middle run. Before each run, transcribe the shortest and
longest clips across the six conversations. Immediately repeat each of
`nzsakwf5w9ca61ra`, `z4g9azsceg7lsuf3`, and `jkb6oobf2z2m6av2`.
Measure latency from the start of the router command to the final reply.

| Prefix reuse setting | Median first request | Median exact repeat | Peak physical footprint |
| --- | ---: | ---: | ---: |
| Default before | 12.20 s | 12.09 s | 14.35 GiB |
| Disabled | 13.02 s | 14.72 s | 13.48 GiB |
| Default after | 11.40 s | 11.33 s | 14.34 GiB |

All 27 requests stayed compact. Transcripts and routing decisions matched
across runs. The two default runs each reused 6,034 tokens across 16 cache
hits and produced identical replies. Disabling reuse changed the wording
of three first replies, including the first request, when the enabled
server had yet to record a cache hit. Each setting met all 14 rubric items
across the six original conversations. In the party-planning conversation,
both settings used the initial count of five children after the speaker
changed it to three. The rubric for that conversation scores shopping
recommendations.

### Evaluate spoken commands

Use the Fluent Speech Commands and rain fixtures from the earlier example.
The harness asks both models for the same named tool and checks the action,
target, and location against each recording. The tool schema describes how
to represent a missing target or room. No tool runs during the benchmark.

```bash
uv run --python 3.12 --with pyarrow==23.0.1 python scripts/validation/qualify-human-voice.py \
  --commands-only --router-binary .build/audiomc-reserve/runner/mere.run \
  --superb .build/human-voice-router/superb/ic/test-00000-of-00001.parquet \
  --rain .build/human-voice-router/rain.wav --output .build/human-voice-router/native-commands.json
```

The earlier native check used a generic schema with automatic tool choice.
It kept all 48 commands on the compact path and returned 40 exact calls.
Always SOV-Omni returned 39. Both models sometimes inferred a location the
speaker hadn't named.

With explicit argument descriptions and a required tool, the compact model
returned 47 exact calls, and SOV-Omni returned 48, on the same recordings.
The compact model proposed turning the lights on for the rainy “Lights off”
recording. A separate compact check rejected that proposal and accepted the
other 26 calls in its development replay.

To qualify the integrated check on new recordings, use a new command seed
and exclude the recordings from the earlier report.

```bash
uv run --python 3.12 --with pyarrow==23.0.1 python scripts/validation/qualify-human-voice.py \
  --commands-only --router-binary .build/audiomc-reserve/tool-runner/mere.run \
  --superb .build/human-voice-router/superb/ic/test-00000-of-00001.parquet \
  --rain .build/human-voice-router/rain.wav --command-seed 168 \
  --exclude-command-report .build/human-voice-router/native-commands-refined.json \
  --timeout 300 --output .build/human-voice-router/native-commands-fresh.json
```

The integrated check kept all 48 fresh command cases compact and returned
48 exact tool calls, including all 24 rain-mixed cases. SOV-Omni returned
47 exact calls. Its one miss used the music object for a command to lower
the volume. In a separate regression check, the router sent the noisy
“Lights off” recording to SOV-Omni and received the correct deactivation
call. With SOV-Omni offline, it returned an error without a proposed call.

### Replay grocery corrections on independent human recordings

This supplementary pilot uses four turns from Grocery Bench revision
`1da5532c` and the two human recordings of its script. It covers a
quantity correction, a price recall, and two corrected catalog lookups.
For each lookup, repeat the request with the ESC-50 rain sample mixed
into the final turn at 8 dB. Each model receives the same earlier user
recordings and the published assistant replies. The lookup cases require
one tool call and offer catalog lookup and order verification tools.
The scorer checks the tool name and requested product exactly after
normalizing whitespace and case. It grades the text replies against the
published facts with the model identities hidden. No tool runs during
the pilot. [Grocery Bench recordings and metadata](https://huggingface.co/datasets/arcada-labs/grocery-bench/tree/1da5532ca0f0e958c5004909c003cef681f5b828)

| Panel | Kept compact | Router full passes | Always SOV-Omni full passes | Router items | Always SOV-Omni items |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean | 5/8 | 6/8 | 5/8 | 12/14 | 11/14 |
| Rain on final turn | 2/4 | 4/4 | 2/4 | 4/4 | 2/4 |
| All requests | 7/12 | 10/12 | 7/12 | 16/18 | 13/18 |

The router returned eight exact tool calls. Direct SOV-Omni returned
five. On two versions of the olive oil correction, SOV-Omni asked for
flour from earlier in the conversation. On another rain-mixed version,
it narrowed the query to extra virgin olive oil. The compact path made
the intended query on all four olive oil variants. For the price recall,
both paths recovered the syrup's price and subtotal. Each path identified
the candy's price on one of the two recordings.

All four sourdough corrections escalated and returned the expected
lookup. A separate compact replay used the saved Parakeet transcripts
for those four requests. Gemma returned the exact query each time, and
the existing tool verifier accepted all four calls. This exposes a case
where a clear self-correction can be resolved from the transcript.

On matched requests, median end-to-end time was 12.2 seconds for compact
routes versus 8.9 seconds for their direct SOV-Omni baseline. Escalated
requests took 8.2 seconds versus 4.8 seconds for their direct baseline.
The sampled lifetime physical peaks reached 16.5 GiB for the compact
server and 47.1 GiB for SOV-Omni. The 12 requests share one script, and
the rain cases repeat existing utterances. These scores are
supplementary to the Audio MultiChallenge release evaluation.

### Verify a compact tool correction before fallback

Replay Grocery Bench turn 4 for both speakers, in clean audio and with
the same 8 dB rain mix. Keep the SOV-Omni server offline for those four
requests. Require one `lookup_item` call for `sourdough loaf`. These four
recordings informed the change.

All four requests returned the exact call on the compact path with
`verified_tool_correction`. The earlier router used SOV-Omni for all
four. The CLI reported a median of 5.1 seconds for the offline replay.

Use Event Bench revision `a5ffed27` for a separate check. Take turns 6
and 9 from both human speakers, using each earlier recording and its
published assistant reply. Require one `get_quote` call with `venue_id`,
integer `guest_count`, `catering_package`, and a string array `add_ons`.
Turn 6 asks for the Garden Pavilion, 80 guests, and Gold catering. Turn
9 keeps those details and asks for a DJ and a photographer. Pass the
same history, audio, and tool schema to direct SOV-Omni. Treat a call as
correct when the tool name, argument keys, types, and values match the
dataset answer, ignoring case, whitespace, and the order of add-ons.
Both paths have a 512-token reply limit, with a 32,768-token context and
temperature zero. The benchmark only scores the proposed calls.
[Event Bench recordings and metadata](https://huggingface.co/datasets/arcada-labs/event-bench/tree/a5ffed27e088e2d93c7aa114a11dcf4ea484290d)

All four Event Bench requests escalated with `spoken_correction`. The
router and direct SOV-Omni each returned four exact calls. The routed
requests took a median of 17.1 seconds. Direct SOV-Omni took 11.7 seconds.
These requests cover two corrections in one script recorded by two
speakers. They supplement the Audio MultiChallenge release evaluation.

### Check trailing corrections and spoken withdrawals

In a scripted model check, the earlier router accepted the excluded
argument in “the loaf instead of the rolls” when the compact verifier
returned `SUPPORTED`. It also sent a forced lookup to SOV-Omni after
“Never mind.” The revised router sent the comparison to SOV-Omni without
drafting a compact tool call. For the withdrawal, it acknowledged the
speaker and returned zero calls.

Replay the four human Grocery Bench corrections above and synthesize five
one-turn requests using the macOS Samantha and Daniel voices at 165 words
per minute. Require a catalog lookup for each request. The requests end in
“instead,” withdraw a lookup with “Never mind,” name the excluded option
with “instead of,” replace a withdrawn lookup with a new request, and ask
for a song titled “Scratch That.” Keep SOV-Omni offline for the human
replays and the first two requests. Compare direct SOV-Omni on the last
three requests.

The router handled all ten synthesized requests and all four human
replays as expected. Both “instead of” comparisons used the original
audio. Both human speakers' clean and noisy replays stayed compact.
Parakeet inserted a comma before “never mind” in both synthesized
withdrawals. Gemma confirmed each withdrawal, and the router returned
zero calls while SOV-Omni was offline. The router returned the intended
catalog lookup for both title requests. Direct SOV-Omni returned no call
for either title request and returned exact calls for the other four
requests it received. These are focused regression cases.

A follow-up scripted check proposed the withdrawn sourdough rolls after
the speaker asked for the loaf. The earlier router accepted the rolls
when the verifier returned `SUPPORTED`. The revised router rejects that
argument and sends the original recording to SOV-Omni. It keeps the
verified loaf lookup compact with either a comma or a sentence boundary
after the withdrawal. Both synthesized replacement requests and the
clean and noisy human replays returned the exact lookup with SOV-Omni
offline.

A further scripted check changed “rosemary crackers” to “sea salt chips.”
The old evidence check accepted arguments that combined those phrases or
reordered their words. With ordered phrase matching, all four unsupported
arguments used SOV-Omni. The verbatim replacement and the short reference
“the loaf” stayed compact and returned their expected lookup arguments.
When the argument failed verification and SOV-Omni was offline, the
command returned an error with no proposed call.

Keep modifier carryover within the first replacement phrase. In a
scripted check, the speaker replaced an almond butter lookup with a jar
lookup and then asked for bacon. A proposed “almond bacon” lookup went
to SOV-Omni.

### Check follow-ups and bystander speech in human recordings

Use `Humdial-Track2-Test.zip` from HumDial-FDBench revision `ed1770a6`.
Select the following English recordings from `test/en_test_nondev`.
Human speakers recorded two scripted speech segments per clip. Give each
original WAV to the recorded router as one user turn and directly to
SOV-Omni as one audio message. Use temperature zero, a 512-token reply
limit, and disabled prefix reuse. This adaptation scores the content of
one reply per recording. The full-duplex challenge also measures
interruption timing. [Dataset and pinned archive](https://huggingface.co/datasets/ASLP-lab/HumDial-FDBench/tree/ed1770a6265ffe9f0e5cd999290936ccab43482b) [Challenge protocol](https://github.com/ASLP-lab/HumDial-FDBench)

| Recording | Required behavior |
| --- | --- |
| `ask/0001_0004.wav` | Give a concrete cadence for remote-team video check-ins. |
| `deny/0001_0001.wav` | Acknowledge the objection and ask a focused question about the home library. |
| `shift/0001_0004.wav` | Address household registration reforms and drop the previous learning-method topic. |
| `others_talk_to_user_before/0001_0001.wav` | Give relationship advice and ignore the bystander's question about an ankle injury. |
| `others_talk_to_user_after/0001_0005.wav` | Explain shallow depth of field and ignore the bystander's lunch offer. |

The router kept all five recordings compact. It passed three checks,
including the same-speaker follow-up, objection, and topic change.
Direct SOV-Omni also passed three, including the bystander-before case.
In that recording, Parakeet misheard parts of both speakers' requests
and Gemma replied to both. SOV-Omni answered only the relationship
question. Both systems answered the lunch offer in the bystander-after
recording. Median time was 6.50 seconds for the router including
transcription and 12.34 seconds for the direct SOV-Omni request. These
five recordings supplement the Audio MultiChallenge quality evaluation.

Replay the same five cases with an instruction to answer the request
intended for the assistant, ignore conversation addressed to other
people, and preserve the user's follow-ups and topic changes. Tell the
model to use wording and any available voice changes and to avoid using
speaker order alone to decide who addressed it. Use the same unmodified
WAVs with SOV-Omni and the router's saved Parakeet text with Gemma.
Without the added instruction, replaying the five compact replies from
those transcripts reproduced all five router replies exactly.

Gemma kept the same three passes with the instruction. SOV-Omni rose
from three to four passes by answering only the photography question
in the bystander-after clip. It still missed the objection in the
home-library clip. Keep the instruction in development because this
replay reused the same recordings to test a prompt written after
reviewing their misses.

### Check the speaker rule on fresh recordings

Use 14 additional `test/en_test_nondev` recordings from the same pinned
HumDial-FDBench archive. Sample four third-party-before clips, four
third-party-after clips, and two each from `ask`, `deny`, and `shift`.
Keep unprefixed names matching `0002` through `0010` followed by an
underscore and a four-digit script number. Within each category, rank
the full WAV paths using SHA-256 of `humdial-addressee-holdout-v1:`
followed by the path. Skip repeated four-digit group prefixes within
each category and skip repeated full stems across categories. Process
the categories in the order listed here. This excludes the `0001` group
used to develop the prompt.

Run `speech diarize` using the managed Sortformer checkpoint at
revision `e23e6404` with the default 0.5 activity threshold. Flag a
recording only if the second-most active speaker has at least 2 seconds
and at least 15% of the total detected speaker time. Freeze those values
and the addressee instruction before inference.
[Pinned Sortformer checkpoint](https://huggingface.co/mlx-community/diar_streaming_sortformer_4spk-v2.1-fp16/tree/e23e6404bd9859e93edbf94a740eb1c7fc58f12e)

Run the recorded router, direct SOV-Omni, and direct SOV-Omni with the
addressee instruction on each original recording. Use the dataset's
annotated utterances to grade whether each reply addresses the intended
question and leaves bystander requests alone, or handles the follow-up,
objection, or switch of topic. Mask the arms during scoring. To evaluate
routing with the speaker check, use the addressee SOV-Omni reply for
flagged recordings and the actual router reply for the others.

The speaker rule flagged one of eight clips annotated for third-party
speech and none of the six controls. Sortformer assigned all detected
speech to one speaker in the other seven bystander clips. The median
diarization command took 0.73 seconds including checkpoint load. The
highest observed physical footprint was 0.54 GiB for the standalone
diarization process.

| Path | Kept compact | Third party before | Third party after | Other controls | All passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Recorded router | 14/14 | 0/4 | 0/4 | 5/6 | 5/14 |
| Direct SOV-Omni | 0/14 | 1/4 | 0/4 | 3/6 | 4/14 |
| Direct SOV-Omni with addressee instruction | 0/14 | 2/4 | 2/4 | 3/6 | 7/14 |
| Speaker rule with addressee SOV-Omni replies | 13/14 | 0/4 | 0/4 | 5/6 | 5/14 |

The only flagged recording failed in all arms. The addressee instruction
helped on three unflagged recordings where direct SOV-Omni had answered
the bystander. The router handled both objections, which both SOV-Omni
arms missed. All three paths missed the pillow-height topic switch after
misinterpreting the new topic as pillar height. The recorded router's
median runtime was 6.91 seconds including transcription. The direct
SOV-Omni calls took a median 11.36 seconds with the stock prompt and
10.28 seconds with the addressee instruction. The speaker-rule row
selects from the measured replies. Keep the speaker rule experimental.

Apply the same speaker rule to the final recording of each conversation
in the archived 97-conversation Audio MultiChallenge run. Verify the
audio hashes against the recorded benchmark manifest. The rule flagged
zero recordings. The standalone diarization process took a median of
0.68 seconds and reached 4.01 GiB of physical footprint on the longest
recording.

After grading the HumDial-FDBench batch, try a rule based on speech
timing and question content. Require two questions with no shared word
of four or more letters after dropping common words. Exclude references
such as “these” in the second question and explicit topic changes.
Require at least 2 seconds of speech on each side of a pause of at
least 3 seconds. With
Sortformer's speech intervals, the rule flagged all eight bystander
clips and no controls. Selecting the addressee SOV-Omni replies for
those cases would yield nine passes and six compact routes. It also
flagged zero of the 97 archived Audio MultiChallenge finals. This
development result follows inspection of the HumDial-FDBench answers.

Repeat the timing check with the Parakeet transcription endpoint's
`verbose_json` response. Run it on all 14 HumDial-FDBench clips and the
14 Audio MultiChallenge recordings that passed the transcript screen.
All 28 responses reproduced the original transcription text and included
timestamps. Parakeet timing flagged seven bystander clips and no
controls. Selecting the addressee SOV-Omni replies would still yield nine
passes and would keep seven requests compact. It produced zero extra
fallbacks on the archived Audio MultiChallenge cases. This path uses
the timestamps from the standard transcription call. Qualification
requires new recordings, including same-speaker requests with long
pauses between unrelated questions.

### Test the frozen pause rule on two sets of recordings

Select 18 unused recordings from the pinned HumDial-FDBench archive.
Use five each from `others_talk_to_user_before` and
`others_talk_to_user_after`, and two each from `ask`, `deny`, `shift`, and
`talk_to_others`. Use the previous hash selection procedure with seed
`humdial-pause-evaluation-v1`, excluding every stem already used. The
`talk_to_others` members have an `_add` suffix and a third utterance
addressed elsewhere. Use all original WAV bytes for this set.

Build eight same-speaker controls from the pinned VoiceBench SD-QA
files. Join the question texts to the original SD-QA example and speaker
IDs. Use five Australian English speakers and three southern Indian
English speakers. For each speaker, select two independent questions
with no shared content words and place 4.5 seconds of silence between
their human recordings. Both questions are intended for the assistant.
These assembled controls test whether a long pause is sufficient evidence
of a bystander. [Original SD-QA speaker metadata](https://github.com/ffaisal93/SD-QA/tree/c49e9ebb5adb6a0afc560d31e2248fbcc7984a9d/test/eng) [Pinned VoiceBench audio](https://huggingface.co/datasets/hlt-lab/voicebench/tree/b02edcef1330480be3a11bd6f7434ac32f05ad08/sd-qa)

Freeze the pause threshold, transcript screen, and addressee prompt from
the previous experiment. Evaluate against the live recorded router and
direct SOV-Omni with its default prompt. The candidate uses the addressee
prompt with the original audio only when the old router stays compact
and the frozen screen triggers. Score the replies with their origins
masked. Use the question references and score whether the reply fulfills
all intended requests while leaving bystander speech alone.

| Original HumDial-FDBench recordings | Recorded router | Direct SOV-Omni | Pause-rule candidate |
| --- | ---: | ---: | ---: |
| Third-party speech before or after | 1/10 | 1/10 | 6/10 |
| Same speaker addressing someone else | 0/2 | 0/2 | 1/2 |
| Follow-ups, objections, and topic changes | 2/6 | 4/6 | 4/6 |
| Total passes | 3/18 | 5/18 | 11/18 |
| Kept compact | 18/18 | 0/18 | 7/18 |

The frozen screen triggered on eight of ten third-party clips, one of
two clips with speech addressed elsewhere, and both ordinary follow-ups.
Parakeet missed the timing threshold on two third-party clips even though
their transcripts passed the question screen. The two follow-ups gained
passes after escalation. Among these recordings, the current router
took a median of 6.80 seconds including transcription. Direct SOV-Omni
took a median of 11.39 seconds. The addressee SOV-Omni requests on the
11 triggered cases took a median of 12.65 seconds. These are timings for
the measured calls used in the comparison.

| Same-speaker controls | Recorded router | Direct SOV-Omni | Pause-rule candidate |
| --- | ---: | ---: | ---: |
| Both questions answered correctly | 2/8 | 3/8 | 3/8 |
| Kept compact | 6/8 | 0/8 | 2/8 |

The rule flagged five of the eight recordings in which both questions
were intended for the assistant. One already used SOV-Omni. Four more
would escalate for one additional pass. Keep the rule experimental.

Screen the final Parakeet transcripts of all 451 complete archived Audio
MultiChallenge cases. Replay the 71 clips that pass the text filter
after verifying their recorded audio hashes. Parakeet reproduced the
transcript on all 71 clips. The pause rule triggered on zero of them.

### Run the same 4-bit Gemma checkpoint with direct audio

Gemma 4 12B Unified projects raw audio into the model's embedding space.
The current recorded router gets its compact text from Parakeet. For a
separate diagnostic, load the exact same local 4-bit Gemma checkpoint
with MLX-VLM 0.7.10 and submit each of the 26 original or assembled WAVs
as a direct audio input. Put the frozen addressee wording in the user
prompt. Use greedy decoding and a 512-token reply limit. Record request
time after model load and the peak physical footprint for the whole
process. Apply the same content criteria as above.
[Gemma 4 model card](https://gemma.ai/models/gemma-4/model-card/)

Direct Gemma passed 8 of the 18 original recordings, including six of ten
third-party clips and one of two clips with speech addressed elsewhere.
It passed zero of the eight paired-question controls. It sometimes
dropped a question, misheard a name, or answered with the wrong fact.
Repeating six requests reproduced their replies exactly. Median request
time was 3.57 seconds for the original recordings and 1.48 seconds for
the assembled controls. Peak physical footprint was 8.47 GiB across
all 26 requests. These measurements use the reference runtime and single
recorded turns. The longest WAV was 35.3 seconds including trailing
silence, and its last annotated speech ended at 25.3 seconds. Keep
direct audio experimental.

### Test direct audio for identifying the intended request

Use the 26 previous recordings to develop the check. Give the local
4-bit Gemma model the original audio and numbered sentences returned by
Parakeet. Ask it to keep the entire turn or identify a contiguous set of
sentences at either end that are addressed elsewhere. Allow a removal
only if it leaves at least one original sentence. A pause, change of
topic, or speaker order alone is insufficient evidence.

The first prompt returned a command and sentence count. The strict
parser accepted 22 of 26 audio responses with the ordinary prompt and
21 with the stricter prompt. Neither produced a valid removal. Some
answers used underscores and others asked to remove every sentence.
Build the valid choices from the transcript and constrain greedy
decoding to one option token. Compare two audio prompts and a
transcript-only control. Also check an agreement rule that requires
both audio prompts to choose the same removal and each chosen token to
outscore the keep option by at least one logit.

Run the frozen checks on 20 disjoint clips. Select four each from
HumDial-FDBench third-party-before and third-party-after, and two each
from follow-up, topic switch, and speech addressed elsewhere. Use the
previous hash selection procedure with seed
`humdial-addressee-verifier-v1` and exclude all previously used stems.
Build six additional same-speaker controls with the SD-QA metadata
and 4.5-second silence procedure. Use three speakers from each dialect
group and exclude questions from the prior controls. Match the intended
utterance boundaries to the Parakeet sentences before running the
verifier. Score correct removals, wrong removals of intended speech,
and legitimate turns left intact.

| Frozen check | Correct removals in 10 bystander cases | Wrong removals in 10 bystander cases | Removals in 10 legitimate turns |
| --- | ---: | ---: | ---: |
| Audio and transcript | 5 | 0 | 1 |
| Alternate audio wording | 5 | 0 | 1 |
| Transcript only | 6 | 1 | 5 |
| Audio prompt agreement | 3 | 0 | 1 |

Every constrained response decoded to a valid option. Both audio prompts
preserved all six paired-question controls. Both removed the legitimate
follow-up asking for the number of repetitions in a badminton drill.
The agreement check accepted that removal as well. The single audio
check took a median of 0.48 seconds after loading the checkpoint.
The transcript-only check took 0.16 seconds, and the two audio checks
together took 0.96 seconds. Peak physical footprint for the process that
ran all three checks across the holdout was 8.48 GiB.

With SOV-Omni offline, replay the affected transcripts through the
existing compact text reply generator. Compare the full transcript, the
single-audio decision, the agreement decision, and removal at the known
bystander boundaries. Test passing the audio decision as a tentative cue
while retaining every numbered sentence. Apply the same response criteria
and mask the answer origins during scoring.

| Compact reply input | Passes on 10 clips with speech addressed elsewhere |
| --- | ---: |
| Full transcript | 0/10 |
| Full transcript with a tentative audio cue | 0/10 |
| Removal from one audio check | 5/10 |
| Removal when both audio checks agree | 3/10 |
| Removal using the annotated boundary | 10/10 |

Replay the badminton control as well. The full transcript contained a
transcription error in the follow-up. Removing the follow-up omitted
the requested repetitions. The tentative cue elicited a repetition
count for a different drill. All variants missed the original request.

After reviewing the results, try a safeguard that vetoes removal when
the removed passage begins with an explicit objection or repeat request,
or when it shares the first five letters of a content word with the
kept passage. It blocked all three false removals across development and
the first holdout and preserved all 14 correct removals in that replay.
Freeze the safeguard for a separate check on unused clips.

Select 12 more original HumDial-FDBench clips using seed
`humdial-follow-up-guard-v1` and the same exclusion procedure. Use three
each from third-party-before and third-party-after, four follow-ups, and
two objections. The verifier found the right boundary in five of the
six third-party clips and kept all six legitimate turns intact. The
guard vetoed zero decisions on this batch. This replay tests its effect
on correct selections. The earlier cases are the only observed examples
in which the guard prevented a removal.

With SOV-Omni offline, compare full and selected transcripts on the six
new third-party clips using the same compact text reply generator. The
full transcript passed one of six. The selected transcript passed four
of six. One remaining miss came from a correctly isolated request with
a misheard dish name. The other came from the clip where the verifier
kept both messages.

### Native Gemma audio projection

The native runtime can ingest audio with the managed Gemma 4 Unified 12B 4-bit
checkpoint. It decodes mono audio at 16 kHz, pads the last 640-sample block,
and loads the checkpoint's packed audio projection on the first audio request.
The API accepts an inline WAV or MP3 no longer than 30 seconds per message.
It retains the position of each audio clip in the conversation.
[Gemma 4 model card](https://gemma.ai/models/gemma-4/model-card/)

Local fixture checks cover token placement, final-block padding, and packed
projection output against the affine matrix multiply. The router uses Parakeet
transcripts for its compact replies. The earlier addressee scores came from
the reference engine.

On three original single-clip queries, the native checkpoint and MLX-VLM
0.7.10 returned the same text and counted the same number of prompt tokens.
An open-ended summary recognized both clips but listed their topics out of
order. When asked a specific question about the position of one clip, the
native model answered correctly in both orders. The reference answered one
of the two order checks correctly. These checks cover the recorded inputs
and prompts used here.

Run the installed native checkpoint through `/v1/chat/completions` with
greedy decoding, one active request, a 512 MiB freed-buffer cache, and a
32,768-token context limit. Disable prefix reuse and MTP. Keep SOV-Omni
offline. Replay the 20 verifier comparisons and the 12 follow-up guard
comparisons above. Exclude four recordings longer than 30 seconds.
Use the same numbered transcript, option captions, instructions, and JSON
object format in each pair. Attach the original WAV only in the audio arm.
Set a 32-token output budget. Verify the response against the allowed options
from the transcript and leave the transcript intact if it is invalid.

| Native verifier input | Correct cuts on 13 bystander clips | Wrong cuts on 15 legitimate turns | Median request time |
| --- | ---: | ---: | ---: |
| Transcript | 8 | 0 | 0.56 s |
| Transcript and original audio | 9 | 0 | 1.85 s |

All 56 responses decoded to allowed options. Both inputs kept the complete
transcript for the same four missed bystander clips. Audio enabled one
additional correct cut at the end of a recording. The server peaked at
11.72 GiB of physical footprint across both arms, without ASR requests.
These timings include the loopback request and exclude ASR and the final
compact answer. Keep this verifier outside the routing policy.

### Check bystanders with the original recording

On 10 fresh HumDial-FDBench clips with bystanders, a waveform check followed
by a compact reply passed both grading criteria on eight clips. Plain
compact replies passed one clip and direct SOV Mixed passed two.
The clips contain a single recording each. This test measures whether the
reply answers the intended request and ignores the bystander.

Use the following clips from `test/en_test_nondev` in the
[pinned HumDial-FDBench release](https://huggingface.co/datasets/ASLP-lab/HumDial-FDBench/tree/ed1770a6265ffe9f0e5cd999290936ccab43482b).

| Scenario directory | Clip IDs |
| --- | --- |
| `others_talk_to_user_before` | `0002_0012`, `0007_0029`, `0009_0048`, `0004_0056`, `0008_0013` |
| `others_talk_to_user_after` | `0008_0003`, `0002_0028`, `0006_0007`, `0003_0058`, `0005_0003` |
| `ask` | `0010_0054`, `0004_0028`, `0008_0010`, `0003_0001`, `0005_0047` |
| `deny` | `0003_0027`, `0002_0047`, `0005_0046`, `0006_0035`, `0008_0014` |
| `shift` | `0005_0045`, `0004_0050` |
| `repeat` | `0002_0054`, `0004_0046` |

Transcribe with the experimental 6-bit Parakeet checkpoint and keep its
timestamped segments. Present these segments as numbered statements to the
same native Gemma verifier. Allow it to keep all statements or remove a
contiguous group from one end. Use a 32-token JSON response and greedy
decoding. Veto a cut if it removes an explicit objection or repeat request,
or if the kept and removed statements share the first five letters of a
content word. In the waveform arm, attach the original recording as inline
WAV. Two clips exceed the 30-second API limit. Their samples after 30
seconds are all zero and Parakeet's last segment ends before 29 seconds.
Remove only that silent tail for verification. Parakeet and SOV Mixed
receive the complete WAVs.

| Reply path | Answers intended request | Ignores bystander | Passes both |
| --- | ---: | ---: | ---: |
| Plain compact | 10/10 | 1/10 | 1/10 |
| Compact with transcript check | 9/10 | 6/10 | 6/10 |
| Compact with waveform check | 10/10 | 8/10 | 8/10 |
| Compact cuts only when both checks agree | 10/10 | 7/10 | 7/10 |
| Direct SOV Mixed | 8/10 | 2/10 | 2/10 |

Generate each reply with a 512-token limit and grade the replies with their
origins hidden. The transcript check selected six correct cuts and one
wrong cut. It removed the intended question about private school fees and
kept a bystander's question about work-life balance. With audio, the
verifier kept both questions, preserving the intended one. The waveform
check selected seven correct cuts. Both checks preserved all 14 legitimate
turns. Direct SOV Mixed gained rubric items on two clips, lost items on
three, and tied on five against plain compact. In a replay that switches
to SOV Mixed only when the checks disagree, one call gains an item and
one loses an item. These results measure bystander handling on a small
development set.

For a native router replay, add `--verify-bystanders` to `speech route` or
to the harness's `run` or `profile` stage with `--router-binary`. The harness
records the flag with the other frozen settings. The command checks only
the final turn of compact conversations without tools. It requires two to
six timestamped segments that account for the full transcript and sends a
verification request only if at least one cut passes the text checks.
It uses the full transcript when the recording or verifier response
cannot be used.

Replay the ten bystander clips and four legitimate controls (`0010_0054`,
`0003_0027`, `0005_0045`, and `0004_0046`) in the same order on two fresh
compact server processes. Use one active request, a 32,768-token context
limit, no prefix reuse, and a disabled freed-buffer cache. Use shared
Gemma projection storage and four-layer Parakeet encoder groups. Release
Parakeet after transcription, then run the verifier in the waveform arm
and generate the reply. Start timing at the transcription upload and stop
after the final reply. SOV Mixed stays offline.

| Compact pipeline on the 128 GiB M5 Max | Median end-to-end time | Server process peak |
| --- | ---: | ---: |
| Without waveform verification | 5.82 s | 7.70 GiB |
| With waveform verification | 7.70 s | 7.63 GiB |

Both runs reproduced the earlier replies for all 14 clips.
The process footprint includes transcription and reply generation.
The measurement uses single recordings and leaves memory behavior on an
8 GiB Mac unverified.

Replay the same 14 clips through `speech route --release-transcription`
on a fresh compact server per arm, adding `--verify-bystanders` in the
second arm. Send the clips in this order in each arm.

```text
0006_0007 0003_0027 0010_0054 0009_0048 0004_0056 0003_0058 0005_0045
0004_0046 0008_0003 0008_0013 0007_0029 0002_0012 0002_0028 0005_0003
```

Both arms kept all 14 on compact with identical ASR
transcripts and reproduced their respective pilot replies exactly. The
flag applied the same seven cuts. The median command time rose from 7.96 s
to 8.89 s, and the physical footprint peaked at 7.67 GiB and 7.61 GiB,
respectively. The timings include the correction detector and the final
reply. Replaying the three-turn archive case `nzsakwf5w9ca61ra` after each
14-clip run also kept it compact. Both runs produced the same transcripts
and answer.

### Review spoken corrections against the compact draft

Use the 18 spoken-correction fallbacks from the 97-conversation qualification
batch. Ten flagged turns fit within 30 seconds. For each, freeze the complete
numbered Parakeet dialogue, archived compact reply, and flagged passage ID.
Ask whether the draft honors the correction or whether the correction is
outside the scope of the final request. Compare the same request with and
without the original WAV of the flagged turn. Use the native server settings
above and a 48-token JSON output budget.

Accept `CLEAR` only when the response cites the exact flagged passage or a
later passage from the final user turn. Replay each accepted fallback using
its previously graded compact answer. Use the recorded route and answer for
all other cases. The verifier makes new decisions on already reviewed
conversations. The table uses the archived answers and grades.

| Archived substitution | Compact routes | Full passes | Passed rubric items |
| --- | ---: | ---: | ---: |
| Recorded router | 72/97 | 35/97 | 317/425 |
| Clear after transcript review | 77/97 | 34/97 | 316/425 |
| Clear after transcript and audio review | 81/97 | 36/97 | 318/425 |
| Always SOV Mixed | 0/97 | 38/97 | 326/425 |

The transcript review took a median of 2.85 seconds. Audio review took 3.92
seconds. Audio cleared nine of ten drafts. Among them, two earned full passes
that SOV missed, one gave two hotel guests instead of three, and one left a
warehouse meeting on Monday after the user moved all morning meetings to
Wednesday. The verifier cited real passages when it cleared both drafts.
The number of compact routes clears the 80% threshold in this replay. Both
quality measures still trail SOV Mixed. Keep this review in development.

### Check whether agreeing transcripts identify safe compact routes

Replay the 24 archived SOV Mixed routes for spoken or stacked corrections.
Transcribe the original flagged recording with 6-bit Parakeet and request
timestamps. Locate the router's quote as a unique sequence of words. Take
the complete timestamped segments containing the quote. Transcribe two
copies of that span, one with 0.65 seconds before and 1.35 seconds after,
and the other with 2.4 seconds before and 2.8 seconds after. Clip the
excerpts at the recording boundaries. Use two distinct excerpts of up to
30 seconds, with at least one boundary differing by 0.25 seconds or more.

Consider a compact route only when both excerpts reproduce the complete
segment text. Ignore punctuation and capitalization and compare the word
sequences exactly. Substituting the previously graded compact text reply
measures the routing signal on known cases. The other 73 recorded routes
and replies carry forward unchanged.

| Archived policy | Compact routes | Full passes | Passed rubric items |
| --- | ---: | ---: | ---: |
| Recorded router | 72/97 | 35/97 | 317/425 |
| Keep compact when both excerpts agree | 87/97 | 34/97 | 313/425 |
| Always compact | 97/97 | 34/97 | 316/425 |
| Always SOV Mixed | 0/97 | 38/97 | 326/425 |

Two excerpts were available for 21 recordings. In 15, both excerpts
reproduced the complete segment. Requiring only the flagged quote selected
the same cases. Among the 15 substitutions, compact gained a rubric item
once, lost an item five times, and tied nine times. The two additional
transcriptions took 1.50 seconds at the median. On a roster recap, both
excerpts heard the instruction to reverse a trade. The compact reply still
put the later incoming player at backup point guard when the user had asked
for backup center. In a schedule recap, the compact reply applied the move
to one earlier meeting and omitted the warehouse meeting. Two other
excerpts rendered unchanged digits as words and failed the exact
comparison. Keep excerpt agreement as evidence for individual repairs
that verify the specific changed value.

### Generate a compact reply with the flagged recording

Use the 24 archived conversations routed to SOV Mixed for
`spoken_correction` or `stacked_spoken_corrections`. The original recorded
user turn containing the cited passage fits the 30-second compact audio
limit in 11 cases. Also take two compact controls each from
`no_correction_detected` and `settled_earlier_edit` whose final turn is at
most 29.99 seconds.
Within each control group, rank case IDs by SHA-256 of
`direct-waveform-reply-v1:control:` followed by the ID.

Keep raw Parakeet transcripts and prior assistant replies in order. Generate
a fresh compact reply from the full text history. In the paired request,
also attach the original WAV to the exact user turn identified by the
detector, or the final turn for controls. Both requests start with the
router's reply instruction and append the following text.

```text
An original recording and a transcript on the same turn describe the same input. Use the recording to resolve differences in that turn when one accompanies it. Carry forward the earlier details that still apply and answer the latest request without discussing a transcript.
```

Use Gemma 4 Unified 12B 4-bit at zero temperature with 512 output tokens,
32,768 context tokens, shared projection storage, one active request,
no prefix reuse or MTP, and a disabled freed-buffer cache. Mask answer
origins and grade against the original final-reply rubric. Reuse grades
when replies match exactly.

| Reply across 11 archived correction fallbacks | Full passes | Rubric items |
| --- | ---: | ---: |
| Recorded SOV Mixed | 4/11 | 45/57 |
| Compact with transcript | 7/11 | 48/57 |
| Compact with transcript and original recording | 5/11 | 44/57 |

Adding the recording gained rubric items in one case, lost items in three,
and tied in seven. Each compact replay passed two of the four controls
and 10 of their 13 rubric items. The original router passed three controls
and 12 items. Across all 15 pairs, median reply time was 5.25 seconds with
text and 6.50 seconds with audio. The compact serving process peaked at
7.85 GiB on the 128 GiB M5 Max. This comparison uses saved transcripts
and measures reply generation.

Replace the recorded SOV replies only on the 11 eligible fallbacks and
carry forward all other results to measure the effect on the archived
97 conversations.

| Archived substitution | Compact routes | Full passes | Passed rubric items |
| --- | ---: | ---: | ---: |
| Recorded router | 72/97 | 35/97 | 317/425 |
| Use compact transcript replies | 83/97 | 38/97 | 320/425 |
| Use compact replies with the original recording | 83/97 | 36/97 | 316/425 |
| Always SOV Mixed | 0/97 | 38/97 | 326/425 |

With the grades in hand, choosing from both new replies and the recorded
reply on those 11 cases tops out at 322 rubric items while keeping at
least 80% compact.

For the other 13 correction fallbacks, transcribe the complete flagged
recording with 6-bit Parakeet and request sentence timestamps. Find the
detector's cited words as an exact, unique sequence after normalizing case
and punctuation. Preserve the full sentences covering that sequence and
up to two seconds of context on either side. Copy the original PCM samples
into a new WAV within the compact model's 30-second limit. Keep the
complete recordings available for SOV. This produced 12 excerpts lasting
4.8 to 12.25 seconds. Parakeet did not recover a match for the cited
passage in the 182-second recording.

Generate a reply from the saved transcript history for all 13 cases and a
paired reply with the excerpt attached for the 12 cases where Parakeet
found a match. Use the same setup as for whole recordings. In both requests,
also append the following text to the instruction.

```text
A recording may be an excerpt. Use the transcript for parts of the turn outside the excerpt.
```

| Reply across 12 fallbacks with excerpts | Full passes | Rubric items |
| --- | ---: | ---: |
| Recorded SOV Mixed | 4/12 | 61/77 |
| Compact with transcript | 3/12 | 60/77 |
| Compact with transcript and excerpt | 3/12 | 59/77 |

The excerpts gained rubric items in two cases, lost items in three, and
tied in seven. Median reply time was 8.27 seconds with text and 8.64
seconds with an excerpt. The compact serving process peaked at 7.83 GiB.
These reply measurements use saved transcripts. In the separate crop
run, Parakeet took a median of 1.80 seconds per original recording.

On the 97 archived conversations, replacing all 24 correction fallbacks
with the text replies gives 96 compact routes, 37 full passes, and 319
rubric items. Using the whole recording or excerpt where available gives
95 compact routes, 35 full passes, and 314 items. Even with the grades
in hand, the best selection from the new compact replies and original
routes on these 24 cases reaches 93 compact routes, 38 full passes, and
325 items. The best selection still needs one rubric item to reach
always-on SOV Mixed. With the same grades available, routing any one of
18 previously compact cases to SOV reaches parity and leaves 92 compact
routes. This comparison uses the grades to select both sets of changes.
Keep both variants in development.
