# Music runtime

To compose a track, start with a description or lyrics. To work with a
recording, you can separate the vocals from the instruments, arrange a
cover in another genre, or transcribe individual parts to Musical Instrument
Digital Interface (MIDI) files. Transcriptions include tempo, meter, and key.

The music commands run locally in Swift and MLX. For live control, connect a
MIDI controller and adjust Magenta RT2 as it plays. MiniMax Music 3 uses a
language model, residual vector quantization (RVQ), a flow transformer, and a
stereo vocoder.

See the [YuE2 test results](./yue2-qualification) for comparisons with the
released weights, stage reuse, and measurements from a six-minute track on
an M5 Max.

## Commands

| Command | What it does |
| --- | --- |
| `mere.run music ace` | Generate music or an ABC score from a local ACE Music V1 Flash checkpoint. |
| `mere.run music ace-examples` | Browse the 200 built-in song prompts. |
| `mere.run music ace-serve` | Queue songs and stream audio over a local HTTP API. |
| `mere.run music generate` | Generate audio from a music prompt. |
| `mere.run music yue2` | [Plan, inspect, replay, or serve score-conditioned songs](#reuse-a-yue2-stage). |
| `mere.run music analyze` | Analyze source audio with ACE-Step audio understanding. |
| `mere.run music serve` | Keep an ACE-Step or MiniMax Music 3 pipeline resident behind a local generation API. |
| `mere.run music train-adapter` | Train a reloadable ACE-Step LoRA or LoKr adapter. |
| `mere.run music accompany` | Add Magenta RealTime 3 accompaniment to a file or live input. |
| `mere.run music realtime` | Run Magenta RealTime 2 music generation with stdin or CoreMIDI steering. |
| `mere.run music separate` | Separate stems or restore audio with native BS/MelBand RoFormer and DeFormer models. |
| `mere.run music transcribe` | Transcribe a full music mix into instrument-separated MIDI with MuScriptor. |

In Studio, open **Music** and choose a task. To start, stop, or check a
music server, open **Server > Music**.

| Task | What you can do |
| --- | --- |
| **Compose** | Create or edit a song, supply a reference, adjust quality and planning, rank takes, and combine adapters. Export stems, timed lyrics (LRC), a recipe, or a project for a digital audio workstation (DAW). |
| **Analyze** | Inspect the musical features of a recording. |
| **Transcribe** | Choose instruments for MuScriptor and inspect the MIDI notes in a piano roll. |
| **Realtime** | Play Magenta, switch between two prompts, and steer the performance with MIDI. |
| **Train** | Inspect a dataset, train a LoRA or LoKr adapter, and compare runs and metrics. |
| **Separate** | Isolate or restore tracks and listen to each stem separately. |

For individual commands, use the Command Console. The Studio tests check
each CLI option against `mere.run catalog --json`.

## ACE Music V1 Flash

[Carbon Copy](https://mere.run/showcase/#song) started with eight lines of lyrics. Download the
recording, lyrics, and ABC score to try a new arrangement. To film the
chorus, use the same WAV file with [LTX 2.5 Full](./video.md#generate-video-from-source-audio).

`mere.run music ace` uses the native Swift/MLX runtime for
[ACE Music](https://acemusic.ai) V1 Flash. Review the
[Community License Agreement](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE)
before downloading the checkpoint. Keep the released
[`lm/`, `dit/`, and `decoder/`](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/tree/5d871e9)
subdirectories together. For DSpark, include `drafter/`. Set `--draft-tokens 4`
for music and `--draft-text-tokens 7` for plans and scores.

```bash
mere.run music ace "Fingerpicked acoustic guitar with brushed drums" \
  --model ./ACE-Music-V1-Flash --output ./song.wav \
  --duration 45 --seed 42 --play --session ./my-song --accept-model-license
```

On macOS, `--play` starts playback as soon as the first segment is ready. Use `--lyrics-file` for lyrics. `--output` accepts WAV, FLAC, MP3,
or ABC. FLAC and MP3 export uses FFmpeg. An ABC destination runs only the
score planner. Studio exposes the generation, examples, and server commands
in the Command Console.

To [make a video from the song](./video.md#generate-video-from-source-audio),
pass the WAV file to `mere.run video generate --audio`. LTX 2.5 Full uses
the section you choose for both the motion and the soundtrack.

| Workflow | Options |
| --- | --- |
| Browse or render a built-in prompt | `music ace-examples --language en --json`, or `music ace --example 009 …` |
| Generate audio and save the score | `--abc --score-output song.abc` |
| Render a supplied or edited score | `--score-file song.abc` |
| Cover a recording | `--cover source.wav --transcriber-model music-sheetsage2`. Add `--full-score` to keep its harmony. SheetSage2 and MERT2 have separate noncommercial terms. |
| Configure inference | `--solver ab3\|euler\|euler50`, `--steps`, `--guidance`, and `--settings settings.json` for per-stage sampling. |
| Pause and resume | Give a new `--session` directory and a `--pause-file`. Creating the marker pauses at the next safe point. Remove it and pass `--session DIR --resume` without a prompt. |
| Retake from a completed session | `--retake DIR --at 20 --session NEW-DIR --seed 43`. PCM before the cut stays intact and the following audio crossfades into the new take. |

The settings file accepts `planSampling`, `scoreSampling`, and `musicSampling`.
Each sampler accepts `temperature`, `topK`, `topP`, `repetitionPenalty`, and
`repetitionWindow`. For example:

```json
{
  "musicSampling": {
    "temperature": 0.9,
    "topK": 80,
    "topP": 0.95,
    "repetitionPenalty": 1.2,
    "repetitionWindow": 50
  },
  "solver": "ab3",
  "guidance": 1.3,
  "redoFrames": 16
}
```

To browse prompts without loading a checkpoint, run the first command.
After reviewing the license and downloading the checkpoint, run the second
command to start a persistent queue.

```bash
mere.run music ace-examples --language en --json
mere.run music ace-serve --model ./ACE-Music-V1-Flash --output ./ace-jobs \
  --accept-model-license
```

The service binds to `127.0.0.1:8083` by default.
Use `POST /v1/jobs` with JSON such as `{"caption":"Warm jazz trio","duration":45}`.
The optional `options` object takes the same settings as the CLI.

- `GET /v1/jobs` lists jobs and `GET /v1/jobs/{id}` reports status.
- `POST /v1/jobs/{id}/pause`, `/resume`, and `/cancel` control a job.
- `POST /v1/jobs/{id}/retake` takes `{"at":20,"seed":43}` and creates a new job.
- `GET /v1/jobs/{id}/pcm?offset=0` returns up to one second of stable 48 kHz interleaved stereo float32 PCM. Pass the `X-ACE-Next-Frame` response value as the next offset.
- `GET /v1/jobs/{id}/audio` downloads the completed WAV. `/score` returns ABC when available.
- `GET /v1/examples` lists the built-in examples.

Jobs and generation stages are saved under the supplied directory. Paused
jobs reuse confirmed music tokens and saved render windows. The service
resumes interrupted jobs on request.

## Model families

- `music-acestep-1.5-turbo`
- `music-acestep-xl-turbo`
- `music-acestep-xl-turbo-lm4b`
- `music-acestep-xl-sft`
- `music-acestep-xl-base`
- `music-acestep-lm-1.7b`
- `music-acestep-lm-4b`
- `music-minimax-music3`
- `music-yue2` (experimental)
- `music-magenta-rt2-small`
- `music-magenta-rt2-base`
- `music-muscriptor-small`
- `music-muscriptor-medium`
- `music-muscriptor-large`
- `music-separate-bs-roformer-viperx-1297`
- `music-separate-bs-roformer-4stem`
- `music-separate-mel-roformer-dereverb`
- `music-separate-mel-roformer-denoise`
- `music-separate-deformer-s`
- `music-separate-deformer-m`
- `music-separate-deformer-paper`
- `music-separate-deformer-paper-adv`

## Options each model uses

`music generate`, `music separate`, and `music serve` check the command line
against the selected model before admission, download, or load. The model comes
from `--model`; for ACE-Step, `--checkpoints-root` and `--decoder-subdirectory`
choose the checkpoint first, and a local root is identified from its files. With
`MERERUN_MUSIC_ACESTEP_ROOT` set, a managed ACE-Step ID loads that root's
checkpoint, and the check follows what the root holds. An
option the model rejects fails with one message that names the model and the
models that take the option. An option the model accepts but never reads prints
a `Warning:` line on stderr, and the run continues. For example, ACE-Step Turbo
always runs guidance 1, so another `--guidance-scale` only warns.

- ACE-Step Turbo and SFT run text-to-music, repaint, cover, and cover-nofsq;
  extract, lego, complete, and `--stems` need `music-acestep-xl-base`.
- MiniMax Music 3 and YuE2 accept an ACE-Step or Magenta RT2 option only at
  its default, which warns because it has no effect; any other value fails.
  Both cap `--duration` at 360 seconds and run one candidate.
- Magenta RT2 rejects lyrics, `--seed`, `--steps`, and the ACE-Step guidance
  and diffusion controls, and ignores the export, recipe, and ACE-Step
  planning options.
- Each separation model accepts the `--overlap` values that divide its chunk
  size: 352,800 samples for ViperX, dereverb, and denoise, 485,100 for
  four-stem, and 176,400 for DeFormer. DeFormer also accepts `--dtype bfloat16`.

To see the decision without running anything:

```bash
mere.run catalog resolve -- music generate "song" --model music-yue2 --instrumental
```

## Guides

Music guidance follows the command/cookbook shape used by the rest of
`mere.run`: choose the command first, and then focus the guide with a model ID.

```bash
mere.run guide music generate --model music-acestep-1.5-turbo
mere.run guide music generate --model music-acestep-xl-turbo
mere.run guide music analyze --model music-acestep-xl-turbo-lm4b
mere.run guide music generate --model music-minimax-music3
mere.run guide music generate --model music-yue2
mere.run guide music generate --model music-magenta-rt2-small
mere.run guide music separate --model music-separate-bs-roformer-viperx-1297
mere.run guide music transcribe --model music-muscriptor-medium
```

There is no separate `ace-step` guide topic. ACE-Step text-to-music, covers,
style-transfer covers, and source-audio understanding are documented under
`music generate` and `music analyze`, because those are the public CLI surfaces.

## Typical workflow

These commands cover each model family. Later sections explain the options
they use.

```bash
swift run mere.run music generate \
  "upbeat electronic groove" \
  --output ./track.wav

swift run mere.run model pull music-minimax-music3 --accept-model-license
swift run mere.run music generate \
  "slow-burn dream pop about leaving a familiar city and finding home" \
  --model music-minimax-music3 \
  --compose \
  --duration 180 \
  --lyrics-preflight strict \
  --performance-mode q8-lm \
  --sampling-tier fast \
  --output ./minimax-composed-song.wav

swift run mere.run music generate \
  "cinematic synth-pop, female lead, 118 bpm, wide guitars" \
  --model music-minimax-music3 \
  --lyrics-file ./lyrics.txt \
  --duration 30 \
  --minimum-duration 30 \
  --sampling-tier fast \
  --seed 7 \
  --memory-mode staged \
  --performance-mode q8-lm \
  --output ./minimax-song.wav

swift run mere.run music generate \
  "cinematic synth-pop, female lead, 118 bpm, wide guitars" \
  --model music-minimax-music3 \
  --lyrics-file ./lyrics.txt \
  --duration 30 \
  --flow-strategy overlap-average \
  --seed-strategy stage-separated-v1 \
  --output ./minimax-overlap-average.wav

swift run mere.run music serve \
  --model music-minimax-music3 \
  --memory-mode resident \
  --performance-mode q8-lm \
  --port 8080

curl http://127.0.0.1:8080/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"music-minimax-music3","instructions":"cinematic synth-pop, female lead","input":"[Verse]\nNeon on the avenue","max_new_tokens":750,"sampling_tier":"fast","seed":7}' \
  --output ./minimax-speech-route.wav

swift run mere.run music generate \
  "dream-pop cover with soft vocals" \
  --source-audio ./song.mp3 \
  --analyze-source-audio \
  --audio-cover-strength 1.0 \
  --output ./cover.wav

swift run mere.run music generate \
  "modern reggaeton dance club remix, 96 bpm dembow rhythm, syncopated kick-snare groove, punchy 808 sub bass, bright Latin percussion" \
  --model music-acestep-xl-turbo \
  --source-audio ./song.mp3 \
  --analyze-source-audio \
  --audio-cover-strength 0.20 \
  --cover-noise-strength 0.0 \
  --output ./reggaeton-cover.wav

swift run mere.run music analyze ./song.mp3 \
  --model music-acestep-xl-sft \
  --lm-model music-acestep-lm-1.7b \
  > ./song-analysis.json

swift run mere.run model pull music-acestep-xl-turbo
swift run mere.run music generate \
  "cinematic synth pop with bright vocal harmonies" \
  --model music-acestep-xl-turbo \
  --output ./xl-track.wav

swift run mere.run model pull music-acestep-lm-4b
swift run mere.run music generate \
  "arena-scale rock anthem with stacked vocals" \
  --model music-acestep-xl-turbo \
  --use-lm \
  --lm-model music-acestep-lm-4b \
  --output ./xl-lm4b-track.wav

swift run mere.run music realtime \
  "ambient modular synths with brushed drums" \
  --model music-magenta-rt2-small \
  --duration 4 \
  --output ./live.wav \
  --no-play

swift run mere.run model pull music-muscriptor-medium --accept-model-license
swift run mere.run music transcribe ./song.mp3 --output ./song.mid

swift run mere.run model pull music-separate-bs-roformer-viperx-1297
swift run mere.run music separate ./song.mp3 --output-dir ./song-stems

swift run mere.run model pull music-separate-bs-roformer-4stem
swift run mere.run music separate ./song.mp3 \
  --model music-separate-bs-roformer-4stem \
  --output-dir ./song-4stems

swift run mere.run model pull music-separate-mel-roformer-dereverb
swift run mere.run music separate ./room.wav \
  --model music-separate-mel-roformer-dereverb \
  --output-dir ./room-restored

swift run mere.run model pull music-separate-mel-roformer-denoise
swift run mere.run music separate ./noisy.wav \
  --model music-separate-mel-roformer-denoise \
  --output-dir ./noise-restored
```

## MiniMax Music 3

MiniMax Music 3 defaults to `--flow-strategy sequential` and
`--seed-strategy legacy`. Use `--compose` to plan the song locally before
generating the audio.

1. The composer plans the timing of each section in bars.
2. It uses the plan to write a three-part caption and lyrics. If you provide
   `--lyrics` or `--lyrics-file`, it keeps your words exactly. For an
   instrumental track, `--instrumental` keeps only the section tags.

The composer writes structured JSON and can make one correction per step
if validation fails. It unloads before MiniMax loads. Check
`<output>.composition.json` for the plan, final inputs, model ID, and lyrics
check. The generation recipe includes the same information.
To use only a composer you already have, add `--require-composer-installed`.

Use `--duration` to set the maximum length. MiniMax can stop earlier. If
you set a minimum duration, the model waits until then to emit the
end-of-sequence token.

Before the checkpoint loads, `--lyrics-preflight warn` flags sparse lyrics,
missing sections in long songs, unsupported tags, and sections that don't fit
the plan. The check leaves the minimum duration unchanged. Use `strict` to
stop on any issue or `off` to skip the check.

The default `--performance-mode optimized` keeps the global language model and
residual-depth decoder in BF16. `q8-lm` and `q4-lm` quantize only the global
language model while preserving BF16 depth codebooks and are the preferred
quantized experiments. Legacy `q8` and `q4` continue to quantize both
autoregressive components for compatible maximum compression. Recipes and
profiles record the resolved precision of each component.

The experimental
`overlap-average` strategy denoises one song-length latent and averages the
velocities from overlapping flow windows at every Euler step; it then decodes
the long latent in bounded DAV chunks. `stage-separated-v1` derives stable,
independent autoregressive and flow random streams so changes in one stage do
not perturb the other. The default solver remains Euler with CFG active across
every autoregressive frame and flow step. `--flow-solver ab2` uses Euler for its
first update and second-order Adams-Bashforth thereafter;
`--ar-cfg-frames 50` switches later autoregressive decoding to the conditional
row; `--flow-cfg-end 0.4` does the same after 40% of flow steps. These are
opt-in A/B controls, not quality or speed presets. Schema 7 recipe JSON and
schema 3 profiles record solver, guidance, performance mode, and resolved LM
and depth precision. The speech-compatible HTTP route accepts
the corresponding `flow_solver`, `autoregressive_guidance_frames`,
`flow_guidance_end`, and `lyric_preflight` fields.

Optimized MiniMax modes periodically return completed autoregressive attention
buffers to MLX while preserving live KV state. This bounds unified-memory use
for long songs without changing seeded output. On an M4 Max, a matched forced
120-second Q8/draft render dropped from 110.20 GB to 23.78 GB peak physical
footprint with a byte-identical float32 WAV; its autoregressive stage changed
from 144.75 to 151.05 seconds. Process RSS alone does not include this Metal
footprint, so long-form memory validation must use the macOS physical-footprint
counter.

On the same 120-second fixture, sequential and overlap-average flow measured
454.31 and 464.38 seconds. Keep `sequential` as the performance default;
`overlap-average` is available for explicit continuity experiments rather than
as an acceleration preset.

Every MiniMax result is checked before export for non-finite samples, silence,
implausible peaks, and a near-missing stereo channel. The recipe records RMS,
peak, sample count, and stereo-collapse fraction. These checks fail generation
instead of saving a corrupted long-form render.

## YuE2 score-conditioned songs

YuE2 generates a score, semantic music tokens, and a 48 kHz stereo waveform
with native Swift/MLX. Both model components use CC BY-NC 4.0. Review their
terms before installing:

```bash
mere.run model pull music-yue2 --accept-model-license
mere.run music generate "English piano pop, warm alto, soft drums" \
  --model music-yue2 \
  --lyrics-file ./lyrics.txt \
  --duration 60 \
  --output ./song.wav
```

The default full-score mode saves `song.abc` alongside the WAV and recipe.
Use `--score-mode melody` for melody-only planning, or `--score-mode off` for
direct generation. To supply an edited score, use `--abc-file ./score.abc`.
Generation creates a complete recording; it does not edit regions of an input
waveform. `--instrumental` transfers the vocal melody into the instrumental
score voice. `--stages-output` retains reusable score, semantic, and acoustic
stages.

### Reuse a YuE2 stage

Save the following request as `request.json`. Run `validate` to check the
settings and see the defaults before loading any weights.

```json
{"style":"gentle piano instrumental","instrumental":true,"seed":42}
```

Use a new directory for each stage. Each command reads the result of the
previous stage, so you can stop and resume without generating another score.

```bash
mere.run music yue2 validate request.json
mere.run music yue2 plan --request request.json --output ./score-stage
mere.run music yue2 semantic ./score-stage --output ./semantic-stage
mere.run music yue2 synthesize ./semantic-stage --output ./acoustic-stage
mere.run music yue2 inspect ./acoustic-stage
mere.run music yue2 decode ./acoustic-stage --output ./piano.wav
```

`inspect` checks a saved stage without loading a model. `decode` needs only the
decoder to render the saved latents. To change notes, copy and edit the ABC
score, then supply it to a new run with `music generate --abc-file`. Keep
the original stage files intact so their hashes still match.

### Transcribe or cover a recording

SheetSage2 transcribes audio into a score. Review its terms before running
the pull command. Use your own recording as `source.wav`. `transcribe` saves
the analysis and score. `cover` starts from the recording and uses the
style in `request.json` to generate a new performance.

```bash
mere.run model pull music-sheetsage2 --accept-model-license
mere.run music yue2 transcribe ./source.wav --melody-only --output ./transcription
mere.run music yue2 cover ./source.wav --request request.json --output ./cover
```

If you already have a two-voice YuE2 score, you can move the vocal melody
to the instrumental part without transcribing the recording again.

```bash
mere.run music yue2 instrumentalize ./song.abc --output ./instrumental.abc
```

SheetSage2 uses overlapping audio windows. The released weights passed checks
on a known melody and a six-minute recording. Check the resulting notes and
timing on your material before relying on the transcription.

### Run a batch or serve YuE2

Save one job per line in `requests.jsonl`. Give each job a unique ID.

```jsonl
{"id":"piano-1","request":{"style":"solo piano","instrumental":true,"seed":42}}
{"id":"piano-2","request":{"style":"solo piano","instrumental":true,"seed":43}}
```

```bash
mere.run music yue2 batch ./requests.jsonl --output ./batch-runs --validate-only
mere.run music yue2 batch ./requests.jsonl --output ./batch-runs
```

The first pass checks the input without creating output files. The second
prints one JSON result per line. Check each result because a failed job
doesn't stop subsequent jobs.

To copy an installed pipeline for offline use, export it to a new directory.
On the destination Mac, pass the directory to `--model`. To accept queued
requests on this Mac, start the local server.

```bash
mere.run music yue2 export --output ./offline-yue2
mere.run music yue2 serve --output ./server-runs --port 8082
```

Send a single request like `request.json` to `POST /v1/jobs`. Use the returned
ID with `GET /v1/jobs/{id}` to check progress or `POST /v1/jobs/{id}/cancel`
to stop a job. The server retains stage files on disk. Its job status resets
when you restart the process.

### Qualification limits

This path is experimental. Local numerical fixtures cover the native math.
The released checkpoints passed five bounded generation runs, including a
36.08-second vocal track that ended naturally and a byte-identical seeded repeat.
The vocal sample passed an owner listening review. The November 7 qualification
adds a six-minute stress run, stage replay, API cancellation, and an
owner-accepted instrumental excerpt. See the [qualification report](./yue2-qualification)
for memory measurements and a style-only planning failure. Broader listening
quality and smaller-device memory remain unqualified.
For controls, duration boundaries, and seed behavior, run
`mere.run guide music generate --model music-yue2`.

## Source separation and restoration

In [On the air](https://mere.run/showcase/#on-the-air), play
the original mix, then switch to **Voice** to hear what remains of the piano.
Download `radio.wav` to try the same recording on your Mac.

```bash
mere.run model pull music-separate-bs-roformer-viperx-1297
mere.run music separate radio.wav \
  --model music-separate-bs-roformer-viperx-1297 --output-dir parts
```

With ViperX 1297 BS-RoFormer, `music separate` decodes the source at
44.1 kHz stereo and writes `vocals.wav`, `instrumental.wav`, and
`separation.json`. The command subtracts the vocal estimate from the
decoded mix to get the instrumental track. It writes the JSON manifest to
stdout and progress messages to stderr.

The [RoFormer implementation report](../architecture/music-source-separation-roformer-report.md)
describes the original two-stem pipeline and its validation.

The `music-separate-bs-roformer-4stem` profile uses the same native
band-split graph with its separately pinned 384-dimensional, eight-layer
checkpoint. It writes `drums.wav`, `bass.wav`, `other.wav`, `vocals.wav`, and
`separation.json` in the checkpoint's published output order.

The MelBand profiles use a distinct 60-band native graph. Dereverb writes
`noreverb.wav`; denoise writes `dry.wav`. Each mask is scattered back to its
original STFT bins and averaged where mel bands overlap. The models share an
exact 684-tensor, 228,203,172-scalar geometry but retain different weight and
source-config hashes. The dereverb inference config publishes overlap `2`; the
denoise config publishes overlap `4`.

The accepted AEmotion Studio snapshot uses the MIT License and is pinned at
revision `d323194290f8488ea51814143806609bfbd7a1e5`. mere.run verifies the exact
model, upstream YAML, model-card README, and license hashes before loading.
Inference preserves each profile's published chunk geometry, centered
2,048-point STFT, 441-sample hop, DC filtering, 10% linear fades, and overlap
default. Use a higher valid `--overlap` for denser chunk blending at additional
compute cost, or `--dtype float32` for an all-float32 model path.

### Separate 12 parts with DeFormer

For the second mixer in [On the air](https://mere.run/showcase/#on-the-air),
we used `pocket.wav`, the jazz recording before we added the voice. We ran the
[Mac source build](https://github.com/sawfwair/mere-run/commit/f52e94ee0cdeface49f23bc342c60970e9bffe9c)
that includes DeFormer. The change landed after the 0.86.0 release.

Review the [noncommercial terms](https://huggingface.co/facebook/DeFormer/blob/5e8783ca563f997dc697bc10c0241a1e42d63ee7/LICENSE)
before downloading the weights.

```bash
mere.run model pull music-separate-deformer-m
mere.run music separate pocket.wav \
  --model music-separate-deformer-m --dtype bfloat16 --output-dir band
```

DeFormer writes a file for each part even if the source has no clear example
of that instrument. Listen to the bass, drums, and keys first. On this
recording, the keys measured about 30 dB louder than the pitched percussion.
The study lists the RMS level of every file.

## MuScriptor transcription

In the [audio-to-MIDI study](https://mere.run/showcase/#audio-midi), listen to the same passage
with and without instrument hints. Download both MIDI files and the Python
player to hear both arrangements.

MuScriptor predicts notes, instruments, and absolute event times. For MIDI
output, mere.run adds a native musical-context pass that estimates tempo and
beat phase from source-audio accents plus decoded note onsets, estimates meter
from the beat-accent cycle, and estimates key from duration-weighted pitch
classes. Standard tempo, time-signature, and key-signature events are embedded,
with the meter repeated at the first downbeat to establish the bar boundary,
without quantizing or moving notes. Use `--context-output` to inspect the
values, confidence scores, and beat positions as JSON, or
`--no-musical-context` for the legacy fixed-120-BPM writer.

MuScriptor treats `--chunk-batch-size` (default `4`) as an upper bound, not a
forced allocation. On Apple Silicon, the runtime subtracts active MLX
and cache allocations plus a reserve of the greater of 4 GiB or one-eighth of
physical memory. It estimates each requested chunk at
`numLayers * dim * 65,536 * max(1, beamSize)` bytes for bfloat16 and float16;
float32 doubles that lane estimate. A second, model-complexity-scaled limit
caps useful live beam lanes at 8 for the large checkpoint and 32 for medium and
small, so large with `--beam-size 4` uses at most two chunks together even when
memory allows more. This limit controls cross-chunk grouping. If one requested
beam is wider than the budget, its live-beam forwards are microbatched while
preserving the requested search width. The effective chunk group is selected
once after model load at transcription start. The memory clamp is skipped when
a unified-memory profile is unavailable, including non-Apple Linux hosts; the
model-complexity limit still applies. Explicit `--chunk-batch-size 1` always
preserves the lowest-memory single-chunk path. Persistent cache state still
scales with the requested beam width, so the policy reduces cross-chunk and
forward pressure but does not guarantee admission when one beam cannot fit.

The cap reflects a matched warm M4 Max 128 GB measurement with
`music-muscriptor-large`, 20 seconds/four chunks, beam size 4, and 64 maximum
tokens per chunk. The pre-batching baseline took 22.38 seconds at 11.15 GB peak
physical footprint. Chunk batch 1 took 4.70 seconds at 28.17 GB; chunk batch 2
had a 3.69-second median at 50.38 GB; and chunk batch 4 took 6.16 seconds at
87.48 GB. All JSON outputs had identical SHA-256 hashes. The adaptive
two-chunk path was therefore about 6.1x faster than baseline at about 4.5x the
peak footprint, while the four-chunk group was both slower and substantially
larger. Lower-headroom systems fall back to one chunk, which measured about
4.8x faster than baseline at about 2.5x its peak footprint.

Greedy and sampling pipelines feed selected tokens into the next model step. Beam
search packs live beams across the effective chunk group into as few bounded
forwards per step as the lane budget allows, keeps an independently forked
typed cache lane for every beam, and removes ended beams from later forwards.

## ACE-Step generation

For a short instrumental, try [In the pocket](https://mere.run/showcase/#score). The study includes a 24-second stereo WAV you can also use for transcription.

ACE-Step generation uses the upstream CLI turbo shift default (`--shift 3.0`)
and the native Haar DCW sampler correction (`double`, low `0.05`, high `0.02`)
before VAE decode. The XL turbo managed ID installs the 4B DiT decoder plus the
base ACE-Step VAE and Qwen3 text encoder; the `-lm4b` variant also installs the
optional 4B 5 Hz LM for `--use-lm` runs. ACE-Step cover/repaint/extract tasks
follow upstream and skip the 5 Hz LM phase so source-audio conditioning stays
faithful.

ACE-Step task routing is typed and checkpoint-aware. Turbo/SFT support
text-to-music, repaint, cover, and cover-nofsq; extract, lego, and complete are
accepted only for Base checkpoints. Unknown task names fail in argument
parsing, while incompatible checkpoint/task pairs fail before weight loading.
XL-SFT and XL-Base use the native continuous flow schedule, real conditional
and unconditional decoder batches, CFG/APG/ADG guidance intervals, velocity
norm/EMA stabilization, and Euler or Heun ODE integration. Turbo remains the
fast distilled path. Base uniquely enables extract, lego, and complete.

`--quality draft|song|final|edit` is model-aware. It selects checkpoint-safe
steps, sampler, guidance, LM planning policy, and automatic duration behavior.
The presets retain upstream's Euler sampler and disabled velocity controls;
explicit flags still override them. They generate one candidate because
upstream auto-scoring is disabled by default. `--candidates N` explicitly opts
into the local warm best-of-N path. The independently managed 1.7B planner is
the default; 4B is an explicit `--lm-model music-acestep-lm-4b` choice. Best-of-N
ranking checks finite samples, level, clipping, DC offset, crest factor,
spectral flatness, frame-energy movement, periodicity, time-varying spectral
structure, and tail continuity. This prevents loud stationary noise or a
prematurely dead ending from winning on level statistics alone.

### Shared execution and export

ACE-Step and MiniMax CLI and resident API requests share their model preparation
and execution operations. Each resident runtime retains its CPU and GPU streams
across requests and serializes model loading, planning, generation, and tensor
evaluation. Cancellation is checked between generation steps and during export;
a cancelled file export preserves any existing destination.

Music export uses `AudioCore` for explicit interleaved waveforms, fades, peak
normalization, nonfinite-sample replacement, clipping, and WAV encoding. WAV
files support PCM16, PCM24, and float32. File encoding writes bounded chunks to
a temporary file and atomically replaces the destination when complete. Recipe
`export_statistics` records replaced and clipped sample counts, applied fade
frames, normalization gain, input/output peaks, and output RMS before quantization.

Both resident endpoints accept an optional nested `export` object:

```json
{
  "export": {
    "format": "pcm24",
    "normalization": "peak",
    "target_peak_db": -1,
    "fade_in_ms": 5,
    "fade_out_ms": 20,
    "dither": true
  }
}
```

Add this object to an otherwise complete generation request. Omitted fields keep
the endpoint's defaults: ACE-Step uses PCM24, peak normalization at -1 dBFS,
5 ms fade-in, 20 ms fade-out, and dither. MiniMax's speech endpoint uses PCM16,
no normalization or fades, and no dither. Its sample rate remains 32 kHz unless
you set `sample_rate` to `44100`. Export settings are validated before inference.

Every ACE-Step generation writes 48 kHz stereo 24-bit WAV by default plus a
schema 5 reproducible recipe JSON. The recipe records exact checkpoint
repositories and immutable revisions, adapter hashes and scales,
original and planner-rewritten captions, lyrics/instruction, the exact planner
reasoning prefix, the final effective BPM, duration, key/scale, vocal
language and time signature, task/edit configuration, planner temperature,
top-k/top-p, repetition penalty, LM CFG scale, negative prompt, caption-rewrite policy, diffusion controls, candidate seeds and
technical scores, export policy, and input/output hashes.
When the 5 Hz LM is active, each candidate also records its semantic audio-code
count. The generation seed drives both LM sampling and diffusion.
`--export-format float32` preserves a floating-point master; `--daw-bundle`
adds candidates, extracted stems, synchronized lyric markers, and a portable
REAPER project.

Retakes use exact spherical noise interpolation between `--seed` and
`--retake-seed`. `--flow-edit` implements the upstream source/target velocity
difference field over a configurable normalized window, including Monte Carlo
forward-noise averaging and target-only finishing denoise. It is distinct from
repaint: repaint preserves audio outside a time range, while flow edit morphs
the whole source toward a new semantic target.

### Adapters

PEFT LoRA and LyCORIS LoKr adapters load natively with `--adapter`; multiple
files stack and may use one shared or per-adapter scale. LoKr uses factored
Kronecker evaluation instead of materializing full decoder deltas. Train either
format with `music train-adapter`; its objective matches ACE-Step flow
matching, and its output is directly reloadable by `music generate` or the
resident server. Adapter training writes the same durable `run_started`,
per-step loss/progress, `run_finished`, and `run_failed` event stream the
Studio's Train tasks read. You can reopen the recorded progress after an app
relaunch. Events begin before audio decoding and model loading, so preparation
failures also produce `run_failed` events. Cancellation stops at the next
preparation or training-step boundary and is checked before saving the adapter.
It does not roll back files already written.

Library callers use `ACEStepAdapterTrainingPlan.resolve` and
`ACEStepAdapterTrainingOperation.execute` for the same manifest preparation,
audio cropping, checkpoint discovery, and training path. Callers own machine
admission; the CLI retains its process-level reservation. These training events
remain separate from image and transcription run records.

### Resident server

`music serve` holds the complete pipeline and its adapters in memory. It
provides `GET /health`, `POST /v1/audio/music`, and serialized
`POST /v1/audio/music/batches`, with JSON/base64 or raw WAV responses. Binding
outside loopback requires a bearer token. The API mirrors the CLI controls for
checkpoint-aware tasks, quality, steps and scheduler, CFG/APG/ADG, retakes,
cover strength/noise, repaint, flow edit, reference audio, LM metadata and
sampling, complete-track classes, and tiled VAE decode. Song/final requests
without `duration_seconds` use the resident LM planner; every JSON result
returns `conditioning_metadata` with the values actually used. An explicit
`vocal_language` constrains both planner metadata and lyric formatting;
`metadata_language` remains a compatibility override. `GET /health` reports
the independently resolved `language_model_source` alongside the resident DiT.
Planner sampling fields use the same defaults and validation as the CLI:
`lm_temperature` defaults to `0.85`, `lm_top_k` to `0`, `lm_top_p` to `0.9`,
and `lm_repetition_penalty` to neutral `1.0`.
`lm_cfg_scale` defaults to upstream's `2.0`, and `lm_negative_prompt` defaults
to `NO USER INPUT`. CFG is applied only to the semantic-code phase; metadata
planning remains at `1.0` so guidance cannot distort the CoT text.

Batch items may select independent `candidates` values. The server serializes
them through the warm session, returns every ranked candidate and exactly one
selected winner per item, and rejects a request whose `model` does not match
the resident model. Batch responses are JSON; raw `response_format: "wav"` is
available on the single-generation endpoint.

### Repaint, covers, and analysis

Repaint is a real bounded edit, not a cover alias. `--repaint-start` and
`--repaint-end` produce the upstream 25 Hz latent mask. The requested span is
replaced by the checkpoint silence latent for conditioning, clean source
latents outside it are re-injected at the appropriate noise level during early
denoising, and latent crossfades soften both boundaries. After VAE decode the
runtime splices the original pre-VAE waveform back outside the edit span, with
a short waveform crossfade. `--repaint-mode` selects conservative, balanced,
or aggressive preservation; `--repaint-strength` tunes balanced mode.

For covers, `--analyze-source-audio` runs ACE-Step audio understanding before
the direct DiT cover pass. It converts the source audio to 5 Hz audio codes,
asks the LM for source BPM, key/scale, language, and time signature, and fills
only metadata fields you did not pass explicitly.

Use `music analyze` when you want that same ACE-Step audio-understanding result
as a standalone JSON artifact before deciding how to prompt a cover or remix.
It accepts the same ACE-Step model/checkpoint layout flags plus an optional
`--duration` prefix limit for fast probes.

For faithful covers, keep `--audio-cover-strength 1.0` and leave
`--cover-noise-strength` at its default `0.0`. For style-transfer covers, lower
`--audio-cover-strength` so the text prompt can steer genre, keep
`--cover-noise-strength 0.0` while exploring, and use `--reference-audio` for an
optional target-style/timbre example.

## Magenta RealTime 3 accompaniment

In the [piano study](https://mere.run/showcase/#score), a short electric piano part gives Magenta the timing for a bass line. Download both WAVs to compare them.

MRT3 follows the rhythm and harmony in an input audio stream and generates a
separate 48 kHz stereo accompaniment. Apple Silicon macOS runs inference
locally through the Magenta MLX and TensorFlow Lite runtime. Google's live
streaming table lists M2 Max, M3 Max, M4 Pro, and M5 Max for MRT3.

Pull the model to install its weights and the 158 MB native runtime. The runtime
is cached with your models. If the weights are already installed, pull the same
model again to install only the runtime. Review Google's terms before
installing the managed MLX export.

```bash
mere.run model pull music-magenta-rt3-base --accept-model-license
```

Generate a bass part from an existing recording:

```bash
mere.run music accompany --input-audio guitar.wav \
  --prompt "warm upright bass" --role bass --output bass.wav
```

Play along through the default macOS microphone or audio interface:

```bash
mere.run music accompany --live --duration 30 \
  --role bass+drums --output accompaniment.wav
```

Live mode plays the generated track by default. Select the input device in
macOS Sound settings and use headphones. Press Ctrl-C to finish and save the
capture early. Playback waits for at least 6,144 samples per channel and uses
the device-reported round-trip delay to align with the input. For a measured
offset, route the output to the selected input and pass `--calibrate` to
play a short timing tone before accompaniment. Live results include inference
time at p95 and the number of inference steps that take longer than 40 ms.
On 48 kHz mono and stereo inputs that supply planar float samples, live mode
reads directly from the audio device callback. If the device supplies capture
timestamps, results also show when a complete frame reached the runtime and
when inference began. With playback enabled, the results report playout misses,
capture-to-playout completion, and the round-trip estimate or measurement.

With `--interactive`, enter commands such as `role drums` or
`cfg-audio 1.0` while the model is running. The WAV contains the generated
track alone. Use `--style-audio reference.wav` in place of `--prompt` to guide the
style with a recording. Use `--model /path/to/export` for a local export that
preserves Google's `models/` and `resources/` layout.

## Magenta RT2 real-time steering

On Apple Silicon macOS, pull `music-magenta-rt2-small` or
`music-magenta-rt2-base` to install the model and its 133 MB native runtime.
Both models share the runtime in the model store. Pull an existing RT2 model
again to install its runtime without downloading the weights again.

The managed model layout contains exported `.mlxfn` models, matching state
files, and shared MusicCoCa and SpectroStream resources.

`--style-conditioning streaming` matches upstream's real-time C++ path by using
the coarsest MusicCoCa style tokens. `--style-conditioning full` uses all style
tokens, matching upstream's high-level Python `.mlxfn` generator more closely.

For interactive steering, pass `--interactive`. The command reads standard
input while it runs, paces generation in real time, and applies changes between
native frames:

```bash
swift run mere.run music realtime \
  "ambient modular synths" \
  --model music-magenta-rt2-small \
  --duration 30 \
  --interactive
```

Supported steering commands are `prompt <text>`, `style streaming|full`,
`temp <value>`, `topk <value>`, `mc <value>`, `notes <value>`,
`drums <value>`, `noteon <0-131>`, `noteoff <0-131>`, `onset 0|1`,
`drumless on|off`, `unmask <value>`, `seed <value>`, `reset`, `quit`, and
`help`.

On macOS, `music realtime` can also listen to CoreMIDI input. Use
`--list-midi-inputs` to find the source name or unique ID, then pass
`--midi-input` to map incoming note-on/note-off messages to the same Magenta
RT2 note controls used by stdin. Use `--midi-monitor` with `--midi-log-raw`
when checking a controller before loading Magenta RT2:

```bash
swift run mere.run music realtime --list-midi-inputs
swift run mere.run music realtime \
  --midi-monitor \
  --midi-input "OP-1 Bluetooth" \
  --midi-log-raw \
  --duration 30
swift run mere.run music realtime \
  "minimal synth pop, dry drums, tape-warped bass" \
  --model music-magenta-rt2-small \
  --duration 120 \
  --midi-input "OP-1 Bluetooth" \
  --midi-channel all \
  --midi-log-events \
  --midi-cc 1=temp:0.2:1.4 \
  --midi-cc 2=drums:0:2
```

`--midi-cc` mappings use `cc=target:min:max`. Supported targets are `temp`,
`topk`, `mc`, `notes`, `drums`, `drumless`, `unmask`, `seed`, and `onset`.
`--midi-log-events` writes parsed note and CC events to stderr during real-time
runs, while `--midi-log-raw` writes raw packet bytes. Prompt changes still use
stdin and may briefly stall while the prompt encoder runs; MIDI is intended for
notes and continuous controls.

## Runtime entry points

### CLI

- `Sources/MereRunCLI/Commands/MusicAnalyzeCommand.swift`
- `Sources/MereRunCLI/Commands/MusicGenerateCommand.swift`
- `Sources/MereRunCLI/Commands/MusicServeCommand.swift`
- `Sources/MereRunCLI/Commands/MusicTrainAdapterCommand.swift`
- `Sources/MereRunCLI/Commands/MusicRealtimeCommand.swift`
- `Sources/MereRunCLI/Commands/MusicSeparateCommand.swift`
- `Sources/MereRunCLI/Commands/MusicTranscribeCommand.swift`

### Runtime

- `Sources/MereRunMusic/ACEStep/ACEStepPipeline.swift`
- `Sources/MereRunMusic/ACEStep/ACEStepPipeline+Prompting.swift`
- `Sources/MereRunMusic/ACEStep/ACEStepPipeline+Generation.swift`
- `Sources/MereRunCore/ACEStep/ACEStepTask.swift`
- `Sources/MereRunMusic/ACEStep/ACEStepRepaint.swift`
- `Sources/MereRunMusic/ACEStep/ACEStepFlowEdit.swift`
- `Sources/MereRunMusic/ACEStep/ACEStepGenerationSession.swift`
- `Sources/MereRunMusic/ACEStep/ACEStepAdapter.swift`
- `Sources/MereRunMusic/ACEStep/ACEStepAdapterTrainer.swift`
- `Sources/MereRunCore/MagentaRT2/MagentaRT2Resources.swift`
- `Sources/MereRunMusic/MagentaRT2/MagentaRT2Renderer.swift`
- `Sources/MereRunMusic/MagentaRT2/MagentaRT2RealtimeSession.swift`
- `Sources/MereRunMusic/MuScriptor/MuScriptorTranscriber.swift`

## Reading order

Read the ACE-Step runtime in three phases:

1. `ACEStepPipeline.swift` for the public pipeline and orchestration.
2. `ACEStepPipeline+Prompting.swift` for prompt preparation and conditioning.
3. `ACEStepPipeline+Generation.swift` for the generation path.

See [ACE-Step validation](./acestep-validation.md) for immutable checkpoint
pins, parity coverage, installed-model evidence, listening review fixtures,
and measured performance.

## Contributor notes

- This is a native Swift/MLX path, not a Python bridge.
- The Magenta runtimes use C bridges built by
  `scripts/rebuild_magentart_xcframework.sh` and
  `scripts/rebuild_magentart3_xcframework.sh`. Each uses the MLX version
  compatible with its published checkpoints. `MagentaRuntime.swift` pins the
  native library and Metal shader by SHA-256. Pulls cache these files in
  `.runtimes/magenta` under the active model store.
  Publish each pinned file under
  `releases/runtimes/magenta/<runtime>/<sha256>/<path>` in the release bucket.
- Model resolution and storage follow the same canonical public rules as the
  rest of the repository.
