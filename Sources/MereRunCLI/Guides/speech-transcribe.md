# Speech Transcribe

## Purpose

Transcribe or translate speech from a WAV file using native ASR backends. Auto mode prefers Parakeet for transcription and Qwen for translation. Select Whistle, Nemotron Transcribe, SOV-Transcribe-1, and Cohere Transcribe 2 explicitly.

## Required models

- `speech-asr-parakeet-tdt-0.6b-v3` for default MLX transcription. The standalone Core ML
  artifact replaces it when `--provider coreml` is selected.
- `speech-asr-qwen3-1.7b-8bit` for quality-first transcription and translation.
- `speech-asr-whistle` for native packed CQ2/CQ4 transcription in seven European languages.
- `speech-asr-cohere-transcribe-2-nano` or `speech-asr-cohere-transcribe-2` for file transcription in 14 languages with word timestamps.
- `speech-asr-nemotron-35-transcribe` for Nemotron 3.5 Transcribe with
  4-bit routed experts (25.09 GB). `speech-asr-nemotron-35-transcribe-bf16` is
  the original BF16 checkpoint (67.5 GB). Both require `--accept-model-license`.

## Install and check

```bash
mere.run model pull speech-asr-parakeet-tdt-0.6b-v3
mere.run model pull speech-asr-qwen3-1.7b-8bit
mere.run speech transcribe --help
```

## Parameters

- positional audio: input WAV, 16 kHz recommended.
- `--output`, `-o`: optional transcript path.
- `--model`, `-m`: model id or local model path.
- `--backend`: `auto`, `parakeet`, `qwen`, `whistle`, `nemotron`, `sov`, or `cohere`.
- `--provider`: Parakeet encoder provider, `mlx` or `coreml`. The default is
  `mlx`. Core ML requires explicit `--backend parakeet` selection.
- `--coreml-encoder`: Mere-built Parakeet Core ML artifact directory.
  This option is required with `--provider coreml`.
- `--task`: `transcribe` or `translate`. Translation runs Qwen3-ASR and
  always produces English, whatever language the audio is in; `--language`
  has no effect with it.
- `--language`: optional language hint.
- `--cohere-mode`: `verbatim` by default or `clean` to remove disfluencies. `--backend cohere` selects Nano by default.
- `--max-tokens`: Generation cap for Qwen, Whistle, Nemotron, SOV, and Cohere, default `448`.
  Whistle caps it at 318 per window. Raise it for long Nemotron recordings.
  Parakeet ignores it.
- `--stream`: streaming ASR mode using the selected backend. A local
  `--model` folder runs its own backend whatever the `--language` hint says.
- `--stream-chunk-ms`: audio feed chunk size for streaming.
- `--stream-decode-ms`: decode interval for streaming.
- `--timestamps`, `--no-timestamps`: include Parakeet alignments, Cohere word times, or estimated Whistle word times.
  Qwen and streaming output carry no word alignments.
- `--beam-size`, `--decoder-depth`, `--keyword`, `--whistle-weights`: Whistle decoding controls.
  See `guide --model speech-asr-whistle`.
- `--quiet`, `-q`: suppress progress.

## Usage patterns

- Start with `--backend auto`.
- Use `--backend parakeet` for normal transcription where speed matters.
- Nemotron Transcribe is selected explicitly by `--backend nemotron` or a
  Nemotron `--model`, and that choice wins over the translation and language
  rules. It transcribes, or translates to English with `--task translate`. It
  rejects `--stream` and produces no timestamps or speaker timelines.
- Whistle is selected explicitly by backend or model ID. It rejects translation,
  unsupported language hints and Core ML. On Linux, set `MLX_USE_CUDA_GRAPHS=0`
  before starting the process; see `guide --model speech-asr-whistle`.
- Use `--provider coreml` with a verified Mere-built hybrid artifact. It uses
  Core ML for the encoder and TDT decoder, so the full managed MLX checkpoint
  is not required. Non-streaming files are processed in 15-second windows with
  two seconds of overlap. The decoder processes as many as 16 windows in
  parallel, and matching aligned tokens are reconciled at each boundary.
- For the other backends, the choice comes from, in order: an explicit Nemotron
  backend or model, `--task translate` (Qwen), a
  `--language` Parakeet's router does not recognize (Qwen), an explicit
  `--backend`, the `--model`'s own backend, and otherwise Parakeet. Live
  transcription follows the same policy.
- A flag the choice overrules has no effect, and a managed model of the other
  backend is replaced by the chosen backend's default. The CLI prints a
  `Warning:` line for each, and for any option the chosen backend ignores.
- Use `--task translate` to get an English translation of speech in another
  language. Qwen3-ASR's model card documents recognition only; mere.run asks
  the model for the translation in its prompt, so review the result.
- Use `--language en` or another language hint when the audio is short or ambiguous.

## Examples

```bash
mere.run speech transcribe ./meeting.wav --backend auto --output ./meeting.txt
```

```bash
mere.run speech transcribe ./short.wav \
  --backend parakeet \
  --provider coreml \
  --coreml-encoder /path/to/parakeet-coreml
```

```bash
cat ./audio.pcm | mere.run speech transcribe - \
  --stream \
  --backend parakeet \
  --input-format pcm-s16le \
  --sample-rate 16000 \
  --jsonl
```

```bash
mere.run speech transcribe ./spanish.wav --task translate
```

```bash
mere.run model pull speech-asr-nemotron-35-transcribe --accept-model-license
mere.run speech transcribe ./interview.wav --backend nemotron --max-tokens 4096
```

## Iteration tips

- Clean or normalize audio before changing model settings.
- Disable timestamps when you only need prose.
- For streaming demos, tune chunk and decode intervals together.

## Troubleshooting

- Streaming backpressure errors: pace PCM input in real time and keep no more
  than five seconds queued.
- Bad transcript on noisy audio: preprocess audio or try the other backend.
- `Warning: --backend parakeet has no effect with Qwen3-ASR`: translation, and
  a `--language` Parakeet's router does not recognize, always run Qwen; drop
  `--backend parakeet`, or use `--backend qwen`.
- Core ML is requested for streaming: remove `--provider coreml`; the first
  Core ML milestone supports file transcription only.
- Unexpected text near a Core ML window boundary: compare the same file with
  `--provider mlx` and retain both outputs as qualification evidence.

## Sources

- [Speech transcribe implementation](https://github.com/sawfwair/mere-run/blob/main/Sources/MereRunCLI/Commands/SpeechTranscribeCommand.swift)
- [MLX Parakeet checkpoint](https://huggingface.co/mlx-community/parakeet-tdt-0.6b-v3)
- [NVIDIA Parakeet source checkpoint](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3)
- [Qwen3-ASR checkpoint](https://huggingface.co/mlx-community/Qwen3-ASR-1.7B-8bit)
- [Nemotron 3.5 Transcribe INT4 checkpoint](https://huggingface.co/Sawfwair/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-MLX-4bit)
