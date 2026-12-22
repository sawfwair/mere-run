# Cohere Transcribe 2 and Nano

`speech-asr-cohere-transcribe-2` and `speech-asr-cohere-transcribe-2-nano`
transcribe audio files locally with the original BF16 weights on MLX. Both
support automatic language detection and word timestamps in the transcription
output. Install either checkpoint explicitly. The full model download is about
4.30 GB, and Nano is about 916 MB.

## Example to adapt

```bash
mere.run model pull speech-asr-cohere-transcribe-2-nano
mere.run speech transcribe ./meeting.wav --backend cohere --cohere-mode clean

mere.run model pull speech-asr-cohere-transcribe-2
mere.run speech transcribe ./meeting.wav --model speech-asr-cohere-transcribe-2 --language en
```

## Controls and variants

- `--backend cohere` selects Nano by default. Use `--model` with either managed ID, the upstream repository ID, or a local checkpoint directory.
- `--cohere-mode verbatim` preserves speech as spoken. Choose `--cohere-mode clean` to remove disfluencies.
- Omit `--language` or pass `auto` to let the model infer the language. The accepted hints are `ar`, `de`, `el`, `en`, `es`, `fr`, `it`, `ja`, `ko`, `nl`, `pl`, `pt`, `vi`, and `zh`.
- `--no-timestamps` returns the transcript alone. With timestamps enabled, the decoder's transcript is aligned with the model's CTC and word boundary heads.
- Files longer than 35 seconds are split at quiet boundaries. `--max-tokens` limits generation per chunk.

## Sources and validation

Both checkpoints are Apache 2.0 licensed. A native smoke test with the released
weights matched all published transcripts for two English FLEURS clips and
one French clip in both transcript modes. Across matching words, 95% of
timestamp boundaries were within 10 ms of the published times for each model.
This smoke test did not measure accuracy across the full language set.

- [Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)
- [Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)
