# DeFormer 12-stem separation

## Purpose

This guide is for mere.run Studio and command-line users.

Separate a stereo music mix into 12 instrument-family stems (`drums`, `bass`, `vocals`, `piano`, `ac_guitar`, `e_guitar`, `wind`, `pitched_perc`, `keys`, `sitar`, `sfx`, and `strings`) in a single local pass using Meta FAIR's DeFormer checkpoints on native Swift/MLX.

## Start here

Choose a DeFormer checkpoint variant for the speed and quality trade-off you need:

- `music-separate-deformer-s`: 46.0M parameters, fastest 12-stem separation.
- `music-separate-deformer-m`: 152.5M parameters, highest overall separation quality.
- `music-separate-deformer-paper`: 155.8M parameters, 3-level paper baseline configuration.
- `music-separate-deformer-paper-adv`: 155.8M parameters, 3-level paper configuration with adversarial fine-tuning.

DeFormer checkpoints are licensed CC BY-NC 4.0 for non-commercial use. Pull a checkpoint with `--accept-model-license`, then supply the audio file directly to `mere.run music separate`.

## Example to adapt

This original example illustrates the workflow. It isn't a recorded model result.

```bash
mere.run model pull music-separate-deformer-m --accept-model-license
mere.run music separate ./song.wav \
  --model music-separate-deformer-m \
  --dtype bfloat16 \
  --output-dir ./song-12stems
```

## Controls and variants

- `--overlap` defaults to `2` (50% overlap over the 176,400-sample / 4-second native window, matching the published default). Any positive divisor of `176400` is accepted (`1`, `2`, `4`, `8`, ...).
- `--dtype` accepts `bfloat16`, `float16`, or `float32`. STFT and iSTFT always run in `float32`.
- `--model-path` accepts either a managed snapshot directory or a local `.pt` DeFormer checkpoint directly.

## Iterate and review

Compare separated stems against the original mix at matched loudness. Sparse instrument slots (such as `sitar`, `pitched_perc`, or `sfx`) may remain near silent when those instruments are absent from the source recording. Keep `separation.json` alongside the 12 WAV stems for provenance.

## Read this guide offline

Reading the handbook requires neither model weights nor a network connection. Before running inference offline, download the checkpoint first.

To read this guide in a terminal, run:

```bash
mere.run guide --model music-separate-deformer-m
```

To inspect the available command options, run:

```bash
mere.run music separate --help
```

## Covered models

This guide covers the following managed model IDs:

- `music-separate-deformer-s`
- `music-separate-deformer-m`
- `music-separate-deformer-paper`
- `music-separate-deformer-paper-adv`

## Sources and validation

- https://huggingface.co/facebook/DeFormer
- https://github.com/facebookresearch/DeFormer
- https://facebookresearch.github.io/DeFormer/
