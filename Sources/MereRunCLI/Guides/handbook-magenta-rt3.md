# Magenta RealTime 3 (Google)

Magenta RealTime 3 listens to your recording or live input and generates a
separate stereo accompaniment. In Studio, open **Music ▸ Accompany**. Attach
a track or enable **Live input** to use the default macOS microphone or
audio interface.

## Example to adapt

Generate an upright bass part for a guitar recording.

```bash
mere.run music accompany --input-audio guitar.wav \
  --prompt "warm upright bass" --role bass --output bass.wav
```

The result is the bass accompaniment. Add it to your project as a separate
track alongside the guitar recording.

## Controls and variants

The managed model is `music-magenta-rt3-base`. Choose a role such as bass,
drums, or bass and drums. Describe the sound with a prompt or supply a
reference recording. Input guidance controls how closely the accompaniment
follows the input.

CLI live mode plays through the default output. Use headphones and press
Ctrl-C to finish the session early. Supply `--output` to save the take.
If you can route the output to the selected input, pass `--calibrate` to
measure the round-trip delay with a short tone. Otherwise, playback uses
the latency reported by the audio devices.

```bash
mere.run music accompany --live --role bass+drums --output take.wav
```

## Sources and validation

Google publishes the model weights under CC BY 4.0 with additional usage
terms. Review the model card before installing the weights. Google's live
streaming table lists M2 Max, M3 Max, M4 Pro, and M5 Max for MRT3.

- [Magenta RealTime 3 model card](https://huggingface.co/google/magenta-realtime-3)
- [Magenta hardware requirements](https://github.com/magenta/magenta-realtime#hardware-requirements)
- [Music runtime setup and commands](https://github.com/sawfwair/mere-run/blob/main/docs/runtime/music.md#magenta-realtime-3-accompaniment)
