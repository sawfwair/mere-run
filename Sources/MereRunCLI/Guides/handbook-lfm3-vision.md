# LFM3-VL-2B with DFlash2 (Liquid AI)

Use `vision-chat-lfm3-2b-qad-4bit` for questions about still images. The
managed bundle includes the image encoder, projector, QAD 4-bit language
model and matching DFlash2 drafter. Review the
[LFM Open License](https://huggingface.co/LiquidAI/LFM3-VL-2B/blob/main/LICENSE)
before accepting the terms for the model and drafter.

## Example to adapt

Use a local photo and ask for details you can check against the image.
Replace `./photo.png` with the path to your file.

```bash
mere.run model pull vision-chat-lfm3-2b-qad-4bit --accept-model-license
mere.run text chat --model vision-chat-lfm3-2b-qad-4bit \
  --image ./photo.png --prompt "Name the dominant color and say where it appears." \
  --no-thinking --temperature 0 --max-tokens 96 --stats
```

## Controls and variants

Use `--no-thinking` for short answers. The API accepts several
`image_url` parts interleaved with text. Refer to the images in input order.
Use local paths or base64 data URLs. Video and audio are unsupported.

Each 32 × 32 region of the resized image uses one prompt token. Crop to the
area of interest when a large image makes the prompt expensive. DFlash2
accelerates token generation after image processing and prompt prefill.
The target checks every proposal. Use `MERERUN_LFM3_DFLASH2=0` to compare
the same request without drafting. To reproduce Liquid's 98,304-token
shortlist, set `MERERUN_LFM3_FREQUENCY_TABLE` to your local
`token_freq_mix.npy` path and check for `ranking=frequency` in `--stats`.

The model supports up to 128,000 tokens. When the prompt, image tokens and
requested output together exceed 32,768 tokens, the target runs alone.

## Sources and validation

The built-in image benchmark checks color, position and count. On an Apple
M5 Max the model answered all three synthetic questions correctly with and
without drafting. Real photos can be harder. Check any important detail
against the image.

```bash
mere.run model benchmark vlm --models vision-chat-lfm3-2b-qad-4bit --json
```

- [LFM3-VL-2B model card](https://huggingface.co/LiquidAI/LFM3-VL-2B)
- [Vision draft weights](https://huggingface.co/LiquidAI/LFM3-VL-2B-DFlash2-GGUF)
- [Liquid AI's DFlash2 explanation](https://www.liquid.ai/blog/lfm3-dflash2)
