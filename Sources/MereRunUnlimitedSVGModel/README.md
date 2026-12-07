# Unlimited-SVG model

This target implements the BF16 vision encoder and causal DeepSeek MoE decoder
for Baidu Unlimited-SVG. It shares SAM, CLIP, and expert computation with `MereRunUnlimitedOCRModel`.
The SVG checkpoint uses full causal attention with one-dimensional RoPE and
the shared KV cache. It accepts one 2048 × 2048 view.
[Baidu Unlimited-SVG model card](https://huggingface.co/baidu/Unlimited-SVG)

`MereRunVision` owns image preparation, tokenization, generation, and SVG validation.
