"""Generate offline Mini Base logits for Inkling2BaseReferenceTests.

Tested with transformers 5.26.0, torch 2.15.0 and Pillow. The reference
materializes the experts in BF16, requiring about 53 GB for weights alone.
"""

import argparse
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Inkling2LoopConfig, Inkling2LoopForConditionalGeneration


@torch.inference_mode()
def generate(checkpoint: Path, output: Path) -> None:
    pictures = Path(__file__).resolve().parents[1] / "docs/public/qualification/flux3-klein-native-2026-10-15"
    question = "Question: What color is the metal top of this camera?\nAnswer: The metal top of the camera is"
    lighthouse = (
        "Field notes.\nThe secret color of the lighthouse is gold.\n"
        + "The garden had tall trees and a pond. Birds sang in the morning.\n" * 24
        + "\nSummary of the field notes.\nThe secret color of the lighthouse is"
    )
    cases = [
        ("paris", "The capital of France is", None),
        ("ocean", "The largest ocean on Earth is the", None),
        ("gold", question, "camera-512-s42.png"),
        ("blue", question, "blue-camera-edit-512-s42.png"),
        ("lighthouse", lighthouse, None),
    ]
    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
    config = Inkling2LoopConfig.from_pretrained(checkpoint, local_files_only=True)
    # Use Transformers' Inkling2LoopDequantizeExperts conversion on the original
    # packed tensors. A generic ModelOpt quantizer would require CUDA.
    if hasattr(config, "quantization_config"):
        del config.quantization_config
    model, info = Inkling2LoopForConditionalGeneration.from_pretrained(
        checkpoint, config=config, local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="eager", output_loading_info=True,
    )
    if any(info.get(field) for field in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError(info)
    output.mkdir(parents=True, exist_ok=True)
    for name, text, filename in cases:
        if filename:
            with Image.open(pictures / filename) as image:
                inputs = processor(text="<|unused_200054|>" + text, images=[image.convert("RGB")], return_tensors="pt")
            inputs.pixel_values.float().numpy().tofile(output / f"{name}.pixels")
        else:
            inputs = processor.tokenizer(text, add_special_tokens=False, return_tensors="pt")
        inputs.input_ids.int().numpy().tofile(output / f"{name}.ids")
        tensors = {k: inputs[k] for k in ("input_ids", "pixel_values", "image_grid_thw") if k in inputs}
        result = model(**tensors, use_cache=False, logits_to_keep=1)
        logits = result.logits[0, -1, :config.text_config.unpadded_vocab_size].float()
        if not torch.isfinite(logits).all():
            raise ValueError(f"Nonfinite reference logits for {name}")
        logits.numpy().tofile(output / f"{name}.hf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    generate(args.checkpoint, args.output)
