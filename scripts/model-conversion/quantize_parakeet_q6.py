#!/usr/bin/env python3
"""Build the local 6-bit Parakeet checkpoint used in the voice router replay."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory


STOCK_WEIGHTS = "05e01c7f396c298cf7d23f61da7b504adeab698f0aaeafd9c82d198625464592"
GROUP_SIZE = 64
BITS = 6
TOKENIZER_FILES = ("tokenizer.model", "tokenizer.vocab", "vocab.txt")
PROJECTION_WEIGHT = re.compile(
    r"(?:decoder\.prediction\.embed|encoder\.pre_encode\.out|"
    r"encoder\.layers\.\d+\.(?:feed_forward[12]\.linear[12]|self_attn\.linear_(?:q|k|v|out|pos))|"
    r"joint\.(?:enc|pred|joint_net\.\d+))\.weight"
)


def sha256(path):
    with path.open("rb") as contents:
        return hashlib.file_digest(contents, "sha256").hexdigest()


def quantize(source, output):
    if output.exists():
        raise ValueError(f"Choose a new output directory: {output}")
    weights = source / "model.safetensors"
    if sha256(weights) != STOCK_WEIGHTS:
        raise ValueError("Source weights differ from the pinned Parakeet TDT 0.6B v3 checkpoint.")
    config = json.loads((source / "config.json").read_bytes())
    if "quantization" in config:
        raise ValueError("The Parakeet source configuration already declares quantization.")

    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    converted = {}
    quantized = []
    for name, tensor in mx.load(str(weights)).items():
        if PROJECTION_WEIGHT.fullmatch(name):
            if tensor.ndim != 2 or tensor.shape[1] % GROUP_SIZE != 0:
                raise ValueError(f"Cannot quantize {name} with shape {tensor.shape}.")
            packed, scales, biases = mx.quantize(tensor, group_size=GROUP_SIZE, bits=BITS, mode="affine")
            prefix = name.removesuffix(".weight")
            converted[name] = packed
            converted[prefix + ".scales"] = scales.astype(mx.bfloat16)
            converted[prefix + ".biases"] = biases.astype(mx.bfloat16)
            quantized.append(prefix)
        else:
            converted[name] = tensor.astype(mx.bfloat16) if tensor.dtype == mx.float32 else tensor
    if len(quantized) != 221:
        raise ValueError(f"Expected 221 projection and embedding weights, got {len(quantized)}.")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / "checkpoint"
        staged.mkdir()
        mx.save_safetensors(str(staged / weights.name), converted)
        config["quantization"] = {"bits": BITS, "group_size": GROUP_SIZE}
        (staged / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        for name in TOKENIZER_FILES:
            shutil.copyfile(source / name, staged / name)
        files = {path.name: sha256(path) for path in sorted(staged.iterdir())}
        staged.rename(output)

    return {"source_weight_sha256": STOCK_WEIGHTS, "mlx_version": mx.__version__, "bits": BITS,
            "group_size": GROUP_SIZE, "quantized_modules": len(quantized), "sha256": files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Pinned stock Parakeet checkpoint directory")
    parser.add_argument("output", type=Path, help="New directory for the 6-bit checkpoint")
    args = parser.parse_args()
    try:
        print(json.dumps(quantize(args.source, args.output), indent=2))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
