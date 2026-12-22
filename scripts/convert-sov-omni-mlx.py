# /// script
# requires-python = ">=3.11"
# dependencies = ["mlx==0.32.0"]
# ///
"""Export a local Salesforce SOV-Omni-1-Mini snapshot as native MLX safetensors."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import shutil
import tempfile

import mlx.core as mx


GROUP_SIZE = 64
SOURCE = "salesforce-sovereign-intelligence/SOV-Omni-1-Mini"
REVISION = "7afe5258479f60e3a1f00d44070fd8ced82f3bb4"
INDEX = "model.safetensors.index.json"
REQUIRED = ("config.json", "preprocessor_config.json", "tokenizer.json",
            "tokenizer_config.json", "chat_template.jinja")
OPTIONAL = ("generation_config.json", "README.md", "LICENSE", "LICENSE.txt")
PROJECTIONS = re.compile(
    r"language_model\.model\.layers\.(\d+)\."
    r"(self_attn\.[qkvo]_proj|mlp\.(?:gate|up|down)_proj)\.weight"
)


def weight_bits(name, recipe, layers):
    """The mixed recipe keeps the tied head and attention above four bits."""
    if name == "language_model.model.embed_tokens.weight":
        return 4 if recipe == "q4" else 8
    match = PROJECTIONS.fullmatch(name)
    if match is None:
        return None
    if recipe == "q4":
        return 4
    layer, projection = match.groups()
    if recipe == "q6" or projection.startswith("self_attn.") or int(layer) in (0, 1, layers - 2, layers - 1):
        return 6
    return 4


def pack_tensor(name, weight, bits):
    if weight.dtype != mx.bfloat16 or weight.ndim != 2 or weight.shape[1] % GROUP_SIZE:
        raise ValueError(f"Cannot pack {name} with shape {weight.shape} and dtype {weight.dtype}")
    packed, scales, biases = mx.quantize(weight, group_size=GROUP_SIZE, bits=bits, mode="affine")
    if scales.dtype != mx.bfloat16 or biases.dtype != mx.bfloat16:
        raise ValueError(f"Expected BF16 affine metadata for {name}, got {scales.dtype} and {biases.dtype}")
    path = name.removesuffix(".weight")
    return {name: packed, path + ".scales": scales, path + ".biases": biases}


def convert(source, destination, recipe):
    config = json.loads((source / "config.json").read_text())
    text = config["text_config"]
    if (config["model_type"], text["model_type"], text["hidden_size"], text["num_hidden_layers"]) != (
        "ultravox", "gemma4_text", 5376, 60
    ) or not text["tie_word_embeddings"] or config["stack_factor"] != 8:
        raise ValueError("Expected the released SOV-Omni-1-Mini configuration.")

    weight_map = json.loads((source / INDEX).read_text())["weight_map"]
    if not weight_map or any(key.endswith((".scales", ".biases")) for key in weight_map):
        raise ValueError("Use an original BF16 checkpoint as the conversion input.")
    candidates = ("language_model.model.embed_tokens.weight", "multi_modal_projector.ln_pre.weight",
                  "audio_tower.conv1.weight")
    if not all(key in weight_map for key in candidates):
        raise ValueError("The index must include the tied embedding, projector, and Whisper encoder.")
    by_shard = defaultdict(list)
    for name, file in weight_map.items():
        if Path(file).name != file or not file.endswith(".safetensors") or "\\" in file:
            raise ValueError(f"Invalid safetensors shard name {file!r}")
        by_shard[file].append(name)

    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as staging:
        root = Path(staging) / "checkpoint"
        root.mkdir()
        for name in REQUIRED + OPTIONAL:
            if name in REQUIRED or (source / name).is_file():
                shutil.copyfile(source / name, root / name)
        new_map = {}
        counts = Counter()
        bytes_by_precision = Counter()
        for offset, (file, names) in enumerate(sorted(by_shard.items()), start=1):
            print(f"Packing shard {offset}/{len(by_shard)}", flush=True)
            source_weights = mx.load(str(source / file))
            packed_weights = {}
            for name in names:
                weight = source_weights[name]
                bits = weight_bits(name, recipe, text["num_hidden_layers"])
                if bits is not None:
                    packed = pack_tensor(name, weight, bits)
                    mx.eval(*packed.values())
                    packed_weights.update(packed)
                    counts[str(bits)] += weight.size
                    bytes_by_precision[str(bits)] += sum(tensor.nbytes for tensor in packed.values())
                else:
                    if weight.dtype not in (mx.bfloat16, mx.float32):
                        raise ValueError(f"Expected floating-point source weights for {name}")
                    packed_weights[name] = weight
                    counts[str(weight.dtype)] += weight.size
                    bytes_by_precision[str(weight.dtype)] += weight.nbytes
            mx.save_safetensors(str(root / file), packed_weights, metadata={"format": "pt"})
            new_map.update(dict.fromkeys(packed_weights, file))
            del source_weights, packed_weights
            mx.clear_cache()
        total = sum(bytes_by_precision.values())
        (root / INDEX).write_text(json.dumps(
            {"metadata": {"total_size": total}, "weight_map": new_map}, indent=2, sort_keys=True
        ) + "\n")
        (root / "MERERUN_CONVERSION.json").write_text(json.dumps({
            "source_model": SOURCE,
            "reference_revision": REVISION,
            "recipe": recipe,
            "group_size": GROUP_SIZE,
            "weight_elements": dict(counts),
            "weight_bytes": dict(bytes_by_precision),
            "total_weight_bytes": total,
        }, indent=2, sort_keys=True) + "\n")
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        root.rename(destination)
    print(f"Wrote {total / 1e9:.2f} GB of weights to {destination}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Local BF16 Hugging Face snapshot")
    parser.add_argument("destination", type=Path, help="New output directory")
    parser.add_argument("--recipe", choices=("mixed", "q6", "q4"), default="mixed")
    args = parser.parse_args()
    convert(args.source, args.destination, args.recipe)


if __name__ == "__main__":
    main()
