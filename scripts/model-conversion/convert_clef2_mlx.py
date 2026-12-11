#!/usr/bin/env python3
"""Pack the pinned Clef 2 BF16 release on Apple Silicon with MLX.

Only routed experts and PLE rows are packed. Fit each group independently
without using benchmark inputs or labels. No checkpoint code is executed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time

import mlx.core as mx

REPO = "Cloudflare/clef-2"
REVISION = "0fe0dd34811ce7402715d7f37ea48ae3147394df"
POLICY = dict(mode="affine", bits=4, group_size=32, scope="clef2_experts_and_ngrams")
FILES = ("config.json", "model.safetensors.index.json", "joint_head_config.json",
         "joint_head.safetensors", "processor_config.json", "preprocessor_config.json",
         "video_preprocessor_config.json", "tokenizer_config.json", "tiktoken.model",
         "LICENSE", "README.md")

# One SIMD group owns one contiguous row group. The original affine solution
# competes with three initial ranges followed by least-squares updates. Score
# the actual rounded BF16 parameters and keep the lowest squared error.
FIT = mx.fast.metal_kernel(
    name="clef2_group_fit",
    input_names=["source", "base", "scale", "bias"],
    output_names=["words", "scales", "biases"],
    source="""
        uint i = thread_position_in_grid.x;
        uint lane = i % 32, g = i / 32;
        float x = float(source[i]);
        float lo = simd_min(x), hi = simd_max(x), mean = simd_sum(x) / 32.f;
        uint best = (base[i / 8] >> (4 * (lane % 8))) & 15u;
        float bs = float(scale[g]), bb = float(bias[g]);
        float d = x - float(bfloat(bs * float(best) + bb));
        float error = simd_sum(d*d);
        for (uint seed = 0; seed < 3; ++seed) {
            float s = seed == 0 ? float(scale[g]) : (hi-lo) / 15.f * (seed == 1 ? 1.f : .94f);
            float b = seed == 0 ? float(bias[g]) : (lo + hi - 15.f*s) * .5f;
            for (uint step = 0; step < 4; ++step) {
                s = float(bfloat(s));
                b = float(bfloat(b));
                if (s == 0.f) break;
                float q = clamp(rint((x-b)/s), 0.f, 15.f);
                float diff = x - float(bfloat(q*s+b));
                float candidate = simd_sum(diff*diff);
                if (candidate < error) {
                    error = candidate;
                    best = uint(q);
                    bs = s;
                    bb = b;
                }
                float qmean = simd_sum(q) / 32.f;
                float centered = q - qmean;
                float var = simd_sum(centered * centered);
                if (var == 0.f) break;
                s = simd_sum((x-mean) * centered) / var;
                b = mean - s*qmean;
            }
        }
        uint w = best << ((lane % 8) * 4);
        w |= simd_shuffle_down(w, 1);
        w |= simd_shuffle_down(w, 2);
        w |= simd_shuffle_down(w, 4);
        if (lane % 8 == 0) words[i / 8] = w;
        if (lane == 0) {
            scales[g] = bfloat(bs);
            biases[g] = bfloat(bb);
        }
    """)


def pack(value):
    if value.dtype != mx.bfloat16 or value.shape[-1] % 32:
        raise ValueError(f"Expected BF16 rows divisible by 32, got {value.dtype} {value.shape}")
    initial = mx.quantize(value, group_size=32, bits=4)
    return FIT(inputs=[value, *initial], grid=(value.size, 1, 1), threadgroup=(256, 1, 1),
               output_shapes=[a.shape for a in initial], output_dtypes=[a.dtype for a in initial])


def diagnostic(value, packed):
    # Check actual unpacking with MLX on up to 4096 rows per tensor.
    def sample(v):
        rows = v.reshape(-1, v.shape[-1])
        return rows[::max(1, rows.shape[0] // 4096)][:4096]
    original = sample(value)
    def error(tensors):
        restored = mx.dequantize(*tensors, bits=4, group_size=32)
        return mx.sum(mx.square(original.astype(mx.float32) - restored.astype(mx.float32))).item()
    base = error(mx.quantize(original, group_size=32, bits=4))
    fitted = error([sample(a) for a in packed])
    energy = mx.sum(mx.square(original.astype(mx.float32))).item()
    if not 0 <= fitted <= base * 1.001 + 1e-12:
        raise ValueError(f"Reconstruction regression: {base} -> {fitted}")
    return dict(samples=original.size, energy=energy, baseline_sse=base, fitted_sse=fitted)


def convert_shard(path, destination):
    tensors = {}
    metrics = {}
    for key, value in mx.load(str(path)).items():
        if key.startswith("mtp.") or (".ple.ple_embedding." in key and ".ngram_embedding." not in key):
            continue
        if value.dtype != mx.bfloat16:
            raise ValueError(f"Unexpected dtype for {key}: {value.dtype}")
        if key.endswith(".mlp.experts.gate_up_proj"):
            gate, up = mx.split(value, 2, axis=1)
            prefix = key.removesuffix("experts.gate_up_proj")
            projections = [(prefix + "switch_mlp.gate_proj", gate), (prefix + "switch_mlp.up_proj", up)]
        elif key.endswith(".mlp.experts.down_proj"):
            projections = [(key.removesuffix("experts.down_proj") + "switch_mlp.down_proj", value)]
        elif ".ple.ple_embedding.ngram_embedding.shard_" in key and key.endswith(".weight"):
            projections = [(key.removesuffix(".weight"), value)]
        else:
            tensors[key] = value
            continue
        for name, matrix in projections:
            packed = pack(matrix)
            mx.eval(*packed)
            metrics[name] = diagnostic(matrix, packed)
            for suffix, array in zip(("weight", "scales", "biases"), packed):
                tensors[f"{name}.{suffix}"] = array
    if tensors:
        mx.save_safetensors(str(destination), tensors)
    return list(tensors), sum(v.nbytes for v in tensors.values()), metrics


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify(path, metadata):
    if path.stat().st_size != metadata["size"]:
        raise ValueError(f"Wrong size: {path}")
    sha = digest(path)
    if "lfs" in metadata:
        valid = sha == metadata["lfs"]["sha256"]
    else:
        content = path.read_bytes()
        valid = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest() == metadata["blobId"]
    if not valid:
        raise ValueError(f"Hash mismatch: {path}")
    return sha


def convert(source, output, metadata, wait):
    if metadata["sha"] != REVISION or metadata["id"] != REPO:
        raise ValueError("Expected pinned Cloudflare/clef-2 metadata")
    remote = {f["rfilename"]: f for f in metadata["siblings"]}
    names = sorted(k for k in remote if k.startswith("model-") and k.endswith(".safetensors"))
    if len(names) != 33:
        raise ValueError("Expected 33 source shards")
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    mx.set_cache_limit(512 << 20)
    mapping, metrics, source_hashes, outputs = {}, {}, {}, {}
    total = 0
    for name in names + list(FILES):
        path = source / name
        while wait and not path.exists():
            time.sleep(3)
        source_hashes[name] = verify(path, remote[name])
        dest = output / name
        if name in names:
            keys, size, stats = convert_shard(path, dest)
            if mapping.keys() & set(keys):
                raise ValueError("Duplicate tensor in " + name)
            mapping.update(dict.fromkeys(keys, name))
            total += size
            metrics.update(stats)
            mx.clear_cache()
            print(f"{name}  {len(metrics)} packed matrices  {total/1e9:.3f} GB", flush=True)
        elif name == "config.json":
            config = json.loads(path.read_text())
            config["quantization"] = POLICY
            dest.write_text(json.dumps(config, indent=2) + "\n")
        elif name == "model.safetensors.index.json":
            if len(metrics) != 128 + 40 * 3:
                raise ValueError("Missing expert or n-gram tensors")
            continue
        else:
            shutil.copyfile(path, dest)
        if dest.exists():
            outputs[name] = dict(bytes=dest.stat().st_size, sha256=digest(dest))
    index = output / "model.safetensors.index.json"
    index.write_text(json.dumps(dict(metadata=dict(total_size=total), weight_map=mapping), indent=2) + "\n")
    outputs[index.name] = dict(bytes=index.stat().st_size, sha256=digest(index))
    receipt = dict(source=REPO, revision=REVISION, policy=POLICY, mlx=mx.__version__,
                   converter_sha256=digest(Path(__file__)), elapsed_seconds=time.monotonic()-started,
                   source_hashes=source_hashes, outputs=outputs, payload_bytes=sum(f['bytes'] for f in outputs.values()),
                   sampled_reconstruction=metrics)
    (output / "conversion-manifest.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"Packed {receipt['payload_bytes']} bytes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True, help="Pinned HF API model metadata with blobs=true")
    parser.add_argument("--wait", action="store_true", help="Wait for shards being downloaded by hf download")
    args = parser.parse_args()
    convert(args.source, args.output, json.loads(args.metadata.read_text()), args.wait)
