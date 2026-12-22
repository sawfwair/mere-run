#!/usr/bin/env python3
"""Run Liquid's original SpecForge or MMSpec driver with Liquid Metal or mere.run."""
import argparse
from contextlib import contextmanager, nullcontext
from functools import partial
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

FREQUENCY = "ad0b5eac2e21c3e79fec0a35472c3db936a4771faa6681928bff1d40b9ea146a"
TEXT = "a6216c51b5238edd1347e22012e42283b2ec974fca31a4592db5c1b4095f8b07"
VISION = "0dfb5ae5275a3e782fca9f39a61f6cbea92c7681d56cde7f512bdffd109d4525"
FULL_PROMPTS = "4875ece6fa4816b5735c74d79c7d307b957150a1d9c39493b32e20773a89322d"
MANIFEST = "440028aaa95325919659675b1f7239a55fe348492b8ca4b691882bef56895c35"
IMAGES = "72fa7ddd61793f338dd27fcf1b100c9e481c9bef535a14b377530ed9f77a92bc"
TEXT_IDS = "996420732d7b1fb11b20ae2981349be27a2e02aca4631773a41884a2b6e4a6f2"
VISION_IDS = "bcb0d1b4901e276e182b4a1fad9053daea49622b86cb1b8c1051e82d2737567e"
CARD = ["--temp", "0.1", "--top-k", "50", "--repeat-penalty", "1.1", "--seed", "1"]
EOS = 124900


def check(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Wrong revision of {path}. See the pins in README.md.")


def check_draft(path, vision):
    # lfm.prepare caches a converted draft even if the .npy later changes.
    # Compare its actual int32 rows with the pinned lfm.py draft_vocab output.
    with path.open("rb") as stream:
        entry = re.search(rb"^tensor dvocab (\d+) (\d+)$", stream.read(65536), re.MULTILINE)
        if not entry or int(entry[2]) != 4 * (98304 if vision else 49152):
            raise ValueError(f"Wrong draft vocabulary size in {path}")
        stream.seek(int(entry[1]))
        digest = hashlib.sha256(stream.read(int(entry[2]))).hexdigest()
        if digest != (VISION_IDS if vision else TEXT_IDS):
            raise ValueError(f"{path} was converted with a different shortlist")


def check_images(root):
    manifest = root / "test/mmspec.jsonl"
    check(manifest, MANIFEST)
    digests = hashlib.sha256()
    for line in manifest.read_text().splitlines():
        path = root / "test/images" / json.loads(line)["image"]
        digests.update(hashlib.sha256(path.read_bytes()).digest())
    if digests.hexdigest() != IMAGES:
        raise ValueError("MMSpec image bytes differ from the pinned revision")


def checked_prompts(loader, model, folder):
    groups = loader(model, folder)
    if folder == "specforge-full":
        packed = "".join(f"{group} {item} {','.join(map(str, ids))}\n"
                         for group, rows in groups.items() for item, ids in rows)
        if hashlib.sha256(packed.encode()).hexdigest() != FULL_PROMPTS:
            raise ValueError("SpecForge prompts or tokenizer differ from the pinned revision")
    return groups


def driver(path, digest):
    check(path, digest)
    spec = importlib.util.spec_from_file_location("liquid_driver", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextmanager
def session(binary, checkpoint, table):
    # The override never changes the installed model.
    with subprocess.Popen([binary, checkpoint, table], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        if proc.stdout.readline().strip() != "READY":
            raise RuntimeError("The Swift decoder did not start")
        try:
            yield proc
        finally:
            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError(f"The Swift decoder exited with {proc.returncode}")


def generate(proc, flags, ids, n=8192, image=None):
    sampled, tree = "--temp" in flags, "--tree" in flags
    if sampled and flags[-len(CARD):] != CARD:
        raise ValueError(f"Unexpected generation settings {flags}")
    request = dict(ids=ids, n=n, nodes=15 if tree else 0, temperature=0.1 if sampled else 0,
                   topK=50, penalty=1.1 if sampled else 1, seed=1, image=image)
    print(json.dumps(request), file=proc.stdin, flush=True)
    reply = json.loads(proc.stdout.readline())
    tokens = reply["tokens"]
    if reply["n"] != len(tokens) - 1 or (len(tokens) != n and tokens[-1] != EOS):
        raise ValueError("Inconsistent output length or missing EOS")
    if reply["n"] and (reply["backend"] != "metal" or (reply["cycles"] > 0) != tree):
        raise ValueError("Unexpected decoder route")
    if reply["n"] and tree and (reply["ranking"] != "frequency" or reply["vocab"] != (98304 if image else 49152)):
        raise ValueError("Unexpected DFlash2 shortlist")
    return reply


def specforge(args, proc, model):
    bench = driver(args.driver, TEXT)
    bench.prompts = partial(checked_prompts, bench.prompts)
    engine = shlex.join(map(str, [args.runtime / "lfm", model / "LFM3-1.7B-QAD-Q4_0.bin"]))
    draft = shlex.quote(str(model / "LFM3-1.7B-DFlash2-Q4_0.bin"))
    card = " ".join(CARD)
    sys.argv = [str(args.driver), "--prompts", "specforge" if args.quick else "specforge-full",
                "--model", str(args.checkpoint), "--engine", engine, "--slice", args.slice,
                "--setup", f"plain-card={card}", "--setup", f"dflash2=--draft {draft} --tree",
                "--setup", f"dflash2-card=--draft {draft} --tree {card}", "--out", str(args.out)]
    if args.limit:
        sys.argv.extend(["--per", str(args.limit)])
    if proc:
        bench.run = partial(generate, proc)
    bench.main()


def vision_decode(proc, target, ids, media, n, ctx, extra):
    if media[2] != "--image" or n != 1024 or ctx != len(ids) + n + 64:
        raise ValueError("Unexpected MMSpec inputs")
    path, w, h, hb, wb = media[3].rsplit(",", 4)
    image = dict(path=path, w=int(w), h=int(h), hb=int(hb), wb=int(wb))
    reply = generate(proc, extra, ids, n, image)
    tokens = reply["tokens"]
    if tokens[-1] == EOS:
        tokens = tokens[:-1]
    # Match the driver's convention for comparing replies without EOS.
    digest = hashlib.sha1(",".join(map(str, tokens)).encode()).hexdigest()[:16]
    stats = dict(tokens=reply["n"], ms=1000 * reply["seconds"], prefill_ms=1000 * reply["prefill"], sha=digest)
    if reply["cycles"]:
        stats["cycles"] = reply["cycles"]
    return tokens, stats


def mmspec(args, proc, model):
    bench = driver(args.driver, VISION)
    sys.path.insert(0, str(args.runtime))
    import lfm

    # The archived driver uses globals for the model path. The current
    # engine accepts it as a parameter and dropped two no-op sampler flags.
    lfm.VL_DIR = str(args.checkpoint)
    lfm.picture = partial(lfm.picture, model_dir=lfm.VL_DIR)
    lfm.vl_template = partial(lfm.vl_template, model_dir=lfm.VL_DIR)
    bench.HERE = str(args.runtime)
    bench.DFLT["sampling"] = dict(temperature=0.1, top_k=50, repeat_penalty=1.1)
    draft = str(model / "LFM3-VL-2B-DFlash2-Q4_0.bin")
    sys.argv = [str(args.driver), "mmspec", str(args.mmspec), str(args.out), "--split", "test",
                "-n", "1024", "--seed", "1", "--target", str(model / "LFM3-VL-2B-QAD-Q4_0.bin"),
                "--vision", str(model / "mmproj-LFM3-VL-2B-F16.bin"), "--draft", draft,
                "--alt", f"dflash2={draft}", "--setups", "plain-card,dflash2,dflash2-card"]
    if args.limit:
        sys.argv.extend(["--limit", str(args.limit)])
    if proc:
        bench.decode = partial(vision_decode, proc)
    bench.main()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True, help="Liquid Metal checkout")
    parser.add_argument("--driver", type=Path, required=True, help="Archived run.py or mmbench.py")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Installed mere.run model directory")
    parser.add_argument("--engine", choices=("mere", "liquid"), required=True)
    parser.add_argument("--binary", type=Path, default=Path(".build/release/lfm3-decode"))
    parser.add_argument("--out", type=Path, required=True, help="New JSONL file")
    parser.add_argument("--mmspec", type=Path, help="MMSpec directory containing test/ (selects vision)")
    parser.add_argument("--quick", action="store_true", help="Use the 50-prompt text pack")
    parser.add_argument("--slice", default="0/1", help="Text shard i/n, starting at zero")
    parser.add_argument("--limit", type=int, help="First N per text set, or first N images total")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new --out to avoid mixing results from different engines")
    parts = args.slice.split("/")
    if len(parts) != 2 or not all(value.isdecimal() for value in parts) or int(parts[0]) >= int(parts[1]):
        parser.error("--slice expects i/n with 0 <= i < n")
    if args.mmspec and (args.quick or args.slice != "0/1"):
        parser.error("--quick and --slice apply only to SpecForge")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    args.runtime = args.runtime.resolve()
    args.checkpoint = args.checkpoint.resolve()
    os.environ["HF_HUB_OFFLINE"] = "1"
    table = args.runtime / "token_freq_mix.npy"
    check(table, FREQUENCY)
    if args.engine == "liquid":
        name = "LFM3-VL-2B" if args.mmspec else "LFM3-1.7B"
        check_draft(args.runtime / "models" / f"{name}-DFlash2-Q4_0.bin", bool(args.mmspec))
    if args.mmspec:
        check(args.runtime / "lfm.py", "8e5c02b7218d749af0d8c1679f5749647c0924173feb7c41aa6dcd54e9a3e0b1")
        check_images(args.mmspec)
    native = session(args.binary, args.checkpoint, table) if args.engine == "mere" else nullcontext()
    with native as proc:
        run = mmspec if args.mmspec else specforge
        run(args, proc, args.runtime / "models")


if __name__ == "__main__":
    main()
