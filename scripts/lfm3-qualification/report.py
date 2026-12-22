#!/usr/bin/env python3
"""Check and aggregate one engine's JSONL output (one file or a set of disjoint slices)."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

SETUPS = ("plain-card", "dflash2", "dflash2-card")
SPEC_FORGE = {"mtbench": 80, "gsm8k": 1319, "humaneval": 164, "math500": 500, "mbpp": 257}
MM_SPEC = {"general vqa": 100, "text vqa": 100, "image captioning": 100, "chart understanding": 100,
           "complex reasoning pro": 100, "multi-turn conversation": 100}


# SHA-256 of the sorted (group, example ID, turn index) keys from each pinned corpus.
TEXT_KEYS = "f3c55311fa558a4f082c14e30ac330e5d3d83f5c3e188dc3f49bc0b67629f328"
VISION_KEYS = "24ba33964b95d3e0d6fbb14fddcb6f84d49ba96b4618d66fe86472d03f9cde29"


def turns(row):
    if "runs" in row:
        for setup, history in row["runs"].items():
            for index, step in enumerate(history):
                yield (row["group"], row["id"], index), setup, (
                    step["tokens"], step["ms"] / 1000, step.get("cycles", 0), step["capped"],
                    step["capped"] and "</think>" not in row["text"][setup][index], step["sha"])
    else:
        ids = row["tokens"]
        if (len(ids) != row["n"] + 1 or not 1 <= len(ids) <= 8192
                or (len(ids) < 8192 and ids[-1] != 124900) or 124900 in ids[:-1]):
            raise ValueError(f"Invalid reply for {row['id']}")
        digest = hashlib.sha256(json.dumps(ids).encode()).digest()
        capped = ids[-1] != 124900
        yield (row["set"], row["id"], 0), row["setup"], (
            row["n"], row["seconds"], row["cycles"], capped, capped and 124902 not in ids, digest)


def summarize(pairs):
    totals = {"items": len({key[:2] for key in pairs}), "turns": len(pairs),
              "equalSampled": sum(p["plain-card"][-1] == p["dflash2-card"][-1] for p in pairs.values())}
    for setup in SETUPS:
        n, seconds, cycles, capped, thinking = map(sum, zip(*(p[setup][:5] for p in pairs.values())))
        totals[setup] = dict(tokens=n, seconds=seconds, cycles=cycles, capped=capped,
                             unclosedThinkingAtLimit=thinking, tokensPerSecond=n / seconds if seconds else 0,
                             tokensPerVerify=n / cycles if cycles else None)
    return totals


def report(paths, full, require_equal):
    records = defaultdict(dict)
    for path in paths:
        with path.open() as lines:
            for line in lines:
                row = json.loads(line)
                for key, setup, turn in turns(row):
                    if setup in records[key]:
                        raise ValueError(f"Duplicate {key} {setup}")
                    n, seconds, cycles, capped, _, _ = turn
                    if "runs" in row and (n > 1023 or (capped and n != 1023)):
                        raise ValueError(f"Invalid MMSpec length for {key} {setup}")
                    if n < 0 or not math.isfinite(seconds) or seconds < 0 or (n and seconds == 0):
                        raise ValueError(f"Invalid timing for {key} {setup}")
                    if n and ((setup == "plain-card" and cycles != 0) or (setup != "plain-card" and cycles <= 0)):
                        raise ValueError(f"Invalid verify count for {key} {setup}")
                    records[key][setup] = turn
    if not records:
        raise ValueError("No observations")
    for key, row in records.items():
        if row.keys() != set(SETUPS):
            raise ValueError(f"Incomplete matched setups for {key}")
        if require_equal and row["plain-card"][-1] != row["dflash2-card"][-1]:
            raise ValueError(f"Drafting changed the sampled reply for {key}")
    expected = MM_SPEC if next(iter(records))[0] in MM_SPEC else SPEC_FORGE
    groups = {key[0] for key in records}
    if not groups <= expected.keys():
        raise ValueError(f"Unrecognized benchmark groups {groups}")
    per_group = {g: summarize({k: v for k, v in records.items() if k[0] == g}) for g in expected if g in groups}
    pooled = summarize(records)
    keys = json.dumps(sorted(records), separators=(",", ":")).encode()
    key_digest = hashlib.sha256(keys).hexdigest()
    if full and key_digest != (VISION_KEYS if expected is MM_SPEC else TEXT_KEYS):
        raise ValueError("Run does not cover the full benchmark")
    # The article weights each group equally. Within groups it divides
    # total decoded tokens by total time, or by total verification cycles.
    macro = {}
    for setup in SETUPS:
        rows = [group[setup] for group in per_group.values()]
        macro[setup] = dict(tokensPerSecond=mean(row["tokensPerSecond"] for row in rows),
                            tokensPerVerify=mean(row["tokensPerVerify"] for row in rows)
                            if all(row["tokensPerVerify"] is not None for row in rows) else None)
    return dict(caseKeysSHA256=key_digest, groups=per_group, pooled=pooled, macro=macro)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--full", action="store_true", help="Require all groups, items and turns")
    parser.add_argument("--require-equal", action="store_true", help="Require matching sampled replies in both routes")
    args = parser.parse_args()
    print(json.dumps(report(args.files, args.full, args.require_equal), indent=2))
