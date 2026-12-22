#!/usr/bin/env python3
"""Build labeled requests and compare the two native Clef 2 checkpoint receipts."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics

DATASET = "aps/super_glue"
REVISION = "3de24cf8022e94f4ee4b9d55a6f539891524d646"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(root):
    import pyarrow.parquet as pq
    from PIL import Image

    requests = root / "requests"
    requests.mkdir(parents=True, exist_ok=True)
    labels, sources = {}, {}

    def emit(name, state, questions, expected, **media):
        obj = dict(state=state, questions=questions, **media)
        (requests / f"{name}.request.json").write_text(json.dumps(obj, ensure_ascii=False) + "\n")
        labels[name] = expected

    def choice(instructions, criteria):
        return dict(type="choice", instructions=instructions, criteria=criteria)

    def noul(instructions):
        return dict(type="noul", instructions=instructions)

    for task, count in (("copa", 100), ("cb", 56), ("boolq", 3270)):
        path = root / "data" / task / "validation-00000-of-00001.parquet"
        rows = pq.read_table(path).to_pylist()
        if len(rows) != count:
            raise ValueError(f"Unexpected validation size for {task}")
        sources[task] = sha(path)
        if task == "boolq":
            rows = sorted(rows, key=lambda r: hashlib.sha256(str(r["idx"]).encode()).digest())[:64]
        for row in rows:
            name = f"{task}-{row['idx']:04}"
            if task == "copa":
                state = row["premise"]
                prompt = ("Which alternative was the more plausible cause of this event?" if row["question"] == "cause"
                          else "Which alternative was the more plausible result of this event?")
                question = choice(prompt, {"A": row["choice1"], "B": row["choice2"]})
                options = ["A", "B"]
            elif task == "cb":
                state = dict(premise=row["premise"], hypothesis=row["hypothesis"])
                question = choice("What is the relation of the premise to the hypothesis?", {
                    "entailment": "The premise implies that the hypothesis is true.",
                    "contradiction": "The premise implies that the hypothesis is false.",
                    "neutral": "The premise leaves the truth of the hypothesis undetermined."})
                options = ["entailment", "contradiction", "neutral"]
            else:
                state = row["passage"]
                question = noul(row["question"].rstrip("?") + "?")
                options = ["false", "true"]
            emit(name, state, {"answer": question}, {"answer": options[row["label"]]})

    for idx, (status, total, review) in enumerate([
            ("overdue", 1250, "Terrible. I want a refund."), ("draft", 500, "Excellent! Very happy."),
            ("paid", 1000, "Neither good nor bad."), ("paid", 1300, "I love it.")]):
        emit(f"app-{idx}", dict(invoice=dict(status=status, total=total, currency="USD"), review=review),
             {"status": choice("What is the invoice status?",
                               dict(paid="Already paid.", overdue="Payment is past due.", draft="Not sent.")),
              "large": noul("Is the total strictly above 1000 USD?"),
              "sentiment": dict(type="score", instructions="Rate the sentiment of the review.",
                                criteria=["negative", "neutral", "positive"])},
             dict(status=status, large=str(total > 1000).lower(), sentiment="0212"[idx]))
    colors = dict(red="Red", blue="Blue", green="Green", yellow="Yellow")
    for color in colors:
        path = requests / f"{color}.png"
        Image.new("RGB", (256, 256), color).save(path)
        for kind in ["image", "video"]:
            media = dict(images=[str(path.resolve())]) if kind == "image" else dict(videos=[[str(path.resolve())] * 4])
            emit(f"{kind}-{color}", "Inspect the supplied media.",
                 {"color": choice("What is the dominant color?", colors)}, {"color": color}, **media)
    manifest = dict(dataset=DATASET, revision=REVISION, splits=sources, labels=labels)
    (root / "labels.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def decision(answer):
    if answer["type"] == "noul":
        p = answer["noul"]
        return str(p >= 0.5).lower(), {"true": p, "false": 1-p}
    probs = answer["probabilities"]
    return answer.get("choice", max(sorted(probs), key=probs.get)), probs


def compare(root):
    manifest = json.loads((root / "labels.json").read_text())
    labels = manifest.pop("labels")
    runs = {}
    for name, bits in [("bf16", 16), ("q4", 4)]:
        run = json.loads((root / f"{name}.json").read_text())
        if run["bits"] != bits or run["cases"].keys() != labels.keys():
            raise ValueError("Incorrect precision or incomplete receipt for " + name)
        runs[name] = run
    metrics, changed = {}, []
    for name, fields in labels.items():
        suite = name.split("-")[0]
        a, b = [run["cases"][name] for run in runs.values()]
        if a["usage"] != b["usage"] or any(x["answers"].keys() != fields.keys() for x in [a, b]):
            raise ValueError("Input length or schema mismatch for " + name)
        for field, expected in fields.items():
            left, p = decision(a["answers"][field])
            right, q = decision(b["answers"][field])
            if p.keys() != q.keys() or expected not in p:
                raise ValueError("Mismatched options for " + name)
            tv = 0.5 * sum(abs(p[k]-q[k]) for k in p)
            if left != right:
                changed.append(dict(case=name, field=field, label=expected, bf16=left, q4=right,
                                    bf16Probabilities=p, q4Probabilities=q))
            for group in [suite, "validation" if suite in ("copa", "boolq", "cb") else "probes", "all"]:
                metrics.setdefault(group, []).append((left == expected, right == expected, left == right,
                                                       tv, p[expected], q[expected]))
    summary = {}
    for group, values in metrics.items():
        left, right, matches, tv, p, q = zip(*values)
        def loss(probs):
            return round(statistics.mean(-math.log(max(0.00005, prob)) for prob in probs), 6)
        summary[group] = dict(count=len(values), bf16Correct=sum(left), q4Correct=sum(right), agreement=sum(matches),
                              meanTV=round(statistics.mean(tv), 6), maxTV=round(max(tv), 6),
                              bf16LogLoss=loss(p), q4LogLoss=loss(q))
    for run in runs.values():
        cases = run.pop("cases")
        run["requests"] = len(cases)
        run["tokens"] = sum(case["usage"]["input_tokens"] for case in cases.values())
    return dict(**manifest, scriptSHA256=sha(Path(__file__)), labelsSHA256=sha(root / "labels.json"),
                runs=runs, metrics=summary, changes=changed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "compare"])
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.root)
    else:
        print(json.dumps(compare(args.root), indent=2, sort_keys=True))
