"""The LFM3 adapters must preserve upstream token accounting and equal group weights."""
import importlib.util
from io import StringIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest


def load(name):
    path = Path(__file__).resolve().parents[1] / "lfm3-qualification" / (name + ".py")
    spec = importlib.util.spec_from_file_location("lfm3_" + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


benchmark = load("benchmark")
report = load("report")


class QualificationTests(unittest.TestCase):
    def test_vision_replays_the_original_card_and_excludes_eos_from_history(self):
        answer = dict(n=2, seconds=0.01, prefill=0.1, backend="metal", cycles=1, ranking="frequency", vocab=98304,
                      tokens=[19, 20, benchmark.EOS])
        proc = SimpleNamespace(stdin=StringIO(), stdout=StringIO(json.dumps(answer)))
        tokens, stats = benchmark.vision_decode(
            proc, "target", [1, 2], ["--vision", "tower", "--image", "image.rgb,320,160,160,320"],
            1024, 1090, ["--tree", *benchmark.CARD])
        request = json.loads(proc.stdin.getvalue())
        self.assertEqual(request["ids"], [1, 2])
        self.assertEqual(request["image"]["wb"], 320)
        self.assertEqual((request["temperature"], request["topK"], request["penalty"]), (0.1, 50, 1.1))
        self.assertEqual((request["nodes"], request["seed"]), (15, 1))
        self.assertEqual(tokens, [19, 20])
        self.assertEqual((stats["tokens"], stats["cycles"], stats["ms"]), (2, 1, 10))

    def test_rejects_the_wrong_shortlist_or_sampler(self):
        answer = dict(n=1, backend="metal", cycles=1, ranking="frequency", vocab=98304, tokens=[7, benchmark.EOS])
        proc = SimpleNamespace(stdin=StringIO(), stdout=StringIO(json.dumps(answer)))
        with self.assertRaisesRegex(ValueError, "shortlist"):
            benchmark.generate(proc, ["--tree"], [1])
        with self.assertRaisesRegex(ValueError, "settings"):
            benchmark.generate(proc, ["--temp", "1"], [1])

    def summary(self, rows, *, full=False, equal=True):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            return report.report([path], full, equal)

    def text(self, group, index, seconds):
        return [dict(set=group, id=index, setup=setup, tokens=[1, 2, benchmark.EOS], n=2,
                     seconds=seconds, cycles=0 if setup == "plain-card" else 1)
                for setup in report.SETUPS]

    def test_macro_uses_ratio_of_totals_for_each_group(self):
        rows = self.text("mtbench", 1, 1) + self.text("mtbench", 2, 3) + self.text("gsm8k", 1, 0.5)
        result = self.summary(rows)
        self.assertEqual(result["macro"]["dflash2"]["tokensPerSecond"], 2.5)
        self.assertEqual(result["macro"]["dflash2"]["tokensPerVerify"], 2)
        self.assertAlmostEqual(result["pooled"]["dflash2"]["tokensPerSecond"], 6 / 4.5)
        self.assertEqual(result["pooled"]["equalSampled"], 3)
        with self.assertRaisesRegex(ValueError, "full"):
            self.summary(rows, full=True)

    def test_matching_slice_digest_ignores_row_order_and_detects_different_cases(self):
        rows = self.text("gsm8k", 1, 1) + self.text("gsm8k", 2, 3)
        key = self.summary(rows)["caseKeysSHA256"]
        self.assertEqual(self.summary(rows[::-1])["caseKeysSHA256"], key)
        for row in rows[:3]:
            row["id"] = 3
        self.assertNotEqual(self.summary(rows)["caseKeysSHA256"], key)

    def test_rejects_partial_duplicate_and_unmatched_runs(self):
        rows = self.text("gsm8k", 0, 1)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.summary(rows[:-1])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.summary(rows + rows)
        rows[-1]["tokens"][0] = 42
        with self.assertRaisesRegex(ValueError, "changed"):
            self.summary(rows)
        self.assertEqual(self.summary(rows, equal=False)["pooled"]["equalSampled"], 0)

    def test_rejects_stale_converted_drafts_and_altered_prompt_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "draft.bin"
            path.write_bytes(b"LFM1\ntensor dvocab 65536 196608\nend\n".ljust(65536, b"\0") + bytes(196608))
            with self.assertRaisesRegex(ValueError, "shortlist"):
                benchmark.check_draft(path, False)
            with self.assertRaisesRegex(ValueError, "size"):
                benchmark.check_draft(path, True)
        with self.assertRaisesRegex(ValueError, "prompts"):
            benchmark.checked_prompts(lambda *_: {"gsm8k": [("one", [42])]}, "model", "specforge-full")

    def test_rejects_early_eos_and_invalid_vision_cap(self):
        rows = self.text("gsm8k", 1, 0.1)
        rows[0]["tokens"][0] = benchmark.EOS
        with self.assertRaisesRegex(ValueError, "reply"):
            self.summary(rows)
        step = dict(tokens=18, ms=20, capped=True, sha="sample")
        with self.assertRaisesRegex(ValueError, "length"):
            self.summary([dict(group="general vqa", id=1, runs={"plain-card": [step]}, text={"plain-card": [""]})])

    def test_unclosed_reasoning_is_reported_without_dropping_capped_turns(self):
        step = dict(tokens=1023, ms=1000, capped=True, sha="sample")
        runs = {setup: [dict(step, cycles=0 if setup == "plain-card" else 300)] * 2 for setup in report.SETUPS}
        text = {setup: ["unfinished", "ok</think>answer"] for setup in report.SETUPS}
        result = self.summary([dict(group="multi-turn conversation", id=1, runs=runs, text=text)])
        sampled = result["pooled"]["dflash2-card"]
        self.assertEqual(sampled["capped"], 2)
        self.assertEqual(sampled["unclosedThinkingAtLimit"], 1)
        self.assertEqual(sampled["tokensPerSecond"], 1023)

    def test_multiturn_counts_images_separately(self):
        step = dict(tokens=18, ms=20, capped=False, sha="sample")
        runs = {setup: [dict(step, cycles=0 if setup == "plain-card" else 4)] * 2 for setup in report.SETUPS}
        result = self.summary([dict(group="multi-turn conversation", id=1, runs=runs)])
        self.assertEqual((result["pooled"]["items"], result["pooled"]["turns"]), (1, 2))
        self.assertEqual(result["macro"]["dflash2"]["tokensPerVerify"], 4.5)


if __name__ == "__main__":
    unittest.main()
