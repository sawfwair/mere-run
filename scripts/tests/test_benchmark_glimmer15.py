"""Exercise both timing protocols without a model or a listening socket."""

from importlib.util import module_from_spec, spec_from_file_location
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


spec = spec_from_file_location("glimmer15", Path(__file__).resolve().parents[1] / "benchmark-glimmer15.py")
benchmark = module_from_spec(spec)
spec.loader.exec_module(benchmark)


class GlimmerBenchmarkTests(unittest.TestCase):
    def measure(self, engine, text="", thinking="example", cached=0, finish="length", model="test",
                active=True, cache="global-q4-local-bf16", drafted=139, accepted=76, fingerprint=False,
                proposals=7, cap=96):
        choice = dict(finish_reason=finish, message=dict(content=text, reasoning_content=thinking))
        usage = dict(completion_tokens=96, prompt_tokens=512, prompt_tokens_details=dict(cached_tokens=cached))
        data = json.dumps(dict(model=model, choices=[choice], usage=usage)).encode()
        if engine == "meta":
            timings = json.dumps(dict(ttft_ms=500, decode_tok_s=64, prefill_tok_s=1024))
            wire = (f"x-muse-inference-timings: {timings}\r\nContent-Length: {len(data)}\r\n\r\n".encode()
                    + data)
        else:
            counts = (f"x-mere-speculative-rounds: 20\r\nx-mere-drafted-tokens: {drafted}\r\n"
                      f"x-mere-accepted-draft-tokens: {accepted}\r\n").encode() if active else b""
            wire = (f"Transfer-Encoding: chunked\r\n\r\n{len(data):x}\r\n".encode() + data +
                    b"\r\n0\r\nServer-Timing: prefill;dur=500, decode;dur=1500, ttft;dur=500\r\n" +
                    f"x-mere-kv-cache: {cache}\r\n".encode() + counts + b"\r\n")
        socket = Mock()
        socket.makefile.return_value = io.BytesIO(b"HTTP/1.1 200 OK\r\n" + wire)
        response = benchmark.TimedResponse(socket)
        response.begin()
        with patch.object(benchmark.http.client, "HTTPConnection") as connection:
            connection.return_value.getresponse.return_value = response
            args = SimpleNamespace(port=19542, model="test", engine=engine, proposals=proposals)
            row, answer = benchmark.measure(args, "question", cap, 0 if fingerprint else 1, fingerprint=fingerprint)
            request = json.loads(connection.return_value.request.call_args.args[2])
        return row, answer, request

    def test_identical_request_and_metrics_with_distinct_timing_protocols(self):
        requests = []
        for engine in ("meta", "mere"):
            row, answer, request = self.measure(engine)
            requests.append(request)
            self.assertEqual(answer, "")
            self.assertFalse(row["visible"])
            self.assertNotIn("example", json.dumps(row))
            self.assertEqual(row["decode_tok_s"], 64)
            self.assertEqual(row["ttft_ms"], 500)
            self.assertEqual(row["prefill_tok_s"], 1024)
            if engine == "mere":
                self.assertEqual((row["rounds"], row["drafted"], row["accepted"]), (20, 139, 76))
        self.assertEqual(*requests)

    def test_serial_control_checks_cache_and_dflash_and_hashes_complete_responses(self):
        with self.assertRaisesRegex(ValueError, "serial decoding"):
            self.measure("serial")
        with self.assertRaisesRegex(ValueError, "packed global"):
            self.measure("serial", active=False, cache="other")
        self.assertNotIn("digest", self.measure("mere")[0])
        row, _, request = self.measure("serial", active=False, fingerprint=True)
        self.assertEqual(request["temperature"], 0)
        self.assertNotIn("rounds", row)
        self.assertNotIn("example", json.dumps(row))
        self.assertEqual(row["digest"], self.measure("mere", fingerprint=True)[0]["digest"])
        for change in (dict(thinking="different"), dict(text=" x "), dict(finish="stop")):
            other, _, _ = self.measure("mere", fingerprint=True, **change)
            self.assertNotEqual(row["digest"], other["digest"])

    def test_rejects_cached_empty_repetitive_or_misdirected_responses(self):
        for options in [dict(cached=16), dict(thinking=" "), dict(finish="error"), dict(model="other"), dict(active=False),
                        dict(cache="native-bf16"), dict(text="one two three " * 7), dict(drafted=100),
                        dict(accepted=50), dict(accepted=80)]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.measure("mere", **options)

    def test_allows_an_end_token_or_an_unverified_final_anchor(self):
        for accepted in (75, 77):
            with self.subTest(accepted=accepted):
                row, _, _ = self.measure("mere", accepted=accepted, drafted=119)
                self.assertEqual(row["accepted"], accepted)

    def test_verifies_draft_width_and_only_allows_short_rounds_near_the_limit(self):
        for width in (4, 7, 11, 15):
            with self.subTest(width=width):
                full = width * 20
                row, _, _ = self.measure("mere", proposals=width, drafted=full, cap=128, finish="stop")
                self.assertEqual(row["drafted"], full)
                with self.assertRaisesRegex(ValueError, "proposal"):
                    self.measure("mere", proposals=width, drafted=full - 1, cap=128, finish="stop")
                with self.assertRaisesRegex(ValueError, "proposal"):
                    self.measure("mere", proposals=width, drafted=full + 1)
        row, _, _ = self.measure("mere", proposals=15, drafted=195)
        self.assertEqual(row["drafted"], 195)
        with self.assertRaisesRegex(ValueError, "proposal"):
            self.measure("mere", proposals=15, drafted=194)

    def test_task_history_keeps_records_out_of_the_question(self):
        tasks = list(benchmark.TASKS) + [(name, size, prompt) for name, size, _, prompt in benchmark.SHORT_ANSWERS]
        for i, (_, size, prompt) in enumerate(tasks):
            natural = benchmark.task_messages(i, prompt, size, None)
            self.assertEqual(natural, [{"role": "user", "content": prompt}])
            for n in (256, 257, 512, 8192):
                messages = benchmark.task_messages(i, prompt, size, n)
                self.assertEqual(messages, benchmark.task_messages(i, prompt, size, n))
                self.assertEqual([m["role"] for m in messages], ["user", "assistant", "user"])
                self.assertEqual(messages[-1], natural[0])
                extra = n - size - 36
                self.assertEqual(messages[0]["content"].startswith("Please "), bool(extra % 2))
                records = messages[1]["content"]
                self.assertEqual(len(records.split()), 1 + extra // 2)
                for line in records.splitlines():
                    self.assertRegex(line, r"^[0-9]{3}(?: [0-9]{3}){0,3}$")
        self.assertNotEqual(benchmark.task_messages(0, "test", 200, 512)[1],
                            benchmark.task_messages(1, "test", 200, 512)[1])

    def test_rejects_transcribed_prompts_and_background_records(self):
        records = "".join(f"{i:03d} 110 120 130\n" for i in range(8))
        with self.assertRaisesRegex(ValueError, "background"):
            self.measure("mere", thinking=records)
        with self.assertRaisesRegex(ValueError, "background"):
            self.measure("meta", text=" ".join(records.split()[:12]))
        benchmark.check_for_echo([], " ".join(records.split()[:11]))
        words = " ".join(f"word{i}" for i in range(120))
        messages = [{"role": "user", "content": words}]
        with self.assertRaisesRegex(ValueError, "copied"):
            benchmark.check_for_echo(messages, "Task " + words)
        other = " ".join(f"answer{i}" for i in range(120))
        self.assertIsNone(benchmark.check_for_echo(messages, "short"))
        self.assertEqual(benchmark.check_for_echo(messages, words + " " + other), 0.5)
        with self.assertRaisesRegex(ValueError, "copied"):
            benchmark.check_for_echo(messages, words + " " + " ".join(other.split()[:72]))
        row, _, _ = self.measure("mere", thinking=other)
        self.assertEqual(row["prompt_match_fraction"], 0.0)

    def test_retrieval_has_one_target_in_the_earlier_part_of_the_archive(self):
        prompt, marker = benchmark.retrieval_prompt(65536)
        self.assertEqual(prompt.count(marker), 1)
        self.assertLess(prompt.index(marker), len(prompt) // 2)
        self.assertEqual((prompt, marker), benchmark.retrieval_prompt(65536))
        self.assertNotEqual(marker, benchmark.retrieval_prompt(130560)[1])

    def stream(self, final=True, answer_at=32, cap=None, model="test", cached=0, answer="answer"):
        deltas = [dict(reasoning_content="abcdefghij"), dict(reasoning="klmn"), dict(content=answer)]
        events = [dict(model=model, choices=[dict(delta=delta)]) for delta in deltas]
        events.append(dict(model=model, choices=[dict(finish_reason="stop", delta={})]))
        usage = dict(prompt_tokens=245, completion_tokens=22, prompt_tokens_details=dict(cached_tokens=cached))
        events.append(dict(model=model, choices=[], usage=usage))
        wire = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
        if final:
            wire += "data: [DONE]\n\n"
        response = io.BytesIO(wire.encode())
        response.status = 200
        args = SimpleNamespace(model="test", port=19542, max_tokens=cap, temperature=1, effort="high")
        tokenizer = Mock()
        tokenizer.encode.side_effect = lambda s, add_special_tokens: SimpleNamespace(ids=list(s))
        with patch.object(benchmark.http.client, "HTTPConnection") as connection, \
                patch.object(benchmark.time, "perf_counter", side_effect=[0, 1, min(31, answer_at), answer_at, 33, 34]):
            connection.return_value.getresponse.return_value = response
            row = benchmark.stream_code(args, tokenizer)
            request = json.loads(connection.return_value.request.call_args.args[2])
        return row, request

    def test_stream_joins_deltas_before_counting_and_drains_the_answer(self):
        row, request = self.stream()
        self.assertNotIn("max_tokens", request)
        self.assertTrue(request["stream_options"]["include_usage"])
        self.assertEqual(row["first_text_ms"], 1000)
        self.assertEqual(row["first_answer_s"], 32)
        self.assertEqual(row["wall_seconds"], 34)
        self.assertEqual((row["reasoning_tokens_30s"], row["answer_tokens_30s"]), (14, 0))
        self.assertEqual(row["text_tokens"], 20)
        self.assertEqual(row["text_tok_s_30s"], 13 / 30)
        self.assertNotIn("abcdefghij", json.dumps(row))
        self.assertTrue(row["visible"])
        short, request = self.stream(answer_at=3, cap=512)
        self.assertEqual(request["max_tokens"], 512)
        self.assertIsNone(short["text_tok_s_30s"])
        self.assertEqual(short["answer_tokens_30s"], 6)

    def test_stream_rejects_disconnects_cache_hits_and_wrong_models(self):
        for options in [dict(final=False), dict(cached=24), dict(model="unexpected"),
                        dict(answer=" ".join(f"{n:03d}" for n in range(12)))]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.stream(**options)

    def test_short_suite_requires_correct_completed_answers_and_reports_duration(self):
        args = ["bench", "mere", "--port", "19542", "--short-answers"]
        def replies():
            return [({}, "323"), ({}, "")] + [
                (dict(prompt_tokens=size, completion_tokens=64, wall_seconds=i + 1, decode_tok_s=60,
                      prefill_tok_s=1000, ttft_ms=200, visible=True, finish="stop"), solution)
                for i, (_, size, solution, _) in enumerate(benchmark.SHORT_ANSWERS)
            ]

        output = io.StringIO()
        with patch.object(sys, "argv", args), patch.object(benchmark, "measure", side_effect=replies()), \
                redirect_stdout(output):
            benchmark.main()
        records = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual((records[0]["temperature"], records[0]["effort"]), (0, "low"))
        self.assertTrue(all(r["exact"] for r in records[1:-1]))
        self.assertEqual(records[-1]["median_request_s"], 3.5)
        for wrong in (True, False):
            invalid = replies()
            if wrong:
                invalid[-1] = (invalid[-1][0], "incorrect")
            else:
                invalid[-1][0]["finish"] = "length"
            with patch.object(sys, "argv", args), patch.object(benchmark, "measure", side_effect=invalid), \
                    redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "complete, correct"):
                benchmark.main()

    def test_summary_excludes_warmup_and_pause_and_marks_unfinished_answers(self):
        output = io.StringIO()
        count = len(benchmark.TASKS)
        sample = dict(prompt_tokens=512, completion_tokens=512, wall_seconds=10, decode_tok_s=60,
                      prefill_tok_s=1000, ttft_ms=520, visible=False, finish="length")
        replies = [({}, "323"), ({}, "warm")] + [(sample, "")] * count
        args = ["bench", "mere", "--port", "19542", "--prompt-tokens", "512", "--pause-seconds", "4"]
        with patch.object(sys, "argv", args), patch.object(benchmark, "measure", side_effect=replies), \
                patch.object(benchmark.time, "sleep") as sleep, redirect_stdout(output):
            benchmark.main()
        summary = json.loads(output.getvalue().splitlines()[-1])
        self.assertEqual(sleep.call_count, count)
        sleep.assert_called_with(4)
        self.assertEqual(summary["samples"], count)
        self.assertEqual(summary["capped"], count)
        self.assertEqual(summary["completed"], 0)
        self.assertAlmostEqual(summary["wall_tok_s"], 51.2)
