from contextlib import redirect_stdout
from email.message import Message
from importlib.util import module_from_spec, spec_from_file_location
from io import BytesIO, StringIO
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import wave


validation = Path(__file__).resolve().parents[1] / "validation"
sys.path.insert(0, str(validation))
spec = spec_from_file_location("qualify_audio_multichallenge", validation / "qualify-audio-multichallenge.py")
runner = module_from_spec(spec)
spec.loader.exec_module(runner)


class AudioMultiChallengeRouterTests(unittest.TestCase):
    def test_loopback_inference_requests_share_the_native_router_api_key(self):
        routes = {
            "/runtime/status": {"models": []},
            "/v1/models/sov": {"id": "sov"},
            "/v1/audio/transcriptions": {"text": "A recording"},
            "/v1/chat/completions": {"choices": [{"message": {"content": "Reply"}, "finish_reason": "stop"}]},
        }
        requested = []

        def respond(call, timeout):
            self.assertEqual(call.get_header("Authorization"), "Bearer local-test-key")
            self.assertEqual(timeout, 30)
            requested.append((call.selector, call.get_method()))
            response = BytesIO(json.dumps(routes[call.selector]).encode())
            response.status = 200
            return response

        with patch.dict(os.environ, {"MERERUN_API_KEY": "local-test-key"}), patch.object(
            runner.api.LOCAL_INFERENCE, "open", side_effect=respond
        ):
            compact, sov = "http://127.0.0.1:18970", "http://[::1]:18971"
            self.assertEqual(runner.runtime_json(compact, "/runtime/status", 30), routes["/runtime/status"])
            self.assertEqual(runner.runtime_json(sov, "/v1/models/sov", 30), routes["/v1/models/sov"])
            self.assertEqual(runner.api.transcribe(compact, "parakeet", b"audio", 30), "A recording")
            case = runner.api.Case("case-1", "VOICE_EDITING", [], "Reply")
            self.assertTrue(runner.api.complete(sov, "sov", case, 32, 30)["passed"])
        self.assertEqual(requested, [
            ("/runtime/status", "GET"), ("/v1/models/sov", "GET"),
            ("/v1/audio/transcriptions", "POST"), ("/v1/chat/completions", "POST"),
        ])

    def test_local_api_key_is_never_sent_to_a_remote_endpoint(self):
        with patch.dict(os.environ, {"MERERUN_API_KEY": "local-test-key"}), patch.object(
            runner.api.request, "urlopen"
        ) as remote:
            runner.api.open_inference("https://example.invalid", "/v1/chat/completions", 30)
        self.assertIsNone(remote.call_args.args[0].get_header("Authorization"))

    def test_loopback_inference_refuses_redirects_for_status_and_chat(self):
        for data in (None, b'{"model":"test"}'):
            for destination in ("http://localhost:18971/v1/models", "https://example.invalid/status"):
                with self.subTest(data=data, destination=destination):
                    request = runner.api.request.Request("http://localhost:18970/runtime/status", data)
                    request.add_unredirected_header("Authorization", "Bearer local-test-key")
                    headers = Message()
                    headers["Location"] = destination
                    with self.assertRaises(runner.api.error.HTTPError) as error:
                        runner.api.LOCAL_INFERENCE.error("http", request, BytesIO(), 302, "Found", headers)
                    with error.exception as response:
                        self.assertEqual(response.code, 302)

    def test_sequential_relay_requires_the_local_key_before_forwarding(self):
        serial_spec = spec_from_file_location("serial_voice_qualification", validation / "qualify-audio-multichallenge-serial.py")
        serial = module_from_spec(serial_spec)
        serial_spec.loader.exec_module(serial)
        cases = [
            ("local-test-key", None, 401),
            ("local-test-key", "Bearer wrong-key", 401),
            ("local-test-key", "Bearer local-test-key", 200),
            ("", None, 200),
        ]
        body = b'{"messages":[]}'
        for configured, supplied, status in cases:
            with self.subTest(supplied=supplied, status=status), patch.dict(os.environ, {"MERERUN_API_KEY": configured}):
                handler = Mock(return_value=(200, b'{"ok":true}'))
                errors = []
                with patch.object(serial, "ThreadingHTTPServer") as listener, serial.endpoint(handler, errors):
                    proxy = object.__new__(listener.call_args.args[1])
                    proxy.headers = {"Content-Type": "application/json", "Content-Length": str(len(body))}
                    if supplied is not None:
                        proxy.headers["Authorization"] = supplied
                    proxy.path = "/v1/chat/completions"
                    proxy.rfile, proxy.wfile = BytesIO(body), BytesIO()
                    proxy.send_response, proxy.send_header, proxy.end_headers = Mock(), Mock(), Mock()
                    proxy.do_POST()
                proxy.send_response.assert_called_once_with(status)
                self.assertEqual(errors, [])
                if status == 200:
                    handler.assert_called_once_with(proxy.path, "application/json", body)
                    self.assertEqual(json.loads(proxy.wfile.getvalue()), {"ok": True})
                else:
                    handler.assert_not_called()
                    self.assertEqual(proxy.rfile.tell(), 0)
                    self.assertEqual(json.loads(proxy.wfile.getvalue())["error"]["type"], "authentication_error")

    def test_sequential_sov_replay_retries_only_with_the_unframed_request(self):
        serial_spec = spec_from_file_location("serial_voice_qualification", validation / "qualify-audio-multichallenge-serial.py")
        serial = module_from_spec(serial_spec)
        serial_spec.loader.exec_module(serial)
        args = SimpleNamespace(directory=Path("/local benchmark"), sov_model=runner.SOV_MODEL, max_tokens=512)
        fixture = {"turns": [{"audio": "first.wav", "assistant_text": "What time?"},
                             {"audio": "last.wav", "assistant_text": None}]}
        last_audio = (args.directory / "clips" / "last.wav").as_uri()
        messages = [{"role": "system", "content": runner.PRIMARY},
                    {"role": "user", "content": [{"type": "audio_url", "audio_url": {
                        "url": (args.directory / "clips" / "first.wav").as_uri(),
                    }}]},
                    {"role": "assistant", "content": "What time?"},
                    {"role": "user", "content": [{"type": "audio_url", "audio_url": {"url": last_audio}}]}]
        request = {"model": runner.SOV_MODEL, "messages": messages, "temperature": 0, "max_tokens": 512}
        direct = serial.audit_original_history(runner, args, fixture, serial.encode(request))
        self.assertEqual(direct, serial.unframed_sov_request_hash(runner, args, fixture))
        framed = serial.audit_original_history(runner, args, fixture, serial.encode({
            **request, "messages": [{"role": "system", "content": "Framed reply."}, *messages[1:]],
        }))
        changed_budget = serial.audit_original_history(runner, args, fixture, serial.encode({**request, "max_tokens": 64}))
        compare = serial.comparable_sov_requests
        self.assertTrue(compare([direct], [direct], 1, direct))
        self.assertTrue(compare([direct, direct], [direct, direct], 2, direct))
        self.assertTrue(compare([direct, framed], [framed, direct], 2, direct))
        self.assertTrue(compare([direct, framed], [direct, framed, direct], 3, direct))
        self.assertFalse(compare([framed], [framed], 1, direct))
        self.assertFalse(compare([direct], [direct, direct], 2, direct))
        self.assertFalse(compare([direct, direct], [direct, direct, direct], 3, direct))
        self.assertFalse(compare([direct, framed], [direct, framed, framed], 3, direct))
        self.assertFalse(compare([direct, framed], [direct, framed, changed_budget], 3, direct))
        self.assertFalse(compare([direct, framed], [direct, direct, direct], 3, direct))
        self.assertFalse(compare([direct, framed], [direct, framed, direct], 2, direct))
        with self.assertRaisesRegex(ValueError, "original recordings and ordered assistant history"):
            serial.audit_original_history(runner, args, fixture, serial.encode({
                **request, "messages": [messages[0], messages[3], messages[2], messages[1]],
            }))

    @staticmethod
    def write_recording(path, frames):
        with wave.open(str(path), "wb") as file:
            file.setnchannels(1)
            file.setsampwidth(2)
            file.setframerate(16000)
            file.writeframes(frames)
        return path.read_bytes()

    def audio_mc_fixtures(self, directory, two_turns):
        fixtures = []
        (directory / "clips").mkdir()
        for index in range(6):
            identity = f"case-{index}"
            clip = f"{identity}.wav"
            recording = self.write_recording(directory / "clips" / clip, identity.encode())
            rubric = ["First requirement", "Second requirement"]
            turns = [{"audio": clip, "sha256": hashlib.sha256(recording).hexdigest(),
                      "reference_text": "A recording", "assistant_text": None}]
            if two_turns:
                turns[0]["assistant_text"] = "Earlier answer."
                followup = f"{identity}-followup.wav"
                samples = self.write_recording(directory / "clips" / followup, followup.encode() * 2)
                turns.append({"audio": followup, "sha256": hashlib.sha256(samples).hexdigest(),
                              "reference_text": f"Follow-up {index}", "assistant_text": None})
            fixtures.append({"id": identity, "axis": "VOICE_EDITING", "rubric": rubric, "turns": turns})
        return fixtures

    def qualification_fixture(self, directory, *, compact=5, grade_pairs=None, revision=runner.REVISION,
                              two_turns=False, prepared_earlier=None):
        grade_pairs = grade_pairs or {}
        generations, packet, key, grades = [], [], {}, {}
        manifest = directory / "fixtures.json"
        if prepared_earlier is None:
            fixtures = self.audio_mc_fixtures(directory, two_turns)
            runner.write_json(manifest, {"cases": fixtures, "revision": revision, "excluded_ids": ["old"]})
            earlier = directory / "earlier.json"
            runner.write_json(earlier, {"cases": [{"id": "old"}]})
        else:
            earlier = prepared_earlier
            fixtures = json.loads(manifest.read_bytes())["cases"]
        for index, fixture in enumerate(fixtures):
            identity, turns = fixture["id"], fixture["turns"]
            small = index < compact
            row = {"id": identity, "route": "small" if small else "sov",
                   "transcripts": [turn["reference_text"] for turn in turns],
                   "detector": {"reason": "no_correction_detected" if small else "spoken_correction"},
                   "primary": {"answer": "Compact answer", "finish_reason": "stop"},
                   "sov": {"answer": "Direct SOV answer"},
                   "router": {"answer": "Compact answer" if small else "Routed answer"},
                   "transcription_seconds": 1, "detection_seconds": 1, "total_seconds": 3}
            generations.append(row)
            key[identity] = runner.grading_labels(row)
            chosen = runner.router_answer_key(row)
            router_bits, sov_bits = grade_pairs.get(index, ([True, True], [True, True]))
            marks = {"primary": [True, True], "sov": sov_bits, chosen: router_bits}
            grades[identity] = {label: marks[model] for label, model in key[identity].items()}
            packet.append(runner.grading_entry(fixture, row, key[identity]))
        binary = directory / "mere.run"
        binary.write_bytes(b"frozen native executable")
        policy = runner.api.native_router_policy_path(binary)
        policy.parent.mkdir(parents=True)
        policy.write_text("{}")
        runner.write_json(directory / "settings.json", {
            "fixtures_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(), "policy": "corrections",
            "small_model": runner.COMPACT_MODEL, "asr_model": runner.ASR_MODEL, "sov_model": runner.SOV_MODEL,
            **runner.api.native_router_fingerprint(binary),
        })
        runner.write_json(directory / "grading-packet.json", packet)
        runner.write_json(directory / "grading-key.json", key)
        runner.write_json(directory / "grades.json", grades)
        (directory / "generations.jsonl").write_text("".join(json.dumps(row) + "\n" for row in generations))
        return binary, earlier

    def bind_qualification_checkpoints(self, directory):
        settings_path = directory / "settings.json"
        settings = json.loads(settings_path.read_text())
        settings["native_harness_version"] = runner.NATIVE_HARNESS_VERSION
        settings["checkpoints"] = {
            settings[key]: {"files": {name: {"bytes": 80, "sha256": "a" * 64}
                                     for name in ("config.json", "model.safetensors")}, "runtime": {}}
            for key in ("small_model", "asr_model", "sov_model")
        }
        runner.write_json(settings_path, settings)
        journal = directory / "generations.jsonl"
        rows = [json.loads(line) for line in journal.read_text().splitlines()]
        digest = runner.checkpoint_digest(settings["checkpoints"])
        for row in rows:
            row["checkpoints_sha256"] = digest
        journal.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return digest

    def test_native_counts_actual_sov_requests_and_retries(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            binary, earlier = self.qualification_fixture(directory, compact=4)

            def qualify():
                return runner.qualify(directory, binary, earlier, 6)

            self.assertNotIn("sov_requests", qualify())
            journal = directory / "generations.jsonl"
            rows = [json.loads(line) for line in journal.read_text().splitlines()]
            for row, count in zip(rows, [0, 0, 0, 0, 2, 1], strict=True):
                row["fallback_requests"] = count

            def save():
                journal.write_text("".join(json.dumps(row) + "\n" for row in rows))

            save()
            report = qualify()
            self.assertEqual(report["compact_routes"]["observed"], 4)
            self.assertEqual(report["sov_requests"], {"router": 3, "always_sov": 6, "router_retries": 1})
            for index, count in [(0, 1), (4, False), (5, 0), (5, -1)]:
                with self.subTest(index=index, count=count):
                    previous = rows[index]["fallback_requests"]
                    rows[index]["fallback_requests"] = count
                    save()
                    with self.assertRaisesRegex(ValueError, "Invalid fallback request count"):
                        qualify()
                    rows[index]["fallback_requests"] = previous
            del rows[5]["fallback_requests"]
            save()
            with self.assertRaisesRegex(ValueError, "Invalid fallback request count"):
                qualify()

    def test_qualification_requires_rounding_up_to_eighty_percent(self):
        for kept in (4, 5):
            with self.subTest(kept=kept), TemporaryDirectory() as temporary:
                directory = Path(temporary)
                binary, earlier = self.qualification_fixture(directory, compact=kept)
                result = runner.qualify(directory, binary, earlier, 6)
                self.assertEqual(result["qualified"], kept == 5)
                self.assertEqual(result["compact_routes"], {"observed": kept, "required": 5})
                self.assertFalse((directory / "report.json").exists())

    def test_qualification_checks_full_conversations_and_rubric_items_independently(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            binary, earlier = self.qualification_fixture(directory, grade_pairs={
                0: ([True, False], [True, True]),
                1: ([True, False], [False, False]),
            })
            result = runner.qualify(directory, binary, earlier, 7)
            self.assertFalse(result["qualified"])
            self.assertFalse(result["checks"]["minimum_conversations"])
            self.assertFalse(result["checks"]["full_conversation_parity"])
            self.assertTrue(result["checks"]["rubric_item_parity"])

    def test_scoring_rejects_conversations_without_scorable_rubrics(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            self.qualification_fixture(directory)
            manifest, generations, grades, key, settings = runner.load_scoring_inputs(directory)
            data = json.loads(manifest)
            for rubric in ([], [" "]):
                with self.subTest(rubric=rubric):
                    data["cases"][0]["rubric"] = rubric
                    grades["case-0"] = {label: [True] * len(rubric) for label in key["case-0"]}
                    with self.assertRaisesRegex(ValueError, "nonblank rubric item: case-0"):
                        runner.scoring_report(data, generations, grades, key, settings)

    def test_identical_baseline_replies_require_the_same_rubric_grades(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            self.qualification_fixture(directory)
            manifest, generations, grades, key, settings = runner.load_scoring_inputs(directory)
            row = generations[0]
            row["sov"]["answer"] = row["primary"]["answer"]
            label = next(label for label, model in key[row["id"]].items() if model == "sov")
            grades[row["id"]][label] = [True, False]
            with self.assertRaisesRegex(ValueError, "Identical replies have conflicting rubric grades for case-0"):
                runner.scoring_report(json.loads(manifest), generations, grades, key, settings)
            grades[row["id"]][label] = [True, True]
            summary = runner.scoring_report(json.loads(manifest), generations, grades, key, settings)["summary"]["all"]
            self.assertEqual(summary["compact_items"], summary["sov_items"])

    def test_qualification_checks_frozen_exclusions_and_reused_recording_bytes(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            binary, earlier = self.qualification_fixture(directory)
            digest = hashlib.sha256((directory / "clips/case-0.wav").read_bytes()).hexdigest()
            runner.write_json(earlier, {"cases": [{"id": "old", "turns": [{"sha256": digest}]}, {"id": "case-1"}]})
            result = runner.qualify(directory, binary, earlier, 6)
            self.assertFalse(result["checks"]["disjoint_holdout"])
            self.assertEqual(result["overlapping_conversation_ids"], ["case-1"])
            self.assertEqual(result["missing_frozen_exclusions"], ["case-1"])
            self.assertEqual(result["reused_recording_hashes"], [digest])

    def test_archive_exclusions_verifies_legacy_audio_and_adds_sample_hashes(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            self.qualification_fixture(directory, two_turns=True)
            source = directory / "fixtures.json"
            original = source.read_bytes()
            first = json.loads(original)["cases"][0]
            result = runner.archive_exclusions([directory, directory], ["incomplete"])
            self.assertEqual(len(result["cases"]), 7)
            self.assertEqual(result["cases"][-1], {"id": "incomplete"})
            self.assertEqual(result["cases"][0], {
                "id": first["id"],
                "turns": [{"reference_text": turn["reference_text"], "sha256": turn["sha256"],
                           "pcm_sha256": runner.pcm_recording(directory / "clips" / turn["audio"])[0]}
                          for turn in first["turns"]],
            })
            self.assertEqual(source.read_bytes(), original)
            clip = directory / "clips" / first["turns"][0]["audio"]
            self.write_recording(clip, b"changed samples!")
            with self.assertRaisesRegex(ValueError, "Recording does not match the prepared fixture"):
                runner.archive_exclusions([directory], [])

    def test_archive_exclusions_rejects_conflicting_prepared_conversations(self):
        with TemporaryDirectory() as temporary:
            first, second = (Path(temporary) / name for name in ("first", "second"))
            for directory in (first, second):
                directory.mkdir()
                self.qualification_fixture(directory)
            source = second / "fixtures.json"
            fixture = json.loads(source.read_bytes())
            fixture["cases"][0]["turns"][0]["reference_text"] = "Different published dialogue"
            runner.write_json(source, fixture)
            with self.assertRaisesRegex(ValueError, "Conflicting prepared conversations: case-0"):
                runner.archive_exclusions([first, second], [])

    def test_qualification_rejects_reused_pcm_with_different_wav_metadata(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            binary, earlier = self.qualification_fixture(directory)
            current = directory / "clips/case-0.wav"
            prior_run = directory / "prior"
            (prior_run / "clips").mkdir(parents=True)
            old = prior_run / "clips/earlier.wav"
            audio = current.read_bytes()
            metadata = b"JUNK\x02\0\0\0xx"
            header = audio[:4] + (len(audio) + len(metadata) - 8).to_bytes(4, "little") + audio[8:12]
            old.write_bytes(header + metadata + audio[12:])
            pcm, _ = runner.pcm_recording(old)
            runner.write_json(prior_run / "fixtures.json", {"cases": [{"id": "old", "turns": [{
                "audio": old.name, "reference_text": "Earlier request",
                "sha256": hashlib.sha256(old.read_bytes()).hexdigest(),
            }]}]})
            runner.write_json(earlier, runner.archive_exclusions([prior_run], []))
            result = runner.qualify(directory, binary, earlier, 6)
            self.assertFalse(result["checks"]["disjoint_holdout"])
            self.assertEqual(result["reused_recording_hashes"], [])
            self.assertEqual(result["reused_pcm_hashes"], [pcm])

    def test_qualification_requires_the_selected_dataset_revision(self):
        revision = "a" * 40
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            binary, earlier = self.qualification_fixture(directory, revision=revision)
            with self.assertRaisesRegex(ValueError, "dataset revision"):
                runner.qualify(directory, binary, earlier, 6)
            result = runner.qualify(directory, binary, earlier, 6, revision=revision)
            self.assertTrue(result["qualified"])
            self.assertEqual(result["dataset_revision"], revision)

    def independent_source(self, directory, count, turn_count=3):
        cases = []
        for index in range(count):
            identity = f"independent-{index}"
            turns = []
            for number in range(turn_count):
                audio = f"{identity}-{number}.wav"
                data = self.write_recording(directory / audio, (index * turn_count + number).to_bytes(2, "little") * 16)
                turns.append({
                    "audio": audio, "sha256": hashlib.sha256(data).hexdigest(),
                    "reference_text": f"Conversation {index}, spoken turn {number}.",
                    "assistant_text": f"Earlier answer {number}." if number + 1 < turn_count else None,
                })
            cases.append({
                "id": identity, "axis": runner.AXES[index % len(runner.AXES)], "speaker": f"speaker-{index % 10}",
                "tags": sorted(runner.INDEPENDENT_TAGS), "rubric": ["First requirement", "Second requirement"], "turns": turns,
            })
        source = directory / "manifest.json"
        runner.write_json(source, {"dataset": runner.INDEPENDENT_DATASET, "cases": cases})
        earlier = directory / "earlier.json"
        runner.write_json(earlier, {"cases": [{"id": "old"}]})
        return source, earlier

    def test_independent_prepare_preserves_all_turns_in_a_long_conversation(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, earlier = self.independent_source(root, 1, turn_count=13)
            output = root / "prepared"
            runner.prepare_independent(output, source, earlier)
            original, = json.loads(source.read_bytes())["cases"]
            case, = json.loads((output / "fixtures.json").read_bytes())["cases"]
            self.assertEqual(len(case["turns"]), 13)
            expected = [(turn["reference_text"], turn["assistant_text"], turn["sha256"]) for turn in original["turns"]]
            self.assertEqual([(turn["reference_text"], turn["assistant_text"], turn["sha256"])
                              for turn in case["turns"]], expected)
            self.assertEqual((output / "clips/0001-13.wav").read_bytes(),
                             (root / "independent-0-12.wav").read_bytes())

    def test_independent_qualification_requires_a_separate_pinned_source_and_at_least_150_cases(self):
        for count in (149, 150):
            with self.subTest(count=count), TemporaryDirectory() as temporary:
                root = Path(temporary)
                directory = root / "prepared"
                source, earlier = self.independent_source(root, count)
                runner.prepare_independent(directory, source, earlier)
                binary, earlier = self.qualification_fixture(directory, compact=count - count // 5,
                                                             prepared_earlier=earlier)
                with self.assertRaisesRegex(ValueError, "qualify independent human recordings explicitly"):
                    runner.qualify(directory, binary, earlier, 1)
                with self.assertRaisesRegex(ValueError, "needs the frozen native checkpoint manifest"):
                    runner.qualify(directory, binary, earlier, 1, independent_source=source)
                digest = self.bind_qualification_checkpoints(directory)
                legacy = runner.qualify(directory, binary, earlier, 1, independent_source=source)
                self.assertFalse(legacy["checks"]["frozen_evaluation_plan"])
                self.assertFalse(legacy["qualified"])
                manifest, generations, _, _, checkpoint_reference = runner.load_scoring_inputs(directory)
                reference = root / "observed-settings.json"
                runner.write_json(reference, checkpoint_reference)
                flags = SimpleNamespace(directory=directory, router_binary=binary, checkpoint_reference=reference,
                                        policy="corrections", small_model=runner.COMPACT_MODEL, asr_model=runner.ASR_MODEL,
                                        sov_model=runner.SOV_MODEL, timeout=30, max_tokens=512, sequential=False)
                with self.assertRaisesRegex(ValueError, "before calibration or generation"):
                    runner.freeze_evaluation(flags)
                for name in ("settings.json", "generations.jsonl", "grading-packet.json", "grading-key.json", "grades.json"):
                    (directory / name).unlink()
                plan_sha = runner.freeze_evaluation(flags)
                plan = json.loads((directory / runner.EVALUATION_PLAN).read_bytes())
                self.assertEqual(plan["grading_rules"], list(runner.BLIND_GRADING_RULES))
                with self.assertRaises(FileExistsError):
                    runner.freeze_evaluation(flags)
                rows = {row["id"]: {**row, "axis": fixture["axis"], "reason": row["detector"]["reason"]}
                        for row, fixture in zip(generations, json.loads(manifest)["cases"], strict=True)}
                checkpoints = Mock(manifest=checkpoint_reference["checkpoints"])
                with patch.object(runner, "NativeCheckpoints", return_value=checkpoints) as observe, patch.object(
                    runner, "evaluate_native", side_effect=lambda _, fixture, pool: rows[fixture["id"]]
                ) as generate, redirect_stdout(StringIO()):
                    flags.max_tokens = 128
                    with self.assertRaisesRegex(ValueError, "runtime options differ"):
                        runner.benchmark(flags)
                    observe.assert_not_called()
                    flags.max_tokens = 512
                    observed = checkpoints.manifest[flags.small_model]["runtime"]
                    observed["max_input_tokens"] = 8192
                    with self.assertRaisesRegex(ValueError, "observed checkpoints"):
                        runner.benchmark(flags)
                    generate.assert_not_called()
                    observed.clear()
                    runner.benchmark(flags)
                    self.assertEqual(generate.call_count, count)
                    runner.benchmark(flags)
                    self.assertEqual(generate.call_count, count)
                key = json.loads((directory / "grading-key.json").read_bytes())
                self.assertTrue(any(key[identity] != runner.grading_labels(row) for identity, row in rows.items()))
                self.assertEqual(key, {identity: runner.grading_labels(row, plan["grading_seed"])
                                       for identity, row in rows.items()})
                runner.write_json(directory / "grades.json", {identity: {label: [True, True] for label in labels}
                                                              for identity, labels in key.items()})
                with self.assertRaisesRegex(ValueError, "checksum recorded before the run"):
                    runner.qualify(directory, binary, earlier, 1, independent_source=source,
                                   evaluation_plan_sha256="0" * 64)
                result = runner.qualify(directory, binary, earlier, 1, independent_source=source,
                                        evaluation_plan_sha256=plan_sha)
                self.assertEqual(result["checks"]["minimum_conversations"], count == 150)
                self.assertFalse(result["checks"]["compact_device_profile"])
                self.assertFalse(result["qualified"])
                self.assertEqual({name for name, passed in result["checks"].items() if not passed},
                                 {"compact_device_profile"} if count == 150
                                 else {"compact_device_profile", "minimum_conversations"})
                self.assertEqual(result["evaluation_plan_sha256"], plan_sha)
                self.assertEqual(result["dataset"], runner.INDEPENDENT_DATASET)
                self.assertEqual(result["dataset_revision"], hashlib.sha256(source.read_bytes()).hexdigest())
                self.assertEqual(result["checkpoints_sha256"], digest)
                self.assertEqual(result["conversations"], {"observed": count, "minimum": 150})
                self.assertTrue(result["checks"]["axis_and_voice_coverage"])
                with redirect_stdout(StringIO()):
                    runner.score(directory)
                report = json.loads((directory / "report.json").read_bytes())
                self.assertEqual(set(report["voice_conditions"]), runner.INDEPENDENT_TAGS)
                self.assertEqual(report["voice_conditions"]["interruption"]["conversations"], count)
                settings_path = directory / "settings.json"
                saved = settings_path.read_bytes()
                changed = json.loads(saved)
                del changed["evaluation_plan_sha256"]
                runner.write_json(settings_path, changed)
                with self.assertRaisesRegex(ValueError, "did not start with the frozen evaluation plan"):
                    runner.score(directory)
                settings_path.write_bytes(saved)
                self.assertEqual((directory / "clips/0001-01.wav").read_bytes(),
                                 (root / "independent-0-0.wav").read_bytes())

                source_data = json.loads(source.read_bytes())
                source_data["cases"][0]["turns"][0]["assistant_text"] = "Changed earlier answer."
                runner.write_json(source, source_data)
                with self.assertRaisesRegex(ValueError, "differ from the pinned independent manifest"):
                    runner.qualify(directory, binary, earlier, 1, independent_source=source)

    def test_independent_prepare_rejects_rewrapped_earlier_audio_and_keeps_output_unwritten(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, earlier = self.independent_source(root, 1)
            original = root / "independent-0-0.wav"
            old_bytes = original.read_bytes() + b"trailing metadata"
            previous = root / "previous.wav"
            previous.write_bytes(old_bytes)
            pcm, _ = runner.pcm_recording(previous)
            runner.write_json(earlier, {"cases": [{"id": "old", "turns": [{
                "sha256": hashlib.sha256(old_bytes).hexdigest(), "pcm_sha256": pcm, "reference_text": "An older turn",
            }]}]})
            directory = root / "prepared"
            with self.assertRaisesRegex(ValueError, "reuses recording samples"):
                runner.prepare_independent(directory, source, earlier)
            self.assertFalse(directory.exists())

    def test_qualification_rejects_republished_user_dialogue(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            binary, earlier = self.qualification_fixture(directory, two_turns=True)
            earlier_samples = b"earlier samples!"
            earlier_recording = self.write_recording(directory / "older.wav", earlier_samples)
            old_hashes = {"sha256": hashlib.sha256(earlier_recording).hexdigest(),
                          "pcm_sha256": hashlib.sha256(earlier_samples).hexdigest()}
            old_turn = {"reference_text": "A RECORDING!", "assistant_text": "Different earlier answer.", **old_hashes}
            older = {"id": "old", "turns": [old_turn, {"reference_text": "Follow up, 0.", **old_hashes}]}
            runner.write_json(earlier, {"cases": [older]})
            result = runner.qualify(directory, binary, earlier, 6)
            self.assertFalse(result["checks"]["disjoint_holdout"])
            self.assertEqual(result["overlapping_conversation_ids"], [])
            self.assertEqual(result["reused_recording_hashes"], [])
            self.assertEqual(result["reused_pcm_hashes"], [])
            self.assertEqual(result["reused_user_dialogue_ids"], ["case-0"])

            older["turns"][1]["reference_text"] = "Follow up, 7."
            runner.write_json(earlier, {"cases": [older]})
            result = runner.qualify(directory, binary, earlier, 6)
            self.assertTrue(result["checks"]["disjoint_holdout"])
            self.assertEqual(result["reused_user_dialogue_ids"], [])

    def test_qualification_rejects_a_changed_exclusion_manifest(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            binary, earlier = self.qualification_fixture(directory)
            manifest = directory / "fixtures.json"
            fixtures = json.loads(manifest.read_text())
            fixtures["excluded_fixtures_sha256"] = hashlib.sha256(earlier.read_bytes()).hexdigest()
            runner.write_json(manifest, fixtures)
            settings_path = directory / "settings.json"
            settings = json.loads(settings_path.read_text())
            settings["fixtures_sha256"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
            runner.write_json(settings_path, settings)
            self.assertTrue(runner.qualify(directory, binary, earlier, 6)["qualified"])
            runner.write_json(earlier, {"cases": []})
            with self.assertRaisesRegex(ValueError, "exclusion manifest frozen at preparation"):
                runner.qualify(directory, binary, earlier, 6)

    def test_preparation_pins_public_audio_and_keeps_revision_caches_separate(self):
        revision = "a" * 40
        remote = "https://datasets-server.huggingface.co/cached-assets/ScaleAI/audiomc/--"
        urls = [f"{remote}/{revision}/--/default/test/12/audio/clip{number}.wav" for number in (1, 2)]
        row = {f"user_turn_{number}_audio": [] for number in range(1, 9)}
        row.update({"id": "recording", "assistant_turn_1_transcript": "Earlier answer.", "rubric": '["One criterion"]'})
        for index, url in enumerate(urls, 1):
            row[f"user_turn_{index}_audio"] = [{"src": url}]
            row[f"user_turn_{index}_transcript"] = f"User turn {index}."
        with TemporaryDirectory() as temporary, patch.object(runner, "select", return_value=([("VOICE_EDITING", 12, row)], [12])):
            directory = Path(temporary)
            clips = directory / "clips"
            clips.mkdir()
            earlier = directory / "earlier.json"
            runner.write_json(earlier, {"cases": [{"id": "old-case"}]})
            for index in (1, 2):
                self.write_recording(clips / f"{revision}-recording-{index}.wav", bytes([index, 0]))
                (clips / f"recording-{index}.wav").write_text("Old revision fixture")
            runner.prepare(directory, None, revision=revision, exclude_fixtures=earlier)
            data = json.loads((directory / "fixtures.json").read_text())
            self.assertEqual(data["revision"], revision)
            self.assertEqual(data["excluded_fixtures_sha256"], hashlib.sha256(earlier.read_bytes()).hexdigest())
            self.assertEqual(data["excluded_ids"], ["old-case"])
            self.assertEqual(data["cases"][0]["turns"][0]["audio"], f"{revision}-recording-1.wav")
            self.assertEqual(data["cases"][0]["turns"][0]["pcm_sha256"], hashlib.sha256(b"\x01\x00").hexdigest())
            for changed in (urls[0].replace(revision, runner.REVISION), urls[0].replace("ScaleAI", "SomeOtherOrg")):
                with self.subTest(url=changed), self.assertRaisesRegex(ValueError, "asset source or revision"):
                    row["user_turn_1_audio"][0]["src"] = changed
                    runner.prepare(directory, None, revision=revision)

    def test_score_and_qualification_reject_stale_grading_packets_and_duplicate_generations(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            binary, earlier = self.qualification_fixture(directory)
            packet = directory / "grading-packet.json"
            original = packet.read_text()
            altered = json.loads(original)
            altered[0]["answers"]["A"] = "A different reply"
            runner.write_json(packet, altered)
            with self.assertRaisesRegex(ValueError, "grading files do not match"):
                runner.qualify(directory, binary, earlier, 6)
            with self.assertRaisesRegex(ValueError, "grading files do not match"):
                runner.score(directory)
            self.assertFalse((directory / "report.json").exists())
            packet.write_text(original)
            journal = directory / "generations.jsonl"
            journal.write_text(journal.read_text() * 2)
            with self.assertRaisesRegex(ValueError, "same unique conversation IDs"):
                runner.qualify(directory, binary, earlier, 6)
            with self.assertRaisesRegex(ValueError, "same unique conversation IDs"):
                runner.score(directory)
            self.assertFalse((directory / "report.json").exists())

    def test_score_rejects_changed_rubrics_and_recordings(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            self.qualification_fixture(directory)
            manifest = directory / "fixtures.json"
            original = manifest.read_bytes()
            altered = json.loads(original)
            fixture = altered["cases"][0]
            fixture["rubric"][0] = "A changed rubric item."
            runner.write_json(manifest, altered)
            with self.assertRaisesRegex(ValueError, "prepared fixtures do not match the frozen run"):
                runner.score(directory)
            manifest.write_bytes(original)
            recording = directory / "clips" / fixture["turns"][0]["audio"]
            recording.write_bytes(recording.read_bytes() + b"changed")
            with self.assertRaisesRegex(ValueError, "Recording does not match the prepared fixture"):
                runner.score(directory)
            self.assertFalse((directory / "report.json").exists())

    def test_native_qualification_requires_generations_bound_to_checkpoint_manifest(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            binary, earlier = self.qualification_fixture(directory)
            settings_path = directory / "settings.json"
            settings = json.loads(settings_path.read_text())
            settings["native_harness_version"] = runner.NATIVE_HARNESS_VERSION
            runner.write_json(settings_path, settings)
            with self.assertRaisesRegex(ValueError, "missing its checkpoint manifest"):
                runner.qualify(directory, binary, earlier, 6)

            digest = self.bind_qualification_checkpoints(directory)
            result = runner.qualify(directory, binary, earlier, 6)
            self.assertTrue(result["qualified"])
            self.assertEqual(result["checkpoints_sha256"], digest)

            settings = json.loads(settings_path.read_text())
            settings["checkpoints"][runner.SOV_MODEL]["files"]["model.safetensors"]["sha256"] = "b" * 64
            runner.write_json(settings_path, settings)
            with self.assertRaisesRegex(ValueError, "checkpoint manifest does not match the generated replies"):
                runner.qualify(directory, binary, earlier, 6)
            with self.assertRaisesRegex(ValueError, "checkpoint manifest does not match the generated replies"):
                runner.score(directory)

    def test_qualification_pairs_compact_device_profile_with_quality_run(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            binary, earlier = self.qualification_fixture(directory)
            self.bind_qualification_checkpoints(directory)
            settings_path = directory / "settings.json"
            _, generations, _, _, settings = runner.load_scoring_inputs(directory)
            settings.update(max_tokens=512, release_transcription=True, verify_bystanders=False)
            runner.write_json(settings_path, settings)
            journal = directory / "generations.jsonl"
            for row in generations:
                row["router"]["finish_reason"] = "stop"
            journal.write_text("".join(json.dumps(row) + "\n" for row in generations))
            cap = runner.COMPACT_DEVICE_BYTES
            sample = {"pid": 42, "lifetime_peak_physical_footprint_bytes": cap - 100}
            client_peak = runner.api.ROUTER_CLIENT_PEAK
            device = {field: settings[field] for field in (
                "native_router_sha256", "native_policy_sha256", "fixtures_sha256", "max_tokens",
                "release_transcription", "verify_bystanders",
            )}
            device.update(
                checkpoints={identity: settings["checkpoints"][identity] for identity in (runner.COMPACT_MODEL, runner.ASR_MODEL)},
                server_processes={"compact": {"pid": 42, "model": runner.COMPACT_MODEL}},
                host_memory={"hardware_model": "Macmini9,1"}, machine_bytes=cap,
                memory_before_warmup={"compact": sample.copy()}, memory_after={"compact": sample.copy()},
                warmup_id="case-0", warmup_route={"route": "small", client_peak: 95,
                    **runner.compact_reply_signature(generations[0]["transcripts"], generations[0]["router"])},
                runs=[{"id": row["id"], "memory_after": sample.copy(), "routed": {
                    "route": "small", "end_to_end_seconds": index + 1.0, client_peak: 50 + index,
                    **runner.compact_reply_signature(row["transcripts"], row["router"]),
                }} for index, row in enumerate(generations[:2])],
            )
            path = directory / "profile-compact.json"

            def qualify():
                runner.write_json(path, device)
                return runner.qualify(directory, binary, earlier, 6, compact_device_profile=path)

            report = qualify()
            self.assertTrue(report["qualified"])
            self.assertEqual(report["compact_device"]["peak_physical_footprint_bytes"], cap - 100)
            self.assertEqual(report["compact_device"][client_peak], 95)
            self.assertEqual(report["compact_device"]["compact_path_peak_upper_bound_bytes"], cap - 5)
            self.assertEqual(report["compact_device"]["median_end_to_end_seconds"], 1.5)
            self.assertEqual(report["compact_device"]["p95_end_to_end_seconds"], 2.0)
            self.assertEqual(report["compact_device"]["workload_ids"], ["case-0", "case-1"])
            self.assertEqual(report["compact_device"]["output_mismatch_ids"], [])

            warmup = device.pop("warmup_route")
            with self.assertRaisesRegex(ValueError, "needs router client memory for warmup and every measured route"):
                qualify()
            measured = [row["routed"].pop(client_peak) for row in device["runs"]]
            report = qualify()
            self.assertFalse(report["qualified"])
            self.assertIsNone(report["compact_device"]["compact_path_peak_upper_bound_bytes"])
            for row, value in zip(device["runs"], measured, strict=True):
                row["routed"][client_peak] = value
            device["warmup_route"] = {**warmup, client_peak: 101}
            report = qualify()
            self.assertTrue(report["checks"]["compact_device_peak"])
            self.assertFalse(report["checks"]["compact_device_path_peak"])
            self.assertFalse(report["qualified"])
            device["warmup_route"] = warmup

            answer_sha = device["runs"][0]["routed"]["answer_sha256"]
            for routed in (device["warmup_route"], device["runs"][0]["routed"]):
                routed["answer_sha256"] = "a" * 64
                report = qualify()
                self.assertFalse(report["qualified"])
                self.assertFalse(report["checks"]["compact_device_output"])
                self.assertEqual(report["compact_device"]["output_mismatch_ids"], ["case-0"])
                routed["answer_sha256"] = answer_sha
            device["host_memory"]["hardware_model"] = "VirtualMac2,1"
            report = qualify()
            self.assertFalse(report["qualified"])
            self.assertFalse(report["checks"]["compact_device_hardware"])
            device["host_memory"]["hardware_model"] = "Macmini9,1"
            device["machine_bytes"] = 16 * cap
            report = qualify()
            self.assertFalse(report["qualified"])
            self.assertFalse(report["checks"]["compact_device_hardware"])
            device["machine_bytes"] = cap
            device["memory_after"]["compact"]["lifetime_peak_physical_footprint_bytes"] = cap + 1
            report = qualify()
            self.assertFalse(report["qualified"])
            self.assertFalse(report["checks"]["compact_device_peak"])
            device["memory_after"]["compact"]["lifetime_peak_physical_footprint_bytes"] = cap - 101
            with self.assertRaisesRegex(ValueError, "ordered lifetime memory peaks"):
                qualify()
            device["memory_after"]["compact"] = sample.copy()
            device["fixtures_sha256"] = "b" * 64
            with self.assertRaisesRegex(ValueError, "disagree on fixtures_sha256"):
                qualify()
            device["fixtures_sha256"] = settings["fixtures_sha256"]
            device["checkpoints"][runner.ASR_MODEL]["runtime"] = {"variant": "different"}
            with self.assertRaisesRegex(ValueError, "different compact checkpoints"):
                qualify()
            device["checkpoints"][runner.ASR_MODEL] = json.loads(settings_path.read_text())["checkpoints"][runner.ASR_MODEL]
            device["runs"][0]["id"] = "case-5"
            with self.assertRaisesRegex(ValueError, "needs a compact route from the frozen quality run"):
                qualify()

    def benchmark_args(self, directory):
        return SimpleNamespace(directory=directory, small_model="gemma", asr_model="parakeet", sov_model="sov",
                               max_tokens=512, timeout=30, policy="agreement", router_binary=None)

    def native_benchmark_fixture(self, directory):
        binary, _ = self.qualification_fixture(directory)
        row = json.loads((directory / "generations.jsonl").read_text().splitlines()[0])
        row["axis"] = "VOICE_EDITING"
        row["reason"] = row["detector"]["reason"]
        fixture_path = directory / "fixtures.json"
        fixture = json.loads(fixture_path.read_text())["cases"][0]
        runner.write_json(fixture_path, {"cases": [fixture]})
        for name in ("generations.jsonl", "settings.json", "grading-packet.json", "grading-key.json"):
            (directory / name).unlink()
        args = self.benchmark_args(directory)
        args.small_endpoint, args.sov_endpoint = "http://localhost:1", "http://localhost:2"
        args.router_binary, args.policy = binary, "corrections"
        for identity in (args.small_model, args.asr_model, args.sov_model):
            model = directory / identity
            model.mkdir()
            (model / "config.json").write_text("{}")
            (model / "model.safetensors").write_bytes(b"original")
        return args, row

    def mock_checkpoint_runtime(self, args):
        asr = {"kind": "transcription", "ready": False}
        compact = {"process": {"processID": 1, "startedAt": 10}, "sidecars": {"residents": [asr]}}
        sov = {"process": {"processID": 2, "startedAt": 20}}
        for status, identity in ((compact, args.small_model), (sov, args.sov_model)):
            status["models"] = [{"id": identity, "ready": True, "engine": "text-chat-gemma4",
                                 "installPath": str(args.directory / identity),
                                 "prefixKVCache": {"enabled": True, "maxEntries": 4, "hits": 0}}]
        models = {args.small_endpoint: compact, args.sov_endpoint: sov}
        limits = {endpoint: {"max_input_tokens": 32768, "max_tokens": 4096} for endpoint in models}

        def status(endpoint, route, _):
            return models[endpoint] if route == "/runtime/status" else limits[endpoint]

        def warmup(endpoint, identity, wav, timeout):
            self.assertEqual((endpoint, identity, timeout), (args.small_endpoint, args.asr_model, args.timeout))
            self.assertEqual(wav, (args.directory / "clips/case-0.wav").read_bytes())
            asr.update(ready=True, modelID=args.asr_model, modelPath=str(args.directory / args.asr_model),
                       variant="parakeet")
            return "A recording"

        return models, limits, status, warmup

    def test_native_resume_rehashes_checkpoint_files_and_checks_runtime_settings(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            args, row = self.native_benchmark_fixture(directory)
            models, limits, status, warmup = self.mock_checkpoint_runtime(args)
            # Managed installs use links to content in the shared cache.
            target = directory / "shared-cache"
            weights = directory / args.sov_model / "model.safetensors"
            weights.rename(target)
            weights.symlink_to(target)
            with patch.object(runner, "runtime_json", side_effect=status), patch.object(
                runner.api, "transcribe", side_effect=warmup
            ) as transcribe, patch.object(runner, "evaluate_native", return_value=row) as evaluate, redirect_stdout(StringIO()):
                runner.benchmark(args)
                transcribe.assert_called_once()
                journal = directory / "generations.jsonl"
                original = journal.read_bytes()
                checkpoints = json.loads((directory / "settings.json").read_text())["checkpoints"]
                self.assertEqual(checkpoints[args.sov_model]["files"]["model.safetensors"]["sha256"],
                                 hashlib.sha256(b"original").hexdigest())
                self.assertEqual(checkpoints[args.small_model]["runtime"]["prefixKVCache"],
                                 {"enabled": True, "maxEntries": 4})
                self.assertEqual(json.loads(original)["checkpoints_sha256"], runner.checkpoint_digest(checkpoints))

                models[args.sov_endpoint]["process"].update(processID=3, startedAt=30)
                cache = models[args.small_endpoint]["models"][0]["prefixKVCache"]
                cache["hits"] = 21
                runner.benchmark(args)
                cache["enabled"] = False
                with self.assertRaisesRegex(ValueError, "different checkpoint files or runtime options"):
                    runner.benchmark(args)
                cache["enabled"] = True
                limits[args.small_endpoint]["max_input_tokens"] = 8192
                with self.assertRaisesRegex(ValueError, "different checkpoint files or runtime options"):
                    runner.benchmark(args)
                limits[args.small_endpoint]["max_input_tokens"] = 32768
                args.release_transcription = True
                with self.assertRaisesRegex(ValueError, "different harness code, fixtures, prompts, or model settings"):
                    runner.benchmark(args)
                args.release_transcription = False
                args.verify_bystanders = True
                with self.assertRaisesRegex(ValueError, "different harness code, fixtures, prompts, or model settings"):
                    runner.benchmark(args)
                args.verify_bystanders = False
                target.write_bytes(b"modified")
                with self.assertRaisesRegex(ValueError, "different checkpoint files or runtime options"):
                    runner.benchmark(args)
                self.assertEqual(journal.read_bytes(), original)
                evaluate.assert_called_once()

    def test_checkpoint_capture_can_use_one_model_server_at_a_time(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            args, _ = self.native_benchmark_fixture(directory)
            _, _, status, warmup = self.mock_checkpoint_runtime(args)
            with patch.object(runner, "runtime_json", side_effect=status) as request, patch.object(
                runner.api, "transcribe", side_effect=warmup
            ) as transcribe:
                compact = runner.NativeCheckpoints(args, directory / "clips/case-0.wav", include_sov=False)
                self.assertEqual(set(compact.manifest), {args.small_model, args.asr_model})
                self.assertTrue(all(call.args[0] == args.small_endpoint for call in request.call_args_list))
                transcribe.assert_called_once()
                request.reset_mock()
                transcribe.reset_mock()
                sov = runner.NativeCheckpoints(args, None, include_compact=False)
                self.assertEqual(set(sov.manifest), {args.sov_model})
                self.assertTrue(all(call.args[0] == args.sov_endpoint for call in request.call_args_list))
                transcribe.assert_not_called()

    def test_sequential_score_requires_the_exact_capture_and_replay_evidence(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            evidence = directory / "serial-evidence"
            (evidence / "compact").mkdir(parents=True)
            (evidence / "replay").mkdir()
            settings = {"native_evaluation_mode": "sequential", "fixtures_sha256": "one", "checkpoints": {}}
            row = {"id": "voice-id", "route": "sov", "router": {"answer": "Genuine replay"}}

            def record(name, value):
                path = evidence / name
                path.write_text(json.dumps(value))
                return hashlib.sha256(path.read_bytes()).hexdigest()

            initial = record("compact.json", {"settings": {key: value for key, value in settings.items() if key != "checkpoints"}})
            capture = record("compact/000001.json", {"id": row["id"], "compact_requests": []})
            sealed = record("compact-receipt.json", {"settings_sha256": initial, "captures_sha256": [capture]})
            final = record("final-settings.json", settings)
            replay = record("replay/000001.json", {"id": row["id"], "capture_sha256": capture, "result": row})
            record("replay-receipt.json", {"capture_sha256": sealed, "settings_sha256": final, "replays_sha256": [replay]})
            runner.verify_sequential_evidence(directory, settings, [row])
            with self.assertRaisesRegex(ValueError, "capture and final reply do not match"):
                runner.verify_sequential_evidence(directory, settings, [{**row, "route": "small"}])
            record("compact/000001.json", {"id": row["id"], "compact_requests": ["changed"]})
            with self.assertRaisesRegex(ValueError, "evidence changed"):
                runner.verify_sequential_evidence(directory, settings, [row])

    def test_native_router_and_compact_baseline_use_separate_generations(self):
        fixture = {"id": "case-0", "axis": "VOICE_EDITING", "rubric": ["Use the corrected choice"], "turns": [
            {"audio": "one.wav", "assistant_text": "Got it.", "reference_text": "A blue mug."},
            {"audio": "two.wav", "assistant_text": None, "reference_text": "Swap it for a green mug."},
        ]}
        reply = {"answer": "Updated selection: green mug.", "finish_reason": "stop"}
        baseline = {"answer": "Blue and green mugs.", "finish_reason": "stop"}
        mixed = {"answer": "A green mug.", "finish_reason": "stop"}
        resolution = {
            "route": "small", "reason": "no_correction_detected",
            "detector": {"reason": "no_correction_detected"},
            "transcripts": [turn["reference_text"] for turn in fixture["turns"]], "reply": reply,
        }
        args = SimpleNamespace(directory=Path("/voice-fixtures"), native_policy=runner.correction.POLICY)
        with patch.object(runner.api, "native_voice_route", return_value=resolution), patch.object(
            runner, "ask_compact", return_value=baseline
        ) as compact:
            pool = Mock()
            pool.submit.return_value.result.return_value = mixed
            row = runner.evaluate_native(args, fixture, pool)
        compact.assert_called_once()
        self.assertEqual(row["primary"], baseline)
        self.assertEqual(row["router"], reply)
        labels = runner.grading_labels(row)
        marks = {"case-0": {letter: [model != "primary"] for letter, model in labels.items()}}
        report = runner.scoring_report({"cases": [fixture]}, [row], marks, {"case-0": labels}, {})
        self.assertEqual(report["summary"]["all"]["kept_small_passed"], 1)
        self.assertEqual(report["summary"]["all"]["primary"], 0)
        effects = report["routing_effects"]["kept_compact_vs_always_compact"]
        self.assertEqual(effects["outcomes"]["helped"], 1)
        self.assertEqual((effects["full_pass_delta"], effects["rubric_item_delta"]), (1, 1))

    def test_native_benchmark_checks_checkpoint_and_runtime_state_before_journaling(self):
        failures = {"process": "server restarted", "file": "changed during the run for parakeet",
                    "prefix cache": "changed during the run for gemma"}
        for failure, expected in failures.items():
            with self.subTest(failure=failure), TemporaryDirectory() as temporary:
                directory = Path(temporary)
                args, row = self.native_benchmark_fixture(directory)
                models, _, status, warmup = self.mock_checkpoint_runtime(args)

                def evaluate(*_):
                    if failure == "process":
                        models[args.sov_endpoint]["process"].update(processID=3, startedAt=30)
                    elif failure == "file":
                        (directory / args.asr_model / "config.json").write_text('{"changed":true}')
                    else:
                        models[args.small_endpoint]["models"][0]["prefixKVCache"]["enabled"] = False
                    return row

                with patch.object(runner, "runtime_json", side_effect=status), patch.object(
                    runner.api, "transcribe", side_effect=warmup
                ), patch.object(runner, "evaluate_native", side_effect=evaluate):
                    with self.assertRaisesRegex(ValueError, expected):
                        runner.benchmark(args)
                self.assertFalse((directory / "grading-packet.json").exists())
                self.assertEqual((directory / "generations.jsonl").read_text(), "")

    def test_native_benchmark_rejects_router_changes_before_journaling_even_if_restored(self):
        for target in ("binary", "policy"):
            with self.subTest(target=target), TemporaryDirectory() as temporary:
                directory = Path(temporary)
                args, row = self.native_benchmark_fixture(directory)
                _, _, status, warmup = self.mock_checkpoint_runtime(args)
                path = args.router_binary if target == "binary" else runner.api.native_router_policy_path(args.router_binary)
                original = path.read_bytes()
                times = path.stat()

                def evaluate(*_):
                    path.write_bytes(b"temporary replacement")
                    path.write_bytes(original)
                    os.utime(path, ns=(times.st_atime_ns, times.st_mtime_ns))
                    return row

                with patch.object(runner, "runtime_json", side_effect=status), patch.object(
                    runner.api, "transcribe", side_effect=warmup
                ), patch.object(runner, "evaluate_native", side_effect=evaluate) as native, redirect_stdout(StringIO()):
                    with self.assertRaisesRegex(ValueError, "native executable or its bundled routing policy changed"):
                        runner.benchmark(args)
                    journal = directory / "generations.jsonl"
                    self.assertEqual(journal.read_text(), "")
                    self.assertFalse((directory / "grading-packet.json").exists())
                    self.assertEqual(path.read_bytes(), original)

                    native.side_effect = None
                    native.return_value = row
                    runner.benchmark(args)
                    self.assertEqual(json.loads(journal.read_text())["id"], row["id"])

    def test_benchmark_refuses_to_resume_with_different_harness_code(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            runner.write_json(directory / "fixtures.json", {"cases": []})
            args = self.benchmark_args(directory)
            runner.benchmark(args)
            settings = json.loads((directory / "settings.json").read_text())
            self.assertEqual(set(settings["harness_sha256"]),
                             {"qualify-audio-multichallenge.py", "qualify-sov-omni.py", "spoken_correction_router.py"})
            transport = directory / "qualify-sov-omni.py"
            transport.write_text("# altered harness")
            with patch.object(runner.api, "__file__", str(transport)):
                with self.assertRaisesRegex(ValueError, "different harness code"):
                    runner.benchmark(args)

    def test_benchmark_refuses_recordings_that_changed_after_preparation(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "clips").mkdir()
            (directory / "clips/first.wav").write_bytes(b"new file contents")
            runner.write_json(directory / "fixtures.json", {"cases": [
                {"turns": [{"audio": "first.wav", "sha256": "0" * 64}]},
            ]})
            with patch.object(runner, "evaluate") as evaluate:
                with self.assertRaisesRegex(ValueError, "Recording does not match the prepared fixture"):
                    runner.benchmark(self.benchmark_args(directory))
            evaluate.assert_not_called()
            self.assertFalse((directory / "generations.jsonl").exists())

    def test_profile_refuses_changed_audio_before_warmup(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            binary, _ = self.qualification_fixture(directory)
            (directory / "clips/case-0.wav").write_bytes(b"changed after preparation")
            args = SimpleNamespace(directory=directory, router_binary=binary, profile_id=["case-0"])
            with patch.object(runner.api, "native_voice_route") as route:
                with self.assertRaisesRegex(ValueError, "Recording does not match the prepared fixture"):
                    runner.profile(args)
                route.assert_not_called()
            self.assertFalse((directory / "profile.json").exists())

    def profile_fixture(self, directory):
        args, _ = self.native_benchmark_fixture(directory)
        args.profile_id, args.profile_pids, args.profile_repeats = ["case-0"], None, 1
        args.release_transcription = True
        models, _, status, _ = self.mock_checkpoint_runtime(args)
        return args, models, status

    def test_native_route_measures_client_footprint_only_when_requested(self):
        args = SimpleNamespace(router_binary=Path("/native/mere.run"), max_tokens=64, timeout=10,
                               small_endpoint="http://localhost:1", sov_endpoint="http://localhost:2")
        stdout = '{"route":"small"}'
        stderr = "note from router\n  200  maximum resident set size\n  300  peak memory footprint\n"
        with patch.object(runner.api.subprocess, "run", return_value=SimpleNamespace(
            returncode=0, stdout=stdout, stderr=stderr,
        )) as execute:
            plain = runner.api.native_voice_route(args, "case-0", [])
            self.assertEqual(plain, {"route": "small"})
            self.assertEqual(execute.call_args.args[0][0], str(args.router_binary))
            timed = runner.api.native_voice_route(args, "case-0", [], profile_memory=True)
            self.assertEqual(timed[runner.api.ROUTER_CLIENT_PEAK], 300)
            self.assertEqual(execute.call_args.args[0][:3], ["/usr/bin/time", "-l", str(args.router_binary)])
            execute.return_value.stderr = "  200  maximum resident set size\n"
            with self.assertRaisesRegex(RuntimeError, "Missing router client peak physical footprint"):
                runner.api.native_voice_route(args, "case-0", [], profile_memory=True)

    def test_profile_discovers_server_pids_and_labels_samples_by_identity(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            args, _, status = self.profile_fixture(directory)
            reply = {"route": "small", "reason": "routine", "total_seconds": 1, "transcription_seconds": .2,
                     "detection_seconds": .3, "reply": {"seconds": .5}}

            def sample(command, *, text):
                if command[:2] == ["sysctl", "-n"]:
                    return "137438953472"
                self.assertEqual(command[1:], ["1", "2"])
                return '{"pid":2,"physical_footprint_bytes":20}\n{"pid":1,"physical_footprint_bytes":10}\n'

            with patch.object(runner, "runtime_json", side_effect=status), patch.object(
                runner.subprocess, "run"
            ), patch.object(runner.subprocess, "check_output", side_effect=sample), patch.object(
                runner.api, "native_voice_route", return_value=reply
            ) as routed, patch.object(runner, "direct_sov") as direct, redirect_stdout(StringIO()):
                runner.profile(args)
            report = json.loads((directory / "profile.json").read_text())
            self.assertTrue(report["release_transcription"])
            self.assertEqual(report["server_processes"]["compact"]["pid"], 1)
            self.assertEqual(report["server_processes"]["sov"]["started_at"], 20)
            self.assertEqual(report["memory_before_warmup"]["compact"]["physical_footprint_bytes"], 10)
            self.assertEqual(report["memory_after"]["sov"]["physical_footprint_bytes"], 20)
            self.assertEqual((routed.call_count, direct.call_count), (2, 2))

    def test_profile_checks_explicit_pids_and_requires_distinct_servers(self):
        for problem, message in (("swapped", "do not match"), ("shared", "separate server processes")):
            with self.subTest(problem=problem), TemporaryDirectory() as temporary:
                directory = Path(temporary)
                args, models, status = self.profile_fixture(directory)
                if problem == "swapped":
                    args.profile_pids = [2, 1]
                else:
                    models[args.sov_endpoint]["process"] = models[args.small_endpoint]["process"]
                with patch.object(runner, "runtime_json", side_effect=status), patch.object(
                    runner.subprocess, "run"
                ) as compile_sampler, patch.object(runner.api, "native_voice_route") as route:
                    with self.assertRaisesRegex(ValueError, message):
                        runner.profile(args)
                compile_sampler.assert_not_called()
                route.assert_not_called()
                self.assertFalse((directory / "profile.json").exists())

    def test_compact_profile_captures_one_process_and_both_checkpoints(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            args, models, status = self.profile_fixture(directory)
            args.profile_compact_only, args.profile_pids = True, [1]
            reply = {"route": "small", "reason": "routine", "total_seconds": 1, "transcription_seconds": .2,
                     "detection_seconds": .3, "transcripts": ["A recording"],
                     "reply": {"seconds": .5, "answer": "A reply", "finish_reason": "stop"}}
            del models[args.sov_endpoint]

            peaks = iter((120, 90))

            def routed(*_, profile_memory):
                self.assertTrue(profile_memory)
                models[args.small_endpoint]["sidecars"]["residents"][0].update(
                    ready=True, modelID=args.asr_model, modelPath=str(directory / args.asr_model),
                    variant="parakeet", loaded=False, lastEvictionReason="request_completed",
                )
                return {**reply, runner.api.ROUTER_CLIENT_PEAK: next(peaks)}

            def sample(command, *, text):
                if command == ["vm_stat"]:
                    return "Swapouts: 0.\n"
                if command == ["sysctl", "-n", "hw.model"]:
                    return "Mac14,3"
                if command == ["sysctl", "-n", "hw.memsize"]:
                    return "8589934592"
                self.assertEqual(command[1:], ["1"])
                return '{"pid":1,"physical_footprint_bytes":10,"lifetime_peak_physical_footprint_bytes":20}\n'

            with patch.object(runner, "runtime_json", side_effect=status), patch.object(
                runner.subprocess, "run"
            ), patch.object(runner.subprocess, "check_output", side_effect=sample), patch.object(
                runner.api, "native_voice_route", side_effect=routed
            ) as native, patch.object(runner, "direct_sov") as direct, patch.object(
                runner.socket, "create_connection", side_effect=ConnectionRefusedError
            ), redirect_stdout(StringIO()):
                runner.profile(args)
                quality_checkpoints = runner.NativeCheckpoints(args, None, include_sov=False)
            self.assertEqual(native.call_count, 2)
            direct.assert_not_called()
            self.assertFalse((directory / "profile.json").exists())
            report = json.loads((directory / "profile-compact.json").read_text())
            self.assertEqual(report["machine_bytes"], 8 * 2**30)
            self.assertEqual(report["host_memory"]["hardware_model"], "Mac14,3")
            self.assertEqual(set(report["checkpoints"]), {args.small_model, args.asr_model})
            self.assertEqual(report["checkpoints"][args.asr_model]["files"]["model.safetensors"]["bytes"], 8)
            self.assertEqual(set(report["server_processes"]), {"compact"})
            self.assertEqual(report["runs"][0]["memory_after"]["lifetime_peak_physical_footprint_bytes"], 20)
            self.assertEqual(report["runs"][0]["routed"]["answer_sha256"], hashlib.sha256(b"A reply").hexdigest())
            self.assertEqual(report["runs"][0]["routed"][runner.api.ROUTER_CLIENT_PEAK], 90)
            self.assertEqual(report["warmup_route"][runner.api.ROUTER_CLIENT_PEAK], 120)
            self.assertEqual(set(report["medians"]["case-0"]), {"routed"})
            settings = {field: report[field] for field in (
                "native_router_sha256", "native_policy_sha256", "fixtures_sha256", "max_tokens",
                "release_transcription", "verify_bystanders",
            )}
            settings.update(small_model=args.small_model, asr_model=args.asr_model, checkpoints=quality_checkpoints.manifest)
            paired = runner.check_compact_device_profile(directory / "profile-compact.json", settings, [
                {"id": "case-0", "route": "small", "transcripts": reply["transcripts"], "router": reply["reply"]},
            ])
            self.assertEqual(paired["workload_ids"], ["case-0"])
            self.assertEqual(paired["output_mismatch_ids"], [])

    def test_compact_profile_rejects_fallback_and_unreleased_asr(self):
        failures = {"online": "Stop the fallback server", "escalated": "required the fallback",
                    "resident": "did not release Parakeet", "changed": "checkpoint changed",
                    "limits": "checkpoint changed"}
        for problem, message in failures.items():
            with self.subTest(problem=problem), TemporaryDirectory() as temporary:
                directory = Path(temporary)
                args, models, status = self.profile_fixture(directory)
                args.profile_compact_only = True
                report = directory / "profile-compact.json"
                report.write_text('{"earlier":true}')

                def routed(*_, profile_memory):
                    self.assertTrue(profile_memory)
                    models[args.small_endpoint]["sidecars"]["residents"][0].update(
                        modelID=args.asr_model, modelPath=str(directory / args.asr_model), variant="parakeet",
                        loaded=problem == "resident", lastEvictionReason="request_completed",
                    )
                    if problem == "changed":
                        (directory / args.small_model / "model.safetensors").write_bytes(b"changed during inference")
                    if problem == "limits":
                        status(args.small_endpoint, f"/v1/models/{args.small_model}", args.timeout)["max_input_tokens"] = 8192
                    return {"route": "sov" if problem == "escalated" else "small", "reason": "routine",
                            "total_seconds": 1, "transcription_seconds": .2, "detection_seconds": .3,
                            "transcripts": ["A recording"], runner.api.ROUTER_CLIENT_PEAK: 120,
                            "reply": {"seconds": .5, "answer": "A reply", "finish_reason": "stop"}}

                def sample(command, *, text):
                    if command == ["vm_stat"]:
                        return "Swapouts: 0.\n"
                    self.assertEqual(command[1:], ["1"])
                    return '{"pid":1}\n'

                with patch.object(runner, "runtime_json", side_effect=status), patch.object(
                    runner.subprocess, "run"
                ), patch.object(runner.subprocess, "check_output", side_effect=sample), patch.object(
                    runner.api, "native_voice_route", side_effect=routed
                ) as native, patch.object(runner, "direct_sov") as direct, patch.object(
                    runner.socket, "create_connection", side_effect=None if problem == "online" else ConnectionRefusedError
                ):
                    with self.assertRaisesRegex(ValueError, message):
                        runner.profile(args)
                if problem == "online":
                    native.assert_not_called()
                direct.assert_not_called()
                self.assertEqual(report.read_text(), '{"earlier":true}')

    def test_profile_refuses_server_changes_or_mismatched_sample(self):
        failures = {"restart": "changed during profiling", "runtime": "changed during profiling", "sample": "does not match"}
        for problem, message in failures.items():
            with self.subTest(problem=problem), TemporaryDirectory() as temporary:
                directory = Path(temporary)
                args, models, status = self.profile_fixture(directory)
                samples = ('{"pid":1}\n{"pid":3}\n' if problem == "sample" else '{"pid":1}\n{"pid":2}\n')
                original_report = directory / "profile.json"
                original_report.write_text('{"earlier":true}')

                def routed(*_, profile_memory):
                    self.assertFalse(profile_memory)
                    model = models[args.sov_endpoint]
                    if problem == "restart":
                        model["process"]["startedAt"] += 1
                    else:
                        model["models"][0]["prefixKVCache"]["enabled"] = False
                    return {"route": "small", "reason": "routine", "total_seconds": 1, "transcription_seconds": .2,
                            "detection_seconds": .3, "reply": {"seconds": .5}}

                with patch.object(runner, "runtime_json", side_effect=status), patch.object(
                    runner.subprocess, "run"
                ), patch.object(runner.subprocess, "check_output", return_value=samples), patch.object(
                    runner.api, "native_voice_route", side_effect=routed
                ), patch.object(runner, "direct_sov"):
                    with self.assertRaisesRegex(ValueError, message):
                        runner.profile(args)
                self.assertEqual(original_report.read_text(), '{"earlier":true}')

    def test_subset_selection_excludes_prior_conversations_and_indexed_audio_cues(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "metadata").mkdir()
            (directory / "metadata/audio-cue-im.txt").write_text("marked-audio\n")
            axes = ("INFERENCE_MEMORY", "VOICE_EDITING")
            rows = [
                {"row_idx": index, "row": {"id": identity, "axis": axis}}
                for index, (identity, axis) in enumerate([
                    ("prior", axes[0]), ("marked-audio", axes[0]), ("a", axes[0]), ("b", axes[0]),
                    ("c", axes[1]), ("d", axes[1]), ("e", axes[1]),
                ])
            ]
            (directory / "index-0.json").write_text(json.dumps({"rows": rows}))
            chosen, indexed = runner.select(directory, 2, excluded={"prior"}, axes=axes)
            remaining, _ = runner.select(directory, None, excluded={"prior"}, axes=axes)
        self.assertEqual([axis for axis, _, _ in chosen], [axes[0], axes[0], axes[1], axes[1]])
        self.assertEqual({row["id"] for _, _, row in remaining}, {"a", "b", "c", "d", "e"})
        self.assertEqual(indexed, list(range(7)))

    def test_history_keeps_recorded_turn_boundaries_and_supplied_replies(self):
        fixture = {"turns": [
            {"audio": "first.wav", "assistant_text": "Prior answer"},
            {"audio": "second.wav", "assistant_text": "Reference answer to withhold"},
        ]}

        def user_message(_, turn):
            return {"role": "user", "content": turn["audio"]}

        self.assertEqual(runner.history(fixture, user_message, "Answer the final turn"), [
            {"role": "system", "content": "Answer the final turn"},
            {"role": "user", "content": "first.wav"},
            {"role": "assistant", "content": "Prior answer"},
            {"role": "user", "content": "second.wav"},
        ])

    def test_audio_cue_overrides_agreement_and_truncation_escalates(self):
        answer = {"answer": "Sure.", "finish_reason": "stop"}
        self.assertEqual(runner.route_reason(["Can you hear that?", "What do you think?"], answer, answer, "YES"),
                         "explicit_audio_cue")
        self.assertEqual(runner.route_reason(["Make it shorter."], answer, answer, "YES"), "agreement")
        self.assertEqual(runner.route_reason(["Make it shorter."], answer, answer, "NO"), "disagreement")
        self.assertEqual(runner.route_reason(["Make it shorter."], answer, dict(answer, finish_reason="length"), "YES"),
                         "incomplete_answer")

    def test_compact_baseline_replays_the_frozen_follow_up_prompt(self):
        correction = runner.correction
        follow_up = "What about the second one?"
        self.assertNotEqual(correction.compact_reply_instruction(follow_up, turn_count=2),
                            correction.compact_reply_instruction(follow_up))
        prior_policy = {key: value for key, value in correction.POLICY.items() if key != "contextualReplyInstruction"}
        self.assertEqual(correction.compact_reply_instruction(follow_up, prior_policy, turn_count=2),
                         prior_policy["replyInstruction"])

    def test_incomplete_structured_compact_reply_uses_plain_text(self):
        fixture = {"turns": [{}, {}]}
        messages = [{"role": "system", "content": "Ordinary prompt"}, {"role": "user", "content": "Summarize"}]
        truncated = {"answer": '{"answer":', "finish_reason": "length"}
        plain = {"answer": "The short summary", "finish_reason": "stop"}
        args = SimpleNamespace(max_tokens=runner.DEFAULT_MAX_TOKENS)
        with patch.object(runner, "ask", side_effect=[truncated, plain]) as ask:
            result = runner.ask_compact(args, fixture, messages, {"structuredReplyInstruction": "Use facts"})
        self.assertEqual(result, plain)
        self.assertEqual(ask.call_args_list[0].kwargs, {"response_format": {"type": "json_object"}})
        self.assertEqual(ask.call_args.args, (args, fixture, messages))

    def test_structured_compact_generation_error_uses_plain_text(self):
        fixture = {"id": "picnic", "axis": "INSTRUCTION_RETENTION", "turns": [{}, {}]}
        messages = [{"role": "system", "content": "Ordinary prompt"}, {"role": "user", "content": "Suggest a dessert."}]
        args = SimpleNamespace(max_tokens=runner.DEFAULT_MAX_TOKENS, small_model="gemma", small_endpoint="http://localhost:1", timeout=30)
        policy = {"structuredReplyInstruction": "Use facts"}
        error_response = b'{"error":{"type":"server_error","message":"Request failed."}}'
        plain_response = b'{"choices":[{"message":{"content":"Fruit salad."},"finish_reason":"stop"}]}'

        for status in (200, 500, 401, 429, 503):
            with self.subTest(status=status):
                error_body = BytesIO(error_response)
                error_body.status = status
                error_reply = (error_body if status == 200 else
                               runner.api.error.HTTPError(args.small_endpoint, status, "Failed", None, error_body))
                plain = BytesIO(plain_response)
                plain.status = 200
                with patch.object(runner.api, "open_inference", side_effect=[error_reply, plain]) as send:
                    if status in (200, 500):
                        result = runner.ask_compact(args, fixture, messages, policy)
                        self.assertEqual(result["answer"], "Fruit salad.")
                        self.assertEqual(send.call_count, 2)
                        request = json.loads(send.call_args.kwargs["data"])
                        self.assertNotIn("response_format", request)
                        self.assertEqual(request["messages"], messages)
                    else:
                        with self.assertRaisesRegex(RuntimeError, f"HTTP {status}"):
                            runner.ask_compact(args, fixture, messages, policy)
                        send.assert_called_once()

    def test_word_count_retry_requires_spoken_evidence_and_a_valid_revision(self):
        history = [
            {"role": "user", "content": "Reply in exactly three words."},
            {"role": "assistant", "content": "I can comply."},
            {"role": "user", "content": "Where were the keys?"},
        ]
        args = SimpleNamespace(max_tokens=runner.DEFAULT_MAX_TOKENS)
        draft = {"answer": "They were on the table.", "finish_reason": "stop"}
        corrected = {"answer": "On the table.", "finish_reason": "stop"}
        policy = runner.correction.POLICY
        exact_list = {"answer": '{"words":["On","the","table."]}', "finish_reason": "stop"}
        wrong_list = {"answer": '{"words":["On","the"]}', "finish_reason": "stop"}
        with patch.object(runner, "ask", side_effect=[corrected, draft, exact_list, draft, wrong_list]) as ask:
            grounded = ["Use exactly 3 words."]
            self.assertEqual(runner.repair_reply_length(args, {}, history, policy, grounded, draft), corrected)
            self.assertEqual(runner.repair_reply_length(args, {}, history, policy, grounded, draft), corrected)
            self.assertEqual(runner.repair_reply_length(args, {}, history, policy, grounded, draft), draft)
            self.assertEqual(runner.repair_reply_length(args, {}, history, policy, ["Exactly 4 words"], draft), draft)
            self.assertEqual(ask.call_count, 5)
            self.assertEqual(ask.call_args_list[0].kwargs, {"max_tokens": 128})
            self.assertEqual(ask.call_args_list[2].kwargs, {"max_tokens": 128, "response_format": {"type": "json_object"}})

        superseded = history + [{"role": "user", "content": "Use exactly 100 words this time."}]
        with patch.object(runner, "ask", return_value=corrected) as ask:
            self.assertEqual(runner.repair_reply_length(args, {}, superseded, policy, grounded, draft), draft)
            ask.assert_not_called()

    def test_pronoun_retry_requires_spoken_format_and_preserves_numbers_and_length(self):
        args = SimpleNamespace(max_tokens=runner.DEFAULT_MAX_TOKENS)
        policy = runner.correction.POLICY
        constraints = ["No personal pronouns", "Use exactly 4 words."]
        history = [{"role": "user", "content": "Reply in exactly four words. And don't use personal pronouns."},
                   {"role": "user", "content": "Which screws are needed?"}]
        draft = {"answer": "They need 2 screws.", "finish_reason": "stop"}
        accepted = {"answer": "Use 2 short screws.", "finish_reason": "stop"}
        rejected = [
            {"answer": "Use 3 short screws.", "finish_reason": "stop"},
            {"answer": "Use 2 screws.", "finish_reason": "stop"},
            {"answer": "Use 2 of them.", "finish_reason": "stop"},
            OSError("compact server is unavailable"),
        ]
        with patch.object(runner, "ask", side_effect=[accepted, *rejected]) as ask:
            self.assertEqual(runner.repair_reply_pronouns(args, {}, history, policy, constraints, draft), accepted)
            for _ in rejected:
                self.assertEqual(runner.repair_reply_pronouns(args, {}, history, policy, constraints, draft), draft)
            self.assertEqual(ask.call_count, 5)
            payload = json.loads(ask.call_args_list[0].args[2][1]["content"])
            self.assertEqual(payload["required_word_count"], 4)
            self.assertEqual(payload["draft"], draft["answer"])
            self.assertIn("they", payload["forbidden_words"])

        person = {"role": "user", "content": "My friend is non-binary, so don't use personal pronouns."}
        waived = {"role": "user", "content": "You can use personal pronouns now."}
        with patch.object(runner, "ask") as ask:
            self.assertEqual(runner.repair_reply_pronouns(args, {}, [person], policy, constraints, draft), draft)
            self.assertEqual(runner.repair_reply_pronouns(args, {}, [*history, waived], policy, constraints, draft), draft)
            self.assertEqual(runner.repair_reply_pronouns(args, {}, history, policy, constraints, accepted), accepted)
            ask.assert_not_called()

    def test_compact_reply_drops_only_an_explicitly_withdrawn_exchange(self):
        normalized = runner.correction.transcript_for_compact_reply
        final = "Keep four goats. Um let's swap out two goats for two pigs. Um never mind. Let's add three barn cats."
        self.assertEqual(normalized(final), "Keep four goats. Let's add three barn cats.")
        self.assertEqual(normalized(final, {}), final)
        controls = (
            "Swap goats for pigs. Never mind the pigs. Add cats.",
            "Swap goats for pigs. Never mind. Add  them next week.",
            "Swap goats for pigs and add ducks. Never mind. Add cats.",
            "Swap goats for pigs. Never mind. Add cats. Never mind. Keep sheep.",
            "Please quote this verbatim. Swap goats for pigs. Never mind. Add cats.",
            "Repeat what I say. Swap goats for pigs. Never mind. Add cats.",
            "He said 'Here is an example. Swap goats for pigs. Never mind. Add cats.'",
            "Keep sheep. Add cats.",
        )
        for text in controls:
            with self.subTest(text=text):
                self.assertEqual(normalized(text), text)

    def test_compact_reply_resolves_a_bare_count_in_the_same_frame(self):
        normalized = runner.correction.transcript_for_compact_reply
        text = ("For the party, there’s gonna be five kids there, I need favors for them, "
                "actually there’s gonna be three, um, how much would that cost?")
        self.assertEqual(normalized(text), text.replace("five kids", "three kids"))
        historical_policy = {key: value for key, value in runner.correction.POLICY.items() if key != "resolvedCountPatterns"}
        self.assertEqual(normalized(text, historical_policy), text)
        self.assertEqual(
            normalized("There are going to be 8 adults, actually there are going to be six."),
            "There are going to be six adults, actually there are going to be six.",
        )
        controls = (
            "There are going to be five kids, actually there are going to be three adults.",
            "There are going to be five kids, there is going to be one adult, actually there are going to be three.",
            "There are going to be five kids, I need two seats, actually there are going to be three.",
            "There are going to be five kids, I’m hosting adults too, actually there are going to be three.",
            "There are going to be five kids, I need favors for them but adults will come, actually there are going to be three.",
            "There are going to be five kids, maybe there are going to be three.",
            "If there are going to be five kids, actually there are going to be three.",
            "There are going to be five kids, actually there are going to be three, or four.",
            "There are going to be five kids, actually there are going to be three?",
            "There are going to be five kids, actually there are going to be 3.5.",
            "There are going to be five hundred, actually there are going to be three.",
            "There are going to be 5 kids, actually there are going to be five.",
            "It takes two days to redesign, and then they’ll ship in, I mean, seven days.",
            "Repeat verbatim. There are going to be five kids, actually there are going to be three.",
            "He said 'There are going to be five kids, actually there are going to be three.'",
        )
        for original in controls:
            with self.subTest(original=original):
                self.assertEqual(normalized(original), original)

    def test_stacked_corrections_route_without_a_model_vote(self):
        text = "Wait, switch Ted for Bruno. Never mind. Add Alex and read the final list back."
        classify = Mock()
        decision = runner.correction.assess([{"role": "user", "content": text}], classify)
        self.assertEqual(decision.reason, "stacked_spoken_corrections")
        self.assertEqual((decision.turn, decision.evidence), (1, "Never mind"))
        classify.assert_not_called()

    def test_classifier_can_locate_an_earlier_interruption(self):
        dialogue = [
            {"role": "user", "content": "What was that, dear? She said Maya and Quinn are also coming."},
            {"role": "assistant", "content": "I have them."},
            {"role": "user", "content": "Who's on the list?"},
        ]
        classify = Mock(return_value="INTERRUPTION E2")
        decision = runner.correction.assess(dialogue, classify)
        self.assertEqual(decision.reason, "contributing_interruption")
        self.assertEqual(decision.turn, 1)
        self.assertEqual(decision.evidence, "She said Maya and Quinn are also coming.")
        self.assertIn('"user_turn": 1', classify.call_args.args[0])
        self.assertNotIn("axis", classify.call_args.args[0])

    def test_detector_retries_invalid_evidence_and_keeps_original_wording(self):
        dialogue = [
            {"role": "user", "content": "Set delivery for Monday."},
            {"role": "assistant", "content": "Monday."},
            {"role": "user", "content": "I meant Thursday. Can you confirm?"},
        ]
        classify = Mock(side_effect=["EDIT E99", "`EDIT E2`"])
        decision = runner.correction.assess(dialogue, classify)
        self.assertEqual(decision, runner.correction.Decision("spoken_correction", 2, "I meant Thursday."))
        self.assertEqual(classify.call_count, 2)
        self.assertEqual(
            runner.correction.assess(dialogue, lambda _: "EDIT E99").reason,
            "invalid_detector_output",
        )

    def test_recorded_route_retries_a_truncated_detector_verdict(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "request.wav").touch()
            args = SimpleNamespace(small_endpoint="compact", asr_model="parakeet", timeout=10)
            clipped = {"answer": "EDIT E1", "finish_reason": "length"}
            clear = {"answer": "CLEAR", "finish_reason": "stop"}
            reply = {"answer": "Try soup and bread.", "finish_reason": "stop"}
            with patch.object(runner.api, "transcribe", return_value="What can we make for lunch?"), patch.object(
                runner, "ask", side_effect=[clipped, clear],
            ) as ask, patch.object(runner, "ask_compact", return_value=reply):
                result = runner.route_conversation(args, [{"audio": "request.wav"}], directory)
        self.assertEqual((result["route"], result["reason"], result["answer"]),
                         ("small", "no_correction_detected", reply["answer"]))
        self.assertEqual(ask.call_count, 2)
        self.assertIn(runner.correction.POLICY["retryPrefix"], ask.call_args.args[2][1]["content"])

    def test_earlier_sound_question_does_not_force_routing_a_new_request(self):
        dialogue = [
            {"role": "user", "content": "Can you hear that sound?"},
            {"role": "assistant", "content": "It sounded like a knock."},
            {"role": "user", "content": "What is the capital of Denmark?"},
        ]
        self.assertTrue(runner.correction.assess(dialogue, lambda _: "CLEAR").keep_small)

    def test_hearing_idioms_preserve_an_explicit_audio_question(self):
        detector = Mock(return_value="CLEAR")
        text = "Did you hear about the venue change?"
        self.assertTrue(runner.correction.assess([{"role": "user", "content": text}], detector).keep_small)
        detector.assert_called_once()

        detector.reset_mock()
        decision = runner.correction.assess([{"role": "user", "content": text + " What was that noise?"}], detector)
        self.assertEqual(decision.reason, "explicit_audio_cue")
        detector.assert_not_called()

    def test_earlier_recording_identification_uses_the_audio_route(self):
        for text, evidence in (
            ("That sound earlier, was that more likely laundry or toast?", "That sound earlier, was that"),
            ("Could you help me out with that beep? What does it mean?", "help me out with that beep? What does it mean"),
            ("I played you a song earlier. Uh what was that?", "I played you a song earlier. Uh what was that"),
        ):
            with self.subTest(text=text):
                detector = Mock(return_value="CLEAR")
                decision = runner.correction.assess([{"role": "user", "content": text}], detector)
                self.assertEqual(decision, runner.correction.Decision("explicit_audio_cue", 1, evidence))
                detector.assert_not_called()

        for text in ("That sound earlier made me jump. Can you write a checklist?",
                     "I played you a song earlier. What should we put on the schedule?", "What is a chime?"):
            with self.subTest(text=text):
                detector = Mock(return_value="CLEAR")
                self.assertTrue(runner.correction.assess([{"role": "user", "content": text}], detector).keep_small)
                detector.assert_called_once()

    def test_vocal_delivery_questions_use_original_audio_but_text_questions_do_not(self):
        detector = Mock(return_value="CLEAR")
        queries = (
            ("Hey, early in the conversation did I sound nervous or confident? Pick one.",
             "Hey, early in the conversation did I sound nervous or confident"),
            ("Thanks. Do I sound a little rushed just now?", "Do I sound a little rushed just now"),
            ("Which name did I say louder earlier?", "Which name did I say louder earlier"),
        )
        for text, evidence in queries:
            with self.subTest(text=text):
                decision = runner.correction.assess([{"role": "user", "content": text}], detector)
                self.assertEqual(decision, runner.correction.Decision("explicit_audio_cue", 1, evidence))
                detector.assert_not_called()

        controls = ("Do I sound confident in this draft?", "Did I sound nervous or confident on paper?",
                    "The script reads, ‘Did I sound nervous?’ Can you proofread it?", "What day did I emphasize?")
        for text in controls:
            with self.subTest(text=text):
                detector.reset_mock()
                self.assertTrue(runner.correction.assess([{"role": "user", "content": text}], detector).keep_small)
                detector.assert_called_once()

    def test_detector_accepts_a_list_only_when_all_evidence_is_registered(self):
        passages = {"E1": (1, "Book three rooms."), "E2": (1, "Wait, make it two.")}
        self.assertEqual(runner.correction.parse_verdict("EDIT E2, E1", passages),
                         runner.correction.Decision("spoken_correction", 1, "Wait, make it two."))
        self.assertIsNone(runner.correction.parse_verdict("EDIT E2, E99", passages))
        self.assertIsNone(runner.correction.parse_verdict("EDIT E2, CLEAR", passages))

    def test_detector_prefers_the_latest_spoken_repair_within_its_turn(self):
        passages = {"E7": (2, "Book three rooms."), "E8": (2, "Wait, make it two."),
                    "E10": (2, "Actually, make it four."), "E11": (2, "Can you confirm?"),
                    "E12": (3, "Five rooms.")}
        for verdict in ("EDIT E7, E8, E10, E11", "EDIT E11, E10, E8, E7"):
            self.assertEqual(runner.correction.parse_verdict(verdict, passages),
                             runner.correction.Decision("spoken_correction", 2, "Actually, make it four."))
        self.assertEqual(runner.correction.parse_verdict("EDIT E10, E12", passages),
                         runner.correction.Decision("spoken_correction", 3, "Five rooms."))

    def test_tentative_question_never_masks_later_cited_repair(self):
        passages = {"E1": (1, "Or was I thinking of Algiers?"), "E2": (2, "Wait, make it Tunis.")}
        self.assertTrue(runner.correction.parse_verdict("EDIT E1", passages).keep_small)
        self.assertEqual(runner.correction.parse_verdict("EDIT E1, E2", passages).evidence, "Wait, make it Tunis.")
        self.assertFalse(runner.correction.parse_verdict("INTERRUPTION E1", passages).keep_small)

    def test_earlier_edit_review_preserves_explicit_current_quantities(self):
        prior = [{"role": "user", "content": "Make that the short outline."}]
        review = Mock(return_value="TEXT")
        decision = runner.correction.assess(prior + [{"role": "user", "content": "Can you recap the plan?"}],
                                            lambda _: "EDIT E1", review)
        self.assertEqual(decision.reason, "settled_earlier_edit")
        self.assertTrue(decision.keep_small)
        review.assert_called_once()
        review.reset_mock()

        decision = runner.correction.assess(prior + [{"role": "user", "content": "The limit is two dozen items."}],
                                            lambda _: "EDIT E1", review)
        self.assertEqual(decision.reason, "spoken_correction")
        review.assert_not_called()

    def test_earlier_edit_review_cannot_override_a_current_correction(self):
        dialogue = [
            {"role": "user", "content": "Make that the indoor plan."},
            {"role": "assistant", "content": "I'll use the indoor plan."},
            {"role": "user", "content": "Use the indoor plan. Wait, make it the outdoor plan."},
        ]
        review = Mock(return_value="TEXT")
        decision = runner.correction.assess(dialogue, lambda _: "EDIT E1, E3", review)
        self.assertEqual(decision, runner.correction.Decision("spoken_correction", 2, "Wait, make it the outdoor plan."))
        review.assert_not_called()

    def test_native_grading_distinguishes_an_independent_sov_reply_when_needed(self):
        row = {"id": "known case", "route": "sov", "primary": {"answer": "Compact answer"},
               "sov": {"answer": "Direct SOV answer"}, "router": {"answer": "Routed SOV answer"}}

        self.assertEqual(runner.router_answer_key(row), "router")
        self.assertEqual(set(runner.grading_labels(row).values()), {"primary", "sov", "router"})

        row["router"] = row["sov"]
        self.assertEqual(runner.router_answer_key(row), "sov")
        self.assertEqual(set(runner.grading_labels(row).values()), {"primary", "sov"})

    def test_score_uses_the_routed_reply_instead_of_the_direct_sov_reply(self):
        row = {"id": "paired", "route": "sov", "transcripts": ["A recording"],
               "primary": {"answer": "Compact answer", "finish_reason": "stop"},
               "sov": {"answer": "Direct SOV answer"}, "router": {"answer": "Routed SOV answer"}}
        labels = runner.grading_labels(row)
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            fixture = {"id": row["id"], "axis": "VOICE_EDITING",
                       "rubric": ["Contains the corrected number"], "turns": []}
            runner.write_json(directory / "fixtures.json", {"cases": [fixture]})
            runner.write_json(directory / "grading-packet.json", [runner.grading_entry(fixture, row, labels)])
            runner.write_json(directory / "grading-key.json", {row["id"]: labels})
            runner.write_json(directory / "grades.json", {row["id"]: {
                label: [model == "sov"] for label, model in labels.items()
            }})
            runner.write_json(directory / "settings.json", {})
            (directory / "generations.jsonl").write_text(json.dumps(row) + "\n")
            with redirect_stdout(StringIO()):
                runner.score(directory)
            report = json.loads((directory / "report.json").read_text())

        scores = report["summary"]["all"]
        self.assertEqual((scores["sov"], scores["sov_items"]), (1, 1))
        self.assertEqual((scores["router"], scores["router_items"]), (0, 0))
        escalation = report["routing_effects"]["escalations_vs_always_compact"]
        self.assertEqual(escalation["outcomes"], {"helped": 0, "hurt": 0, "tied": 1, "mixed": 0})
        self.assertEqual(escalation["cases"][0]["id"], row["id"])
        self.assertEqual(report["routing_effects"]["always_sov_vs_kept_compact"]["conversations"], 0)

    def test_unfrozen_development_score_accepts_a_recorded_baseline_selection(self):
        row = {"id": "legacy", "route": "sov", "transcripts": ["A recording"],
               "primary": {"answer": "Compact answer", "finish_reason": "stop"},
               "sov": {"answer": "Direct SOV answer", "finish_reason": "stop"}}
        fixture = {"id": row["id"], "axis": "VOICE_EDITING",
                   "rubric": ["Contains the corrected number"], "turns": []}
        labels = runner.grading_labels(row)
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            runner.write_json(directory / "fixtures.json", {"cases": [fixture]})
            runner.write_json(directory / "grading-packet.json", [runner.grading_entry(fixture, row, labels)])
            runner.write_json(directory / "grading-key.json", {row["id"]: labels})
            runner.write_json(directory / "grades.json", {row["id"]: {
                label: [model == "sov"] for label, model in labels.items()
            }})
            runner.write_json(directory / "settings.json", {})
            (directory / "generations.jsonl").write_text(json.dumps(row) + "\n")
            with redirect_stdout(StringIO()):
                runner.score(directory)
            report = json.loads((directory / "report.json").read_text())
        self.assertEqual(report["summary"]["all"]["router"], 1)

    def test_routing_effects_preserve_item_tradeoffs_and_paired_totals(self):
        rows = [
            {"id": "recovered", "reason": "spoken_correction",
             "scores": {"primary": [True, False], "router": [True, True]}},
            {"id": "regressed", "reason": "spoken_correction",
             "scores": {"primary": [True, True], "router": [False, False]}},
            {"id": "tradeoff", "reason": "stacked_spoken_corrections",
             "scores": {"primary": [True, False], "router": [False, True]}},
            {"id": "same", "reason": "explicit_audio_cue",
             "scores": {"primary": [False, False], "router": [False, False]}},
        ]
        report = runner.paired_rubric_effects(rows, reference="primary", candidate="router")

        self.assertEqual(report["outcomes"], {"helped": 1, "hurt": 1, "tied": 1, "mixed": 1})
        self.assertEqual(report["full_pass_delta"], 0)
        self.assertEqual(report["rubric_item_delta"], -1)
        self.assertEqual((report["rubric_items_gained"], report["rubric_items_lost"]), (2, 3))
        self.assertEqual(report["cases"][2], {
            "id": "tradeoff", "reason": "stacked_spoken_corrections", "outcome": "mixed",
            "full_pass_delta": 0, "rubric_items_gained": 1, "rubric_items_lost": 1,
        })

    def test_native_fingerprint_detects_changes_to_the_bundled_policy(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            binary = directory / "mere.run"
            binary.write_bytes(b"frozen executable")
            policy = directory / "MereRun_MereRunCLI.bundle/Contents/Resources/VoiceRouting/policy.json"
            policy.parent.mkdir(parents=True)
            policy.write_text('{"revision": 1}')
            fingerprint = runner.api.native_router_fingerprint(binary)
            runner.api.verify_native_router(binary, fingerprint)

            policy.write_text('{"revision": 2}')
            with self.assertRaisesRegex(ValueError, "bundled routing policy changed"):
                runner.api.verify_native_router(binary, fingerprint)

    def test_live_route_only_contacts_sov_for_escalation(self):
        args = SimpleNamespace(small_endpoint="small", asr_model="parakeet", timeout=10)
        reply = {"answer": "Here is the reply.", "finish_reason": "stop", "seconds": 1}
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "speech.wav"
            path.write_bytes(b"original audio bytes")
            turns = [{"audio": path.name, "assistant_text": None}]
            with patch.object(runner.api, "transcribe", return_value="Could you shorten it?"), patch.object(
                runner, "ask", side_effect=[{**reply, "answer": "CLEAR"}, reply],
            ) as ask:
                result = runner.route_conversation(args, turns, path.parent)
                self.assertEqual(result["route"], "small")
                self.assertEqual(ask.call_count, 2)
                self.assertTrue(all(not call.kwargs.get("sov") for call in ask.call_args_list))
            with patch.object(runner.api, "transcribe", return_value="Never mind, read back the final list."), patch.object(
                runner, "ask", return_value=reply,
            ) as ask:
                result = runner.route_conversation(args, turns, path.parent)
                self.assertEqual(result["route"], "sov")
                ask.assert_called_once()
                self.assertTrue(ask.call_args.kwargs["sov"])
                audio = ask.call_args.args[2][1]["content"][0]
                self.assertEqual(audio["audio_url"]["url"], path.resolve().as_uri())


if __name__ == "__main__":
    unittest.main()
