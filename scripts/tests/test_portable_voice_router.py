import copy
import json
from hashlib import sha256
from pathlib import Path
import sys
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "validation"))
import portable_voice_qualification as portable


class PortableVoiceQualificationTests(unittest.TestCase):
    def setUp(self):
        self.fixture = {"id": "one", "turns": [{"sha256": "a" * 64}, {"sha256": "b" * 64}]}
        self.reply = {"id": "one", "route": "small", "reason": "no_correction_detected",
                      "router": {"answer": "Ready.", "finish_reason": "stop"}, "transcripts": ["Hi", "Hello"]}
        self.settings = {field: "a" * 64 for field in portable.PROFILE_KEYS}
        self.settings.update(compact_runtime=portable.KIND, small_model="gemma", asr_model="parakeet",
                             checkpoints={"gemma": {"files": "pinned Gemma"}, "parakeet": {"files": "pinned Parakeet"}})
        stages = [{"stage": "asr", "audio_sha256": turn["sha256"], "process_peak_bytes": 120,
                   "transcript_sha256": sha256(text.encode()).hexdigest()}
                  for turn, text in zip(self.fixture["turns"], self.reply["transcripts"], strict=True)]
        stages.append({"stage": "asr_excerpt", "process_peak_bytes": 180})
        stages.append({"stage": "chat", "status": 200, "pid": 23, portable.LIFETIME: 150})
        self.evidence = {"kind": portable.KIND, "checkpoints": self.settings["checkpoints"],
                         "checks": {field: self.settings[field] for field in portable.PROFILE_KEYS},
                         "host": {"hardware_model": "Apple test host", "physical_memory_bytes": 8 * 2**30},
                         "workload": ["one"], "runs": [{
                             "measurement": {"id": "one", "signature": portable.signature(self.reply),
                                             "asr_peak_bytes": 180, "decoder_peak_footprint_bytes": 160,
                                             "router_peak_bytes": 20, "relay_peak_bytes": 30,
                                             "compact_combined_peak_bound_bytes": 230, "end_to_end_seconds": 10},
                             "stages": stages,
                             "decoder_samples": [{"pid": 23, portable.LIFETIME: 140},
                                                 {"pid": 23, portable.LIFETIME: 160}],
                         }]}

    def verify(self):
        return portable.verify_profile(self.evidence, self.settings, [self.fixture], [self.reply])

    def test_hardware_evidence_uses_both_separate_phases_and_client_overhead(self):
        result = self.verify()
        self.assertEqual(result["peak_physical_footprint_bytes"], 180)
        self.assertEqual(result["compact_path_peak_upper_bound_bytes"], 230)
        self.assertEqual(result["median_end_to_end_seconds"], 10)
        self.assertEqual(result["workload_ids"], ["one"])

    def test_hardware_evidence_rejects_checkpoint_option_or_reply_drift(self):
        original = copy.deepcopy(self.evidence)
        self.evidence["checks"]["max_tokens"] = 256
        with self.assertRaisesRegex(ValueError, "different settings or checkpoints"):
            self.verify()
        self.evidence = original
        self.reply["router"]["answer"] = "Changed"
        with self.assertRaisesRegex(ValueError, "device reply differs"):
            self.verify()

    def test_hardware_evidence_rejects_stage_overlap_and_unreported_overhead(self):
        original = copy.deepcopy(self.evidence)
        self.evidence["runs"][0]["stages"][-2:] = reversed(self.evidence["runs"][0]["stages"][-2:])
        with self.assertRaisesRegex(ValueError, "overlapped ASR and decoder"):
            self.verify()
        self.evidence = original
        self.evidence["runs"][0]["measurement"]["compact_combined_peak_bound_bytes"] -= 1
        with self.assertRaisesRegex(ValueError, "peak does not match"):
            self.verify()

    def test_hardware_evidence_requires_a_compact_route_and_ordered_lifetime_samples(self):
        self.evidence["runs"][0]["decoder_samples"].reverse()
        with self.assertRaisesRegex(ValueError, "Invalid portable decoder lifetime"):
            self.verify()
        self.reply["route"] = "sov"
        with self.assertRaisesRegex(ValueError, "device reply differs"):
            self.verify()

    def test_padding_retries_bind_the_original_final_recording_and_a_full_confirmation(self):
        stages = self.evidence["runs"][0]["stages"]
        stages[1]["transcript_sha256"] = sha256(b"").hexdigest()
        retry = {"stage": "asr_excerpt", "padding_ms": 50, "audio_sha256": "c" * 64,
                 "original_audio_sha256": "b" * 64, "transcript_sha256": sha256(b"some final spoken utterance").hexdigest()}
        stages.insert(2, retry)
        with self.assertRaisesRegex(ValueError, "do not match the routed transcripts"):
            portable.verify_stages(self.fixture, stages, ["Hi", "some final spoken utterance"])
        stages.insert(3, retry | {"padding_ms": 100})
        portable.verify_stages(self.fixture, stages, ["Hi", "some final spoken utterance"])
        stages[3]["original_audio_sha256"] = "c" * 64
        with self.assertRaisesRegex(ValueError, "original final recording"):
            portable.verify_stages(self.fixture, stages, ["Hi", "some final spoken utterance"])

    def test_padding_does_not_reencode_original_pcm(self):
        from io import BytesIO
        import wave

        raw = BytesIO()
        with wave.open(raw, "wb") as wav:
            wav.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
            wav.writeframes(b"\x01\x00" * 16_000)
        for milliseconds in (50, 100):
            with wave.open(BytesIO(portable.padded_wav(raw.getvalue(), milliseconds)), "rb") as padded:
                self.assertEqual(padded.getnframes(), 16_000 + milliseconds * 16)
                self.assertEqual(padded.readframes(16_000), b"\x01\x00" * 16_000)
                self.assertEqual(padded.readframes(milliseconds * 16), bytes(milliseconds * 32))

    def test_router_identity_is_hashed_without_loading_the_executable_into_memory(self):
        import test_audio_multichallenge_router as native_tests

        api = native_tests.runner.api
        with TemporaryDirectory() as temporary:
            binary = Path(temporary) / "mere.run"
            binary.write_bytes(b"test executable")
            with patch.object(Path, "read_bytes", side_effect=AssertionError("Use streaming hashes")):
                self.assertEqual(api.native_router_fingerprint(binary),
                                 {"native_router_sha256": sha256(b"test executable").hexdigest()})

    def test_portable_qualification_requires_device_evidence_even_with_quality_parity(self):
        import test_audio_multichallenge_router as native_tests

        evaluator = native_tests.runner
        fixture = native_tests.AudioMultiChallengeRouterTests()
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            binary, earlier = fixture.qualification_fixture(directory)
            path = directory / "settings.json"
            settings = json.loads(path.read_bytes())
            settings["compact_runtime"] = portable.KIND
            evaluator.write_json(path, settings)
            with patch.object(evaluator, "verify_checkpoint_rows", return_value="checkpoint"):
                report = evaluator.qualify(directory, binary, earlier, 6)
            self.assertEqual(report["checks"].pop("compact_device_profile"), False)
            self.assertTrue(all(report["checks"].values()))
            self.assertFalse(report["qualified"])

    def test_portable_options_bind_the_tested_profile(self):
        settings = {"release_transcription": True, "verify_bystanders": False, "max_tokens": 512,
                    "request_timeout_seconds": 165, "harness_sha256": {}}
        reference = {"compact_runtime": portable.KIND}
        portable.reference_settings(settings, b"portable reference", reference)
        self.assertEqual(settings["portable_reference_sha256"], sha256(b"portable reference").hexdigest())
        with self.assertRaisesRegex(ValueError, "Portable inference needs"):
            portable.reference_settings(settings | {"verify_bystanders": True}, b"reference", reference)


if __name__ == "__main__":
    unittest.main()
