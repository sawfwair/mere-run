import array
from importlib.util import module_from_spec, spec_from_file_location
import io
import json
import math
from pathlib import Path
import sys
import unittest
import wave


validation = Path(__file__).resolve().parents[1] / "validation"
sys.path.insert(0, str(validation))
spec = spec_from_file_location("qualify_human_voice", validation / "qualify-human-voice.py")
runner = module_from_spec(spec)
sys.modules[spec.name] = runner
spec.loader.exec_module(runner)


class HumanVoiceRouterTests(unittest.TestCase):
    def test_normalized_answers_ignore_case_articles_and_number_formatting(self):
        self.assertEqual(runner.answer_key({"content": "The 67,000."}, None), "67000")
        self.assertEqual(runner.answer_key({"content": "Five."}, None), "5")
        self.assertIsNone(runner.answer_key({"content": "I don’t know."}, None))

    def test_invalid_tool_arguments_or_multiple_calls_do_not_qualify(self):
        labels = {"action": ["activate"], "object": ["lights"], "location": ["none"]}
        arguments = {field: values[0] for field, values in labels.items()}

        def call(values):
            return {"function": {"name": runner.TOOL_NAME, "arguments": json.dumps(values)}}

        self.assertEqual(runner.answer_key({"tool_calls": [call(arguments)]}, labels), arguments)
        for requests in [[call(dict(arguments, location="attic"))], [call(dict(arguments, extra="slot"))],
                         [call({}), call(arguments)]]:
            self.assertIsNone(runner.answer_key({"tool_calls": requests}, labels))

    def test_mixed_audio_has_the_same_length_and_requested_noise_level(self):
        speech = array.array("h", [1000, -2000] * 800)
        source = io.BytesIO()
        with wave.open(source, "wb") as output:
            output.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            output.writeframes(speech.tobytes())
        background = array.array("h", [300, 100, -240, -120] * 60)
        clean = source.getvalue()
        mixed = runner.add_noise(clean, background, "sample")
        self.assertEqual(mixed, runner.add_noise(clean, background, "sample"))
        mixture = runner.pcm(mixed)
        self.assertEqual(len(mixture), len(speech))
        signal_power = sum(value * value for value in speech)
        noise_power = sum((combined - original) ** 2 for combined, original in zip(mixture, speech))
        self.assertAlmostEqual(10 * math.log10(signal_power / noise_power), 8, delta=0.01)


if __name__ == "__main__":
    unittest.main()
