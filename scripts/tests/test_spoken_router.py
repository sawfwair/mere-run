import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch


validation = Path(__file__).resolve().parents[1] / "validation"
sys.path.insert(0, str(validation))
from spoken_router import assess, choices_from_transcript

spec = importlib.util.spec_from_file_location("sov_omni_runner", validation / "qualify-sov-omni.py")
runner = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = runner
spec.loader.exec_module(runner)

QUESTION = ("Where does a frog live? A, a marsh, B, a tundra, C, the plains, D, a desert. "
            "What is the answer to the above multiple choice question? Select one of the following: A, B, C, or D.")


class SpokenRouterTests(unittest.TestCase):
    def test_parser_keeps_articles_inside_options_and_omits_the_trailer(self):
        self.assertEqual(choices_from_transcript(QUESTION),
                         ("Where does a frog live?", ("a marsh", "a tundra", "the plains", "a desert")))

    def test_parser_reconstructs_plain_spoken_labels(self):
        self.assertEqual(choices_from_transcript("Which is warm a snow b fire c ice d hail"),
                         ("Which is warm", ("snow", "fire", "ice", "hail")))

    def test_choice_order_is_mapped_back_before_accepting_an_answer(self):
        answers = iter(("B", "C"))
        self.assertEqual(assess(QUESTION, lambda _: next(answers)).answer, "B")
        answers = iter(("B", "B"))
        decision = assess(QUESTION, lambda _: next(answers))
        self.assertIsNone(decision.answer)
        self.assertEqual(decision.reason, "choice_order_disagreement")

    def test_missing_and_invalid_options_escalate(self):
        self.assertEqual(assess("Does this have choices?", lambda _: self.fail()).reason, "unparsed_choices")
        decision = assess(QUESTION, lambda _: "The answer might be A.")
        self.assertIsNone(decision.answer)
        self.assertEqual(decision.reason, "invalid_answer")

    def test_single_request_only_sends_audio_when_it_escalates(self):
        args = SimpleNamespace(endpoint="small", model="gemma", asr_model="parakeet", timeout=10,
                               max_tokens=64, fallback_endpoint="sov", fallback_model="sov")
        case = runner.Case("clip", "voicebench-openbookqa", [runner.audio_message(b"original audio")], "A")
        responses = [{"message": {"content": "A"}}, {"message": {"content": "D"}}]
        with patch.object(runner, "transcribe", return_value=QUESTION), patch.object(
            runner, "complete", side_effect=responses,
        ) as complete:
            self.assertEqual(runner.run_router(args, case, compare_all=False)["route"], "small")
            self.assertEqual([call.args[0] for call in complete.call_args_list], ["small", "small"])

        with patch.object(runner, "transcribe", return_value="Incomplete audio"), patch.object(
            runner, "complete", return_value={"selected_option": "A", "seconds": 0.5},
        ) as complete:
            self.assertEqual(runner.run_router(args, case, compare_all=False)["route"], "fallback")
            self.assertEqual(complete.call_args.args[2].messages, case.messages)


if __name__ == "__main__":
    unittest.main()
