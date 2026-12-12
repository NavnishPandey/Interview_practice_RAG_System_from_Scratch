import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "interview"))

import interview_manager
from interview_state import InterviewState


class InterviewVoiceResultsTests(unittest.TestCase):
    def test_interview_outputs_questions_and_answers_not_evaluations(self):
        manager = interview_manager.InterviewManager.__new__(
            interview_manager.InterviewManager
        )
        spoken = []
        transcripts = iter([
            interview_manager.UnrecognizedSpeech("Unclear"),
            "My spoken answer",
            "next question",
            "My second answer",
            "next question",
        ])

        def listen_for_answer(timeout=8):
            transcript = next(transcripts)
            if isinstance(transcript, Exception):
                raise transcript
            return transcript

        manager.voice_io = SimpleNamespace(
            confirm_cloud_transcription=lambda: True,
            speak=spoken.append,
            calibrate_microphone=lambda: spoken.append(
                "microphone calibrated"
            ),
            listen_for_answer=listen_for_answer,
            is_exit_command=interview_manager.VoiceIO.is_exit_command,
            split_next_question_command=(
                interview_manager.VoiceIO.split_next_question_command
            ),
        )
        manager.state = InterviewState(max_questions=2)
        manager.question_generator = SimpleNamespace(
            generate_first_question=lambda: {
                "question": "Explain your project?",
                "topic": "Python",
                "difficulty": "Medium",
            },
            cv_context="",
            jd_context="",
        )
        manager.answer_evaluator = SimpleNamespace(
            evaluate_answer=lambda **kwargs: {
                "overall_score": 8,
                "feedback": "Private evaluation feedback",
                "improved_answer": "Private suggested answer",
            }
        )
        manager.max_questions = 2
        manager.extract_topics = lambda: ["Python", "SQL"]
        decisions = iter([
            {
                "decision": "NEW_TOPIC",
                "next_question": "How did you test it?",
                "next_topic": "SQL",
            },
            {"decision": "END_INTERVIEW"},
        ])
        manager.get_next_question = lambda evaluation: next(decisions)
        manager.save_interview = lambda: None
        manager.save_improved_answers = lambda: None

        output = StringIO()
        with redirect_stdout(output):
            manager.start()

        terminal_output = output.getvalue()
        self.assertIn("Explain your project?", terminal_output)
        self.assertIn("Your answer: My spoken answer", terminal_output)
        self.assertIn("How did you test it?", terminal_output)
        self.assertIn("Your answer: My second answer", terminal_output)
        self.assertEqual(terminal_output.count("Explain your project?"), 1)
        self.assertEqual(terminal_output.count("How did you test it?"), 1)
        self.assertEqual(spoken.count("Explain your project?"), 1)
        self.assertLess(
            spoken.index("microphone calibrated"),
            spoken.index("Welcome to your technical interview. "
                         "Answer each question after I finish speaking. "
                         "You can say end interview at any time."),
        )
        self.assertNotIn("Private evaluation feedback", terminal_output)
        self.assertNotIn("Private suggested answer", terminal_output)
        self.assertIn("How did you test it?", spoken)

    def test_next_question_command_is_removed_from_answer_text(self):
        split_command = (
            interview_manager.VoiceIO.split_next_question_command
        )
        self.assertEqual(
            split_command("My answer, next question."),
            ("My answer", True),
        )
        self.assertEqual(
            split_command("My answer concerns the next question"),
            ("My answer concerns the next question", False),
        )

    def test_microphone_is_calibrated_once_before_capture(self):
        voice = interview_manager.VoiceIO.__new__(
            interview_manager.VoiceIO
        )
        calibration_calls = []

        class FakeMicrophone:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        voice._sr = SimpleNamespace(Microphone=FakeMicrophone)
        voice._recognizer = SimpleNamespace(
            dynamic_energy_threshold=True,
            adjust_for_ambient_noise=lambda source, duration: (
                calibration_calls.append(duration)
            ),
        )
        voice._microphone_calibrated = False

        voice.calibrate_microphone()
        voice.calibrate_microphone()

        self.assertEqual(calibration_calls, [0.5])
        self.assertFalse(voice._recognizer.dynamic_energy_threshold)

    def test_windows_speech_uses_native_sapi_voice(self):
        voice = interview_manager.VoiceIO.__new__(
            interview_manager.VoiceIO
        )
        spoken = []
        voice._use_sapi = True
        voice._speech_engine = SimpleNamespace(Speak=spoken.append)

        voice.speak("What did you build?")

        self.assertEqual(spoken, ["What did you build?"])

    def test_suggested_answers_are_saved_only_after_completion(self):
        manager = interview_manager.InterviewManager.__new__(
            interview_manager.InterviewManager
        )
        manager.state = SimpleNamespace(
            status="IN_PROGRESS",
            session_id="test-session",
            interview_history=[
                {
                    "question_number": 1,
                    "question": "Question one?",
                    "evaluation": {
                        "improved_answer": "Suggested answer one."
                    },
                },
                {
                    "question_number": 2,
                    "question": "Question two?",
                    "evaluation": {
                        "improved_answer": "Suggested answer two."
                    },
                },
            ],
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            results_dir = Path(temp_dir) / "interview_results"
            with patch.object(interview_manager, "RESULTS_DIR", results_dir):
                with self.assertRaises(RuntimeError):
                    manager.save_improved_answers()
                self.assertFalse(results_dir.exists())

                manager.state.status = "COMPLETED"
                with redirect_stdout(StringIO()):
                    manager.save_improved_answers()

                result_file = (
                    results_dir / "improved_answers_test-session.txt"
                )
                contents = result_file.read_text(encoding="utf-8")
                self.assertIn("Question one?", contents)
                self.assertIn("Suggested answer one.", contents)
                self.assertIn("Question two?", contents)
                self.assertIn("Suggested answer two.", contents)


if __name__ == "__main__":
    unittest.main()
