
import json
from pathlib import Path
import sys
import traceback
# Project root directory: scratch_rag
BASE_DIR = Path(__file__).resolve().parents[1]

# Add project root to Python path
sys.path.insert(0, str(BASE_DIR))

if __package__:
    from .question_generator import QuestionGenerator
    from .answer_evaluator import AnswerEvaluator
    from .adaptive_controller import AdaptiveController
    from .interview_state import InterviewState
    from .voice_io import (
        SpeechTimeout,
        UnrecognizedSpeech,
        VoiceIO,
        VoiceIOError,
    )
else:
    from question_generator import QuestionGenerator
    from answer_evaluator import AnswerEvaluator
    from adaptive_controller import AdaptiveController
    from interview_state import InterviewState
    from voice_io import (
        SpeechTimeout,
        UnrecognizedSpeech,
        VoiceIO,
        VoiceIOError,
    )
from src.llm_generator import generate_llm_response

SESSION_DIR = BASE_DIR / "sessions"
RESULTS_DIR = BASE_DIR / "interview_results"


class InterviewManager:

    def __init__(self, max_questions=10, voice_io=None):

        print("\nInitializing AI Interview System...")

        self.question_generator = QuestionGenerator()
        self.answer_evaluator = AnswerEvaluator()
        self.adaptive_controller = AdaptiveController()
        self.voice_io = voice_io

        self.state = InterviewState(
            max_questions=max_questions
        )

        self.max_questions = max_questions

        print("All components initialized successfully.")

    # ----------------------------------
    # 1. Extract interview topics
    # ----------------------------------

    
    def extract_topics(self):

        prompt = f"""
        Extract 5 to 10 important interview topics from the
        candidate's CV and job description.

        Prioritize:
        1. Technical skills required by the job.
        2. Technologies mentioned in the CV.
        3. Relevant projects and work experience.
        4. Important job responsibilities.

        Return ONLY valid JSON in this exact format:

        {{
            "topics": [
                "Python",
                "SQL",
                "Machine Learning",
                "Model Deployment"
            ]
        }}

        Do not include explanations or Markdown.

        CV:
        {self.question_generator.cv_context}

        JOB DESCRIPTION:
        {self.question_generator.jd_context}
        """

        system_prompt = """
        You are an expert technical interviewer.

        Extract meaningful interview topics from the provided documents.

        IMPORTANT:
        - Return valid JSON only.
        - Use double quotes for all JSON strings.
        - Do not include trailing commas.
        - Do not invent candidate skills.
        """

        response = generate_llm_response(
            system_prompt,
            prompt
        )

        if not isinstance(response, str) or not response.strip():
            raise ValueError("LLM returned an empty topics response.")

        def parse_json(text):

            text = text.strip()

            # Remove Markdown code fences
            if text.startswith("```"):
                text = text.replace("```json", "", 1)
                text = text.replace("```", "").strip()

            # Extract JSON object
            start = text.find("{")
            end = text.rfind("}")

            if start == -1 or end == -1:
                raise ValueError("No JSON object found in LLM response.")

            json_text = text[start:end + 1]

            return json.loads(json_text)

        try:

            result = parse_json(response)

        except (json.JSONDecodeError, ValueError) as error:

            print("\nInvalid JSON received from LLM.")
            print("Requesting JSON correction...")

            repair_prompt = f"""
            Correct the following invalid JSON response.

            Return ONLY valid JSON in this exact structure:

            {{
                "topics": [
                    "Python",
                    "SQL",
                    "Machine Learning"
                ]
            }}

            Do not add explanations.
            Do not invent new topics.
            Preserve the original topics wherever possible.

            Invalid response:
            {response}

            Original parsing error:
            {str(error)}
            """

            repaired_response = generate_llm_response(
                system_prompt,
                repair_prompt
            )

            if not isinstance(repaired_response, str):
                raise ValueError("LLM returned an empty JSON correction.")

            result = parse_json(repaired_response)

        topics = result.get("topics", [])

        if not isinstance(topics, list) or not topics:
            raise ValueError("No valid interview topics were extracted.")

        # Keep only non-empty strings and remove duplicates
        topics = list(dict.fromkeys(
            topic.strip()
            for topic in topics
            if isinstance(topic, str) and topic.strip()
        ))

        if not topics:
            raise ValueError("Extracted topics list is empty.")

        return topics

    def prepare_interview(self):
        first_question = self.question_generator.generate_first_question()
        topics = self.extract_topics()
        if not topics:
            raise ValueError("Could not extract interview topics from CV and JD.")

        self.state.start_interview(topics)
        self.state.set_question(first_question)
        return first_question

    def submit_answer(self, answer):
        if self.state.status != "IN_PROGRESS":
            raise RuntimeError("There is no active interview.")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("Candidate answer cannot be empty.")

        self.last_answer = answer.strip()
        evaluation = self.answer_evaluator.evaluate_answer(
            question=self.state.current_question,
            answer=self.last_answer,
            topic=self.state.current_topic,
            cv_context=self.question_generator.cv_context,
            jd_context=self.question_generator.jd_context,
        )
        self.state.save_answer(answer=self.last_answer, evaluation=evaluation)
        decision = self.get_next_question(evaluation)
        next_question = decision.get("next_question")

        if decision.get("decision") == "END_INTERVIEW" or not next_question:
            self.state.end_interview()
        else:
            self.state.set_question({
                "question": next_question,
                "topic": decision.get("next_topic", self.state.current_topic),
                "difficulty": decision.get("difficulty", "Medium"),
            })

        return {"evaluation": evaluation, "decision": decision}

    # ----------------------------------
    # 2. Display question
    # ----------------------------------

    def display_question(self, question_data):
        self.voice_io.speak(question_data["question"])
        print(question_data["question"])

    # ----------------------------------
    # 3. Generate next question
    # ----------------------------------

    def get_next_question(self, evaluation):

        result = self.adaptive_controller.decide_next_question(
            current_question=self.state.current_question,
            candidate_answer=self.last_answer,
            current_topic=self.state.current_topic,
            evaluation=evaluation,
            covered_topics=self.state.covered_topics,
            remaining_topics=self.state.remaining_topics,
            cv_context=self.question_generator.cv_context,
            jd_context=self.question_generator.jd_context,
            questions_asked=self.state.questions_asked,
            max_questions=self.max_questions,
            previous_questions=self.state.get_previous_questions()
        )

        return result

    # ----------------------------------
    # 4. Save interview session
    # ----------------------------------

    def save_interview(self):

        SESSION_DIR.mkdir(parents=True, exist_ok=True)

        file_path = (
            SESSION_DIR /
            f"interview_session_{self.state.session_id}.json"
        )

        self.state.save_session(str(file_path))

        print(f"\nInterview session saved to: {file_path}")
        return file_path

    def save_improved_answers(self):
        if self.state.status != "COMPLETED":
            raise RuntimeError(
                "Improved answers can only be saved after the interview ends."
            )

        RESULTS_DIR.mkdir(parents=True, exist_ok=True)

        if not self.state.interview_history:
            return None

        sections = [
            f"Interview session: {self.state.session_id}",
            "",
            "Suggested Improved Answers",
            "=" * 32,
            "",
        ]

        for record in self.state.interview_history:
            evaluation = record.get("evaluation", {})
            improved_answer = evaluation.get("improved_answer", "")
            if not isinstance(improved_answer, str):
                raise ValueError(
                    "An improved answer must be a string before it can "
                    "be saved."
                )

            sections.extend([
                f"Question {record['question_number']}:",
                record["question"],
                "",
                "Suggested improved answer:",
                improved_answer.strip() or "No improved answer was provided.",
                "",
            ])

        file_path = (
            RESULTS_DIR /
            f"improved_answers_{self.state.session_id}.txt"
        )
        file_path.write_text("\n".join(sections), encoding="utf-8")
        print(f"Suggested improved answers saved to: {file_path}")
        return file_path

    def finish_interview(self):
        if self.state.status == "IN_PROGRESS":
            self.state.end_interview()
        if self.state.status != "COMPLETED":
            return None

        self.save_interview()
        return self.save_improved_answers()

    # ----------------------------------
    # 5. Main interview loop
    # ----------------------------------

    def start(self):

        if self.voice_io is None:
            self.voice_io = VoiceIO()

        if not self.voice_io.confirm_cloud_transcription():
            print("\nVoice interview cancelled.")
            return

        try:

            first_question = self.prepare_interview()
            self.voice_io.calibrate_microphone()

            self.voice_io.speak(
                "Welcome to your technical interview. "
                "Answer each question after I finish speaking. "
                "You can say end interview at any time."
            )

            # Interview loop
            while self.state.status == "IN_PROGRESS":

                self.display_question({
                    "question": self.state.current_question,
                    "topic": self.state.current_topic,
                    "difficulty": first_question.get("difficulty", "Medium")
                })

                self.voice_io.speak(
                    "Please answer now. Say next question when you finish, "
                    "or say end interview to stop."
                )

                answer_parts = []
                end_interview_requested = False

                while True:
                    try:
                        transcript = self.voice_io.listen_for_answer(
                            timeout=8 if not answer_parts else 5
                        )
                    except SpeechTimeout:
                        if answer_parts:
                            break
                        self.voice_io.speak(
                            "I didn't hear an answer. Please try again."
                        )
                        continue
                    except UnrecognizedSpeech:
                        self.voice_io.speak(
                            "I couldn't understand that. Please repeat that part."
                        )
                        continue

                    if self.voice_io.is_exit_command(transcript):
                        end_interview_requested = True
                        break

                    segment, next_question_requested = (
                        self.voice_io.split_next_question_command(transcript)
                    )
                    if segment:
                        answer_parts.append(segment)

                    if next_question_requested:
                        if answer_parts:
                            break
                        self.voice_io.speak(
                            "I haven't heard your answer yet. Please answer "
                            "before asking for the next question."
                        )

                if end_interview_requested:
                    self.voice_io.speak(
                        "Understood. Thank you for completing the interview."
                    )
                    break

                answer = " ".join(answer_parts).strip()
                if not answer:
                    continue

                print(f"Your answer: {answer}")

                self.submit_answer(answer)

                if self.state.status == "COMPLETED":
                    self.voice_io.speak(
                        "Thank you. That concludes the interview."
                    )
                    break

        except KeyboardInterrupt:
            print("\n\nInterview interrupted.")

        except VoiceIOError as error:
            print(f"\nVoice error: {error}")

        except Exception:
            print("\nAn error occurred:")
            traceback.print_exc()

        finally:

            self.finish_interview()

            print("\nInterview completed.")


# ----------------------------------
# Run application
# ----------------------------------

if __name__ == "__main__":

    manager = InterviewManager(
        max_questions=10
    )

    manager.start()
