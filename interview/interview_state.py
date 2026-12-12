
from datetime import datetime
from pathlib import Path
import json


class InterviewState:

    def __init__(self, max_questions=10):

        self.max_questions = max_questions

        self.session_id = datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )

        # Interview status
        self.status = "NOT_STARTED"

        # Current question details
        self.current_question = None
        self.current_topic = None

        # Question tracking
        self.questions_asked = 0

        # Topic tracking
        self.covered_topics = []
        self.remaining_topics = []

        # Interview history
        self.interview_history = []

        # Scores
        self.overall_scores = []

        # Timestamps
        self.start_time = None
        self.end_time = None

    # ----------------------------------
    # 1. Start interview
    # ----------------------------------

    def start_interview(self, topics):

        self.status = "IN_PROGRESS"

        self.start_time = datetime.now().isoformat()

        self.remaining_topics = list(topics)

    # ----------------------------------
    # 2. Set current question
    # ----------------------------------

    def set_question(self, question_data):

        if self.status != "IN_PROGRESS":
            raise ValueError("Interview has not started.")

        self.current_question = question_data["question"]

        self.current_topic = question_data["topic"]

        self.questions_asked += 1

        # Track covered topics
        if self.current_topic not in self.covered_topics:

            self.covered_topics.append(self.current_topic)

        # Remove topic from remaining topics
        if self.current_topic in self.remaining_topics:

            self.remaining_topics.remove(self.current_topic)

    # ----------------------------------
    # 3. Save candidate answer
    # ----------------------------------

    def save_answer(self, answer, evaluation):

        if not self.current_question:
            raise ValueError("No active interview question.")

        record = {

            "question_number": self.questions_asked,

            "question": self.current_question,

            "topic": self.current_topic,

            "answer": answer,

            "evaluation": evaluation,

            "timestamp": datetime.now().isoformat()

        }

        self.interview_history.append(record)

        self.overall_scores.append(
            evaluation.get("overall_score", 0)
        )

    # ----------------------------------
    # 4. Get previous questions
    # ----------------------------------

    def get_previous_questions(self):

        return [
            record["question"]
            for record in self.interview_history
        ]

    # ----------------------------------
    # 5. Get interview progress
    # ----------------------------------

    def get_progress(self):

        if self.max_questions <= 0:
            progress = 0
        else:
            progress = min(
                self.questions_asked / self.max_questions * 100,
                100
            )

        return {

            "questions_asked": self.questions_asked,

            "max_questions": self.max_questions,

            "progress_percentage": round(progress, 2),

            "covered_topics": self.covered_topics,

            "remaining_topics": self.remaining_topics

        }

    # ----------------------------------
    # 6. Calculate average score
    # ----------------------------------

    def get_average_score(self):

        if not self.overall_scores:
            return 0

        return round(
            sum(self.overall_scores) / len(self.overall_scores),
            2
        )

    # ----------------------------------
    # 7. End interview
    # ----------------------------------

    def end_interview(self):

        self.status = "COMPLETED"

        self.end_time = datetime.now().isoformat()

        print("\nInterview session completed.")

    # ----------------------------------
    # 8. Save interview session
    # ----------------------------------

    def save_session(self, file_path="interview_session.json"):

        session_data = {

            "session_id": self.session_id,

            "status": self.status,

            "start_time": self.start_time,

            "end_time": self.end_time,

            "max_questions": self.max_questions,

            "questions_asked": self.questions_asked,

            "covered_topics": self.covered_topics,

            "remaining_topics": self.remaining_topics,

            "average_score": self.get_average_score(),

            "interview_history": self.interview_history

        }

        file_path = Path(file_path)

        file_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(file_path, "w", encoding="utf-8") as file:

            json.dump(
                session_data,
                file,
                indent=4,
                ensure_ascii=False
            )

        print(f"\nSession saved: {file_path}")
