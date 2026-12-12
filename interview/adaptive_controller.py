# interview/adaptive_controller.py

import json
import re

from src.llm_generator import generate_llm_response


class AdaptiveController:

    VALID_DECISIONS = {
        "FOLLOW_UP",
        "NEW_TOPIC",
        "SCENARIO",
        "END_INTERVIEW"
    }

    def __init__(self):

        print("Adaptive Interview Controller initialized!")

    def decide_next_question(
    self,
    current_question,
    candidate_answer,
    current_topic,
    evaluation,
    covered_topics,
    remaining_topics,
    cv_context="",
    jd_context="",
    questions_asked=0,
    max_questions=10,
    previous_questions=None
):
        previous_questions = previous_questions or []

        previous_questions_context = json.dumps(
            previous_questions,
            indent=2
        )
        

        if not current_question.strip():
            raise ValueError("Current question cannot be empty.")

        if not candidate_answer.strip():
            raise ValueError("Candidate answer cannot be empty.")

        # Convert evaluation into readable JSON
        evaluation_context = json.dumps(
            evaluation,
            indent=2,
            ensure_ascii=False
        )

        # Convert topic lists into strings
        covered = ", ".join(covered_topics) if covered_topics else "None"

        remaining = (
            ", ".join(remaining_topics)
            if remaining_topics else "None"
        )

        system_prompt = """
        You are an intelligent adaptive technical interviewer.

        Your responsibility is to decide what question should
        be asked next during a job interview.

        You must behave like a real human technical interviewer.

        DECISION RULES:

        1. FOLLOW_UP:
           Use when the candidate's answer needs deeper explanation,
           contains an interesting technical detail, or has
           important missing concepts.

        2. NEW_TOPIC:
           Use when the current topic has been sufficiently explored
           or another important skill needs to be assessed.

        3. SCENARIO:
           Use when a practical problem-solving question would
           better assess the candidate's abilities.

        4. END_INTERVIEW:
           Use when the interview has reached its question limit
           or there are no meaningful topics remaining.

        IMPORTANT RULES:

        - Ask exactly ONE question.
        - Never repeat a previously covered topic unnecessarily.
        - Prioritize important job requirements.
        - Use the candidate's real CV experience.
        - Do not invent projects, technologies or experience.
        - Do not ask generic questions.
        - Keep questions relevant to the job description.
        - Consider the evaluator's feedback.
        - Do not always choose FOLLOW_UP.
        - A weak answer does not automatically mean another
          question on the same topic is required.
        - If the answer is incorrect, you may ask a clarification
          question or test another topic.
        - Use an appropriate difficulty level.
        - Do not reveal the expected answer.

        Return valid JSON only.
        """

        user_prompt = f"""
        CURRENT INTERVIEW QUESTION:

        {current_question}

        CANDIDATE ANSWER:

        {candidate_answer}

        CURRENT TOPIC:

        {current_topic}

        ANSWER EVALUATION:

        {evaluation_context}

        TOPICS ALREADY COVERED:

        {covered}

        TOPICS STILL REMAINING:

        {remaining}

        PREVIOUS QUESTIONS (DO NOT REPEAT):

        {previous_questions_context}

        CANDIDATE CV CONTEXT:

        {cv_context}

        JOB DESCRIPTION CONTEXT:

        {jd_context}

        QUESTIONS ASKED: {questions_asked}
        MAXIMUM QUESTIONS: {max_questions}

        Decide what should happen next.

        Return this exact JSON structure:

        {{
            "decision": "FOLLOW_UP | NEW_TOPIC | SCENARIO | END_INTERVIEW",
            "next_topic": "Topic name",
            "next_question": "One interview question or null",
            "reason": "Reason for this decision",
            "difficulty": "EASY | MEDIUM | HARD"
        }}

        If the interview should end, use null for next_question.
        """

        response = generate_llm_response(
            system_prompt=system_prompt,
            user_prompt=user_prompt
        )

        # Remove Markdown code fences if returned by the LLM
        response = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            response.strip()
        )

        try:
            result = json.loads(response)

        except json.JSONDecodeError:
            raise ValueError(
                f"Invalid JSON returned by LLM:\n{response}"
            )

        # Validate decision
        decision = result.get("decision")

        if decision not in self.VALID_DECISIONS:
            raise ValueError(
                f"Invalid interview decision: {decision}"
            )

        # Enforce question limit in Python
        if questions_asked >= max_questions:
            result["decision"] = "END_INTERVIEW"
            result["next_question"] = None
            result["reason"] = "Maximum interview questions reached."

        # Validate next question
        if result["decision"] != "END_INTERVIEW":

            if not result.get("next_question"):
                raise ValueError(
                    "Controller did not generate a next question."
                )

        return result


if __name__ == "__main__":

    controller = AdaptiveController()

    # Simulated evaluator output
    evaluation = {
        "scores": {
            "technical_correctness": 8,
            "completeness": 6,
            "practical_understanding": 7,
            "communication_clarity": 9
        },
        "overall_score": 7.5,
        "strengths": [
            "Understands embeddings",
            "Understands vector search"
        ],
        "missing_concepts": [
            "Cross-Encoder architecture",
            "Difference between bi-encoder and cross-encoder"
        ],
        "technical_mistakes": [],
        "follow_up_recommendation": "FOLLOW_UP",
        "feedback": "Good explanation but missing details about reranking."
    }

    result = controller.decide_next_question(

        current_question="Explain your RAG architecture.",

        candidate_answer=(
            "I used embeddings, vector search and a "
            "Cross-Encoder reranking model."
        ),

        current_topic="RAG Architecture",

        evaluation=evaluation,

        covered_topics=[
            "RAG Architecture"
        ],

        remaining_topics=[
            "SQL",
            "Machine Learning",
            "Python",
            "Model Deployment"
        ],

        cv_context="Candidate developed a custom RAG application.",

        jd_context="Job requires Python, SQL, ML and LLM development.",

        questions_asked=1,

        max_questions=10
    )

    print("\n========== ADAPTIVE CONTROLLER ==========")

    print(json.dumps(
        result,
        indent=4,
        ensure_ascii=False
    ))