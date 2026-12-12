import json
import re

from src.llm_generator import generate_llm_response


class AnswerEvaluator:

    def __init__(self):
        print("Answer Evaluator initialized!")

    def evaluate_answer(
        self,
        question,
        answer,
        topic,
        cv_context="",
        jd_context=""
    ):

        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        if not answer or not answer.strip():
            raise ValueError("Answer cannot be empty.")

        system_prompt = """
        You are an experienced technical interviewer.

        Your task is to evaluate a candidate's interview answer.

        Evaluate the answer based on:

        1. Technical correctness (0-10)
        2. Completeness (0-10)
        3. Practical understanding (0-10)
        4. Communication clarity (0-10)

        Important rules:

        - Evaluate only what the candidate actually explained.
        - Do not give high scores simply because technical
          keywords are mentioned.
        - Identify incorrect technical statements.
        - Identify important missing concepts.
        - Consider the difficulty and topic of the question.
        - Do not invent candidate experience.
        - Be constructive and specific.
        - Do not penalize a candidate for not mentioning
          irrelevant details.

        Return valid JSON only.
        """

        user_prompt = f"""
        INTERVIEW TOPIC:
        {topic}

        INTERVIEW QUESTION:
        {question}

        CANDIDATE ANSWER:
        {answer}

        RELEVANT CV CONTEXT:
        {cv_context}

        JOB DESCRIPTION CONTEXT:
        {jd_context}

        Evaluate the answer.

        Return this JSON structure:

        {{
            "scores": {{
                "technical_correctness": 0,
                "completeness": 0,
                "practical_understanding": 0,
                "communication_clarity": 0
            }},
            "overall_score": 0,
            "strengths": [],
            "missing_concepts": [],
            "technical_mistakes": [],
            "improved_answer": "",
            "follow_up_recommendation": "FOLLOW_UP | NEW_TOPIC",
            "feedback": ""
        }}
        """

        response = generate_llm_response(
            system_prompt=system_prompt,
            user_prompt=user_prompt
        )

        response = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            response.strip()
        )

        try:
            evaluation = json.loads(response)

        except json.JSONDecodeError:
            raise ValueError(
                f"LLM returned invalid JSON:\n{response}"
            )

        return evaluation


