# interview/question_generator.py

import json
import re
from pathlib import Path
from src.retrieval import Retriever
from src.reranking import Reranker
from src.llm_generator import generate_llm_response


class QuestionGenerator:

    def __init__(self):

        self.cv_context = ""
        self.jd_context = ""

        print("Initializing Question Generator...")
        BASE_DIR = Path(__file__).resolve().parents[1]

        self.retriever = Retriever(database_path=str(BASE_DIR / "vector_db"))
        self.reranker = Reranker()

        print("Question Generator ready!")

    def get_relevant_context(self, query, document_type):

        # Retrieve CV or JD chunks separately
        candidates = self.retriever.retrieve_by_document_type(
            query=query,
            document_type=document_type,
            top_k=8,
            candidate_k=50
        )

        if not candidates:
            return []

        # Rerank the retrieved chunks
        reranked = self.reranker.rerank(
            query=query,
            retrieved_chunks=candidates,
            top_k=4
        )

        return reranked


    def generate_first_question(self):

        # Retrieve relevant CV chunks
        cv_chunks = self.get_relevant_context(
            query="Candidate technical skills, work experience, projects and achievements",
            document_type="cv"
        )

        # Retrieve relevant job description chunks
        jd_chunks = self.get_relevant_context(
            query="Job responsibilities, required technical skills and qualifications",
            document_type="job_description"
        )

        # Check whether documents were retrieved
        if not cv_chunks:
            raise ValueError(
                "No CV chunks found. Check your vector database and CV metadata."
            )

        if not jd_chunks:
            raise ValueError(
                "No job description chunks found. Check your vector database and JD metadata."
            )

        # Store retrieved context for other interview components
        self.cv_context = "\n\n".join(
            chunk["text"] for chunk in cv_chunks
        )

        self.jd_context = "\n\n".join(
            chunk["text"] for chunk in jd_chunks
        )

        # Build system prompt
        system_prompt = """
        You are an experienced technical interviewer.

        Generate the first interview question using the candidate's
        CV and the job description.

        Rules:
        1. Ask only ONE question.
        2. Focus on skills relevant to the job.
        3. Connect the question to the candidate's actual experience.
        4. Avoid generic questions.
        5. Return valid JSON only.

        Required JSON structure:

        {
            "question": "Interview question",
            "topic": "Technical topic",
            "reason": "Why this question is relevant",
            "difficulty": "EASY | MEDIUM | HARD"
        }
        """

        # Build user prompt
        user_prompt = f"""
        CANDIDATE CV:

        {self.cv_context}

        JOB DESCRIPTION:

        {self.jd_context}

        Generate the first interview question.
        """

        # Generate question using LLM
        response = generate_llm_response(
            system_prompt,
            user_prompt
        )

        # Remove markdown code fences if present
        response = response.strip()

        if response.startswith("```"):
            response = response.replace("```json", "")
            response = response.replace("```", "").strip()

        # Convert JSON response into Python dictionary
        import json

        question_data = json.loads(response)

        return question_data


