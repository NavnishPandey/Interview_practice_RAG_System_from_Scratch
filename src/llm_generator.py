import os
from urllib.parse import quote

import requests
from dotenv import load_dotenv


load_dotenv()

API_URL = "https://generativelanguage.googleapis.com/v1beta/models"


def generate_llm_response(system_prompt: str, user_prompt: str) -> str:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model_name = os.getenv("GEMINI_MODEL", "").strip()

    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing.")

    if not model_name:
        raise ValueError("GEMINI_MODEL is missing.")

    url = f"{API_URL}/{quote(model_name, safe='-._')}:generateContent"
    headers = {
        "x-goog-api-key": api_key,
        "Content-Type": "application/json",
    }
    payload = {
        "systemInstruction": {
            "parts": [{"text": system_prompt}],
        },
        "contents": [
            {
                "role": "user",
                "parts": [{"text": user_prompt}],
            }
        ],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 2000,
        },
    }

    response = requests.post(
        url,
        headers=headers,
        json=payload,
        timeout=60,
    )
    response.raise_for_status()

    result = response.json()
    candidates = result.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("Gemini returned no response candidates.")

    candidate = candidates[0]
    content = candidate.get("content", {}) if isinstance(candidate, dict) else {}
    parts = content.get("parts", []) if isinstance(content, dict) else []
    text = "".join(
        part["text"]
        for part in parts
        if isinstance(part, dict) and isinstance(part.get("text"), str)
    )

    if not text.strip():
        raise ValueError("Gemini returned an empty text response.")

    return text
