from openai import OpenAI


LLM_MODEL = "qwen2.5:7b"
LLM_BASE_URL = "http://localhost:11434/v1"


def generate_answer(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.0
) -> str:
    """Generate an answer using local Ollama LLM."""

    with OpenAI(
        base_url=LLM_BASE_URL,
        api_key="ollama",
        timeout=120.0
    ) as client:

        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ],
            temperature=temperature,
            max_tokens=512
        )

        answer = response.choices[0].message.content

        if not answer or not answer.strip():
            raise ValueError("LLM returned an empty answer")

        return answer.strip()