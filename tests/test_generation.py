from types import SimpleNamespace
from unittest.mock import patch

import pytest

from llm import generate_answer
from prompts import build_context, build_prompt
from schemas import SearchResult


def make_result():
    return SearchResult(
        rank=1,
        chunk_id="cashback_rules_001",
        document_id="cashback_rules",
        source_name="cashback_rules.txt",
        text="Кешбэк начисляется за 3 календарных дня.",
        distance=0.28,
        score=0.72
    )


def test_build_context():
    context = build_context([make_result()])

    assert "cashback_rules_001" in context
    assert "cashback_rules.txt" in context
    assert "3 календарных дня" in context


def test_empty_context():
    assert build_context([]) == ""


def test_build_prompt():
    prompt = build_prompt(
        "Когда начислят кешбэк?",
        [make_result()]
    )

    assert "Когда начислят кешбэк?" in prompt
    assert "cashback_rules_001" in prompt
    assert "3 календарных дня" in prompt


@patch("llm.OpenAI")
def test_generate_answer(mock_openai):

    client = mock_openai.return_value.__enter__.return_value

    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="Кешбэк начисляется за 3 дня."
                )
            )
        ]
    )

    answer = generate_answer(
        system_prompt="Answer in Russian.",
        user_prompt="Когда начислят кешбэк?"
    )

    assert answer == "Кешбэк начисляется за 3 дня."

    arguments = client.chat.completions.create.call_args.kwargs

    assert arguments["model"] == "qwen2.5:7b"
    assert arguments["temperature"] == 0.0
    assert arguments["messages"][0]["role"] == "system"
    assert arguments["messages"][1]["role"] == "user"


@patch("llm.OpenAI")
def test_empty_llm_answer(mock_openai):

    client = mock_openai.return_value.__enter__.return_value

    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="")
            )
        ]
    )

    with pytest.raises(ValueError):
        generate_answer("System prompt", "Question")