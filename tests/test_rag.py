from unittest.mock import patch

import pytest

from rag import (
    extract_cited_ids,
    extract_sources,
    answer_with_rag,
    answer_without_rag
)
from schemas import SearchResult
from prompts import FALLBACK_ANSWER


def make_result(chunk_id="favorite_categories_000"):

    return SearchResult(
        rank=1,
        chunk_id=chunk_id,
        document_id="favorite_categories",
        source_name="favorite_categories.txt",
        text="Клиент может выбрать 3 любимые категории.",
        distance=0.28,
        score=0.72
    )


def test_single_citation():

    assert extract_cited_ids(
        "[chunk_001]"
    ) == ["chunk_001"]


def test_separate_citations():

    assert extract_cited_ids(
        "[chunk_001] [chunk_002]"
    ) == ["chunk_001", "chunk_002"]


def test_grouped_citations():

    assert extract_cited_ids(
        "[chunk_001, chunk_002]"
    ) == ["chunk_001", "chunk_002"]


def test_duplicate_citations():

    assert extract_cited_ids(
        "[chunk_001, chunk_001] [chunk_001]"
    ) == ["chunk_001"]


def test_no_citations():

    assert extract_cited_ids(
        "Ответ без источников"
    ) == []


def test_extract_valid_sources():

    results = [make_result()]

    sources = extract_sources(
        "Ответ [favorite_categories_000]",
        results
    )

    assert len(sources) == 1
    assert sources[0].chunk_id == "favorite_categories_000"
    assert sources[0].source_name == "favorite_categories.txt"


def test_empty_query():

    with pytest.raises(ValueError):
        answer_with_rag("   ")


@patch("rag.generate_answer")
@patch("rag.semantic_search")
def test_no_retrieved_chunks(mock_search, mock_generate):

    mock_search.return_value = []

    response = answer_with_rag("Вопрос")

    assert response.answer == FALLBACK_ANSWER
    assert response.has_answer is False
    assert response.sources == []

    mock_generate.assert_not_called()


@patch("rag.generate_answer")
@patch("rag.semantic_search")
def test_successful_rag(mock_search, mock_generate):

    mock_search.return_value = [make_result()]

    mock_generate.return_value = (
        "Можно выбрать 3 категории "
        "[favorite_categories_000]."
    )

    response = answer_with_rag("Сколько категорий?")

    assert response.has_answer is True
    assert len(response.sources) == 1
    assert len(response.retrieved_chunks) == 1
    assert "3 категории" in response.answer


@patch("rag.generate_answer")
@patch("rag.semantic_search")
def test_grouped_citations_regression(
    mock_search,
    mock_generate
):

    mock_search.return_value = [
        make_result("favorite_categories_000"),
        make_result("favorite_categories_001")
    ]

    mock_generate.return_value = (
        "Клиент может выбрать 3 любимые категории. "
        "[favorite_categories_000, favorite_categories_001]"
    )

    response = answer_with_rag(
        "Сколько любимых категорий можно выбрать?"
    )

    assert response.has_answer is True
    assert len(response.sources) == 2


@patch("rag.generate_answer")
@patch("rag.semantic_search")
def test_invalid_citation(mock_search, mock_generate):

    mock_search.return_value = [make_result()]

    mock_generate.return_value = (
        "Ответ [favorite_categories_999]"
    )

    response = answer_with_rag("Вопрос")

    assert response.has_answer is False
    assert response.answer == FALLBACK_ANSWER
    assert response.sources == []


@patch("rag.generate_answer")
@patch("rag.semantic_search")
def test_answer_without_citation(
    mock_search,
    mock_generate
):

    mock_search.return_value = [make_result()]
    mock_generate.return_value = "Можно выбрать 3 категории."

    response = answer_with_rag("Вопрос")

    assert response.has_answer is False
    assert response.answer == FALLBACK_ANSWER


@patch("rag.generate_answer")
@patch("rag.semantic_search")
def test_insufficient_context(mock_search, mock_generate):

    mock_search.return_value = [make_result()]
    mock_generate.return_value = FALLBACK_ANSWER

    response = answer_with_rag("Какая завтра погода?")

    assert response.has_answer is False
    assert response.sources == []


@patch("rag.generate_answer")
def test_baseline_answer(mock_generate):

    mock_generate.return_value = "Ответ без RAG."

    answer = answer_without_rag("Вопрос")

    assert answer == "Ответ без RAG."