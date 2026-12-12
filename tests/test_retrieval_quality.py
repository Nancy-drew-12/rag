from unittest.mock import patch

import pytest

from schemas import SearchResult
from retrieval_quality import has_good_context
from rag import answer_with_rag
from prompts import FALLBACK_ANSWER


def make_result(score, search_type="semantic"):

    return SearchResult(
        rank=1,
        chunk_id="test_001",
        document_id="test",
        source_name="test.txt",
        text="Кешбэк начисляется за 3 дня.",
        distance=1 - score,
        score=score,
        search_type=search_type
    )


def test_empty_context():

    assert has_good_context([]) is False


def test_strong_context():

    results = [make_result(0.8)]

    assert has_good_context(results) is True


def test_weak_context():

    results = [make_result(0.2)]

    assert has_good_context(results) is False


def test_threshold_boundary():

    results = [make_result(0.4)]

    assert has_good_context(results) is True


def test_negative_similarity():

    results = [make_result(-0.2)]

    assert has_good_context(results) is False


def test_maximum_score_used():

    results = [
        make_result(0.1),
        make_result(0.7)
    ]

    assert has_good_context(results) is True


def test_custom_threshold():

    results = [make_result(0.6)]

    assert has_good_context(
        results,
        threshold=0.7
    ) is False


def test_invalid_threshold():

    with pytest.raises(ValueError):

        has_good_context(
            [make_result(0.5)],
            threshold=1.5
        )


def test_hybrid_scores_not_supported():

    results = [
        make_result(0.8, search_type="hybrid")
    ]

    with pytest.raises(ValueError):

        has_good_context(results)


@patch("rag.generate_answer")
@patch("rag.semantic_search")
def test_weak_context_skips_llm(
    mock_search,
    mock_generate
):

    mock_search.return_value = [
        make_result(0.2)
    ]

    response = answer_with_rag(
        "Какая завтра будет погода?"
    )

    assert response.has_answer is False
    assert response.answer == FALLBACK_ANSWER
    assert response.sources == []
    assert len(response.retrieved_chunks) == 1

    mock_generate.assert_not_called()


@patch("rag.generate_answer")
@patch("rag.semantic_search")
def test_strong_context_calls_llm(
    mock_search,
    mock_generate
):

    mock_search.return_value = [
        make_result(0.8)
    ]

    mock_generate.return_value = (
        "Кешбэк начисляется за 3 дня. [test_001]"
    )

    response = answer_with_rag(
        "Когда начислят кешбэк?"
    )

    assert response.has_answer is True
    assert len(response.sources) == 1

    mock_generate.assert_called_once()


@patch("rag.generate_answer")
@patch("rag.semantic_search")
def test_strong_context_can_still_abstain(
    mock_search,
    mock_generate
):

    mock_search.return_value = [
        make_result(0.8)
    ]

    mock_generate.return_value = FALLBACK_ANSWER

    response = answer_with_rag(
        "Можно ли перевести бонусы на карту?"
    )

    assert response.has_answer is False
    assert response.answer == FALLBACK_ANSWER
    assert response.sources == []

    mock_generate.assert_called_once()