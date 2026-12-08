import math

import pytest

from embeddings import get_embedding, get_embeddings


def test_single_embedding():
    vector = get_embedding("Правила начисления кешбэка")

    assert isinstance(vector, list)
    assert len(vector) == 384
    assert all(math.isfinite(x) for x in vector)


def test_multiple_embeddings():
    texts = [
        "Начисление кешбэка",
        "Возврат товара",
        "Стоимость доставки"
    ]

    vectors = get_embeddings(texts)

    assert len(vectors) == 3
    assert all(len(vector) == 384 for vector in vectors)


def test_empty_input():
    assert get_embeddings([]) == []


def test_normalized_embedding():
    vector = get_embedding("Программа лояльности")

    norm = math.sqrt(sum(x ** 2 for x in vector))

    assert norm == pytest.approx(1.0, abs=1e-5)


def test_semantic_similarity():
    vectors = get_embeddings([
        "Когда начислят кешбэк?",
        "Срок начисления кешбэка",
        "Прогноз погоды на завтра"
    ])

    query, relevant, irrelevant = vectors

    relevant_score = sum(
        a * b for a, b in zip(query, relevant)
    )

    irrelevant_score = sum(
        a * b for a, b in zip(query, irrelevant)
    )

    assert relevant_score > irrelevant_score