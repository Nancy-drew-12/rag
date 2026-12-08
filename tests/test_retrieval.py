from types import SimpleNamespace
from unittest.mock import patch, MagicMock

import pytest

from retrieval import semantic_search, hybrid_search
from schemas import SearchResult


# =========================
# SEMANTIC SEARCH
# =========================


def test_empty_query():
    with pytest.raises(ValueError):
        semantic_search("")


def test_whitespace_query():
    with pytest.raises(ValueError):
        semantic_search("   ")


def test_invalid_top_k():
    with pytest.raises(ValueError):
        semantic_search("Кешбэк", top_k=0)


@patch("retrieval.connect")
@patch("retrieval.get_embedding")
def test_semantic_search(mock_embedding, mock_connect):

    mock_embedding.return_value = [0.1] * 384

    client = MagicMock()
    mock_connect.return_value.__enter__.return_value = client

    collection = client.collections.get.return_value

    collection.query.near_vector.return_value = SimpleNamespace(
        objects=[
            SimpleNamespace(
                properties={
                    "chunk_id": "cashback_rules_001",
                    "document_id": "cashback_rules",
                    "source_name": "cashback_rules.txt",
                    "text": "Кешбэк начисляется за 3 дня."
                },
                metadata=SimpleNamespace(distance=0.28)
            )
        ]
    )

    results = semantic_search(
        "Когда начислят кешбэк?",
        top_k=3
    )

    assert len(results) == 1
    assert isinstance(results[0], SearchResult)
    assert results[0].rank == 1
    assert results[0].chunk_id == "cashback_rules_001"
    assert results[0].source_name == "cashback_rules.txt"
    assert results[0].distance == pytest.approx(0.28)
    assert results[0].score == pytest.approx(0.72)

    mock_embedding.assert_called_once_with(
        "Когда начислят кешбэк?"
    )

    arguments = collection.query.near_vector.call_args.kwargs

    assert arguments["limit"] == 3
    assert arguments["near_vector"] == [0.1] * 384


@patch("retrieval.connect")
@patch("retrieval.get_embedding")
def test_no_results(mock_embedding, mock_connect):

    mock_embedding.return_value = [0.1] * 384

    client = MagicMock()
    mock_connect.return_value.__enter__.return_value = client

    collection = client.collections.get.return_value

    collection.query.near_vector.return_value = SimpleNamespace(
        objects=[]
    )

    assert semantic_search("Кешбэк") == []


# =========================
# HYBRID SEARCH
# =========================


def test_hybrid_empty_query():
    with pytest.raises(ValueError):
        hybrid_search("")


def test_hybrid_invalid_top_k():
    with pytest.raises(ValueError):
        hybrid_search("Кешбэк", top_k=0)


def test_hybrid_invalid_alpha():
    with pytest.raises(ValueError):
        hybrid_search("Кешбэк", alpha=1.5)


@patch("retrieval.connect")
@patch("retrieval.get_embedding")
def test_hybrid_search(mock_embedding, mock_connect):

    mock_embedding.return_value = [0.1] * 384

    client = MagicMock()
    mock_connect.return_value.__enter__.return_value = client

    collection = client.collections.get.return_value

    collection.query.hybrid.return_value = SimpleNamespace(
        objects=[
            SimpleNamespace(
                properties={
                    "chunk_id": "cashback_rules_001",
                    "document_id": "cashback_rules",
                    "source_name": "cashback_rules.txt",
                    "text": "Кешбэк начисляется за 3 дня."
                },
                metadata=SimpleNamespace(score=0.85)
            )
        ]
    )

    results = hybrid_search("Кешбэк", alpha=0.5)

    assert len(results) == 1
    assert results[0].rank == 1
    assert results[0].score == pytest.approx(0.85)
    assert results[0].distance is None
    assert results[0].search_type == "hybrid"

    arguments = collection.query.hybrid.call_args.kwargs

    assert arguments["alpha"] == 0.5
    assert arguments["vector"] == [0.1] * 384
    assert arguments["query_properties"] == ["text"]


@patch("retrieval.connect")
@patch("retrieval.get_embedding")
def test_bm25_without_embedding(
    mock_embedding,
    mock_connect
):

    client = MagicMock()
    mock_connect.return_value.__enter__.return_value = client

    collection = client.collections.get.return_value

    collection.query.hybrid.return_value = SimpleNamespace(
        objects=[]
    )

    results = hybrid_search("Кешбэк", alpha=0)

    assert results == []

    mock_embedding.assert_not_called()

    arguments = collection.query.hybrid.call_args.kwargs

    assert arguments["alpha"] == 0
    assert arguments["vector"] is None