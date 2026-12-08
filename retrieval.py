from weaviate.classes.query import MetadataQuery

from embeddings import get_embedding
from vector_store import connect, COLLECTION_NAME
from schemas import SearchResult


def semantic_search(
    query: str,
    top_k: int = 3
) -> list[SearchResult]:
    """Retrieve chunks using vector similarity."""

    query = query.strip()

    if not query:
        raise ValueError("Query cannot be empty")

    if top_k <= 0:
        raise ValueError("top_k must be positive")

    query_vector = get_embedding(query)

    with connect() as client:

        collection = client.collections.get(
            COLLECTION_NAME
        )

        response = collection.query.near_vector(
            near_vector=query_vector,
            limit=top_k,
            return_metadata=MetadataQuery(
                distance=True
            )
        )

        results = []

        for rank, obj in enumerate(
            response.objects,
            start=1
        ):

            distance = obj.metadata.distance

            result = SearchResult(
                rank=rank,
                chunk_id=obj.properties["chunk_id"],
                document_id=obj.properties["document_id"],
                source_name=obj.properties["source_name"],
                text=obj.properties["text"],
                distance=distance,
                score=1 - distance,
                search_type="semantic"
            )

            results.append(result)

    return results


def hybrid_search(
    query: str,
    top_k: int = 3,
    alpha: float = 0.5
) -> list[SearchResult]:
    """Combine semantic search and BM25."""

    query = query.strip()

    if not query:
        raise ValueError("Query cannot be empty")

    if top_k <= 0:
        raise ValueError("top_k must be positive")

    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")

    query_vector = (
        get_embedding(query) if alpha > 0 else None
    )

    with connect() as client:

        collection = client.collections.get(
            COLLECTION_NAME
        )

        response = collection.query.hybrid(
            query=query,
            vector=query_vector,
            alpha=alpha,
            query_properties=["text"],
            limit=top_k,
            return_metadata=MetadataQuery(score=True)
        )

        results = []

        for rank, obj in enumerate(
            response.objects,
            start=1
        ):

            result = SearchResult(
                rank=rank,
                chunk_id=obj.properties["chunk_id"],
                document_id=obj.properties["document_id"],
                source_name=obj.properties["source_name"],
                text=obj.properties["text"],
                score=obj.metadata.score,
                search_type="hybrid"
            )

            results.append(result)

    return results