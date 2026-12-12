from schemas import SearchResult


MIN_RELEVANCE_SCORE = 0.4


def has_good_context(
    results: list[SearchResult],
    threshold: float = MIN_RELEVANCE_SCORE
) -> bool:
    """Check whether retrieved context passes the relevance threshold."""

    if not -1.0 <= threshold <= 1.0:
        raise ValueError(
            "Cosine similarity threshold must be between -1 and 1"
        )

    if not results:
        return False

    if any(result.search_type != "semantic" for result in results):
        raise ValueError(
            "This threshold is calibrated for semantic search only"
        )

    top_score = max(
        result.score for result in results
    )

    return top_score >= threshold