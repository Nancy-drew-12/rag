import re
import logging

from retrieval import semantic_search
from retrieval_quality import (
    has_good_context,
    MIN_RELEVANCE_SCORE
)

from llm import generate_answer

from prompts import (
    build_prompt,
    RAG_SYSTEM_PROMPT,
    BASELINE_SYSTEM_PROMPT,
    FALLBACK_ANSWER
)

from schemas import (
    SearchResult,
    Source,
    RAGResponse
)


logger = logging.getLogger(__name__)


def extract_cited_ids(answer: str) -> list[str]:

    citation_groups = re.findall(
        r"\[([^\[\]]+)\]",
        answer
    )

    cited_ids = []

    for group in citation_groups:
        for chunk_id in group.split(","):

            chunk_id = chunk_id.strip()

            if chunk_id:
                cited_ids.append(chunk_id)

    return list(dict.fromkeys(cited_ids))


def extract_sources(
    answer: str,
    results: list[SearchResult]
) -> list[Source]:

    cited_ids = extract_cited_ids(answer)

    retrieved_by_id = {
        result.chunk_id: result
        for result in results
    }

    sources = []

    for chunk_id in cited_ids:

        if chunk_id not in retrieved_by_id:
            continue

        result = retrieved_by_id[chunk_id]

        sources.append(
            Source(
                chunk_id=result.chunk_id,
                document_id=result.document_id,
                source_name=result.source_name,
                score=result.score
            )
        )

    return sources


def answer_with_rag(
    query: str,
    top_k: int = 3,
    min_score: float = MIN_RELEVANCE_SCORE
) -> RAGResponse:

    query = query.strip()

    if not query:
        raise ValueError("Query cannot be empty")

    results = semantic_search(
        query=query,
        top_k=top_k
    )

    top_score = max(
        (result.score for result in results),
        default=None
    )

    # Day 06: Retrieval Quality Gate

    if not has_good_context(
        results,
        threshold=min_score
    ):

        logger.info(
            "Retrieval rejected: top_score=%s, threshold=%s",
            top_score,
            min_score
        )

        return RAGResponse(
            query=query,
            answer=FALLBACK_ANSWER,
            sources=[],
            retrieved_chunks=results,
            has_answer=False
        )

    logger.info(
        "Retrieval accepted: top_score=%s, threshold=%s",
        top_score,
        min_score
    )

    # Day 05: Grounded Generation

    prompt = build_prompt(
        query,
        results
    )

    answer = generate_answer(
        system_prompt=RAG_SYSTEM_PROMPT,
        user_prompt=prompt,
        temperature=0.0
    )

    sources = extract_sources(
        answer,
        results
    )

    cited_ids = set(
        extract_cited_ids(answer)
    )

    valid_ids = {
        result.chunk_id
        for result in results
    }

    has_answer = (
        FALLBACK_ANSWER not in answer
        and bool(sources)
        and cited_ids.issubset(valid_ids)
    )

    if not has_answer:

        logger.info(
            "Generation rejected: insufficient context "
            "or invalid citations"
        )

        answer = FALLBACK_ANSWER
        sources = []

    return RAGResponse(
        query=query,
        answer=answer,
        sources=sources,
        retrieved_chunks=results,
        has_answer=has_answer
    )


def answer_without_rag(query: str) -> str:

    query = query.strip()

    if not query:
        raise ValueError("Query cannot be empty")

    return generate_answer(
        system_prompt=BASELINE_SYSTEM_PROMPT,
        user_prompt=query,
        temperature=0.0
    )