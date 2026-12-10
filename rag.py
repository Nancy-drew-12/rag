import re

from retrieval import semantic_search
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


def extract_cited_ids(answer: str) -> list[str]:
    """Extract individual chunk IDs from citations."""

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
    """Extract valid cited sources from the answer."""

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
    top_k: int = 3
) -> RAGResponse:
    """Run the complete RAG pipeline."""

    query = query.strip()

    if not query:
        raise ValueError("Query cannot be empty")

    results = semantic_search(
        query=query,
        top_k=top_k
    )

    if not results:
        return RAGResponse(
            query=query,
            answer=FALLBACK_ANSWER,
            sources=[],
            retrieved_chunks=[],
            has_answer=False
        )

    prompt = build_prompt(query, results)

    answer = generate_answer(
        system_prompt=RAG_SYSTEM_PROMPT,
        user_prompt=prompt,
        temperature=0.0
    )

    sources = extract_sources(answer, results)

    cited_ids = set(extract_cited_ids(answer))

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
    """Generate a baseline answer without retrieval."""

    query = query.strip()

    if not query:
        raise ValueError("Query cannot be empty")

    return generate_answer(
        system_prompt=BASELINE_SYSTEM_PROMPT,
        user_prompt=query,
        temperature=0.0
    )