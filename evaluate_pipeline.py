import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from rag import answer_with_rag
from retrieval_quality import (
    has_good_context,
    MIN_RELEVANCE_SCORE
)

DATASET_PATH = Path("evaluation/dataset.json")
TOP_K = 2
SPLIT = "test"


def main():

    dataset = json.loads(
        DATASET_PATH.read_text(encoding="utf-8")
    )

    dataset = [
        item for item in dataset
        if item["split"] == SPLIT
    ]

    assert len(dataset) == 20

    results = []

    for item in dataset:

        start = perf_counter()

        response = answer_with_rag(
            query=item["query"],
            top_k=TOP_K,
            min_score=MIN_RELEVANCE_SCORE
        )

        latency = perf_counter() - start

        gate_passed = has_good_context(
            response.retrieved_chunks,
            threshold=MIN_RELEVANCE_SCORE
        )

        retrieved_sources = {
            chunk.source_name
            for chunk in response.retrieved_chunks
        }

        source_hit = (
            bool(
                set(item["expected_sources"])
                & retrieved_sources
            )
            if item["answerable"]
            else None
        )

        result = {
            **item,
            "actual_answer": response.answer,
            "has_answer": response.has_answer,
            "gate_passed": gate_passed,
            "source_hit": source_hit,
            "top_score": max(
                (
                    chunk.score
                    for chunk in response.retrieved_chunks
                ),
                default=None
            ),
            "latency_seconds": latency,
            "sources": [
                source.model_dump()
                for source in response.sources
            ],
            "retrieved_chunks": [
                chunk.model_dump()
                for chunk in response.retrieved_chunks
            ]
        }

        results.append(result)

        print("\n" + "=" * 70)
        print(item["id"], item["query"])
        print("CATEGORY:", item["category"])
        print("EXPECTED:", item["expected_answer"])
        print("ACTUAL:", response.answer)
        print("GATE PASSED:", gate_passed)
        print("HAS ANSWER:", response.has_answer)
        print("SOURCE HIT:", source_hit)
        print("TOP SCORE:", result["top_score"])
        print(f"LATENCY: {latency:.3f}s")

        print("\nSOURCES:")

        for source in response.sources:
            print(source.chunk_id)

        print("\nRETRIEVED CHUNKS:")

        for chunk in response.retrieved_chunks:
            print(
                f"\n{chunk.chunk_id} | "
                f"Score: {chunk.score:.4f}"
            )
            print(chunk.text)

    answerable = [
        item for item in results
        if item["answerable"]
    ]

    unanswerable = [
        item for item in results
        if not item["answerable"]
    ]

    tp = sum(item["has_answer"] for item in answerable)
    fn = len(answerable) - tp

    tn = sum(
        not item["has_answer"]
        for item in unanswerable
    )

    fp = len(unanswerable) - tn

    early_abstentions = sum(
        not item["gate_passed"]
        for item in results
    )

    print("\n" + "=" * 70)
    print("END-TO-END EVALUATION SUMMARY")
    print("=" * 70)

    print("Split:", SPLIT)
    print("Top-K:", TOP_K)
    print("Threshold:", MIN_RELEVANCE_SCORE)
    print("Total questions:", len(results))

    print("\nTP:", tp)
    print("TN:", tn)
    print("FP:", fp)
    print("FN:", fn)

    print(
        "Answerability Accuracy:",
        (tp + tn) / len(results)
    )

    print(
        "Answer Coverage:",
        tp / len(answerable)
    )

    print(
        "Correct Abstention Rate:",
        tn / len(unanswerable)
    )

    print(
        "Unsupported Question Answer Rate:",
        fp / len(unanswerable)
    )

    print(
        "Source Hit Rate:",
        mean(
            item["source_hit"]
            for item in answerable
        )
    )

    print("Early abstentions:", early_abstentions)
    print("LLM calls:", len(results) - early_abstentions)

    print(
        "LLM calls avoided:",
        f"{early_abstentions / len(results):.2%}"
    )

    print(
        "Average latency:",
        mean(
            item["latency_seconds"]
            for item in results
        )
    )

    print("\nRESULTS BY CATEGORY:")

    for category in [
        "answerable",
        "in_domain_unanswerable",
        "out_of_domain"
    ]:

        group = [
            item for item in results
            if item["category"] == category
        ]

        print("\nCategory:", category)
        print("Questions:", len(group))

        print(
            "Answers returned:",
            sum(item["has_answer"] for item in group)
        )

        print(
            "Early abstentions:",
            sum(not item["gate_passed"] for item in group)
        )

    output_path = Path(
        "evaluation/pipeline_test_results.json"
    )

    output_path.write_text(
        json.dumps(
            results,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\nResults saved to:", output_path)


if __name__ == "__main__":
    main()