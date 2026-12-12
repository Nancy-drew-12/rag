import json
from pathlib import Path
from statistics import mean

from retrieval import semantic_search


DATASET_PATH = Path("evaluation/dataset.json")

TOP_K = 3
SPLIT = "calibration"


def load_dataset():
    dataset = json.loads(
        DATASET_PATH.read_text(encoding="utf-8")
    )

    return [
        item for item in dataset
        if item["split"] == SPLIT
    ]


def evaluate_question(item):

    results = semantic_search(
        query=item["query"],
        top_k=TOP_K
    )

    expected_sources = set(item["expected_sources"])

    relevant_ranks = [
        result.rank
        for result in results
        if result.source_name in expected_sources
    ]

    top_score = max(
        (result.score for result in results),
        default=None
    )

    if item["answerable"]:

        hit_at_k = int(bool(relevant_ranks))

        reciprocal_rank = (
            1 / min(relevant_ranks)
            if relevant_ranks else 0.0
        )

        precision_at_k = len(relevant_ranks) / TOP_K

        found_sources = {
            result.source_name
            for result in results
            if result.source_name in expected_sources
        }

        source_recall = (
            len(found_sources) / len(expected_sources)
        )

        noise_rate = (
            (len(results) - len(relevant_ranks)) / len(results)
            if results else None
        )

    else:

        hit_at_k = None
        reciprocal_rank = None
        precision_at_k = None
        source_recall = None
        noise_rate = None

    return {
        "id": item["id"],
        "query": item["query"],
        "category": item["category"],
        "answerable": item["answerable"],
        "expected_answer": item["expected_answer"],
        "expected_sources": item["expected_sources"],
        "top_score": top_score,
        "hit_at_k": hit_at_k,
        "reciprocal_rank": reciprocal_rank,
        "precision_at_k": precision_at_k,
        "source_recall": source_recall,
        "noise_rate": noise_rate,
        "retrieved_chunks": [
            {
                **result.model_dump(),
                "source_match": (
                    result.source_name in expected_sources
                )
            }
            for result in results
        ]
    }


def print_result(result):

    print("\n" + "=" * 70)

    print(
        f'{result["id"]}: {result["query"]}'
    )

    print("Category:", result["category"])
    print("Answerable:", result["answerable"])
    print("Expected answer:", result["expected_answer"])
    print("Expected sources:", result["expected_sources"])

    score = result["top_score"]

    print(
        "Top score:",
        f"{score:.4f}" if score is not None else "N/A"
    )

    print("\nRETRIEVED CHUNKS:")

    for chunk in result["retrieved_chunks"]:

        print(
            f'\nRank {chunk["rank"]} | '
            f'{chunk["chunk_id"]} | '
            f'Score: {chunk["score"]:.4f}'
        )

        print("Source match:", chunk["source_match"])
        print("Text:", chunk["text"])

    if result["answerable"]:

        print("\nMETRICS:")
        print("Hit@K:", result["hit_at_k"])
        print("Reciprocal Rank:", result["reciprocal_rank"])
        print("Source Precision@K:", result["precision_at_k"])
        print("Source Recall@K:", result["source_recall"])
        print("Source Noise Rate:", result["noise_rate"])


def print_summary(results):

    answerable = [
        result for result in results
        if result["answerable"]
    ]

    print("\n" + "=" * 70)
    print("RETRIEVAL EVALUATION SUMMARY")
    print("=" * 70)

    print("Split:", SPLIT)
    print("Top-K:", TOP_K)
    print("Total questions:", len(results))
    print("Answerable questions:", len(answerable))

    metrics = {
        f"Source Hit Rate@{TOP_K}": "hit_at_k",
        f"Source MRR@{TOP_K}": "reciprocal_rank",
        f"Source Precision@{TOP_K}": "precision_at_k",
        f"Source Recall@{TOP_K}": "source_recall",
        "Source Noise Rate": "noise_rate"
    }

    for name, field in metrics.items():

        values = [
            result[field]
            for result in answerable
            if result[field] is not None
        ]

        if values:
            print(f"{name}: {mean(values):.4f}")

    print("\nTOP SCORES BY CATEGORY:")

    categories = [
        "answerable",
        "in_domain_unanswerable",
        "out_of_domain"
    ]

    for category in categories:

        scores = [
            result["top_score"]
            for result in results
            if result["category"] == category
            and result["top_score"] is not None
        ]

        if scores:

            print(f"\n{category}:")
            print(f"Min: {min(scores):.4f}")
            print(f"Max: {max(scores):.4f}")
            print(f"Mean: {mean(scores):.4f}")


def main():

    dataset = load_dataset()

    results = []

    for item in dataset:

        result = evaluate_question(item)

        results.append(result)

        print_result(result)

    print_summary(results)

    output_path = Path(
        f"evaluation/retrieval_{SPLIT}_baseline.json"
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