import json
from pathlib import Path
from statistics import mean

from retrieval import semantic_search, hybrid_search


DATASET_PATH = Path("evaluation/dataset.json")

TOP_K = 2

METHODS = [
    ("dense", None),
    ("bm25", 0.0),
    ("hybrid_025", 0.25),
    ("hybrid_050", 0.50),
    ("hybrid_075", 0.75)
]


def load_dataset():

    dataset = json.loads(
        DATASET_PATH.read_text(encoding="utf-8")
    )

    return [
        item for item in dataset
        if item["split"] == "calibration"
    ]


def retrieve(query, method, alpha):

    if method == "dense":

        return semantic_search(
            query=query,
            top_k=TOP_K
        )

    return hybrid_search(
        query=query,
        top_k=TOP_K,
        alpha=alpha
    )


def evaluate_method(dataset, method, alpha):

    hits = []
    reciprocal_ranks = []
    precisions = []
    recalls = []
    noise_rates = []
    context_lengths = []

    question_results = []

    for item in dataset:

        results = retrieve(
            item["query"],
            method,
            alpha
        )

        expected_sources = set(
            item["expected_sources"]
        )

        relevant = [
            result for result in results
            if result.source_name in expected_sources
        ]

        relevant_ranks = [
            result.rank for result in relevant
        ]

        question_results.append({
            "id": item["id"],
            "query": item["query"],
            "category": item["category"],
            "answerable": item["answerable"],
            "expected_answer": item["expected_answer"],
            "expected_sources": item["expected_sources"],
            "top_score": max(
                (result.score for result in results),
                default=None
            ),
            "retrieved_chunks": [
                {
                    **result.model_dump(),
                    "source_match": (
                        result.source_name
                        in expected_sources
                    )
                }
                for result in results
            ]
        })

        if not item["answerable"]:
            continue

        found_sources = {
            result.source_name
            for result in relevant
        }

        hits.append(
            int(bool(relevant_ranks))
        )

        reciprocal_ranks.append(
            1 / min(relevant_ranks)
            if relevant_ranks else 0.0
        )

        precisions.append(
            len(relevant) / TOP_K
        )

        recalls.append(
            len(found_sources) / len(expected_sources)
        )

        if results:

            noise_rates.append(
                (len(results) - len(relevant))
                / len(results)
            )

        context_lengths.append(
            sum(len(result.text) for result in results)
        )

    return {
        "method": method,
        "alpha": alpha,
        "top_k": TOP_K,
        "hit_rate": mean(hits),
        "mrr": mean(reciprocal_ranks),
        "precision": mean(precisions),
        "source_recall": mean(recalls),
        "noise_rate": (
            mean(noise_rates)
            if noise_rates else None
        ),
        "avg_context_chars": mean(context_lengths),
        "empty_results": sum(
            not question["retrieved_chunks"]
            for question in question_results
        ),
        "questions": question_results
    }


def main():

    dataset = load_dataset()

    evaluations = []

    for method, alpha in METHODS:

        print(
            f"Evaluating method={method}, alpha={alpha}"
        )

        result = evaluate_method(
            dataset,
            method,
            alpha
        )

        evaluations.append(result)

    print("\n" + "=" * 100)
    print("RETRIEVAL METHODS EVALUATION SUMMARY")
    print("=" * 100)

    print(
        f'{"Method":<15}'
        f'{"Hit Rate":<12}'
        f'{"MRR":<10}'
        f'{"Precision":<12}'
        f'{"Recall":<10}'
        f'{"Noise":<10}'
        f'{"Chars":<10}'
        f'{"Empty":<8}'
    )

    print("-" * 100)

    for item in evaluations:

        noise = item["noise_rate"]

        noise_text = (
            f"{noise:.4f}"
            if noise is not None else "N/A"
        )

        print(
            f'{item["method"]:<15}'
            f'{item["hit_rate"]:<12.4f}'
            f'{item["mrr"]:<10.4f}'
            f'{item["precision"]:<12.4f}'
            f'{item["source_recall"]:<10.4f}'
            f'{noise_text:<10}'
            f'{item["avg_context_chars"]:<10.1f}'
            f'{item["empty_results"]:<8}'
        )

    print("\nMISSED ANSWERABLE QUESTIONS:")

    for item in evaluations:

        print(f'\nMethod: {item["method"]}')

        missed = [
            question for question in item["questions"]
            if question["answerable"]
            and not any(
                chunk["source_match"]
                for chunk in question["retrieved_chunks"]
            )
        ]

        if not missed:
            print("None")

        for question in missed:

            print(
                f'{question["id"]}: '
                f'{question["query"]}'
            )

    output_path = Path(
        "evaluation/retrieval_methods_results.json"
    )

    output_path.write_text(
        json.dumps(
            evaluations,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\nResults saved to:", output_path)


if __name__ == "__main__":
    main()