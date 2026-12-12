import json
from pathlib import Path
from statistics import mean

from retrieval import semantic_search


DATASET_PATH = Path("evaluation/dataset.json")

TOP_K_VALUES = [1, 2, 3, 5, 10]

SPLIT = "calibration"


def load_dataset():

    dataset = json.loads(
        DATASET_PATH.read_text(encoding="utf-8")
    )

    return [
        item for item in dataset
        if item["split"] == SPLIT
        and item["answerable"]
    ]


def evaluate_top_k(dataset, top_k):

    hits = []
    reciprocal_ranks = []
    precisions = []
    recalls = []
    noise_rates = []
    context_lengths = []

    for item in dataset:

        results = semantic_search(
            query=item["query"],
            top_k=top_k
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

        found_sources = {
            result.source_name
            for result in relevant
        }

        hits.append(
            int(bool(relevant))
        )

        reciprocal_ranks.append(
            1 / min(relevant_ranks)
            if relevant_ranks else 0.0
        )

        precisions.append(
            len(relevant) / top_k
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
        "top_k": top_k,
        "hit_rate": mean(hits),
        "mrr": mean(reciprocal_ranks),
        "precision": mean(precisions),
        "source_recall": mean(recalls),
        "noise_rate": (
            mean(noise_rates)
            if noise_rates else None
        ),
        "avg_context_chars": mean(context_lengths)
    }


def main():

    dataset = load_dataset()

    evaluations = []

    for top_k in TOP_K_VALUES:

        print(f"Evaluating Top-K = {top_k}")

        result = evaluate_top_k(
            dataset,
            top_k
        )

        evaluations.append(result)

    print("\n" + "=" * 85)
    print("TOP-K EVALUATION SUMMARY")
    print("=" * 85)

    print(
        f'{"Top-K":<8}'
        f'{"Hit Rate":<12}'
        f'{"MRR":<10}'
        f'{"Precision":<12}'
        f'{"Recall":<10}'
        f'{"Noise":<10}'
        f'{"Context chars":<15}'
    )

    print("-" * 85)

    for item in evaluations:

        noise = item["noise_rate"]

        noise_text = (
            f"{noise:.4f}"
            if noise is not None else "N/A"
        )

        print(
            f'{item["top_k"]:<8}'
            f'{item["hit_rate"]:<12.4f}'
            f'{item["mrr"]:<10.4f}'
            f'{item["precision"]:<12.4f}'
            f'{item["source_recall"]:<10.4f}'
            f'{noise_text:<10}'
            f'{item["avg_context_chars"]:<15.1f}'
        )

    output_path = Path(
        "evaluation/top_k_results.json"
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