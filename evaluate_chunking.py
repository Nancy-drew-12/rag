import json
from pathlib import Path
from statistics import mean

import numpy as np

from loader import load_documents
from chunking import chunk_documents
from embeddings import get_embeddings


DATASET_PATH = Path("evaluation/dataset.json")
KNOWLEDGE_BASE = Path("knowledge_base")

TOP_K = 2

CONFIGURATIONS = [
    (100, 25),
    (200, 50),
    (300, 75),
    (500, 125),
    (200, 0),
    (200, 100)
]


def load_dataset():

    dataset = json.loads(
        DATASET_PATH.read_text(encoding="utf-8")
    )

    return [
        item for item in dataset
        if item["split"] == "calibration"
    ]


def evaluate_configuration(
    documents,
    dataset,
    query_vectors,
    chunk_size,
    overlap
):

    chunks = chunk_documents(
        documents,
        chunk_size=chunk_size,
        overlap=overlap
    )

    chunk_vectors = np.asarray(
        get_embeddings(
            [chunk.text for chunk in chunks]
        )
    )

    hits = []
    reciprocal_ranks = []
    precisions = []
    recalls = []
    noise_rates = []
    context_lengths = []

    question_results = []

    for item, query_vector in zip(
        dataset,
        query_vectors
    ):

        # Embeddings are already L2-normalized.
        # Dot product equals cosine similarity.

        scores = chunk_vectors @ query_vector

        indices = np.argsort(
            -scores,
            kind="stable"
        )[:TOP_K]

        retrieved = [
            chunks[int(index)]
            for index in indices
        ]

        expected_sources = set(
            item["expected_sources"]
        )

        relevant_ranks = [
            rank
            for rank, chunk in enumerate(
                retrieved,
                start=1
            )
            if chunk.source_name in expected_sources
        ]

        question_results.append({
            "id": item["id"],
            "query": item["query"],
            "answerable": item["answerable"],
            "category": item["category"],
            "top_score": float(scores[indices[0]]),
            "expected_answer": item["expected_answer"],
            "expected_sources": item["expected_sources"],
            "retrieved_chunks": [
                {
                    "chunk_id": chunks[int(index)].chunk_id,
                    "source_name": chunks[int(index)].source_name,
                    "text": chunks[int(index)].text,
                    "score": float(scores[index])
                }
                for index in indices
            ]
        })

        if not item["answerable"]:
            continue

        found_sources = {
            chunk.source_name
            for chunk in retrieved
            if chunk.source_name in expected_sources
        }

        hits.append(
            int(bool(relevant_ranks))
        )

        reciprocal_ranks.append(
            1 / min(relevant_ranks)
            if relevant_ranks else 0.0
        )

        precisions.append(
            len(relevant_ranks) / TOP_K
        )

        recalls.append(
            len(found_sources) / len(expected_sources)
        )

        noise_rates.append(
            (len(retrieved) - len(relevant_ranks))
            / len(retrieved)
        )

        context_lengths.append(
            sum(len(chunk.text) for chunk in retrieved)
        )

    return {
        "chunk_size": chunk_size,
        "overlap": overlap,
        "chunk_count": len(chunks),
        "top_k": TOP_K,
        "hit_rate": mean(hits),
        "mrr": mean(reciprocal_ranks),
        "precision": mean(precisions),
        "source_recall": mean(recalls),
        "noise_rate": mean(noise_rates),
        "avg_context_chars": mean(context_lengths),
        "questions": question_results
    }


def main():

    documents = load_documents(KNOWLEDGE_BASE)

    dataset = load_dataset()

    print("Documents:", len(documents))
    print("Calibration questions:", len(dataset))

    query_vectors = np.asarray(
        get_embeddings(
            [item["query"] for item in dataset]
        )
    )

    evaluations = []

    for chunk_size, overlap in CONFIGURATIONS:

        print(
            f"\nEvaluating chunk_size={chunk_size}, "
            f"overlap={overlap}"
        )

        result = evaluate_configuration(
            documents=documents,
            dataset=dataset,
            query_vectors=query_vectors,
            chunk_size=chunk_size,
            overlap=overlap
        )

        evaluations.append(result)

        print("Chunks:", result["chunk_count"])

    print("\n" + "=" * 100)
    print("CHUNKING EVALUATION SUMMARY")
    print("=" * 100)

    print(
        f'{"Size":<8}'
        f'{"Overlap":<10}'
        f'{"Chunks":<10}'
        f'{"Hit Rate":<12}'
        f'{"MRR":<10}'
        f'{"Precision":<12}'
        f'{"Recall":<10}'
        f'{"Noise":<10}'
        f'{"Chars":<10}'
    )

    print("-" * 100)

    for item in evaluations:

        print(
            f'{item["chunk_size"]:<8}'
            f'{item["overlap"]:<10}'
            f'{item["chunk_count"]:<10}'
            f'{item["hit_rate"]:<12.4f}'
            f'{item["mrr"]:<10.4f}'
            f'{item["precision"]:<12.4f}'
            f'{item["source_recall"]:<10.4f}'
            f'{item["noise_rate"]:<10.4f}'
            f'{item["avg_context_chars"]:<10.1f}'
        )

    print("\nSCORE RANGES BY CONFIGURATION:")

    for item in evaluations:

        print(
            f'\nSize={item["chunk_size"]}, '
            f'Overlap={item["overlap"]}'
        )

        for category in [
            "answerable",
            "in_domain_unanswerable",
            "out_of_domain"
        ]:

            scores = [
                question["top_score"]
                for question in item["questions"]
                if question["category"] == category
            ]

            if scores:

                print(
                    f"{category}: "
                    f"min={min(scores):.4f}, "
                    f"max={max(scores):.4f}, "
                    f"mean={mean(scores):.4f}"
                )

    output_path = Path(
        "evaluation/chunking_results.json"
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