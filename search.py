from retrieval import semantic_search


TOP_K = 3


def main():

    print("RAG Semantic Search")
    print("Type 'exit' to quit.")

    while True:

        query = input("\nEnter your question: ").strip()

        if query.lower() == "exit":
            break

        if not query:
            print("Please enter a question.")
            continue

        results = semantic_search(
            query=query,
            top_k=TOP_K
        )

        if not results:
            print("No results found.")
            continue

        for result in results:

            print(f"\nRank: {result.rank}")
            print(f"Chunk ID: {result.chunk_id}")
            print(f"Source: {result.source_name}")
            print(f"Distance: {result.distance:.4f}")
            print(f"Score: {result.score:.4f}")
            print(f"Text: {result.text}")
            print("-" * 50)


if __name__ == "__main__":
    main()