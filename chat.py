from rag import answer_with_rag


TOP_K = 3


def main():

    print("RAG Customer Support Assistant")
    print("Type 'exit' to quit.")

    while True:

        try:
            query = input("\nYour question: ").strip()

            if query.lower() == "exit":
                break

            if not query:
                print("Please enter a question.")
                continue

            response = answer_with_rag(
                query=query,
                top_k=TOP_K
            )

            print("\nANSWER:")
            print(response.answer)

            if response.sources:

                print("\nSOURCES:")

                for source in response.sources:
                    print(
                        f"- {source.source_name} | "
                        f"{source.chunk_id} | "
                        f"Score: {source.score:.4f}"
                    )

            print("\nHas answer:", response.has_answer)
            print("-" * 60)

        except (KeyboardInterrupt, EOFError):
            break

    print("\nGoodbye!")


if __name__ == "__main__":
    main()