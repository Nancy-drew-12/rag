from pathlib import Path

from loader import load_documents


KNOWLEDGE_BASE = Path(__file__).parent / "knowledge_base"


def main():

    documents = load_documents(KNOWLEDGE_BASE)

    print(f"\nLoaded documents: {len(documents)}\n")

    for document in documents:

        print(f"ID: {document.document_id}")
        print(f"Source: {document.source}")
        print(f"Length: {len(document.text)} characters")
        print("-" * 50)


if __name__ == "__main__":
    main()