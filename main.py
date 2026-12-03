from pathlib import Path

from loader import load_documents
from chunking import chunk_documents


KNOWLEDGE_BASE = Path(__file__).parent / "knowledge_base"

CHUNK_SIZE = 200
CHUNK_OVERLAP = 50


def main():

    documents = load_documents(KNOWLEDGE_BASE)

    print(f"\nLoaded documents: {len(documents)}")

    chunks = chunk_documents(
        documents,
        chunk_size=CHUNK_SIZE,
        overlap=CHUNK_OVERLAP
    )

    print(f"Total chunks: {len(chunks)}")
    print(f"Chunk size: {CHUNK_SIZE}")
    print(f"Overlap: {CHUNK_OVERLAP}")

    print("\n--- Chunk examples ---\n")

    for chunk in chunks[:5]:

        print(f"Chunk ID: {chunk.chunk_id}")
        print(f"Document ID: {chunk.document_id}")
        print(f"Source: {chunk.source_name}")
        print(f"Length: {len(chunk.text)} characters")
        print(f"Range: {chunk.start_char}:{chunk.end_char}")
        print(f"Text: {chunk.text}")
        print("-" * 50)


if __name__ == "__main__":
    main()