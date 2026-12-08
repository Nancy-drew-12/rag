from pathlib import Path

from loader import load_documents
from chunking import chunk_documents
from embeddings import get_embeddings
from vector_store import (
    connect,
    create_collection,
    upload_chunks
)


KNOWLEDGE_BASE = Path(__file__).parent / "knowledge_base"

CHUNK_SIZE = 200
CHUNK_OVERLAP = 50


def main():

    documents = load_documents(KNOWLEDGE_BASE)

    print(f"Loaded documents: {len(documents)}")

    chunks = chunk_documents(
        documents,
        chunk_size=CHUNK_SIZE,
        overlap=CHUNK_OVERLAP
    )

    print(f"Total chunks: {len(chunks)}")

    if not chunks:
        print("No chunks to upload")
        return

    print("Generating embeddings...")

    embeddings = get_embeddings(
        [chunk.text for chunk in chunks]
    )

    print(f"Embeddings: {len(embeddings)}")
    print(f"Dimension: {len(embeddings[0])}")

    with connect() as client:

        collection = create_collection(client)

        inserted, updated = upload_chunks(
            collection,
            chunks,
            embeddings
        )

        print(f"Inserted: {inserted}")
        print(f"Updated: {updated}")

        count = collection.aggregate.over_all(
            total_count=True
        ).total_count

        print(f"Total objects in Weaviate: {count}")


if __name__ == "__main__":
    main()