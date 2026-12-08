import weaviate

from weaviate.classes.config import (
    Configure,
    Property,
    DataType,
    VectorDistances
)

from weaviate.util import generate_uuid5
from schemas import Chunk


COLLECTION_NAME = "KnowledgeChunk"


def connect():
    """Connect to local Weaviate."""

    return weaviate.connect_to_local()


def create_collection(client):
    """Create knowledge collection if it does not exist."""

    if client.collections.exists(COLLECTION_NAME):

        print("Collection already exists")

        return client.collections.get(COLLECTION_NAME)

    collection = client.collections.create(
        name=COLLECTION_NAME,

        vector_config=Configure.Vectors.self_provided(
            vector_index_config=Configure.VectorIndex.hnsw(
                distance_metric=VectorDistances.COSINE
            )
        ),

        properties=[
            Property(
                name="chunk_id",
                data_type=DataType.TEXT
            ),
            Property(
                name="document_id",
                data_type=DataType.TEXT
            ),
            Property(
                name="source_name",
                data_type=DataType.TEXT
            ),
            Property(
                name="text",
                data_type=DataType.TEXT
            ),
            Property(
                name="chunk_index",
                data_type=DataType.INT
            ),
            Property(
                name="start_char",
                data_type=DataType.INT
            ),
            Property(
                name="end_char",
                data_type=DataType.INT
            )
        ]
    )

    print("Collection created successfully")

    return collection


def upload_chunks(
    collection,
    chunks: list[Chunk],
    embeddings: list[list[float]]
) -> tuple[int, int]:
    """Insert or update chunks with their embeddings."""

    if len(chunks) != len(embeddings):
        raise ValueError(
            "Chunks and embeddings count mismatch"
        )

    inserted = 0
    updated = 0

    for chunk, embedding in zip(chunks, embeddings):

        object_uuid = generate_uuid5(chunk.chunk_id)

        properties = chunk.model_dump()

        if collection.data.exists(object_uuid):

            collection.data.replace(
                uuid=object_uuid,
                properties=properties,
                vector=embedding
            )

            updated += 1

        else:

            collection.data.insert(
                uuid=object_uuid,
                properties=properties,
                vector=embedding
            )

            inserted += 1

    return inserted, updated