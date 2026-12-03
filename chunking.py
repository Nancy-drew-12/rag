from schemas import Document, Chunk


def chunk_document(
    document: Document,
    chunk_size: int = 200,
    overlap: int = 50
) -> list[Chunk]:

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid overlap")

    chunks = []
    text = document.text

    stride = chunk_size - overlap
    start = 0
    chunk_index = 0

    while start < len(text):

        end = min(start + chunk_size, len(text))

        chunk = Chunk(
            chunk_id=f"{document.document_id}_{chunk_index:03d}",
            document_id=document.document_id,
            source_name=document.source,
            text=text[start:end],
            chunk_index=chunk_index,
            start_char=start,
            end_char=end
        )

        chunks.append(chunk)

        if end == len(text):
            break

        start += stride
        chunk_index += 1

    return chunks


def chunk_documents(
    documents: list[Document],
    chunk_size: int = 200,
    overlap: int = 50
) -> list[Chunk]:

    all_chunks = []

    for document in documents:
        chunks = chunk_document(
            document,
            chunk_size,
            overlap
        )

        all_chunks.extend(chunks)

    return all_chunks