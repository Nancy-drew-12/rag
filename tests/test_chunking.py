import pytest

from schemas import Document
from chunking import chunk_document, chunk_documents


def make_document(text: str) -> Document:
    return Document(
        document_id="test_doc",
        source="test_doc.txt",
        text=text
    )


def test_short_document():
    document = make_document("Короткий документ")

    chunks = chunk_document(document)

    assert len(chunks) == 1
    assert chunks[0].text == document.text


def test_long_document():
    document = make_document("0123456789" * 100)

    chunks = chunk_document(
        document,
        chunk_size=200,
        overlap=50
    )

    assert len(chunks) == 7
    assert chunks[0].start_char == 0
    assert chunks[-1].end_char == 1000
    assert all(len(c.text) <= 200 for c in chunks)


def test_overlap():
    document = make_document("0123456789" * 100)

    chunks = chunk_document(document)

    for previous, current in zip(chunks, chunks[1:]):
        assert previous.text[-50:] == current.text[:50]
        assert previous.end_char - current.start_char == 50


def test_no_text_loss():
    document = make_document("0123456789" * 100)

    chunks = chunk_document(document)

    restored_text = chunks[0].text

    for chunk in chunks[1:]:
        restored_text += chunk.text[50:]

    assert restored_text == document.text


def test_metadata():
    document = make_document("A" * 400)

    chunks = chunk_document(document)

    for index, chunk in enumerate(chunks):
        assert chunk.document_id == "test_doc"
        assert chunk.source_name == "test_doc.txt"
        assert chunk.chunk_id == f"test_doc_{index:03d}"
        assert chunk.chunk_index == index
        assert chunk.text == document.text[
            chunk.start_char:chunk.end_char
        ]


def test_empty_document():
    document = make_document("")

    assert chunk_document(document) == []


def test_invalid_chunk_size():
    document = make_document("Test")

    with pytest.raises(ValueError):
        chunk_document(document, chunk_size=0)


def test_invalid_overlap():
    document = make_document("Test")

    with pytest.raises(ValueError):
        chunk_document(
            document,
            chunk_size=200,
            overlap=200
        )


def test_multiple_documents():
    documents = [
        make_document("A" * 400),
        Document(
            document_id="second_doc",
            source="second_doc.txt",
            text="B" * 300
        )
    ]

    chunks = chunk_documents(documents)

    assert len(chunks) == 5
    assert len({c.chunk_id for c in chunks}) == 5